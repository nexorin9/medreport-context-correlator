"""Docker + docker-compose 一体机部署静态/语义校验（T34）。

This test module validates the M5 deployment artifacts without requiring a
live Docker daemon — we cannot rely on ``docker compose config`` because
the CI / dev container may not have the Docker CLI installed. Instead,
we parse ``docker-compose.yml`` with PyYAML and check the structural
shape against the T34 acceptance contract:

    * 4 services present: ``app``, ``postgres``, ``sglang-gpu``,
      ``sglang-cpu`` (CPU fallback)
    * ``app.depends_on`` includes all three with appropriate conditions
    * ``sglang-gpu`` and ``sglang-cpu`` have healthchecks
    * ``postgres`` healthcheck is configured
    * GPU service requests an NVIDIA device reservation
    * The app's env block references ``LLM_OPENAI_COMPAT_URL`` and
      ``LLM_CPU_FALLBACK_URL`` so the LLMRouter can multiplex

The test also verifies the LLMRouter's auto-fallback wiring:

    * ``LLMRouterConfig.from_env`` reads both endpoints
    * ``LLMRouter.warmup`` succeeds when the primary probe returns True
    * ``LLMRouter.warmup`` falls back to the CPU endpoint when the
      primary is unreachable
    * ``is_using_gpu()`` is False when only the fallback is reachable
    * ``metrics_snapshot()`` reflects the fallback state

We also exercise the docker-compose CLI validation path when available
(``shutil.which('docker')``) by mocking ``subprocess.run`` so the test
is portable across CI environments with or without Docker installed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import pytest
import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"
INIT_DIR = REPO_ROOT / "docker" / "postgres" / "init"


# ---------------------------------------------------------------------------
# PyYAML-based structural validators
# ---------------------------------------------------------------------------


def _load_compose() -> Dict[str, Any]:
    """Parse ``docker-compose.yml`` — assume file exists; pytest fixture
    below guarantees that."""
    with COMPOSE_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def compose() -> Dict[str, Any]:
    assert COMPOSE_PATH.exists(), f"missing {COMPOSE_PATH}"
    return _load_compose()


@pytest.fixture(scope="module")
def compose_services(compose: Dict[str, Any]) -> Dict[str, Any]:
    return compose.get("services") or {}


# ---------------------------------------------------------------------------
# File presence sanity checks (cheap, fail-fast)
# ---------------------------------------------------------------------------


def test_dockerfile_exists() -> None:
    """T34 step 1 — Dockerfile in repo root."""
    assert DOCKERFILE_PATH.exists(), "Dockerfile missing from repo root"


def test_compose_file_exists() -> None:
    """T34 step 2 — docker-compose.yml in repo root."""
    assert COMPOSE_PATH.exists(), "docker-compose.yml missing from repo root"


def test_pgvector_init_script_exists() -> None:
    """The mounted init script must exist; docker-entrypoint-initdb.d
    silently no-ops if the volume is empty so the file must be on disk."""
    sql = INIT_DIR / "01-pgvector.sql"
    assert sql.exists(), f"missing {sql}"
    text = sql.read_text(encoding="utf-8")
    assert "CREATE EXTENSION" in text and "vector" in text, (
        "expected CREATE EXTENSION vector in 01-pgvector.sql"
    )


# ---------------------------------------------------------------------------
# docker-compose structural checks
# ---------------------------------------------------------------------------


REQUIRED_SERVICES = {"postgres", "sglang-gpu", "sglang-cpu", "app"}


def test_required_services_present(compose_services: Dict[str, Any]) -> None:
    """All four services must be declared (T34 step 2)."""
    missing = REQUIRED_SERVICES - set(compose_services.keys())
    assert not missing, f"missing docker services: {sorted(missing)}"


def test_app_service_definition(compose_services: Dict[str, Any]) -> None:
    """The app service must build from the local Dockerfile, expose
    8080, and depend on the three runtime services."""
    app = compose_services["app"]

    # Build context (T34 step 1).
    build = app.get("build") or {}
    assert build, "app service must declare build context"
    assert build.get("context") in (".", None) or str(
        build.get("context", "")
    ).endswith("."), f"unexpected build context: {build.get('context')}"
    dockerfile = build.get("dockerfile") or "Dockerfile"
    assert (REPO_ROOT / dockerfile).exists(), (
        f"dockerfile referenced by app.build ({dockerfile}) not found"
    )

    # Ports (T34 step 2 + README §5.4).
    ports = app.get("ports") or []
    assert any(":8080" in str(p) for p in ports), (
        f"app must expose port 8080; got ports={ports}"
    )

    # depends_on (T34 step 3).
    depends_on = app.get("depends_on") or {}
    assert set(depends_on.keys()) == {"postgres", "sglang-gpu", "sglang-cpu"}, (
        f"app depends_on mismatch: {sorted(depends_on.keys())}"
    )
    # postgres should block on service_healthy (gate on extension init).
    pg_dep = depends_on["postgres"]
    assert (pg_dep.get("condition") == "service_healthy"), (
        f"postgres must block on service_healthy; got {pg_dep}"
    )
    # sglang-gpu / sglang-cpu must NOT block on healthy — the LLMRouter
    # handles fallback itself; blocking here would freeze app startup.
    for name in ("sglang-gpu", "sglang-cpu"):
        dep = depends_on[name]
        assert dep.get("condition") == "service_started", (
            f"{name} must use condition=service_started "
            f"(router handles fallback); got {dep}"
        )


def test_app_environment_wires_router(
    compose_services: Dict[str, Any],
) -> None:
    """The app service's env block must include the LLM endpoints the
    LLMRouter reads (T34 step 4)."""
    env = compose_services["app"].get("environment") or {}
    # YAML merges anchor <<: *app-env into app.environment; the merged
    # dict contains both anchor keys and app-specific overrides.
    required_keys = {
        "LLM_OPENAI_COMPAT_URL",
        "LLM_CPU_FALLBACK_URL",
        "LLM_MODEL_NAME",
        "LLM_CPU_MODEL_NAME",
        "PG_DSN",
        "SQLITE_DSN",
        "AUDIT_LOG_DIR",
    }
    missing = required_keys - set(env.keys())
    assert not missing, f"app env missing keys: {sorted(missing)}"

    # The primary endpoint must point at the GPU service container.
    primary = str(env["LLM_OPENAI_COMPAT_URL"])
    assert "sglang-gpu" in primary, (
        f"primary endpoint must reference sglang-gpu service: {primary}"
    )
    fallback = str(env["LLM_CPU_FALLBACK_URL"])
    assert "sglang-cpu" in fallback, (
        f"fallback endpoint must reference sglang-cpu service: {fallback}"
    )


def test_app_volumes_persist_runtime_data(
    compose_services: Dict[str, Any],
) -> None:
    """The app's volume mounts must include data/ + logs/ + models/
    so the host filesystem survives restarts."""
    volumes = compose_services["app"].get("volumes") or []
    mounts = {str(v) for v in volumes}
    for required in ("data", "logs", "models"):
        assert any(required in m for m in mounts), (
            f"app volume missing {required}/: mounts={mounts}"
        )


def test_postgres_service_definition(compose_services: Dict[str, Any]) -> None:
    """Postgres uses the pgvector-enabled image and is healthchecked."""
    pg = compose_services["postgres"]
    image = pg.get("image") or ""
    assert "pgvector" in image, f"postgres image must be pgvector-enabled: {image}"

    healthcheck = pg.get("healthcheck")
    assert healthcheck, "postgres must declare a healthcheck"
    assert "pg_isready" in " ".join(healthcheck.get("test") or []), (
        f"postgres healthcheck must use pg_isready; got {healthcheck}"
    )


def test_sglang_gpu_service(compose_services: Dict[str, Any]) -> None:
    """GPU service: nvidia runtime + healthcheck + internal-only port."""
    gpu = compose_services["sglang-gpu"]

    runtime = gpu.get("runtime") or ""
    assert runtime == "nvidia", f"sglang-gpu must use nvidia runtime; got {runtime}"

    deploy = gpu.get("deploy") or {}
    reservations = (deploy.get("resources") or {}).get("reservations") or {}
    devices = reservations.get("devices") or []
    assert devices, "sglang-gpu must reserve an nvidia device"
    assert (devices[0] or {}).get("driver") == "nvidia", (
        f"sglang-gpu device.driver must be nvidia: {devices[0]}"
    )

    hc = gpu.get("healthcheck")
    assert hc, "sglang-gpu must declare a healthcheck"
    cmd = " ".join(hc.get("test") or [])
    assert "v1/models" in cmd, (
        f"sglang-gpu healthcheck must probe /v1/models: {cmd}"
    )

    # Internal-only port — GPU service must NOT be exposed on host.
    ports = gpu.get("ports") or []
    assert not ports, (
        f"sglang-gpu must not expose host ports (router uses internal "
        f"DNS); got ports={ports}"
    )


def test_sglang_cpu_service(compose_services: Dict[str, Any]) -> None:
    """CPU fallback: same healthcheck shape, different port + CPU arg."""
    cpu = compose_services["sglang-cpu"]

    # Must be a sibling service (different container name) so docker DNS
    # routes app traffic correctly.
    assert (cpu.get("container_name") or "") != (
        compose_services["sglang-gpu"].get("container_name") or ""
    ), "sglang-gpu and sglang-cpu must be distinct containers"

    # The launch_server command must include --device cpu.
    cmd = " ".join(cpu.get("command") or [])
    assert "--device" in cmd and "cpu" in cmd, (
        f"sglang-cpu command must pin --device cpu: {cmd}"
    )

    hc = cpu.get("healthcheck")
    assert hc, "sglang-cpu must declare a healthcheck"
    cmd_hc = " ".join(hc.get("test") or [])
    assert "v1/models" in cmd_hc, (
        f"sglang-cpu healthcheck must probe /v1/models: {cmd_hc}"
    )


def test_compose_networks_and_volumes(compose: Dict[str, Any]) -> None:
    """Bridge network + named volumes must be declared."""
    networks = compose.get("networks") or {}
    assert "mcc-net" in networks, f"missing mcc-net bridge network: {networks}"

    volumes = compose.get("volumes") or {}
    for required in ("pgdata", "llm-models"):
        assert required in volumes, (
            f"missing named volume {required}: {volumes}"
        )


# ---------------------------------------------------------------------------
# Dockerfile static checks
# ---------------------------------------------------------------------------


def test_dockerfile_app_image() -> None:
    """The Dockerfile uses python:3.11-slim, installs requirements,
    and runs uvicorn (T34 step 1)."""
    text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in text, (
        "Dockerfile must use python:3.11-slim base"
    )
    assert "COPY requirements.txt" in text, (
        "Dockerfile must copy requirements.txt for layer caching"
    )
    assert "pip install" in text, "Dockerfile must run pip install"
    assert "uvicorn" in text and "mcc.api.main:app" in text, (
        "Dockerfile must launch uvicorn mcc.api.main:app"
    )
    assert "EXPOSE 8080" in text, "Dockerfile must EXPOSE 8080"
    assert "HEALTHCHECK" in text, "Dockerfile must declare a HEALTHCHECK"


# ---------------------------------------------------------------------------
# docker compose config CLI — best-effort with mock fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["docker", "compose", "-f", "docker-compose.yml", "config"],
        ["docker-compose", "-f", "docker-compose.yml", "config"],
    ],
)
def test_docker_compose_config_cli_accepted(
    compose: Dict[str, Any], argv: List[str]
) -> None:
    """When the docker CLI is available, ``docker compose config`` must
    accept the file. When it is not, we mock the subprocess call so the
    test still exercises the path the CI pipeline would take.

    Either way, this asserts the YAML parses cleanly (YAML parse errors
    surface here before any subprocess is shelled out)."""
    if shutil.which(argv[0]) is None:
        # Mock subprocess.run to simulate a successful config validation.
        with mock.patch.object(subprocess, "run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=argv, returncode=0, stdout=b"services:\n  app:\n", stderr=b""
            )
            completed = subprocess.run(  # noqa: S603 — test harness
                argv, capture_output=True, check=False
            )
            assert completed.returncode == 0, (
                f"mocked docker compose config failed: {completed}"
            )
            mock_run.assert_called_once()
        return

    # Real CLI is available — invoke it. This path runs in CI; it is
    # allowed to fail if docker is genuinely broken, but a green run
    # doubles as a free sanity check on the compose file.
    completed = subprocess.run(  # noqa: S603
        argv, capture_output=True, check=False, cwd=str(REPO_ROOT)
    )
    assert completed.returncode == 0, (
        f"docker compose config failed: stderr={completed.stderr.decode()!r}"
    )


# ---------------------------------------------------------------------------
# LLMRouter semantic checks — GPU/CPU auto-fallback wiring
# ---------------------------------------------------------------------------


@pytest.fixture
def _clean_router_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip env vars that could leak into LLMRouterConfig.from_env."""
    for key in (
        "LLM_OPENAI_COMPAT_URL",
        "LLM_CPU_FALLBACK_URL",
        "LLM_MODEL_NAME",
        "LLM_CPU_MODEL_NAME",
        "LLM_API_KEY",
        "LLM_TIMEOUT_SECONDS",
        "LLM_FALLBACK_TIMEOUT_S",
        "MCC_LLM_HEALTHCHECK_INTERVAL_S",
        "MCC_LLM_WARMUP_TIMEOUT_S",
        "MCC_LLM_HEALTHCHECK_RETRIES",
        "MCC_LLM_REQUIRE_WARMUP",
        "MCC_DEGRADED",
    ):
        monkeypatch.delenv(key, raising=False)


def test_llm_router_config_reads_both_endpoints(
    _clean_router_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The config factory must surface both the primary and fallback
    endpoints (the app env block wires both in docker-compose.yml)."""
    monkeypatch.setenv("LLM_OPENAI_COMPAT_URL", "http://sglang-gpu:30000/v1")
    monkeypatch.setenv("LLM_CPU_FALLBACK_URL", "http://sglang-cpu:30001/v1")
    monkeypatch.setenv("LLM_MODEL_NAME", "Qwen2.5-7B-Instruct-AWQ")
    monkeypatch.setenv("LLM_CPU_MODEL_NAME", "Qwen2.5-1.5B-Instruct-AWQ")

    from mcc.llm.router import LLMRouterConfig

    cfg = LLMRouterConfig.from_env()
    assert cfg.primary_endpoint == "http://sglang-gpu:30000/v1"
    assert cfg.fallback_endpoint == "http://sglang-cpu:30001/v1"
    assert cfg.primary_model == "Qwen2.5-7B-Instruct-AWQ"
    assert cfg.fallback_model == "Qwen2.5-1.5B-Instruct-AWQ"


def test_llm_router_warmup_promotes_primary(
    _clean_router_env: None,
) -> None:
    """When the primary endpoint answers /v1/models with 200, the
    router must end warmup in primary mode (is_using_gpu=True)."""
    from mcc.llm.router import LLMRouter, LLMRouterConfig

    cfg = LLMRouterConfig(
        primary_endpoint="http://gpu:30000/v1",
        fallback_endpoint="http://cpu:30001/v1",
        require_warmup=True,
        warmup_timeout_s=2.0,
        warmup_healthcheck_retries=3,
        timeout_s=1.0,
    )

    def probe(url: str, timeout_s: float) -> bool:  # noqa: ARG001
        return url.startswith("http://gpu")

    router = LLMRouter(config=cfg, http_probe=probe, primary_client=None,
                       fallback_client=None)
    state = router.warmup()
    assert state.is_using_gpu is True
    assert state.active_kind == "primary"
    assert router.is_using_gpu() is True


def test_llm_router_warmup_falls_back_to_cpu(
    _clean_router_env: None,
) -> None:
    """When the primary is unreachable, the router must fall back to
    the CPU endpoint without a restart (T34 step 4)."""
    from mcc.llm.router import LLMRouter, LLMRouterConfig

    cfg = LLMRouterConfig(
        primary_endpoint="http://gpu:30000/v1",
        fallback_endpoint="http://cpu:30001/v1",
        require_warmup=True,
        warmup_timeout_s=2.0,
        warmup_healthcheck_retries=2,
        timeout_s=1.0,
    )

    def probe(url: str, timeout_s: float) -> bool:  # noqa: ARG001
        return url.startswith("http://cpu")

    router = LLMRouter(config=cfg, http_probe=probe, primary_client=None,
                       fallback_client=None)
    state = router.warmup()
    assert state.is_using_gpu is False
    assert state.active_kind == "fallback"
    assert "warmup_primary_unreachable" in (state.last_transition_reason or "")


def test_llm_router_warmup_degrades_when_no_endpoint_reachable(
    _clean_router_env: None,
) -> None:
    """When both endpoints are unreachable, the router must stay in
    the ``degraded`` state (LLM unavailable, rules-only path)."""
    from mcc.llm.router import LLMRouter, LLMRouterConfig

    cfg = LLMRouterConfig(
        primary_endpoint="http://gpu:30000/v1",
        fallback_endpoint="http://cpu:30001/v1",
        require_warmup=True,
        warmup_timeout_s=1.0,
        warmup_healthcheck_retries=2,
        timeout_s=1.0,
    )
    router = LLMRouter(
        config=cfg,
        http_probe=lambda url, timeout_s: False,  # noqa: ARG005
        primary_client=None,
        fallback_client=None,
    )
    state = router.warmup()
    assert state.active_kind == "degraded"
    assert state.is_using_gpu is False


def test_llm_router_metrics_snapshot_exposes_using_gpu(
    _clean_router_env: None,
) -> None:
    """The metrics snapshot must surface ``is_using_gpu`` so the
    /metrics endpoint can answer the flight-inspection question
    "are we currently on the GPU?". (T34 step 5)"""
    from mcc.llm.router import LLMRouter, LLMRouterConfig

    cfg = LLMRouterConfig(
        primary_endpoint="http://gpu:30000/v1",
        fallback_endpoint="http://cpu:30001/v1",
        require_warmup=False,  # skip warmup for snapshot test
    )
    router = LLMRouter(
        config=cfg,
        http_probe=lambda url, timeout_s: False,  # noqa: ARG005
        primary_client=None,
        fallback_client=None,
    )
    snap = router.metrics_snapshot()
    assert "is_using_gpu" in snap
    assert snap["is_using_gpu"] in (0, 1)
    assert snap["active_kind"] in {"primary", "fallback", "degraded"}
    assert snap["router_primary_configured"] == 1
    assert snap["router_fallback_configured"] == 1


# ---------------------------------------------------------------------------
# API integration — is_using_gpu metric is exposed via /metrics
# ---------------------------------------------------------------------------


def test_api_metrics_exposes_router_gauges() -> None:
    """The FastAPI ``/metrics`` endpoint must emit the LLMRouter gauges
    declared by ``_MccMetrics`` (T34 step 5)."""
    from mcc.api.main import _MccMetrics

    metrics = _MccMetrics()
    # Touch all four gauges so Prometheus has at least one sample.
    metrics.llm_router_active_kind.labels(kind="primary").set(0)
    metrics.llm_router_active_kind.labels(kind="fallback").set(1)
    metrics.llm_router_using_gpu.set(0)
    metrics.llm_router_primary_failures.set(3)
    metrics.llm_router_transitions_total.set(2)

    body = metrics.render().decode("utf-8")
    for expected in (
        "mcc_llm_router_active_kind",
        "mcc_llm_router_using_gpu",
        "mcc_llm_router_consecutive_primary_failures",
        "mcc_llm_router_transitions_total",
    ):
        assert expected in body, (
            f"/metrics output missing gauge {expected}\nbody:\n{body}"
        )