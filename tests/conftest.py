"""Shared pytest fixtures for the MedReport Context Correlator test-suite.

Each fixture is intentionally cheap (no network, no real LLM, no real DB) so
the suite stays fast and deterministic on developer machines and in CI.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest


# ---------------------------------------------------------------------------
# Project root discovery
# ---------------------------------------------------------------------------


def _find_project_root(start: Path) -> Path:
    """Walk upward until we find pyproject.toml with the project name."""
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").is_file():
            return p
    return start


PROJECT_ROOT = _find_project_root(Path(__file__).resolve().parent)
SRC_PATH = PROJECT_ROOT / "src"


# ---------------------------------------------------------------------------
# Path fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute path to the project subdirectory (where pyproject.toml lives)."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def src_path() -> Path:
    """Absolute path to the src/ directory; tests can sys.path.extend if needed."""
    return SRC_PATH


@pytest.fixture()
def tmp_data_dir() -> Iterator[Path]:
    """Provide an isolated temporary directory mimicking ./data/.

    The directory is auto-cleaned at the end of each test. Use it for
    AuditEvent chain files, SQLite DBs, vector-store scratch, and bundle
    caches so tests never touch the developer's real ``./data``.
    """
    tmp = Path(tempfile.mkdtemp(prefix="mcc_test_data_"))
    try:
        (tmp / "audit").mkdir(parents=True, exist_ok=True)
        (tmp / "bundle_cache").mkdir(parents=True, exist_ok=True)
        (tmp / "embedder").mkdir(parents=True, exist_ok=True)
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Environment overrides — make tests deterministic regardless of .env
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_env(tmp_data_dir: Path) -> Iterator[None]:
    """Force every test to use the temp data dir + degraded-mode by default.

    Individual tests can still override env vars after this fixture runs.
    """
    env_overrides = {
        "MCC_DEGRADED": "true",
        "MCC_LOG_LEVEL": "WARNING",
        "AUDIT_LOG_DIR": str(tmp_data_dir / "audit"),
        "EMBEDDING_MODEL_DIR": str(tmp_data_dir / "embedder"),
        "SQLITE_DSN": f"sqlite:///{tmp_data_dir / 'mcc.sqlite3'}",
        "REFERENCE_RANGE_SNAPSHOT_PATH": str(tmp_data_dir / "ref_snapshot.json"),
        "PROMPT_TEMPLATE_VERSION": "v1.0.0",
        "OUTPUT_SCHEMA_VERSION": "v1.0.0",
        "LLM_TIMEOUT_SECONDS": "5",
    }
    saved = {k: os.environ.get(k) for k in env_overrides}
    os.environ.update(env_overrides)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# samples/ placeholder so import paths resolve
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def samples_dir() -> Path:
    """Path to tests/samples/ — placeholder for fixtures used by ingest tests."""
    d = PROJECT_ROOT / "tests" / "samples"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# T17 mixed-ingest e2e fixtures
# ---------------------------------------------------------------------------


INGEST_MIXED_DIR = PROJECT_ROOT / "bench" / "fixtures" / "ingest_mixed"


def _read_fixture_bytes(path: Path) -> Any:
    """Read a fixture file in the right mode for its suffix.

    JSON → dict; .hl7 → str; everything else → raw bytes.
    """
    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix in {".hl7", ".txt"}:
        return path.read_text(encoding="utf-8")
    return path.read_bytes()


def _ensure_ingest_mixed_materialized() -> Path:
    """Rebuild the fixture set on disk if MANIFEST.json is missing/stale.

    The generator is idempotent (fixed seed), so re-running produces
    byte-identical files. Tests can always rely on the manifest being
    in sync with the files on disk.
    """
    import subprocess

    manifest = INGEST_MIXED_DIR / "MANIFEST.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            total = int(data.get("total_files", 0))
            if total > 0:
                all_present = all(
                    (INGEST_MIXED_DIR / f["path"]).exists()
                    for f in data.get("files", [])
                )
                if all_present:
                    return INGEST_MIXED_DIR
        except (json.JSONDecodeError, KeyError, ValueError):
            pass  # fall through to rebuild

    subprocess.run(
        ["python", str(INGEST_MIXED_DIR / "build_ingest_mixed.py")],
        check=True,
        cwd=str(PROJECT_ROOT),
    )
    return INGEST_MIXED_DIR


@pytest.fixture(scope="session")
def ingest_mixed_manifest() -> Dict[str, Any]:
    """Return the parsed ``MANIFEST.json`` describing the mixed fixture set."""
    _ensure_ingest_mixed_materialized()
    return json.loads((INGEST_MIXED_DIR / "MANIFEST.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def ingest_mixed_payloads(ingest_mixed_manifest: Dict[str, Any]) -> List[Any]:
    """Return the in-memory payloads for every file declared by the manifest.

    Order matches ``manifest['files']``. Binary files come back as raw
    bytes; JSON as parsed dicts; HL7 as text. This is exactly the shape
    ``ingest_batch`` accepts.
    """
    payloads: List[Any] = []
    for entry in ingest_mixed_manifest["files"]:
        path = INGEST_MIXED_DIR / entry["path"]
        payloads.append(_read_fixture_bytes(path))
    return payloads


@pytest.fixture()
def ingest_e2e_result(ingest_mixed_payloads: List[Any], tmp_data_dir: Path) -> Any:
    """Run ``ingest_batch`` over the mixed fixture set and return the IngestResult.

    Auto-uses a private audit cache under ``tmp_data_dir/audit/cache`` so
    concurrent test files don't pollute each other.
    """
    from datetime import datetime, timezone

    from mcc.ingest import (
        IngestAuditCache,
        build_default_router,
        ingest_batch,
        reset_default_cache_for_tests,
    )

    cache_dir = tmp_data_dir / "audit" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["AUDIT_LOG_DIR"] = str(tmp_data_dir / "audit")
    reset_default_cache_for_tests()

    cache = IngestAuditCache(cache_dir=cache_dir)
    result = ingest_batch(
        ingest_mixed_payloads,
        received_at=datetime(2024, 6, 1, 9, 0, tzinfo=timezone.utc),
        router=build_default_router(),
    )
    # Attach the cache so tests can inspect it without re-recording.
    result._e2e_cache = cache  # type: ignore[attr-defined]
    return result