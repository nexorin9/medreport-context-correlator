"""Tests for M4 model-version + prompt-template diff retention (T33).

Covers:

* :class:`AuditPolicy` carries the full ``model_name`` / ``model_version`` /
  ``prompt_template_version`` / ``output_schema_version`` / ``quantization``
  / ``endpoint`` / ``expected_token_usage`` triple.
* :func:`make_llm_output_event` populates the full triple from the
  constructor kwargs (no silently-None version fields on LLM events).
* :class:`mcc.llm.client.SglangClient` reads the active spec from
  :mod:`mcc.config.model_registry` and propagates the version triple into
  :class:`LlmCallResult` on every successful call.
* :class:`mcc.audit.version_search.find_events_by_version` filters audit
  events by exact-match version triple + pagination.
* :class:`mcc.audit.version_search.diff_sessions_by_version` produces a
  structured diff between two clinical sessions.
* :class:`mcc.config.model_registry.ModelRegistry` keeps an append-only
  version-history ledger on every ``set_active`` / ``register`` /
  ``append_history`` call.
* ``mcc model-history`` Typer CLI: ``list`` / ``find`` / ``diff``
  subcommands render JSON / table / markdown.
* FastAPI ``GET /audit/model-version`` and ``GET /audit/model-diff``
  routes work end-to-end.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mcc.audit import (
    AuditEvent,
    AuditPolicy,
    VersionQuery,
    diff_sessions_by_version,
    find_events_by_version,
    make_llm_output_event,
    make_query_event,
)
from mcc.audit.sm3_chain import AuditChain
from mcc.cli.main import app as cli_app
from mcc.config.model_registry import (
    ModelRegistry,
    VersionHistoryEntry,
    get_registry,
    reset_registry_for_tests,
)
from mcc.llm.client import (
    LlmCallResult,
    SglangClient,
    SglangClientConfig,
    _resolve_version_metadata,
)


# ---------------------------------------------------------------------------
# Fixtures + helpers
# ---------------------------------------------------------------------------


def _build_chain(tmp_path: Path) -> tuple[AuditChain, List[AuditEvent]]:
    """Build a small synthetic chain with versioned LLM events."""
    chain = AuditChain(log_dir=tmp_path)
    base = datetime(2026, 7, 1, tzinfo=timezone.utc)

    # Session A: Qwen-7B-AWQ v1.0.0
    chain.append(
        make_query_event(
            event_id="q-A1",
            patient_id="P-001",
            query_text="近三年 HbA1c 变化",
            session_id="sess-A",
        )
    )
    chain.append(
        make_llm_output_event(
            event_id="llm-A1",
            patient_id="P-001",
            session_id="sess-A",
            summary_text="HbA1c 持续上升。",
            referenced_chunk_ids=["chunk-A1", "chunk-A2"],
            prompt_template_version="v1.0.0",
            output_schema_version="v1.0.0",
            model_name="Qwen2.5-7B-Instruct-AWQ",
            model_version="Qwen2.5-7B-Instruct-1M-2025-08",
            endpoint="http://localhost:30000/v1",
            quantization="AWQ",
            expected_token_usage=8192,
            latency_ms=240,
        )
    )

    # Session B: same model, prompt bumped to v1.1.0
    chain.append(
        make_query_event(
            event_id="q-B1",
            patient_id="P-001",
            query_text="近三年 HbA1c 变化",
            session_id="sess-B",
        )
    )
    chain.append(
        make_llm_output_event(
            event_id="llm-B1",
            patient_id="P-001",
            session_id="sess-B",
            summary_text="HbA1c 持续上升（提示词 v1.1.0 后）。",
            referenced_chunk_ids=["chunk-A1", "chunk-B1"],
            prompt_template_version="v1.1.0",
            output_schema_version="v1.0.0",
            model_name="Qwen2.5-7B-Instruct-AWQ",
            model_version="Qwen2.5-7B-Instruct-1M-2025-08",
            endpoint="http://localhost:30000/v1",
            quantization="AWQ",
            expected_token_usage=8192,
            latency_ms=320,
        )
    )
    return chain, list(chain.iter_events())


# ---------------------------------------------------------------------------
# AuditPolicy + make_llm_output_event surface
# ---------------------------------------------------------------------------


def test_audit_policy_carries_full_version_triple() -> None:
    policy = AuditPolicy(
        model_name="Qwen2.5-7B-Instruct-AWQ",
        model_version="Qwen2.5-7B-Instruct-1M-2025-08",
        prompt_template_version="v1.0.0",
        output_schema_version="v1.0.0",
        quantization="AWQ",
        endpoint="http://localhost:30000/v1",
        expected_token_usage=8192,
    )
    assert policy.model_name == "Qwen2.5-7B-Instruct-AWQ"
    assert policy.model_version == "Qwen2.5-7B-Instruct-1M-2025-08"
    assert policy.prompt_template_version == "v1.0.0"
    assert policy.output_schema_version == "v1.0.0"
    assert policy.quantization == "AWQ"
    assert policy.endpoint == "http://localhost:30000/v1"
    assert policy.expected_token_usage == 8192


def test_make_llm_output_event_populates_full_version_triple() -> None:
    event = make_llm_output_event(
        event_id="llm-x",
        patient_id="P-001",
        summary_text="summary",
        referenced_chunk_ids=["c-1"],
        prompt_template_version="v1.0.0",
        output_schema_version="v1.0.0",
        model_name="Qwen2.5-7B-Instruct-AWQ",
        model_version="Qwen2.5-7B-Instruct-1M-2025-08",
        endpoint="http://localhost:30000/v1",
        quantization="AWQ",
        expected_token_usage=8192,
        latency_ms=42,
    )
    assert event.policy is not None
    assert event.policy.model_name == "Qwen2.5-7B-Instruct-AWQ"
    assert event.policy.model_version == "Qwen2.5-7B-Instruct-1M-2025-08"
    assert event.policy.prompt_template_version == "v1.0.0"
    assert event.policy.output_schema_version == "v1.0.0"
    assert event.policy.quantization == "AWQ"
    assert event.policy.expected_token_usage == 8192


# ---------------------------------------------------------------------------
# LLM client injects version metadata from the registry
# ---------------------------------------------------------------------------


@pytest.fixture()
def fresh_registry(monkeypatch: pytest.MonkeyPatch):
    """Reset the singleton registry so each test sees a clean slate."""
    reset_registry_for_tests()
    registry = get_registry()
    yield registry
    reset_registry_for_tests()


def _ok_body(content: str = "summary") -> Dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "Qwen2.5-7B-Instruct-AWQ",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }


def _transport_with(body: Dict[str, Any]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=json.dumps(body).encode("utf-8"),
            headers={"content-type": "application/json"},
        )
    return httpx.MockTransport(handler)


def test_llm_call_result_carries_version_metadata_from_registry(
    fresh_registry: ModelRegistry,
) -> None:
    """SglangClient must inject the version triple from the active registry."""
    cfg = SglangClientConfig(
        endpoint="http://mock-llm/v1",
        model_name="Qwen2.5-7B-Instruct-AWQ",
        api_key="",
        timeout_s=2.0,
        max_retries=0,
        fallback_endpoint=None,
        force_degraded=False,
    )
    client = SglangClient(config=cfg, transport=_transport_with(_ok_body()))
    result: LlmCallResult = client.chat(messages=[{"role": "user", "content": "hi"}])
    assert result.degraded is False
    assert result.prompt_template_version == "v1.0.0"
    assert result.output_schema_version == "v1.0.0"
    assert result.model_version == "Qwen2.5-7B-Instruct-1M-2025-08"
    assert result.quantization == "AWQ"
    assert result.expected_token_usage == 8192


def test_resolve_version_metadata_falls_back_to_none_when_registry_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone clients (e.g. snapshot-regression mocks) get None fields."""
    monkeypatch.setattr("mcc.llm.client._get_registry", None)
    meta = _resolve_version_metadata(declared_model="mock-llm")
    assert meta["prompt_template_version"] is None
    assert meta["output_schema_version"] is None
    assert meta["model_version"] is None


def test_resolve_version_metadata_uses_active_spec() -> None:
    meta = _resolve_version_metadata(declared_model="Qwen2.5-7B-Instruct-AWQ")
    assert meta["prompt_template_version"] == "v1.0.0"
    assert meta["model_version"] == "Qwen2.5-7B-Instruct-1M-2025-08"


def test_resolve_version_metadata_falls_back_to_declared_model() -> None:
    """If the LLM response advertises a different model, look it up in the registry."""
    meta = _resolve_version_metadata(declared_model="Qwen2.5-1.5B-Instruct-AWQ")
    assert meta["prompt_template_version"] == "v1.0.0"
    assert meta["model_version"] == "Qwen2.5-1.5B-Instruct-2025-05"


# ---------------------------------------------------------------------------
# ModelRegistry version-history ledger
# ---------------------------------------------------------------------------


def test_registry_version_history_is_append_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mcc.config.model_registry._REGISTRY", None)
    registry = ModelRegistry()
    initial_len = len(registry.version_history())
    assert initial_len == 1  # bootstrap entry

    # Flip versions and re-register; ledger grows.
    registry.set_active(
        prompt_template_version="v1.1.0",
        actor="ops",
        note="bump prompt",
    )
    registry.append_history(actor="ops-cli", note="manual snapshot")

    history = registry.version_history()
    assert len(history) >= initial_len + 2
    # Bootstrap entry must remain at the front (no mutation).
    assert history[0]["actor"] == "init"
    # Latest entry reflects the appended triple.
    last = history[-1]
    assert last["actor"] == "ops-cli"
    assert last["prompt_template_version"] == "v1.1.0"


def test_registry_history_at_finds_most_recent_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mcc.config.model_registry._REGISTRY", None)
    registry = ModelRegistry()
    registry.append_history(actor="ops-cli", note="second")
    entry = registry.find_history_at("2099-01-01T00:00:00Z")
    assert entry is not None
    assert entry["actor"] == "ops-cli"

    # Timestamp strictly before the bootstrap returns no match.
    assert registry.find_history_at("2000-01-01T00:00:00Z") is None

    # No match for empty string.
    assert registry.find_history_at("") is None


def test_registry_to_snapshot_includes_history(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mcc.config.model_registry._REGISTRY", None)
    registry = ModelRegistry()
    registry.append_history(actor="ops-cli", note="snap")
    snap = registry.to_snapshot()
    assert snap.active_model
    assert snap.version_history
    assert snap.version_history[-1]["actor"] == "ops-cli"


def test_version_history_entry_dataclass_is_immutable() -> None:
    entry = VersionHistoryEntry(
        recorded_at="2026-07-11T00:00:00Z",
        model_name="Qwen2.5-7B-Instruct-AWQ",
        model_version="Qwen2.5-7B-Instruct-1M-2025-08",
        prompt_template_version="v1.0.0",
        output_schema_version="v1.0.0",
    )
    # frozen dataclass — mutating raises.
    with pytest.raises(Exception):
        entry.prompt_template_version = "v2.0.0"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# version_search.find_events_by_version
# ---------------------------------------------------------------------------


def test_find_events_by_version_filters_by_prompt_version(
    tmp_path: Path,
) -> None:
    chain, _ = _build_chain(tmp_path)
    q = VersionQuery(prompt_template_version="v1.0.0")
    result = find_events_by_version(chain, q)
    assert result.total == 1
    assert result.events[0]["event_id"] == "llm-A1"


def test_find_events_by_version_filters_by_model_version(
    tmp_path: Path,
) -> None:
    chain, _ = _build_chain(tmp_path)
    q = VersionQuery(
        model_name="Qwen2.5-7B-Instruct-AWQ",
        model_version="Qwen2.5-7B-Instruct-1M-2025-08",
    )
    result = find_events_by_version(chain, q)
    assert result.total == 2  # both sessions use the same model version


def test_find_events_by_version_no_match_returns_zero(
    tmp_path: Path,
) -> None:
    chain, _ = _build_chain(tmp_path)
    q = VersionQuery(prompt_template_version="v9.9.9")
    result = find_events_by_version(chain, q)
    assert result.total == 0
    assert result.events == []


def test_find_events_by_version_pagination(tmp_path: Path) -> None:
    chain = AuditChain(log_dir=tmp_path)
    for i in range(5):
        chain.append(
            make_llm_output_event(
                event_id=f"llm-{i}",
                patient_id="P-001",
                summary_text=f"summary-{i}",
                referenced_chunk_ids=[f"chunk-{i}"],
                prompt_template_version="v1.0.0",
                output_schema_version="v1.0.0",
                model_name="Qwen2.5-7B-Instruct-AWQ",
            )
        )
    page1 = find_events_by_version(
        chain, VersionQuery(prompt_template_version="v1.0.0", page=1, page_size=2)
    )
    page2 = find_events_by_version(
        chain, VersionQuery(prompt_template_version="v1.0.0", page=2, page_size=2)
    )
    page3 = find_events_by_version(
        chain, VersionQuery(prompt_template_version="v1.0.0", page=3, page_size=2)
    )
    assert page1.total == 5
    assert len(page1.events) == 2
    assert len(page2.events) == 2
    assert len(page3.events) == 1
    assert page3.page_count == 3


def test_find_events_by_version_envelope_has_disclaimer(
    tmp_path: Path,
) -> None:
    chain, _ = _build_chain(tmp_path)
    result = find_events_by_version(chain, VersionQuery())
    payload = result.to_dict()
    assert payload["disclaimer"] == "本输出为信息汇总参考，不构成诊断建议。"
    assert payload["watermark"] == "ai_summary=true"


# ---------------------------------------------------------------------------
# diff_sessions_by_version
# ---------------------------------------------------------------------------


def test_diff_sessions_by_version_reports_prompt_change(tmp_path: Path) -> None:
    chain, _ = _build_chain(tmp_path)
    diff = diff_sessions_by_version(chain, left_session="sess-A", right_session="sess-B")
    assert diff["policy"]["left"]["prompt_template_version"] == "v1.0.0"
    assert diff["policy"]["right"]["prompt_template_version"] == "v1.1.0"
    assert diff["policy"]["left"]["model_version"] == \
        diff["policy"]["right"]["model_version"]
    # chunk-A1 is shared; chunk-A2 only on A, chunk-B1 only on B
    assert "chunk-A1" in diff["chunk_ids"]["both"]
    assert "chunk-A2" in diff["chunk_ids"]["left_only"]
    assert "chunk-B1" in diff["chunk_ids"]["right_only"]


def test_diff_sessions_by_version_warns_on_unknown_session(tmp_path: Path) -> None:
    chain, _ = _build_chain(tmp_path)
    diff = diff_sessions_by_version(
        chain, left_session="sess-A", right_session="sess-MISSING",
    )
    assert any("sess-MISSING" in w for w in diff["warnings"])


def test_diff_sessions_by_version_envelope_has_disclaimer(tmp_path: Path) -> None:
    chain, _ = _build_chain(tmp_path)
    diff = diff_sessions_by_version(chain, left_session="sess-A", right_session="sess-B")
    assert diff["disclaimer"] == "本输出为信息汇总参考，不构成诊断建议。"
    assert diff["watermark"] == "ai_summary=true"


# ---------------------------------------------------------------------------
# model-history CLI
# ---------------------------------------------------------------------------


def test_model_history_cli_list_json(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_registry_for_tests()
    runner = CliRunner()
    result = runner.invoke(cli_app, ["model-history", "list", "--format", "json"])
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert "registry_active" in payload
    assert "version_history" in payload
    reset_registry_for_tests()


def test_model_history_cli_list_table(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_registry_for_tests()
    runner = CliRunner()
    result = runner.invoke(cli_app, ["model-history", "list", "--format", "table"])
    assert result.exit_code == 0, result.stdout
    assert "model_name" in result.stdout
    assert "prompt_v" in result.stdout
    reset_registry_for_tests()


def test_model_history_cli_diff_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _build_chain(tmp_path)
    monkeypatch.chdir(tmp_path)
    reset_registry_for_tests()
    runner = CliRunner()
    result = runner.invoke(
        cli_app,
        [
            "model-history", "diff",
            "--left-session", "sess-A",
            "--right-session", "sess-B",
            "--audit-dir", str(tmp_path),
            "--format", "json",
            "--actor", "test-reviewer",
        ],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["policy"]["left"]["prompt_template_version"] == "v1.0.0"
    assert payload["policy"]["right"]["prompt_template_version"] == "v1.1.0"
    # Registry ledger got an extra "model-history-diff" entry.
    history = get_registry().version_history()
    assert any(h.get("actor") == "test-reviewer" for h in history)
    reset_registry_for_tests()


def test_model_history_cli_find_returns_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_registry_for_tests()
    registry = get_registry()
    registry.append_history(actor="snapshot", note="manual")
    runner = CliRunner()
    result = runner.invoke(
        cli_app, ["model-history", "find", "--at", "2099-01-01T00:00:00Z"]
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["entry"]["actor"] == "snapshot"
    reset_registry_for_tests()


# ---------------------------------------------------------------------------
# FastAPI routes
# ---------------------------------------------------------------------------


@pytest.fixture()
def api_chain(tmp_path: Path) -> AuditChain:
    chain, _ = _build_chain(tmp_path)
    return chain


@pytest.fixture()
def client(api_chain: AuditChain) -> TestClient:
    """FastAPI test client with a fresh audit chain wired into app.state."""
    from mcc.api.main import create_app

    app = create_app()
    app.state.audit_chain = api_chain
    return TestClient(app)


def test_audit_model_version_route_filters_by_prompt(client: TestClient) -> None:
    resp = client.get(
        "/audit/model-version",
        params={"prompt_template_version": "v1.0.0"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total"] == 1
    assert body["events"][0]["event_id"] == "llm-A1"
    assert body["disclaimer"] == "本输出为信息汇总参考，不构成诊断建议。"


def test_audit_model_version_route_filters_by_model_version(client: TestClient) -> None:
    resp = client.get(
        "/audit/model-version",
        params={
            "model_name": "Qwen2.5-7B-Instruct-AWQ",
            "model_version": "Qwen2.5-7B-Instruct-1M-2025-08",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2


def test_audit_model_diff_route_returns_diff(client: TestClient) -> None:
    resp = client.get(
        "/audit/model-diff",
        params={"left_session": "sess-A", "right_session": "sess-B", "actor": "api-tester"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["policy"]["left"]["prompt_template_version"] == "v1.0.0"
    assert body["policy"]["right"]["prompt_template_version"] == "v1.1.0"
    assert "chunk-A1" in body["chunk_ids"]["both"]


def test_audit_model_diff_route_warns_on_missing_session(client: TestClient) -> None:
    resp = client.get(
        "/audit/model-diff",
        params={"left_session": "sess-A", "right_session": "missing"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert any("missing" in w for w in body["warnings"])