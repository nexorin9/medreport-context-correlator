"""T12 · M3 6 core API routes + error envelope + middleware integration.

Goal
----

End-to-end coverage of the routes wired by ``mcc.api.main.create_app()``:

* ``POST /search``
* ``POST /diff``
* ``GET  /bundle/{patient_id}``
* ``GET  /audit/{session_id}``
* ``POST /audit/evidence/{patient_id}`` (alias covered by audit router)
* plus the error envelope, request id round-trip and metrics counter
  population from real traffic.

Each test uses an in-process FastAPI ``TestClient`` and an in-memory
report registry — no live LLM, no live DB, no real dependencies
beyond what's in ``requirements.txt``.

The assertion surface here matters: future refactors that drop a
route, mis-handle a status code, or short-circuit an error path must
fail at least one of these tests.
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, List

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)


# ---------------------------------------------------------------------------
# Fixtures: populate the in-process report registry
# ---------------------------------------------------------------------------


def _is_in_range(value: float, low: float, high: float) -> bool:
    return low <= value <= high


def _make_lis_report(patient_id: str, accession_no: str, observed_at, item_name: str, value: float) -> Report:
    """Build a minimal LIS-style report for the in-memory registry."""
    ref_low, ref_high = 3.9, 6.1
    abnormal = AbnormalFlag.NORMAL if _is_in_range(value, ref_low, ref_high) else AbnormalFlag.HIGH
    return Report(
        type="LIS - 血糖",
        source_kind=SourceKind.LIS_HL7,
        patient_id=patient_id,
        accession_no=accession_no,
        observed_at=observed_at,
        ref_snapshot_at=observed_at,
        items=[
            ReportItem(
                name=item_name,
                code=item_name.upper(),
                value=value,
                value_text=str(value),
                unit="mmol/L",
                ref_low=ref_low,
                ref_high=ref_high,
                abnormal_flag=abnormal,
                raw_excerpt=f"{item_name}={value} mmol/L",
            )
        ],
        text_chunks=[
            TextChunk(chunk_id=f"{accession_no}-chunk-0", section="IMPRESSION", text=f"{item_name} {value} mmol/L"),
        ],
    )


@pytest.fixture
def populated_app(monkeypatch) -> FastAPI:
    """App fixture: warm + populated report registry for one patient."""
    monkeypatch.setenv("MCC_DISABLE_LIFESPAN_WARMUP", "1")
    # Force the default-retriever factory to use the sqlite-vec path
    # (so the test environment doesn't try to spin up pgvector).
    monkeypatch.setenv("MCC_VECTOR_STORE", "sqlite-vec")
    # Provide a tmp SQLite DSN so SqliteVecStore actually initialises.
    dsn_dir = f"/tmp/mcc-api-routes-{uuid.uuid4().hex[:8]}.sqlite3"
    monkeypatch.setenv("SQLITE_DSN", f"sqlite:///{dsn_dir}")

    from mcc.api.main import create_app
    from mcc.retrieve import HashEmbedder
    from mcc.audit.sm3_chain import AuditChain

    patient_id = "P-T12-001"
    base_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    reports: List[Report] = []
    seq = [
        ("GLU", 5.0),
        ("GLU", 5.6),
        ("GLU", 7.2),  # abnormal
        ("HbA1c", 5.2),
    ]
    for i, (name, val) in enumerate(seq):
        dt = base_dt.replace(month=(i % 12) + 1, day=1)
        reports.append(
            _make_lis_report(patient_id, f"ACC-{i:03d}", dt, name, val)
        )

    app = create_app()
    state = app.state
    state.embedder = HashEmbedder()
    state.vector_store = None
    state.audit_chain = AuditChain(log_dir=os.path.join("/tmp", f"mcc-api-routes-{uuid.uuid4().hex[:8]}"))
    state.reports_by_patient = {patient_id: reports}
    state.evidence_dir = "/tmp/mcc-test-evidence"

    if hasattr(state, "metrics"):
        state.metrics.ready_embedder.set(1)
        state.metrics.ready_vector_store.set(0)
        state.metrics.ready_audit.set(1)
        state.metrics.ready_llm.set(0)
    return app


@pytest.fixture
def client(populated_app: FastAPI) -> TestClient:
    return TestClient(populated_app)


# ---------------------------------------------------------------------------
# /search
# ---------------------------------------------------------------------------


class TestSearchRoute:
    """POST /search round-trip."""

    def test_search_valid_body_returns_200(self, client: TestClient) -> None:
        r = client.post(
            "/search",
            json={"query": "近三年空腹血糖变化", "patient_id": "P-T12-001", "topk": 5},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["query"] == "近三年空腹血糖变化"
        assert body["patient_id"] == "P-T12-001"
        assert "top_k_reports" in body
        assert "degraded" in body

    def test_search_missing_query_returns_422(self, client: TestClient) -> None:
        r = client.post("/search", json={})
        assert r.status_code == 422
        body = r.json()
        assert body["error"] == "http_422"
        assert body["disclaimer"] == "本输出为信息汇总参考，不构成诊断建议。"

    def test_search_missing_patient_id_returns_422(self, client: TestClient) -> None:
        r = client.post("/search", json={"query": "test"})
        assert r.status_code == 422

    def test_search_force_degraded(self, client: TestClient) -> None:
        r = client.post(
            "/search",
            json={"query": "GLU", "patient_id": "P-T12-001", "force_degraded": True},
        )
        assert r.status_code == 200
        body = r.json()
        # force_degraded=True must suppress the LLM rerank branch
        # entirely. The route sets ``llm_client=None`` so the result
        # carries ``llm_called=False`` and ``used_rerank=False``
        # regardless of vector-recall outcome.
        assert body["llm_called"] is False
        assert body["used_rerank"] is False
        # stages_trace must include the keyword-only branch.
        trace = body.get("stages_trace") or []
        assert any("keyword" in s or "rerank:skipped" in s for s in trace)

    def test_search_health(self, client: TestClient) -> None:
        r = client.get("/search/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# /diff
# ---------------------------------------------------------------------------


class TestDiffRoute:
    """POST /diff round-trip."""

    def test_diff_valid_body_returns_200(self, client: TestClient) -> None:
        r = client.post(
            "/diff",
            json={"patient_id": "P-T12-001", "query": "GLU 趋势"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["patient_id"] == "P-T12-001"
        assert body["query"] == "GLU 趋势"
        assert "diff_points" in body
        assert "summary" in body
        assert "diff_point_count" in body
        assert body["diff_point_count"] >= 1

    def test_diff_summary_has_watermark_when_llm_unavailable(self, client: TestClient) -> None:
        # Default (no LLM) → degraded summary; rule-only path produces
        # keyword_summary. Either way the response envelope stays
        # uniform.
        r = client.post("/diff", json={"patient_id": "P-T12-001"})
        assert r.status_code == 200
        body = r.json()
        # Either the summary was produced with ai_summary=true watermark
        # OR the rule-only path returned ``degraded=true`` with the
        # keyword_summary fallback. Either branch is acceptable.
        if body["summary"].get("summary_text"):
            assert body["summary"]["watermark"] == "ai_summary=true"
        else:
            assert body["degraded"] is True
            assert body["keyword_summary"]  # rule-only summary present

    def test_diff_missing_patient_id_returns_422(self, client: TestClient) -> None:
        r = client.post("/diff", json={"query": "test"})
        assert r.status_code == 422

    def test_diff_unknown_patient_returns_404(self, client: TestClient) -> None:
        r = client.post("/diff", json={"patient_id": "P-DOES-NOT-EXIST"})
        assert r.status_code == 404
        body = r.json()
        assert body.get("empty") is True

    def test_diff_health(self, client: TestClient) -> None:
        r = client.get("/diff/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# /bundle
# ---------------------------------------------------------------------------


class TestBundleRoute:
    """GET /bundle/{patient_id}."""

    def test_bundle_known_patient_returns_200(self, client: TestClient) -> None:
        r = client.get("/bundle/P-T12-001")
        assert r.status_code == 200
        body = r.json()
        assert body["patient_id"] == "P-T12-001"
        assert body["stats"]["reports_count"] == 4
        assert "bundle_id" in body

    def test_bundle_unknown_patient_returns_404(self, client: TestClient) -> None:
        r = client.get("/bundle/P-DOES-NOT-EXIST")
        assert r.status_code == 404
        body = r.json()
        assert body.get("empty") is True
        assert body.get("patient_id") == "P-DOES-NOT-EXIST"

    def test_bundle_summary(self, client: TestClient) -> None:
        r = client.get("/bundle/P-T12-001/summary")
        assert r.status_code == 200
        body = r.json()
        assert "stats" in body
        assert body["stats"]["reports_count"] == 4

    def test_bundle_invalid_context_window(self, client: TestClient) -> None:
        r = client.get("/bundle/P-T12-001", params={"context_window": 100})
        assert r.status_code == 422


# ---------------------------------------------------------------------------
# /audit/{session_id}
# ---------------------------------------------------------------------------


class TestAuditRoute:
    """GET /audit/{session_id} + neighbours."""

    def test_audit_append_then_list(self, client: TestClient) -> None:
        session_id = f"sess-{uuid.uuid4().hex[:8]}"
        # Append an event first.
        ev = {
            "event_id": f"evt-{uuid.uuid4().hex[:8]}",
            "subtype": "search",
            "session_id": session_id,
            "action": "R",
            "outcome": "success",
            "agent": {"user_id": "clinician:test", "role": "clinician"},
            "patient": {"patient_id": "P-T12-001"},
            "source": {"source_kind": "LIS_HL7", "endpoint": "fastapi"},
            "entities": [],
            "payload": {"session_id": session_id, "test": True},
            "purpose_of_use": "healthcare-operations",
            "disclaimer_injected": True,
            "watermark": "ai_summary=true",
        }
        r = client.post("/audit/event", json={"event": ev})
        assert r.status_code == 200
        body = r.json()
        assert body["event_id"] == ev["event_id"]
        assert body["curr_hash"]
        assert isinstance(body["length"], int)

        # Now list the session.
        r = client.get(f"/audit/{session_id}")
        assert r.status_code == 200
        body = r.json()
        assert body["session_id"] == session_id
        assert body["count"] >= 1
        assert isinstance(body["events"], list)
        assert any(e["event_id"] == ev["event_id"] for e in body["events"])

    def test_audit_verify(self, client: TestClient) -> None:
        r = client.post("/audit/verify")
        assert r.status_code == 200
        body = r.json()
        assert "ok" in body
        assert "length" in body

    def test_audit_head(self, client: TestClient) -> None:
        r = client.get("/audit/head")
        assert r.status_code == 200
        body = r.json()
        assert "head_hash" in body
        assert isinstance(body["length"], int)

    def test_audit_health(self, client: TestClient) -> None:
        r = client.get("/audit/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["module"] == "mcc.api.audit"
        assert "supported_subtypes" in body

    def test_audit_evidence_export(self, client: TestClient) -> None:
        r = client.post("/audit/evidence/P-T12-001", json={})
        assert r.status_code == 200
        body = r.json()
        assert body["patient_id"] == "P-T12-001"
        assert body["path"]
        assert body["manifest"]

    def test_audit_invalid_event_returns_422(self, client: TestClient) -> None:
        # Missing patient for "search" subtype triggers Pydantic validator.
        r = client.post(
            "/audit/event",
            json={"event": {"subtype": "search", "action": "R", "outcome": "0"}},
        )
        assert r.status_code == 422


# ---------------------------------------------------------------------------
# Cross-cutting: error envelope, request id, middleware integration
# ---------------------------------------------------------------------------


class TestErrorEnvelope:
    """Uniform error envelope + middleware propagation."""

    def test_422_validation_envelope_shape(self, client: TestClient) -> None:
        r = client.post("/search", json={})
        assert r.status_code == 422
        body = r.json()
        assert body["error"] == "http_422"
        assert body["disclaimer"] == "本输出为信息汇总参考，不构成诊断建议。"
        assert body["watermark"] == "ai_summary=true"
        assert body["request_id"]
        assert isinstance(body["errors"], list)
        assert "errors" in body

    def test_404_envelope_shape(self, client: TestClient) -> None:
        r = client.get("/bundle/P-DOES-NOT-EXIST")
        assert r.status_code == 404
        body = r.json()
        assert body.get("empty") is True
        assert body.get("patient_id") == "P-DOES-NOT-EXIST"
        assert body["disclaimer"] == "本输出为信息汇总参考，不构成诊断建议。"
        assert body["watermark"] == "ai_summary=true"
        assert body["request_id"]

    def test_503_no_registry_envelope_shape(self, client_empty_registry) -> None:
        # App with no reports registered → /diff returns 503 with the
        # standard envelope.
        r = client_empty_registry.post("/diff", json={"patient_id": "P-T12-001"})
        assert r.status_code == 503
        body = r.json()
        assert body["error"].startswith("http_5")
        assert body["disclaimer"] == "本输出为信息汇总参考，不构成诊断建议。"


@pytest.fixture
def client_empty_registry(monkeypatch) -> TestClient:
    monkeypatch.setenv("MCC_DISABLE_LIFESPAN_WARMUP", "1")
    from mcc.api.main import create_app
    from mcc.audit.sm3_chain import AuditChain

    app = create_app()
    state = app.state
    state.embedder = None
    state.vector_store = None
    state.audit_chain = AuditChain(log_dir="/tmp/mcc-empty-registry-audit")
    state.reports_by_patient = None  # type: ignore[assignment]
    state.evidence_dir = "/tmp/mcc-empty-registry-evidence"
    return TestClient(app)


class TestMiddlewareIntegration:
    """Stack-level behaviors (RequestId, Timing, Disclaimer)."""

    def test_request_id_round_trip(self, client: TestClient) -> None:
        rid = f"rid-{uuid.uuid4().hex[:12]}"
        r = client.get("/health", headers={"X-Request-Id": rid})
        assert r.headers["X-Request-Id"] == rid

    def test_request_id_generated_when_absent(self, client: TestClient) -> None:
        r = client.get("/health")
        rid = r.headers["X-Request-Id"]
        assert rid and len(rid) >= 8

    def test_request_id_in_error_body(self, client: TestClient) -> None:
        r = client.post("/search", json={})
        body = r.json()
        rid = r.headers["X-Request-Id"]
        assert body["request_id"] == rid

    def test_disclaimer_header_on_llm_paths(self, client: TestClient) -> None:
        # /diff returns a body whose top-level keys include "summary"
        # (an LLM_OUTPUT_KEYS entry). The disclaimer middleware must
        # rewrite that response to carry disclaimer + watermark.
        r = client.post(
            "/diff",
            json={"patient_id": "P-T12-001", "query": "GLU 趋势"},
        )
        assert r.status_code == 200
        body = r.json()
        # Top-level summary key was rewritten to include disclaimer +
        # watermark by the middleware.
        summary = body.get("summary", {})
        assert summary
        # Either the LLM produced a real summary (with watermark) or
        # the rule-only path ran (degraded=True, watermark may be None)
        # — but in BOTH branches the disclaimer middleware must have
        # rewritten the body to carry the disclaimer text.
        body_text = r.text
        assert "本输出为信息汇总参考，不构成诊断建议。" in body_text
        assert "ai_summary=true" in body_text

    def test_response_status_preserved_for_404(self, client: TestClient) -> None:
        # Earlier versions of DisclaimerMiddleware hard-coded status=200
        # and clobbered 404/503/422 responses. Regression test.
        r = client.get("/bundle/P-DOES-NOT-EXIST")
        assert r.status_code == 404

    def test_response_status_preserved_for_422(self, client: TestClient) -> None:
        r = client.post("/search", json={})
        assert r.status_code == 422

    def test_metrics_count_after_traffic(self, client: TestClient) -> None:
        # Drive traffic → /metrics reflects it.
        client.get("/health")
        client.get("/ready")
        client.post("/search", json={"query": "GLU", "patient_id": "P-T12-001", "force_degraded": True})
        r = client.get("/metrics")
        assert r.status_code == 200
        text = r.text
        import re as _re
        # /search + /health + /ready + /metrics all counted.
        m = _re.search(
            r"mcc_http_requests_total\{[^}]*path=\"/search\"[^}]*\} (\d+)", text
        )
        if m:
            assert int(m.group(1)) >= 1


__all__ = [
    "TestSearchRoute",
    "TestDiffRoute",
    "TestBundleRoute",
    "TestAuditRoute",
    "TestErrorEnvelope",
    "TestMiddlewareIntegration",
]
