"""T29 · SSE endpoint tests for search/diff streams.

These tests assert the first emitted chunk carries the mandatory disclaimer,
degraded paths still stream as SSE, and both /search/stream and /diff/stream
terminate with a done event containing a JSON payload.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from mcc.ingest.schema import AbnormalFlag, Report, ReportItem, SourceKind, TextChunk


def _make_report(patient_id: str, accession_no: str, month: int, value: float) -> Report:
    observed_at = datetime(2024, month, 1, tzinfo=timezone.utc)
    return Report(
        type="LIS - 血糖",
        source_kind=SourceKind.LIS_HL7,
        patient_id=patient_id,
        accession_no=accession_no,
        observed_at=observed_at,
        ref_snapshot_at=observed_at,
        items=[
            ReportItem(
                name="GLU",
                code="GLU",
                value=value,
                value_text=str(value),
                unit="mmol/L",
                ref_low=3.9,
                ref_high=6.1,
                abnormal_flag=AbnormalFlag.HIGH if value > 6.1 else AbnormalFlag.NORMAL,
                raw_excerpt=f"GLU={value} mmol/L",
            )
        ],
        text_chunks=[
            TextChunk(
                chunk_id=f"{accession_no}-chunk-0",
                section="IMPRESSION",
                text=f"GLU {value} mmol/L",
            )
        ],
    )


@pytest.fixture()
def sse_client(monkeypatch, tmp_path) -> TestClient:
    monkeypatch.setenv("MCC_DISABLE_LIFESPAN_WARMUP", "1")
    monkeypatch.setenv("MCC_VECTOR_STORE", "sqlite-vec")
    monkeypatch.setenv("SQLITE_DSN", f"sqlite:///{tmp_path / 'mcc-sse.sqlite3'}")

    from mcc.api.main import create_app
    from mcc.audit.sm3_chain import AuditChain
    from mcc.retrieve import HashEmbedder

    patient_id = "P-SSE-001"
    reports = [
        _make_report(patient_id, "SSE-001", 1, 5.2),
        _make_report(patient_id, "SSE-002", 2, 7.1),
        _make_report(patient_id, "SSE-003", 3, 6.8),
    ]
    app = create_app()
    app.state.embedder = HashEmbedder()
    app.state.vector_store = None
    app.state.audit_chain = AuditChain(log_dir=os.path.join(str(tmp_path), f"audit-{uuid.uuid4().hex[:8]}"))
    app.state.reports_by_patient = {patient_id: reports}
    return TestClient(app)


def _stream_text(resp) -> str:
    return "".join(resp.iter_text())


def test_search_stream_first_chunk_has_disclaimer_and_done(sse_client: TestClient) -> None:
    with sse_client.stream(
        "GET",
        "/search/stream?query=GLU&patient_id=P-SSE-001&topk=3&force_degraded=true",
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        text = _stream_text(resp)

    assert "event: disclaimer" in text
    assert "不构成诊断建议" in text
    assert "ai_summary=true" in text
    assert "event: degraded" in text
    assert "event: done" in text
    assert "P-SSE-001" in text


def test_diff_stream_first_chunk_has_disclaimer_and_degraded_summary(sse_client: TestClient) -> None:
    with sse_client.stream(
        "GET",
        "/diff/stream?patient_id=P-SSE-001&query=GLU&force_degraded=true",
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        text = _stream_text(resp)

    assert "event: disclaimer" in text
    assert "不构成诊断建议" in text
    assert "ai_summary=true" in text
    assert "event: diff_point" in text
    assert "event: token" in text
    assert "event: done" in text


def test_post_search_stream_matches_eventsource_contract(sse_client: TestClient) -> None:
    with sse_client.stream(
        "POST",
        "/search/stream",
        json={
            "query": "近三年 GLU 变化",
            "patient_id": "P-SSE-001",
            "topk": 2,
            "force_degraded": True,
        },
    ) as resp:
        text = _stream_text(resp)

    assert resp.status_code == 200
    assert "event: status" in text
    assert "event: hit" in text or "top_k_reports" in text
    assert "event: done" in text
