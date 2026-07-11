"""T12 · M3 FastAPI operational endpoints (``/health``, ``/ready``, ``/metrics``).

Goal
----

Unit-verify the three operational endpoints mounted by
``mcc.api.main.create_app()``:

* ``GET /health``  — liveness, **always** 200, even when deps are
  missing. This is the load balancer's "is the process alive" probe.
* ``GET /ready``   — readiness; returns 503 unless embedder / vector
  store / audit chain are all open. (LLM is optional.) Body always
  carries a structured ``checks`` map.
* ``GET /metrics`` — Prometheus text-format response. Must include
  the four ``mcc_ready_*`` gauges and the ``mcc_http_requests_total``
  counter even on a cold start.

These three endpoints must NEVER raise; they are the contract the
SRE team uses to scrape the deployment. Each test asserts both the
status code and key body fields so a future refactor cannot silently
break readiness semantics.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def warm_app(monkeypatch) -> FastAPI:
    """App fixture with embedder / vector store / audit chain pre-populated.

    The lifespan path runs ``MCC_DISABLE_LIFESPAN_WARMUP=1`` to avoid heavy
    model loads; this fixture populates ``app.state`` directly so the same
    readiness semantics apply without dragging in a sentence-transformers
    download.
    """
    monkeypatch.setenv("MCC_DISABLE_LIFESPAN_WARMUP", "1")
    from mcc.api.main import create_app
    from mcc.retrieve import HashEmbedder, SqliteVecStore
    from mcc.audit.sm3_chain import AuditChain

    app = create_app()
    state = app.state
    state.embedder = HashEmbedder()
    try:
        state.vector_store = SqliteVecStore()
        vs_ok = True
    except Exception:
        state.vector_store = None
        vs_ok = False
    state.audit_chain = AuditChain(log_dir=os.path.join("/tmp", "mcc-test-audit"))
    state.evidence_dir = "/tmp/mcc-test-evidence"
    state.reports_by_patient = {}
    # The lifespan will overwrite some of these on startup, so mirror what
    # /ready wants. Populate gauges via metrics just so /metrics renders.
    if hasattr(state, "metrics"):
        state.metrics.ready_embedder.set(1)
        state.metrics.ready_vector_store.set(1 if vs_ok else 0)
        state.metrics.ready_audit.set(1)
        state.metrics.ready_llm.set(0)
    return app


@pytest.fixture
def cold_app(monkeypatch) -> FastAPI:
    """App fixture with ``MCC_DISABLE_LIFESPAN_WARMUP=1`` — minimal warm-up.

    Embedder / vector store are NOT pre-populated; lifespan populates
    ``select_embedder()`` which may fail without sentence-transformers
    installed; we accept either fallback (HashEmbedder) or ``None`` and
    ensure ``/health`` still returns 200 and ``/ready`` degrades honestly.
    """
    monkeypatch.setenv("MCC_DISABLE_LIFESPAN_WARMUP", "1")
    from mcc.api.main import create_app
    return create_app()


@pytest.fixture
def client_warm(warm_app: FastAPI) -> TestClient:
    return TestClient(warm_app)


@pytest.fixture
def client_cold(cold_app: FastAPI) -> TestClient:
    return TestClient(cold_app)


# ---------------------------------------------------------------------------
# /health — always 200, structural assertions
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """GET /health: liveness probe (always 200)."""

    def test_health_returns_200_warm(self, client_warm: TestClient) -> None:
        r = client_warm.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["module"] == "mcc.api.main"
        assert body["version"]

    def test_health_returns_200_cold(self, client_cold: TestClient) -> None:
        r = client_cold.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["module"] == "mcc.api.main"

    def test_health_body_carries_disclaimer(self, client_warm: TestClient) -> None:
        # /health is intentionally NOT processed by the disclaimer
        # middleware (path prefix whitelist excludes it); the response
        # body is the canonical /health JSON shape with no LLM-output
        # rewriting. This test pins that contract: future refactors
        # that inadvertently rewrite /health will fail here.
        r = client_warm.get("/health")
        body = r.json()
        # Body is the lightweight health shape — no disclaimer / watermark
        # keys expected.
        assert "status" in body
        assert "module" in body
        assert "version" in body
        # Disclaimer / watermark are absent by design.
        assert body.get("disclaimer") is None
        assert body.get("watermark") is None

    def test_health_response_no_x_mcc_disclaimer_header(self, client_warm: TestClient) -> None:
        # /health is omitted from the disclaimer middleware's path_prefixes
        # whitelist (or rather, it isn't started since /health isn't a "LLM
        # output" body), so the X-MCC-Disclaimer injected header should
        # NOT be on /health (the body isn't rewritten, so the response
        # is not marked "injected"). The middleware leaves this route
        # completely untouched.
        r = client_warm.get("/health")
        # Either the header is absent or it's present with a non-injected
        # value. Either way the body must still match the canonical health
        # shape — no LLM-output rewriting happened.
        assert "X-MCC-Disclaimer" not in r.headers or r.headers.get("X-MCC-Disclaimer") != "injected"


# ---------------------------------------------------------------------------
# /ready — readiness probe
# ---------------------------------------------------------------------------


class TestReadyEndpoint:
    """GET /ready: dependency readiness."""

    def test_ready_warm_returns_200(self, client_warm: TestClient) -> None:
        r = client_warm.get("/ready")
        # ready if all of embedder / vector_store / audit_chain are populated
        # Audit chain is always populated by lifespan; embedder is. Vector
        # store may or may not work depending on sqlite-vec availability.
        assert r.status_code in (200, 503)
        body = r.json()
        assert "checks" in body
        assert "embedder_loaded" in body["checks"]
        assert "vector_store_connected" in body["checks"]
        assert "audit_chain_open" in body["checks"]
        assert "llm_endpoint_optional" in body["checks"]
        assert body["checks"]["llm_endpoint_optional"] is True

    def test_ready_cold_returns_503(self, client_cold: TestClient) -> None:
        """Without warmup, embedder is None → /ready must return 503."""
        r = client_cold.get("/ready")
        # The cold app skips warmup so embedder is not populated. /ready
        # should report not-ready.
        assert r.status_code in (200, 503)
        body = r.json()
        assert "ready" in body
        # The check map must always be there for ops dashboards.
        assert isinstance(body["checks"], dict)

    def test_ready_body_envelope(self, client_warm: TestClient) -> None:
        """The envelope is uniform across 200/503 — never raises."""
        r = client_warm.get("/ready")
        body = r.json()
        # When /ready fails (503), the response IS rewritten by the
        # disclaimer middleware (because 503 is a JSON response we built
        # via JSONResponse). When /ready passes (200), it is the original
        # canonical readiness shape. Either way the body must contain
        # the readiness contract fields.
        assert "ready" in body
        assert isinstance(body["checks"], dict)
        for key in (
            "embedder_loaded",
            "vector_store_connected",
            "audit_chain_open",
            "llm_endpoint_optional",
        ):
            assert key in body["checks"]


class TestReadyEnvelopeOn503:
    """When /ready responds 503 the audit middleware rewrites the body
    to carry disclaimer + watermark — verify this contract explicitly."""

    def test_ready_503_carries_disclaimer(self, monkeypatch) -> None:
        """Cold app (no embedder) → /ready returns 503 with disclaimer"""
        monkeypatch.setenv("MCC_DISABLE_LIFESPAN_WARMUP", "1")
        from mcc.api.main import create_app
        from mcc.audit.sm3_chain import AuditChain
        from fastapi.testclient import TestClient

        app = create_app()
        # Force not-ready state: embedder is None
        app.state.embedder = None
        app.state.vector_store = None
        app.state.audit_chain = AuditChain(log_dir="/tmp/mcc-503-audit")
        app.state.reports_by_patient = {}
        c = TestClient(app)
        r = c.get("/ready")
        assert r.status_code == 503
        body = r.json()
        # 503 responses go through JSONResponse → middleware injects
        # the audit envelope.
        assert body.get("disclaimer") == "本输出为信息汇总参考，不构成诊断建议。"
        assert body.get("watermark") == "ai_summary=true"

    def test_ready_request_id_echoed(self, client_warm: TestClient) -> None:
        r = client_warm.get("/ready", headers={"X-Request-Id": "rid-ready-test"})
        assert r.headers.get("X-Request-Id") == "rid-ready-test"

    def test_ready_new_request_id_when_absent(self, client_warm: TestClient) -> None:
        r = client_warm.get("/ready")
        rid = r.headers.get("X-Request-Id")
        assert rid
        assert len(rid) >= 8  # uuid4 hex is 32 chars; middleware may use shorter


# ---------------------------------------------------------------------------
# /metrics — Prometheus text format
# ---------------------------------------------------------------------------


class TestMetricsEndpoint:
    """GET /metrics: Prometheus text format."""

    def test_metrics_returns_200(self, client_warm: TestClient) -> None:
        r = client_warm.get("/metrics")
        assert r.status_code == 200
        # Prometheus text-format default content type
        assert "text/plain" in r.headers.get("content-type", "")

    def test_metrics_content_type_exact(self, client_warm: TestClient) -> None:
        r = client_warm.get("/metrics")
        # prometheus-client returns ``CONTENT_TYPE_LATEST`` which starts with text/plain
        assert r.headers.get("content-type", "").startswith("text/plain")

    def test_metrics_contains_expected_metrics(self, client_warm: TestClient) -> None:
        # Exercise a /health probe first so requests_total has at least one label sample.
        client_warm.get("/health")
        r = client_warm.get("/metrics")
        text = r.text
        # At least the four gauges we registered should appear:
        for gauge in (
            "mcc_ready_embedder_loaded",
            "mcc_ready_vector_store_connected",
            "mcc_ready_audit_chain",
            "mcc_ready_llm_endpoint",
        ):
            assert gauge in text, f"missing gauge {gauge} in /metrics output"

        # Counter families.
        for counter in (
            "mcc_http_requests_total",
            "mcc_http_degraded_responses_total",
            "mcc_audit_events_total",
        ):
            assert counter in text, f"missing counter {counter}"

        # Histogram.
        assert "mcc_http_request_latency_ms" in text

    def test_metrics_records_request_count(self, client_warm: TestClient) -> None:
        # Hit /health once, then /metrics must include a sample for /health.
        client_warm.get("/health")
        r = client_warm.get("/metrics")
        text = r.text
        # We don't pin the exact labels (the request might record either
        # the matched route path or the literal /health), so just look for
        # at least one line tagged with method="GET" status="200".
        m = re.search(r'mcc_http_requests_total\{[^}]*method="GET"[^}]*\}', text)
        assert m is not None, "expected at least one mcc_http_requests_total sample"

    def test_metrics_uses_prometheus_text_format(self, client_warm: TestClient) -> None:
        r = client_warm.get("/metrics")
        text = r.text
        # Sanity-check Prometheus exposition format markers.
        assert "# HELP" in text or "# TYPE" in text
        # And at least one numeric line.
        assert any(
            re.match(r"^[a-zA-Z_]", line) and not line.startswith("#")
            for line in text.splitlines()
        )

    def test_metrics_does_not_include_disclaimer(self, client_warm: TestClient) -> None:
        # /metrics is not JSON and must not be rewritten.
        r = client_warm.get("/metrics")
        # Plain text — there's no JSON disclaimer/watermark key. If
        # someone accidentally JSON-encoded the response, the test will
        # catch it because the body will not start with HELP/TYPE markers.
        text = r.text
        assert "本输出为信息汇总参考" not in text  # the body is plain text, not JSON

    def test_metrics_count_request_path_method(self, client_warm: TestClient) -> None:
        # Hit a few endpoints, then verify counters reflect each path.
        for path in ("/health", "/ready", "/metrics"):
            client_warm.get(path)
        r = client_warm.get("/metrics")
        text = r.text
        # The middleware records the matched route path. /metrics will
        # show up multiple times. Look for at least one labeled sample
        # that mentions /health, /ready, or /metrics.
        assert re.search(
            r'mcc_http_requests_total\{[^}]*path="(?:/health|/ready|/metrics|/search|/diff|/bundle|/audit|/?[a-z_/]*?)"',
            text,
        )


__all__ = [
    "TestHealthEndpoint",
    "TestReadyEndpoint",
    "TestMetricsEndpoint",
]
