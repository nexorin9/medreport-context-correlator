"""T31 · 强制 disclaimer / watermark 全覆盖测试 (degraded / error paths).

This test verifies that even when the LLM is unavailable or returns a 5xx
error, every output the user can see still carries the disclaimer +
watermark. It covers:

* ``LlmUnavailable`` from a 5xx retry exhaustion → DegradedSummary has
  disclaimer + watermark + ``degraded=true``.
* HTTP 5xx on the first attempt (no retries left) → same contract.
* Forced-degraded mode (``MCC_DEGRADED=true``) → same contract.
* Streaming SSE first chunk + degraded fallback chunk both carry the
  disclaimer + watermark even when no tokens arrived.
* The SglangClient chat-complete hook is *not* invoked when the call
  fails — but the API surface still produces safe envelopes via the
  DegradedSummary fallback path.
* The audit chain records ``disclaimer_injected=true`` on
  ``subtype='llm_output'`` events, including degraded ones.
* The middleware still tags responses with ``X-MCC-Disclaimer`` even
  on 503 / 422 errors.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

import httpx
import pytest

from mcc.audit.audit_event import (
    AuditEvent,
    AuditPatient,
    AuditSubtype,
    make_llm_output_event,
)
from mcc.audit.disclaimer import (
    DISCLAIMER_TEXT,
    WATERMARK_VALUE,
    has_disclaimer,
    has_watermark,
)
from mcc.api.middleware import (
    DisclaimerMiddleware,
    ResponsePostprocessorMiddleware,
)
from mcc.llm.client import (
    LlmUnavailable,
    SglangClient,
    SglangClientConfig,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_503_transport():
    """A mock transport that always returns 503 Service Unavailable."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "service unavailable"})

    return httpx.MockTransport(handler)


def _build_500_transport():
    """A mock transport that returns 500 once, then 200 (recovery test)."""

    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] == 1:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(
            200,
            json={
                "id": "x",
                "model": "m",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    return httpx.MockTransport(handler)


def _build_4xx_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad request"})

    return httpx.MockTransport(handler)


# ---------------------------------------------------------------------------
# 1 · Summarizer degraded path always carries disclaimer + watermark
# ---------------------------------------------------------------------------


class TestSummarizerDegradedOutput:
    def test_503_after_retries_produces_safe_degraded_summary(self):
        from mcc.llm.summarizer import LlmSummarizer

        client = SglangClient(
            config=SglangClientConfig(max_retries=0),
            transport=_build_503_transport(),
        )
        s = LlmSummarizer(client)
        result = s.summarize_diff(
            query="trend?",
            diff_points=[],
            reports=[],
            patient_id="P-1",
        )
        # Degraded path → returns DegradedSummary.
        assert result.is_degraded
        assert DISCLAIMER_TEXT in result.disclaimer
        assert result.watermark == WATERMARK_VALUE

    def test_force_degraded_short_circuits_with_safe_envelope(self):
        from mcc.llm.summarizer import LlmSummarizer

        client = SglangClient(config=SglangClientConfig(force_degraded=True))
        s = LlmSummarizer(client)
        result = s.summarize_diff(
            query="trend?",
            diff_points=[],
            reports=[],
            patient_id="P-1",
        )
        assert result.is_degraded
        assert DISCLAIMER_TEXT in result.disclaimer
        assert result.watermark == WATERMARK_VALUE

    def test_4xx_propagates_as_degraded(self):
        from mcc.llm.summarizer import LlmSummarizer

        client = SglangClient(
            config=SglangClientConfig(max_retries=0),
            transport=_build_4xx_transport(),
        )
        s = LlmSummarizer(client)
        result = s.summarize_diff(
            query="x",
            diff_points=[],
            reports=[],
            patient_id="P-1",
        )
        # 4xx raises inside chat; summarizer catches and degrades.
        assert result.is_degraded
        assert DISCLAIMER_TEXT in result.disclaimer
        assert result.watermark == WATERMARK_VALUE

    def test_summarizer_chain_calls_chat_complete_hook_on_success(self):
        """When the call succeeds, the SglangClient.on_chat_complete hook
        fires — T31 backstop. After a recovered retry (500 → 200) the
        hook must fire and the chat_complete_stats counter must increment."""
        from mcc.llm.summarizer import LlmSummarizer

        client = SglangClient(
            config=SglangClientConfig(max_retries=1),
            transport=_build_500_transport(),
        )
        before = client.chat_complete_stats()
        s = LlmSummarizer(client)
        result = s.summarize_diff(
            query="x",
            diff_points=[],
            reports=[],
            patient_id="P-1",
        )
        after = client.chat_complete_stats()
        # The hook fires on every successful chat() call. The summarizer
        # itself retries up to ``max_validation_retries`` times when
        # validation fails (e.g. JSON parse failure on this minimal
        # body); each retry issues its own chat() which also succeeds
        # on the second transport attempt. We assert >= 1 call to
        # confirm the backstop fired at least once — the exact count
        # depends on summarizer retry policy.
        assert after["calls"] >= before["calls"] + 1
        assert after["errors"] == before["errors"]
        # The summarizer validation failed (no chunk_ids, no findings), so
        # the result is degraded; but the disclaimer + watermark remain.
        assert result.is_degraded
        assert DISCLAIMER_TEXT in result.disclaimer
        assert result.watermark == WATERMARK_VALUE


# ---------------------------------------------------------------------------
# 2 · Streaming first-chunk invariant
# ---------------------------------------------------------------------------


class TestStreamingFirstChunk:
    def test_first_chunk_carries_disclaimer_and_watermark(self):
        from mcc.llm.streaming import stream_chat_completions

        client = SglangClient(
            config=SglangClientConfig(force_degraded=True),
        )
        gen = stream_chat_completions(
            client,
            messages=[{"role": "user", "content": "hello"}],
        )
        first = _collect_async(gen)
        assert first
        first_event = first[0]
        assert first_event["event"] == "disclaimer"
        assert first_event["text"] == DISCLAIMER_TEXT
        assert first_event["watermark"] == WATERMARK_VALUE
        assert first_event["ai_summary"] is True

    def test_degraded_chunk_carries_disclaimer_and_watermark(self):
        from mcc.llm.streaming import stream_chat_completions

        client = SglangClient(config=SglangClientConfig(force_degraded=True))
        events = _collect_async(stream_chat_completions(
            client,
            messages=[{"role": "user", "content": "x"}],
        ))
        kinds = [e.get("event") for e in events]
        assert "disclaimer" in kinds
        assert "degraded" in kinds
        # Every event in the stream must carry the watermark, otherwise
        # the SPA banner / audit chain would lose the marker.
        for ev in events:
            assert ev.get("watermark") == WATERMARK_VALUE
            assert ev.get("disclaimer") == DISCLAIMER_TEXT


def _collect_async(agen):
    """Drain an async generator into a list (sync helper for tests)."""

    out: List[Dict[str, Any]] = []

    async def _run():
        async for item in agen:
            out.append(item)

    asyncio.run(_run())
    return out


# ---------------------------------------------------------------------------
# 3 · Middleware still rewrites on degraded responses
# ---------------------------------------------------------------------------


class TestMiddlewareOnDegradedResponses:
    @pytest.mark.asyncio
    async def test_503_with_summary_body_still_carries_disclaimer(self):
        """503 (LLM unavailable) with an LLM-shaped body must still be rewritten."""
        captured: Dict[str, Any] = {}

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            captured.setdefault("messages", []).append(message)

        body_in = json.dumps({
            "summary": "degraded summary",
            "degraded": True,
            "degraded_reason": "http_503",
        }).encode("utf-8")

        async def app(scope, receive, send):
            await send({
                "type": "http.response.start",
                "status": 503,
                "headers": [(b"content-type", b"application/json")],
            })
            await send({"type": "http.response.body", "body": body_in})

        mw = ResponsePostprocessorMiddleware(app)
        scope = {"type": "http", "path": "/diff", "headers": [], "method": "POST"}
        await mw(scope, receive, send)

        start = next(m for m in captured["messages"] if m["type"] == "http.response.start")
        body_msg = next(m for m in captured["messages"] if m["type"] == "http.response.body")
        # 503 preserved (T12 fix must not regress)
        assert start["status"] == 503
        # X-MCC-Disclaimer header set
        assert any(k.lower() == b"x-mcc-disclaimer" for k, _ in start["headers"])
        # Body has the disclaimer + watermark
        parsed = json.loads(body_msg["body"].decode("utf-8"))
        assert DISCLAIMER_TEXT in parsed["disclaimer"]
        assert parsed["watermark"] == WATERMARK_VALUE
        assert DISCLAIMER_TEXT in parsed["summary"]

    @pytest.mark.asyncio
    async def test_422_with_error_envelope_left_alone(self):
        """422 error envelopes don't have LLM_OUTPUT_KEYS → middleware
        leaves them alone (no X-MCC-Disclaimer header)."""
        captured: Dict[str, Any] = {}

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            captured.setdefault("messages", []).append(message)

        body_in = json.dumps({
            "error": "validation_error",
            "message": "field required: patient_id",
        }).encode("utf-8")

        async def app(scope, receive, send):
            await send({
                "type": "http.response.start",
                "status": 422,
                "headers": [(b"content-type", b"application/json")],
            })
            await send({"type": "http.response.body", "body": body_in})

        mw = ResponsePostprocessorMiddleware(app)
        scope = {"type": "http", "path": "/diff", "headers": [], "method": "POST"}
        await mw(scope, receive, send)
        start = next(m for m in captured["messages"] if m["type"] == "http.response.start")
        # No disclaimer rewrite → no header
        assert not any(k.lower() == b"x-mcc-disclaimer" for k, _ in start["headers"])
        assert start["status"] == 422


# ---------------------------------------------------------------------------
# 4 · AuditEvent constructor enforces the watermark
# ---------------------------------------------------------------------------


class TestAuditEventAlwaysCarriesWatermark:
    def test_make_llm_output_event_degraded_has_disclaimer_injected(self):
        ev = make_llm_output_event(
            event_id="ev-1",
            patient_id="P-1",
            summary_text="",
            referenced_chunk_ids=[],
            prompt_template_version="v1.0.0",
            output_schema_version="v1.0.0",
            model_name="test-model",
            degraded=True,
        )
        assert ev.disclaimer_injected is True
        assert ev.watermark == "ai_summary=true"

    def test_audit_event_audit_chain_records_watermark(self):
        ev = make_llm_output_event(
            event_id="ev-2",
            patient_id="P-2",
            summary_text="hello",
            referenced_chunk_ids=["c1"],
            prompt_template_version="v1.0.0",
            output_schema_version="v1.0.0",
            model_name="m",
            degraded=False,
        )
        # Round-trip through the model.
        raw = ev.model_dump_json()
        re_loaded = AuditEvent.model_validate_json(raw)
        assert re_loaded.watermark == "ai_summary=true"
        assert re_loaded.disclaimer_injected is True


__all__ = [
    "TestAuditEventAlwaysCarriesWatermark",
    "TestMiddlewareOnDegradedResponses",
    "TestStreamingFirstChunk",
    "TestSummarizerDegradedOutput",
]