"""Tests for mcc.llm.client.SglangClient (T10).

Three HTTP paths are exercised via httpx.MockTransport:

1. **HTTP 200** — successful chat/completions response, content + usage parsed.
2. **Timeout** — every retry times out; the client surfaces LlmUnavailable
   with reason='timeout'.
3. **HTTP 500** — every retry returns 500; the client surfaces LlmUnavailable
   with reason='http_5xx' after the retry budget is exhausted.

A 4th test confirms the **forced-degraded** path (MCC_DEGRADED=true)
short-circuits without contacting the endpoint.

The MockTransport keeps tests deterministic and avoids needing a real
SGLang process. respx is intentionally NOT used here because the
synchronous ``httpx.Client`` + ``transport=`` API is the simplest
substitution and is the same path SGLangClient uses in production.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pytest

from mcc.llm.client import (
    LlmUnavailable,
    SglangClient,
    SglangClientConfig,
)


# ---------------------------------------------------------------------------
# Mock transport helpers
# ---------------------------------------------------------------------------


def _build_response(status_code: int, body: Dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        content=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json"},
    )


def _build_timeout_response() -> httpx.Response:
    # httpx raises TimeoutException instead of returning a response when
    # the transport raises; this factory isn't actually used directly —
    # see the timeout transport below.
    return httpx.Response(599, content=b"")


def _make_transport(
    behaviors: List[Tuple[str, Dict[str, Any], int]],
) -> httpx.MockTransport:
    """Build an httpx.MockTransport from a list of (kind, body, status) tuples.

    ``kind`` is one of:
      * "json"    — return a JSON response with the given status code
      * "timeout" — raise httpx.TimeoutException
      * "network" — raise httpx.ConnectError
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if not behaviors:
            raise AssertionError(
                "SglangClient made an unexpected HTTP request: "
                f"{request.method} {request.url}"
            )
        kind, body, status = behaviors.pop(0)
        if kind == "json":
            return _build_response(status, body)
        if kind == "timeout":
            raise httpx.TimeoutException("simulated timeout", request=request)
        if kind == "network":
            raise httpx.ConnectError("simulated network error", request=request)
        raise AssertionError(f"Unknown transport behavior kind: {kind}")

    return httpx.MockTransport(handler)


def _ok_body(content: str, prompt_tokens: int = 12, completion_tokens: int = 8) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-test-1",
        "object": "chat.completion",
        "model": "Qwen2.5-7B-Instruct-AWQ",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def config() -> SglangClientConfig:
    return SglangClientConfig(
        endpoint="http://mock-llm.local/v1",
        model_name="mock-llm",
        api_key="",
        timeout_s=2.0,
        max_retries=2,
        fallback_endpoint=None,
        force_degraded=False,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_chat_success_returns_parsed_content(config: SglangClientConfig) -> None:
    """Happy path: HTTP 200 + well-formed body → LlmCallResult."""
    body = _ok_body("已切换至降级模式。", prompt_tokens=120, completion_tokens=20)
    transport = _make_transport([("json", body, 200)])

    client = SglangClient(config=config, transport=transport)
    result = client.chat(messages=[{"role": "user", "content": "hi"}])

    assert result.degraded is False
    assert result.content == "已切换至降级模式。"
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 20
    assert result.total_tokens == 140
    assert result.finish_reason == "stop"
    assert result.endpoint.endswith("/chat/completions")
    assert result.latency_ms >= 0

    stats = client.latency_stats()
    assert stats["count"] == 1
    assert stats["max_ms"] >= 0


def test_chat_timeout_after_retries_raises_llm_unavailable(config: SglangClientConfig) -> None:
    """Every attempt times out → LlmUnavailable(reason='timeout')."""
    transport = _make_transport(
        [("timeout", {}, 0)] * (config.max_retries + 1),
    )

    client = SglangClient(config=config, transport=transport)
    with pytest.raises(LlmUnavailable) as excinfo:
        client.chat(messages=[{"role": "user", "content": "hi"}])

    assert excinfo.value.reason == "timeout"
    assert excinfo.value.endpoint and excinfo.value.endpoint.endswith("/chat/completions")

    stats = client.latency_stats()
    assert stats["count"] == config.max_retries + 1


def test_chat_http_500_after_retries_raises_llm_unavailable(config: SglangClientConfig) -> None:
    """Every attempt returns 500 → LlmUnavailable(reason='http_5xx')."""
    transport = _make_transport(
        [("json", {"error": "boom"}, 500)] * (config.max_retries + 1),
    )

    client = SglangClient(config=config, transport=transport)
    with pytest.raises(LlmUnavailable) as excinfo:
        client.chat(messages=[{"role": "user", "content": "hi"}])

    assert excinfo.value.reason == "http_5xx"
    assert excinfo.value.status_code == 500

    stats = client.latency_stats()
    assert stats["count"] == config.max_retries + 1


def test_chat_http_4xx_raises_without_retry(config: SglangClientConfig) -> None:
    """4xx is a contract violation; one attempt → LlmUnavailable(http_4xx)."""
    transport = _make_transport(
        [("json", {"error": "validation"}, 422)]
    )

    client = SglangClient(config=config, transport=transport)
    with pytest.raises(LlmUnavailable) as excinfo:
        client.chat(messages=[{"role": "user", "content": "hi"}])

    assert excinfo.value.reason == "http_4xx"
    assert excinfo.value.status_code == 422
    # Only one attempt — 4xx never retries.
    assert client.latency_stats()["count"] == 1


def test_forced_degraded_short_circuits(config: SglangClientConfig) -> None:
    """MCC_DEGRADED=true → LlmUnavailable(force_degraded) without any HTTP."""
    cfg = SglangClientConfig(
        endpoint=config.endpoint,
        model_name=config.model_name,
        api_key=config.api_key,
        timeout_s=config.timeout_s,
        max_retries=config.max_retries,
        fallback_endpoint=config.fallback_endpoint,
        force_degraded=True,
    )
    # Transport list is empty — any request would explode loudly.
    transport = _make_transport([])
    client = SglangClient(config=cfg, transport=transport)
    with pytest.raises(LlmUnavailable) as excinfo:
        client.chat(messages=[{"role": "user", "content": "hi"}])
    assert excinfo.value.reason == "force_degraded"


def test_healthcheck_returns_true_when_endpoint_responds(config: SglangClientConfig) -> None:
    transport = _make_transport([("json", {"data": [{"id": "m"}]}, 200)])
    client = SglangClient(config=config, transport=transport)
    assert client.healthcheck() is True


def test_healthcheck_returns_false_on_timeout(config: SglangClientConfig) -> None:
    transport = _make_transport([("timeout", {}, 0)])
    client = SglangClient(config=config, transport=transport)
    assert client.healthcheck() is False


def test_json_parse_error_raises_llm_unavailable(config: SglangClientConfig) -> None:
    """HTTP 200 but non-JSON body → LlmUnavailable(json_parse_error)."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>not json</html>")

    client = SglangClient(config=config, transport=httpx.MockTransport(handler))
    with pytest.raises(LlmUnavailable) as excinfo:
        client.chat(messages=[{"role": "user", "content": "hi"}])
    assert excinfo.value.reason == "json_parse_error"


def test_malformed_response_missing_content_raises(config: SglangClientConfig) -> None:
    """HTTP 200 but body lacks choices[0].message.content → malformed_response."""
    body = {"id": "x", "choices": []}
    transport = _make_transport([("json", body, 200)])
    client = SglangClient(config=config, transport=transport)
    with pytest.raises(LlmUnavailable) as excinfo:
        client.chat(messages=[{"role": "user", "content": "hi"}])
    assert excinfo.value.reason == "malformed_response"


def test_retry_recovers_on_second_attempt(config: SglangClientConfig) -> None:
    """First attempt 500, second attempt 200 → success."""
    ok = _ok_body("recovered")
    transport = _make_transport(
        [("json", {"error": "boom"}, 500), ("json", ok, 200)],
    )
    client = SglangClient(config=config, transport=transport)
    result = client.chat(messages=[{"role": "user", "content": "hi"}])
    assert result.content == "recovered"
    assert client.latency_stats()["count"] == 2


def test_config_from_env_reads_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_OPENAI_COMPAT_URL", "http://example.invalid/v1")
    monkeypatch.setenv("LLM_MODEL_NAME", "test-model")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")
    monkeypatch.setenv("MCC_DEGRADED", "true")
    cfg = SglangClientConfig.from_env()
    assert cfg.endpoint == "http://example.invalid/v1"
    assert cfg.model_name == "test-model"
    assert cfg.timeout_s == 12.5
    assert cfg.max_retries == 3
    assert cfg.force_degraded is True