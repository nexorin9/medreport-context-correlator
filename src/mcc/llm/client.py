"""SglangClient — OpenAI-compatible HTTP client for SGLang / vLLM long-context LLMs.

This client is intentionally thin: it speaks the OpenAI Chat Completions
protocol that SGLang and vLLM both implement, and is responsible for the
three things the M2 LLM channel (T10) and downstream SSE / streaming paths
(T29) actually need:

* **Timeout / retries** — wrap the network call so the rest of the pipeline
  can treat an unreachable LLM endpoint as a normal failure mode that
  triggers the degraded / rule-only path.
* **Degraded-mode flag** — never silently fall back; always expose whether
  the call succeeded and, when degraded, why (timeout, HTTP 5xx, JSON
  parse error, …).
* **Latency telemetry** — record per-call wall time + token counts so the
  benchmark runner (T28) and the API middleware can report
  p50 / p95 / p99 latency.

The client intentionally does **not**:

* Construct prompts (see :mod:`mcc.llm.prompt_templates`).
* Validate the response schema (see :mod:`mcc.llm.summarizer`).
* Inject disclaimers / watermarks (see :mod:`mcc.audit.disclaimer`).

This separation lets the test suite swap in a mock transport without
disentangling prompt and validation concerns.

Environment / config contract
----------------------------

The client is configured via env vars (or ``config.yaml`` values bound to
pydantic-settings in T15) — see ``.env.example``:

* ``LLM_OPENAI_COMPAT_URL``       — primary endpoint (SGLang-gpu by default)
* ``LLM_CPU_FALLBACK_URL``        — optional CPU fallback (smaller model)
* ``LLM_MODEL_NAME``              — logical model name passed in request body
* ``LLM_API_KEY``                 — bearer token (empty for local SGLang)
* ``LLM_TIMEOUT_SECONDS``         — per-call timeout (default 60s)
* ``LLM_MAX_RETRIES``             — transient 5xx / network retry budget
* ``MCC_DEGRADED``                — when "true", every call short-circuits
                                    to :class:`LlmUnavailable` so callers
                                    can exercise the degraded path
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

try:
    from mcc.audit.disclaimer import DISCLAIMER_TEXT, WATERMARK_VALUE
except Exception:  # pragma: no cover — defensive guard for standalone imports
    DISCLAIMER_TEXT = "本输出为信息汇总参考，不构成诊断建议。"
    WATERMARK_VALUE = "ai_summary=true"

try:
    # T33 — ModelRegistry is the single source of truth for the
    # ``model_version`` / ``prompt_template_version`` / ``output_schema_version``
    # triple that lands on every LLM-driven AuditEvent. We import lazily
    # so a circular dependency with the audit package cannot deadlock.
    from mcc.config.model_registry import get_registry as _get_registry
except Exception:  # pragma: no cover — defensive guard for standalone imports
    _get_registry = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------


class LlmUnavailable(Exception):
    """Raised when the LLM endpoint is unreachable, errors out, or is in
    forced-degraded mode.

    Carries a stable ``reason`` string so the summarizer (T10) and the
    FastAPI middleware (T12) can surface it to the audit chain and the
    /metrics endpoint without leaking the raw traceback.

    The exception is **never** caught silently by the client itself; the
    pipeline layer is responsible for converting it to a degraded summary.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str = "unknown",
        status_code: Optional[int] = None,
        endpoint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code
        self.endpoint = endpoint

    def to_audit_dict(self) -> Dict[str, Any]:
        return {
            "message": str(self),
            "reason": self.reason,
            "status_code": self.status_code,
            "endpoint": self.endpoint,
        }


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SglangClientConfig:
    """Resolved configuration for the SGLang/vLLM client.

    Frozen so the client cannot accidentally mutate it mid-flight; create
    a new instance if you need to override a single field for a test.
    """

    endpoint: str = "http://localhost:30000/v1"
    model_name: str = "Qwen2.5-7B-Instruct-AWQ"
    api_key: str = ""
    timeout_s: float = 60.0
    max_retries: int = 2
    fallback_endpoint: Optional[str] = "http://localhost:30001/v1"
    force_degraded: bool = False

    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None) -> "SglangClientConfig":
        """Build a config from process env (or an explicit mapping for tests)."""
        env_map = env if env is not None else dict(os.environ)

        def _bool(name: str, default: bool = False) -> bool:
            v = env_map.get(name)
            if v is None:
                return default
            return v.strip().lower() in {"1", "true", "yes", "y", "on"}

        def _float(name: str, default: float) -> float:
            try:
                return float(env_map.get(name, default))
            except (TypeError, ValueError):
                return default

        def _int(name: str, default: int) -> int:
            try:
                return int(env_map.get(name, default))
            except (TypeError, ValueError):
                return default

        return cls(
            endpoint=env_map.get("LLM_OPENAI_COMPAT_URL", "http://localhost:30000/v1"),
            model_name=env_map.get("LLM_MODEL_NAME", "Qwen2.5-7B-Instruct-AWQ"),
            api_key=env_map.get("LLM_API_KEY", ""),
            timeout_s=_float("LLM_TIMEOUT_SECONDS", 60.0),
            max_retries=_int("LLM_MAX_RETRIES", 2),
            fallback_endpoint=env_map.get("LLM_CPU_FALLBACK_URL") or None,
            force_degraded=_bool("MCC_DEGRADED", False),
        )


# ---------------------------------------------------------------------------
# Response container
# ---------------------------------------------------------------------------


@dataclass
class LlmCallResult:
    """Successful LLM call outcome with telemetry + provenance.

    The ``degraded`` flag is *always* ``False`` on success; downstream code
    can rely on ``content`` being a non-empty string and ``finish_reason``
    being one of ``"stop"``, ``"length"``, or ``"content_filter"``.

    T33 added the three version-triple fields (``model_version`` /
    ``prompt_template_version`` / ``output_schema_version``) plus
    ``quantization`` / ``expected_token_usage`` so the audit-event
    constructor can populate :class:`AuditPolicy` without a second
    model-registry lookup. The fields default to ``None`` so a non-
    registry client (e.g. the snapshot-regression test mock) keeps
    working.
    """

    content: str
    model: str
    endpoint: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    finish_reason: str = "stop"
    raw: Dict[str, Any] = field(default_factory=dict)
    degraded: bool = False
    # T33 — model + prompt + schema version triple (audit provenance).
    model_version: Optional[str] = None
    prompt_template_version: Optional[str] = None
    output_schema_version: Optional[str] = None
    quantization: Optional[str] = None
    expected_token_usage: Optional[int] = None

    @property
    def cache_hit(self) -> bool:
        """Best-effort hint from SGLang's ``cached_tokens`` field if present.

        OpenAI-compatible endpoints surface cache-hit counts under
        ``usage.cached_tokens`` (SGLang 0.2+ and vLLM 0.4+) — not at the
        top level of the response. We probe both paths so older
        endpoints that surface it at the root (rare) still work.
        """
        # Preferred path: usage.cached_tokens
        try:
            usage = self.raw.get("usage", {}) or {}
            if isinstance(usage, dict):
                cached = usage.get("cached_tokens", 0)
                if cached:
                    return int(cached) > 0  # type: ignore[arg-type]
        except (TypeError, ValueError, AttributeError):
            pass
        # Fallback path: top-level cached_tokens (legacy)
        try:
            return int(self.raw.get("cached_tokens", 0)) > 0  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------


class SglangClient:
    """Synchronous OpenAI-compatible chat/completions client.

    Async streaming is handled separately by ``mcc.llm.streaming`` (T29).
    The sync path is the canonical entry-point used by the summarizer
    (T10) and the citation graph (T22) for non-streaming requests.
    """

    def __init__(
        self,
        config: Optional[SglangClientConfig] = None,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        on_chat_complete: Optional[Any] = None,
    ) -> None:
        self.config = config or SglangClientConfig.from_env()
        # `transport` is exposed so tests can inject a MockTransport without
        # monkey-patching httpx globals.
        self._client_kwargs: Dict[str, Any] = {"timeout": self.config.timeout_s}
        if transport is not None:
            self._client_kwargs["transport"] = transport
        self._latency_samples: List[int] = []
        # Most recent successful call result — exposed via ``last_call()``
        # so the benchmark runner (T28) and ``/metrics`` (T12) can read
        # ``prompt_tokens`` + ``cache_hit`` without re-parsing the raw
        # response body. Failed calls leave the previous value in place
        # so the benchmark can distinguish "no call yet" (None) from
        # "last call succeeded with N prompt tokens".
        self._last_result: Optional[LlmCallResult] = None
        # T31 chat-completion callback. The default implementation
        # re-asserts the disclaimer + watermark contract on the audit-
        # safe envelope; callers may override to layer audit-chain
        # writes or telemetry on top of every successful LLM call.
        self._on_chat_complete = on_chat_complete or _default_chat_complete_hook

        # T31 telemetry: how many chat calls have fired the hook, and how
        # many times the hook raised. Used by ``/metrics`` and by the
        # degraded-mode test (``test_disclaimer_degraded``) to confirm the
        # backstop actually ran.
        self._chat_complete_calls: int = 0
        self._chat_complete_errors: int = 0

    # ---- public surface --------------------------------------------------

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        endpoint: Optional[str] = None,
    ) -> LlmCallResult:
        """Issue a single chat/completions request and return a parsed result.

        Raises :class:`LlmUnavailable` on any non-recoverable failure (timeout
        after retries, HTTP 4xx other than 429, JSON parse error, forced
        degraded mode). Retries are attempted on HTTP 5xx and network errors.
        """
        if self.config.force_degraded:
            raise LlmUnavailable(
                "LLM forced into degraded mode via MCC_DEGRADED",
                reason="force_degraded",
                endpoint=self.config.endpoint,
            )

        url = (endpoint or self.config.endpoint).rstrip("/") + "/chat/completions"
        headers = self._build_headers()
        payload: Dict[str, Any] = {
            "model": self.config.model_name,
            "messages": list(messages),
            "temperature": float(temperature),
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if response_format is not None:
            payload["response_format"] = response_format
        if extra_body:
            payload.update(extra_body)

        last_exc: Optional[Exception] = None
        attempts = max(0, int(self.config.max_retries)) + 1
        for attempt in range(1, attempts + 1):
            started = time.perf_counter()
            try:
                with httpx.Client(**self._client_kwargs) as client:
                    resp = client.post(url, headers=headers, json=payload)
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                if resp.status_code >= 500:
                    last_exc = LlmUnavailable(
                        f"HTTP {resp.status_code} from LLM endpoint",
                        reason="http_5xx",
                        status_code=resp.status_code,
                        endpoint=url,
                    )
                    logger.warning(
                        "SglangClient HTTP 5xx on attempt %s/%s (status=%s, ms=%s)",
                        attempt, attempts, resp.status_code, elapsed_ms,
                    )
                    self._record_latency(elapsed_ms)
                    continue
                if resp.status_code in (408, 429):
                    # Transient — retry with backoff; we use a tiny fixed
                    # backoff (per-attempt sleeps are intentional so tests
                    # remain fast).
                    last_exc = LlmUnavailable(
                        f"HTTP {resp.status_code} from LLM endpoint",
                        reason="http_transient",
                        status_code=resp.status_code,
                        endpoint=url,
                    )
                    logger.warning(
                        "SglangClient transient status %s on attempt %s/%s",
                        resp.status_code, attempt, attempts,
                    )
                    self._record_latency(elapsed_ms)
                    time.sleep(min(0.2 * attempt, 1.0))
                    continue
                if resp.status_code >= 400:
                    # 4xx is a contract violation; no retry, no fallback.
                    self._record_latency(elapsed_ms)
                    raise LlmUnavailable(
                        f"HTTP {resp.status_code} from LLM endpoint: {resp.text[:200]}",
                        reason="http_4xx",
                        status_code=resp.status_code,
                        endpoint=url,
                    )
                # Success
                try:
                    body = resp.json()
                except json.JSONDecodeError as exc:
                    self._record_latency(elapsed_ms)
                    raise LlmUnavailable(
                        f"LLM returned non-JSON response: {exc}",
                        reason="json_parse_error",
                        status_code=resp.status_code,
                        endpoint=url,
                    ) from exc

                self._record_latency(elapsed_ms)
                result = self._parse_success(body, url, elapsed_ms)
                self._last_result = result
                # T31 — fire the chat-completion callback. Default
                # implementation re-asserts the disclaimer + watermark
                # invariant; production code may swap in an audit-chain
                # writer. Any exception in the hook is logged but does
                # **not** fail the LLM call (the call has already
                # returned successfully at this point).
                try:
                    self._on_chat_complete(result)
                    self._chat_complete_calls += 1
                except Exception as exc:  # pragma: no cover — defensive
                    self._chat_complete_errors += 1
                    logger.warning(
                        "SglangClient on_chat_complete hook raised: %r", exc,
                    )
                return result

            except httpx.TimeoutException as exc:
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                last_exc = LlmUnavailable(
                    f"LLM request timed out after {self.config.timeout_s}s",
                    reason="timeout",
                    endpoint=url,
                )
                logger.warning(
                    "SglangClient timeout on attempt %s/%s (ms=%s)",
                    attempt, attempts, elapsed_ms,
                )
                self._record_latency(elapsed_ms)
                continue
            except httpx.HTTPError as exc:
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                last_exc = LlmUnavailable(
                    f"LLM network error: {exc!r}",
                    reason="network_error",
                    endpoint=url,
                )
                logger.warning(
                    "SglangClient network error on attempt %s/%s: %r",
                    attempt, attempts, exc,
                )
                self._record_latency(elapsed_ms)
                continue
            except LlmUnavailable:
                # Already classified — propagate (4xx, json error, etc.)
                raise
            except Exception as exc:  # pragma: no cover — defensive
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                self._record_latency(elapsed_ms)
                raise LlmUnavailable(
                    f"Unexpected LLM client error: {exc!r}",
                    reason="unexpected_error",
                    endpoint=url,
                ) from exc

        # All retries exhausted
        if last_exc is None:
            last_exc = LlmUnavailable("LLM call failed for unknown reason", reason="unknown")
        raise last_exc

    # ---- health probe ----------------------------------------------------

    def healthcheck(self) -> bool:
        """Return True if the endpoint responds with 2xx to ``/models``.

        Used by the FastAPI ``/ready`` route (T12) and the LLM router
        auto-fallback (T34). Does not raise; failures are reported via
        the boolean return so the caller can degrade without exception
        handling.
        """
        url = self.config.endpoint.rstrip("/") + "/models"
        kwargs = {"timeout": min(self.config.timeout_s, 5.0)}
        # Thread any injected transport through so tests can mock the
        # healthcheck call as well as the chat call.
        if "transport" in self._client_kwargs:
            kwargs["transport"] = self._client_kwargs["transport"]
        try:
            with httpx.Client(**kwargs) as client:
                resp = client.get(url, headers=self._build_headers())
            return 200 <= resp.status_code < 300
        except httpx.HTTPError as exc:
            logger.info("SglangClient healthcheck failed: %r", exc)
            return False

    # ---- telemetry -------------------------------------------------------

    def latency_stats(self) -> Dict[str, int]:
        """Return ``count / p50 / p95 / max`` latency in ms over the
        lifetime of this client instance.

        Used by the benchmark runner (T28) and ``/metrics``. The list is
        intentionally unbounded — production deployments should scrape
        /metrics and reset periodically via Prometheus exporters.
        """
        if not self._latency_samples:
            return {"count": 0, "p50_ms": 0, "p95_ms": 0, "max_ms": 0}
        samples = sorted(self._latency_samples)
        n = len(samples)
        p50 = samples[max(0, int(n * 0.50) - 1)]
        p95 = samples[max(0, int(n * 0.95) - 1)]
        return {
            "count": n,
            "p50_ms": int(p50),
            "p95_ms": int(p95),
            "max_ms": int(samples[-1]),
        }

    def last_call_ms(self) -> Optional[int]:
        """Return the wall-clock duration of the most recent call, if any."""
        if not self._latency_samples:
            return None
        return int(self._latency_samples[-1])

    def last_call(self) -> Optional[LlmCallResult]:
        """Return the most recent :class:`LlmCallResult`, if any.

        Returns ``None`` if no successful call has been made yet. The
        result exposes ``prompt_tokens`` / ``completion_tokens`` /
        ``cache_hit`` (best-effort from SGLang's ``cached_tokens``)
        which the benchmark runner (T28) uses to compute token
        throughput and prefix-cache hit-rate metrics.

        Failure-only calls (timeouts / 5xx) do **not** overwrite the
        stored result — so callers can distinguish "no successful
        call yet" (``None``) from "last successful call had N tokens"
        (``result.prompt_tokens == N``).
        """
        return self._last_result

    def last_cache_hit(self) -> Optional[bool]:
        """Convenience wrapper around ``last_call().cache_hit``."""
        last = self._last_result
        return last.cache_hit if last is not None else None

    def last_prompt_tokens(self) -> Optional[int]:
        """Convenience wrapper around ``last_call().prompt_tokens``."""
        last = self._last_result
        return int(last.prompt_tokens) if last is not None else None

    # ---- internals -------------------------------------------------------

    def _build_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _record_latency(self, elapsed_ms: int) -> None:
        self._latency_samples.append(int(elapsed_ms))

    # ---- disclaimer / watermark enforcement -------------------------------

    def chat_complete_stats(self) -> Dict[str, int]:
        """Return ``{calls, errors}`` counters for the chat-complete hook.

        Used by ``/metrics`` (T12) and by the T31 degraded-mode test
        (``test_disclaimer_degraded``) to confirm the on-chat-complete
        backstop actually ran on every successful LLM call.
        """
        return {
            "calls": int(self._chat_complete_calls),
            "errors": int(self._chat_complete_errors),
        }

    # ---- end disclaimer / watermark enforcement -------------------------

    def _parse_success(
        self,
        body: Dict[str, Any],
        endpoint: str,
        elapsed_ms: int,
    ) -> LlmCallResult:
        try:
            choice = body["choices"][0]
            message = choice.get("message", {})
            content = message.get("content")
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmUnavailable(
                f"LLM response missing 'choices[0].message.content': {body!r}",
                reason="malformed_response",
                endpoint=endpoint,
            ) from exc

        if not isinstance(content, str):
            raise LlmUnavailable(
                f"LLM response content is not a string: {type(content).__name__}",
                reason="malformed_response",
                endpoint=endpoint,
            )

        usage = body.get("usage", {}) or {}
        # T33 — capture the active model / prompt / schema version triple
        # so the audit-event constructor can populate :class:`AuditPolicy`
        # without a second registry lookup. Falls back to ``None`` so a
        # non-registry client (e.g. snapshot-regression test mock) keeps
        # working without forcing every test to seed a registry.
        version_meta = _resolve_version_metadata(
            declared_model=body.get("model", self.config.model_name),
        )
        return LlmCallResult(
            content=content,
            model=str(body.get("model", self.config.model_name)),
            endpoint=endpoint,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            total_tokens=int(
                usage.get("total_tokens")
                or (int(usage.get("prompt_tokens", 0) or 0)
                    + int(usage.get("completion_tokens", 0) or 0))
            ),
            latency_ms=int(elapsed_ms),
            finish_reason=str(choice.get("finish_reason", "stop")),
            raw=body,
            degraded=False,
            model_version=version_meta.get("model_version"),
            prompt_template_version=version_meta.get("prompt_template_version"),
            output_schema_version=version_meta.get("output_schema_version"),
            quantization=version_meta.get("quantization"),
            expected_token_usage=version_meta.get("expected_token_usage"),
        )


__all__ = [
    "LlmUnavailable",
    "LlmCallResult",
    "SglangClient",
    "SglangClientConfig",
    "audit_envelope",
    "default_disclaimer_envelope",
]


# ---------------------------------------------------------------------------
# T31 · Default chat-complete hook + audit envelope
# ---------------------------------------------------------------------------


def _resolve_version_metadata(*, declared_model: Optional[str] = None) -> Dict[str, Any]:
    """Return the active ``model_version`` / ``prompt_template_version`` /
    ``output_schema_version`` triple from :mod:`mcc.config.model_registry`.

    The function is intentionally defensive — it returns ``None`` for every
    field when the registry is unavailable (e.g. a unit test that never
    imported the config layer) so :class:`LlmCallResult` keeps backward
    compatibility. When the registry is loaded, the active spec is consulted
    even if the LLM response advertises a different model name (the response
    body's ``model`` field is not trusted as the source of truth; the registry
    is).
    """
    if _get_registry is None:
        return {
            "model_version": None,
            "prompt_template_version": None,
            "output_schema_version": None,
            "quantization": None,
            "expected_token_usage": None,
        }
    try:
        registry = _get_registry()
    except Exception:  # pragma: no cover — defensive
        return {
            "model_version": None,
            "prompt_template_version": None,
            "output_schema_version": None,
            "quantization": None,
            "expected_token_usage": None,
        }
    # Prefer the registry's active spec; fall back to the spec whose name
    # matches the LLM response body if available. This keeps the audit
    # trail honest when an upstream config swap races a long-running call.
    active = registry.active()
    spec = active
    if declared_model and declared_model != active.name:
        candidate = registry.get(declared_model)
        if candidate is not None:
            spec = candidate
    return {
        "model_version": getattr(spec, "model_version", None),
        "prompt_template_version": spec.prompt_template_version,
        "output_schema_version": spec.output_schema_version,
        "quantization": spec.quantization,
        "expected_token_usage": spec.expected_token_usage,
    }


def audit_envelope(
    result: "LlmCallResult",
    *,
    disclaimer: str = DISCLAIMER_TEXT,
    watermark: str = WATERMARK_VALUE,
) -> Dict[str, Any]:
    """Wrap a successful :class:`LlmCallResult` in the canonical audit envelope.

    The envelope mirrors the shape that the summarizer / API layer
    ultimately returns: ``summary_text`` (the model's content) plus the
    disclaimer + watermark fields the audit middleware expects to see on
    every LLM-derived payload. Tests use this directly to assert the
    invariant at the LLM-client boundary.
    """
    return {
        "summary_text": result.content or "",
        "referenced_chunk_ids": [],
        "disclaimer": disclaimer,
        "watermark": watermark,
        "ai_summary": True,
        "model": result.model,
        "endpoint": result.endpoint,
        "latency_ms": int(result.latency_ms),
        "degraded": bool(result.degraded),
    }


def default_disclaimer_envelope(result: "LlmCallResult") -> Dict[str, Any]:
    """Build the envelope and assert it satisfies the T31 invariant.

    The ``on_chat_complete`` hook on :class:`SglangClient` calls this by
    default. Tests can substitute their own hook to layer in audit-chain
    writes (see T11) or to inject failure scenarios.
    """
    payload = audit_envelope(result)
    # Import locally to avoid circular import with the audit package —
    # the audit module imports the LLM client only through lazy imports
    # in test paths.
    try:
        from mcc.audit.disclaimer import assert_llm_output_safe
    except Exception:  # pragma: no cover — defensive
        return payload
    assert_llm_output_safe(payload)
    return payload


def _default_chat_complete_hook(result: "LlmCallResult") -> Dict[str, Any]:
    """Default ``on_chat_complete`` implementation.

    Bound to :class:`SglangClient` instances when no override is supplied.
    Delegates to :func:`default_disclaimer_envelope` so the enforcement
    contract is one function (not two).
    """
    return default_disclaimer_envelope(result)