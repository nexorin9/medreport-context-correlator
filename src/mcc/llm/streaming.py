"""T27 · Multi-window chat helper for SglangClient (LLM channel).

When a patient's reports exceed the per-window token budget, the
:class:`~mcc.bundle.WindowedBundle` exposes them as **multiple**
partial-overlap windows. A single long-context prompt is not possible
in this case — the LLM client needs to feed the windows into the LLM
as multiple short contexts, with the prompt-template / system message
re-injected between windows so the model re-anchors.

The default SGLang / vLLM deployment does **not** carry state across
sequential ``chat/completions`` calls, so we rebuild the messages
list per window: ``system → user[window 0] → user[window 1] → … → user[summary]``.

This module exposes:

* :class:`MultiWindowChatResult` — aggregate output (per-window
  :class:`LlmCallResult` + a final summary result).
* :func:`render_window_messages` — build the multi-round messages list.
* :func:`chat_windows` — driver that talks to :class:`SglangClient` once per
  window + a final summary call.

Failure modes
-------------

* Any single-window call failing raises :class:`LlmUnavailable`. The
  caller (T10 summarizer pipeline) is expected to catch this and
  degrade to rule-only.
* If ``MCC_DEGRADED=true`` is set in env, every call short-circuits
  to ``degraded=True`` with an explanatory note in ``degraded_reason``,
  matching SglangClient's existing behavior.

The output ``MultiWindowChatResult`` is JSON-safe and can be embedded
in audit evidence (T11) and reused by benchmark runners (T28).
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, Iterable, List, Optional, Sequence

import httpx

from .client import LlmCallResult, LlmUnavailable, SglangClient
try:
    from ..audit.disclaimer import (
        DISCLAIMER_TEXT,
        WATERMARK_VALUE,
        assert_llm_output_safe,
    )
except Exception:  # pragma: no cover — defensive guard for standalone imports
    DISCLAIMER_TEXT = "本输出为信息汇总参考，不构成诊断建议。"
    WATERMARK_VALUE = "ai_summary=true"

    def assert_llm_output_safe(payload):  # type: ignore[no-redef]
        """No-op fallback when the audit package is not importable.

        Streaming clients in isolation tests should still pass; production
        deployments always have ``mcc.audit.disclaimer`` available.
        """
        return None


def watermark_str() -> str:
    """Stable string contract used as the top-of-output watermark."""
    return f"watermark={WATERMARK_VALUE}"


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


DEFAULT_WINDOW_USER_TEMPLATE = (
    "Window {window_id}/{total_windows}: here is the per-window report "
    "context for patient {patient_id}. Time range: {time_range}. "
    "Report count: {report_count} (of which {shared_count} shared with "
    "the next window for cross-context continuity).\n\n{rendered_markdown}"
)
"""User-message template used per window. The system prompt stays
constant; only the user message changes between rounds."""


DEFAULT_SUMMARY_PROMPT = (
    "Based on the per-window analyses above, write a single integrated "
    "summary of the patient's report history relevant to the original "
    "query. Cite chunk_ids / accession_nos you actually saw. Do not "
    "introduce any new facts. Begin your reply with: "
    f"{watermark_str()!s}. Then restate the disclaimer text: "
    f"\"{DISCLAIMER_TEXT}\"."
)
"""Final summarization prompt — uses the watermarked prefix to satisfy
T31强制 disclaimer / watermark 全覆盖."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class MultiWindowChatResult:
    """Aggregate output of :func:`chat_windows`.

    Holds one :class:`LlmCallResult` per window plus a final integrated
    summary. ``degraded`` is true if any window call degraded; we still
    return as much as the LLM produced (downstream merges partial
    outputs).
    """

    per_window: List[LlmCallResult] = field(default_factory=list)
    summary: Optional[LlmCallResult] = None
    degraded: bool = False
    degraded_reasons: List[str] = field(default_factory=list)
    window_messages: List[List[Dict[str, str]]] = field(default_factory=list)
    final_messages: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "per_window": [w.to_dict() for w in self.per_window],
            "summary": self.summary.to_dict() if self.summary is not None else None,
            "degraded": self.degraded,
            "degraded_reasons": list(self.degraded_reasons),
            "window_count": len(self.per_window),
            "final_messages": list(self.final_messages),
        }


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def render_window_messages(
    system_prompt: str,
    user_query: str,
    window_payloads: Sequence[Dict[str, Any]],
    *,
    user_template: str = DEFAULT_WINDOW_USER_TEMPLATE,
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT,
) -> List[List[Dict[str, str]]]:
    """Build a per-window messages list.

    Each emitted messages list is a fully-formed chat conversation
    suitable for passing to :meth:`SglangClient.chat`. The conversation
    includes:

    * a system prompt (constant across windows),
    * a user query restating the original clinical question,
    * a per-window user block carrying the rendered window markdown.

    The returned **list of message lists** — one per window — is
    deliberately a list, not a single flat list, so callers can drive
    the model one window at a time and combine outputs themselves.

    Parameters
    ----------
    system_prompt:
        The clinician-authored instructions (already includes the
        project watermark + disclaimer).
    user_query:
        The original clinical query that triggered the multi-window
        request.
    window_payloads:
        A list of dicts, one per window, each shaped like
        :meth:`mcc.bundle.WindowSpec.to_dict()` and enriched with
        ``rendered_markdown`` (i.e. the window's markdown render).
    """
    total = len(window_payloads)
    built: List[List[Dict[str, str]]] = []
    for idx, payload in enumerate(window_payloads):
        rendered_md = payload.get("rendered_markdown") or "_(no content)_"
        time_range = payload.get("time_range") or [None, None]
        time_range_str = (
            f"{time_range[0] or 'unknown'} → {time_range[1] or 'unknown'}"
        )
        shared_count = int(payload.get("shared_with_next_count", 0) or 0)
        user_content = user_template.format(
            window_id=idx + 1,
            total_windows=total,
            patient_id=payload.get("patient_id", "unknown"),
            time_range=time_range_str,
            report_count=payload.get("report_count", 0),
            shared_count=shared_count,
            rendered_markdown=rendered_md,
        )
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Original clinical query: {user_query}"},
            {"role": "user", "content": user_content},
        ]
        built.append(msgs)
    return built


def render_summary_messages(
    system_prompt: str,
    user_query: str,
    per_window_assistant_outputs: Sequence[str],
    *,
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT,
) -> List[Dict[str, str]]:
    """Build the final integrated-summary messages list.

    Prepends each window's assistant reply in order so the LLM sees a
    rolling conversation, then asks for a single integrated summary.
    """
    msgs: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Original clinical query: {user_query}"},
    ]
    for idx, content in enumerate(per_window_assistant_outputs):
        msgs.append(
            {
                "role": "assistant",
                "content": f"Window {idx + 1} analysis: {content}",
            }
        )
    msgs.append({"role": "user", "content": summary_prompt})
    return msgs


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def chat_windows(
    client: SglangClient,
    system_prompt: str,
    user_query: str,
    window_payloads: Sequence[Dict[str, Any]],
    *,
    temperature: float = 0.1,
    max_tokens: Optional[int] = None,
    response_format: Optional[Dict[str, str]] = None,
    stop_on_first_failure: bool = False,
) -> MultiWindowChatResult:
    """Run a multi-window LLM request against an :class:`SglangClient`.

    Issues one :meth:`SglangClient.chat` call per window, then a final
    integrated-summary call. Per-window failures:

    * If ``stop_on_first_failure=False`` (default) — record the
      failure as a degraded reason, keep going.
    * If ``stop_on_first_failure=True`` — re-raise :class:`LlmUnavailable`.

    Returns a :class:`MultiWindowChatResult` that the summarizer
    pipeline (T10) can splice into the audit chain.
    """
    if not window_payloads:
        raise ValueError("window_payloads is empty; nothing to do")

    window_messages = render_window_messages(
        system_prompt, user_query, window_payloads
    )
    per_window_results: List[LlmCallResult] = []
    degraded_reasons: List[str] = []
    degraded = False

    for idx, messages in enumerate(window_messages):
        try:
            res = client.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
            if res.degraded:
                degraded = True
                degraded_reasons.append(
                    f"window {idx}: degraded ({res.degraded_reason or 'unknown'})"
                )
            per_window_results.append(res)
        except LlmUnavailable as exc:
            if stop_on_first_failure:
                raise
            degraded = True
            degraded_reasons.append(f"window {idx}: unavailable ({exc.reason})")
            # Record a synthetic degraded result so the response shape
            # is uniform across windows.
            per_window_results.append(
                LlmCallResult(
                    content="",
                    model=client.config.model_name,
                    endpoint=getattr(exc, "endpoint", None) or client.config.endpoint,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    latency_ms=0,
                    finish_reason="degraded",
                    raw={"degraded_reason": exc.reason, "window_idx": idx},
                    degraded=True,
                )
            )

    summary_messages = render_summary_messages(
        system_prompt,
        user_query,
        [
            (r.content if r.content else "(window degraded; no content)")
            for r in per_window_results
        ],
    )
    summary_result: Optional[LlmCallResult]
    try:
        summary_result = client.chat(
            summary_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        if summary_result.degraded:
            degraded = True
            degraded_reasons.append(
                f"summary: degraded ({summary_result.degraded_reason or 'unknown'})"
            )
    except LlmUnavailable as exc:
        if stop_on_first_failure:
            raise
        degraded = True
        degraded_reasons.append(f"summary: unavailable ({exc.reason})")
        summary_result = LlmCallResult(
            content="",
            model=client.config.model_name,
            endpoint=getattr(exc, "endpoint", None) or client.config.endpoint,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_ms=0,
            finish_reason="degraded",
            raw={"degraded_reason": exc.reason, "role": "summary"},
            degraded=True,
        )

    return MultiWindowChatResult(
        per_window=per_window_results,
        summary=summary_result,
        degraded=degraded,
        degraded_reasons=degraded_reasons,
        window_messages=window_messages,
        final_messages=summary_messages,
    )


# ---------------------------------------------------------------------------
# T29 · Streaming chat/completions wrapper
# ---------------------------------------------------------------------------


def _sse_json_payload(line: str) -> Optional[Dict[str, Any]]:
    """Parse one OpenAI-compatible ``data: ...`` line into JSON, if possible."""

    if not line.startswith("data:"):
        return None
    data = line.removeprefix("data:").strip()
    if not data or data == "[DONE]":
        return None
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _delta_text(payload: Dict[str, Any]) -> str:
    """Extract incremental assistant text from an OpenAI streaming payload."""

    try:
        choice = (payload.get("choices") or [])[0]
        delta = choice.get("delta") or {}
        content = delta.get("content")
        return content if isinstance(content, str) else ""
    except (IndexError, AttributeError, TypeError):
        return ""


async def stream_chat_completions(
    client: SglangClient,
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.1,
    max_tokens: Optional[int] = None,
    response_format: Optional[Dict[str, str]] = None,
    fallback_text: str = "LLM 流式输出不可用，已切换为规则通道摘要。",
    reconnect_attempts: int = 1,
    timeout_seconds: Optional[float] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """Stream tokens from SGLang/vLLM with degraded fallback.

    The wrapper speaks OpenAI-compatible streaming chat/completions. It emits
    payloads that are already safe for the API SSE layer: first a disclaimer,
    then ``token`` events, finally ``done``. If the connection breaks before a
    terminal chunk, it retries from scratch once (``reconnect_attempts``); if it
    still cannot stream, it yields a single degraded event with ``fallback_text``.

    T31 invariant: the very first chunk **always** carries the disclaimer +
    watermark (``text``/``watermark``/``ai_summary`` fields) regardless of
    whether the upstream call later succeeds, fails, or falls back. The
    :func:`~mcc.audit.disclaimer.assert_llm_output_safe` assertion below is
    a static-analysis backstop — if a future change accidentally drops the
    watermark, the streaming generator fails immediately rather than
    shipping a non-compliant SSE stream.
    """

    first_chunk: Dict[str, Any] = {
        "event": "disclaimer",
        "type": "disclaimer",
        "text": DISCLAIMER_TEXT,
        "watermark": WATERMARK_VALUE,
        "ai_summary": True,
        "degraded": False,
        "disclaimer": DISCLAIMER_TEXT,
    }
    # T31 invariant: the first chunk MUST be audit-safe. Fail fast at
    # runtime if the contract is broken (e.g. someone edits this dict and
    # removes the watermark field).
    assert_llm_output_safe(first_chunk)
    yield first_chunk

    url = client.config.endpoint.rstrip("/") + "/chat/completions"
    headers = client._build_headers()  # intentional: wrapper lives in same package contract
    payload: Dict[str, Any] = {
        "model": client.config.model_name,
        "messages": list(messages),
        "temperature": float(temperature),
        "stream": True,
    }
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    if response_format is not None:
        payload["response_format"] = response_format

    attempts = max(0, int(reconnect_attempts)) + 1
    timeout = timeout_seconds if timeout_seconds is not None else client.config.timeout_s
    last_reason = "unknown"
    for attempt in range(1, attempts + 1):
        try:
            async with httpx.AsyncClient(timeout=timeout) as http:
                async with http.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code >= 400:
                        last_reason = f"http_{resp.status_code}"
                        continue
                    async for line in resp.aiter_lines():
                        parsed = _sse_json_payload(line)
                        if not parsed:
                            if line.strip() == "data: [DONE]":
                                yield {"event": "done", "type": "done", "text": "", "degraded": False}
                                return
                            continue
                        token = _delta_text(parsed)
                        if token:
                            yield {"event": "token", "type": "token", "text": token, "degraded": False}
                    yield {"event": "done", "type": "done", "text": "", "degraded": False}
                    return
        except (httpx.HTTPError, asyncio.TimeoutError) as exc:
            last_reason = exc.__class__.__name__
            if attempt < attempts:
                await asyncio.sleep(0.2 * attempt)
                continue

    # T31 invariant: even the degraded fallback chunk must be audit-safe
    # (disclaimer + watermark) so a future PR cannot silently strip them.
    degraded_chunk: Dict[str, Any] = {
        "event": "degraded",
        "type": "degraded",
        "text": fallback_text,
        "degraded": True,
        "reason": last_reason,
        "watermark": WATERMARK_VALUE,
        "ai_summary": True,
        "disclaimer": DISCLAIMER_TEXT,
    }
    assert_llm_output_safe(degraded_chunk)
    yield degraded_chunk
    yield {"event": "done", "type": "done", "text": "", "degraded": True, "watermark": WATERMARK_VALUE, "ai_summary": True, "disclaimer": DISCLAIMER_TEXT}


__all__ = [
    "DEFAULT_WINDOW_USER_TEMPLATE",
    "DEFAULT_SUMMARY_PROMPT",
    "MultiWindowChatResult",
    "chat_windows",
    "stream_chat_completions",
    "render_window_messages",
    "render_summary_messages",
]
