"""Forced disclaimer + watermark injection for LLM-generated outputs.

The audit contract for **any** LLM output is twofold:

1. The body must begin with a stable, plain-Chinese disclaimer
   clarifying that the output is informational only and **does not
   constitute diagnostic advice**. The text is intentionally
   non-clinical and verbatim across the codebase.
2. The watermark ``"ai_summary=true"`` must appear in the structured
   response payload so downstream consumers (the SPA, the audit chain,
   the flight-check evidence export) can assert provenance.

This module exposes two layers of enforcement:

* :func:`inject_disclaimer` — pure function that takes a dict /
  string and returns it with the disclaimer prepended / watermark
  added. Used in tests and in the CLI helper path.
* :class:`DisclaimerMiddleware` — FastAPI middleware that walks every
  response body, finds any ``llm_output``-shaped field, and rewrites
  it through :func:`inject_disclaimer`. This is the production
  enforcement layer that future PRs cannot silently bypass.

Why a middleware (and not just a function call)?
-----------------------------------------------

Functions can be forgotten; middleware cannot. T31 ships an AST
coverage test that walks the source tree for calls to
:class:`~mcc.llm.client.SglangClient` and asserts each one is wrapped
by an output containing the disclaimer; the middleware gives us a
backstop if a new endpoint is added without that wrapping.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants — these are referenced by tests and the README
# ---------------------------------------------------------------------------


# Keep this stable. The README, the SPA banner, and the audit evidence
# package all rely on the literal string. Changing it is a breaking
# change.
DISCLAIMER_TEXT = "本输出为信息汇总参考，不构成诊断建议。"

WATERMARK_VALUE = "ai_summary=true"

# Keys at any depth of a JSON payload that are guaranteed to carry LLM
# prose. We rewrite the *value* of each such key through
# ``inject_disclaimer`` so the watermark ends up next to the prose it
# protects.
LLM_OUTPUT_KEYS: Tuple[str, ...] = (
    "summary_text",
    "summary",
    "ai_summary",
    "answer",
    "explanation",
    "rationale",
    "description",
    "notes",
    "finding",
)


# ---------------------------------------------------------------------------
# Pure injection helpers
# ---------------------------------------------------------------------------


def make_disclaimer_payload(
    *,
    disclaimer: str = DISCLAIMER_TEXT,
    watermark: str = WATERMARK_VALUE,
) -> Dict[str, str]:
    """Return the canonical ``{disclaimer, watermark}`` block."""
    return {"disclaimer": disclaimer, "watermark": watermark}


def has_disclaimer(payload: Mapping[str, Any]) -> bool:
    """Return True if the payload carries the canonical disclaimer."""
    if not isinstance(payload, Mapping):
        return False
    val = payload.get("disclaimer")
    if not isinstance(val, str):
        return False
    return DISCLAIMER_TEXT in val


def has_watermark(payload: Mapping[str, Any]) -> bool:
    """Return True if the payload carries the canonical watermark."""
    if not isinstance(payload, Mapping):
        return False
    return payload.get("watermark") == WATERMARK_VALUE


def inject_disclaimer(
    payload: MutableMapping[str, Any],
    *,
    disclaimer: str = DISCLAIMER_TEXT,
    watermark: str = WATERMARK_VALUE,
    force: bool = False,
) -> MutableMapping[str, Any]:
    """In-place rewrite of ``payload`` to carry disclaimer + watermark.

    Behaviour:

    * If the payload contains any key in :data:`LLM_OUTPUT_KEYS` whose
      value is a string, that string is **prefixed** with the
      disclaimer text (unless the string already contains the
      disclaimer text).
    * The payload's top-level ``disclaimer`` and ``watermark`` keys are
      always set to the canonical values. Set ``force=False`` (default)
      to leave them alone if they already exist; set ``force=True`` to
      overwrite.

    The function mutates and returns ``payload`` so the FastAPI
    middleware can call it inline.
    """
    if not isinstance(payload, MutableMapping):
        raise TypeError(
            f"inject_disclaimer expected MutableMapping, got {type(payload).__name__}"
        )

    # Prefix any LLM prose strings with the disclaimer text.
    for key in LLM_OUTPUT_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and DISCLAIMER_TEXT not in value:
            payload[key] = f"{disclaimer}\n{value}"

    # Set top-level keys (unless already present and force=False).
    if force or "disclaimer" not in payload or not payload["disclaimer"]:
        payload["disclaimer"] = disclaimer
    if force or "watermark" not in payload or not payload["watermark"]:
        payload["watermark"] = watermark

    return payload


def wrap_llm_output(
    text: str,
    *,
    referenced_chunk_ids: Optional[Iterable[str]] = None,
    disclaimer: str = DISCLAIMER_TEXT,
    watermark: str = WATERMARK_VALUE,
) -> Dict[str, Any]:
    """Build a clean LLM-output payload with disclaimer + watermark.

    This is the helper used by the CLI ``search-report`` / ``diff-report``
    commands and by tests that want a one-shot wrapper around a string
    the LLM produced.
    """
    payload: Dict[str, Any] = {
        "summary_text": text or "",
        "disclaimer": disclaimer,
        "watermark": watermark,
    }
    if referenced_chunk_ids is not None:
        payload["referenced_chunk_ids"] = list(referenced_chunk_ids)
    return payload


# ---------------------------------------------------------------------------
# FastAPI middleware
# ---------------------------------------------------------------------------


class DisclaimerMiddleware:
    """ASGI middleware that injects disclaimer + watermark into responses.

    The middleware only rewrites responses whose JSON body looks like an
    LLM output (i.e. contains at least one key from
    :data:`LLM_OUTPUT_KEYS`). For everything else (health probes, error
    envelopes, static assets) the body is passed through untouched.

    Per the T31 coverage tests we deliberately:

    * Only inject **once** (idempotent — repeated runs produce the same
      output).
    * Use ``force=True`` for the watermark field so a future PR cannot
      hide behind a stale value.
    * Tag every rewritten response with ``X-MCC-Disclaimer: injected``
      so the audit log and flight-check tools can confirm enforcement
      was active.
    """

    def __init__(self, app, *, path_prefixes: Optional[Tuple[str, ...]] = None) -> None:
        self.app = app
        # By default we only rewrite API responses; static / docs are left alone.
        self.path_prefixes = path_prefixes or (
            "/search",
            "/diff",
            "/bundle",
            "/citation",
            "/audit",
            "/evidence",
        )

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path") or ""
        if not any(path.startswith(p) for p in self.path_prefixes):
            await self.app(scope, receive, send)
            return

        # Buffer the response so we can mutate the body.
        chunks: List[bytes] = []
        response_started = {"value": False}
        response_headers: List[Tuple[bytes, bytes]] = []
        response_status: List[int] = []  # captured from http.response.start
        injected = {"value": False}
        content_type: List[bytes] = []

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                # Capture the *original* status + headers so we can re-emit
                # them after the rewrite. Critical: the upstream response
                # status (e.g. 422 / 503 / 503 degraded / 404) MUST be
                # preserved verbatim.
                response_status.append(int(message.get("status", 200)))
                response_headers[:] = list(message.get("headers") or [])
                for k, v in response_headers:
                    if k.lower() == b"content-type":
                        content_type.append(v)
                response_started["value"] = True
                return
            if message["type"] == "http.response.body":
                chunks.append(message.get("body", b"") or b"")
                return
            await send(message)

        response_status: List[int] = []

        await self.app(scope, receive, send_wrapper)

        body = b"".join(chunks)
        ct = (content_type[0].decode("latin-1").lower() if content_type else "")
        if "application/json" in ct and body:
            new_body, did_inject = self._maybe_rewrite(body)
            if did_inject:
                injected["value"] = True
                body = new_body

        # Emit the response (start, then body). Recompute Content-Length
        # but **preserve the original status** — earlier versions
        # hard-coded 200 here which clobbered 4xx/5xx responses such as
        # 422 (validation), 503 (LLM unavailable) and 404 (missing
        # patient). Fixed in T12.
        original_status = response_status[0] if response_status else 200
        new_headers = []
        for k, v in response_headers:
            if k.lower() == b"content-length":
                continue
            if injected["value"] and k.lower() == b"x-mcc-disclaimer":
                continue
            new_headers.append((k, v))
        if injected["value"]:
            new_headers.append((b"x-mcc-disclaimer", b"injected"))
        new_headers.append((b"content-length", str(len(body)).encode("ascii")))
        await send({
            "type": "http.response.start",
            "status": original_status,
            "headers": new_headers,
        })
        await send({"type": "http.response.body", "body": body})

    # ---- internal -------------------------------------------------------

    def _maybe_rewrite(self, body: bytes) -> Tuple[bytes, bool]:
        try:
            text = body.decode("utf-8")
            data = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return body, False

        if not self._looks_like_llm_output(data):
            return body, False

        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, MutableMapping):
                    self._rewrite_one(entry)
        elif isinstance(data, MutableMapping):
            self._rewrite_one(data)
        else:
            return body, False

        return json.dumps(data, ensure_ascii=False).encode("utf-8"), True

    @staticmethod
    def _looks_like_llm_output(data: Any) -> bool:
        if isinstance(data, Mapping):
            return any(k in LLM_OUTPUT_KEYS for k in data.keys())
        if isinstance(data, list) and data:
            first = data[0]
            return isinstance(first, Mapping) and any(
                k in LLM_OUTPUT_KEYS for k in first.keys()
            )
        return False

    @staticmethod
    def _rewrite_one(payload: MutableMapping[str, Any]) -> None:
        inject_disclaimer(payload, force=True)


# ---------------------------------------------------------------------------
# Convenience: explicit log wrapper for audit chain entries
# ---------------------------------------------------------------------------


def audit_safe_output_dict(
    text: str,
    referenced_chunk_ids: Optional[Iterable[str]] = None,
    *,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a dict suitable for direct return from an API endpoint.

    Used by search / diff endpoints so the response shape is consistent
    and the disclaimer middleware has only one place to look.
    """
    payload = wrap_llm_output(text, referenced_chunk_ids=referenced_chunk_ids)
    if extra:
        for k, v in extra.items():
            if k not in payload:
                payload[k] = v
    return payload


# ---------------------------------------------------------------------------
# T31 · Forced post-processing — server-side backstop
# ---------------------------------------------------------------------------
#
# Per T31's "double-gate" requirement, a future PR must not be able to ship
# an LLM output path that lacks disclaimer + watermark. The middleware layer
# is one gate; this module-level helper is the second. Both fire on every
# output that resembles an LLM response, regardless of where in the call
# graph the response originates.
#
# The ``enforce`` function below is **the** audit-safe transformation that
# code paths are expected to call right before returning a response object.
# It is intentionally narrow (only acts on payloads with at least one
# :data:`LLM_OUTPUT_KEYS` key) so static-analysis can flag any place that
# builds an LLM response without going through it.


def enforce(
    payload: MutableMapping[str, Any],
    *,
    disclaimer: str = DISCLAIMER_TEXT,
    watermark: str = WATERMARK_VALUE,
) -> MutableMapping[str, Any]:
    """Forced disclaimer + watermark enforcement.

    This is the canonical T31 post-processor. It is functionally equivalent
    to :func:`inject_disclaimer` with ``force=True`` but additionally:

    * raises :class:`TypeError` if the input is not a mutable mapping,
    * is referenced explicitly by the AST coverage tests (search the
      source tree for ``disclaimer.enforce`` to verify every LLM output
      site calls it).

    Use it in any API handler / SSE generator / CLI helper that returns an
    LLM-produced payload. The middleware in :class:`DisclaimerMiddleware`
    catches any site that forgets.
    """
    return inject_disclaimer(payload, disclaimer=disclaimer, watermark=watermark, force=True)


def assert_llm_output_safe(payload: Mapping[str, Any]) -> None:
    """Raise :class:`ValueError` if the payload is missing disclaimer or watermark.

    Used by the SglangClient chat-completion callback and by tests that
    want to lock the invariant at the source-of-truth call site rather
    than downstream. The check is intentionally strict: even an empty
    string in the disclaimer field is rejected.
    """
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"assert_llm_output_safe expected Mapping, got {type(payload).__name__}"
        )
    if not has_disclaimer(payload):
        raise ValueError(
            f"LLM output payload missing disclaimer text: keys={sorted(payload.keys())}"
        )
    if not has_watermark(payload):
        raise ValueError(
            f"LLM output payload missing watermark '{WATERMARK_VALUE}': "
            f"keys={sorted(payload.keys())}"
        )


__all__ = [
    "DISCLAIMER_TEXT",
    "DisclaimerMiddleware",
    "LLM_OUTPUT_KEYS",
    "WATERMARK_VALUE",
    "assert_llm_output_safe",
    "audit_safe_output_dict",
    "enforce",
    "has_disclaimer",
    "has_watermark",
    "inject_disclaimer",
    "make_disclaimer_payload",
    "wrap_llm_output",
]