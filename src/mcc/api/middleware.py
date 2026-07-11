"""ASGI middleware for the MedReport Context Correlator FastAPI app.

Currently exposes:

* :class:`DisclaimerMiddleware` — forces disclaimer + watermark on any
  LLM output, delegated to :func:`mcc.audit.disclaimer.inject_disclaimer`.
* :class:`ResponsePostprocessorMiddleware` — T31 second gate: rewrites
  every JSON response that *looks like* an LLM output (regardless of
  whether the route is in the allow-list), and tags the response with
  ``X-MCC-Disclaimer: injected`` so the audit chain can confirm the
  backstop fired.
* :class:`RequestIdMiddleware` — assigns an ULID-ish request id and
  attaches it to ``state`` / ``X-Request-Id``.
* :class:`TimingMiddleware`    — records request latency on
  ``state.last_request_ms`` so the audit chain can attribute slow
  requests.

The disclaimer middleware is the production enforcement layer described
in :mod:`mcc.audit.disclaimer`. It runs **last** in the response
pipeline (closest to the route handler) so its rewrite wins over any
inner middleware that might try to mutate the same keys.

The original FastAPI middleware that lived here (T1 scaffolding)
intentionally stayed empty; this module replaces it.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from mcc.audit.disclaimer import (
    DISCLAIMER_TEXT,
    LLM_OUTPUT_KEYS,
    WATERMARK_VALUE,
    DisclaimerMiddleware as _DisclaimerMW,
    inject_disclaimer,
)

logger = logging.getLogger(__name__)


REQUEST_ID_HEADER = "X-Request-Id"
REQUEST_ID_ATTR = "mcc_request_id"


def new_request_id() -> str:
    """Return a new opaque request id (UUID4)."""
    return uuid.uuid4().hex


class RequestIdMiddleware:
    """Attach a stable request id to every request + response.

    If the inbound request already carries an ``X-Request-Id`` header,
    we honour it; otherwise we generate one. The id is stored on
    ``scope['state']`` (FastAPI dependency target) and on the ASGI
    ``scope`` itself so non-FastAPI layers can read it.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Extract existing X-Request-Id (case-insensitive).
        rid: Optional[str] = None
        for k, v in scope.get("headers") or []:
            if k.lower() == REQUEST_ID_HEADER.lower().encode("latin-1"):
                rid = v.decode("latin-1", errors="replace")
                break
        if not rid:
            rid = new_request_id()
        scope[REQUEST_ID_ATTR] = rid

        # Stash a "state" dict so FastAPI can find the request id without
        # us depending on starlette types.
        state = scope.setdefault("state", {})
        if hasattr(state, "__setitem__"):
            try:
                state[REQUEST_ID_ATTR] = rid
            except Exception:  # pragma: no cover — defensive
                pass

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                # Strip any inbound X-Request-Id header the client sent,
                # then re-emit the canonical one.
                headers = [
                    (k, v) for (k, v) in headers
                    if k.lower() != REQUEST_ID_HEADER.lower().encode("latin-1")
                ]
                headers.append((REQUEST_ID_HEADER.lower().encode("latin-1"), rid.encode("latin-1")))
                message = dict(message)
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_wrapper)


class TimingMiddleware:
    """Measure request latency and attach it to the ASGI scope."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = time.perf_counter()
        scope.setdefault("state", {})["mcc_request_start"] = start

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                elapsed_ms = int((time.perf_counter() - start) * 1000)
                state = scope.setdefault("state", {})
                state["mcc_last_request_ms"] = elapsed_ms
            await send(message)

        await self.app(scope, receive, send_wrapper)


# Re-export DisclaimerMiddleware under a stable name so app/main.py can
# import it from this module without reaching into the audit package.
DisclaimerMiddleware = _DisclaimerMW


class ResponsePostprocessorMiddleware:
    """T31 second-gate: catches LLM output payloads on *any* API path.

    Where :class:`DisclaimerMiddleware` only rewrites a configured allow-
    list of prefixes (``/search /diff /bundle /citation /audit /evidence``)
    and walks the JSON tree looking for :data:`~mcc.audit.disclaimer.LLM_OUTPUT_KEYS`,
    this middleware is the **broader** backstop:

    * It rewrites *every* JSON response that has at least one top-level
      key from :data:`~mcc.audit.disclaimer.LLM_OUTPUT_KEYS`, regardless
      of the URL prefix. A new endpoint added in the future that returns
      a ``summary`` / ``ai_summary`` / ``answer`` field will get its
      disclaimer injected without the developer needing to remember the
      allow-list.
    * It tags the rewritten response with ``X-MCC-Disclaimer: injected``
      so the audit chain and flight-check tools can confirm enforcement
      fired.
    * It is idempotent — calling it twice yields the same body.

    The middleware preserves the original status code (T12 bug fix) and
    bypasses non-JSON / empty responses the same way the inner middleware
    does. Run **outside** :class:`DisclaimerMiddleware` so the inner
    middleware's path-prefix rewrite happens first, then this one
    catches any leakage past it.
    """

    # Endpoints we should never touch (binary blobs, metrics scraping).
    EXCLUDED_PATHS: Tuple[str, ...] = (
        "/metrics",
        "/health",
        "/ready",
        "/docs",
        "/openapi.json",
        "/redoc",
    )

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path") or ""
        if any(path.startswith(p) for p in self.EXCLUDED_PATHS):
            await self.app(scope, receive, send)
            return

        chunks: List[bytes] = []
        response_started = {"value": False}
        response_status: List[int] = []
        response_headers: List[Tuple[bytes, bytes]] = []
        content_type: List[bytes] = []
        injected = {"value": False}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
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

        await self.app(scope, receive, send_wrapper)

        body = b"".join(chunks)
        ct = (content_type[0].decode("latin-1").lower() if content_type else "")
        if "application/json" in ct and body:
            new_body, did_inject = self._maybe_rewrite(body)
            if did_inject:
                injected["value"] = True
                body = new_body

        original_status = response_status[0] if response_status else 200
        new_headers: List[Tuple[bytes, bytes]] = []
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

    # ---- internals -------------------------------------------------------

    @staticmethod
    def _looks_like_llm_output(data: Any) -> bool:
        """Return True if the JSON payload has at least one LLM_OUTPUT_KEYS key."""
        if isinstance(data, dict):
            return any(k in LLM_OUTPUT_KEYS for k in data.keys())
        if isinstance(data, list) and data:
            first = data[0]
            return isinstance(first, dict) and any(k in LLM_OUTPUT_KEYS for k in first.keys())
        return False

    @staticmethod
    def _rewrite_one(payload: Dict[str, Any]) -> None:
        inject_disclaimer(payload, force=True)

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
                if isinstance(entry, dict):
                    self._rewrite_one(entry)
        elif isinstance(data, dict):
            self._rewrite_one(data)
        else:
            return body, False

        return json.dumps(data, ensure_ascii=False).encode("utf-8"), True


__all__ = [
    "DisclaimerMiddleware",
    "REQUEST_ID_ATTR",
    "REQUEST_ID_HEADER",
    "RequestIdMiddleware",
    "ResponsePostprocessorMiddleware",
    "TimingMiddleware",
    "new_request_id",
]