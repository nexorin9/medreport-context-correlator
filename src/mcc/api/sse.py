"""SSE helpers for streaming clinical search/diff output.

The module is intentionally framework-light: route handlers can pass any async or
sync iterator yielding dicts/strings, and the helper serializes them as
Server-Sent Events with a mandatory disclaimer event first.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable
from typing import Any

from fastapi.responses import StreamingResponse

from mcc.audit.disclaimer import DISCLAIMER_TEXT, WATERMARK_VALUE, inject_disclaimer


def encode_sse(data: dict[str, Any] | str, event: str | None = None) -> str:
    """Encode one SSE frame.

    Multi-line payloads are split into multiple ``data:`` lines according to the
    SSE grammar, so clients can reliably parse both JSON and text chunks.
    """

    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    lines: list[str] = []
    if event:
        lines.append(f"event: {event}")
    for line in str(payload).splitlines() or [""]:
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


async def _aiter(source: AsyncIterator[Any] | Iterable[Any]) -> AsyncIterator[Any]:
    if hasattr(source, "__aiter__"):
        async for item in source:  # type: ignore[union-attr]
            yield item
        return
    for item in source:  # type: ignore[union-attr]
        yield item
        await asyncio.sleep(0)


async def sse_event_stream(
    source: AsyncIterator[dict[str, Any] | str] | Iterable[dict[str, Any] | str],
    *,
    degraded: bool = False,
) -> AsyncIterator[str]:
    """Yield SSE frames and guarantee the first chunk carries responsibility text."""

    yield encode_sse(
        {
            "type": "disclaimer",
            "text": DISCLAIMER_TEXT,
            "watermark": WATERMARK_VALUE,
            "ai_summary": True,
            "degraded": degraded,
        },
        event="disclaimer",
    )
    async for item in _aiter(source):
        if isinstance(item, dict):
            payload = inject_disclaimer(dict(item))
            payload.setdefault("ai_summary", True)
            yield encode_sse(payload, event=item.get("event"))
        else:
            yield encode_sse(
                {
                    "type": "token",
                    "text": item,
                    "watermark": WATERMARK_VALUE,
                    "ai_summary": True,
                    "degraded": degraded,
                },
                event="token",
            )


def sse_response(
    source: AsyncIterator[dict[str, Any] | str] | Iterable[dict[str, Any] | str],
    *,
    degraded: bool = False,
) -> StreamingResponse:
    """Return a FastAPI StreamingResponse in text/event-stream format."""

    return StreamingResponse(
        sse_event_stream(source, degraded=degraded),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
