"""UnparsedAdapter — the universal fallback for unparseable report payloads.

This adapter is the **safety net** of the ingest pipeline. When no
source-specific adapter claims a payload (or one rejects it with
``IngestParseError``), this adapter guarantees that *the original bytes
survive* into ``IngestResult.unparsed_items`` and into a single
``Report(source_kind=UNPARSED)`` carrying the raw text inside
``text_chunks[].text``.

Critical invariants
-------------------

* ``can_handle`` returns ``True`` for *any* input — by design. The router
  never has to dispatch to it explicitly; we register it as the final
  fallback so a payload can never disappear.
* ``parse`` yields **at most one** ``Report`` per call. The Report has
  ``source_kind=SourceKind.UNPARSED``, ``items=[]`` (we never fabricate
  quantitative values), and exactly one ``TextChunk`` whose ``text`` is
  the verbatim original payload (truncated to a sane length).
* The unparsed Report is also added to the surrounding ``IngestResult``'s
  ``unparsed_items`` list by the router (via ``UnparsedItem``). Both
  representations are kept: the ``Report`` lets downstream pipeline stages
  treat unparsed reports uniformly with parsed ones, the ``UnparsedItem``
  preserves the audit trail of *why* this payload was rejected.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from pydantic import BaseModel, Field

from .adapter_base import AbstractReportAdapter, IngestParseError
from .schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)


# Cap how much raw text we hold per unparsed chunk — keeps memory bounded
# even if the upstream ESB sends a 200 MB blob.
_MAX_RAW_EXCERPT_CHARS = 64 * 1024  # 64 KiB


def _to_text(payload: Any) -> str:
    """Best-effort conversion of ``payload`` to a UTF-8 string for storage.

    Falls back to a lossy ``repr`` so we never lose track of *something*,
    even if the payload is a binary blob we cannot decode cleanly.
    """
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, (bytes, bytearray)):
        try:
            return payload.decode("utf-8")
        except UnicodeDecodeError:
            return payload.decode("utf-8", errors="replace")
    try:
        return str(payload)
    except Exception:  # pragma: no cover - defensive
        return repr(payload)


def _truncate(text: str, limit: int = _MAX_RAW_EXCERPT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…[truncated]…"


class UnparsedAdapter(AbstractReportAdapter):
    """Fallback adapter — refuses to drop payloads on the floor.

    Designed to be the *last* adapter registered on the ``AdapterRegistry``,
    so any payload that no source-specific adapter claimed will end up here.
    """

    # The chunk_id we generate is deterministic for a given (source_tag,
    # received_at_iso) pair, so the citation graph stays stable across
    # re-ingestion of the same payload.
    def _build_chunk_id(self, source_tag: Optional[str], received_at: datetime) -> str:
        ts = received_at.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        slug = (source_tag or "unparsed").replace("/", "_").replace(" ", "_")
        return f"unparsed::{slug}::{ts}"

    def _build_accession_no(self, payload: Any, content_type: Optional[str]) -> Optional[str]:
        # We do NOT fabricate an accession — only echo one back if the
        # payload had one in a recognizable field. This makes downstream
        # citation graphs honest.
        if isinstance(payload, dict):
            for key in ("accession_no", "accessionNo", "accession", "id"):
                v = payload.get(key)
                if isinstance(v, str) and v.strip():
                    return v.strip()
        return None

    def source_kind(self) -> SourceKind:
        return SourceKind.UNPARSED

    def can_handle(self, payload: Any, content_type: str | None = None) -> bool:
        # Always True. SourceRouter uses this as the final match.
        return True

    def parse(
        self,
        payload: Any,
        content_type: str | None = None,
        source_tag: Optional[str] = None,
        received_at: Optional[datetime] = None,
    ) -> Iterator[Report]:
        """Emit a single ``source_kind=UNPARSED`` Report carrying the raw text.

        Parameters
        ----------
        payload : Any
            Upstream payload (bytes, str, dict, etc.). Converted to text via
            :func:`_to_text`.
        content_type : str, optional
            Forwarded by SourceRouter to populate ``TextChunk.section``.
        source_tag : str, optional
            Caller-supplied identifier used in the synthesized ``chunk_id``
            (e.g. ``"esb_msg_4711"``). Falls back to ``"unparsed"``.
        received_at : datetime, optional
            UTC timestamp the payload entered ingest. Defaults to ``now``.
        """
        if received_at is None:
            received_at = datetime.now(tz=timezone.utc)
        elif received_at.tzinfo is None:
            raise IngestParseError("UnparsedAdapter.received_at must be timezone-aware")

        text = _to_text(payload)
        text = _truncate(text)
        if not text:
            raise IngestParseError(
                "UnparsedAdapter received an empty payload; refusing to emit an "
                "empty Report (would be audit-invisible)."
            )

        chunk_id = self._build_chunk_id(source_tag, received_at)
        section = (content_type or "OTHER").split(";", 1)[0].strip().lower() or "other"
        # Whitelist-ish: section values flow into DB columns; tag them safely.
        safe_section = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in section)
        safe_section = safe_section or "other"

        chunk = TextChunk(chunk_id=chunk_id, section=safe_section, text=text)
        accession = self._build_accession_no(payload, content_type)
        # We annotate the warning list with the original content-type so
        # operators can grep for "why was this PDF unparsed".
        warning_parts = [
            f"UnparsedAdapter fallback engaged for payload type {type(payload).__name__}"
        ]
        if content_type:
            warning_parts.append(f"content_type={content_type}")
        if source_tag:
            warning_parts.append(f"source_tag={source_tag}")

        report = Report(
            type="UNPARSED",
            source_kind=SourceKind.UNPARSED,
            patient_id="UNKNOWN",  # Must be re-attached by the orchestrator when known.
            accession_no=accession,
            observed_at=received_at,
            items=[],
            text_chunks=[chunk],
            ref_snapshot_at=received_at,  # No real ref snapshot; use receive time as honest placeholder.
            ref_snapshot=None,
            warnings=warning_parts,
        )
        yield report


__all__ = ["UnparsedAdapter"]
