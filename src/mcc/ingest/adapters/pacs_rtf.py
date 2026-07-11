"""PACS RTF report adapter.

Some RIS / dictation-transcription pipelines emit RTF instead of PDF
(Dragon Medical, older Carestream, voice-template exports). RTF is a
control-word dialect; we strip the control words and section-split the
plain-text residue into :class:`TextChunk` rows just like the PDF adapter.

We deliberately do not depend on third-party RTF libraries (e.g. striprtf)
to keep the deployment footprint small — a small but correct control-word
stripper covers the vast majority of clinical RTF we have seen in the wild.
Anything we cannot strip falls back to UnparsedAdapter rather than guessing.

Failure policy
--------------

* A payload that does not look like RTF (``\\rtf`` magic or
  ``content_type='application/rtf'``) is rejected at ``can_handle``.
* An "RTF-shaped" payload that we cannot decode to plausible text raises
  :class:`IngestParseError`. The router catches that and emits an
  UnparsedItem with the original bytes preserved.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Iterator, List, Optional

from ..adapter_base import AbstractReportAdapter, IngestParseError
from ..schema import AbnormalFlag, Report, ReportItem, SourceKind, TextChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_RTF_MAGIC = b"{\\rtf"

# A bare-bones RTF control-word table. We handle the ones that show up in
# clinical dictation exports; anything else is dropped. Hex escapes (\'hh)
# and Unicode escapes (ሴ) are decoded.
_HEX_ESCAPE_RE = re.compile(r"\\'([0-9a-fA-F]{2})")
_UNICODE_ESCAPE_RE = re.compile(r"\\u(-?\d+)\?")
_DEST_RE = re.compile(r"\\[a-zA-Z]+-?\d* ?")  # any \control word, optional numeric arg


def _to_bytes(payload: Any) -> bytes:
    if payload is None:
        return b""
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    if isinstance(payload, str):
        return payload.encode("latin-1", errors="replace")
    try:
        data = payload.read()  # type: ignore[attr-defined]
    except AttributeError:
        return str(payload).encode("utf-8", errors="replace")
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    return str(data).encode("utf-8", errors="replace")


def _looks_like_rtf(payload: Any, content_type: Optional[str]) -> bool:
    if content_type and content_type.lower() in {
        "application/rtf",
        "text/rtf",
        "text/richtext",
    }:
        return True
    raw = _to_bytes(payload)
    head = raw.lstrip()[:64]
    return head.startswith(_RTF_MAGIC) or head.startswith(b"{\\rtf")


def _strip_rtf(raw: bytes) -> str:
    """Decode RTF → plain text using only the stdlib.

    The implementation:

    1. Decode bytes as latin-1 so any byte is a valid code point.
    2. Expand ``\'hh`` hex escapes to the corresponding character.
    3. Expand ``\\uNNNN?`` Unicode escapes.
    4. Drop RTF control words (\\par, \\b, \\i, …).
    5. Strip the trailing ``}`` of groups and collapse whitespace.
    """
    text = raw.decode("latin-1", errors="replace")

    # Hex escapes: \'hh → chr(0xhh).
    def _hex_sub(m: "re.Match[str]") -> str:
        try:
            return chr(int(m.group(1), 16))
        except ValueError:
            return ""

    text = _HEX_ESCAPE_RE.sub(_hex_sub, text)

    # Unicode escapes: \uNNNN?
    def _uni_sub(m: "re.Match[str]") -> str:
        try:
            return chr(int(m.group(1)))
        except ValueError:
            return ""

    text = _UNICODE_ESCAPE_RE.sub(_uni_sub, text)

    # Drop destination / control words. The destination regex matches
    # things like "\\par", "\\b0", "\\loch\\f0", "\\'hh" (already replaced).
    text = _DEST_RE.sub("", text)

    # Strip braces and backslash-punctuation like \{, \}, \\.
    text = text.replace("{", "").replace("}", "")
    text = text.replace("\\\\", "").replace("\\{", "").replace("\\}", "")
    text = text.replace("\\~", " ").replace("\\-", "")
    text = text.replace("\\*\\MERGEFORMAT", "")

    # Collapse whitespace runs but keep newlines for paragraph splitting.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Reuse the same section grammar as the PDF adapter for consistency.
_SECTION_HEAD_RE = re.compile(
    r"^\s*("
    + "|".join(
        (
            "IMPRESSIONS",
            "IMPRESSION",
            "CONCLUSIONS",
            "CONCLUSION",
            "FINDINGS",
            "FINDING",
            "RECOMMENDATION",
            "RECOMMENDATIONS",
            "CLINICAL_HISTORY",
            "CLINICAL HISTORY",
            "HISTORY",
            "TECHNIQUE",
            "COMPARISON",
        )
    )
    + r")\s*[:\-]?\s*$",
    re.IGNORECASE,
)


def _section_of(line: str, current: str) -> str:
    m = _SECTION_HEAD_RE.match(line)
    if not m:
        return current
    name = m.group(1).strip().upper().replace(" ", "_")
    if name in ("IMPRESSIONS", "IMPRESSION"):
        return "IMPRESSION"
    if name in ("FINDING", "FINDINGS"):
        return "FINDING"
    if name in ("CONCLUSION", "CONCLUSIONS"):
        return "CONCLUSION"
    if name in ("RECOMMENDATION", "RECOMMENDATIONS"):
        return "RECOMMENDATION"
    if name in {"CLINICAL_HISTORY", "CLINICAL HISTORY"}:
        return "CLINICAL_HISTORY"
    return name


def _split_into_chunks(plain: str) -> List[TextChunk]:
    """Paragraph-by-paragraph section split, same idiom as PacsPdfAdapter."""
    chunks: List[TextChunk] = []
    current = "OTHER"
    buffer: List[str] = []
    seq = 0

    def flush() -> None:
        nonlocal seq
        if not buffer:
            return
        text = "\n".join(buffer).strip()
        if text:
            seq += 1
            chunks.append(
                TextChunk(
                    chunk_id=f"PACS-RTF-{seq:03d}",
                    section=current,
                    text=text,
                )
            )
        buffer.clear()

    for raw_line in plain.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            flush()
            continue
        sec = _section_of(line, current)
        if sec != current and _SECTION_HEAD_RE.match(line):
            flush()
            current = sec
            continue
        buffer.append(line)
    flush()
    return chunks


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class PacsRtfAdapter(AbstractReportAdapter):
    """Parse PACS RTF narratives into canonical :class:`Report`s."""

    def source_kind(self) -> SourceKind:
        return SourceKind.PACS_RTF

    def can_handle(self, payload: Any, content_type: str | None = None) -> bool:
        if not _looks_like_rtf(payload, content_type):
            return False
        raw = _to_bytes(payload)
        return raw.lstrip()[:5] == b"{\\rtf"

    def parse(
        self, payload: Any, content_type: str | None = None
    ) -> Iterator[Report]:
        raw = _to_bytes(payload)
        if not raw or not raw.lstrip().startswith(b"{\\rtf"):
            raise IngestParseError("PacsRtfAdapter: not an RTF payload")

        try:
            plain = _strip_rtf(raw)
        except Exception as exc:  # noqa: BLE001 - defensive
            raise IngestParseError(
                f"PacsRtfAdapter: RTF decode failed: {exc}"
            ) from exc

        if not plain:
            raise IngestParseError(
                "PacsRtfAdapter: RTF payload contained no extractable text"
            )

        chunks = _split_into_chunks(plain)
        if not chunks:
            # Audit invariant: every Report has at least one TextChunk.
            chunks = [
                TextChunk(
                    chunk_id="PACS-RTF-empty-001",
                    section="OTHER",
                    text="RTF contained no parseable structure beyond control words.",
                )
            ]

        patient_id = "UNKNOWN"
        if isinstance(payload, dict):
            patient_id = payload.get("patient_id") or patient_id
        accession = None
        if isinstance(payload, dict):
            accession = payload.get("accession_no")

        now = datetime.now(tz=timezone.utc)
        report = Report(
            type="PACS - RTF narrative",
            source_kind=SourceKind.PACS_RTF,
            patient_id=patient_id,
            accession_no=accession,
            observed_at=now,
            items=[],
            text_chunks=chunks,
            ref_snapshot_at=now,
            warnings=[],
        )
        yield report


# We keep ReportItem imported so static analysers do not strip the import
# used in the structural-error fallback that PacsRtfAdapter never builds.
_ = ReportItem

__all__ = ["PacsRtfAdapter"]