"""PACS PDF report adapter.

Many RIS/PACS systems export the radiologist's narrative as a PDF when the
DICOM SR is missing or unreadable (older systems, vendor-specific archives).
This adapter extracts plain text and splits it into ``TextChunk`` rows keyed
by the canonical PACS section names — IMPRESSION / FINDING / CONCLUSION /
OTHER. We never fabricate quantitative items from free-text alone; the
adapter only produces ``text_chunks`` and an optional set of very-shallow
``ReportItem`` rows for the *structured* lines some PACS templates include
(e.g. "Modality: CT", "Patient: ...").

Failure policy
--------------

* A payload that does not look like a PDF (magic bytes ``%PDF-`` or
  ``content_type='application/pdf'``) is rejected at ``can_handle`` so the
  router walks on.
* A PDF that pdfplumber cannot open raises :class:`IngestParseError`,
  which the router translates into an UnparsedItem with the original bytes
  preserved. We never invent text when extraction fails.
* An "empty PDF" (no extractable text) yields a Report with one
  ``TextChunk`` under section='OTHER' carrying an explanatory warning
  rather than zero chunks — the audit invariant requires that *every*
  Report carry at least one chunk.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Iterator, List, Optional

from ..adapter_base import AbstractReportAdapter, IngestParseError
from ..schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)


# ---------------------------------------------------------------------------
# Sniffing & helpers
# ---------------------------------------------------------------------------


_PDF_MAGIC = b"%PDF-"

# A valid PDF header line is '%PDF-' followed by a version (e.g. '1.4'),
# followed by optional whitespace and a comment line containing high-bit
# bytes (the magic comment that signals binary content). We use the version
# pattern below to reject payloads that merely start with the literal
# '%PDF-' substring.
_PDF_VERSION_RE = re.compile(rb"%PDF-\d+\.\d+")

# Section headers PACS narratives typically use. Order matters: longer first
# so we don't mis-prefix "FINDINGS" inside "FINDINGS:" with a partial match.
_KNOWN_SECTIONS = (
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


def _to_bytes(payload: Any) -> bytes:
    """Best-effort coerce to bytes for PDF magic-byte sniffing."""
    if payload is None:
        return b""
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    if isinstance(payload, str):
        # Pydantic / test code sometimes hands us the raw PDF bytes as a
        # str-shaped latin-1 string; we honour that without re-encoding
        # so the magic-byte sniff stays correct.
        try:
            return payload.encode("latin-1")
        except UnicodeEncodeError:
            return payload.encode("utf-8", errors="replace")
    # pathlib.Path-like or file-like
    try:
        data = payload.read()  # type: ignore[attr-defined]
    except AttributeError:
        return str(payload).encode("utf-8", errors="replace")
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    return str(data).encode("utf-8", errors="replace")


def _looks_like_pdf(payload: Any, content_type: Optional[str]) -> bool:
    if content_type and content_type.lower() in {"application/pdf", "application/x-pdf"}:
        # Trust the content-type header only after we have a real magic line
        # somewhere in the leading bytes.
        raw = _to_bytes(payload)
        return _PDF_VERSION_RE.search(raw[:2048]) is not None
    raw = _to_bytes(payload)
    if raw.startswith(_PDF_MAGIC):
        return _PDF_VERSION_RE.match(raw) is not None
    if raw.lstrip().startswith(_PDF_MAGIC):
        return _PDF_VERSION_RE.search(raw[:2048]) is not None
    return False


def _extract_text_pages(pdf_bytes: bytes) -> List[str]:
    """Open with pdfplumber, return one string per page (may be empty)."""
    import pdfplumber  # type: ignore

    pages: List[str] = []
    with pdfplumber.open(io_bytes := __import__("io").BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages.append(text)
    return pages


# Heuristic: a line that contains one of the known section names followed
# by ':' or end-of-line, possibly surrounded by uppercase formatting noise.
_SECTION_HEAD_RE = re.compile(
    r"^\s*(" + "|".join(re.escape(s) for s in _KNOWN_SECTIONS) + r")\s*[:\-]?\s*$",
    re.IGNORECASE,
)


def _section_of(line: str, current: str) -> str:
    """Return the section a line belongs to; updates ``current`` if header."""
    m = _SECTION_HEAD_RE.match(line)
    if not m:
        return current
    name = m.group(1).strip().upper().replace(" ", "_")
    # Normalise aliases to the canonical section names we use downstream.
    if name in ("IMPRESSIONS", "IMPRESSION"):
        return "IMPRESSION"
    if name in ("FINDING", "FINDINGS"):
        return "FINDING"
    if name in ("CONCLUSION", "CONCLUSIONS"):
        return "CONCLUSION"
    if name in ("RECOMMENDATION", "RECOMMENDATIONS"):
        return "RECOMMENDATION"
    if name in ("CLINICAL_HISTORY", "CLINICAL HISTORY"):
        return "CLINICAL_HISTORY"
    return name


def _split_pages_into_chunks(pages: List[str]) -> List[TextChunk]:
    """Walk pages line-by-line, accumulating chunks keyed by section header."""
    chunks: List[TextChunk] = []
    current_section = "OTHER"
    buffer: List[str] = []
    page_seq = 0
    chunk_seq = 0

    def flush() -> None:
        nonlocal chunk_seq, buffer
        if not buffer:
            return
        text = "\n".join(buffer).strip()
        if text:
            chunk_seq += 1
            chunks.append(
                TextChunk(
                    chunk_id=f"PACS-PDF-p{page_seq:02d}-{chunk_seq:03d}",
                    section=current_section,
                    text=text,
                )
            )
        buffer = []

    for page_idx, page_text in enumerate(pages):
        page_seq = page_idx + 1
        if not page_text:
            continue
        for raw_line in page_text.splitlines():
            line = raw_line.rstrip()
            if not line.strip():
                # Blank lines flush the current buffer so we don't merge
                # paragraphs across visual breaks.
                flush()
                continue
            sec = _section_of(line, current_section)
            if sec != current_section and _SECTION_HEAD_RE.match(line):
                # Header line — flush and switch section.
                flush()
                current_section = sec
                continue
            buffer.append(line)
        flush()  # End of page → paragraph boundary.
    return chunks


def _stable_accession(pdf_bytes: bytes, fallback: Optional[str]) -> str:
    """Deterministic synthetic accession when the PDF has no header line."""
    if fallback:
        return fallback
    h = hashlib.sha1(pdf_bytes[:1024]).hexdigest()[:10]
    return f"PACS-PDF-{h}"


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class PacsPdfAdapter(AbstractReportAdapter):
    """Parse PACS PDF narrative reports into canonical :class:`Report`s."""

    def source_kind(self) -> SourceKind:
        return SourceKind.PACS_PDF

    # -- sniffing ---------------------------------------------------------

    def can_handle(self, payload: Any, content_type: str | None = None) -> bool:
        return _looks_like_pdf(payload, content_type)

    # -- parse ------------------------------------------------------------

    def parse(
        self, payload: Any, content_type: str | None = None
    ) -> Iterator[Report]:
        raw = _to_bytes(payload)
        if not raw or not raw.lstrip().startswith(_PDF_MAGIC):
            raise IngestParseError("PacsPdfAdapter: not a PDF payload")

        # Pull patient_id / accession hints when the caller hands us a dict.
        patient_id, accession_hint = _extract_overrides(payload)

        try:
            pages = _extract_text_pages(raw)
        except Exception as exc:  # noqa: BLE001 - pdfplumber raises a zoo
            raise IngestParseError(
                f"PacsPdfAdapter: pdfplumber failed to open the PDF: {exc}"
            ) from exc

        chunks = _split_pages_into_chunks(pages)
        if not chunks:
            # Empty PDF (e.g. scanned image without OCR layer). We still emit
            # one chunk so the report satisfies the audit invariant that
            # every Report has at least one TextChunk.
            chunks = [
                TextChunk(
                    chunk_id="PACS-PDF-empty-001",
                    section="OTHER",
                    text=(
                        "PDF contained no extractable text. Likely a scanned "
                        "image without an OCR layer. SourceKind=PACS_PDF; "
                        "no fabricated values were produced."
                    ),
                )
            ]

        accession = _stable_accession(raw, accession_hint)
        observed_at = _now_utc()
        ref_snapshot_at = observed_at

        # Build structured items only when the PDF header carries the
        # patient / modality as 'Key: value' lines (common PACS export form).
        items = _extract_header_items(pages)

        # If the caller did not hand us a patient_id override, lift one out
        # of the header 'Patient: ...' line so downstream stages can attribute
        # the report to the right MPI.
        if not patient_id:
            patient_id = _extract_patient_id_from_header(pages)

        report = Report(
            type="PACS - PDF narrative",
            source_kind=SourceKind.PACS_PDF,
            patient_id=patient_id or "UNKNOWN",
            accession_no=accession,
            observed_at=observed_at,
            items=items,
            text_chunks=chunks,
            ref_snapshot_at=ref_snapshot_at,
            warnings=[],
        )
        yield report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_HEADER_ITEM_RE = re.compile(
    r"^\s*(Patient(?:\s*ID)?|Modality|Study\s*Date|Accession(?:\s*No)?)\s*[:\-]\s*(.+?)\s*$",
    re.IGNORECASE,
)


def _extract_overrides(payload: Any) -> tuple[Optional[str], Optional[str]]:
    if isinstance(payload, dict):
        return payload.get("patient_id"), payload.get("accession_no")
    return None, None


def _extract_header_items(pages: List[str]) -> List[ReportItem]:
    """Convert any 'Key: value' lines found in the first two pages to items."""
    items: List[ReportItem] = []
    seen: set[str] = set()
    for page in pages[:2]:
        for line in page.splitlines():
            m = _HEADER_ITEM_RE.match(line)
            if not m:
                continue
            name = m.group(1).strip()
            value_text = m.group(2).strip()
            if not value_text or name in seen:
                continue
            seen.add(name)
            try:
                value = float(value_text)
            except ValueError:
                value = None
            items.append(
                ReportItem(
                    name=name,
                    value=value,
                    value_text=None if value is not None else value_text,
                    unit=None,
                    ref_low=None,
                    ref_high=None,
                    abnormal_flag=AbnormalFlag.UNKNOWN,
                    raw_excerpt=line,
                )
            )
    return items


def _now_utc() -> datetime:
    return datetime.now(tz=timezone.utc)


_PATIENT_HEADER_RE = re.compile(
    r"^\s*Patient(?:\s*ID)?\s*[:\-]\s*(\S+)\s*$",
    re.IGNORECASE,
)


def _extract_patient_id_from_header(pages: List[str]) -> str:
    """Return the patient id from the first 'Patient: ...' line found."""
    for page in pages[:2]:
        for line in page.splitlines():
            m = _PATIENT_HEADER_RE.match(line)
            if m:
                return m.group(1).strip()
    return "UNKNOWN"


__all__ = ["PacsPdfAdapter"]