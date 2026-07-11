"""PACS DICOM SR (Structured Report) adapter.

Modern PACS vendors (GE Centricity, Philips iSite, Siemens syngo) emit
DICOM Structured Reports alongside the narrative PDF. An SR encodes the
radiologist's findings as a tree of *ContentItems* with codes and text
values; this adapter walks that tree with pydicom and emits one
:class:`TextChunk` per leaf node plus optional structured
:class:`ReportItem`s for measurements (e.g. "Lung nodule longest diameter
12 mm").

We never invent measurements: only nodes carrying both a numeric value
and a ConceptName become :class:`ReportItem` rows. Anything we cannot
decode falls back to :class:`IngestParseError`, which the router
translates into an UnparsedItem with the original bytes preserved.

Failure policy
--------------

* A payload that does not look like a DICOM part-10 file (the ``DICM``
  magic after the 128-byte preamble) is rejected at ``can_handle``.
* A DICOM file we cannot open, or one without a recognisable SR
  ``SOPClassUID``, raises :class:`IngestParseError`. We never guess
  at the SOPClassUID — that would risk silently mis-classifying a CR
  image as a Structured Report.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterator, List, Optional

from ..adapter_base import AbstractReportAdapter, IngestParseError
from ..schema import AbnormalFlag, Report, ReportItem, SourceKind, TextChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


def _looks_like_dicom(payload: Any, content_type: Optional[str]) -> bool:
    if content_type and content_type.lower() in {
        "application/dicom",
        "application/dcm",
        "dicom/dcm",
    }:
        return True
    raw = _to_bytes(payload)
    # DICOM Part 10 preamble: 128 bytes followed by literal 'DICM'.
    if len(raw) < 132:
        return False
    return raw[128:132] == b"DICM"


# Recognised SR SOPClassUIDs (Basic Text SR + Enhanced SR + Comprehensive SR).
_KNOWN_SR_SOP_CLASS_UIDS = {
    "1.2.840.10008.5.1.4.1.1.88.11",  # Basic Text SR
    "1.2.840.10008.5.1.4.1.1.88.22",  # Enhanced SR
    "1.2.840.10008.5.1.4.1.1.88.33",  # Comprehensive SR
    "1.2.840.10008.5.1.4.1.1.88.34",  # Comprehensive 3D SR
    "1.2.840.10008.5.1.4.1.1.88.35",  # Extensible SR
    "1.2.840.10008.5.1.4.1.1.88.40",  # Procedure Log
    "1.2.840.10008.5.1.4.1.1.88.50",  # Mammography CAD SR
    "1.2.840.10008.5.1.4.1.1.88.65",  # Chest CAD SR
    "1.2.840.10008.5.1.4.1.1.88.66",  # Colon CAD SR
    "1.2.840.10008.5.1.4.1.1.88.67",  # Breast Imaging SR
}

# DICOM ContentItem relationship / value type tag names we care about.
_RELATIONSHIP_NAMES = {
    "CONTAINS",
    "HAS OBS CONTEXT",
    "HAS CONCEPT MOD",
    "HAS PROPERTIES",
    "HAS ACQ CONTEXT",
    "INFERRED FROM",
    "SELECTED FROM",
}

_VALUE_TYPE_NUMERIC = "NUM"
_VALUE_TYPE_TEXT = "TEXT"
_VALUE_TYPE_CODE = "CODE"
_VALUE_TYPE_DATETIME = "DATETIME"
_VALUE_TYPE_DATE = "DATE"
_VALUE_TYPE_TIME = "TIME"


def _concept_name_of(item: Any) -> str:
    """Return the ConceptName of a DICOM ContentSequence item, or ''."""
    try:
        cn = item.ConceptNameCodeSequence
    except AttributeError:
        return ""
    if not cn:
        return ""
    first = cn[0]
    try:
        return str(first.CodeMeaning or "").strip()
    except AttributeError:
        return ""


def _concept_code_of(item: Any) -> Optional[str]:
    try:
        cn = item.ConceptCodeSequence
    except AttributeError:
        return None
    if not cn:
        return None
    first = cn[0]
    try:
        return str(first.CodeValue or "").strip() or None
    except AttributeError:
        return None


def _walk_content_sequence(seq: Any, parent_name: str = "") -> List[dict]:
    """Recursively collect textual and numeric ContentItems.

    Returns a flat list of dicts with keys:
      name, value, value_type, unit, ref, code, section
    ``section`` is the parent_name trail at the moment of capture.
    """
    rows: List[dict] = []
    if seq is None:
        return rows
    # pydicom sequences are iterable; each element is a Dataset.
    for item in seq:
        try:
            rel = str(item.RelationshipType or "").strip().upper()
        except AttributeError:
            rel = ""
        if rel and rel not in _RELATIONSHIP_NAMES and rel != "":
            # Unknown relationship type — we still walk children but do not
            # treat this item as a finding itself.
            pass

        name = _concept_name_of(item) or parent_name or "Unnamed"

        try:
            value_type = str(item.ValueType or "").strip().upper()
        except AttributeError:
            value_type = ""

        # Numeric measurement.
        if value_type == _VALUE_TYPE_NUMERIC:
            try:
                measured = item.MeasuredValueSequence
                if measured:
                    mv = measured[0]
                    numeric = float(mv.NumericValue)
                    unit = None
                    # DICOM tag (0040,08EA) is ``MeasurementUnitsCodeSequence``
                    # in pydicom's standard element dictionary. Some legacy
                    # files use the camelCase spelling; we tolerate both.
                    for units_attr in (
                        "MeasurementUnitsCodeSequence",
                        "UnitsCodeSequence",
                    ):
                        try:
                            seq = getattr(mv, units_attr)
                        except AttributeError:
                            seq = None
                        if seq:
                            try:
                                meaning = str(seq[0].CodeMeaning or "").strip()
                            except (AttributeError, IndexError):
                                meaning = ""
                            if meaning:
                                unit = meaning
                                break
                    rows.append(
                        {
                            "name": name,
                            "value": numeric,
                            "value_type": _VALUE_TYPE_NUMERIC,
                            "unit": unit,
                            "code": _concept_code_of(item),
                            "section": parent_name,
                        }
                    )
            except (AttributeError, ValueError, KeyError):
                pass

        # Free-text.
        if value_type == _VALUE_TYPE_TEXT:
            try:
                text_val = str(item.TextValue or "").strip()
            except AttributeError:
                text_val = ""
            if text_val:
                rows.append(
                    {
                        "name": name,
                        "value": text_val,
                        "value_type": _VALUE_TYPE_TEXT,
                        "unit": None,
                        "code": _concept_code_of(item),
                        "section": parent_name,
                    }
                )

        # Code only (e.g. "left upper lobe").
        if value_type == _VALUE_TYPE_CODE:
            try:
                code_seq = item.ConceptCodeSequence
                if code_seq:
                    meaning = str(code_seq[0].CodeMeaning or "").strip()
                    if meaning:
                        rows.append(
                            {
                                "name": name,
                                "value": meaning,
                                "value_type": _VALUE_TYPE_CODE,
                                "unit": None,
                                "code": _concept_code_of(item),
                                "section": parent_name,
                            }
                        )
            except AttributeError:
                pass

        # Datetime / Date / Time — surfaced as text.
        for vt, attr in (
            (_VALUE_TYPE_DATETIME, "DateTime"),
            (_VALUE_TYPE_DATE, "Date"),
            (_VALUE_TYPE_TIME, "Time"),
        ):
            if value_type == vt:
                try:
                    raw = str(getattr(item, attr) or "").strip()
                except AttributeError:
                    raw = ""
                if raw:
                    rows.append(
                        {
                            "name": name,
                            "value": raw,
                            "value_type": vt,
                            "unit": None,
                            "code": _concept_code_of(item),
                            "section": parent_name,
                        }
                    )

        # Recurse into children.
        try:
            children = item.ContentSequence
        except AttributeError:
            children = None
        if children:
            rows.extend(_walk_content_sequence(children, parent_name=name))

    return rows


def _rows_to_chunks_and_items(rows: List[dict]) -> tuple[List[TextChunk], List[ReportItem]]:
    chunks: List[TextChunk] = []
    items: List[ReportItem] = []
    for i, r in enumerate(rows, start=1):
        section = (r["section"] or "OTHER").upper().replace(" ", "_") or "OTHER"
        if r["value_type"] == _VALUE_TYPE_NUMERIC:
            try:
                items.append(
                    ReportItem(
                        name=r["name"],
                        value=float(r["value"]),
                        unit=r["unit"],
                        ref_low=None,
                        ref_high=None,
                        abnormal_flag=AbnormalFlag.UNKNOWN,
                        code=r["code"],
                    )
                )
            except (TypeError, ValueError):
                continue
            # Also surface as a chunk so LLM-driven retrieval can pick it up.
            chunks.append(
                TextChunk(
                    chunk_id=f"PACS-SR-{i:04d}",
                    section=section,
                    text=f"{r['name']}: {r['value']} {r['unit'] or ''}".strip(),
                )
            )
        else:
            chunks.append(
                TextChunk(
                    chunk_id=f"PACS-SR-{i:04d}",
                    section=section,
                    text=f"{r['name']}: {r['value']}",
                )
            )
    return chunks, items


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class PacsDicomSRAdapter(AbstractReportAdapter):
    """Parse DICOM Structured Report files into canonical :class:`Report`s."""

    def source_kind(self) -> SourceKind:
        return SourceKind.PACS_DICOM_SR

    def can_handle(self, payload: Any, content_type: str | None = None) -> bool:
        if not _looks_like_dicom(payload, content_type):
            return False
        try:
            import pydicom  # type: ignore
            from io import BytesIO
            raw = _to_bytes(payload)
            ds = pydicom.dcmread(BytesIO(raw), stop_before_pixels=True, force=True)
            sop_class = str(getattr(ds, "SOPClassUID", "") or "")
            return sop_class in _KNOWN_SR_SOP_CLASS_UIDS
        except Exception:  # noqa: BLE001 - any DICOM decode error → not SR
            return False

    def parse(
        self, payload: Any, content_type: str | None = None
    ) -> Iterator[Report]:
        raw = _to_bytes(payload)
        if not _looks_like_dicom(payload, content_type):
            raise IngestParseError("PacsDicomSRAdapter: not a DICOM Part-10 file")

        try:
            import pydicom  # type: ignore
            from io import BytesIO
            ds = pydicom.dcmread(BytesIO(raw), stop_before_pixels=True, force=True)
        except Exception as exc:  # noqa: BLE001
            raise IngestParseError(
                f"PacsDicomSRAdapter: pydicom failed to read file: {exc}"
            ) from exc

        sop_class = str(getattr(ds, "SOPClassUID", "") or "")
        if sop_class not in _KNOWN_SR_SOP_CLASS_UIDS:
            raise IngestParseError(
                f"PacsDicomSRAdapter: SOPClassUID={sop_class!r} is not a "
                "recognised Structured Report class; refusing to invent one."
            )

        # Patient / accession / study-time extraction (best-effort).
        try:
            patient_id = str(ds.PatientID or "UNKNOWN").strip() or "UNKNOWN"
        except AttributeError:
            patient_id = "UNKNOWN"
        try:
            accession = str(ds.AccessionNumber or "").strip() or None
        except AttributeError:
            accession = None

        study_dt_raw = ""
        try:
            study_dt_raw = str(ds.StudyDate or "") + str(ds.StudyTime or "")
        except AttributeError:
            study_dt_raw = ""

        observed_at = _parse_dicom_datetime(study_dt_raw) or _now_utc()
        ref_snapshot_at = observed_at

        # Walk the SR content tree.
        try:
            content_seq = ds.ContentSequence
        except AttributeError:
            content_seq = None
        rows = _walk_content_sequence(content_seq, parent_name="")

        if not rows:
            # Empty SR — emit one warning chunk so the report satisfies the
            # invariant that every Report has at least one TextChunk.
            chunks: List[TextChunk] = [
                TextChunk(
                    chunk_id="PACS-SR-empty-001",
                    section="OTHER",
                    text="DICOM SR contained no parseable content items.",
                )
            ]
            items: List[ReportItem] = []
        else:
            chunks, items = _rows_to_chunks_and_items(rows)

        report = Report(
            type="PACS - DICOM SR",
            source_kind=SourceKind.PACS_DICOM_SR,
            patient_id=patient_id,
            accession_no=accession,
            observed_at=observed_at,
            items=items,
            text_chunks=chunks,
            ref_snapshot_at=ref_snapshot_at,
            warnings=[],
        )
        yield report


# ---------------------------------------------------------------------------
# Date / time helpers
# ---------------------------------------------------------------------------


def _parse_dicom_datetime(raw: str) -> Optional[datetime]:
    """Parse a DICOM DT / DA / TM concatenation into a UTC-aware datetime."""
    if not raw:
        return None
    s = raw.strip()
    if len(s) < 8:
        return None
    try:
        date_part = s[:8]
        year = int(date_part[0:4])
        month = int(date_part[4:6])
        day = int(date_part[6:8])
        hour = int(s[8:10]) if len(s) >= 10 else 0
        minute = int(s[10:12]) if len(s) >= 12 else 0
        second = int(s[12:14]) if len(s) >= 14 else 0
        return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    except (ValueError, IndexError):
        return None


def _now_utc() -> datetime:
    return datetime.now(tz=timezone.utc)


__all__ = ["PacsDicomSRAdapter"]