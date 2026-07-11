"""Pydantic v2 data models for medical reports flowing through MCC.

These models are the **canonical** shape every adapter must produce. Adapters
parse heterogeneous upstream payloads (HL7 v2, PACS PDF, PACS DICOM SR,
FHIR R4 DiagnosticReport, RIS free text, …) and emit a stream of ``Report``
instances that downstream pipeline stages (bundle, retrieve, diff, llm,
audit) consume uniformly.

Design notes
------------

* ``source_kind`` is mandatory on every ``Report`` so any downstream consumer
  knows where the data came from — crucial for source-separation and audit
  reproducibility. ``UNPARSED`` is the explicit fallback that always carries
  the raw original bytes/text in ``text_chunks[].text`` and never has any
  fabricated structured items.
* ``ref_snapshot_at`` is the *time at which the reference dictionary that
  produced this item's ``ref_low`` / ``ref_high`` was in force*. We never
  hard-code today's reference ranges onto historical reports. Downstream
  DiffPointDetector / RefRangeDrift rely on this field — see T9, T24.
* All datetimes are normalized to **timezone-aware UTC** at parse time
  (see ``_normalize_observed_at``). Naive datetimes are rejected.
* ``abnormal_flag`` is one of a fixed closed set so diff/audit stages can
  group safely.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterator, List, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class SourceKind(str, Enum):
    """Closed set of upstream payload kinds the ingest pipeline understands.

    New adapters must register a value here AND an accompanying ``can_handle``
    predicate on a new ``AbstractReportAdapter`` subclass.
    """

    LIS_HL7 = "LIS_HL7"
    PACS_PDF = "PACS_PDF"
    PACS_RTF = "PACS_RTF"
    PACS_DICOM_SR = "PACS_DICOM_SR"
    FHIR_DIAGNOSTIC_REPORT = "FHIR_DIAGNOSTIC_REPORT"
    FHIR_DOCUMENT_REFERENCE = "FHIR_DOCUMENT_REFERENCE"
    RIS_TEXT = "RIS_TEXT"
    UNPARSED = "UNPARSED"


class AbnormalFlag(str, Enum):
    """Closed vocabulary for lab-item abnormal flags.

    HL7 v2 OBX-8 is the prototype mapping, but we also allow
    ``UNKNOWN`` for the UnparsedAdapter fallback path.
    """

    NORMAL = "N"
    LOW = "L"
    HIGH = "H"
    ABOVE_HIGH = "A"  # HL7 v2 'Above high threshold'
    BELOW_LOW = "B"   # HL7 v2 'Below low threshold'
    CRITICAL_HIGH = "HH"
    CRITICAL_LOW = "LL"
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------------
# Leaf models
# ---------------------------------------------------------------------------


class ReportItem(BaseModel):
    """A single quantitative / coded observation within a report.

    Examples: a GLU lab value, a CT lung-nodule diameter in mm, a systolic
    blood pressure measurement. The ``text_chunks`` field on the parent
    ``Report`` carries the free-text narration separately.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(..., min_length=1, description="Human-readable item name, e.g. '空腹血糖'.")
    code: Optional[str] = Field(
        default=None,
        description="Coded identifier (LOINC / local code) when available.",
    )
    value: Optional[float] = Field(
        default=None,
        description="Numeric value when applicable; None for textual items.",
    )
    value_text: Optional[str] = Field(
        default=None,
        description="String rendering of value when not strictly numeric.",
    )
    unit: Optional[str] = Field(default=None, description="Unit of measure, e.g. 'mmol/L'.")
    ref_low: Optional[float] = Field(default=None, description="Lower bound of normal range at ref_snapshot_at.")
    ref_high: Optional[float] = Field(default=None, description="Upper bound of normal range at ref_snapshot_at.")
    abnormal_flag: AbnormalFlag = Field(
        default=AbnormalFlag.NORMAL,
        description="Closed-set abnormal flag; UNKNOWN for UnparsedAdapter fallback.",
    )
    raw_excerpt: Optional[str] = Field(
        default=None,
        description="Verbatim source-text fragment the item was extracted from.",
    )
    sub_id: Optional[str] = Field(
        default=None,
        description="OBX-4 sub-id for repeated measurements; None for unique items.",
    )

    @model_validator(mode="after")
    def _check_ref_order(self) -> "ReportItem":
        """If both ref bounds are provided, require ref_low <= ref_high.

        Otherwise the diff engine cannot interpret "out of range" without
        ambiguous semantics. This validator rejects ill-formed inputs at
        the *parsing* boundary so downstream code can rely on the invariant.
        """
        lo, hi = self.ref_low, self.ref_high
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(
                f"ReportItem.ref_low ({lo}) must be <= ref_high ({hi}) "
                f"for item name={self.name!r}"
            )
        if self.value is None and (self.value_text is None or not self.value_text.strip()):
            # We require at least *some* indication of an observed value;
            # an entirely empty row is treated as a malformed item.
            raise ValueError(
                f"ReportItem for name={self.name!r} has neither numeric value "
                "nor non-empty value_text; refusing to fabricate a value."
            )
        return self


class TextChunk(BaseModel):
    """A free-text paragraph / section extracted from a report.

    Used for PACS impressions, RIS commentary, NTE segments from HL7, etc.
    ``chunk_id`` is a stable identifier used by the citation graph (T22)
    and the audit evidence export (T11).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    chunk_id: str = Field(..., min_length=1, description="Stable chunk identifier (adapter-defined).")
    section: str = Field(
        default="OTHER",
        description="Logical section, e.g. 'IMPRESSION', 'FINDING', 'COMMENT', 'OTHER'.",
    )
    text: str = Field(..., min_length=1, description="Free-text content of the chunk.")


class RefSnapshot(BaseModel):
    """Reference-range dictionary snapshot used to flag this Report's items.

    Stored as a tiny embedded citation rather than a foreign key so a
    Report is a self-contained, auditable unit.
    """

    model_config = ConfigDict(extra="forbid")

    snapshot_id: str = Field(..., min_length=1)
    snapshot_at: datetime = Field(..., description="UTC datetime the snapshot was in force.")
    source: str = Field(
        default="inline",
        description="'inline' = declared by the adapter; 'file' = from REFERENCE_RANGE_SNAPSHOT_PATH; "
        "other values are free-form provenance strings.",
    )


# ---------------------------------------------------------------------------
# Top-level Report
# ---------------------------------------------------------------------------


def _normalize_observed_at(v: datetime) -> datetime:
    """Return ``v`` as a tz-aware UTC datetime; naive inputs are rejected.

    Naive datetimes are unsafe for cross-hospital merges (DRG/MDM audits
    cannot tell if two timestamps were measured in the same timezone).
    """
    if v.tzinfo is None:
        raise ValueError(
            "observed_at must be timezone-aware (got naive datetime); "
            "attach tzinfo or convert to UTC before constructing Report."
        )
    return v.astimezone(timezone.utc)


class Report(BaseModel):
    """Canonical report shape emitted by every adapter.

    The model is intentionally strict (``extra='forbid'``) so that adding
    ad-hoc fields downstream becomes a deliberate schema-level decision
    rather than silent data drift.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    type: str = Field(..., min_length=1, description="Human-readable report type, e.g. 'LIS - 血常规'.")
    source_kind: SourceKind = Field(..., description="Closed set; see SourceKind enum.")
    patient_id: str = Field(..., min_length=1, description="MPI / local patient identifier.")
    accession_no: Optional[str] = Field(
        default=None,
        description="Stable per-source accession number; required for HL7/LIS, optional for PDF.",
    )
    observed_at: datetime = Field(..., description="Clinical observation time (UTC).")
    items: List[ReportItem] = Field(default_factory=list)
    text_chunks: List[TextChunk] = Field(default_factory=list)
    ref_snapshot_at: datetime = Field(
        ...,
        description="UTC time the reference-range dictionary (ref_low/ref_high) was in force.",
    )
    ref_snapshot: Optional[RefSnapshot] = Field(
        default=None,
        description="Optional pointer to the snapshot this Report's ref ranges came from.",
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Soft warnings (e.g. 'unit missing', 'time partial'); never raised as errors.",
    )

    @model_validator(mode="after")
    def _normalize_observed_at_field(self) -> "Report":
        self.observed_at = _normalize_observed_at(self.observed_at)
        self.ref_snapshot_at = _normalize_observed_at(self.ref_snapshot_at)
        return self

    @model_validator(mode="after")
    def _unparsed_must_not_have_items(self) -> "Report":
        """UnparsedAdapter must NOT fabricate items — only raw text chunks."""
        if self.source_kind is SourceKind.UNPARSED and self.items:
            raise ValueError(
                "Reports with source_kind=UNPARSED must not carry structured ReportItem "
                "instances; downstream code relies on this invariant to never trust "
                "fabricated items from the fallback path."
            )
        return self

    @model_validator(mode="after")
    def _unparsed_needs_raw_excerpt(self) -> "Report":
        """UnparsedAdapter must preserve at least one raw chunk."""
        if self.source_kind is SourceKind.UNPARSED and not self.text_chunks:
            raise ValueError(
                "Reports with source_kind=UNPARSED must contain at least one TextChunk "
                "with the verbatim original payload (raw_excerpt path); refusing to "
                "discard the original bytes is a load-bearing audit invariant."
            )
        return self

    # -- helpers ----------------------------------------------------------

    def iter_items(self) -> Iterator[ReportItem]:
        return iter(self.items)

    def iter_text_chunks(self) -> Iterator[TextChunk]:
        return iter(self.text_chunks)

    def to_audit_safe_dict(self) -> dict[str, Any]:
        """JSON-serializable dict safe to embed in an AuditEvent payload.

        Datetimes become ISO-8601 UTC strings; enums become their ``value``;
        unknowns are kept (no Pydantic drop).
        """
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Pipeline-level container
# ---------------------------------------------------------------------------


class IngestResult(BaseModel):
    """Accumulated output of one ``ingest_batch`` / ``ingest_payload`` call.

    ``reports`` holds what could be structured; ``unparsed_items`` keeps the
    *original* payload bytes / text plus the reason a specific adapter
    rejected them so an operator can re-route, fix, or trace the failure.
    """

    model_config = ConfigDict(extra="forbid")

    reports: List[Report] = Field(default_factory=list)
    unparsed_items: List["UnparsedItem"] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)

    @property
    def report_count(self) -> int:
        return len(self.reports)

    @property
    def unparsed_count(self) -> int:
        return len(self.unparsed_items)


class UnparsedItem(BaseModel):
    """An item that no adapter could parse — preserved verbatim with reasons.

    ``raw_excerpt`` is the *exact* payload bytes / text the SourceRouter saw.
    This is the audit-grade fallback: we **never** silently drop a payload
    we couldn't classify.
    """

    model_config = ConfigDict(extra="forbid")

    source_kind_attempted: List[SourceKind] = Field(
        default_factory=list,
        description="SourceKinds the router tried before giving up.",
    )
    content_type: Optional[str] = Field(
        default=None,
        description="HTTP-style content-type when available, e.g. 'application/pdf'.",
    )
    raw_excerpt: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1, description="Why the upstream payload was rejected.")
    received_at: datetime = Field(..., description="UTC timestamp the payload entered ingest.")

    @model_validator(mode="after")
    def _normalize_received_at(self) -> "UnparsedItem":
        if self.received_at.tzinfo is None:
            raise ValueError("UnparsedItem.received_at must be timezone-aware.")
        self.received_at = self.received_at.astimezone(timezone.utc)
        return self


# UnparsedItem is referenced by name inside IngestResult; resolve forward-ref.
IngestResult.model_rebuild()


__all__ = [
    "AbnormalFlag",
    "IngestResult",
    "RefSnapshot",
    "Report",
    "ReportItem",
    "SourceKind",
    "TextChunk",
    "UnparsedItem",
]
