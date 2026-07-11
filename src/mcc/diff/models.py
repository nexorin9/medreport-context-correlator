"""Pydantic models for the M2 diff pipeline.

These describe what comes out of the rule-based DiffPointDetector (T9) and the
multi-item anomaly detectors (T20) so the LLM channel (T10) can reliably cite
and re-render them.

Design notes
------------

* ``DiffPoint`` is the atomic unit of "something changed between two reports
  for this lab item". It carries enough provenance (prev/curr report id +
  chunk id) that an ``/citation`` graph query (T22) can hydrate the original
  paragraph.
* ``RefRangeWindow`` is a small structured embedding of ``ref_low`` /
  ``ref_high`` so we can serialize the literal reference window without
  losing None semantics ("only a lower bound", "only an upper bound").
* ``value_axis`` records the *converted* axis a numeric delta was computed
  on; this is critical for the citation graph and audit trail so reviewers
  know whether the delta was a same-axis subtraction or a converted one.
* ``MultiItemAnomaly`` is the high-level multi-item sync record emitted by
  the T20 MultiItemAnomalyDetector. It is built on top of the rule
  channel's DiffPoints, never replacing them.
* ``ChangePoint`` is the statistical turning-point record emitted by the
  T21 ChangePointDetector. It pinpoints where a single-item time series
  statistically shifts (mean / variance / level change) without LLM
  involvement. It augments, never replaces, DiffPoint.
* All datetimes are tz-aware UTC (consistent with ``mcc.ingest.schema``).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DeltaStatus(str, Enum):
    """Disposition of a single pair comparison.

    * ``OK``            - normal comparison, delta computed, abnormal flags derived.
    * ``MISSING``       - one or both items lacked a numeric value (skipped).
    * ``UNEQUAL_UNITS`` - units differ and no conversion axis configured
                          (we surface the fact instead of silently fabricating).
    * ``UNEQUAL_REFS``  - reference ranges differ (drift). We still compute the
                          value delta; the *abnormal_flag* is computed against
                          each report's own ref range; the discrepancy is
                          preserved as a separate ``RefRangeDrift`` (T24).
    * ``DEGRADED``      - comparison ran but a soft condition (e.g. unknown
                          abnormal flag) prevented partial deterministic output.
    """

    OK = "OK"
    MISSING = "MISSING"
    UNEQUAL_UNITS = "UNEQUAL_UNITS"
    UNEQUAL_REFS = "UNEQUAL_REFS"
    DEGRADED = "DEGRADED"


class RefRangeWindow(BaseModel):
    """Embeddable copy of a ReportItem's reference range at a single point in time."""

    model_config = ConfigDict(extra="forbid")

    low: Optional[float] = Field(default=None, description="Lower bound, or None if not specified.")
    high: Optional[float] = Field(default=None, description="Upper bound, or None if not specified.")
    unit: Optional[str] = Field(default=None, description="Unit the bounds are expressed in.")
    ref_snapshot_at: Optional[datetime] = Field(
        default=None,
        description="UTC datetime the reference dictionary was in force; None when ref absent.",
    )

    @model_validator(mode="after")
    def _check_order(self) -> "RefRangeWindow":
        lo, hi = self.low, self.high
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(
                f"RefRangeWindow.low ({lo}) must be <= high ({hi})"
            )
        return self

    @property
    def is_complete(self) -> bool:
        return self.low is not None and self.high is not None

    @property
    def is_single_sided_low(self) -> bool:
        return self.low is not None and self.high is None

    @property
    def is_single_sided_high(self) -> bool:
        return self.low is None and self.high is not None

    @property
    def is_absent(self) -> bool:
        return self.low is None and self.high is None


class DiffEvidence(BaseModel):
    """Provenance pointer for a DiffPoint.

    All four IDs are mandatory for non-MISSING diff points so the
    citation graph (T22) and audit chain (T11) can resolve back to a
    verbatim paragraph.
    """

    model_config = ConfigDict(extra="forbid")

    prev_report_id: Optional[str] = Field(
        default=None,
        description="Stable id (accession_no or generated) of the earlier report.",
    )
    curr_report_id: Optional[str] = Field(
        default=None,
        description="Stable id of the later report.",
    )
    prev_chunk_id: Optional[str] = Field(
        default=None,
        description="chunk_id pointing to the verbatim paragraph containing prev value.",
    )
    curr_chunk_id: Optional[str] = Field(
        default=None,
        description="chunk_id pointing to the verbatim paragraph containing curr value.",
    )
    prev_item_sub_id: Optional[str] = Field(
        default=None,
        description="OBX-4 sub_id (or analogous) so repeated measurements don't collide.",
    )
    curr_item_sub_id: Optional[str] = Field(
        default=None,
        description="OBX-4 sub_id (or analogous) for the later report.",
    )
    change_point_ids: List[str] = Field(
        default_factory=list,
        description=(
            "Stable fingerprints of supporting ChangePoints (T21) - format "
            "'cp:<item>:<at_time_iso>:<method>'. The citation graph and "
            "LLM prompt context use these to surface '拐点时刻'."
        ),
    )


class DiffPoint(BaseModel):
    """Atomic 'something changed between two reports for this lab item' record.

    The fields below are designed so a renderer (Web/SPA) and an LLM
    summarizer can consume the same JSON without an extra mapping step.
    """

    model_config = ConfigDict(extra="forbid")

    item_name: str = Field(..., min_length=1, description="Human-readable item name, e.g. '空腹血糖'.")
    item_code: Optional[str] = Field(
        default=None,
        description="Coded identifier (LOINC / local code) when available.",
    )

    prev_value: Optional[float] = Field(default=None, description="Earlier numeric value (or text-rendered).")
    curr_value: Optional[float] = Field(default=None, description="Later numeric value (or text-rendered).")
    prev_value_text: Optional[str] = Field(
        default=None,
        description="String rendering of prev_value when not strictly numeric.",
    )
    curr_value_text: Optional[str] = Field(
        default=None,
        description="String rendering of curr_value when not strictly numeric.",
    )

    prev_unit: Optional[str] = Field(default=None)
    curr_unit: Optional[str] = Field(default=None)
    value_axis: Optional[str] = Field(
        default=None,
        description="Unit on which the delta was computed (the converted axis when needed).",
    )

    prev_ref: RefRangeWindow = Field(default_factory=RefRangeWindow)
    curr_ref: RefRangeWindow = Field(default_factory=RefRangeWindow)

    delta: Optional[float] = Field(
        default=None,
        description="curr_value - prev_value on value_axis (None on MISSING/UNEQUAL_UNITS).",
    )
    abs_delta: Optional[float] = Field(
        default=None,
        description="abs(delta); convenience for ranking; same None semantics as delta.",
    )

    prev_abnormal_flag: Optional[str] = Field(
        default=None,
        description="Abnormal flag string for the earlier report (e.g. 'N','L','H','UNKNOWN').",
    )
    curr_abnormal_flag: Optional[str] = Field(
        default=None,
        description="Abnormal flag string for the later report.",
    )
    abnormal_flag_change: bool = Field(
        default=False,
        description="True iff curr_abnormal_flag != prev_abnormal_flag (and both not None).",
    )
    is_abnormal_now: bool = Field(
        default=False,
        description="True iff curr value falls outside curr_ref (or curr flag != N).",
    )

    status: DeltaStatus = Field(default=DeltaStatus.OK)
    notes: List[str] = Field(
        default_factory=list,
        description="Soft notes (e.g. 'prev_unit missing - kept curr_unit').",
    )

    evidence: DiffEvidence = Field(default_factory=DiffEvidence)

    prev_observed_at: Optional[datetime] = Field(default=None)
    curr_observed_at: Optional[datetime] = Field(default=None)

    expected_tags: List[str] = Field(
        default_factory=list,
        description=(
            "Tags embedded by the synthetic generator (T36) or a reviewer to "
            "mark which ground-truth class this point belongs to (e.g. "
            "'should_detect', 'false_positive_trap', 'missing_value_edge', "
            "'unit_conversion_required'). Used by DiffCoverageScorer (T26) "
            "to filter the expected list and by the audit trail to record "
            "how this DiffPoint was validated. An empty list means 'no tag' "
            "— the point participates in coverage scoring normally."
        ),
    )

    def to_audit_safe_dict(self) -> dict:
        """Serialize to a JSON-safe dict (datetimes -> ISO, None preserved)."""
        return self.model_dump(mode="json")


class MultiItemAnomaly(BaseModel):
    """High-level finding: multiple items move in the same direction within a window.

    MultiItemAnomalyDetector (T20) walks the time-ordered diff-point stream
    and emits one of these per cluster of *item pairs* (or larger groups)
    that exhibit synchronised abnormal directional movement within a sliding
    window. It is intentionally separate from :class:`DiffPoint` because:

    * DiffPoint is **single-item, single-pair** - it answers "did value X
      go up between reports A and B?". Multi-item sync answers a higher-
      level question that single-point diffs cannot: "did FPG, HbA1c and
      weight all drift up together over the same clinical episode?".
    * LLM prompts benefit from a pre-computed high-level context so the
      model is not asked to discover cross-item patterns in raw CSV.
    * Citation graph (T22) can attach evidence to the lower-level diff
      points while the SPA surfaces the cluster as a card.

    Stable id
    ---------

    ``anomaly_id`` is a deterministic string built from the participating
    item names + the window boundaries. It is reproducible across runs so
    re-runs of the same diff pipeline produce the same anomaly IDs, which
    is required for re-identification across benchmark snapshots (T26/T36)
    and audit chains (T11).
    """

    model_config = ConfigDict(extra="forbid")

    anomaly_id: str = Field(
        ...,
        min_length=1,
        description=(
            "Deterministic id; format "
            "'mia:<sorted_items>:<window_start_iso>:<window_end_iso>'. "
            "Stable across runs."
        ),
    )
    primary_items: List[str] = Field(
        ..., min_length=2,
        description="Item names involved (>=2).",
    )
    sync_window_start: Optional[datetime] = Field(
        default=None,
        description="Lower bound of the synchrony window (UTC).",
    )
    sync_window_end: Optional[datetime] = Field(
        default=None,
        description="Upper bound of the synchrony window (UTC).",
    )
    sync_window_days: int = Field(
        default=90, ge=1,
        description="Window size in days the detector was parameterised with.",
    )
    direction: str = Field(
        default="MIXED",
        description=(
            "Dominant direction of the cluster: UP / DOWN / MIXED "
            "(MIXED when both UP and DOWN simultaneously co-occur above "
            "the configured threshold)."
        ),
    )
    observation_count: int = Field(
        default=0, ge=0,
        description="Number of DiffPoint observations in the cluster (>=1 per item).",
    )
    co_window_count: int = Field(
        default=0, ge=0,
        description="Number of sliding windows in which both items were abnormal together.",
    )
    same_direction_ratio: float = Field(
        default=0.0, ge=0.0,
        description="Share of observations that moved in the dominant direction (0-1).",
    )
    abnormal_density: float = Field(
        default=0.0, ge=0.0,
        description="abnormal observations / total observations (0-1).",
    )
    severity: float = Field(
        default=0.0, ge=0.0,
        description="Composite score 0-10 (config-driven; see MultiItemAnomalyDetector).",
    )
    evidence_diff_point_ids: List[str] = Field(
        default_factory=list,
        description=(
            "Stable fingerprints of supporting DiffPoints - format "
            "'dp:<item>:<prev_report_id>:<curr_report_id>'. Citation graph "
            "(T22) uses these to resolve back to the original paragraphs."
        ),
    )
    notes: List[str] = Field(
        default_factory=list,
        description="Soft notes (e.g. severity clipping, fallback notes).",
    )

    def to_audit_safe_dict(self) -> dict:
        """JSON-safe serialization (datetimes -> ISO, None preserved)."""
        return self.model_dump(mode="json")


class ChangePointMethod(str, Enum):
    """Method that produced a ChangePoint.

    * ``PELT``        - simplified PELT (rbf cost + greedy search).
    * ``BOCPD``       - Bayesian Online Change-Point (hazard=200).
    * ``ZSCORE``      - rolling Z-score fallback (always available).
    * ``ENSEMBLE``    - when 2+ methods agree on the same index.
    """

    PELT = "PELT"
    BOCPD = "BOCPD"
    ZSCORE = "ZSCORE"
    ENSEMBLE = "ENSEMBLE"


class ChangePoint(BaseModel):
    """Statistical 'turning point' in a single-item time series.

    The T21 ChangePointDetector walks a (value, time) series for one
    item and emits one :class:`ChangePoint` per detected shift in mean
    level (and, for BOCPD / Z-score, also variance / outliers).

    Stable id
    ---------

    ``change_point_id`` is a deterministic string built from
    ``item_name + at_time_iso + method + value_before + value_after``.
    Reproducible across runs, so the citation graph (T22) and audit
    chain (T11) can re-identify a finding without storing extra tables.

    Evidence chain
    --------------

    * ``prev_value`` / ``curr_value``  - the immediate values around the
      shift (the window neighbours used by the detector).
    * ``evidence_report_id`` - the report carrying the post-shift value;
      the report carrying the pre-shift value is the chronologically
      previous one and can be derived from the diff stream.
    * ``supporting_diff_point_ids`` - DiffPoint fingerprints whose
      ``curr_observed_at`` matches ``at_time``; lets the SPA click from
      a change-point card back to the underlying diff stream.
    """

    model_config = ConfigDict(extra="forbid")

    change_point_id: str = Field(
        ...,
        min_length=1,
        description=(
            "Deterministic id; format "
            "'cp:<item>:<at_time_iso>:<method>:<magnitude_rounded>'. "
            "Stable across runs."
        ),
    )
    item_name: str = Field(..., min_length=1)
    item_code: Optional[str] = Field(
        default=None,
        description="Coded identifier (LOINC / local code) when available.",
    )

    at_time: datetime = Field(
        ...,
        description="UTC datetime of the post-shift value (the index that 'flipped').",
    )
    method: ChangePointMethod = Field(
        default=ChangePointMethod.ZSCORE,
        description="Detector method that produced this change point.",
    )

    prev_value: Optional[float] = Field(default=None)
    curr_value: Optional[float] = Field(default=None)
    magnitude: float = Field(
        ...,
        description=(
            "Absolute difference (curr - prev) on the series axis. "
            "Sign preserved in ``direction``; this is |delta|."
        ),
    )
    direction: str = Field(
        default="UP",
        description="Sign of the shift: UP / DOWN / FLAT.",
    )
    score: float = Field(
        default=0.0,
        description="Detector-specific confidence (0-10). Method-dependent scale.",
    )
    z_score: Optional[float] = Field(
        default=None,
        description="Z-score at the change point (when method is ZSCORE / ENSEMBLE).",
    )
    window_size: int = Field(
        default=0, ge=0,
        description="Rolling window size (in samples) the detector used.",
    )
    notes: List[str] = Field(
        default_factory=list,
        description="Soft notes (e.g. 'BOCPD run-length converged at step 18').",
    )

    evidence_report_id: Optional[str] = Field(
        default=None,
        description="accession_no of the report carrying the post-shift value.",
    )
    supporting_diff_point_ids: List[str] = Field(
        default_factory=list,
        description=(
            "Stable fingerprints of supporting DiffPoints - format "
            "'dp:<item>:<prev_report_id>:<curr_report_id>'. Used by the "
            "citation graph (T22) to resolve back to the original "
            "paragraphs."
        ),
    )

    def to_audit_safe_dict(self) -> dict:
        """JSON-safe serialization (datetimes -> ISO, None preserved)."""
        return self.model_dump(mode="json")


class RefRangeDriftKind(str, Enum):
    """How a reference range shifted across two reports for the same item.

    * ``LOW_SHIFT``      - prev_ref.low and curr_ref.low differ (units-aware).
    * ``HIGH_SHIFT``     - prev_ref.high and curr_ref.high differ (units-aware).
    * ``UNIT_SHIFT``     - prev_ref.unit != curr_ref.unit (could be LIS vendor swap).
    * ``DICT_VERSION``   - ref_snapshot_at differs but ref bounds equal
                           (LIS vendor upgraded dictionary but kept numeric window).
    * ``BOUNDS_GREW``    - new report has strictly wider window (lower low OR higher high).
    * ``BOUNDS_SHRUNK``  - new report has strictly narrower window.
    """

    LOW_SHIFT = "LOW_SHIFT"
    HIGH_SHIFT = "HIGH_SHIFT"
    UNIT_SHIFT = "UNIT_SHIFT"
    DICT_VERSION = "DICT_VERSION"
    BOUNDS_GREW = "BOUNDS_GREW"
    BOUNDS_SHRUNK = "BOUNDS_SHRUNK"


class RefRangeDrift(BaseModel):
    """Reference range drifted between two reports for the same item.

    Captures the kind of shift, the prev/curr ref windows with their
    ``ref_snapshot_at``, and a severity score so the LLM channel and the
    audit chain (T11) can surface "this report used a different reference
    dictionary" — without ever hard-coding today's dictionary onto a
    historical report.

    Stable id
    ---------

    ``drift_id`` is a deterministic string built from
    ``item_name + prev_report_id + curr_report_id + kind``. Re-runs of the
    same diff pipeline produce identical ids, which is required for
    citation graph (T22) and audit re-identification (T11).
    """

    model_config = ConfigDict(extra="forbid")

    drift_id: str = Field(
        ...,
        min_length=1,
        description=(
            "Deterministic id; format "
            "'rrd:<item>:<prev_report_id>:<curr_report_id>:<kind>'. "
            "Stable across runs."
        ),
    )
    item_name: str = Field(..., min_length=1)
    item_code: Optional[str] = Field(
        default=None,
        description="Coded identifier (LOINC / local code) when available.",
    )

    kind: RefRangeDriftKind = Field(...)
    severity: float = Field(
        default=0.0, ge=0.0,
        description="Composite score 0-10. Higher = more clinically impactful drift.",
    )
    description: str = Field(
        default="",
        description="Human-readable summary of the drift (zh-CN).",
    )

    prev_ref: RefRangeWindow = Field(default_factory=RefRangeWindow)
    curr_ref: RefRangeWindow = Field(default_factory=RefRangeWindow)
    prev_report_id: Optional[str] = Field(
        default=None,
        description="Stable id (accession_no) of the earlier report.",
    )
    curr_report_id: Optional[str] = Field(
        default=None,
        description="Stable id of the later report.",
    )
    prev_observed_at: Optional[datetime] = Field(default=None)
    curr_observed_at: Optional[datetime] = Field(default=None)

    notes: List[str] = Field(
        default_factory=list,
        description="Soft notes (e.g. 'unit-only drift, no numeric change').",
    )

    def to_audit_safe_dict(self) -> dict:
        """JSON-safe serialization (datetimes -> ISO, None preserved)."""
        return self.model_dump(mode="json")


__all__ = [
    "ChangePoint",
    "ChangePointMethod",
    "DeltaStatus",
    "DiffEvidence",
    "DiffPoint",
    "MultiItemAnomaly",
    "RefRangeDrift",
    "RefRangeDriftKind",
    "RefRangeWindow",
]
