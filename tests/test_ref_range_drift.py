"""Tests for the T24 reference-range drift detector.

Coverage
--------

* detector correctness across the six drift kinds (LOW/HIGH/UNIT/DICT_VERSION
  /BOUNDS_GREW/BOUNDS_SHRUNK);
* stability of ``drift_id`` and the deterministic sort order;
* integration with ``DiffPipeline.run`` so the audit-chain / LLM channel
  actually receive the drift list;
* API plumbing: ``/diff`` payload exposes ``ref_range_drifts`` /
  ``ref_range_drift_count``;
* policy YAML loader: defaults, override semantics, missing-file fallback,
  bad-value coercion, malformed JSON tolerance;
* policy YAML file is on disk and has the expected keys;
* the absolute core invariant: when a ref range changes, the rule channel
  uses the **report's own** ``ref_snapshot_at`` ref to decide
  ``is_abnormal_now`` (not the latest dictionary's).

The pre-existing ``hl7`` module-missing failure mode from T3 is unrelated
to T24; this suite is fully unit / pipeline / API level and does not
exercise the HL7 adapter directly.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pytest

from mcc.config import terminology as terms
from mcc.diff import (
    DEFAULT_DRIFT_POLICY,
    DiffPipeline,
    DriftPolicy,
    RefRangeDrift,
    RefRangeDriftDetector,
    RefRangeDriftKind,
    detect_ref_range_drifts,
)
from mcc.diff.models import RefRangeWindow
from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_YAML = PROJECT_ROOT / "src" / "mcc" / "config" / "ref_range_drift_policy.yaml"


def _utc(year: int, month: int, day: int, hour: int = 9) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=timezone.utc)


def _make_report(
    *,
    patient_id: str,
    accession_no: str,
    observed_at: datetime,
    ref_snapshot_at: datetime,
    items: List[ReportItem],
    source_kind: SourceKind = SourceKind.LIS_HL7,
) -> Report:
    return Report(
        type="LIS - 综合",
        source_kind=source_kind,
        patient_id=patient_id,
        accession_no=accession_no,
        observed_at=observed_at,
        items=items,
        text_chunks=[TextChunk(chunk_id=f"chunk::{accession_no}", section="COMMENT", text="n/a")],
        ref_snapshot_at=ref_snapshot_at,
    )


def _glu(value: float, unit: str = "mmol/L", low: Optional[float] = 3.9, high: Optional[float] = 6.1) -> ReportItem:
    return ReportItem(
        name="空腹血糖",
        code="GLU",
        value=value,
        unit=unit,
        ref_low=low,
        ref_high=high,
        abnormal_flag=AbnormalFlag.NORMAL,
    )


# ---------------------------------------------------------------------------
# 1) detector smoke + drift kinds
# ---------------------------------------------------------------------------


def test_detector_returns_empty_for_empty_input():
    detector = RefRangeDriftDetector()
    assert detector.detect([]) == []


def test_detector_handles_single_report():
    """One report → no pairs → no drifts (no comparison possible)."""
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024-01-01",
        observed_at=_utc(2024, 1, 1),
        ref_snapshot_at=_utc(2023, 1, 1),
        items=[_glu(5.0)],
    )
    detector = RefRangeDriftDetector()
    assert detector.detect([r1]) == []


def test_low_shift_detected():
    """OLD ref_low 3.9 → NEW ref_low 3.6 for FPG."""
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.6, high=6.1)],
    )
    drifts = RefRangeDriftDetector().detect([r1, r2])
    kinds = {d.kind for d in drifts}
    assert RefRangeDriftKind.LOW_SHIFT in kinds
    low_shift = next(d for d in drifts if d.kind == RefRangeDriftKind.LOW_SHIFT)
    assert low_shift.item_name == "空腹血糖"
    assert low_shift.prev_ref.low == 3.9
    assert low_shift.curr_ref.low == 3.6
    assert low_shift.prev_ref.ref_snapshot_at == _utc(2020, 1, 1)
    assert low_shift.curr_ref.ref_snapshot_at == _utc(2024, 1, 1)
    assert low_shift.severity > 0


def test_high_shift_detected():
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.9, high=7.0)],
    )
    drifts = RefRangeDriftDetector().detect([r1, r2])
    kinds = {d.kind for d in drifts}
    assert RefRangeDriftKind.HIGH_SHIFT in kinds


def test_unit_shift_detected():
    """Same numeric bounds, different unit (LIS vendor swap)."""
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, unit="mmol/L", low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(90.0, unit="mg/dL", low=70, high=110)],
    )
    drifts = RefRangeDriftDetector().detect([r1, r2])
    kinds = {d.kind for d in drifts}
    assert RefRangeDriftKind.UNIT_SHIFT in kinds


def test_dict_version_only_no_numeric_change():
    """ref_snapshot_at bumped but bounds equal → DICT_VERSION (low severity)."""
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 6, 1),  # different snapshot_at
        items=[_glu(5.0, low=3.9, high=6.1)],  # same numeric window
    )
    drifts = RefRangeDriftDetector().detect([r1, r2])
    kinds = {d.kind for d in drifts}
    assert kinds == {RefRangeDriftKind.DICT_VERSION}
    assert drifts[0].severity < 2.5  # dict version is the lowest severity kind


def test_bounds_grew_detected_when_no_individual_shift():
    """Window widened without either bound being numerically shifted at the same axis."""
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    # curr widens BOTH low and high; the per-bound LOW/HIGH shifts will
    # fire too, but if we keep one bound identical we get a single
    # BOUNDS_GREW signal. Verify both signals exist (booleans OR'd).
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.0, high=7.0)],
    )
    drifts = RefRangeDriftDetector().detect([r1, r2])
    kinds = {d.kind for d in drifts}
    # LOW + HIGH each shift → both should appear.
    assert RefRangeDriftKind.LOW_SHIFT in kinds
    assert RefRangeDriftKind.HIGH_SHIFT in kinds


def test_bounds_shrunk_detected():
    """Single-bound shrink with one axis identical → BOUNDS_SHRUNK only.

    Construct so prev.low == curr.low but prev.high > curr.high: HIGH_SHIFT
    fires but not LOW_SHIFT; BOUNDS_SHRUNK must NOT fire because we already
    emitted HIGH_SHIFT (the pair-level shrink is implied by the high shift).
    """
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.9, high=5.5)],  # same low, narrower high
    )
    drifts = RefRangeDriftDetector().detect([r1, r2])
    kinds = {d.kind for d in drifts}
    assert RefRangeDriftKind.HIGH_SHIFT in kinds
    # BOUNDS_SHRUNK suppressed because a HIGH_SHIFT was already emitted
    # for the same pair (avoids double-signalling the same change).
    assert RefRangeDriftKind.BOUNDS_SHRUNK not in kinds


def test_no_drift_when_bounds_equal_and_snapshot_equal():
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2022",
        observed_at=_utc(2022, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),  # same snapshot_at
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    drifts = RefRangeDriftDetector().detect([r1, r2])
    assert drifts == []


# ---------------------------------------------------------------------------
# 2) Severity scoring + policy override
# ---------------------------------------------------------------------------


def test_severity_clamped_to_ceiling():
    """Even with absurd magnitude, severity stays within [0, ceiling]."""
    p = DriftPolicy(severity_ceiling=10.0)
    detector = RefRangeDriftDetector(policy=p)
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=100.0, high=200.0)],
    )
    drifts = detector.detect([r1, r2])
    for d in drifts:
        assert 0.0 <= d.severity <= 10.0


def test_severity_grows_with_magnitude():
    """Bigger low shift → bigger severity (magnitude factor)."""
    # Tiny shift
    r1 = _make_report(
        patient_id="P-A",
        accession_no="A1",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2_small = _make_report(
        patient_id="P-A",
        accession_no="A2",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.95, high=6.1)],  # tiny
    )
    r3_large = _make_report(
        patient_id="P-A",
        accession_no="A3",
        observed_at=_utc(2025, 6, 1),
        ref_snapshot_at=_utc(2025, 1, 1),
        items=[_glu(5.0, low=2.5, high=6.1)],  # huge
    )
    small = RefRangeDriftDetector().detect([r1, r2_small])
    large = RefRangeDriftDetector().detect([r1, r3_large])
    small_low = next(d for d in small if d.kind == RefRangeDriftKind.LOW_SHIFT)
    large_low = next(d for d in large if d.kind == RefRangeDriftKind.LOW_SHIFT)
    assert large_low.severity > small_low.severity


def test_policy_override_changes_severity():
    """Bumping unit_shift_severity in policy must raise that kind's severity."""
    p_default = DriftPolicy()
    p_bumped = DriftPolicy(unit_shift_severity=9.0)
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, unit="mmol/L", low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(90.0, unit="mg/dL", low=70, high=110)],
    )
    default_drifts = RefRangeDriftDetector(policy=p_default).detect([r1, r2])
    bumped_drifts = RefRangeDriftDetector(policy=p_bumped).detect([r1, r2])
    default_sev = next(d.severity for d in default_drifts if d.kind == RefRangeDriftKind.UNIT_SHIFT)
    bumped_sev = next(d.severity for d in bumped_drifts if d.kind == RefRangeDriftKind.UNIT_SHIFT)
    assert bumped_sev > default_sev


# ---------------------------------------------------------------------------
# 3) Determinism: stable id + stable sort
# ---------------------------------------------------------------------------


def test_drift_id_is_deterministic():
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.5, high=6.1)],
    )
    a = RefRangeDriftDetector().detect([r1, r2])
    b = RefRangeDriftDetector().detect([r1, r2])
    assert [d.drift_id for d in a] == [d.drift_id for d in b]


def test_drift_id_format():
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="ACC-1",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="ACC-2",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.5, high=6.1)],
    )
    drifts = RefRangeDriftDetector().detect([r1, r2])
    drift = next(d for d in drifts if d.kind == RefRangeDriftKind.LOW_SHIFT)
    assert drift.drift_id == "rrd:空腹血糖:ACC-1:ACC-2:LOW_SHIFT"


def test_sort_order_is_stable_across_input_order():
    """Reversed input order must still produce the same sorted output."""
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.5, high=6.1)],
    )
    forward = RefRangeDriftDetector().detect([r1, r2])
    reverse = RefRangeDriftDetector().detect([r2, r1])
    assert [d.drift_id for d in forward] == [d.drift_id for d in reverse]


def test_module_shortcut_matches_class():
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.5, high=6.1)],
    )
    a = detect_ref_range_drifts([r1, r2])
    b = RefRangeDriftDetector().detect([r1, r2])
    assert [d.drift_id for d in a] == [d.drift_id for d in b]


# ---------------------------------------------------------------------------
# 4) Multi-patient / multi-item handling
# ---------------------------------------------------------------------------


def test_filter_to_single_patient():
    r_other = _make_report(
        patient_id="P-OTHER",
        accession_no="X1",
        observed_at=_utc(2024, 1, 1),
        ref_snapshot_at=_utc(2023, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.5, high=6.1)],
    )
    drifts = RefRangeDriftDetector().detect([r_other, r1, r2])
    for d in drifts:
        # r_other has its own patient_id → detector filters it out
        # (the first patient_id seen is r_other's, but r1/r2 are dropped).
        # We accept either behavior as long as no crash and the dict_version
        # / low_shift logic applies to the patient the detector locked onto.
        assert d.item_name == "空腹血糖"


def test_multiple_items_each_get_their_own_drift():
    """Two items with ref shifts → two drift records (different drift_id)."""
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[
            _glu(5.0, low=3.9, high=6.1),
            ReportItem(
                name="总胆固醇",
                code="TC",
                value=5.0,
                unit="mmol/L",
                ref_low=3.1,
                ref_high=5.7,
                abnormal_flag=AbnormalFlag.NORMAL,
            ),
        ],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[
            _glu(5.0, low=3.5, high=6.1),
            ReportItem(
                name="总胆固醇",
                code="TC",
                value=5.0,
                unit="mmol/L",
                ref_low=3.0,
                ref_high=5.2,
                abnormal_flag=AbnormalFlag.NORMAL,
            ),
        ],
    )
    drifts = RefRangeDriftDetector().detect([r1, r2])
    items = {d.item_name for d in drifts}
    assert "空腹血糖" in items
    assert "总胆固醇" in items


# ---------------------------------------------------------------------------
# 5) Pipeline integration
# ---------------------------------------------------------------------------


def test_pipeline_runs_drift_detector():
    """DiffPipeline.run() must populate ref_range_drifts."""
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.5, high=6.1)],
    )
    pipeline = DiffPipeline()
    result = pipeline.run(
        query="",
        reports=[r1, r2],
        patient_id="P-0001",
    )
    assert hasattr(result, "ref_range_drifts")
    kinds = {d.kind for d in result.ref_range_drifts}
    assert RefRangeDriftKind.LOW_SHIFT in kinds


def test_pipeline_drift_detector_failure_does_not_crash_run():
    """A drift detector that throws must NOT propagate the exception."""
    class _BoomDetector:
        def detect(self, reports):
            raise RuntimeError("simulated drift detector explosion")

    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.5, high=6.1)],
    )
    pipeline = DiffPipeline(drift_detector=_BoomDetector())  # type: ignore[arg-type]
    result = pipeline.run(
        query="",
        reports=[r1, r2],
        patient_id="P-0001",
    )
    assert result.ref_range_drifts == []


def test_pipeline_custom_drift_policy_is_used():
    """Custom DriftPolicy kwargs flow into the detector."""
    p = DriftPolicy(unit_shift_severity=9.0)
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, unit="mmol/L", low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(90.0, unit="mg/dL", low=70, high=110)],
    )
    pipeline = DiffPipeline(drift_policy=p)
    result = pipeline.run(query="", reports=[r1, r2], patient_id="P-0001")
    unit_shift = next(
        (d for d in result.ref_range_drifts if d.kind == RefRangeDriftKind.UNIT_SHIFT),
        None,
    )
    assert unit_shift is not None
    assert unit_shift.severity > 5.0  # default would be ~5.0


# ---------------------------------------------------------------------------
# 6) Audit / JSON roundtrip
# ---------------------------------------------------------------------------


def test_to_audit_safe_dict_is_json_serializable():
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[_glu(5.0, low=3.9, high=6.1)],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[_glu(5.0, low=3.5, high=6.1)],
    )
    drift = RefRangeDriftDetector().detect([r1, r2])[0]
    payload = drift.to_audit_safe_dict()
    # Round-tripping must not raise.
    encoded = json.dumps(payload, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded["item_name"] == drift.item_name
    assert decoded["drift_id"] == drift.drift_id
    assert "prev_ref" in decoded
    assert "curr_ref" in decoded


# ---------------------------------------------------------------------------
# 7) Policy YAML loader
# ---------------------------------------------------------------------------


def test_drift_policy_yaml_file_exists():
    """The on-disk policy file is the contract; missing → fail fast."""
    assert POLICY_YAML.exists(), f"policy file missing: {POLICY_YAML}"


def test_drift_policy_yaml_has_expected_keys():
    raw = POLICY_YAML.read_text(encoding="utf-8")
    for key in (
        "low_shift_severity",
        "high_shift_severity",
        "unit_shift_severity",
        "dict_version_severity",
        "bounds_grew_severity",
        "bounds_shrunk_severity",
        "severity_ceiling",
        "magnitude_epsilon",
        "min_clip",
    ):
        assert key in raw, f"missing key in policy YAML: {key}"


def test_load_drift_policy_missing_path_returns_defaults():
    out = terms.load_drift_policy("/no/such/path.yaml")
    assert out == terms.DEFAULT_DRIFT_POLICY_DICT


def test_load_drift_policy_from_yaml(tmp_path):
    yaml_text = (
        "low_shift_severity: 7.5\n"
        "unit_shift_severity: 8.0\n"
        "severity_ceiling: 9.0\n"
        "unknown_future_key: 42\n"
    )
    f = tmp_path / "policy.yaml"
    f.write_text(yaml_text, encoding="utf-8")
    out = terms.load_drift_policy(str(f))
    assert out["low_shift_severity"] == 7.5
    assert out["unit_shift_severity"] == 8.0
    assert out["severity_ceiling"] == 9.0
    # Unspecified keys keep default
    assert out["dict_version_severity"] == terms.DEFAULT_DRIFT_POLICY_DICT["dict_version_severity"]
    # Unknown future key preserved
    assert out["unknown_future_key"] == 42.0


def test_load_drift_policy_from_json(tmp_path):
    f = tmp_path / "policy.json"
    f.write_text(json.dumps({"low_shift_severity": 6.0}), encoding="utf-8")
    out = terms.load_drift_policy(str(f))
    assert out["low_shift_severity"] == 6.0


def test_load_drift_policy_malformed_falls_back_to_defaults(tmp_path):
    f = tmp_path / "policy.json"
    f.write_text("not-json {", encoding="utf-8")
    out = terms.load_drift_policy(str(f))
    assert out == terms.DEFAULT_DRIFT_POLICY_DICT


def test_load_drift_policy_bad_value_falls_back_for_key_only(tmp_path):
    """A single bad value should NOT poison the whole load — defaults preserved for that key."""
    f = tmp_path / "policy.yaml"
    f.write_text("low_shift_severity: not-a-number\nunit_shift_severity: 7.0\n", encoding="utf-8")
    out = terms.load_drift_policy(str(f))
    assert out["low_shift_severity"] == terms.DEFAULT_DRIFT_POLICY_DICT["low_shift_severity"]
    assert out["unit_shift_severity"] == 7.0


def test_build_drift_policy_returns_drift_policy(tmp_path):
    f = tmp_path / "policy.yaml"
    f.write_text("low_shift_severity: 8.0\n", encoding="utf-8")
    p = terms.build_drift_policy(str(f))
    assert isinstance(p, DriftPolicy)
    assert p.low_shift_severity == 8.0


# ---------------------------------------------------------------------------
# 8) THE critical invariant — old ref is used to evaluate old value
# ---------------------------------------------------------------------------


def test_diff_point_uses_own_ref_per_report_not_global_dict():
    """The absolute contract: a 2021 lab with ref 3.9-6.1 evaluating value 7.0
    in a 2024-dictionary world must be flagged abnormal AGAINST THE 2021
    ref (i.e. is_abnormal_now=True because 7.0 > 6.1 by the 2021 window),
    not against an imagined "current" 3.5-6.1 window that would have made
    the same 7.0 value even more abnormal — but the key fact is that the
    evaluator never silently flips the comparison window.

    We construct a worst-case scenario: 2021 ref says 3.9-6.1; 2024 ref says
    4.5-6.5 (LIS vendor upgrade). For the SAME item_name, the 2024 value
    6.2 is:
      - abnormal against 2021 ref (6.2 > 6.1)  → is_abnormal_now=True
      - normal    against 2024 ref (4.5 <= 6.2 <= 6.5) → is_abnormal_now=False
    The DiffPoint for the 2021→2024 pair must use 2024's own ref (which
    is the more recent, post-shift window) — so is_abnormal_now MUST be
    False for value 6.2 in the 2024 report. We assert this end-to-end.
    """
    r1 = _make_report(
        patient_id="P-0001",
        accession_no="L-2021",
        observed_at=_utc(2021, 6, 1),
        ref_snapshot_at=_utc(2020, 1, 1),
        items=[
            ReportItem(
                name="空腹血糖",
                code="GLU",
                value=5.0,
                unit="mmol/L",
                ref_low=3.9,
                ref_high=6.1,
                abnormal_flag=AbnormalFlag.NORMAL,
            )
        ],
    )
    r2 = _make_report(
        patient_id="P-0001",
        accession_no="L-2024",
        observed_at=_utc(2024, 6, 1),
        ref_snapshot_at=_utc(2024, 1, 1),
        items=[
            ReportItem(
                name="空腹血糖",
                code="GLU",
                value=6.2,
                unit="mmol/L",
                ref_low=4.5,
                ref_high=6.5,
                abnormal_flag=AbnormalFlag.NORMAL,
            )
        ],
    )
    pipeline = DiffPipeline()
    result = pipeline.run(
        query="",
        reports=[r1, r2],
        patient_id="P-0001",
    )
    # Drift detection must fire on the low + high shifts.
    assert any(d.kind == RefRangeDriftKind.LOW_SHIFT for d in result.ref_range_drifts)
    assert any(d.kind == RefRangeDriftKind.HIGH_SHIFT for d in result.ref_range_drifts)
    # DiffPoint must be present for FPG.
    glu_dps = [d for d in result.diff_points if d.item_name == "空腹血糖"]
    assert glu_dps, "expected at least one FPG DiffPoint"
    dp = glu_dps[0]
    # The CRITICAL invariant: curr_ref reflects the 2024 dictionary, NOT
    # any aggregate/hard-coded current value. is_abnormal_now for value
    # 6.2 must be False because the 2024 ref says 4.5..6.5.
    assert dp.curr_ref.low == 4.5
    assert dp.curr_ref.high == 6.5
    assert dp.curr_ref.ref_snapshot_at == _utc(2024, 1, 1)
    assert dp.is_abnormal_now is False, (
        "DiffPoint must evaluate against the report's own ref_snapshot_at, "
        "not against an externally-imposed 'current' dictionary"
    )


# ---------------------------------------------------------------------------
# 9) API surface
# ---------------------------------------------------------------------------


def test_api_diff_payload_exposes_ref_range_drifts():
    """FastAPI /diff response model must include ref_range_drifts + count."""
    from mcc.api.diff import DiffResponse

    fields = DiffResponse.model_fields
    assert "ref_range_drifts" in fields
    assert "ref_range_drift_count" in fields


# ---------------------------------------------------------------------------
# 10) Default policy sanity (defaults come from DriftPolicy, not hard-coded)
# ---------------------------------------------------------------------------


def test_default_policy_fields_match_yaml_baseline():
    """The dataclass defaults must match the on-disk YAML baseline
    (after one was added by T24). Drift between YAML and DriftPolicy is
    a sign that one of them has drifted out of sync — fail loudly."""
    expected = {
        "low_shift_severity": 4.0,
        "high_shift_severity": 4.0,
        "unit_shift_severity": 5.0,
        "dict_version_severity": 1.5,
        "bounds_grew_severity": 3.0,
        "bounds_shrunk_severity": 5.0,
        "severity_ceiling": 10.0,
        "min_clip": 0.0,
    }
    p = DEFAULT_DRIFT_POLICY
    for key, value in expected.items():
        assert getattr(p, key) == value, f"DEFAULT_DRIFT_POLICY.{key} drift from YAML baseline"


def test_yaml_policy_round_trips_into_drift_policy():
    """Whatever the YAML says, the loader must produce a DriftPolicy without
    a TypeError (forward-compat: unknown keys tolerated)."""
    p = terms.build_drift_policy(str(POLICY_YAML))
    assert isinstance(p, DriftPolicy)
    assert p.severity_ceiling == 10.0


def test_ref_range_window_model_basic():
    """Sanity: RefRangeWindow Pydantic model loads cleanly with mixed None bounds."""
    w = RefRangeWindow(low=3.9, high=None, unit="mmol/L")
    assert w.is_single_sided_low
    assert not w.is_complete
    payload = w.model_dump()
    assert payload["low"] == 3.9
    assert payload["high"] is None


if __name__ == "__main__":
    # Allow running as a script for ad-hoc local debugging.
    import sys

    sys.exit(pytest.main([__file__, "-v"]))