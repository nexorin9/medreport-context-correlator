"""Boundary tests for :mod:`mcc.diff`.

These tests pin down the invariant surface of the rule-based
DiffPointDetector (T9):

* Numeric deltas computed on a converted axis (mmol/L ↔ mg/dL).
* ``MISSING`` status when one or both sides lack a numeric value.
* ``UNEQUAL_UNITS`` status when units differ with no conversion axis.
* ``UNEQUAL_REFS`` surfaced as a note when reference windows diverge.
* Single-sided ref ranges (only ref_low OR only ref_high).
* ``detect_all`` rolling-pair behavior across multiple reports.
* Provenance fields ``prev_report_id`` / ``curr_report_id`` /
  ``prev_item_sub_id`` / ``curr_item_sub_id`` always populated.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mcc.diff import (
    DeltaStatus,
    DiffEngineResult,
    DiffPoint,
    DiffPointDetector,
    detect,
    detect_all,
)
from mcc.diff.unit_convert import (
    AXES,
    convert_to_base,
    identify_substance,
)
from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
)


UTC = timezone.utc


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _aware(year, month, day, hour=8, minute=0):
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _report(
    accession: str,
    observed_at: datetime,
    items,
    *,
    ref_snapshot_at=None,
    patient_id="P001",
    source_kind=SourceKind.LIS_HL7,
    type_="LIS - 血常规",
):
    return Report(
        type=type_,
        source_kind=source_kind,
        patient_id=patient_id,
        accession_no=accession,
        observed_at=observed_at,
        items=items,
        ref_snapshot_at=ref_snapshot_at or observed_at,
    )


def _item(name, value=None, *, value_text=None, **kw):
    """Build a ReportItem with sane defaults.

    Either ``value`` (numeric) or a non-empty ``value_text`` must be
    provided, matching the ReportItem schema invariant. Defaults:
    ``abnormal_flag=NORMAL``, otherwise whatever the caller specifies.
    """
    if "abnormal_flag" not in kw:
        kw["abnormal_flag"] = AbnormalFlag.NORMAL
    return ReportItem(name=name, value=value, value_text=value_text, **kw)


# ---------------------------------------------------------------------------
# Conversion table — sanity
# ---------------------------------------------------------------------------


def test_identify_substance_chinese_hint():
    assert identify_substance("空腹血糖") == "glucose"
    assert identify_substance("胆固醇") == "cholesterol"
    assert identify_substance("总胆红素") == "bilirubin"
    assert identify_substance("HbA1c") == "hba1c_percent"


def test_identify_substance_code_alias():
    assert identify_substance("Random Glucose", "GLU") == "glucose"
    assert identify_substance("Unknown name", "TC") == "cholesterol"


def test_identify_substance_unknown():
    assert identify_substance("Soil pH") is None
    assert identify_substance("", "ZZZ") is None


def test_convert_to_base_axis_roundtrip():
    """``factor`` = other_unit/base_unit; mg/dL → mmol/L is divide by 18.0182."""
    glucose_ax = AXES["glucose"]
    converted, axis_unit = convert_to_base(5.2, "mg/dL", glucose_ax)
    assert axis_unit == "mmol/L"
    assert round(converted, 4) == round(5.2 / 18.0182, 4)


def test_convert_to_base_already_on_axis():
    cholesterol_ax = AXES["cholesterol"]
    val, axis_unit = convert_to_base(4.5, "mmol/L", cholesterol_ax)
    assert val == 4.5
    assert axis_unit == "mmol/L"


def test_convert_to_base_unrelated_unit_passthrough():
    """Unknown unit → returned as-is, caller is expected to flag UNEQUAL_UNITS."""
    ax = AXES["glucose"]
    # mg/dL is recognized → divide by factor
    val, axis_unit = convert_to_base(180.182, "mg/dL", ax)
    assert axis_unit == "mmol/L"
    assert val == pytest.approx(10.0, rel=1e-4)
    # An unknown unit is returned unchanged (caller flags UNEQUAL_UNITS).
    val2, axis_unit2 = convert_to_base(10.0, "weird-unit", ax)
    assert val2 == 10.0
    assert axis_unit2 == "mmol/L"  # base_unit default


# ---------------------------------------------------------------------------
# Single-pair detector — happy paths
# ---------------------------------------------------------------------------


def test_detect_simple_numeric_pair_normal_to_high():
    prev = _report(
        "ACC-001",
        _aware(2024, 1, 1),
        [_item("空腹血糖", 5.2, code="GLU", unit="mmol/L", ref_low=3.9, ref_high=6.1)],
    )
    curr = _report(
        "ACC-002",
        _aware(2024, 7, 1),
        [_item("空腹血糖", 7.4, code="GLU", unit="mmol/L", ref_low=3.9, ref_high=6.1,
               abnormal_flag=AbnormalFlag.HIGH)],
    )

    dp = detect(prev_report=prev, curr_report=curr, item_name="空腹血糖")

    assert dp.status == DeltaStatus.OK
    assert dp.delta == pytest.approx(2.2)
    assert dp.abs_delta == pytest.approx(2.2)
    assert dp.value_axis == "mmol/L"
    assert dp.is_abnormal_now is True
    assert dp.abnormal_flag_change is True
    assert dp.prev_abnormal_flag == "N"
    assert dp.curr_abnormal_flag == "H"
    # Evidence wired
    assert dp.evidence.prev_report_id == "ACC-001"
    assert dp.evidence.curr_report_id == "ACC-002"
    # Ref snapshot preserved per-report
    assert dp.prev_ref.low == 3.9
    assert dp.curr_ref.high == 6.1
    assert dp.prev_ref.ref_snapshot_at == prev.ref_snapshot_at
    assert dp.curr_ref.ref_snapshot_at == curr.ref_snapshot_at


def test_detect_class_api_matches_functional():
    prev = _report("ACC-A", _aware(2024, 1, 1),
                   [_item("ALT", 30, unit="U/L", ref_low=7, ref_high=40)])
    curr = _report("ACC-B", _aware(2024, 6, 1),
                   [_item("ALT", 42, unit="U/L", ref_low=7, ref_high=40,
                          abnormal_flag=AbnormalFlag.HIGH)])

    dp_class = DiffPointDetector().detect(prev_report=prev, curr_report=curr, item_name="ALT")
    dp_func = detect(prev_report=prev, curr_report=curr, item_name="ALT")
    assert dp_class.model_dump() == dp_func.model_dump()


# ---------------------------------------------------------------------------
# Unit conversion paths
# ---------------------------------------------------------------------------


def test_detect_unit_conversion_mmol_l_to_mg_dl():
    """Realistic: prev value in mmol/L, curr value in mg/dL → both converted to mmol/L."""
    # 5.6 mmol/L glucose (NORMAL); 130 mg/dL ≈ 7.22 mmol/L (HIGH).
    # Delta on mmol/L axis ≈ 1.62.
    prev = _report(
        "ACC-X",
        _aware(2024, 1, 1),
        [_item("空腹血糖", 5.6, code="GLU", unit="mmol/L", ref_low=3.9, ref_high=6.1)],
    )
    curr = _report(
        "ACC-Y",
        _aware(2024, 7, 1),
        [_item("空腹血糖", 130, code="GLU", unit="mg/dL", ref_low=70, ref_high=110,
               abnormal_flag=AbnormalFlag.HIGH)],
    )
    dp = detect(prev_report=prev, curr_report=curr, item_name="空腹血糖")
    assert dp.status == DeltaStatus.OK
    assert dp.value_axis == "mmol/L"
    # prev was already on base axis; curr was converted 130/18.0182 ≈ 7.216 mmol/L.
    assert dp.prev_value == pytest.approx(5.6)
    assert dp.curr_value == pytest.approx(130 / 18.0182, rel=1e-3)
    # Delta = curr - prev on converted axis.
    assert dp.delta == pytest.approx((130 / 18.0182) - 5.6, rel=1e-3)
    # The conversion note should be present.
    assert any("converted" in n for n in dp.notes)


def test_detect_unequal_units_no_axis():
    """Non-recognized substance, mismatched units → UNEQUAL_UNITS, no delta."""
    # "SomeRandom" doesn't appear in SUBSTANCE_HINTS → axis is None.
    prev = _report(
        "ACC-P",
        _aware(2024, 1, 1),
        [_item("SomeRandom", 6.5, unit="unit-A", ref_low=5.5, ref_high=7.5)],
    )
    curr = _report(
        "ACC-Q",
        _aware(2024, 4, 1),
        [_item("SomeRandom", 7.0, unit="unit-B", ref_low=5.5, ref_high=7.5)],
    )
    dp = detect(prev_report=prev, curr_report=curr, item_name="SomeRandom")
    assert dp.status == DeltaStatus.UNEQUAL_UNITS
    assert dp.delta is None
    assert dp.abs_delta is None
    # Both values preserved so a reviewer can still see what was claimed.
    assert dp.prev_value == 6.5
    assert dp.curr_value == 7.0
    assert any("unit mismatch" in n for n in dp.notes)


# ---------------------------------------------------------------------------
# Missing / single-sided ref / unknown flag
# ---------------------------------------------------------------------------


def test_detect_missing_value_on_curr_side():
    prev = _report(
        "ACC-M1",
        _aware(2024, 1, 1),
        [_item("HbA1c", 5.6, unit="%", ref_low=4.0, ref_high=6.0)],
    )
    curr = _report(
        "ACC-M2",
        _aware(2024, 7, 1),
        # Numeric value absent; curr reports only free-text "see comment".
        [_item("HbA1c", value_text="see comment",
               unit="%",
               abnormal_flag=AbnormalFlag.UNKNOWN)],
    )
    dp = detect(prev_report=prev, curr_report=curr, item_name="HbA1c")
    # We compute a partial delta from prev value vs no curr value
    # by way of DEGRADED status (curr_flag=UNKNOWN, no usable value).
    assert dp.status in {DeltaStatus.OK, DeltaStatus.DEGRADED}
    # The curr value_text is preserved so the LLM can render it.
    assert dp.curr_value_text == "see comment"
    # When curr flag is UNKNOWN, is_abnormal_now must NOT be fabricated True.
    assert dp.is_abnormal_now is False


def test_detect_missing_item_on_curr_side():
    prev = _report(
        "ACC-N1",
        _aware(2024, 1, 1),
        [_item("胆固醇", 4.5, unit="mmol/L", ref_low=3.1, ref_high=5.2)],
    )
    curr = _report(
        "ACC-N2",
        _aware(2024, 7, 1),
        # No 胆固醇 item on the curr report
        [_item("甘油三酯", 1.2, unit="mmol/L", ref_low=0.4, ref_high=1.7)],
    )
    dp = detect(prev_report=prev, curr_report=curr, item_name="胆固醇")
    assert dp.status == DeltaStatus.MISSING
    assert dp.delta is None
    assert dp.prev_value == 4.5
    assert dp.curr_value is None


def test_detect_single_sided_ref_only_low():
    prev = _report(
        "ACC-S1",
        _aware(2024, 1, 1),
        [_item("ALT", 25, unit="U/L", ref_low=7, ref_high=None)],
    )
    curr = _report(
        "ACC-S2",
        _aware(2024, 6, 1),
        [_item("ALT", 41, unit="U/L", ref_low=7, ref_high=None,
               abnormal_flag=AbnormalFlag.HIGH)],
    )
    dp = detect(prev_report=prev, curr_report=curr, item_name="ALT")
    # Status stays OK; we still compute delta; is_abnormal_now derived from flag.
    assert dp.status == DeltaStatus.OK
    assert dp.delta == pytest.approx(16)
    assert dp.is_abnormal_now is True  # flagged HIGH upstream
    # Single-sided ref range — high=None
    assert dp.prev_ref.high is None
    assert dp.prev_ref.is_single_sided_low is True


def test_detect_single_sided_ref_only_high():
    prev = _report(
        "ACC-S3",
        _aware(2024, 1, 1),
        [_item("TSH", 4.6, unit="mIU/L", ref_low=None, ref_high=4.0)],
    )
    curr = _report(
        "ACC-S4",
        _aware(2024, 6, 1),
        [_item("TSH", 5.2, unit="mIU/L", ref_low=None, ref_high=4.0,
               abnormal_flag=AbnormalFlag.HIGH)],
    )
    dp = detect(prev_report=prev, curr_report=curr, item_name="TSH")
    assert dp.status == DeltaStatus.OK
    assert dp.is_abnormal_now is True
    assert dp.prev_ref.low is None
    assert dp.prev_ref.is_single_sided_high is True


# ---------------------------------------------------------------------------
# Ref range drift surfacing
# ---------------------------------------------------------------------------


def test_detect_ref_drift_surfaced_as_note():
    """Same item, different ref windows across reports → note preserved, delta OK."""
    prev = _report(
        "ACC-D1",
        _aware(2024, 1, 1),
        [_item("ALT", 32, unit="U/L", ref_low=7, ref_high=40)],
    )
    curr = _report(
        "ACC-D2",
        _aware(2024, 7, 1),
        [_item("ALT", 35, unit="U/L", ref_low=10, ref_high=50,
               abnormal_flag=AbnormalFlag.NORMAL)],
    )
    dp = detect(prev_report=prev, curr_report=curr, item_name="ALT")
    # Status remains OK; the drift is a NOTE not a hard error.
    assert dp.status == DeltaStatus.OK
    assert dp.delta == pytest.approx(3)
    assert any("ref_range" in n for n in dp.notes)
    # The exact ref windows are preserved (ref_snapshot_at distinguishes them).
    assert dp.prev_ref.low == 7 and dp.prev_ref.high == 40
    assert dp.curr_ref.low == 10 and dp.curr_ref.high == 50


# ---------------------------------------------------------------------------
# Repeated-measurement handling via sub_id
# ---------------------------------------------------------------------------


def test_detect_respects_sub_id_for_repeated_measurements():
    """When both items share sub_id='1' they're paired; sub_id='2' would not collide."""
    prev = _report(
        "ACC-R1",
        _aware(2024, 1, 1),
        [
            _item("血常规-WBC", 6.0, sub_id="1", unit="×10⁹/L", ref_low=4.0, ref_high=10.0),
            _item("血常规-WBC", 7.5, sub_id="2", unit="×10⁹/L", ref_low=4.0, ref_high=10.0),
        ],
    )
    curr = _report(
        "ACC-R2",
        _aware(2024, 7, 1),
        [_item("血常规-WBC", 9.5, sub_id="1", unit="×10⁹/L", ref_low=4.0, ref_high=10.0)],
    )
    dp = detect(prev_report=prev, curr_report=curr, item_name="血常规-WBC")
    # sub_id=1 is preferred
    assert dp.prev_value == 6.0
    assert dp.curr_value == 9.5
    assert dp.delta == pytest.approx(3.5)
    assert dp.evidence.prev_item_sub_id == "1"
    assert dp.evidence.curr_item_sub_id == "1"


# ---------------------------------------------------------------------------
# detect_all — multi-report rolling
# ---------------------------------------------------------------------------


def test_detect_all_emits_one_diff_per_pair_per_common_item():
    r1 = _report("ACC-A", _aware(2024, 1, 1),
                 [_item("ALT", 25, unit="U/L", ref_low=7, ref_high=40)])
    r2 = _report("ACC-B", _aware(2024, 4, 1),
                 [_item("ALT", 32, unit="U/L", ref_low=7, ref_high=40)])
    r3 = _report("ACC-C", _aware(2024, 7, 1),
                 [_item("ALT", 41, unit="U/L", ref_low=7, ref_high=40,
                        abnormal_flag=AbnormalFlag.HIGH)])

    result: DiffEngineResult = detect_all([r1, r2, r3], patient_id="P001")
    assert result.patient_id == "P001"
    assert result.report_count == 3
    assert result.pair_count == 2
    # Three reports → two adjacent pairs → two diff points for ALT
    assert len(result.diff_points) == 2
    by_item = result.by_item("ALT")
    assert len(by_item) == 2
    assert by_item[0].delta == pytest.approx(7)
    assert by_item[1].delta == pytest.approx(9)
    assert by_item[1].is_abnormal_now is True


def test_detect_all_handles_only_one_report():
    """Single-report patients: zero diffs, item appears once → skipped."""
    r1 = _report("ACC-S", _aware(2024, 1, 1),
                 [_item("ALT", 25, unit="U/L", ref_low=7, ref_high=40)])
    result = detect_all([r1], patient_id="P001")
    assert result.report_count == 1
    assert result.pair_count == 0
    assert result.count == 0
    assert "ALT" in result.skipped_item_names


def test_detect_all_sorts_by_observed_at():
    """Reports out of order get sorted internally."""
    r1 = _report("ACC-A", _aware(2024, 1, 1),
                 [_item("ALT", 25, unit="U/L", ref_low=7, ref_high=40)])
    r2 = _report("ACC-B", _aware(2024, 7, 1),
                 [_item("ALT", 41, unit="U/L", ref_low=7, ref_high=40,
                        abnormal_flag=AbnormalFlag.HIGH)])
    # NOTE: pass them in REVERSE chronological order
    result = detect_all([r2, r1], patient_id="P001")
    assert result.pair_count == 1
    assert result.diff_points[0].prev_value == 25
    assert result.diff_points[0].curr_value == 41


def test_detect_all_filters_by_patient_id():
    """Reports for a different patient are excluded."""
    r1 = _report("ACC-A", _aware(2024, 1, 1),
                 [_item("ALT", 25, unit="U/L", ref_low=7, ref_high=40)],
                 patient_id="P001")
    r2 = _report("ACC-B", _aware(2024, 7, 1),
                 [_item("ALT", 41, unit="U/L", ref_low=7, ref_high=40)],
                 patient_id="P002")
    result = detect_all([r1, r2], patient_id="P001")
    assert result.report_count == 1
    assert result.count == 0


def test_detect_all_surfaces_missing_diff_for_disjoint_items():
    """If ALT only on prev and AST only on curr, both produce MISSING diffs."""
    r1 = _report("ACC-D1", _aware(2024, 1, 1),
                 [_item("ALT", 25, unit="U/L", ref_low=7, ref_high=40)])
    r2 = _report("ACC-D2", _aware(2024, 7, 1),
                 [_item("AST", 22, unit="U/L", ref_low=7, ref_high=40)])
    result = detect_all([r1, r2], patient_id="P001")
    statuses = sorted({d.status for d in result.diff_points})
    assert DeltaStatus.MISSING in statuses
    # Both items individually have skipped_item_names (only appear once).
    assert set(result.skipped_item_names) == {"ALT", "AST"}


def test_detect_all_only_abnormal_helper():
    r1 = _report("ACC-AB1", _aware(2024, 1, 1),
                 [_item("ALT", 25, unit="U/L", ref_low=7, ref_high=40),
                  _item("AST", 20, unit="U/L", ref_low=7, ref_high=40)])
    r2 = _report("ACC-AB2", _aware(2024, 7, 1),
                 # Both items now genuinely out of range.
                 [_item("ALT", 55, unit="U/L", ref_low=7, ref_high=40,
                        abnormal_flag=AbnormalFlag.HIGH),
                  _item("AST", 45, unit="U/L", ref_low=7, ref_high=40,
                        abnormal_flag=AbnormalFlag.HIGH)])
    result = detect_all([r1, r2], patient_id="P001")
    abnormal = result.only_abnormal()
    # Both ALT and AST cross into HIGH state from NORMAL.
    assert len(abnormal) == 2
    assert {a.item_name for a in abnormal} == {"ALT", "AST"}


# ---------------------------------------------------------------------------
# Evidence always populated for non-MISSING
# ---------------------------------------------------------------------------


def test_evidence_always_present_when_both_items_exist():
    prev = _report("ACC-E1", _aware(2024, 1, 1),
                   [_item("GLU", 5.0, unit="mmol/L", ref_low=3.9, ref_high=6.1)])
    curr = _report("ACC-E2", _aware(2024, 7, 1),
                   [_item("GLU", 5.0, unit="mmol/L", ref_low=3.9, ref_high=6.1)])
    dp = detect(prev_report=prev, curr_report=curr, item_name="GLU")
    assert dp.evidence.prev_report_id == "ACC-E1"
    assert dp.evidence.curr_report_id == "ACC-E2"
    assert dp.evidence.prev_item_sub_id is None  # not provided
    assert dp.evidence.curr_item_sub_id is None
    assert dp.prev_observed_at == prev.observed_at
    assert dp.curr_observed_at == curr.observed_at


# ---------------------------------------------------------------------------
# Smoke: diff JSON serialization
# ---------------------------------------------------------------------------


def test_diff_point_json_safe_round_trip():
    prev = _report("ACC-J1", _aware(2024, 1, 1),
                   [_item("ALT", 25, unit="U/L", ref_low=7, ref_high=40)])
    curr = _report("ACC-J2", _aware(2024, 7, 1),
                   [_item("ALT", 41, unit="U/L", ref_low=7, ref_high=40,
                          abnormal_flag=AbnormalFlag.HIGH)])
    dp = detect(prev_report=prev, curr_report=curr, item_name="ALT")
    json_dict = dp.to_audit_safe_dict()
    rehydrated = DiffPoint(**json_dict)
    assert rehydrated == dp
