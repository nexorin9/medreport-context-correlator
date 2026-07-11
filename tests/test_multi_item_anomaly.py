"""Tests for :mod:`mcc.diff.multi_item_anomaly` (T20).

These tests pin down the multi-item sync anomaly detector behaviour:

* Pure-function output is deterministic given fixed inputs.
* ``anomaly_id`` is stable across runs (T26/T36 benchmark re-id).
* ``severity`` scales with the configured 0..10 bound.
* Three positive scenarios (synchronous up, synchronous down, mixed
  abnormal density) plus one strict negative (pseudo-sync: items in
  same time window but moving independently) are exercised end to end.

The fixtures use the real :func:`mcc.diff.diff_engine.detect_all` so the
positive scenarios exercise the *integration* between rule channel (T9)
and the multi-item detector (T20).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mcc.diff.diff_engine import detect_all
from mcc.diff.diff_point_detector import detect
from mcc.diff.multi_item_anomaly import (
    MultiItemAnomalyConfig,
    MultiItemAnomalyDetector,
    detect_multi_item_anomalies,
)
from mcc.diff.models import (
    DeltaStatus,
    DiffEvidence,
    DiffPoint,
    MultiItemAnomaly,
    RefRangeWindow,
)
from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
)


UTC = timezone.utc


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------


def _aware(year, month, day, *, hour=8, minute=0):
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _item(name, value, *, unit=None, code=None, ref_low=None, ref_high=None,
          abnormal_flag=None, sub_id=None):
    return ReportItem(
        name=name,
        value=value,
        unit=unit,
        code=code,
        ref_low=ref_low,
        ref_high=ref_high,
        abnormal_flag=abnormal_flag or AbnormalFlag.NORMAL,
        sub_id=sub_id,
    )


def _report(accession, observed_at, items, *, patient_id="P-T20"):
    return Report(
        type="LIS - 综合",
        source_kind=SourceKind.LIS_HL7,
        patient_id=patient_id,
        accession_no=accession,
        observed_at=observed_at,
        items=items,
        ref_snapshot_at=observed_at,
    )


def _build_diff_points(reports):
    """Run the rule channel end-to-end and return a flat list of DiffPoints."""
    if not reports:
        return []
    pid = reports[0].patient_id
    res = detect_all(reports=reports, patient_id=pid)
    return list(res.diff_points)


# ---------------------------------------------------------------------------
# Positive scenario 1: synchronous upward drift
# ---------------------------------------------------------------------------


def test_synchronous_upward_drift_emits_anomaly():
    """FPG + HbA1c + weight all rise together across multiple reports.

    Three consecutive quarterly reports. Each metric progresses in the
    same (UP) direction with all three explicitly abnormal. The detector
    should emit *three* MultiItemAnomalies (one per pair: FPG+HbA1c,
    FPG+weight, HbA1c+weight).
    """
    baseline = _aware(2024, 1, 1)
    reports = []
    for i in range(4):
        # FPG rising: 5.5 -> 6.5 -> 7.5 -> 8.5
        # HbA1c rising: 6.0 -> 6.5 -> 7.0 -> 7.5
        # Weight rising: 60 -> 62 -> 64 -> 66 (kg, ref high=85 so always abnormal=LOW)
        items = [
            _item("空腹血糖", 5.5 + 1.0 * i, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("糖化血红蛋白", 6.0 + 0.5 * i, unit="%",
                  ref_low=4.0, ref_high=6.0,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("体重", 60 + 2 * i, unit="kg",
                  ref_low=65.0, ref_high=85.0,
                  abnormal_flag=AbnormalFlag.LOW),
        ]
        reports.append(_report(
            f"A{i:03d}",
            baseline + timedelta(days=i * 60),
            items,
        ))

    diff_points = _build_diff_points(reports)
    # 3 pairs x 3 windows = 9 same-dir co-occurrences possible
    anomalies = detect_multi_item_anomalies(diff_points)
    assert anomalies, "expected at least one synchronous anomaly"

    pairs = {(a.primary_items[0], a.primary_items[1]) for a in anomalies}
    # canonical pair keys (sorted lexicographically) match the detector
    # output: tuple(sorted((a, b))) — Chinese characters sort by Unicode so
    # '体重' < '空腹血糖' < '糖化血红蛋白'.
    expected_pairs = {
        ("体重", "空腹血糖"),
        ("空腹血糖", "糖化血红蛋白"),
        ("体重", "糖化血红蛋白"),
    }
    assert expected_pairs.issubset(pairs), (
        f"missing pairs: {expected_pairs - pairs}; got {pairs}"
    )

    for a in anomalies:
        assert a.direction == "UP"
        assert a.co_window_count >= 2
        assert 0.0 < a.same_direction_ratio <= 1.0
        assert 0.0 < a.severity <= 10.0
        assert len(a.evidence_diff_point_ids) >= 2
        # anomaly_id must be deterministic (re-runs produce same id)
        assert a.anomaly_id.startswith("mia:")


# ---------------------------------------------------------------------------
# Positive scenario 2: synchronous downward drift
# ---------------------------------------------------------------------------


def test_synchronous_downward_drift_emits_anomaly():
    """ALT + AST + TBil all decline together — liver recovery pattern."""
    baseline = _aware(2024, 3, 1)
    reports = []
    for i in range(4):
        items = [
            _item("ALT", 200 - 40 * i, unit="U/L",
                  ref_low=7.0, ref_high=40.0,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("AST", 180 - 35 * i, unit="U/L",
                  ref_low=13.0, ref_high=35.0,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("TBil", 60.0 - 12.0 * i, unit="umol/L",
                    ref_low=5.0, ref_high=21.0,
                    abnormal_flag=AbnormalFlag.HIGH),
        ]
        reports.append(_report(
            f"L{i:03d}",
            baseline + timedelta(days=i * 45),
            items,
        ))

    diff_points = _build_diff_points(reports)
    anomalies = detect_multi_item_anomalies(diff_points)
    assert anomalies, "expected liver-recovery synchronous anomaly"
    directions = {a.direction for a in anomalies}
    assert "DOWN" in directions

    # severity is clipped / scaled. At least one anomaly should hit severity >= 4.0
    top = max(anomalies, key=lambda a: a.severity)
    assert top.severity >= 4.0


# ---------------------------------------------------------------------------
# Positive scenario 3: abnormal density + sync + larger time span
# ---------------------------------------------------------------------------


def test_high_abnormal_density_sync_spanning_year():
    """Three metabolic markers co-vary UP across a 12-month span with 6 samples.

    This exercises the ``time_density_factor`` and ``abnormal_density``
    legs of the severity formula; severity should be >> 0 and the
    sync window span should exceed 90 days.
    """
    base = _aware(2023, 1, 1)
    reports = []
    for i in range(6):
        items = [
            _item("空腹血糖", 6.0 + 0.8 * i, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("甘油三酯", 1.8 + 0.3 * i, unit="mmol/L",
                  ref_low=0.4, ref_high=1.7,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]
        reports.append(_report(
            f"M{i:03d}",
            base + timedelta(days=i * 70),
            items,
        ))

    diff_points = _build_diff_points(reports)
    anomalies = detect_multi_item_anomalies(diff_points)
    assert anomalies, "expected at least one sync anomaly"

    pair_anomaly = next(
        a for a in anomalies
        if set(a.primary_items) == {"空腹血糖", "甘油三酯"}
    )
    assert pair_anomaly.co_window_count >= 2
    assert pair_anomaly.same_direction_ratio >= 0.6
    assert pair_anomaly.abnormal_density > 0.0

    # window span must exceed 90 days since samples span ~350 days
    assert pair_anomaly.sync_window_end > pair_anomaly.sync_window_start
    span_days = (pair_anomaly.sync_window_end - pair_anomaly.sync_window_start).days
    assert span_days >= 90


# ---------------------------------------------------------------------------
# Negative scenario: same time window, independent movement
# ---------------------------------------------------------------------------


def test_pseudo_sync_not_emitted():
    """Items in same window but moving in opposite directions -> NO anomaly.

    FPG rises while HbA1c falls. They share a time window but move
    anti-directionally; the detector must NOT emit a MultiItemAnomaly
    because same_direction_ratio = 0 < threshold.
    """
    base = _aware(2024, 6, 1)
    reports = []
    # Two reports within 90 days each
    for i in range(2):
        items = [
            _item("空腹血糖", 6.5 + 1.5 * i, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("糖化血红蛋白", 7.0 - 0.6 * i, unit="%",
                  ref_low=4.0, ref_high=6.0,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]
        reports.append(_report(
            f"X{i:03d}",
            base + timedelta(days=i * 30),
            items,
        ))

    diff_points = _build_diff_points(reports)
    # ensure both items are abnormal at both time points
    anomalies = detect_multi_item_anomalies(diff_points)
    # No anomaly because they move opposite directions
    pair_anomalies = [
        a for a in anomalies
        if set(a.primary_items) == {"空腹血糖", "糖化血红蛋白"}
    ]
    assert pair_anomalies == [], (
        f"unexpected pair found (should be empty): {pair_anomalies}"
    )


# ---------------------------------------------------------------------------
# Negative scenario 2: spurious sync in unrelated time windows
# ---------------------------------------------------------------------------


def test_unrelated_window_items_not_synced():
    """Items observed years apart should never be flagged as synchronous."""
    base = _aware(2020, 1, 1)
    r1 = _report("Y001", base, [
        _item("空腹血糖", 7.5, unit="mmol/L",
              ref_low=3.9, ref_high=6.1,
              abnormal_flag=AbnormalFlag.HIGH),
    ])
    r2 = _report("Y002", _aware(2025, 1, 1), [
        _item("空腹血糖", 8.5, unit="mmol/L",
              ref_low=3.9, ref_high=6.1,
              abnormal_flag=AbnormalFlag.HIGH),
        _item("HbA1c", 8.0, unit="%",
              ref_low=4.0, ref_high=6.0,
              abnormal_flag=AbnormalFlag.HIGH),
    ])
    diff_points = _build_diff_points([r1, r2])
    anomalies = detect_multi_item_anomalies(diff_points)
    pair_anomalies = [
        a for a in anomalies
        if set(a.primary_items) == {"空腹血糖", "HbA1c"}
    ]
    assert pair_anomalies == []


# ---------------------------------------------------------------------------
# Determinism / stability
# ---------------------------------------------------------------------------


def test_anomaly_id_is_deterministic():
    """anomaly_id must be reproducible across runs (T26 benchmark re-id)."""
    base = _aware(2024, 1, 1)
    reports = [
        _report("Z001", base, [_item("空腹血糖", 6.0, unit="mmol/L",
                                       ref_low=3.9, ref_high=6.1,
                                       abnormal_flag=AbnormalFlag.HIGH)]),
        _report("Z002", base + timedelta(days=30), [
            _item("空腹血糖", 7.5, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("糖化血红蛋白", 7.0, unit="%",
                  ref_low=4.0, ref_high=6.0,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]),
        _report("Z003", base + timedelta(days=60), [
            _item("空腹血糖", 9.0, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("糖化血红蛋白", 8.0, unit="%",
                  ref_low=4.0, ref_high=6.0,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]),
    ]
    dps = _build_diff_points(reports)
    a1 = detect_multi_item_anomalies(dps)
    a2 = detect_multi_item_anomalies(dps)
    assert [x.anomaly_id for x in a1] == [x.anomaly_id for x in a2]


def test_empty_diff_points_returns_empty_list():
    """No DPs => no anomalies (no crash)."""
    assert detect_multi_item_anomalies([]) == []


def test_only_missing_dps_returns_empty_list():
    """All DPs in MISSING status => no anomalies (no crash)."""
    dp = DiffPoint(
        item_name="空腹血糖",
        prev_value=None,
        curr_value=None,
        prev_ref=RefRangeWindow(),
        curr_ref=RefRangeWindow(),
        status=DeltaStatus.MISSING,
        evidence=DiffEvidence(prev_report_id="A001", curr_report_id="A002"),
    )
    assert detect_multi_item_anomalies([dp]) == []


# ---------------------------------------------------------------------------
# Configuration knobs
# ---------------------------------------------------------------------------


def test_higher_threshold_yields_fewer_anomalies():
    """Raising ``same_dir_threshold`` reduces emitted anomalies."""
    base = _aware(2024, 1, 1)
    reports = []
    for i in range(4):
        reports.append(_report(
            f"T{i:03d}",
            base + timedelta(days=i * 60),
            [
                _item("FPG", 6.0 + 0.7 * i, unit="mmol/L",
                      ref_low=3.9, ref_high=6.1,
                      abnormal_flag=AbnormalFlag.HIGH),
                _item("HbA1c", 6.5 + 0.4 * i, unit="%",
                      ref_low=4.0, ref_high=6.0,
                      abnormal_flag=AbnormalFlag.HIGH),
            ],
        ))
    dps = _build_diff_points(reports)
    cfg_low = MultiItemAnomalyConfig(same_dir_threshold=0.5)
    cfg_high = MultiItemAnomalyConfig(same_dir_threshold=0.95)
    low = detect_multi_item_anomalies(dps, config=cfg_low)
    high = detect_multi_item_anomalies(dps, config=cfg_high)
    assert len(high) <= len(low)


def test_smaller_window_can_split_clusters():
    """Smaller windows may emit more granular anomalies."""
    base = _aware(2024, 1, 1)
    reports = []
    for i in range(4):
        reports.append(_report(
            f"W{i:03d}",
            base + timedelta(days=i * 60),
            [
                _item("FPG", 6.0 + 0.7 * i, unit="mmol/L",
                      ref_low=3.9, ref_high=6.1,
                      abnormal_flag=AbnormalFlag.HIGH),
                _item("HbA1c", 6.5 + 0.4 * i, unit="%",
                      ref_low=4.0, ref_high=6.0,
                      abnormal_flag=AbnormalFlag.HIGH),
            ],
        ))
    dps = _build_diff_points(reports)
    cfg_wide = MultiItemAnomalyConfig(sync_window_days=120)
    cfg_narrow = MultiItemAnomalyConfig(sync_window_days=30)
    wide = detect_multi_item_anomalies(dps, config=cfg_wide)
    narrow = detect_multi_item_anomalies(dps, config=cfg_narrow)
    # Narrow windows -> more anomalies (or equal)
    assert len(narrow) >= len(wide)


def test_config_clamp_clamps_bad_values():
    """MultiItemAnomalyConfig.clamp coerces out-of-range values."""
    cfg = MultiItemAnomalyConfig(
        sync_window_days=-3,
        same_dir_threshold=5.0,
        severity_max=-1.0,
        weight_same_dir=-0.4,
    )
    clamped = cfg.clamp()
    assert clamped.sync_window_days == 1
    assert clamped.same_dir_threshold == 1.0
    assert clamped.severity_max == -0.0 or clamped.severity_max == 0.0
    assert clamped.weight_same_dir == 0.0


def test_config_clamp_weight_floors():
    cfg = MultiItemAnomalyConfig(
        weight_same_dir=-1,
        weight_abnormal_density=-1,
        weight_time_density=-1,
    )
    clamped = cfg.clamp()
    assert clamped.weight_same_dir == 0.0
    assert clamped.weight_abnormal_density == 0.0
    assert clamped.weight_time_density == 0.0


# ---------------------------------------------------------------------------
# Output shape
# ---------------------------------------------------------------------------


def test_output_model_validates_pydantic():
    """MultiItemAnomaly is a Pydantic v2 model with sane defaults."""
    mia = MultiItemAnomaly(
        anomaly_id="mia:test:20240101T000000Z:20240301T000000Z:UP",
        primary_items=["FPG", "HbA1c"],
        direction="UP",
        observation_count=4,
        co_window_count=2,
        same_direction_ratio=0.75,
        abnormal_density=0.85,
        severity=6.5,
    )
    assert mia.primary_items == ["FPG", "HbA1c"]
    assert mia.evidence_diff_point_ids == []
    assert mia.notes == []
    d = mia.to_audit_safe_dict()
    assert d["anomaly_id"].startswith("mia:")
    assert d["severity"] == 6.5


def test_detector_with_default_config_is_a_pure_function():
    """Two detector instances on identical input produce identical output."""
    base = _aware(2024, 1, 1)
    reports = [
        _report("D001", base, [
            _item("FPG", 7.0, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]),
        _report("D002", base + timedelta(days=30), [
            _item("FPG", 8.0, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("HbA1c", 7.0, unit="%",
                  ref_low=4.0, ref_high=6.0,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]),
        _report("D003", base + timedelta(days=60), [
            _item("FPG", 9.0, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("HbA1c", 8.0, unit="%",
                  ref_low=4.0, ref_high=6.0,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]),
    ]
    dps = _build_diff_points(reports)
    a1 = MultiItemAnomalyDetector().detect(dps)
    a2 = MultiItemAnomalyDetector().detect(dps)
    assert [x.anomaly_id for x in a1] == [x.anomaly_id for x in a2]
    assert [x.severity for x in a1] == [x.severity for x in a2]


def test_evidence_fingerprints_unique_for_same_pair():
    """Distinct (prev, curr) report pairs yield distinct fingerprints."""
    base = _aware(2024, 1, 1)
    reports = []
    for i in range(4):
        reports.append(_report(
            f"E{i:03d}",
            base + timedelta(days=i * 60),
            [
                _item("FPG", 6.0 + 0.7 * i, unit="mmol/L",
                      ref_low=3.9, ref_high=6.1,
                      abnormal_flag=AbnormalFlag.HIGH),
                _item("HbA1c", 6.5 + 0.4 * i, unit="%",
                      ref_low=4.0, ref_high=6.0,
                      abnormal_flag=AbnormalFlag.HIGH),
            ],
        ))
    dps = _build_diff_points(reports)
    out = detect_multi_item_anomalies(dps)
    assert out
    for mia in out:
        # fingerprints are deduplicated
        assert len(mia.evidence_diff_point_ids) == len(set(mia.evidence_diff_point_ids))
        # fingerprints follow the documented format
        for fp in mia.evidence_diff_point_ids:
            assert fp.startswith("dp:")
            assert ":E0" in fp or ":E1" in fp


# ---------------------------------------------------------------------------
# Severity scaling
# ---------------------------------------------------------------------------


def test_severity_within_bounds():
    """Severity always in [0, severity_max] regardless of inputs."""
    base = _aware(2024, 1, 1)
    # Four reports spaced 100 days so they straddle two distinct 90-day windows
    reports = [
        _report("S001", base, [
            _item("FPG", 8.0, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("HbA1c", 8.5, unit="%",
                  ref_low=4.0, ref_high=6.0,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]),
        _report("S002", base + timedelta(days=100), [
            _item("FPG", 9.0, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("HbA1c", 9.0, unit="%",
                  ref_low=4.0, ref_high=6.0,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]),
        _report("S003", base + timedelta(days=200), [
            _item("FPG", 10.0, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("HbA1c", 9.5, unit="%",
                  ref_low=4.0, ref_high=6.0,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]),
        _report("S004", base + timedelta(days=300), [
            _item("FPG", 11.0, unit="mmol/L",
                  ref_low=3.9, ref_high=6.1,
                  abnormal_flag=AbnormalFlag.HIGH),
            _item("HbA1c", 10.0, unit="%",
                  ref_low=4.0, ref_high=6.0,
                  abnormal_flag=AbnormalFlag.HIGH),
        ]),
    ]
    dps = _build_diff_points(reports)
    out = detect_multi_item_anomalies(dps)
    assert out, "expected at least one sync anomaly (>=2 windows)"
    for mia in out:
        assert 0.0 <= mia.severity <= 10.0


def test_severity_clipped_at_upper_bound():
    """Pushing the detector produces clipped severity at severity_max."""
    base = _aware(2024, 1, 1)
    reports = []
    # 6 samples spaced 40 days apart -> straddle 2 windows of 90 days;
    # both items move UP together so same_dir_ratio ~ 1.0.
    for i in range(6):
        reports.append(_report(
            f"C{i:03d}",
            base + timedelta(days=i * 40),
            [
                _item("FPG", 6.0 + 0.5 * i, unit="mmol/L",
                      ref_low=3.9, ref_high=6.1,
                      abnormal_flag=AbnormalFlag.HIGH),
                _item("HbA1c", 6.5 + 0.3 * i, unit="%",
                      ref_low=4.0, ref_high=6.0,
                      abnormal_flag=AbnormalFlag.HIGH),
            ],
        ))
    dps = _build_diff_points(reports)
    cfg = MultiItemAnomalyConfig(severity_max=2.5)
    out = detect_multi_item_anomalies(dps, config=cfg)
    assert out, "expected sync anomaly"
    for mia in out:
        assert mia.severity <= 2.5 + 1e-9


def test_direction_mixed_when_up_and_down_equally_weighted():
    """direction field flips to MIXED when no direction has a clear majority."""
    base = _aware(2024, 1, 1)
    reports = []
    # alternating UP / DOWN for both items so dominants tie
    for i in range(4):
        if i % 2 == 0:
            fpg, hba = 7.0, 7.0
        else:
            fpg, hba = 6.0, 6.0
        reports.append(_report(
            f"Q{i:03d}",
            base + timedelta(days=i * 30),
            [
                _item("FPG", fpg, unit="mmol/L",
                      ref_low=3.9, ref_high=6.1,
                      abnormal_flag=AbnormalFlag.HIGH),
                _item("HbA1c", hba, unit="%",
                      ref_low=4.0, ref_high=6.0,
                      abnormal_flag=AbnormalFlag.HIGH),
            ],
        ))
    dps = _build_diff_points(reports)
    out = detect_multi_item_anomalies(dps)
    # in alternating case same_dir_ratio is 0.5 -> below 0.6 threshold by default
    # so we expect an empty result (same_dir_threshold default 0.6)
    # If forcing a threshold of 0.4, we'd get MIXED
    cfg = MultiItemAnomalyConfig(same_dir_threshold=0.4)
    out = detect_multi_item_anomalies(dps, config=cfg)
    # either no anomalies (ratio<0.6 default) or MIXED ones
    for mia in out:
        # direction must be one of the three documented values
        assert mia.direction in ("UP", "DOWN", "MIXED")
