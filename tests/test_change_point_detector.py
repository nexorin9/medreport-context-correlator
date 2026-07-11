"""Tests for :mod:`mcc.diff.change_point_detector` (T21).

The T21 detector is intentionally a weak-intelligence/statistical channel:
no LLM, no I/O, deterministic output. These tests cover the three method
families (PELT / BOCPD / sliding Z-score), pipeline integration into
DiffPoint.evidence, and the API-facing output shape.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from mcc.diff.change_point_detector import (
    ChangePointDetector,
    ChangePointDetectorConfig,
    detect_bocpd,
    detect_change_points,
    detect_pelt,
    detect_zscore,
)
from mcc.diff.models import ChangePointMethod
from mcc.diff.pipeline import DiffPipeline
from mcc.ingest.schema import AbnormalFlag, Report, ReportItem, SourceKind
from mcc.llm.summarizer import DegradedSummary


UTC = timezone.utc


def _aware(day: int) -> datetime:
    return datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=day)


def _item(value: float, *, name: str = "空腹血糖", code: str = "FPG") -> ReportItem:
    return ReportItem(
        name=name,
        code=code,
        value=value,
        unit="mmol/L",
        ref_low=3.9,
        ref_high=6.1,
        abnormal_flag=AbnormalFlag.HIGH if value > 6.1 else AbnormalFlag.NORMAL,
    )


def _report(accession: str, day: int, value: float, *, name: str = "空腹血糖") -> Report:
    observed_at = _aware(day)
    return Report(
        type="LIS - 生化",
        source_kind=SourceKind.LIS_HL7,
        patient_id="P-T21",
        accession_no=accession,
        observed_at=observed_at,
        items=[_item(value, name=name)],
        ref_snapshot_at=observed_at,
    )


class _AlwaysDegradedSummarizer:
    """Small summarizer stub so DiffPipeline tests never need an LLM endpoint."""

    def summarize_diff(self, **kwargs):  # noqa: D401 - test double
        return DegradedSummary(
            warnings=["test degraded path"],
            notes="stub_llm_unavailable",
            is_degraded=True,
        )


def test_pelt_detects_obvious_level_shift():
    values = [5.0, 5.1, 4.9, 5.0, 5.0, 9.2, 9.1, 9.0, 9.3, 9.1]
    times = [_aware(i) for i in range(len(values))]

    cp_indices = detect_pelt(values, times, penalty=4.0)

    assert cp_indices == [5]


def test_zscore_detects_spike_and_bocpd_is_callable():
    values = [5.0, 5.1, 4.9, 5.0, 8.5, 5.1, 5.0, 4.9]

    zscore_indices = detect_zscore(values, window=3, threshold=2.0)
    bocpd_indices = detect_bocpd(values, hazard=20.0, threshold=0.01)

    assert 4 in zscore_indices
    assert isinstance(bocpd_indices, list)
    assert all(isinstance(i, int) for i in bocpd_indices)


def test_detector_emits_change_point_with_report_evidence_and_stable_id():
    values = [5.0, 5.1, 4.9, 5.0, 5.0, 9.2, 9.1, 9.0, 9.3, 9.1]
    times = [_aware(i * 30) for i in range(len(values))]
    report_ids = [f"A{i:03d}" for i in range(len(values))]
    detector = ChangePointDetector(
        ChangePointDetectorConfig(
            min_samples=5,
            pelt_penalty=4.0,
            bocpd_threshold=0.99,
            zscore_window=3,
            zscore_threshold=10.0,
        )
    )

    out1 = detector.detect(
        values,
        times,
        item_name="空腹血糖",
        item_code="FPG",
        evidence_report_ids=report_ids,
    )
    out2 = detector.detect(
        values,
        times,
        item_name="空腹血糖",
        item_code="FPG",
        evidence_report_ids=report_ids,
    )

    assert len(out1) == 1
    cp = out1[0]
    assert cp.method in {ChangePointMethod.PELT, ChangePointMethod.ENSEMBLE}
    assert any("PELT" in note for note in cp.notes)
    assert cp.item_name == "空腹血糖"
    assert cp.item_code == "FPG"
    assert cp.evidence_report_id == "A005"
    assert cp.direction == "UP"
    assert cp.magnitude > 4.0
    assert cp.change_point_id == out2[0].change_point_id
    assert cp.to_audit_safe_dict()["change_point_id"].startswith("cp:空腹血糖:")


def test_detector_returns_empty_for_no_change_and_short_series():
    assert detect_change_points([5.0, 5.0], [_aware(1), _aware(2)], item_name="FPG") == []
    assert detect_change_points([5.0] * 8, [_aware(i) for i in range(8)], item_name="FPG") == []


def test_diff_pipeline_attaches_change_points_to_diff_evidence():
    reports = []
    for idx, value in enumerate([5.0, 5.1, 4.9, 5.0, 5.0, 9.2, 9.1, 9.0, 9.3, 9.1]):
        reports.append(_report(f"CP{idx:03d}", idx * 30, value))

    pipeline = DiffPipeline(
        summarizer=_AlwaysDegradedSummarizer(),
        change_point_detector=ChangePointDetector(
            ChangePointDetectorConfig(
                min_samples=5,
                pelt_penalty=4.0,
                bocpd_threshold=0.99,
                zscore_window=3,
                zscore_threshold=10.0,
            )
        ),
    )

    result = pipeline.run(query="近三年空腹血糖拐点", reports=reports, patient_id="P-T21")

    assert result.change_points, "pipeline should expose T21 change points"
    cp_id = result.change_points[0].change_point_id
    linked = [dp for dp in result.diff_points if cp_id in dp.evidence.change_point_ids]
    assert linked, "at least one DiffPoint should link to the supporting ChangePoint"
    assert any(dp.evidence.curr_report_id == result.change_points[0].evidence_report_id for dp in linked)


def test_three_methods_result_comparison_on_shift_series():
    """PELT, BOCPD and Z-score expose comparable index-list APIs."""
    values = [5.0, 5.1, 4.9, 5.0, 5.0, 9.2, 9.1, 9.0, 9.3, 9.1]
    times = [_aware(i) for i in range(len(values))]

    pelt = detect_pelt(values, times, penalty=4.0)
    bocpd = detect_bocpd(values, hazard=20.0, threshold=0.01)
    zscore = detect_zscore(values, window=3, threshold=2.0)

    assert pelt == [5]
    assert all(isinstance(xs, list) for xs in (pelt, bocpd, zscore))
    assert set(pelt).issubset(set(range(len(values))))
    assert set(bocpd).issubset(set(range(len(values))))
    assert set(zscore).issubset(set(range(len(values))))
