"""Tests for T26 — diff coverage scorer + bench metrics + LLM eval hook.

These tests pin down the contract of the M6 benchmark preparation layer:

* :class:`mcc.diff.coverage.DiffCoverageScorer` — precision / recall / F1 /
  coverage / per-item breakdown / single-point traceability.
* :class:`mcc.diff.coverage.expected_diff_points_from_reports` — pulls
  ground-truth DiffPoints off a Report's ``extra`` payload.
* :class:`mcc.bench.metrics.UnifiedMetrics` — composite coverage + latency
  record for benchmark snapshots.
* :mod:`mcc.llm.coverage_hook` — optional LLM-channel eval hook.

The matching contract is: two DiffPoints match when their
``(item_name, prev_report_id, curr_report_id)`` triple is equal. Empty
``prev_report_id`` / ``curr_report_id`` (None) match expected points that
also have None on that side — this keeps the shim path (LLM coverage hook)
usable without forcing every synthesised point to fake accession ids.

Failure modes exercised
-----------------------

* False positive — predicted DP that does not match any expected DP.
* False negative — expected DP that no predicted DP matches.
* Mixed — some match, some FP, some FN (precision / recall both > 0).
* Empty inputs — both empty; only predicted; only expected.
* Traceability — predicted with non-traceable evidence (None ids).
* Per-item breakdown — multiple items, only some match.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mcc.bench.metrics import (
    LatencyStats,
    UnifiedMetrics,
    aggregate_metrics,
    compute_unified_metrics,
    metrics_from_reports_with_expected,
)
from mcc.diff.coverage import (
    DiffCoverageScore,
    DiffCoverageScorer,
    PerItemBreakdown,
    expected_diff_points_from_reports,
    score_coverage,
)
from mcc.diff.models import DeltaStatus, DiffEvidence, DiffPoint
from mcc.ingest.schema import AbnormalFlag, Report, ReportItem, SourceKind
from mcc.llm.coverage_hook import (
    LLMCoverageHookResult,
    extract_referenced_diff_points,
    score_llm_against_ground_truth,
    summarizer_to_audit_safe,
)


UTC = timezone.utc


# ---------------------------------------------------------------------------
# Helpers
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
    if "abnormal_flag" not in kw:
        kw["abnormal_flag"] = AbnormalFlag.NORMAL
    return ReportItem(name=name, value=value, value_text=value_text, **kw)


def _dp(
    item_name: str,
    *,
    prev_report_id: str = "ACC-001",
    curr_report_id: str = "ACC-002",
    delta: float = 1.0,
    status: DeltaStatus = DeltaStatus.OK,
    expected_tags=None,
    evidence=None,
):
    """Build a DiffPoint with sane defaults for coverage tests."""
    return DiffPoint(
        item_name=item_name,
        prev_value=5.0,
        curr_value=5.0 + delta,
        prev_unit="mmol/L",
        curr_unit="mmol/L",
        value_axis="mmol/L",
        delta=delta,
        abs_delta=abs(delta),
        status=status,
        evidence=evidence or DiffEvidence(
            prev_report_id=prev_report_id,
            curr_report_id=curr_report_id,
        ),
        prev_observed_at=_aware(2024, 1, 1),
        curr_observed_at=_aware(2024, 7, 1),
        expected_tags=list(expected_tags or []),
    )


# ---------------------------------------------------------------------------
# Empty / boundary cases
# ---------------------------------------------------------------------------


def test_empty_predicted_and_expected():
    score = DiffCoverageScorer().score(predicted=[], expected=[])
    assert score.total_predicted == 0
    assert score.total_expected == 0
    assert score.true_positive == 0
    assert score.false_positive == 0
    assert score.false_negative == 0
    assert score.precision == 0.0
    assert score.recall == 0.0
    assert score.f1 == 0.0
    assert score.coverage == 0.0
    assert score.single_point_traceability == 1.0  # vacuous truth
    assert any("empty expected list" in n for n in score.notes)


def test_only_predicted_no_expected():
    predicted = [_dp("空腹血糖", prev_report_id="ACC-1", curr_report_id="ACC-2")]
    score = DiffCoverageScorer().score(predicted=predicted, expected=[])
    # All predicted are FP when no expected.
    assert score.total_predicted == 1
    assert score.total_expected == 0
    assert score.true_positive == 0
    assert score.false_positive == 1
    assert score.false_negative == 0
    assert score.precision == 0.0
    assert score.recall == 0.0
    assert score.coverage == 0.0


def test_only_expected_no_predicted():
    expected = [_dp("HbA1c", prev_report_id="ACC-A", curr_report_id="ACC-B")]
    score = DiffCoverageScorer().score(predicted=[], expected=expected)
    assert score.total_predicted == 0
    assert score.total_expected == 1
    assert score.false_negative == 1
    assert score.false_positive == 0
    assert score.recall == 0.0
    assert score.precision == 0.0
    assert score.coverage == 0.0


# ---------------------------------------------------------------------------
# False-positive scenarios
# ---------------------------------------------------------------------------


def test_all_predicted_are_false_positives():
    """Predicted DP's (item_name, prev, curr) does not match any expected."""
    predicted = [
        _dp("HbA1c", prev_report_id="ACC-X", curr_report_id="ACC-Y"),
        _dp("LDL", prev_report_id="ACC-X", curr_report_id="ACC-Y"),
    ]
    expected = [
        _dp("空腹血糖", prev_report_id="ACC-001", curr_report_id="ACC-002"),
    ]
    score = DiffCoverageScorer().score(predicted=predicted, expected=expected)
    assert score.true_positive == 0
    assert score.false_positive == 2
    assert score.false_negative == 1
    assert score.precision == 0.0
    assert score.recall == 0.0
    assert score.coverage == 0.0


def test_partial_false_positive():
    """1 of 2 predicted matches expected; the other is FP."""
    predicted = [
        _dp("空腹血糖", prev_report_id="ACC-001", curr_report_id="ACC-002"),
        _dp("LDL", prev_report_id="ACC-X", curr_report_id="ACC-Y"),
    ]
    expected = [
        _dp("空腹血糖", prev_report_id="ACC-001", curr_report_id="ACC-002"),
    ]
    score = DiffCoverageScorer().score(predicted=predicted, expected=expected)
    assert score.true_positive == 1
    assert score.false_positive == 1
    assert score.false_negative == 0
    assert score.precision == pytest.approx(0.5)
    assert score.recall == pytest.approx(1.0)
    assert score.f1 == pytest.approx(2 * 0.5 * 1.0 / (0.5 + 1.0))


# ---------------------------------------------------------------------------
# False-negative scenarios
# ---------------------------------------------------------------------------


def test_predicted_misses_expected():
    """Detector missed 2 expected points → 2 FN."""
    predicted = [
        _dp("空腹血糖", prev_report_id="ACC-001", curr_report_id="ACC-002"),
    ]
    expected = [
        _dp("空腹血糖", prev_report_id="ACC-001", curr_report_id="ACC-002"),
        _dp("HbA1c", prev_report_id="ACC-001", curr_report_id="ACC-002"),
        _dp("LDL", prev_report_id="ACC-001", curr_report_id="ACC-002"),
    ]
    score = DiffCoverageScorer().score(predicted=predicted, expected=expected)
    assert score.true_positive == 1
    assert score.false_positive == 0
    assert score.false_negative == 2
    assert score.precision == pytest.approx(1.0)
    assert score.recall == pytest.approx(1 / 3)
    assert score.coverage == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------
# Mixed scenario
# ---------------------------------------------------------------------------


def test_mixed_scenario_tp_fp_fn():
    """5 predicted, 4 expected, 3 match → 3 TP / 2 FP / 1 FN."""
    predicted = [
        _dp("空腹血糖", prev_report_id="A1", curr_report_id="A2"),
        _dp("HbA1c", prev_report_id="A1", curr_report_id="A2"),
        _dp("LDL", prev_report_id="A1", curr_report_id="A2"),
        _dp("HDL", prev_report_id="A1", curr_report_id="A2"),  # FP
        _dp("ALT", prev_report_id="A1", curr_report_id="A2"),  # FP
    ]
    expected = [
        _dp("空腹血糖", prev_report_id="A1", curr_report_id="A2"),
        _dp("HbA1c", prev_report_id="A1", curr_report_id="A2"),
        _dp("LDL", prev_report_id="A1", curr_report_id="A2"),
        _dp("AST", prev_report_id="A1", curr_report_id="A2"),  # missed
    ]
    score = DiffCoverageScorer().score(predicted=predicted, expected=expected)
    assert score.true_positive == 3
    assert score.false_positive == 2
    assert score.false_negative == 1
    assert score.precision == pytest.approx(3 / 5)
    assert score.recall == pytest.approx(3 / 4)
    assert score.f1 == pytest.approx(2 * 0.6 * 0.75 / (0.6 + 0.75))
    assert score.coverage == pytest.approx(3 / 4)


# ---------------------------------------------------------------------------
# Per-item breakdown
# ---------------------------------------------------------------------------


def test_per_item_breakdown_alignment():
    predicted = [
        _dp("空腹血糖", prev_report_id="A1", curr_report_id="A2"),
        _dp("HbA1c", prev_report_id="A1", curr_report_id="A2"),  # FP — not in expected
        _dp("LDL", prev_report_id="A1", curr_report_id="A2"),
    ]
    expected = [
        _dp("空腹血糖", prev_report_id="A1", curr_report_id="A2"),
        _dp("LDL", prev_report_id="A1", curr_report_id="A2"),
        _dp("HDL", prev_report_id="A1", curr_report_id="A2"),  # FN
    ]
    score = DiffCoverageScorer().score(predicted=predicted, expected=expected)
    by_item = {row.item_name: row for row in score.per_item_breakdown}
    assert set(by_item) == {"空腹血糖", "HbA1c", "LDL", "HDL"}

    # 空腹血糖 — only TP
    fpg = by_item["空腹血糖"]
    assert (fpg.true_positive, fpg.false_positive, fpg.false_negative) == (1, 0, 0)
    assert fpg.precision == 1.0
    assert fpg.recall == 1.0
    assert fpg.f1 == 1.0

    # HbA1c — only FP (predicted, not expected)
    hba = by_item["HbA1c"]
    assert (hba.true_positive, hba.false_positive, hba.false_negative) == (0, 1, 0)
    assert hba.precision == 0.0
    assert hba.recall == 0.0

    # LDL — TP
    ldl = by_item["LDL"]
    assert (ldl.true_positive, ldl.false_positive, ldl.false_negative) == (1, 0, 0)

    # HDL — only FN (expected, not predicted)
    hdl = by_item["HDL"]
    assert (hdl.true_positive, hdl.false_positive, hdl.false_negative) == (0, 0, 1)
    assert hdl.precision == 0.0
    assert hdl.recall == 0.0


def test_per_item_breakdown_sorted_alphabetically():
    """Items should be sorted alphabetically for stable snapshot diffs."""
    predicted = [_dp("Z-item", prev_report_id="A", curr_report_id="B")]
    expected = [_dp("A-item", prev_report_id="A", curr_report_id="B")]
    score = DiffCoverageScorer().score(predicted=predicted, expected=expected)
    names = [row.item_name for row in score.per_item_breakdown]
    assert names == sorted(names)


# ---------------------------------------------------------------------------
# Traceability metric
# ---------------------------------------------------------------------------


def test_traceability_when_reports_supplied():
    """Traceability = predicted with non-None prev/curr matching observed accessions."""
    predicted = [
        _dp("空腹血糖", prev_report_id="ACC-001", curr_report_id="ACC-002"),
        _dp("HbA1c", prev_report_id=None, curr_report_id="ACC-002"),  # not traceable
        _dp("LDL", prev_report_id="ACC-001", curr_report_id="ACC-999"),  # curr not in reports
    ]
    reports = [
        _report("ACC-001", _aware(2024, 1, 1), []),
        _report("ACC-002", _aware(2024, 7, 1), []),
    ]
    score = DiffCoverageScorer().score(
        predicted=predicted, expected=[], reports=reports
    )
    # Only the first predicted DP has both prev/curr present and matching.
    assert score.traceable_predicted == 1
    assert score.single_point_traceability == pytest.approx(1 / 3)


def test_traceability_no_reports_falls_back_to_none_check():
    """Without a report list, non-None ids count as traceable."""
    predicted = [
        _dp("空腹血糖", prev_report_id="ACC-001", curr_report_id="ACC-002"),
        _dp("HbA1c", prev_report_id=None, curr_report_id=None),
    ]
    score = DiffCoverageScorer().score(predicted=predicted, expected=[])
    assert score.traceable_predicted == 1
    assert score.single_point_traceability == pytest.approx(0.5)


def test_audit_risk_note_when_no_predicted_traceable():
    predicted = [
        _dp("空腹血糖", prev_report_id=None, curr_report_id=None),
    ]
    score = DiffCoverageScorer().score(predicted=predicted, expected=[])
    assert score.single_point_traceability == 0.0
    assert any("audit risk" in n for n in score.notes)


# ---------------------------------------------------------------------------
# Functional shortcut parity
# ---------------------------------------------------------------------------


def test_score_coverage_function_parity():
    predicted = [_dp("X", prev_report_id="A", curr_report_id="B")]
    expected = [_dp("X", prev_report_id="A", curr_report_id="B")]
    a = DiffCoverageScorer().score(predicted=predicted, expected=expected)
    b = score_coverage(predicted=predicted, expected=expected)
    assert a.f1 == b.f1
    assert a.coverage == b.coverage


# ---------------------------------------------------------------------------
# DiffPoint.expected_tags field
# ---------------------------------------------------------------------------


def test_diff_point_expected_tags_default_empty():
    dp = _dp("X", prev_report_id="A", curr_report_id="B")
    assert dp.expected_tags == []


def test_diff_point_expected_tags_round_trip():
    dp = _dp(
        "X",
        prev_report_id="A",
        curr_report_id="B",
        expected_tags=["should_detect", "unit_conversion_required"],
    )
    dumped = dp.to_audit_safe_dict()
    assert dumped["expected_tags"] == ["should_detect", "unit_conversion_required"]
    # Re-validate to ensure schema accepts the tags back.
    reloaded = DiffPoint.model_validate(dumped)
    assert reloaded.expected_tags == ["should_detect", "unit_conversion_required"]


# ---------------------------------------------------------------------------
# expected_diff_points_from_reports helper
# ---------------------------------------------------------------------------


def test_expected_diff_points_from_reports_returns_empty_for_normal_reports():
    """Schema-strict Report has no ``extra`` attribute; helper should silently return []."""
    r = _report("ACC-001", _aware(2024, 1, 1), [])
    out = expected_diff_points_from_reports([r])
    assert out == []


def test_expected_diff_points_from_reports_with_via_extra_dict():
    """If a Report-like object carries ``extra`` with expected_diff_points, helper picks them up."""
    class _RepWithExtra:
        accession_no = "ACC-DUMMY"
        extra = {
            "expected_diff_points": [
                {
                    "item_name": "空腹血糖",
                    "prev_value": 5.0,
                    "curr_value": 7.0,
                    "evidence": {
                        "prev_report_id": "ACC-DUMMY",
                        "curr_report_id": "ACC-DUMMY-2",
                    },
                }
            ]
        }

    out = expected_diff_points_from_reports([_RepWithExtra()])  # type: ignore[list-item]
    assert len(out) == 1
    assert out[0].item_name == "空腹血糖"
    assert out[0].evidence.prev_report_id == "ACC-DUMMY"


def test_expected_diff_points_handles_malformed_entries():
    """Malformed expected entries are skipped silently (do not raise)."""
    class _RepBadExtra:
        accession_no = "ACC-X"
        extra = {
            "expected_diff_points": [
                {"not": "a valid DiffPoint"},
                "not even a dict",
                None,
            ]
        }

    out = expected_diff_points_from_reports([_RepBadExtra()])  # type: ignore[list-item]
    assert out == []


# ---------------------------------------------------------------------------
# Unified metrics (bench/metrics.py)
# ---------------------------------------------------------------------------


def test_unified_metrics_basic_construction():
    predicted = [_dp("X", prev_report_id="A", curr_report_id="B")]
    expected = [_dp("X", prev_report_id="A", curr_report_id="B")]
    m = compute_unified_metrics(
        predicted=predicted,
        expected=expected,
        latency_samples_ms=[10, 20, 30, 40, 50],
        run_label="mcc_scale_200",
        scale="standard_200",
        metadata={"commit_sha": "abc123", "seed": 42},
    )
    assert isinstance(m, UnifiedMetrics)
    assert m.run_label == "mcc_scale_200"
    assert m.scale == "standard_200"
    assert m.coverage.precision == 1.0
    assert m.coverage.recall == 1.0
    assert m.coverage.f1 == 1.0
    assert m.coverage.coverage == 1.0
    assert m.latency.count == 5
    assert m.latency.p50_ms == 30.0
    assert m.latency.max_ms == 50.0
    assert m.latency.mean_ms == 30.0
    assert m.metadata["seed"] == 42


def test_unified_metrics_empty_latency():
    m = compute_unified_metrics(
        predicted=[],
        expected=[],
        run_label="empty",
    )
    assert m.latency.count == 0
    assert m.latency.p50_ms == 0.0
    assert m.latency.p95_ms == 0.0


def test_metrics_from_reports_with_expected_helper():
    """When reports carry no ``extra``, expected list is empty."""
    r1 = _report("ACC-001", _aware(2024, 1, 1), [])
    r2 = _report("ACC-002", _aware(2024, 7, 1), [])
    m = metrics_from_reports_with_expected(
        run_label="r",
        predicted=[],
        reports=[r1, r2],
    )
    assert m.coverage.total_expected == 0


def test_aggregate_metrics_empty():
    agg = aggregate_metrics([])
    assert agg["run_count"] == 0
    assert agg["mean_precision"] == 0.0
    assert agg["mean_recall"] == 0.0
    assert agg["mean_f1"] == 0.0
    assert agg["total_predicted"] == 0
    assert agg["total_expected"] == 0


def test_aggregate_metrics_averages():
    """Mean across two runs."""
    a = compute_unified_metrics(
        predicted=[_dp("X", prev_report_id="A", curr_report_id="B")],
        expected=[_dp("X", prev_report_id="A", curr_report_id="B")],
        latency_samples_ms=[10, 20],
        run_label="a",
    )
    b = compute_unified_metrics(
        predicted=[],
        expected=[_dp("Y", prev_report_id="A", curr_report_id="B")],
        latency_samples_ms=[100, 200],
        run_label="b",
    )
    agg = aggregate_metrics([a, b])
    assert agg["run_count"] == 2
    assert agg["mean_precision"] == pytest.approx((1.0 + 0.0) / 2)
    assert agg["mean_recall"] == pytest.approx((1.0 + 0.0) / 2)
    # Total predicted = 1 (a) + 0 (b) = 1
    assert agg["total_predicted"] == 1
    assert agg["total_expected"] == 2


def test_latency_stats_p95_handling():
    s = LatencyStats.from_samples([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert s.count == 10
    # p50 (rank=4) → sorted[4] = 5
    assert s.p50_ms == 5.0
    # p95 (rank=8.55 → clamped 9) → sorted[9] = 10
    assert s.p95_ms == 10.0
    assert s.max_ms == 10.0


# ---------------------------------------------------------------------------
# LLM eval hook (mcc.llm.coverage_hook)
# ---------------------------------------------------------------------------


def test_extract_referenced_diff_points_dedup_and_shape():
    """SummarizerResult → DP shims with stable shape and de-duped chunk ids."""

    class _FakeSummarizer:
        is_degraded = False
        disclaimer = "本输出为信息汇总参考，不构成诊断建议。"
        watermark = "ai_summary=true"

        def __init__(self):
            self.referenced_chunk_ids = [
                "chunk::空腹血糖::ACC-001::FINDING::0",
                "chunk::HbA1c::ACC-001::FINDING::1",
                "chunk::空腹血糖::ACC-001::FINDING::0",  # duplicate
            ]
            self.high_level = [
                _FakeFinding(["chunk::LDL::ACC-001::FINDING::2"]),
            ]

    class _FakeFinding:
        def __init__(self, ids):
            self.chunk_ids = ids

    dpts = extract_referenced_diff_points(_FakeSummarizer(), fallback_query="q")
    assert len(dpts) == 3  # de-duped from 4 → 3 unique chunk ids
    for dp in dpts:
        assert dp.expected_tags == ["llm_only"]
        assert dp.status == DeltaStatus.OK
    items = [d.item_name for d in dpts]
    assert items == ["空腹血糖", "HbA1c", "LDL"]


def test_extract_referenced_diff_points_handles_empty():
    class _Empty:
        referenced_chunk_ids = []
        high_level = []

    assert extract_referenced_diff_points(_Empty()) == []


def test_extract_referenced_diff_points_handles_missing_attrs():
    """Duck-typing: no referenced_chunk_ids at all."""

    class _Bare:
        pass

    assert extract_referenced_diff_points(_Bare()) == []


def test_score_llm_against_ground_truth_empty_inputs():
    class _Summarizer:
        referenced_chunk_ids = []
        high_level = []
        is_degraded = False

    result = score_llm_against_ground_truth(_Summarizer(), [])
    assert isinstance(result, LLMCoverageHookResult)
    assert result.extracted_predicted_count == 0
    assert result.score.total_predicted == 0
    assert result.score.coverage == 0.0
    assert any("0 chunk ids" in n for n in result.notes)


def test_score_llm_against_ground_truth_degraded_note():
    class _Summarizer:
        referenced_chunk_ids = ["chunk::空腹血糖::ACC-001::FINDING::0"]
        high_level = []
        is_degraded = True

    expected = [
        _dp("空腹血糖", prev_report_id="ACC-001", curr_report_id="ACC-002"),
    ]
    result = score_llm_against_ground_truth(_Summarizer(), expected)
    assert any("degraded" in n for n in result.notes)
    # Synthesized LLM DP has None prev/curr; expected has both populated → no match.
    assert result.score.true_positive == 0
    assert result.score.false_positive == 1
    assert result.score.false_negative == 1


def test_score_llm_against_ground_truth_matching_none_ids():
    """LLM shim DPs have None prev/curr; expected with same None pair should match."""

    class _Summarizer:
        referenced_chunk_ids = ["chunk::空腹血糖::ACC-001::FINDING::0"]
        high_level = []
        is_degraded = False

    # Expected with item_name that matches the synthesized item_name + None prev/curr
    expected = [
        _dp(
            "空腹血糖",
            prev_report_id=None,
            curr_report_id=None,
            evidence=DiffEvidence(prev_report_id=None, curr_report_id=None),
        ),
    ]
    result = score_llm_against_ground_truth(_Summarizer(), expected)
    assert result.score.true_positive == 1
    assert result.score.false_positive == 0
    assert result.score.coverage == 1.0


def test_score_llm_against_ground_truth_with_custom_scorer():
    """Passing a stub scorer records the call."""

    class _StubScorer:
        def __init__(self):
            self.called_with = None

        def score(self, *, predicted, expected, reports=None):
            self.called_with = (list(predicted), list(expected), reports)
            return DiffCoverageScore(
                total_predicted=len(predicted),
                total_expected=len(expected),
                true_positive=0,
                false_positive=len(predicted),
                false_negative=len(expected),
                precision=0.0,
                recall=0.0,
                f1=0.0,
                coverage=0.0,
                single_point_traceability=1.0,
                traceable_predicted=0,
            )

    class _Summarizer:
        referenced_chunk_ids = ["chunk::X::A::B::0"]
        high_level = []
        is_degraded = False

    stub = _StubScorer()
    score_llm_against_ground_truth(_Summarizer(), expected_diff_points=[], scorer=stub)
    assert stub.called_with is not None
    predicted_arg, expected_arg, reports_arg = stub.called_with
    assert len(predicted_arg) == 1
    assert predicted_arg[0].item_name == "X"
    assert expected_arg == []
    assert reports_arg is None


def test_summarizer_to_audit_safe_pydantic_path():
    class _Pydantic:
        def model_dump(self, mode=None):
            return {"x": 1, "mode": mode}

    out = summarizer_to_audit_safe(_Pydantic())
    assert out == {"x": 1, "mode": "json"}


def test_summarizer_to_audit_safe_dict_fallback():
    class _Dataclass:
        def __init__(self):
            self.x = 1
            self.y = "hello"

    out = summarizer_to_audit_safe(_Dataclass())
    assert out["x"] == 1
    assert out["y"] == "hello"


def test_summarizer_to_audit_safe_unknown_shape():
    class _Weird:
        pass

    assert summarizer_to_audit_safe(_Weird()) == {}


def test_summarizer_to_audit_safe_none():
    assert summarizer_to_audit_safe(None) == {}


# ---------------------------------------------------------------------------
# JSON-roundtrip stability for benchmark snapshots
# ---------------------------------------------------------------------------


def test_diff_coverage_score_round_trip():
    predicted = [_dp("X", prev_report_id="A", curr_report_id="B")]
    expected = [_dp("X", prev_report_id="A", curr_report_id="B")]
    score = DiffCoverageScorer().score(predicted=predicted, expected=expected)
    dumped = score.to_audit_safe_dict()
    # Every Pydantic model in the tree must be JSON-safe.
    assert isinstance(dumped["precision"], float)
    assert isinstance(dumped["per_item_breakdown"], list)
    assert dumped["per_item_breakdown"][0]["item_name"] == "X"


def test_unified_metrics_round_trip():
    m = compute_unified_metrics(
        predicted=[_dp("X", prev_report_id="A", curr_report_id="B")],
        expected=[_dp("X", prev_report_id="A", curr_report_id="B")],
        latency_samples_ms=[10, 20, 30],
        run_label="round_trip",
        metadata={"scale": "small"},
    )
    dumped = m.to_audit_safe_dict()
    assert dumped["run_label"] == "round_trip"
    assert dumped["metadata"]["scale"] == "small"
    assert dumped["coverage"]["precision"] == 1.0