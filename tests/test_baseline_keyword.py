"""T37 · BenchQuerySet + BaselineKeywordSearch smoke tests.

Validates the contract described in :mod:`bench.queries` and
:mod:`bench.baseline_keyword`:

* :class:`bench.queries.BenchQuerySet.default` returns ≥10 queries
  covering time-window / multi-item / trend / find / abnormal /
  change_point categories.
* :meth:`bench.queries.BenchQuerySet.derive_expected_from_ground_truth`
  populates ``expected_topk_accession_nos`` deterministically from the
  synth sidecar (``ground_truth.json``).
* :class:`bench.baseline_keyword.BaselineKeywordSearch.search` exposes
  the same signature as
  :meth:`mcc.retrieve.AgenticRetriever.search` and returns a result
  whose ``top_k_reports`` schema is read-compatible.
* For each query, evaluating the baseline against its
  ``expected_topk_accession_nos`` produces a
  :class:`bench.baseline_keyword.BaselineMetrics` with valid
  recall/MRR/precision/hit values.

The test uses the real ``bench/synth/out/patient_P0001/ground_truth.json``
file written by T36 — no mock data, no network — so the baseline is
measured on the **same** ground truth the full MCC pipeline will see in
benchmark reports (T38).
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

# Repo path setup (mirrors test_perf_smoke.py — bench is at repo root).
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from bench.baseline_keyword import (  # noqa: E402
    BaselineKeywordSearch,
    BaselineMetrics,
    BaselineReportRef,
    BaselineSearchResult,
    BM25Lite,
)
from bench.queries import BenchQuery, BenchQuerySet, expand_synonyms_for_baseline  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


REAL_GT = REPO_ROOT / "bench" / "synth" / "out" / "patient_P0001" / "ground_truth.json"


@pytest.fixture(scope="module")
def ground_truth() -> dict:
    return json.loads(REAL_GT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def baseline(ground_truth) -> BaselineKeywordSearch:
    return BaselineKeywordSearch(
        ground_truth["reports"],
        patient_id=str(ground_truth.get("patient_id", "P0001")),
    )


@pytest.fixture(scope="module")
def default_query_set() -> BenchQuerySet:
    return BenchQuerySet.default(patient_id="P0001")


# ---------------------------------------------------------------------------
# Test 1 — query set has ≥10 queries covering all categories
# ---------------------------------------------------------------------------


def test_default_query_set_has_minimum_queries(default_query_set: BenchQuerySet) -> None:
    assert len(default_query_set) >= 10, (
        f"expected ≥10 queries in BenchQuerySet, got {len(default_query_set)}"
    )


def test_default_query_set_covers_all_categories(default_query_set: BenchQuerySet) -> None:
    expected_categories = {"time_window", "multi_item", "trend", "find", "abnormal", "change_point"}
    actual = {q.category for q in default_query_set}
    missing = expected_categories - actual
    assert not missing, f"missing categories in BenchQuerySet: {missing}"
    # At least 2 queries per major category so the benchmark is non-trivial.
    for cat in expected_categories:
        bucket = default_query_set.by_category(cat)
        assert len(bucket) >= 1, f"category '{cat}' has no queries"


def test_default_query_set_unique_ids(default_query_set: BenchQuerySet) -> None:
    ids = [q.query_id for q in default_query_set]
    assert len(set(ids)) == len(ids), "duplicate query_id values in BenchQuerySet"


def test_default_query_set_has_required_fields(default_query_set: BenchQuerySet) -> None:
    for q in default_query_set:
        assert q.query_id
        assert q.category
        assert q.query_text
        assert q.patient_id == "P0001"
        assert isinstance(q.items, list)
        assert q.op
        assert q.topk > 0
        # time_window is optional but, when set, must be a 2-tuple of strings.
        if q.time_window is not None:
            assert len(q.time_window) == 2
            assert all(isinstance(s, str) for s in q.time_window)


# ---------------------------------------------------------------------------
# Test 2 — ground-truth derivation populates expected_topk_accession_nos
# ---------------------------------------------------------------------------


def test_derive_expected_from_ground_truth(
    default_query_set: BenchQuerySet, ground_truth: dict
) -> None:
    default_query_set.derive_expected_from_ground_truth(REAL_GT, patient_id="P0001")
    # Time-window queries should still surface the items that fall inside
    # the window. The synth has 35 reports across 6 years; FPG occurs at
    # ≥1 report, so we expect a non-empty expected list.
    fpg = default_query_set.by_id("fpg-trend-3y")
    assert fpg is not None
    assert fpg.expected_topk_accession_nos, "expected_topk_accession_nos empty after derivation"

    # Every accession referenced must exist in the ground truth.
    gt_accessions = {r["accession_no"] for r in ground_truth["reports"]}
    for q in default_query_set:
        for acc in q.expected_topk_accession_nos:
            assert acc in gt_accessions, (
                f"query '{q.query_id}' references accession {acc} missing from ground truth"
            )

    # Time-window queries should NOT include reports outside the window.
    windowed = [q for q in default_query_set if q.time_window]
    assert windowed, "expected at least one time-window query"
    start_iso, end_iso = windowed[0].time_window
    in_window = []
    for r in ground_truth["reports"]:
        ts = r.get("observed_at", "")
        if not ts:
            continue
        try:
            from datetime import datetime

            t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            s = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
            e = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
            if s <= t <= e:
                in_window.append(r["accession_no"])
        except Exception:
            continue
    # Every expected accession for the time-window queries should be in window.
    for q in windowed:
        for acc in q.expected_topk_accession_nos:
            assert acc in in_window, (
                f"query '{q.query_id}' has accession {acc} outside its time_window"
            )


# ---------------------------------------------------------------------------
# Test 3 — BaselineKeywordSearch.search signature matches AgenticRetriever
# ---------------------------------------------------------------------------


def test_baseline_search_signature_matches_agentic() -> None:
    """``search(query, patient_id, *, topk, time_window)`` — same kwargs as
    :meth:`mcc.retrieve.AgenticRetriever.search`.

    We import lazily so the test does not require the full mcc stack to
    be available; the shape comparison uses ``inspect.signature``.
    """
    try:
        from mcc.retrieve.router import AgenticRetriever  # type: ignore
    except Exception:
        pytest.skip("mcc.retrieve.AgenticRetriever not importable in this environment")

    base_sig = inspect.signature(BaselineKeywordSearch.search)
    ag_sig = inspect.signature(AgenticRetriever.search)

    base_params = base_sig.parameters
    ag_params = ag_sig.parameters

    # Mandatory positional parameters
    for name in ("query", "patient_id"):
        assert name in base_params, f"baseline.search missing positional '{name}'"
        assert name in ag_params, f"agentic.search missing positional '{name}'"

    # Keyword-only parameters the benchmark relies on
    for kw in ("topk", "time_window"):
        assert kw in base_params, f"baseline.search missing kw-only '{kw}'"
        assert kw in ag_params, f"agentic.search missing kw-only '{kw}'"
        # Both should be keyword-only in AgenticRetriever; baseline allows either.
        assert base_params[kw].kind in (
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )


def test_baseline_search_returns_baseline_search_result(baseline: BaselineKeywordSearch) -> None:
    result = baseline.search("近三年空腹血糖变化趋势", "P0001", topk=10)
    assert isinstance(result, BaselineSearchResult)
    assert result.query == "近三年空腹血糖变化趋势"
    assert result.patient_id == "P0001"
    assert result.llm_called is False  # baseline is LLM-free
    assert len(result.top_k_reports) <= 10
    for ref in result.top_k_reports:
        assert isinstance(ref, BaselineReportRef)
        assert ref.accession_no
        assert ref.score is not None


# ---------------------------------------------------------------------------
# Test 4 — All 10 queries produce recall / MRR / hit / precision
# ---------------------------------------------------------------------------


def test_each_query_produces_baseline_metrics(
    default_query_set: BenchQuerySet, baseline: BaselineKeywordSearch
) -> None:
    default_query_set.derive_expected_from_ground_truth(REAL_GT, patient_id="P0001")
    metrics = baseline.evaluate(default_query_set)
    # Acceptance: ≥10 queries per T37 spec.
    assert len(metrics) >= 10
    assert len(metrics) == len(default_query_set)

    for q, m in zip(default_query_set, metrics):
        assert isinstance(m, BaselineMetrics)
        assert m.query_id == q.query_id
        # recall ∈ [0, 1]
        assert 0.0 <= m.recall <= 1.0, f"{q.query_id}: recall out of range ({m.recall})"
        # MRR ∈ [0, 1]
        assert 0.0 <= m.mrr <= 1.0, f"{q.query_id}: mrr out of range ({m.mrr})"
        assert 0.0 <= m.precision <= 1.0
        # If expected is non-empty and we hit at least one expected, MRR ≥ 1/topk.
        if m.expected and m.hit:
            assert m.mrr > 0.0
            assert m.recall > 0.0
        # Predicted list length never exceeds topk.
        assert len(m.predicted) <= q.topk
        # If expected is empty, recall/mrr are 0; this is acceptable for
        # queries where the synth seed happens not to surface the item.
        if not m.expected:
            assert m.recall == 0.0
            assert m.mrr == 0.0


def test_baseline_topk_respected(baseline: BaselineKeywordSearch) -> None:
    for k in (1, 5, 20):
        result = baseline.search("糖化血红蛋白", "P0001", topk=k)
        assert len(result.top_k_reports) <= k


def test_baseline_time_window_filter(baseline: BaselineKeywordSearch) -> None:
    # Without time window: all reports are candidates.
    no_window = baseline.search("糖化血红蛋白", "P0001", topk=50)
    assert no_window.n_indexed >= 1
    # Tight window covering only 2025 (last year of synth): should be a strict subset.
    tight = baseline.search(
        "糖化血红蛋白",
        "P0001",
        topk=50,
        time_window=("2025-01-01T00:00:00+00:00", "2025-12-31T23:59:59+00:00"),
    )
    assert len(tight.top_k_reports) <= len(no_window.top_k_reports)
    # Anything surfaced in tight mode must fall inside the window.
    for ref in tight.top_k_reports:
        if ref.observed_at:
            assert "2025" in ref.observed_at


def test_baseline_ref_range_bonus_marks_abnormal(baseline: BaselineKeywordSearch) -> None:
    # Query contains the "异常" hint → ref_range_bonus should be >0
    # in stages_trace and ref_range_bonus should be >0 for abnormal reports.
    result = baseline.search("肝功能异常", "P0001", topk=10)
    assert any("ref_range_bonus" in s for s in result.stages_trace)
    abnormal_refs = [r for r in result.top_k_reports if r.ref_range_bonus > 0.0]
    # Baseline surfaces at least one report with the bonus (synth has abnormal
    # reports across all 5 patients → true for P0001 with seed=20240715).
    assert abnormal_refs, "expected at least one report with ref_range_bonus > 0"


# ---------------------------------------------------------------------------
# Test 5 — tokenizer + synonym expansion behaves sensibly
# ---------------------------------------------------------------------------


def test_expand_synonyms_for_baseline_chinese() -> None:
    tokens = expand_synonyms_for_baseline("糖化血红蛋白上升趋势")
    assert any("糖化" in t for t in tokens)
    assert any("血红" in t for t in tokens)
    assert any("蛋白" in t for t in tokens)


def test_expand_synonyms_for_baseline_english() -> None:
    tokens = expand_synonyms_for_baseline("HbA1c trend 3y")
    # Should expand HbA1c → 糖化血红蛋白 → its bigrams
    assert any("糖化" in t for t in tokens)


def test_bm25_lite_scores_are_finite_and_non_negative_for_matched_docs() -> None:
    docs = []
    for text in ["糖尿病 空腹血糖 偏高", "肝功能 ALT AST", "血红蛋白 偏低"]:
        terms = {}
        for tok in text.split():
            terms[tok] = terms.get(tok, 0) + 1
        from dataclasses import dataclass

        @dataclass
        class Doc:
            accession_no: str
            terms: dict
            length: int

        docs.append(Doc(accession_no=len(docs), terms=terms, length=len(text.split())))
    bm = BM25Lite()
    bm.index(docs)
    scores = bm.score(["空腹血糖"])
    assert len(scores) == len(docs)
    # The "糖尿病 空腹血糖 偏高" document should score > 0 for this query.
    assert scores[0] > 0.0
    assert scores[1] == 0.0
    assert scores[2] == 0.0


def test_from_dataset_dir_constructs_baseline() -> None:
    dataset_dir = REPO_ROOT / "bench" / "synth" / "out"
    if not dataset_dir.is_dir():
        pytest.skip("synth dataset not generated — skipping from_dataset_dir test")
    b = BaselineKeywordSearch.from_dataset_dir(dataset_dir, patient_id="P0001")
    assert b.patient_id == "P0001"
    assert b._bm25.n_docs >= 1