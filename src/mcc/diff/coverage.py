"""Diff coverage scorer (T26) — precision / recall / F1 / coverage / per-item breakdown.

This module turns the DiffPointDetector's output into a *measurable* score
against an expected ground-truth list, so the M6 benchmark runner (T38) and
Phase 6 evaluation can report concrete numbers instead of vibes.

Why this is its own module
--------------------------

The rule channel (T9) is deterministic: same input → same output. The M6
synthetic generator (T36) bakes ``expected_diff_points`` into each batch,
including intentional false-positive traps and intentional miss cases. The
only honest way to know whether T9 is "good enough" is to compare what it
emits against what the generator said should be emitted. ``coverage.py`` is
that comparison layer.

Matching algorithm
------------------

A *predicted* :class:`~mcc.diff.models.DiffPoint` matches an *expected*
:class:`~mcc.diff.models.DiffPoint` if they share the same
``(item_name, prev_report_id, curr_report_id)`` tuple. We deliberately do
NOT match by floating-point value / delta magnitude — the goal is to
measure *whether the detector noticed the right pair of reports*, not
whether its arithmetic agrees (the arithmetic has its own unit tests).

If a predicted DiffPoint is missing ``prev_report_id`` or ``curr_report_id``
it is matched against an expected point with ``accession_no in (None, '_')``
on the corresponding side; this keeps scoring usable when the detector
emits placeholder evidence.

Counts
------

* ``true_positive`` (TP) – predicted points that match an expected point.
* ``false_positive`` (FP) – predicted points that do not match any expected point.
* ``false_negative`` (FN) – expected points that no predicted point matches.
* ``precision`` = TP / (TP + FP); 0.0 when TP + FP = 0.
* ``recall``    = TP / (TP + FN); 0.0 when TP + FN = 0.
* ``f1``        = harmonic mean of precision and recall; 0.0 when both are 0.
* ``coverage``  = TP / total_expected; 0.0 when expected is empty.

Per-item breakdown groups these counts by ``item_name`` so a benchmark
report can surface "the detector is good for FPG / HbA1c but weak for
TBil". The shape is stable so downstream JSON / Markdown rendering can
consume it without re-deriving.

Single-point traceability
-------------------------

The score also reports ``single_point_traceability`` — the fraction of
predicted DiffPoints whose ``evidence.prev_report_id`` AND
``evidence.curr_report_id`` are both non-None AND both match an observed
``accession_no`` in the supplied report list. This is the audit-side
counterpart of recall: a high recall with low traceability means the
detector found the right items but reviewers cannot click back to the
paragraphs (which the audit team needs for 飞检 evidence packs).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field

from mcc.diff.models import DiffPoint
from mcc.ingest.schema import Report


# ---------------------------------------------------------------------------
# Public data shapes
# ---------------------------------------------------------------------------


class PerItemBreakdown(BaseModel):
    """Precision / recall / F1 for a single ``item_name``."""

    model_config = ConfigDict(extra="forbid")

    item_name: str = Field(..., min_length=1)
    true_positive: int = Field(..., ge=0)
    false_positive: int = Field(..., ge=0)
    false_negative: int = Field(..., ge=0)
    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    f1: float = Field(..., ge=0.0, le=1.0)


class DiffCoverageScore(BaseModel):
    """End-to-end scoring output. Stable shape for JSON / Markdown rendering."""

    model_config = ConfigDict(extra="forbid")

    total_predicted: int = Field(..., ge=0)
    total_expected: int = Field(..., ge=0)
    true_positive: int = Field(..., ge=0)
    false_positive: int = Field(..., ge=0)
    false_negative: int = Field(..., ge=0)

    precision: float = Field(..., ge=0.0, le=1.0)
    recall: float = Field(..., ge=0.0, le=1.0)
    f1: float = Field(..., ge=0.0, le=1.0)
    coverage: float = Field(..., ge=0.0, le=1.0)

    per_item_breakdown: List[PerItemBreakdown] = Field(default_factory=list)

    single_point_traceability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of predicted DiffPoints whose prev_report_id and "
            "curr_report_id are both non-None AND both resolve to an "
            "observed accession_no in the supplied report list."
        ),
    )
    traceable_predicted: int = Field(
        ..., ge=0,
        description="Count of predicted DiffPoints considered traceable.",
    )

    notes: List[str] = Field(
        default_factory=list,
        description="Soft notes (e.g. 'empty expected list', 'unknown item only').",
    )

    def to_audit_safe_dict(self) -> dict:
        """JSON-safe serialization (None preserved)."""
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------


MatchKey = Tuple[str, Optional[str], Optional[str]]


def _match_key(dp: DiffPoint) -> MatchKey:
    """Return the (item_name, prev_report_id, curr_report_id) tuple used for matching.

    Missing accession numbers are normalised to ``None`` (not the string
    ``"None"``) so two predicted points with absent evidence still match
    against an expected point that also has absent evidence.
    """
    return (
        dp.item_name,
        dp.evidence.prev_report_id,
        dp.evidence.curr_report_id,
    )


def _stable_match_key(dp: DiffPoint) -> str:
    """Stable string form for set / dict keys + tests."""
    item, prev, curr = _match_key(dp)
    return f"{item}|{prev or '_'}|{curr or '_'}"


def _build_match_index(points: Iterable[DiffPoint]) -> Dict[str, List[DiffPoint]]:
    """Group points by match key so we can resolve a prediction against
    the *list* of expected points with the same key (in case multiple
    expected points collide on the same evidence tuple — e.g. two
    abnormal flags with different axes for the same report pair).
    """
    out: Dict[str, List[DiffPoint]] = {}
    for dp in points:
        key = _stable_match_key(dp)
        out.setdefault(key, []).append(dp)
    return out


# ---------------------------------------------------------------------------
# Per-item roll-up
# ---------------------------------------------------------------------------


def _safe_f1(precision: float, recall: float) -> float:
    if precision <= 0.0 or recall <= 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _per_item_breakdown(
    predicted: Sequence[DiffPoint],
    expected: Sequence[DiffPoint],
) -> List[PerItemBreakdown]:
    """Compute precision/recall/F1 grouped by item_name.

    Only items that appear on either side are reported. Items that appear
    only on the predicted side are recorded with ``false_negative = 0``;
    items that appear only on the expected side are recorded with
    ``false_positive = 0``. This keeps the breakdown dense and useful for
    "which item is the detector blind to" diagnostics.
    """
    pred_groups: Dict[str, List[DiffPoint]] = {}
    exp_groups: Dict[str, List[DiffPoint]] = {}
    for dp in predicted:
        pred_groups.setdefault(dp.item_name, []).append(dp)
    for dp in expected:
        exp_groups.setdefault(dp.item_name, []).append(dp)

    all_items = sorted(set(pred_groups) | set(exp_groups))
    out: List[PerItemBreakdown] = []
    for item_name in all_items:
        pred_keys = {_stable_match_key(dp) for dp in pred_groups.get(item_name, [])}
        exp_keys = {_stable_match_key(dp) for dp in exp_groups.get(item_name, [])}
        tp = len(pred_keys & exp_keys)
        fp = len(pred_keys - exp_keys)
        fn = len(exp_keys - pred_keys)
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        out.append(
            PerItemBreakdown(
                item_name=item_name,
                true_positive=tp,
                false_positive=fp,
                false_negative=fn,
                precision=precision,
                recall=recall,
                f1=_safe_f1(precision, recall),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Traceability metric
# ---------------------------------------------------------------------------


def _traceable_predicted(
    predicted: Sequence[DiffPoint],
    *,
    reports: Optional[Sequence[Report]] = None,
) -> Tuple[int, float]:
    """Count predicted DiffPoints whose prev+curr evidence resolves to a real
    accession_no (either present in ``reports`` if given, or just non-None).

    Returns ``(count, fraction)``. When ``predicted`` is empty, fraction is
    defined as 1.0 (the vacuous truth — every prediction was traceable
    because there were none).
    """
    if not predicted:
        return 0, 1.0
    observed_accessions = {r.accession_no for r in (reports or []) if r.accession_no}

    def _is_traceable(dp: DiffPoint) -> bool:
        prev = dp.evidence.prev_report_id
        curr = dp.evidence.curr_report_id
        if prev is None or curr is None:
            return False
        if not observed_accessions:
            # No report list supplied → treat non-None as traceable.
            return True
        return prev in observed_accessions and curr in observed_accessions

    count = sum(1 for dp in predicted if _is_traceable(dp))
    return count, count / len(predicted)


# ---------------------------------------------------------------------------
# Main scorer
# ---------------------------------------------------------------------------


class DiffCoverageScorer:
    """Compute precision / recall / F1 / coverage / per-item breakdown.

    Construction is cheap; the instance is stateless and safe to share
    across FastAPI workers / threads.

    Example
    -------

    >>> from mcc.diff.coverage import DiffCoverageScorer
    >>> scorer = DiffCoverageScorer()
    >>> score = scorer.score(predicted=predicted_dps, expected=expected_dps)
    >>> print(score.f1, score.coverage, score.single_point_traceability)
    """

    def score(
        self,
        *,
        predicted: Sequence[DiffPoint],
        expected: Sequence[DiffPoint],
        reports: Optional[Sequence[Report]] = None,
    ) -> DiffCoverageScore:
        """Compute the full coverage score.

        Parameters
        ----------
        predicted:
            DiffPoints emitted by :func:`mcc.diff.diff_engine.detect_all`
            (or any compatible source).
        expected:
            DiffPoints embedded by the synthetic generator (T36) or hand-
            crafted by reviewers. Each expected point is consumed at most
            once (a greedy first-match assignment) so duplicate expected
            points do not inflate TP.
        reports:
            Optional report list for the single-point traceability metric.
            When supplied, predicted evidence must resolve to an
            ``accession_no`` in this list to count as traceable.
        """
        notes: List[str] = []
        if not expected:
            notes.append("empty expected list; coverage undefined (set to 0.0)")

        pred_index = _build_match_index(predicted)
        exp_index = _build_match_index(expected)

        consumed_expected: set[str] = set()
        true_positive = 0
        for key, pred_group in pred_index.items():
            candidates = exp_index.get(key, [])
            for _ in pred_group:
                # Greedy: take the first not-yet-consumed expected point.
                picked = next(
                    (idx for idx, _ in enumerate(candidates) if (key, idx) not in consumed_expected),
                    None,
                )
                if picked is None:
                    break
                consumed_expected.add((key, picked))
                true_positive += 1

        # False positives = predicted points whose key never matched any
        # not-yet-consumed expected point.
        false_positive = sum(len(group) for group in pred_index.values()) - true_positive
        false_negative = len(expected) - true_positive

        precision = (true_positive / (true_positive + false_positive)) if (true_positive + false_positive) > 0 else 0.0
        recall = (true_positive / (true_positive + false_negative)) if (true_positive + false_negative) > 0 else 0.0
        f1 = _safe_f1(precision, recall)
        coverage = (true_positive / len(expected)) if expected else 0.0

        breakdown = _per_item_breakdown(predicted, expected)
        traceable, traceability = _traceable_predicted(predicted, reports=reports)

        if predicted and traceable == 0:
            notes.append("no predicted DiffPoint has traceable evidence (audit risk)")

        return DiffCoverageScore(
            total_predicted=len(predicted),
            total_expected=len(expected),
            true_positive=true_positive,
            false_positive=false_positive,
            false_negative=false_negative,
            precision=precision,
            recall=recall,
            f1=f1,
            coverage=coverage,
            per_item_breakdown=breakdown,
            single_point_traceability=traceability,
            traceable_predicted=traceable,
            notes=notes,
        )


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------


def score_coverage(
    predicted: Sequence[DiffPoint],
    expected: Sequence[DiffPoint],
    *,
    reports: Optional[Sequence[Report]] = None,
) -> DiffCoverageScore:
    """Functional shortcut for :class:`DiffCoverageScorer` — useful in tests."""
    return DiffCoverageScorer().score(predicted=predicted, expected=expected, reports=reports)


def expected_diff_points_from_reports(reports: Sequence[Report]) -> List[DiffPoint]:
    """Pull ``expected_diff_points`` off each Report's ``extra`` bag (if present).

    The M6 generator (T36) tags each report with an ``extra`` payload that
    may contain ``expected_diff_points`` — a list of ``DiffPoint``-shaped
    dicts. This helper folds those into a single flat list, silently
    dropping malformed entries. Returns an empty list when no report carries
    such a payload.

    The function is intentionally permissive (no exceptions) so a
    benchmark run on a batch that forgot to tag expected diff points can
    still complete with a coverage=0.0 verdict and a clear note.
    """
    out: List[DiffPoint] = []
    for r in reports:
        extra = getattr(r, "extra", None)
        if not extra:
            continue
        bag = extra.get("expected_diff_points") if isinstance(extra, dict) else None
        if not isinstance(bag, list):
            continue
        for entry in bag:
            if not isinstance(entry, dict):
                continue
            try:
                out.append(DiffPoint.model_validate(entry))
            except Exception:
                # Malformed expected entry: skip silently, surface in the
                # bench report via a separate 'invalid_expected_count' hook.
                continue
    return out


__all__ = [
    "DiffCoverageScore",
    "DiffCoverageScorer",
    "PerItemBreakdown",
    "expected_diff_points_from_reports",
    "score_coverage",
]