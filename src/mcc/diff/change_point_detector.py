"""Statistical Change-Point Detector (T21).

Detects the moment a single-item time series statistically "shifts" - a
common clinical narrative ("HbA1c 在 2024-Q3 突然爬升", "FPG 自
2023-04 起持续走高"). The detector is independent of the LLM channel
(T10) and the rule channel's DiffPoint stream (T9); it operates directly
on a (value, time) series.

Three methods are implemented, each as a pure function:

1.  ``detect_pelt`` - simplified PELT (rbf cost + greedy segmentation).
    Good at finding a *small* number of mean-level shifts in long
    stationary series. Deterministic given inputs.
2.  ``detect_bocpd`` - simplified Bayesian Online Change-Point
    Detection (Adams & MacKay 2007) with hazard=200. Good at online
    detection; emits run-length mass peaks.
3.  ``detect_zscore`` - rolling Z-score. The fallback that always
    runs; cheap, robust to outliers in a small window.

The public :class:`ChangePointDetector` runs all three and merges
results by index (a change point is emitted if at least one method
agrees), and emits an :class:`~mcc.diff.models.ChangePoint` with
``method=ENSEMBLE`` when 2+ methods agree (higher confidence).

Public surface
--------------

* :class:`ChangePointDetector` - orchestrator.
* :func:`detect_change_points` - module-level shortcut.
* :func:`detect_pelt` / :func:`detect_bocpd` / :func:`detect_zscore`
  - method-level shortcuts for tests and ad-hoc benchmark use.
* :class:`ChangePointDetectorConfig` - tuning knobs.

Failure modes
-------------

The detector *never* raises on data problems. Empty series, all-NaN,
or insufficient samples (< ``min_samples``) return an empty list
(``[]``). The caller (pipeline / API / LLM prompt) is responsible for
gracefully handling 'no change points found'.

Determinism & stability
-----------------------

* Inputs are sorted by ``times`` ascending; ties broken by index.
* Method outputs are deterministic given the same series.
* ``change_point_id`` is a deterministic string; identical inputs
  always produce the same id (required for citation graph T22 /
  audit re-id T11).
* The detector is a pure function - no I/O, no LLM call, no clock.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from mcc.diff.models import ChangePoint, ChangePointMethod

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChangePointDetectorConfig:
    """Tuning knobs for :class:`ChangePointDetector`.

    Defaults are calibrated for clinical lab series (10-30 samples
    across a few years), where the typical question is "did this
    series *start* shifting at sample N?".
    """

    min_samples: int = 5
    """Minimum series length; below this we return []. Hard floor."""

    pelt_penalty: float = 4.0
    """PELT penalty per change point (BIC-style). Larger -> fewer CPs."""

    bocpd_hazard: float = 200.0
    """BOCPD hazard rate (1 / expected_run_length). 200 -> ~1 CP / 200 obs."""

    bocpd_threshold: float = 0.5
    """BOCPD posterior run-length mass above which we emit a CP."""

    zscore_window: int = 5
    """Z-score rolling window size (samples)."""

    zscore_threshold: float = 2.5
    """Z-score magnitude above which we emit a CP."""

    min_separation: int = 3
    """Minimum index gap between two consecutive change points."""

    ensemble_min_methods: int = 2
    """How many methods must agree for an ENSEMBLE label."""


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _sort_series(
    values: Sequence[Optional[float]],
    times: Sequence[datetime],
) -> Tuple[List[Tuple[int, float, datetime]], List[int]]:
    """Drop None values; sort by time ascending (ties: original index).

    Returns ``(clean_rows, kept_indices)`` so callers can preserve
    provenance mapping back to the original series.
    """
    rows: List[Tuple[int, Optional[float], datetime]] = list(
        zip(range(len(values)), values, times)
    )
    rows = [r for r in rows if r[1] is not None]
    rows.sort(key=lambda r: (r[2], r[0]))
    kept = [int(r[0]) for r in rows]
    return [(int(r[0]), float(r[1]), r[2]) for r in rows], kept


def _mean(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    return sum(xs) / len(xs)


def _std(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(var)


def _round6(x: float) -> float:
    return round(float(x), 6)


def _direction(prev: float, curr: float, eps: float = 1e-9) -> str:
    if abs(curr - prev) < eps:
        return "FLAT"
    return "UP" if curr > prev else "DOWN"


def _make_change_point_id(
    item_name: str,
    at_time: datetime,
    method: ChangePointMethod,
    magnitude: float,
) -> str:
    """Deterministic id; format cp:<item>:<iso>:<method>:<mag_rounded>."""
    iso = at_time.replace(microsecond=0).isoformat()
    return f"cp:{item_name}:{iso}:{method.value}:{round(abs(magnitude), 4)}"


def _diff_point_fingerprint(
    item_name: str, prev_report_id: Optional[str], curr_report_id: Optional[str]
) -> str:
    """Stable DiffPoint fingerprint (matches T20 pattern)."""
    return (
        f"dp:{item_name}:{prev_report_id or '_'}:{curr_report_id or '_'}"
    )


# ---------------------------------------------------------------------------
# PELT (simplified)
# ---------------------------------------------------------------------------


def detect_pelt(
    values: Sequence[float],
    times: Sequence[datetime],
    *,
    penalty: float = 4.0,
) -> List[int]:
    """Simplified PELT: piecewise-constant segmentation with rbf cost.

    Implementation note
    -------------------

    True PELT uses a pruned dynamic-programming recursion with an
    RBF cost. We use a deliberately simpler *greedy* approximation:

    1.  Compute the global mean & total cost.
    2.  Walk left-to-right; at each candidate split point, compare
        "split into two segments" cost vs "keep as one segment" cost.
    3.  Split when the cost reduction exceeds ``penalty``.
    4.  Recurse on each new segment until no further beneficial split.

    This trades optimality for transparency: every emitted change
    point has a clear cost-reduction story that auditors can review.
    The output is the *list of segment-end indices*; the change point
    at index ``i`` is interpreted as "values[i] is the first sample
    of the new segment".

    Empty / trivial inputs return ``[]``. Returns sorted unique
    indices in ascending order.
    """
    if len(values) < 2:
        return []

    n = len(values)
    total_cost = _rbf_cost(values)
    mean_all = _mean(values)

    splits: List[int] = []

    def _segment_cost(start: int, end: int) -> float:
        return _rbf_cost(values[start:end])

    def _greedy(start: int, end: int) -> None:
        seg = values[start:end]
        if len(seg) < 4:
            return
        cost_one = _segment_cost(start, end)
        # Try every internal split point.
        best_gain = -math.inf
        best_k = -1
        for k in range(start + 2, end - 1):
            c_left = _segment_cost(start, k)
            c_right = _segment_cost(k, end)
            gain = cost_one - (c_left + c_right) - penalty
            if gain > best_gain:
                best_gain = gain
                best_k = k
        if best_k > 0 and best_gain > 0:
            splits.append(best_k)
            _greedy(start, best_k)
            _greedy(best_k, end)

    _greedy(0, n)
    splits = sorted(set(splits))
    return splits


def _rbf_cost(segment: Sequence[float]) -> float:
    """Sum of squared deviations from segment mean.

    Using L2 deviation (instead of a true RBF kernel) keeps the cost
    additive so the greedy segmentation produces a well-defined
    piecewise-constant fit.
    """
    if not segment:
        return 0.0
    m = _mean(segment)
    return sum((x - m) ** 2 for x in segment)


# ---------------------------------------------------------------------------
# BOCPD (simplified)
# ---------------------------------------------------------------------------


def detect_bocpd(
    values: Sequence[float],
    *,
    hazard: float = 200.0,
    threshold: float = 0.5,
) -> List[int]:
    """Simplified Bayesian Online Change-Point Detection.

    Implementation note
    -------------------

    True BOCPD (Adams & MacKay 2007) maintains a posterior over
    run-lengths ``r_t`` for each step. We use a deliberately simpler
    variant:

    1.  Maintain a fixed-length ``run_length`` distribution (truncated
        at ``max_run`` = 5 * hazard).
    2.  Predictive distribution per step: Gaussian with mean =
        previous mean-of-active-segments and variance from a running
        estimate. (We precompute mean/variance from a sliding window
        instead of the full conjugate update for clarity.)
    3.  At each step compute the *run-length mass at r=0* - the
        posterior probability that the current sample is the start
        of a new run.
    4.  Emit a change point when that probability crosses
        ``threshold``.

    Empty / trivial inputs return ``[]``. Returned indices are sorted.
    """
    n = len(values)
    if n < 3:
        return []
    max_run = max(5, int(5 * hazard))

    # Running mean / variance over the *current run* - we approximate
    # the predictive likelihood via a windowed Gaussian (mean + std
    # over the last ``min(hazard//4, 20)`` samples).
    win = max(3, min(20, int(hazard // 4)))
    change_points: List[int] = []

    # Precompute rolling stats.
    roll_means: List[float] = []
    roll_stds: List[float] = []
    for i in range(n):
        lo = max(0, i - win + 1)
        window = values[lo:i + 1]
        roll_means.append(_mean(window))
        roll_stds.append(max(_std(window), 1e-6))

    # Run-length log-probabilities (truncated to max_run).
    # log_P[r] = log P(run length == r at step t-1).
    log_run = [float("-inf")] * max_run
    log_run[0] = 0.0  # run length 0 at step 0

    for t in range(1, n):
        # Growth term: each existing run length extends by 1 step.
        new_log = [float("-inf")] * max_run
        for r in range(1, max_run):
            new_log[r] = log_run[r - 1] + math.log(1.0 - 1.0 / hazard)
        # New run term: a change point occurred *just before* step t.
        cp_log = math.log(1.0 / hazard)
        # Predicted mean / std for "current run".
        pred_mean = roll_means[t - 1]
        pred_std = roll_stds[t - 1]
        # Likelihood of the new sample under the current run's
        # predictive distribution.
        x = values[t]
        z = (x - pred_mean) / pred_std
        ll = -0.5 * z * z - math.log(pred_std) - 0.5 * math.log(2 * math.pi)
        # Apply likelihood.
        for r in range(max_run):
            if new_log[r] != float("-inf"):
                new_log[r] += ll
        # Add change-point probability mass at r=0.
        new_log[0] = cp_log + ll
        # Normalize.
        m = max(new_log)
        if m == float("-inf"):
            log_run = new_log
            continue
        shifted = [v - m for v in new_log]
        # Stabilised softmax-ish normalization.
        log_total = m + math.log(sum(math.exp(v) for v in shifted) + 1e-30)
        log_run = [v - log_total for v in new_log]
        # Posterior probability that r=0 at step t (new run).
        p0 = math.exp(log_run[0])
        if p0 >= threshold:
            change_points.append(t)

    # Apply a minimum separation between consecutive change points
    # so the BOCPD doesn't chatter around the same boundary.
    merged: List[int] = []
    for cp in change_points:
        if not merged or cp - merged[-1] >= 3:
            merged.append(cp)
    return merged


# ---------------------------------------------------------------------------
# Z-score (sliding)
# ---------------------------------------------------------------------------


def detect_zscore(
    values: Sequence[float],
    *,
    window: int = 5,
    threshold: float = 2.5,
) -> List[int]:
    """Rolling Z-score change-point detector.

    At each sample we compare it against the mean of the preceding
    ``window`` samples. A sample whose z-score exceeds
    ``threshold`` (in absolute value) is flagged as a change point.
    The first ``window`` samples have no z-score (insufficient
    history) and are never flagged.

    Empty / trivial inputs return ``[]``. Returned indices are sorted
    ascending.
    """
    n = len(values)
    if n < window + 1:
        return []
    out: List[int] = []
    for i in range(window, n):
        prev = values[i - window:i]
        m = _mean(prev)
        s = _std(prev)
        if s < 1e-9:
            continue
        z = (values[i] - m) / s
        if abs(z) >= threshold:
            out.append(i)
    # Apply a minimum separation so consecutive z-spikes don't
    # double-fire.
    merged: List[int] = []
    for i in out:
        if not merged or i - merged[-1] >= 2:
            merged.append(i)
    return merged


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class ChangePointDetector:
    """Run all three methods; merge by index; emit ChangePoint records."""

    def __init__(self, config: Optional[ChangePointDetectorConfig] = None) -> None:
        self.config = config or ChangePointDetectorConfig()

    def detect(
        self,
        values: Sequence[Optional[float]],
        times: Sequence[datetime],
        *,
        item_name: str,
        item_code: Optional[str] = None,
        evidence_report_ids: Optional[Sequence[Optional[str]]] = None,
        diff_point_records: Optional[Sequence] = None,
    ) -> List[ChangePoint]:
        """Run the full change-point pipeline for one item series.

        Parameters
        ----------
        values : sequence of float | None
            Numeric series; ``None`` entries are dropped.
        times : sequence of datetime
            Same length as ``values``. Must be tz-aware (UTC preferred).
        item_name : str
            Human-readable item name (e.g. "空腹血糖").
        item_code : str, optional
            Coded identifier (LOINC / local code).
        evidence_report_ids : sequence of str | None, optional
            Per-sample accession_no, aligned to ``values``. The
            emitted ChangePoint.evidence_report_id points to the
            post-shift sample.
        diff_point_records : sequence, optional
            List of (dp_fingerprint, prev_report_id, curr_report_id,
            observed_at) tuples aligned to ``values`` so we can attach
            supporting diff-point ids. ``None`` is allowed.
        """
        if not values or not times or len(values) != len(times):
            return []
        if item_name is None or not str(item_name).strip():
            return []

        clean_rows, kept_indices = _sort_series(values, times)
        if len(clean_rows) < self.config.min_samples:
            return []

        clean_values = [r[1] for r in clean_rows]
        clean_times = [r[2] for r in clean_rows]
        clean_orig_idx = [r[0] for r in clean_rows]

        pelt_idx = detect_pelt(
            clean_values,
            clean_times,
            penalty=self.config.pelt_penalty,
        )
        bocpd_idx = detect_bocpd(
            clean_values,
            hazard=self.config.bocpd_hazard,
            threshold=self.config.bocpd_threshold,
        )
        zscore_idx = detect_zscore(
            clean_values,
            window=self.config.zscore_window,
            threshold=self.config.zscore_threshold,
        )

        # Per-index attribution: which method(s) flagged this index?
        attribution: Dict[int, List[ChangePointMethod]] = {}
        for i in pelt_idx:
            attribution.setdefault(i, []).append(ChangePointMethod.PELT)
        for i in bocpd_idx:
            attribution.setdefault(i, []).append(ChangePointMethod.BOCPD)
        for i in zscore_idx:
            attribution.setdefault(i, []).append(ChangePointMethod.ZSCORE)

        # Apply min separation across the *merged* set.
        merged = sorted(attribution.keys())
        merged = _apply_min_separation(merged, self.config.min_separation)

        # Build evidence lookups.
        ev_report_ids = (
            list(evidence_report_ids) if evidence_report_ids is not None else None
        )
        dp_records = list(diff_point_records) if diff_point_records is not None else []

        out: List[ChangePoint] = []
        for i in merged:
            methods = attribution[i]
            prev_idx = max(i - 1, 0)
            prev_value = clean_values[prev_idx]
            curr_value = clean_values[i]
            magnitude = _round6(curr_value - prev_value)
            direction = _direction(prev_value, curr_value)
            at_time = clean_times[i]

            # Method label: ENSEMBLE when >= ensemble_min_methods agree.
            if len(methods) >= self.config.ensemble_min_methods:
                method = ChangePointMethod.ENSEMBLE
            elif methods:
                method = methods[0]
            else:
                continue

            # Z-score at index i (against the preceding window).
            win = self.config.zscore_window
            if i >= win:
                prev_window = clean_values[i - win:i]
                m = _mean(prev_window)
                s = _std(prev_window)
                z_score = (curr_value - m) / s if s > 1e-9 else None
            else:
                z_score = None

            # Evidence report id: post-shift sample's accession_no.
            evidence_report_id = None
            if ev_report_ids is not None:
                orig_idx = clean_orig_idx[i]
                if 0 <= orig_idx < len(ev_report_ids):
                    evidence_report_id = ev_report_ids[orig_idx]

            # Supporting diff-point ids: those whose curr_observed_at
            # matches at_time.
            supporting_dp_ids: List[str] = []
            for rec in dp_records:
                if not rec:
                    continue
                # Accept either tuple or 4-tuple shapes.
                if len(rec) >= 4:
                    fp, _prev_rid, _curr_rid, observed_at = rec[:4]
                    if observed_at == at_time and fp not in supporting_dp_ids:
                        supporting_dp_ids.append(fp)

            score = _score_for_methods(methods, magnitude, z_score)

            cp = ChangePoint(
                change_point_id=_make_change_point_id(
                    item_name, at_time, method, magnitude
                ),
                item_name=item_name,
                item_code=item_code,
                at_time=at_time,
                method=method,
                prev_value=prev_value,
                curr_value=curr_value,
                magnitude=abs(magnitude),
                direction=direction,
                score=score,
                z_score=z_score,
                window_size=win,
                notes=_notes_for_methods(methods),
                evidence_report_id=evidence_report_id,
                supporting_diff_point_ids=supporting_dp_ids,
            )
            out.append(cp)

        return out


def _apply_min_separation(indices: Sequence[int], min_sep: int) -> List[int]:
    """Merge indices that are closer than ``min_sep`` (keep the first)."""
    if min_sep <= 0 or not indices:
        return list(indices)
    out: List[int] = []
    for i in indices:
        if not out or i - out[-1] >= min_sep:
            out.append(i)
    return out


def _score_for_methods(
    methods: List[ChangePointMethod],
    magnitude: float,
    z_score: Optional[float],
) -> float:
    """Combine method agreement + magnitude into a 0..10 confidence score."""
    base = min(10.0, len(methods) * 3.0)  # 1->3, 2->6, 3->9
    # Magnitude bonus (capped): log-scaled so a delta of 1.0 contributes
    # ~2, a delta of 10.0 contributes ~4.
    mag_bonus = min(2.0, math.log1p(abs(magnitude)))
    # Z-score bonus (capped).
    z_bonus = 0.0
    if z_score is not None:
        z_bonus = min(2.0, abs(z_score) - 1.5)
        if z_bonus < 0:
            z_bonus = 0.0
    return round(base + mag_bonus + z_bonus, 3)


def _notes_for_methods(methods: List[ChangePointMethod]) -> List[str]:
    notes: List[str] = []
    if ChangePointMethod.PELT in methods:
        notes.append("PELT: piecewise-constant segmentation split")
    if ChangePointMethod.BOCPD in methods:
        notes.append("BOCPD: posterior P(r=0) crossed threshold")
    if ChangePointMethod.ZSCORE in methods:
        notes.append("Z-score: rolling-window shift detected")
    if len(methods) >= 2:
        notes.append(f"{len(methods)} methods agree (higher confidence)")
    return notes


# ---------------------------------------------------------------------------
# Module-level shortcut
# ---------------------------------------------------------------------------


def detect_change_points(
    values: Sequence[Optional[float]],
    times: Sequence[datetime],
    *,
    item_name: str,
    item_code: Optional[str] = None,
    evidence_report_ids: Optional[Sequence[Optional[str]]] = None,
    diff_point_records: Optional[Sequence] = None,
    config: Optional[ChangePointDetectorConfig] = None,
) -> List[ChangePoint]:
    """Convenience wrapper around :class:`ChangePointDetector`."""
    detector = ChangePointDetector(config=config)
    return detector.detect(
        values=values,
        times=times,
        item_name=item_name,
        item_code=item_code,
        evidence_report_ids=evidence_report_ids,
        diff_point_records=diff_point_records,
    )


__all__ = [
    "ChangePointDetector",
    "ChangePointDetectorConfig",
    "detect_bocpd",
    "detect_change_points",
    "detect_pelt",
    "detect_zscore",
]