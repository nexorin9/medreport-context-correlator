"""Unified benchmark metrics (T26 / T28 / T38).

This module is the *single read-only entry point* the benchmark runner
(T38), the perf runner (T28), and the Phase 6 ``score.json`` producer
should use to assemble a per-run metric record. It is intentionally
stateless and pure — it never touches the filesystem, the network, or
the LLM client. It also never mutates its inputs.

What lives here
---------------

* :class:`UnifiedMetrics` — stable JSON shape combining latency, diff
  coverage, and single-point traceability, plus per-item breakdown and a
  ``metadata`` bag for free-form annotations. Downstream renderers
  (Markdown / JSON snapshots in ``bench/snapshots/``) consume this shape
  without re-deriving.
* :func:`compute_unified_metrics` — convenience builder that takes the
  outputs of :func:`mcc.diff.diff_engine.detect_all` + the M6 generator's
  ``expected_diff_points`` and returns a fully-populated
  :class:`UnifiedMetrics`. The benchmark runner pipes these in directly.

Why "unified"?
--------------

The M6 benchmark needs three orthogonal dimensions in one record:

1. **Recall / precision / F1 / coverage** — *correctness* of the rule
   channel.
2. **Latency** (p50 / p95 / p99 / max) — *speed*, used for the perf
   runner (T28) and the synthetic-data comparison vs. the keyword
   baseline (T37).
3. **Single-point traceability** — *auditability*, i.e. how many
   detected diff points can be clicked back to a real paragraph.

Keeping these together in one Pydantic model makes CI regression
detection (the ``bench/snapshots/baseline_report.json`` historical
anchor) trivial — one diff covers all three dimensions.

Per-run metadata
----------------

``metadata`` is a free-form ``dict[str, str|int|float|bool]`` that the
runner fills in with the run config (``scale``, ``seed``, ``scales``,
``commit_sha``, etc.) so the snapshot can be re-identified without a
separate index file.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field

from mcc.diff.coverage import (
    DiffCoverageScore,
    DiffCoverageScorer,
    expected_diff_points_from_reports,
)
from mcc.diff.models import DiffPoint
from mcc.ingest.schema import Report


# ---------------------------------------------------------------------------
# Public data shapes
# ---------------------------------------------------------------------------


class LatencyStats(BaseModel):
    """Percentile-style latency record for a single run.

    ``samples_ms`` is the raw per-call latency list (in ms). The
    pre-computed percentiles are what the runner writes to the JSON
    snapshot; the raw samples are kept for re-aggregation when the
    benchmark reviewer wants to slice differently.
    """

    model_config = ConfigDict(extra="forbid")

    samples_ms: List[int] = Field(default_factory=list)
    count: int = Field(..., ge=0)
    p50_ms: float = Field(..., ge=0.0)
    p95_ms: float = Field(..., ge=0.0)
    p99_ms: float = Field(..., ge=0.0)
    max_ms: float = Field(..., ge=0.0)
    mean_ms: float = Field(..., ge=0.0)

    @classmethod
    def from_samples(cls, samples: Sequence[int]) -> "LatencyStats":
        """Compute percentiles from a raw list. Empty list → all zeros."""
        if not samples:
            return cls(
                samples_ms=[],
                count=0,
                p50_ms=0.0,
                p95_ms=0.0,
                p99_ms=0.0,
                max_ms=0.0,
                mean_ms=0.0,
            )
        ordered = sorted(int(s) for s in samples)

        def _pct(q: float) -> float:
            if not ordered:
                return 0.0
            # Nearest-rank percentile, clamped to [0, len-1].
            rank = max(0, min(len(ordered) - 1, int(round(q * (len(ordered) - 1)))))
            return float(ordered[rank])

        return cls(
            samples_ms=ordered,
            count=len(ordered),
            p50_ms=_pct(0.50),
            p95_ms=_pct(0.95),
            p99_ms=_pct(0.99),
            max_ms=float(ordered[-1]),
            mean_ms=float(statistics.fmean(ordered)),
        )


class UnifiedMetrics(BaseModel):
    """End-to-end per-run metric record.

    Designed to be dumped straight into ``bench/snapshots/*.json`` and
    diffed across runs. ``metadata`` carries the run config so the
    snapshot is self-describing.
    """

    model_config = ConfigDict(extra="forbid")

    run_label: str = Field(..., min_length=1, description="Short run id, e.g. 'mcc_scale_200'.")
    scale: str = Field(
        default="",
        description="Run scale label (e.g. 'light_50', 'standard_200', 'large_500').",
    )
    coverage: DiffCoverageScore = Field(...)
    latency: LatencyStats = Field(default_factory=lambda: LatencyStats.from_samples([]))
    metadata: Dict[str, Union[str, int, float, bool]] = Field(default_factory=dict)

    def to_audit_safe_dict(self) -> dict:
        """JSON-safe serialization for benchmark snapshots."""
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def compute_unified_metrics(
    *,
    predicted: Sequence[DiffPoint],
    expected: Sequence[DiffPoint],
    latency_samples_ms: Optional[Sequence[int]] = None,
    reports: Optional[Sequence[Report]] = None,
    run_label: str = "mcc",
    scale: str = "",
    metadata: Optional[Mapping[str, Union[str, int, float, bool]]] = None,
) -> UnifiedMetrics:
    """Build a fully-populated :class:`UnifiedMetrics`.

    Parameters
    ----------
    predicted:
        DiffPoints produced by the diff pipeline under test.
    expected:
        Ground-truth DiffPoints (typically from T36's generator).
    latency_samples_ms:
        Per-call latency samples in ms (used for p50/p95/p99). When
        ``None`` the latency section is left at zero (the run did not
        collect timings).
    reports:
        Optional report list — threaded into :class:`DiffCoverageScorer`
        so single-point traceability can verify accession_no resolution.
    run_label, scale, metadata:
        Free-form identification (written verbatim into the snapshot).
    """
    coverage = DiffCoverageScorer().score(
        predicted=predicted,
        expected=expected,
        reports=reports,
    )
    latency = LatencyStats.from_samples(latency_samples_ms or [])
    return UnifiedMetrics(
        run_label=run_label,
        scale=scale,
        coverage=coverage,
        latency=latency,
        metadata=dict(metadata or {}),
    )


def metrics_from_reports_with_expected(
    *,
    run_label: str,
    predicted: Sequence[DiffPoint],
    reports: Sequence[Report],
    latency_samples_ms: Optional[Sequence[int]] = None,
    scale: str = "",
    metadata: Optional[Mapping[str, Union[str, int, float, bool]]] = None,
) -> UnifiedMetrics:
    """Build :class:`UnifiedMetrics` reading expected DiffPoints off reports.

    Convenience wrapper for the common benchmark shape: the runner has a
    list of synthetic reports (T36), the rule channel has produced a
    ``predicted`` list, and the expected ground-truth is sitting in each
    report's ``extra['expected_diff_points']`` payload.
    """
    expected = expected_diff_points_from_reports(reports)
    return compute_unified_metrics(
        predicted=predicted,
        expected=expected,
        latency_samples_ms=latency_samples_ms,
        reports=reports,
        run_label=run_label,
        scale=scale,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Aggregations
# ---------------------------------------------------------------------------


def aggregate_metrics(metrics_list: Iterable[UnifiedMetrics]) -> Dict[str, Any]:
    """Aggregate a list of :class:`UnifiedMetrics` into a summary dict.

    Used by the benchmark runner (T38) to produce the cross-scale rollup
    table. The output keys are stable strings so the Markdown renderer
    can produce a fixed-column layout:

    * ``run_count``                — number of input runs.
    * ``mean_precision``           — arithmetic mean of per-run precision.
    * ``mean_recall``              — arithmetic mean of per-run recall.
    * ``mean_f1``                  — arithmetic mean of per-run F1.
    * ``mean_coverage``            — arithmetic mean of per-run coverage.
    * ``mean_traceability``        — arithmetic mean of single-point traceability.
    * ``p50_latency_ms``           — pooled p50 across all samples.
    * ``p95_latency_ms``           — pooled p95 across all samples.
    * ``total_predicted`` / ``total_expected`` — raw counts.
    """
    runs = list(metrics_list)
    if not runs:
        return {
            "run_count": 0,
            "mean_precision": 0.0,
            "mean_recall": 0.0,
            "mean_f1": 0.0,
            "mean_coverage": 0.0,
            "mean_traceability": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_predicted": 0,
            "total_expected": 0,
        }

    n = len(runs)
    mean_precision = sum(r.coverage.precision for r in runs) / n
    mean_recall = sum(r.coverage.recall for r in runs) / n
    mean_f1 = sum(r.coverage.f1 for r in runs) / n
    mean_coverage = sum(r.coverage.coverage for r in runs) / n
    mean_trace = sum(r.coverage.single_point_traceability for r in runs) / n

    pooled_latency: List[int] = []
    for r in runs:
        pooled_latency.extend(r.latency.samples_ms)
    latency = LatencyStats.from_samples(pooled_latency)

    return {
        "run_count": n,
        "mean_precision": mean_precision,
        "mean_recall": mean_recall,
        "mean_f1": mean_f1,
        "mean_coverage": mean_coverage,
        "mean_traceability": mean_trace,
        "p50_latency_ms": latency.p50_ms,
        "p95_latency_ms": latency.p95_ms,
        "total_predicted": sum(r.coverage.total_predicted for r in runs),
        "total_expected": sum(r.coverage.total_expected for r in runs),
    }


__all__ = [
    "LatencyStats",
    "UnifiedMetrics",
    "aggregate_metrics",
    "compute_unified_metrics",
    "metrics_from_reports_with_expected",
]