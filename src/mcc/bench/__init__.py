"""MedReport Context Correlator - benchmark package (T26 / T28 / T38).

Public surface:

* :mod:`~mcc.bench.metrics` - unified per-run metric shape, builders, and
  aggregator. This is the *only* entry point the benchmark runner and the
  perf runner use to assemble their JSON / Markdown output.

The package is intentionally minimal at this layer. The benchmark runner
(:mod:`bench.run_benchmark`), the perf runner (:mod:`bench.perf.run_perf`),
the synthetic generator (:mod:`bench.synth.generator`), and the keyword
baseline (:mod:`bench.baseline_keyword`) live outside ``src/mcc/`` (under
``bench/`` at the project root) so the package can be redistributed to
clinical sites without the benchmark scaffolding.
"""

from __future__ import annotations

from mcc.bench.metrics import (
    LatencyStats,
    UnifiedMetrics,
    aggregate_metrics,
    compute_unified_metrics,
    metrics_from_reports_with_expected,
)

__all__ = [
    "LatencyStats",
    "UnifiedMetrics",
    "aggregate_metrics",
    "compute_unified_metrics",
    "metrics_from_reports_with_expected",
]