"""MCC benchmark suite — perf / baseline / sample / synth.

Modules
-------

* ``perf``            — perf runner (T28), prefix-cache simulation, baseline vs MCC.
* ``synth``           — synthetic data generator (T36).
* ``fixtures``        — versioned mixed-source report fixtures (T17, ingest_e2e).
* ``queries.py``      — bench query set (T37).
* ``baseline_keyword.py`` — keyword baseline (T37).
* ``run_benchmark.py`` — full benchmark runner (T38) — multi-scale + diff coverage.
* ``report.py``       — Markdown + JSON rendering for benchmark output (T38).
* ``snapshots/``      — versioned benchmark snapshots used for regression.

This package is intentionally read-only against ``mcc.*`` — it never
mutates runtime state outside ``bench/`` and ``bench/logs/``.
"""
from __future__ import annotations

__all__: list[str] = []


# ---------------------------------------------------------------------------
# Backward compatibility — many existing tests import bench symbols directly,
# e.g. ``from bench.synth.generator import SynthReportGenerator``. Re-export
# the commonly used public attributes so the package acts as a stable
# surface even when internal submodules move around.
# ---------------------------------------------------------------------------
try:
    from bench.queries import BenchQuery, BenchQuerySet, expand_synonyms_for_baseline  # noqa: F401
except Exception:  # pragma: no cover
    pass

try:
    from bench.baseline_keyword import (  # noqa: F401
        BaselineKeywordSearch,
        BaselineMetrics,
        BaselineReportRef,
        BaselineSearchResult,
        BM25Lite,
    )
except Exception:  # pragma: no cover
    pass

try:
    from bench.run_benchmark import (  # noqa: F401
        BenchmarkConfig,
        BenchmarkReport,
        ScaleRow,
    )
except Exception:  # pragma: no cover
    pass

try:
    from bench.report import (  # noqa: F401
        render_markdown,
        render_json_summary,
        render_to_path,
    )
except Exception:  # pragma: no cover
    pass


__all__ = [
    # queries (T37)
    "BenchQuery",
    "BenchQuerySet",
    "expand_synonyms_for_baseline",
    # baseline_keyword (T37)
    "BaselineKeywordSearch",
    "BaselineMetrics",
    "BaselineReportRef",
    "BaselineSearchResult",
    "BM25Lite",
    # run_benchmark (T38)
    "BenchmarkConfig",
    "BenchmarkReport",
    "ScaleRow",
    # report (T38)
    "render_markdown",
    "render_json_summary",
    "render_to_path",
]
