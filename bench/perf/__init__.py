"""MCC perf benchmark runner (T28).

Three layers:

* :mod:`bench.perf.run_perf` — single-pass perf runner that times a
  fixed query list × N rounds against a configurable backend
  (mock LLM, real SGLang endpoint, or pure-rule degraded path).
* :mod:`bench.perf.prefix_cache_sim` — simulated SGLang
  prefix-cache. Models the latency reduction when the same
  patient's bundle prefix is reused across consecutive queries.
* :mod:`bench.perf.run_baseline_vs_mcc` — three-scale comparison
  (light / standard / large) that runs both the keyword baseline
  and the full MCC pipeline and produces a Markdown + JSON report.

All three are usable as ``python -m bench.perf.<module>`` and as
library imports — the smoke test (T28) exercises the latter.
"""
from __future__ import annotations

__all__: list[str] = []