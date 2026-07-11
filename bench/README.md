# MCC benchmark suite

This directory hosts the M6 benchmark suite — perf runs, baseline
comparisons, and (future) full benchmark reports. The suite is
intentionally **read-only** against `mcc.*`: it never mutates runtime
state outside `bench/` and `bench/logs/`.

## Layout

```
bench/
├── perf/                       # T28 — perf runner + baseline comparison
│   ├── run_perf.py             # fixed query × N rounds → p50/p95/p99 + token throughput
│   ├── prefix_cache_sim.py     # prefix-cache hit/miss latency model
│   ├── run_baseline_vs_mcc.py  # 3-scale baseline (BM25-lite) vs MCC
│   ├── report.md               # rendered comparison report (regenerated)
│   ├── baseline_vs_mcc.json    # machine-readable comparison snapshot
│   └── perf.json               # raw perf snapshot (from run_perf.py)
├── synth/                      # T36 — synthetic data generator
├── fixtures/                   # versioned mixed-source report fixtures
│   ├── ingest_mixed/           # T17 — 20 mixed-source reports + MANIFEST.json
│   └── ...
├── queries.py                  # T37 — bench query set
├── baseline_keyword.py         # T37 — BM25-lite keyword baseline
├── report.py                   # T38 — Markdown + JSON rendering helpers
├── run_benchmark.py            # T38 — multi-scale full benchmark runner
├── snapshots/                  # versioned benchmark snapshots for regression
│   ├── baseline_report.json    # canonical historical snapshot
│   ├── report.md               # latest rendered Markdown
│   └── report.json             # latest rendered JSON summary
└── logs/                       # per-task execution logs
```

## Quick start

### Run the perf runner

```bash
PYTHONPATH=src python -m bench.perf.run_perf \
    --scales 50,200,500 \
    --repeats 3 --warmup 1 \
    --out bench/perf/perf.json
```

The runner emits a `perf.json` snapshot with `format: mcc_perf_v1` plus
a one-line summary per scale:

```
light_20       n=  14 p50=    43ms p95=    48ms p99=    49ms hit=100% tok/s=56120.0
light_50       n=  14 p50=    49ms p95=    58ms p99=    62ms hit=100% tok/s=50785.6
```

### Run the baseline vs MCC comparison

```bash
PYTHONPATH=src python -m bench.perf.run_baseline_vs_mcc \
    --scales 50,200,500 \
    --repeats 3 \
    --cold-latency-ms 800 \
    --out-md bench/perf/report.md \
    --out-json bench/perf/baseline_vs_mcc.json
```

Produces a Markdown report with five sections:

1. **对照方法** — what each pipeline actually runs.
2. **延迟对照表** — p50 / p95 / p99 side-by-side.
3. **召回率 proxy** — placeholder until T36 lands ground-truth.
4. **Prefix-cache 延迟投影** — simulated cold/warm latency split.
5. **结论与下游依赖** — when to use Baseline vs MCC.

…and a JSON sidecar for the Phase 6 score calculation.

### Run the full benchmark runner (T38)

```bash
PYTHONPATH=src python -m bench.run_benchmark \
    --patients 5 --years 6 \
    --scales 50,200,500 \
    --repeats 1 \
    --synth-out bench/synth/out \
    --snapshot bench/snapshots/baseline_report.json \
    --out-md bench/snapshots/report.md \
    --out-json bench/snapshots/report.json
```

The full runner composes T36 (synth data + ground truth), T37 (BM25
baseline + bench query set), the rule channel
(`mcc.diff.diff_engine.detect_all`), and T26 (`DiffCoverageScorer`)
into a single multi-scale report. Outputs:

* `bench/snapshots/baseline_report.json` — full payload (machine readable).
* `bench/snapshots/report.md` — Markdown summary sorted by `diff_coverage
  desc, baseline recall desc, scale asc`.
* `bench/snapshots/report.json` — compact JSON summary with top-level
  keys `scales`, `per_query_ranking`, `per_item_breakdown`,
  `snapshot_before`, `snapshot_after`, `warnings`.
* `bench.snapshots.bench_report.warnings` lists any regressions relative
  to the previous snapshot (drops in `baseline_recall` ≥ 0.05 or
  `diff_coverage` ≥ 0.05 trigger a warning).

The runner's smoke test (`tests/test_run_benchmark_smoke.py`) covers
the contract surface of `BenchmarkReport`, Markdown section headers,
JSON summary shape, snapshot persistence, and the empty-rows
empty-data edge case — no numeric thresholds, so it is fail-fast
instead of fail-strict.

### Why the mock LLM?

The runner ships with a `_MockLlmClient` (in `run_perf.py`) that
injects configurable latency, prompt-token counts, completion-token
counts, and a synthetic `cache_hit` signal. This lets CI exercise the
full pipeline **without** a live SGLang pod.

When you do have a live pod, set:

```bash
LLM_OPENAI_COMPAT_URL=http://your-sglang-pod:30000/v1
LLM_MODEL_NAME=Qwen2.5-7B-Instruct-AWQ
```

…and the bench will hit it instead of the mock. The runner's
`SglangClient.last_call()` / `last_cache_hit()` / `last_prompt_tokens()`
hooks (T28) make that transition trivial.

## Prefix-cache simulator

`prefix_cache_sim.py` is the latency model used by the Markdown report.
The simulator assumes:

* `cold_latency_ms` = 800ms (default; tunable)
* 70% KV-cache savings on warm hits
* 10% warm-floor (new tokens still need processing)

It exposes:

* `PrefixCacheSimulator` — per-patient state machine.
* `expected_warm_latency_ms(cold_ms)` — closed-form warm latency.
* `expected_speedup(cold_ms)` — cold / warm ratio.
* `verify_perf_snapshot(path)` — fail-fast cross-check that
  `cache_hit_rate` and `p50/p95 speedup` are internally consistent.

## Smoke test

```bash
PYTHONPATH=src pytest tests/test_perf_smoke.py -v
PYTHONPATH=src pytest tests/test_run_benchmark_smoke.py -v
```

The perf smoke test exercises the full perf stack end-to-end with a
tiny `light_10` scale and loose percentile bounds. The benchmark
runner smoke test (`test_run_benchmark_smoke.py`) verifies that the
T38 runner produces a non-empty `BenchmarkReport`, the JSON sidecar
parses with the expected top-level keys, the Markdown rendering
contains the four required section headers, snapshot persistence
works across consecutive runs, and the empty-rows edge case is
handled gracefully — all without asserting numeric thresholds.

## Limitations

* **No real SGLang pod in CI.** The mock LLM is faithful enough for
  pipeline plumbing but does not measure GPU prefill / decode splits.
  For those, run `bench/perf/run_perf.py` against a live pod and ship
  the `perf.json` snapshot to the benchmark review.
* **MCC diff coverage is computed against synth ground-truth.** The
  full T36 dataset (5 patients × 6 years × ≥300 reports) is available
  via `python -m bench.synth`; the runner loads whatever is on disk
  under `bench/synth/out/`. For lighter CI runs, the
  ``light_30`` / ``light_50`` scales already exercise the full
  scoring path.
* **The BM25-lite baseline is intentionally simple.** It does
  keyword + time-order sorting in pure Python so reviewers can audit
  it in five minutes. It is the *contrast* condition, not a
  competitor — the headline numbers come from the rule-channel
  `diff_coverage` / `single_point_traceability` columns.

## Future

* **T36** — `bench/synth/generator.py`: ≥300 reports across multiple
  patients × years, with embedded `expected_diff_points` for the
  M6 scorer *(landed — see `bench/synth/`)*.
* **T37** — `bench/baseline_keyword.py`: real BM25 baseline
  *(landed — see `bench/baseline_keyword.py`)*.
* **T38** — `bench/run_benchmark.py`: unified runner that consumes
  the snapshots from T28 + T36 + T37 and produces a single
  `bench/snapshots/baseline_report.json`
  *(landed — see `bench/run_benchmark.py` and `bench/report.py`)*.
* **T35** — model snapshot regression tests on top of T28's
  `SglangClient.last_call()` hook.

## Sort policy

The Markdown report sorts rows by **diff_coverage desc, baseline
recall desc, scale asc** so the worst-performing scales and items
bubble up. Per-query rolls are sorted by **recall desc, MRR desc,
query_id asc**; per-item breakdown by **F1 desc, recall desc,
item_name asc**. These are stable and live in
`bench/report._sort_*` helpers — change them in one place if review
needs a different view.