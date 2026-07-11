# Vector store overlap test gap (T7)

`task.json` lists:

> pgvector 与 sqlite 召回 top-10 重合率 ≥ 0.7

This guarantee requires **both** backends running in the same test session.
The unit-test environment only has SQLite available (no live Postgres +
pgvector in CI by design — multi-platform reliability degrades fast when
you bolt a live DB into every push). The full overlap assertion is wired
into:

* `bench/perf/run_baseline_vs_mcc.py` (T28) — runs against both backends,
  reports the overlap ratio + acceptance threshold
* `bench/perf/run_perf.py` (T28) — emits the per-backend percentile table

Until then, the in-scope coverage here is:

* `SqliteVecStore` self-consistency (same query → identical ranking)
* `SentenceTransformerEmbedder` lazy-load + graceful degradation when
  the model snapshot isn't available
* `embed_index` + `query_topk` end-to-end on synthetic samples (LIS +
  PACS)
* `select_*` factory behaviour (preferred backend / fallback ordering)

To close the pgvector × sqlite overlap number locally:

```bash
docker compose up -d postgres          # provided by T34
python -m bench.perf.run_baseline_vs_mcc \
    --patient-count 5 --years 6 \
    --backends sqlite-vec,pgvector \
    --topk 10 --min-overlap 0.7
```
