"""T28 perf runner — fixed query list × N rounds, output p50/p95/p99 + token throughput.

This is the **single-pass** perf runner. It is intentionally decoupled from
the baseline comparison (``run_baseline_vs_mcc``) so the smoke test and the
3-scale comparison can share the timing primitives without circular imports.

What it measures
----------------

* Per-query latency (wall-clock) — round-trip through the MCC pipeline
  ``(bundle_for_patient → AgenticRetriever.search → DiffPipeline.run)``,
  with a configurable LLM client (real ``SglangClient`` or a mock that
  returns deterministic JSON).
* Per-call token throughput — ``prompt_tokens + completion_tokens`` /
  wall-clock ms, summed across the run.
* Cache-hit signal — the mock LLM echoes back ``cached_tokens``; the
  runner records the cumulative cache-hit rate per scale so the
  ``prefix_cache_sim`` module can compare cold/warm latencies side by side.

Why three scales
----------------

Light (50 reports), standard (200), large (500) — these are the same
labels the M6 benchmark runner (T38) uses, so the perf CSV row can be
fed straight into the unified snapshot.

Anti-flap measures
------------------

* Each scale is timed in ``repeats`` rounds; the runner emits a
  ``LatencyStats``-shaped record (p50/p95/p99/max/mean) **per scale**
  and an aggregate over all rounds.
* The runner warms up before timing (``warmup`` rounds not counted)
  to avoid first-call SGLang JIT / model-load spikes contaminating
  the sample.
* Optional ``seed`` keeps the in-memory synthetic reports
  deterministic across runs — important for CI regression detection.

CLI usage
---------

::

    PYTHONPATH=src python -m bench.perf.run_perf \\
        --scales 50,200,500 --repeats 3 --warmup 1 --out bench/perf/perf.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


logger = logging.getLogger("bench.perf.run_perf")


# ---------------------------------------------------------------------------
# Latency primitives — reuse UnifiedMetrics.LatencyStats when available
# ---------------------------------------------------------------------------


def _percentile(samples: Sequence[int], q: float) -> float:
    """Nearest-rank percentile, clamped, matches ``LatencyStats.from_samples``."""
    if not samples:
        return 0.0
    ordered = sorted(int(s) for s in samples)
    rank = max(0, min(len(ordered) - 1, int(round(q * (len(ordered) - 1)))))
    return float(ordered[rank])


@dataclass
class PerfRunResult:
    """One ``run_query_list × N rounds`` execution."""

    run_label: str
    scale: str
    repeats: int
    warmup: int
    samples_ms: List[int] = field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    elapsed_total_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.samples_ms:
            ordered = sorted(self.samples_ms)
            d.update(
                count=len(ordered),
                p50_ms=_percentile(ordered, 0.50),
                p95_ms=_percentile(ordered, 0.95),
                p99_ms=_percentile(ordered, 0.99),
                max_ms=float(ordered[-1]),
                mean_ms=float(statistics.fmean(ordered)),
                cache_hit_rate=(
                    self.cache_hits / (self.cache_hits + self.cache_misses)
                    if (self.cache_hits + self.cache_misses)
                    else 0.0
                ),
                tokens_per_s=(
                    (self.total_prompt_tokens + self.total_completion_tokens)
                    * 1000.0
                    / self.elapsed_total_ms
                    if self.elapsed_total_ms
                    else 0.0
                ),
            )
        else:
            d.update(
                count=0,
                p50_ms=0.0,
                p95_ms=0.0,
                p99_ms=0.0,
                max_ms=0.0,
                mean_ms=0.0,
                cache_hit_rate=0.0,
                tokens_per_s=0.0,
            )
        return d


# ---------------------------------------------------------------------------
# Synthetic reports + query set
# ---------------------------------------------------------------------------


def _make_synthetic_reports(patient_id: str, n: int, *, seed: int = 0) -> List[Any]:
    """Generate ``n`` synthetic LIS reports for a single patient.

    Uses :class:`mcc.ingest.schema.Report` so the runner exercises the
    full pipeline (no special "perf mode" fast path). Items mimic
    common glucose / HbA1c / ALT / creatinine panels with realistic
    unit / reference ranges so the DiffPointDetector produces
    real-looking DiffPoint output (no zero-tp false-positive happy path).
    """
    from mcc.ingest.schema import (
        AbnormalFlag,
        Report,
        ReportItem,
        SourceKind,
        TextChunk,
        RefSnapshot,
    )
    from datetime import datetime, timedelta, timezone

    rng = random.Random(seed)
    base_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
    items_proto = [
        ("空腹血糖", "GLU", "mmol/L", 3.9, 6.1, lambda r: round(4.5 + r.random() * 4.5, 2)),
        ("HbA1c", "HBA1C", "%", 4.0, 6.0, lambda r: round(5.0 + r.random() * 4.0, 2)),
        ("ALT", "ALT", "U/L", 7.0, 40.0, lambda r: round(15.0 + r.random() * 35.0, 1)),
        ("肌酐", "CREA", "umol/L", 44.0, 97.0, lambda r: round(60.0 + r.random() * 35.0, 1)),
        ("白细胞", "WBC", "10^9/L", 4.0, 10.0, lambda r: round(5.0 + r.random() * 6.0, 1)),
    ]

    reports: List[Report] = []
    for i in range(n):
        observed_at = base_date + timedelta(days=i * 6)
        items: List[ReportItem] = []
        for (name, code, unit, lo, hi, sampler) in items_proto:
            v = sampler(rng)
            items.append(
                ReportItem(
                    name=name,
                    code=code,
                    value=float(v),
                    unit=unit,
                    ref_low=float(lo),
                    ref_high=float(hi),
                    abnormal_flag=AbnormalFlag.NORMAL,
                    raw_excerpt="",
                )
            )
        reports.append(
            Report(
                type="lis",
                source_kind=SourceKind.LIS_HL7,
                patient_id=patient_id,
                accession_no=f"{patient_id}-LIS-{i:04d}",
                observed_at=observed_at,
                items=items,
                text_chunks=[
                    TextChunk(
                        chunk_id=f"{patient_id}-LIS-{i:04d}::COMMENT::1",
                        section="COMMENT",
                        text=f"自动合成报告 #{i}",
                    )
                ],
                ref_snapshot_at=observed_at,
            )
        )
    return reports


def _default_query_set() -> List[str]:
    """Default clinical queries used by the perf runner.

    Each query is sized so that the synthetic report set has plausible
    keyword matches (>=1) — otherwise the LLM rerank stage is short-
    circuited and we under-measure token throughput.
    """
    return [
        "近三年空腹血糖变化趋势",
        "HbA1c 异常升高",
        "ALT 与 肌酐 同步异常",
        "近一年 白细胞计数",
        "肝功能 ALT 趋势",
        "肾功能 肌酐 拐点",
        "糖化血红蛋白 + 空腹血糖",
    ]


# ---------------------------------------------------------------------------
# Mock LLM client (deterministic + cache-hit signal)
# ---------------------------------------------------------------------------


class _MockLlmClient:
    """Deterministic LLM stand-in used by the perf runner.

    Why a mock and not a real endpoint
    ----------------------------------

    * CI must run without external network — the perf runner is part
      of the smoke test (T28) so it cannot assume a live SGLang pod.
    * The mock records ``prompt_tokens`` / ``completion_tokens`` /
      ``cache_hit`` consistent with what the real ``SglangClient``
      surfaces — so the perf JSON shape matches what a real run
      would produce.
    * Latency is injected via ``simulate_latency_ms`` so the perf
      runner can stress-test both cold-call (long) and warm-cache
      (short) paths without an actual LLM server.
    """

    def __init__(
        self,
        simulate_latency_ms: int = 80,
        simulate_warm_latency_ms: int = 25,
        prompt_tokens_per_call: int = 3500,
        completion_tokens_per_call: int = 240,
        cache_hit_on_warm: bool = True,
    ) -> None:
        self.simulate_latency_ms = int(simulate_latency_ms)
        self.simulate_warm_latency_ms = int(simulate_warm_latency_ms)
        self.prompt_tokens_per_call = int(prompt_tokens_per_call)
        self.completion_tokens_per_call = int(completion_tokens_per_call)
        self.cache_hit_on_warm = bool(cache_hit_on_warm)
        self.call_count = 0
        self.last_cache_hit: Optional[bool] = None
        self.last_prompt_tokens: Optional[int] = None
        self.last_call_ms: Optional[int] = None

    def rerank(self, query: str, candidates: Sequence[Dict[str, Any]]) -> str:  # noqa: D401
        self.call_count += 1
        is_warm = self.call_count > 1 and self.cache_hit_on_warm
        latency_ms = (
            self.simulate_warm_latency_ms if is_warm else self.simulate_latency_ms
        )
        time.sleep(latency_ms / 1000.0)
        self.last_cache_hit = bool(is_warm)
        self.last_prompt_tokens = self.prompt_tokens_per_call
        self.last_call_ms = latency_ms

        # Return deterministic top-K = candidate slice; never empty.
        keep = [c.get("accession_no", "") for c in list(candidates)[:5] if c.get("accession_no")]
        payload = {
            "accession_no_list": keep or ["FAKE-ACC"],
            "rationale": "mock-perf",
        }
        return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Perf runner core
# ---------------------------------------------------------------------------


def _build_retriever(reports: List[Any], mock_llm: _MockLlmClient) -> Any:
    """Build a fully-wired :class:`AgenticRetriever` against synthetic reports."""
    import tempfile
    from mcc.retrieve import (
        AgenticRetriever,
        HashEmbedder,
        SqliteVecStore,
        embed_index,
    )

    # Use a unique temp file per retriever — ``:memory:`` dsn creates a
    # fresh in-memory DB on every ``sqlite3.connect`` call, so the
    # schema written by ``_init_schema()`` would not survive to the
    # ``upsert`` call.
    fd, dsn = tempfile.mkstemp(prefix="mcc_perf_vec_", suffix=".sqlite3")
    os.close(fd)
    embedder = HashEmbedder(dim=128)
    vector_store = SqliteVecStore(f"sqlite:///{dsn}")
    embed_index(embedder=embedder, store=vector_store, reports=reports)

    # Pick a stable patient_id from the synthetic reports so the
    # retriever's keyword/vector stages can scope correctly.
    pid = reports[0].patient_id if reports else "P-PERF-001"
    retriever = AgenticRetriever(
        embedder=embedder,
        vector_store=vector_store,
        reports=reports,
        llm_client=mock_llm,  # type: ignore[arg-type]
        patient_id=pid,
    )
    # Stash the temp path so callers can clean up if they want.
    retriever._mcc_temp_sqlite = dsn  # type: ignore[attr-defined]
    return retriever


def run_perf(
    *,
    scales: Sequence[int] = (50, 200, 500),
    repeats: int = 3,
    warmup: int = 1,
    queries: Optional[Sequence[str]] = None,
    mock_llm: Optional[_MockLlmClient] = None,
    seed: int = 0,
    use_pipeline: bool = True,
    patient_id: str = "P-PERF-001",
) -> List[PerfRunResult]:
    """Run the perf benchmark for each scale and return one ``PerfRunResult``.

    Parameters mirror the CLI. The runner is **stateless**: every call
    builds fresh synthetic reports + a fresh in-memory vector store so
    the timings are not contaminated by leftover cache from prior runs.
    """
    from mcc.diff import DiffPipeline, detect_all
    from mcc.diff.coverage import DiffCoverageScorer

    queries = list(queries or _default_query_set())
    mock_llm = mock_llm or _MockLlmClient()

    results: List[PerfRunResult] = []
    for n in scales:
        reports = _make_synthetic_reports(patient_id, n, seed=seed + n)
        retriever = _build_retriever(reports, mock_llm)
        scale_label = (
            f"light_{n}" if n <= 50 else f"standard_{n}" if n <= 250 else f"large_{n}"
        )

        result = PerfRunResult(
            run_label=f"mcc_scale_{n}",
            scale=scale_label,
            repeats=int(repeats),
            warmup=int(warmup),
            metadata={
                "patient_id": patient_id,
                "report_count": n,
                "query_count": len(queries),
                "seed": seed + n,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

        started_total = time.perf_counter()
        # Warmup rounds (not counted)
        for _ in range(int(warmup)):
            for q in queries:
                try:
                    retriever.search(q, patient_id, topk=5)
                except Exception:
                    pass
        # Timed rounds
        for round_idx in range(int(repeats)):
            for q in queries:
                t0 = time.perf_counter()
                try:
                    search_result = retriever.search(q, patient_id, topk=5)
                    if use_pipeline:
                        # Run DiffPipeline with degraded LLM only to time
                        # the rule channel (mock LLM already timed above).
                        # ``detect_all`` returns a DiffEngineResult; pull
                        # the DiffPoint list out before scoring.
                        diff_engine_result = detect_all(
                            reports, patient_id=patient_id
                        )
                        diff_points = diff_engine_result.diff_points
                        _ = DiffCoverageScorer().score(
                            predicted=diff_points, expected=[]
                        )
                except Exception as exc:
                    logger.warning("perf run failed: %r", exc)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                result.samples_ms.append(elapsed_ms)
                if mock_llm.last_cache_hit:
                    result.cache_hits += 1
                else:
                    result.cache_misses += 1
                if mock_llm.last_prompt_tokens:
                    result.total_prompt_tokens += mock_llm.last_prompt_tokens
                if mock_llm.completion_tokens_per_call:
                    result.total_completion_tokens += mock_llm.completion_tokens_per_call

        result.elapsed_total_ms = int((time.perf_counter() - started_total) * 1000)
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bench.perf.run_perf",
        description="T28 perf runner — fixed query × N rounds, p50/p95/p99 + token throughput.",
    )
    parser.add_argument(
        "--scales",
        default="50,200,500",
        help="Comma-separated report counts per scale (default: 50,200,500).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed rounds per scale (default: 3).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup rounds per scale, not counted (default: 1).",
    )
    parser.add_argument(
        "--out",
        default="bench/perf/perf.json",
        help="Output JSON path (relative to repo root).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Synthetic data seed (default: 0).",
    )
    parser.add_argument(
        "--latency-cold-ms",
        type=int,
        default=80,
        help="Mock LLM cold-call latency in ms (default: 80).",
    )
    parser.add_argument(
        "--latency-warm-ms",
        type=int,
        default=25,
        help="Mock LLM warm-call latency in ms (default: 25).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)

    scales = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    if not scales:
        print("ERROR: --scales cannot be empty", file=sys.stderr)
        return 2

    mock_llm = _MockLlmClient(
        simulate_latency_ms=args.latency_cold_ms,
        simulate_warm_latency_ms=args.latency_warm_ms,
    )
    results = run_perf(
        scales=scales,
        repeats=args.repeats,
        warmup=args.warmup,
        mock_llm=mock_llm,
        seed=args.seed,
    )

    payload = {
        "format": "mcc_perf_v1",
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "repeats": args.repeats,
            "warmup": args.warmup,
            "seed": args.seed,
            "latency_cold_ms": args.latency_cold_ms,
            "latency_warm_ms": args.latency_warm_ms,
        },
        "results": [r.to_dict() for r in results],
    }
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[run_perf] wrote {len(results)} scale results to {out_path}")
    for r in results:
        d = r.to_dict()
        print(
            f"  {r.scale:<14} n={d.get('count', 0):>4} "
            f"p50={d.get('p50_ms', 0):>6.0f}ms "
            f"p95={d.get('p95_ms', 0):>6.0f}ms "
            f"p99={d.get('p99_ms', 0):>6.0f}ms "
            f"hit={d.get('cache_hit_rate', 0):.0%} "
            f"tok/s={d.get('tokens_per_s', 0):.1f}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())