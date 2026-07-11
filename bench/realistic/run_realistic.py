"""Realistic-scale PatientReportBundle benchmark for MCC (T39).

Builds a 1-patient × 10-year synthetic dataset (~500 reports, mix LIS / PACS /
FHIR) using the same SynthReportGenerator as T36, then exercises the full
``PatientReportBundleAssembler`` pipeline end-to-end and reports:

* **Wall-clock** for full-rebuild assembly.
* ``tokens_est`` + ``timeline_mode`` (standard vs long_window).
* Cache-relative re-run latency (simulates SGLang prefix-cache warm hit).
* Per-format (LIS / PACS / FHIR) report counts.
* Sample accession nos per time bucket, so flight-check reviewers can directly
  pick examples.

The runner is **LLM-free**, deterministic given a seed, and writes
``bench/realistic/out/realistic_report.json`` + ``realistic_report.md``
sidecars. No external network, GPU, or postgres is touched.

Usage::

    PYTHONPATH=src python -m bench.realistic.run_realistic \
        --reports 500 --years 10 --seed 20260711 --warm-reruns 3
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

# Make ``bench/`` + ``src/`` importable when invoked from anywhere.
_HERE = Path(__file__).resolve()
_PROJECT_ROOT = _HERE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from mcc.bundle.assembler import (  # noqa: E402
    PatientReportBundleAssembler,
    default_tokenizer,
)
from mcc.bundle.incremental import (  # noqa: E402
    PatientReportBundleCache,
    StatsDelta,
)
from mcc.ingest.adapter_base import AbstractReportAdapter, AdapterRegistry  # noqa: E402
from mcc.ingest.adapters import (  # noqa: E402
    FhirDiagnosticAdapter,
    Hl7OruAdapter,
    PacsPdfAdapter,
)
from mcc.ingest.router import IngestResult, SourceRouter  # noqa: E402

from bench.synth.generator import GenerationConfig, SynthReportGenerator  # noqa: E402


# ---------------------------------------------------------------------------
# Adapters wiring (real T3-T5 ingest, no LLM)
# ---------------------------------------------------------------------------


def _build_router() -> SourceRouter:
    """SourceRouter with the 3 real adapters T3/T4/T5 provide."""

    registry = AdapterRegistry()
    for adapter in [
        Hl7OruAdapter(),
        PacsPdfAdapter(),
        FhirDiagnosticAdapter(),
    ]:
        registry.register(adapter)
    return SourceRouter(registry)


def _ingest_directory(directory: Path) -> IngestResult:
    """Run T2 SourceRouter.ingest_batch over every payload in ``directory``.

    Unparseable fallbacks remain in ``IngestResult.unparsed_items``; this path
    exercises the M1 robustness claim end-to-end at realistic scale.
    """

    router = _build_router()
    payloads: List[bytes] = []
    content_types: List[str] = []
    for p in sorted(directory.iterdir()):
        if not p.is_file():
            continue
        body = p.read_bytes()
        content_type = (
            "application/hl7-v2"
            if p.suffix == ".hl7"
            else "application/pdf"
            if p.suffix == ".pdf"
            else "application/fhir+json"
            if p.suffix == ".json"
            else "application/octet-stream"
        )
        payloads.append(body)
        content_types.append(content_type)

    return router.ingest_batch(payloads, content_types=content_types)


# ---------------------------------------------------------------------------
# Result shape
# ---------------------------------------------------------------------------


@dataclass
class RealisticBucket:
    label: str
    reports: int
    sample_accession_nos: List[str] = field(default_factory=list)


@dataclass
class RealisticReport:
    format: str
    seed: int
    n_patients: int
    n_years: int
    target_reports: int
    context_window: int
    patient_id: str
    observed_at_min: str | None
    observed_at_max: str | None
    source_kind_distribution: Dict[str, int]
    ingest_reports_count: int
    ingest_unparsed_count: int
    ingest_warnings_count: int
    first_assembly_ms: float
    warm_reruns: List[float]
    warm_speedup_x: float
    tokens_est: int
    timeline_mode: str
    included_reports: int
    truncated_reports: int
    time_break_count: int
    incremental_append_p95_ms: float
    incremental_append_avg_cache_hit: bool
    buckets: List[RealisticBucket]
    markdown: str = ""


def _bucket_reports(reports, n_buckets: int = 5) -> List[RealisticBucket]:
    """Group reports into ``n_buckets`` time buckets, sorted by observed_at."""

    if not reports:
        return []
    sorted_reports = sorted(reports, key=lambda r: r.observed_at)
    n = len(sorted_reports)
    bucket_size = max(1, n // n_buckets)
    buckets: List[RealisticBucket] = []
    for i in range(n_buckets):
        start = i * bucket_size
        end = (i + 1) * bucket_size if i < n_buckets - 1 else n
        chunk = sorted_reports[start:end]
        if not chunk:
            continue
        first = chunk[0].observed_at
        last = chunk[-1].observed_at
        label = f"{first.strftime('%Y-%m')} ~ {last.strftime('%Y-%m')}"
        buckets.append(
            RealisticBucket(
                label=label,
                reports=len(chunk),
                sample_accession_nos=[r.accession_no for r in chunk[:3]],
            )
        )
    return buckets


def _build_report(
    *,
    args: argparse.Namespace,
    patient_id: str,
    reports,
    unparsed_count: int,
    warnings_count: int,
    first_assembly_ms: float,
    warm_reruns: List[float],
    included_reports: int,
    truncated_reports: int,
    tokens_est: int,
    timeline_mode: str,
    time_break_count: int,
    incremental_p95_ms: float,
    incremental_avg_cache_hit: bool,
) -> RealisticReport:
    distribution: Dict[str, int] = {}
    for r in reports:
        key = (
            r.source_kind.value
            if hasattr(r.source_kind, "value")
            else str(r.source_kind)
        )
        distribution[key] = distribution.get(key, 0) + 1
    obs_min = min(r.observed_at for r in reports) if reports else None
    obs_max = max(r.observed_at for r in reports) if reports else None
    return RealisticReport(
        format="mcc_realistic_v1",
        seed=args.seed,
        n_patients=args.patients,
        n_years=args.years,
        target_reports=args.reports,
        context_window=args.context_window,
        patient_id=patient_id,
        observed_at_min=obs_min.isoformat() if obs_min else None,
        observed_at_max=obs_max.isoformat() if obs_max else None,
        source_kind_distribution=distribution,
        ingest_reports_count=len(reports),
        ingest_unparsed_count=unparsed_count,
        ingest_warnings_count=warnings_count,
        first_assembly_ms=round(first_assembly_ms, 3),
        warm_reruns=[round(ms, 3) for ms in warm_reruns],
        warm_speedup_x=round(
            first_assembly_ms / max(min(warm_reruns), 1e-3) if warm_reruns else 1.0,
            3,
        ),
        tokens_est=tokens_est,
        timeline_mode=timeline_mode,
        included_reports=included_reports,
        truncated_reports=truncated_reports,
        time_break_count=time_break_count,
        incremental_append_p95_ms=round(incremental_p95_ms, 3),
        incremental_append_avg_cache_hit=incremental_avg_cache_hit,
        buckets=_bucket_reports(reports, n_buckets=5),
    )


def _render_markdown(report: RealisticReport) -> str:
    bucket_lines = "\n".join(
        f"| {b.label} | {b.reports} | {', '.join(b.sample_accession_nos[:3])} |"
        for b in report.buckets
    ) or "| (empty) | 0 | - |"
    return f"""# Realistic-scale bundle benchmark (T39)

* Patient: `{report.patient_id}`
* Time range: `{report.observed_at_min}` → `{report.observed_at_max}`
* Reports ingested: **{report.ingest_reports_count}** (UNPARSED fallback: {report.ingest_unparsed_count}, warnings: {report.ingest_warnings_count})
* Source-kind distribution: `{report.source_kind_distribution}`
* context_window: `{report.context_window}` tokens
* timeline_mode: **{report.timeline_mode}**
* First assembly: `{report.first_assembly_ms} ms`
* Warm reruns (n={len(report.warm_reruns)}): `median={sorted(report.warm_reruns)[len(report.warm_reruns) // 2] if report.warm_reruns else 0} ms`, **speedup ≈ {report.warm_speedup_x}×**
* `tokens_est`: **{report.tokens_est}**, included reports = {report.included_reports}, truncated = {report.truncated_reports}, time-breaks = {report.time_break_count}
* Incremental append p95 latency: `{report.incremental_append_p95_ms} ms` (avg cache hit = {report.incremental_append_avg_cache_hit})

## Time-bucket sample (5 buckets)

| Bucket | Reports | Sample accession nos |
|--------|---------|----------------------|
{bucket_lines}

## Reproduction

```bash
PYTHONPATH=src python -m bench.realistic.run_realistic \\
    --reports {report.target_reports} --years {report.n_years} \\
    --seed {report.seed} --warm-reruns {len(report.warm_reruns)} \\
    --context-window {report.context_window} \\
    --out-dir bench/realistic/out
```
"""


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> RealisticReport:
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Step 1: build synthetic dataset.
    synth_out_dir = out_dir / "_synth"
    if synth_out_dir.exists():
        shutil.rmtree(synth_out_dir)
    synth_out_dir.mkdir(parents=True, exist_ok=True)

    synth_cfg = GenerationConfig(
        n_patients=args.patients,
        n_years=args.years,
        type_dist={"lis": 0.6, "pacs": 0.3, "fhir": 0.1},
        anomaly_rate=0.2,
        seed=args.seed,
        avg_interval_days=max(5, int(365 * args.years // max(args.reports // args.patients, 1))),
        reports_per_patient_jitter=0.02,
        inject_unit_change_rate=0.04,
        inject_ref_drift_rate=0.04,
        inject_missing_value_rate=0.02,
        write_per_report_sidecars=False,
    )
    dataset = SynthReportGenerator(synth_cfg).generate(out_dir=synth_out_dir)
    patient_id = dataset.patients[0]
    patient_dir = synth_out_dir / f"patient_{patient_id}"

    # 2) Step 2: real ingest pipeline (no LLM).
    ingest_result: IngestResult = _ingest_directory(patient_dir)
    reports = list(ingest_result.reports)

    # 3) Step 3: full bundle assembly (cold).
    assembler = PatientReportBundleAssembler(tokenizer=default_tokenizer())
    t0 = time.perf_counter()
    bundle = assembler.assemble(
        reports=reports,
        patient_id=patient_id,
        context_window=args.context_window,
    )
    first_assembly_ms = (time.perf_counter() - t0) * 1000.0

    # 4) Step 4: warm re-runs (prefix-cache analogue — same bundle, deterministic).
    warm_reruns: List[float] = []
    for _ in range(max(0, args.warm_reruns)):
        t0 = time.perf_counter()
        assembler.assemble(
            reports=reports,
            patient_id=patient_id,
            context_window=args.context_window,
        )
        warm_reruns.append((time.perf_counter() - t0) * 1000.0)

    # 5) Step 5: incremental append benchmark (cache hits).
    cache = PatientReportBundleCache(
        context_window=args.context_window,
        cache_dir=out_dir / "_bundle_cache",
    )
    sample_n = max(1, min(20, len(reports) // 50 or 1))
    appended_latencies: List[float] = []
    cache_hits = 0
    for i in range(0, len(reports), max(1, len(reports) // sample_n)):
        r = reports[i]
        t0 = time.perf_counter()
        delta: StatsDelta = cache.append_report(patient_id=patient_id, new_report=r)
        appended_latencies.append((time.perf_counter() - t0) * 1000.0)
        if delta.cache_hit:
            cache_hits += 1
    p95 = (
        sorted(appended_latencies)[int(len(appended_latencies) * 0.95)]
        if appended_latencies
        else 0.0
    )
    avg_cache_hit = (
        (cache_hits / len(appended_latencies)) >= 0.5 if appended_latencies else False
    )

    stats = bundle.stats
    report = _build_report(
        args=args,
        patient_id=patient_id,
        reports=reports,
        unparsed_count=len(ingest_result.unparsed_items),
        warnings_count=len(ingest_result.warnings),
        first_assembly_ms=first_assembly_ms,
        warm_reruns=warm_reruns,
        included_reports=stats.included_count,
        truncated_reports=stats.truncated_reports_count,
        tokens_est=stats.tokens_est,
        timeline_mode=stats.timeline_mode,
        time_break_count=stats.time_break_count,
        incremental_p95_ms=p95,
        incremental_avg_cache_hit=avg_cache_hit,
    )
    report.markdown = _render_markdown(report)
    return report


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=int, default=500, help="≈target total reports (default 500)")
    parser.add_argument("--patients", type=int, default=1, help="# of synthetic patients (default 1)")
    parser.add_argument("--years", type=int, default=10, help="time span in years (default 10)")
    parser.add_argument("--seed", type=int, default=20260711, help="RNG seed")
    parser.add_argument("--warm-reruns", type=int, default=3, help="# of warm re-runs")
    parser.add_argument(
        "--context-window",
        type=int,
        default=128_000,
        help="bundle context_window (default 128_000)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "out",
        help="output directory (default bench/realistic/out)",
    )
    args = parser.parse_args(argv)

    report = run(args)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "realistic_report.json"
    md_path = out_dir / "realistic_report.md"
    json_path.write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    md_path.write_text(report.markdown, encoding="utf-8")

    print(json.dumps(asdict(report), ensure_ascii=False, indent=2, sort_keys=True))
    print(f"\n[run_realistic] wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
