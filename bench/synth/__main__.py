"""CLI entry point for the synth generator.

Usage::

    python -m bench.synth \\
        --patients 5 --years 6 \\
        --type-dist lis:0.6,pacs:0.25,fhir:0.15 \\
        --anomaly-rate 0.3 --seed 42 \\
        --out bench/synth/out/

The CLI is deliberately minimal — see :mod:`bench.synth.generator` for the
underlying API used by tests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

from bench.synth.generator import GenerationConfig, SynthReportGenerator


def _parse_type_dist(raw: str) -> Dict[str, float]:
    """Parse a ``key:val,key:val`` string into a dict."""
    if not raw:
        return {"lis": 0.6, "pacs": 0.25, "fhir": 0.15}
    out: Dict[str, float] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                f"--type-dist entry {part!r} is malformed; expected 'key:value'"
            )
        key, value = part.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if key not in {"lis", "pacs", "fhir"}:
            raise ValueError(
                f"--type-dist key {key!r} unknown; expected lis|pacs|fhir"
            )
        try:
            weight = float(value)
        except ValueError as e:
            raise ValueError(f"--type-dist value {value!r} is not a float") from e
        if weight < 0:
            raise ValueError(f"--type-dist value {weight} must be >= 0")
        out[key] = weight
    if not out:
        raise ValueError("--type-dist produced an empty mapping")
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m bench.synth",
        description="Generate synthetic medical reports for MCC benchmarks (T36).",
    )
    p.add_argument(
        "--patients",
        type=int,
        default=5,
        help="Number of synthetic patients (default: 5).",
    )
    p.add_argument(
        "--years",
        type=int,
        default=6,
        help="Time span per patient in years (default: 6).",
    )
    p.add_argument(
        "--type-dist",
        type=str,
        default="lis:0.6,pacs:0.25,fhir:0.15",
        help="Report type distribution as 'lis:0.6,pacs:0.25,fhir:0.15' (default).",
    )
    p.add_argument(
        "--anomaly-rate",
        type=float,
        default=0.30,
        help="Probability that any single item is abnormal (default: 0.30).",
    )
    p.add_argument(
        "--avg-interval-days",
        type=int,
        default=60,
        help="Average days between consecutive reports (default: 60).",
    )
    p.add_argument(
        "--inject-unit-change-rate",
        type=float,
        default=0.05,
        help="Probability of injecting a unit-change between reports (default: 0.05).",
    )
    p.add_argument(
        "--inject-ref-drift-rate",
        type=float,
        default=0.05,
        help="Probability of injecting a ref-range drift (default: 0.05).",
    )
    p.add_argument(
        "--inject-missing-value-rate",
        type=float,
        default=0.03,
        help="Probability of injecting a missing OBX-5 (default: 0.03).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=20240715,
        help="Deterministic seed (default: 20240715).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("bench/synth/out"),
        help="Output directory (default: bench/synth/out).",
    )
    p.add_argument(
        "--no-sidecars",
        action="store_true",
        help="Skip writing per-report <name>.expected.json sidecars.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output (still writes summary to stderr).",
    )
    return p


def main(argv: Tuple[str, ...] = ()) -> int:
    args = _build_parser().parse_args(argv)

    try:
        type_dist = _parse_type_dist(args.type_dist)
    except ValueError as e:
        print(f"[bench.synth] error: {e}", file=sys.stderr)
        return 2

    config = GenerationConfig(
        n_patients=args.patients,
        n_years=args.years,
        type_dist=type_dist,
        anomaly_rate=args.anomaly_rate,
        seed=args.seed,
        avg_interval_days=args.avg_interval_days,
        inject_unit_change_rate=args.inject_unit_change_rate,
        inject_ref_drift_rate=args.inject_ref_drift_rate,
        inject_missing_value_rate=args.inject_missing_value_rate,
        write_per_report_sidecars=not args.no_sidecars,
    )

    generator = SynthReportGenerator(config)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = generator.generate(out_dir)

    summary = {
        "out_dir": str(out_dir),
        "n_patients": len(dataset.patients),
        "report_count": dataset.report_count,
        "total_expected_diff_points": dataset.total_expected_diff_points,
        "total_expected_change_points": dataset.total_expected_change_points,
        "source_kind_distribution": SynthReportGenerator._source_kind_distribution(dataset),
        "manifest_path": str(dataset.manifest_path) if dataset.manifest_path else None,
    }

    if not args.quiet:
        print(
            f"[bench.synth] wrote {dataset.report_count} reports for "
            f"{len(dataset.patients)} patients under {out_dir}/",
            file=sys.stderr,
        )
        print(
            f"[bench.synth] expected diff_points={dataset.total_expected_diff_points} "
            f"change_points={dataset.total_expected_change_points}",
            file=sys.stderr,
        )
        print(
            f"[bench.synth] manifest: {dataset.manifest_path}",
            file=sys.stderr,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    raise SystemExit(main(sys.argv[1:]))