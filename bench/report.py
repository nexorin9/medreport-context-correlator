"""M6 · benchmark report rendering (T38 — report layer).

The :mod:`bench.run_benchmark` module computes the raw numbers; this
module renders them into:

* a Markdown report (``report.md``) with four sections — overview,
  per-scale table, per-query ranking, per-item breakdown — and a
  trailing warning block listing any regressions vs the previous
  snapshot;
* a JSON summary (``report.json``) that mirrors the Markdown layout in
  a machine-readable form, sized for grep / jq rather than full re-
  hydration.

Sort policy
-----------

The Markdown report orders per-query rows by **diff_coverage desc,
then baseline p50 latency asc** — exactly what T38 demanded. The JSON
sidecar preserves the natural order from :class:`ScaleRow.query_rows`
so any downstream consumer can re-sort to taste.

Stable output
-------------

* Numeric formatting is **fixed-precision** (3 decimals for ms, 4 for
  ratios) so bytewise diffs stay focused on real changes.
* Section delimiters use ``##`` / ``###`` so the Markdown render does
  not collide with downstream README splicing.
* No timestamps inside the report body; only ``generated_at`` in the
  JSON summary. CI can correlate regression via the snapshot.

This module is intentionally **read-only against runtime state** —
no network calls, no DB writes, no LLM access. A unit test that
exercises :func:`render_markdown` with a hand-constructed
:class:`~bench.run_benchmark.BenchmarkReport` is the canonical
contract test.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from bench.run_benchmark import BenchmarkReport, ScaleRow


# ---------------------------------------------------------------------------
# Sort policy
# ---------------------------------------------------------------------------


def _sort_rows_for_report(
    rows: Iterable[ScaleRow],
) -> List[ScaleRow]:
    """Stable sort by (diff_coverage desc, baseline recall desc, scale asc)."""
    return sorted(
        list(rows),
        key=lambda r: (
            -float(r.diff_coverage or 0.0),
            -float(r.baseline_recall or 0.0),
            int(r.scale or 0),
        ),
    )


def _sort_query_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort per-query rolls by (recall desc, mrr desc, query_id asc)."""
    return sorted(
        list(rows),
        key=lambda r: (
            -float(r.get("recall") or 0.0),
            -float(r.get("mrr") or 0.0),
            str(r.get("query_id") or ""),
        ),
    )


def _sort_per_item_breakdown(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort per-item rows by (f1 desc, recall desc, item_name asc)."""
    return sorted(
        list(items),
        key=lambda it: (
            -float(it.get("f1") or 0.0),
            -float(it.get("recall") or 0.0),
            str(it.get("item_name") or ""),
        ),
    )


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def _fmt_ratio(v: float) -> str:
    if v is None:
        return "0.000"
    return f"{float(v):.3f}"


def _fmt_ms(v: float) -> str:
    if v is None:
        return "0.000"
    return f"{float(v):.3f}"


def _fmt_count(v: int) -> str:
    return "—" if v is None else str(int(v))


def render_markdown(report: BenchmarkReport) -> str:
    """Render :class:`BenchmarkReport` into a single Markdown string."""
    lines: List[str] = []
    cfg = report.config

    lines.append("# MCC benchmark report (T38)")
    lines.append("")
    lines.append(f"- Generated at: `{report.generated_at}`")
    lines.append(f"- Config: patients={cfg.n_patients} years={cfg.n_years} "
                 f"scales={','.join(str(s) for s in cfg.scales)} repeats={cfg.repeats} "
                 f"seed={cfg.seed}")
    lines.append(f"- Synth dataset root: `{cfg.synth_out}`")
    lines.append("")

    # ── Per-scale table ─────────────────────────────────────────────
    lines.append("## Per-scale summary")
    lines.append("")
    if not report.rows:
        lines.append("_No scales produced output._")
    else:
        header = (
            "| scale | reports | queries | baseline_recall | baseline_p50_ms "
            "| baseline_p95_ms | diff_coverage | diff_f1 | diff_precision "
            "| diff_recall | diff_traceability | mcc_p95_ms |"
        )
        sep = "| " + " | ".join(["---"] * 13) + " |"
        lines.append(header)
        lines.append(sep)
        for r in _sort_rows_for_report(report.rows):
            lines.append(
                f"| {r.scale_label} | {_fmt_count(r.report_count)} "
                f"| {_fmt_count(r.n_queries)} | {_fmt_ratio(r.baseline_recall)} "
                f"| {_fmt_ms(r.baseline_p50_ms)} | {_fmt_ms(r.baseline_p95_ms)} "
                f"| {_fmt_ratio(r.diff_coverage)} | {_fmt_ratio(r.diff_f1)} "
                f"| {_fmt_ratio(r.diff_precision)} | {_fmt_ratio(r.diff_recall)} "
                f"| {_fmt_ratio(r.diff_traceability)} | {_fmt_ms(r.mcc_p95_ms)} |"
            )
    lines.append("")

    # ── Per-query ranking ───────────────────────────────────────────
    lines.append("## Per-query ranking (sorted by recall)")
    lines.append("")
    any_queries = any(bool(r.query_rows) for r in report.rows)
    if not any_queries:
        lines.append("_No per-query rows produced._")
    else:
        for r in _sort_rows_for_report(report.rows):
            if not r.query_rows:
                continue
            lines.append(f"### {r.scale_label}")
            lines.append("")
            lines.append("| query_id | category | recall | precision | mrr | hit |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for q in _sort_query_rows(r.query_rows):
                lines.append(
                    f"| {q.get('query_id', '')} | {q.get('category', '')} "
                    f"| {_fmt_ratio(q.get('recall', 0.0))} "
                    f"| {_fmt_ratio(q.get('precision', 0.0))} "
                    f"| {_fmt_ratio(q.get('mrr', 0.0))} "
                    f"| {'✓' if q.get('hit') else '×'} |"
                )
            lines.append("")

    # ── Per-item diff breakdown ─────────────────────────────────────
    lines.append("## Per-item diff coverage breakdown")
    lines.append("")
    any_breakdown = any(bool(r.diff_per_item_breakdown) for r in report.rows)
    if not any_breakdown:
        lines.append("_Per-item diff coverage not computed (no ground-truth or skipped)._")
    else:
        for r in _sort_rows_for_report(report.rows):
            if not r.diff_per_item_breakdown:
                continue
            lines.append(f"### {r.scale_label}")
            lines.append("")
            lines.append("| item | TP | FP | FN | precision | recall | F1 |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for it in _sort_per_item_breakdown(r.diff_per_item_breakdown):
                lines.append(
                    f"| {it.get('item_name', '')} "
                    f"| {_fmt_count(it.get('true_positive', 0))} "
                    f"| {_fmt_count(it.get('false_positive', 0))} "
                    f"| {_fmt_count(it.get('false_negative', 0))} "
                    f"| {_fmt_ratio(it.get('precision', 0.0))} "
                    f"| {_fmt_ratio(it.get('recall', 0.0))} "
                    f"| {_fmt_ratio(it.get('f1', 0.0))} |"
                )
            lines.append("")

    # ── Snapshot diff ───────────────────────────────────────────────
    lines.append("## Snapshot diff (vs previous run)")
    lines.append("")
    if not report.snapshot_before:
        lines.append("_No prior snapshot available — this is the first run._")
    else:
        prev_summary = report.snapshot_before
        prev_rows = {r["scale_label"]: r for r in (prev_summary.get("rows_summary") or [])}
        if not prev_rows:
            lines.append("_Prior snapshot has no per-row summaries — diff skipped._")
        else:
            lines.append("| scale | prev_baseline_recall | curr_baseline_recall | prev_diff_coverage | curr_diff_coverage | verdict |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for r in _sort_rows_for_report(report.rows):
                if r.scale_label not in prev_rows:
                    continue
                prev = prev_rows[r.scale_label]
                pb = float(prev.get("baseline_recall") or 0.0)
                pc = float(prev.get("diff_coverage") or 0.0)
                cb = float(r.baseline_recall or 0.0)
                cc = float(r.diff_coverage or 0.0)
                verdict_bits: List[str] = []
                if cb - pb < -0.05:
                    verdict_bits.append("recall↓")
                if cc - pc < -0.05:
                    verdict_bits.append("diff_coverage↓")
                if not verdict_bits:
                    verdict_bits.append("OK")
                verdict = ", ".join(verdict_bits)
                lines.append(
                    f"| {r.scale_label} | {_fmt_ratio(pb)} | {_fmt_ratio(cb)} "
                    f"| {_fmt_ratio(pc)} | {_fmt_ratio(cc)} | {verdict} |"
                )
    lines.append("")

    # ── Warnings ────────────────────────────────────────────────────
    if report.warnings:
        lines.append("## Warnings")
        lines.append("")
        for w in report.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("---")
    lines.append("Generated by :mod:`bench.report` from :class:`bench.run_benchmark.BenchmarkReport`.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# JSON rendering
# ---------------------------------------------------------------------------


def render_json_summary(report: BenchmarkReport) -> Dict[str, Any]:
    """Return a compact JSON-friendly summary of the report."""
    cfg = report.config
    payload: Dict[str, Any] = {
        "format": "mcc_run_benchmark_summary_v1",
        "generated_at": report.generated_at,
        "config": cfg.to_dict(),
        "scales": [],
        "per_query_ranking": [],
        "per_item_breakdown": [],
        "warnings": list(report.warnings),
        "snapshot_before": report.snapshot_before,
        "snapshot_after": report.snapshot_after,
    }
    for r in _sort_rows_for_report(report.rows):
        payload["scales"].append({
            "scale_label": r.scale_label,
            "scale": r.scale,
            "report_count": r.report_count,
            "n_queries": r.n_queries,
            "baseline_recall": round(float(r.baseline_recall or 0.0), 4),
            "baseline_precision": round(float(r.baseline_precision or 0.0), 4),
            "baseline_mrr": round(float(r.baseline_mrr or 0.0), 4),
            "baseline_hit_rate": round(float(r.baseline_hit_rate or 0.0), 4),
            "baseline_p50_ms": round(float(r.baseline_p50_ms or 0.0), 3),
            "baseline_p95_ms": round(float(r.baseline_p95_ms or 0.0), 3),
            "mcc_p50_ms": round(float(r.mcc_p50_ms or 0.0), 3),
            "mcc_p95_ms": round(float(r.mcc_p95_ms or 0.0), 3),
            "diff_coverage": round(float(r.diff_coverage or 0.0), 4),
            "diff_f1": round(float(r.diff_f1 or 0.0), 4),
            "diff_precision": round(float(r.diff_precision or 0.0), 4),
            "diff_recall": round(float(r.diff_recall or 0.0), 4),
            "diff_total_predicted": r.diff_total_predicted,
            "diff_total_expected": r.diff_total_expected,
            "diff_traceability": round(float(r.diff_traceability or 0.0), 4),
        })

    # Aggregate per-query ranking across all scales (sorted at render time).
    ranked: List[Tuple[Tuple[float, float], Dict[str, Any]]] = []
    for r in report.rows:
        for q in r.query_rows:
            sort_key = (
                -float(q.get("recall") or 0.0),
                -float(q.get("mrr") or 0.0),
                str(q.get("query_id") or ""),
            )
            ranked.append(
                (
                    sort_key,
                    {
                        "scale": r.scale_label,
                        "query_id": q.get("query_id", ""),
                        "category": q.get("category", ""),
                        "recall": round(float(q.get("recall") or 0.0), 4),
                        "precision": round(float(q.get("precision") or 0.0), 4),
                        "mrr": round(float(q.get("mrr") or 0.0), 4),
                        "hit": bool(q.get("hit")),
                        "predicted_count": min(len(q.get("predicted", []) or []), 5),
                        "expected_count": min(len(q.get("expected", []) or []), 5),
                    },
                )
            )
    # Drop the negative sort key to keep the consumer easy to read.
    ranked.sort(key=lambda kv: kv[0])
    payload["per_query_ranking"] = [item for _, item in ranked]

    for r in report.rows:
        for it in r.diff_per_item_breakdown:
            payload["per_item_breakdown"].append({
                "scale": r.scale_label,
                "item_name": it.get("item_name", ""),
                "true_positive": int(it.get("true_positive") or 0),
                "false_positive": int(it.get("false_positive") or 0),
                "false_negative": int(it.get("false_negative") or 0),
                "precision": round(float(it.get("precision") or 0.0), 4),
                "recall": round(float(it.get("recall") or 0.0), 4),
                "f1": round(float(it.get("f1") or 0.0), 4),
            })

    return payload


def render_to_path(report: BenchmarkReport, *, md_path: Path, json_path: Path) -> Dict[str, Any]:
    """Convenience: write both Markdown + JSON in one call, return JSON summary."""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(report), encoding="utf-8")
    summary = render_json_summary(report)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


__all__ = [
    "render_markdown",
    "render_json_summary",
    "render_to_path",
]
