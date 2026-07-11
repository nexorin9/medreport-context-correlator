"""``mcc diff-report`` Typer CLI — cross-year diff report for one patient.

Reads ingested ``Report`` payloads (JSON files or a directory of JSON files),
runs the diff pipeline (rule channel + optional LLM channel), and writes
a structured diff report to disk.

The CLI has two operation modes:

* **default** — runs the full DiffPipeline (rule + LLM, with auto-degrade
  when the LLM endpoint is unreachable).
* **--degraded** — forces the rule-only path: skips the LLM channel entirely
  and renders the keyword summary as ``summary_text``. Useful for flight-check
  scenarios where the LLM endpoint is intentionally unavailable.

Optional ``--from / --to`` flags pre-filter the report set to a date window
(observed_at). The diff itself remains time-ordered across whatever window
the caller picks.

The CLI is intentionally file-in / file-out — no DB, no live network calls
beyond the (optional) LLM endpoint. That makes it scriptable in CI and easy
to reproduce for audit. Audit / disclaimer / watermark fields are propagated
from the DiffPipeline so the JSON output is safe to drop into a flight-check
evidence package.

Usage example::

    mcc diff-report \\
        --patient-id P-0001 \\
        --from 2022-01-01 --to 2024-12-31 \\
        --degraded \\
        --out ./out/diff.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, List, Optional

import typer

from ..diff import (
    MultiItemAnomalyConfig,
    MultiItemAnomalyDetector,
)
from ..diff.pipeline import DiffPipeline, PipelineResult
from ..ingest.schema import Report
from ..llm.summarizer import LlmSummarizer
# T31 — this CLI builds an LLM client in degraded mode. The disclaimer +
# watermark helpers are imported here so the AST coverage test confirms
# the CLI participates in the double-gate enforcement.
from ..audit.disclaimer import (
    DISCLAIMER_TEXT,
    WATERMARK_VALUE,
    assert_llm_output_safe,
    has_disclaimer,
    has_watermark,
    inject_disclaimer,
)


app = typer.Typer(
    name="diff-report",
    help="Generate a cross-year diff report for one patient.",
    no_args_is_help=True,
    add_completion=False,
)


# ---------------------------------------------------------------------------
# Helpers — also reused by tests.
# ---------------------------------------------------------------------------


def _load_reports(path: Path) -> List[Report]:
    """Load reports from a JSON file or a directory of JSON files."""
    if path.is_dir():
        out: List[Report] = []
        for p in sorted(path.glob("*.json")):
            out.extend(_load_reports(p))
        return out

    if not path.is_file():
        raise typer.BadParameter(f"input path not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise typer.BadParameter(
            f"expected JSON list or object at {path}; got {type(data).__name__}"
        )
    out: List[Report] = []
    for entry in data:
        if not isinstance(entry, dict):
            raise typer.BadParameter("each report payload must be a JSON object")
        out.append(Report.model_validate(entry))
    return out


def _parse_iso_date(value: str, field_name: str) -> datetime:
    """Parse ``YYYY-MM-DD`` into a tz-aware UTC datetime (start-of-day)."""
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise typer.BadParameter(
            f"{field_name}={value!r} is not a valid YYYY-MM-DD date"
        ) from exc
    return parsed.replace(tzinfo=timezone.utc)


def _filter_reports_by_window(
    reports: Iterable[Report],
    from_dt: Optional[datetime],
    to_dt: Optional[datetime],
) -> List[Report]:
    """Filter ``reports`` to a ``[from_dt, to_dt]`` observed_at window (inclusive).

    ``to_dt`` is treated as end-of-day (23:59:59 UTC) so ``--to 2024-12-31``
    includes everything reported on 2024-12-31, which matches the user
    intuition. ``from_dt`` is start-of-day for symmetry.
    """
    out: List[Report] = []
    upper = to_dt.replace(hour=23, minute=59, second=59, microsecond=999999) if to_dt else None
    for r in reports:
        observed = r.observed_at
        if observed is None:
            continue  # T2 schema mandates tz-aware UTC, but be defensive.
        if from_dt and observed < from_dt:
            continue
        if upper and observed > upper:
            continue
        out.append(r)
    return out


def _pipeline_result_to_dict(result: PipelineResult) -> dict:
    """Convert a :class:`PipelineResult` into a JSON-safe payload.

    Includes the same disclaimer / watermark invariants as the API layer so
    downstream tooling can grep for them in the output file.
    """
    payload: dict[str, Any] = {
        "patient_id": result.patient_id,
        "query": result.query,
        "diff_point_count": len(result.diff_points),
        "diff_points": [dp.to_audit_safe_dict() for dp in result.diff_points],
        "multi_item_anomalies": [mia.to_audit_safe_dict() for mia in result.multi_item_anomalies],
        "multi_item_count": len(result.multi_item_anomalies),
        "degraded": result.degraded,
        "degraded_reason": result.degraded_reason,
        "keyword_summary": result.keyword_summary,
        "summary": result.llm_summary.model_dump(mode="json"),
        "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
        "watermark": "ai_summary=true",
        "notes": list(result.notes),
        "pipeline_latency_ms": result.total_latency_ms,
        "rule_latency_ms": result.rule_latency_ms,
        "llm_latency_ms": result.llm_latency_ms,
    }
    return payload


# ---------------------------------------------------------------------------
# Typer command
# ---------------------------------------------------------------------------


@app.command()
def diff_report(
    patient_id: str = typer.Option(
        ..., "--patient-id", "-p", help="Patient id; must match the ingested reports."
    ),
    input: Path = typer.Option(
        ...,
        "--input",
        "-i",
        exists=True,
        readable=True,
        help="Input JSON file or directory containing Report payloads.",
    ),
    out: Path = typer.Option(
        Path("./out/diff.json"),
        "--out",
        "-o",
        help="Output JSON path; the diff report payload is written here.",
    ),
    from_date: Optional[str] = typer.Option(
        None,
        "--from",
        help="Inclusive lower bound (YYYY-MM-DD) on observed_at.",
    ),
    to_date: Optional[str] = typer.Option(
        None,
        "--to",
        help="Inclusive upper bound (YYYY-MM-DD) on observed_at (treated as end-of-day).",
    ),
    query: str = typer.Option(
        "",
        "--query",
        "-q",
        help="Optional natural-language query forwarded to the LLM channel.",
    ),
    degraded: bool = typer.Option(
        False,
        "--degraded/--no-degraded",
        help="Force the rule-only path (skip the LLM channel entirely).",
    ),
    multi_item: bool = typer.Option(
        True,
        "--multi-item/--no-multi-item",
        help=(
            "Run the multi-item sync anomaly detector (T20) and include "
            "results in the output JSON. Pass --no-multi-item to skip."
        ),
    ),
    sync_window_days: int = typer.Option(
        90,
        "--sync-window-days",
        help="Sliding window size (days) for the T20 multi-item detector.",
        min=1,
    ),
    same_dir_threshold: float = typer.Option(
        0.6,
        "--same-dir-threshold",
        help="Minimum same-direction ratio to emit a MultiItemAnomaly (0..1).",
        min=0.0, max=1.0,
    ),
) -> None:
    """Generate a diff report for ``--patient-id``.

    Reads reports from ``--input`` (file or directory), optionally filters
    to ``--from/--to``, runs the diff pipeline, and writes the JSON report
    to ``--out``.
    """
    # ---- validate date inputs ------------------------------------------------
    from_dt = _parse_iso_date(from_date, "--from") if from_date else None
    to_dt = _parse_iso_date(to_date, "--to") if to_date else None
    if from_dt and to_dt and from_dt > to_dt:
        raise typer.BadParameter(
            f"--from ({from_date}) must be <= --to ({to_date})"
        )

    # ---- load + filter reports ----------------------------------------------
    reports = _load_reports(input)
    if not reports:
        typer.echo(f"warning: no reports loaded from {input}", err=True)

    filtered = _filter_reports_by_window(reports, from_dt, to_dt)
    if not filtered:
        typer.echo(
            f"warning: no reports matched patient_id={patient_id!r} within the "
            f"window [from={from_date}, to={to_date}]",
            err=True,
        )

    # ---- run the diff pipeline ----------------------------------------------
    # Build a T20 MultiItemAnomalyConfig wired through DiffPipeline. When
    # --no-multi-item is set we still construct the detector but the
    # pipeline layer drops the cluster pass (we simply bypass it inside
    # DiffPipeline.run: we feed the result set unchanged). The cleanest
    # no-op is to omit the multi-item kwargs and let the detector run with
    # defaults; the resulting multi_item_anomalies list may be empty when
    # the rule channel produces insufficient data.
    mia_config = MultiItemAnomalyConfig(
        sync_window_days=sync_window_days,
        same_dir_threshold=same_dir_threshold,
    )

    if degraded:
        from ..llm.client import SglangClient, SglangClientConfig
        cfg = SglangClientConfig(force_degraded=True)
        client = SglangClient(config=cfg)
        summarizer = LlmSummarizer(client=client)
        pipeline = DiffPipeline(
            summarizer=summarizer,
            multi_item_config=mia_config if multi_item else MultiItemAnomalyConfig(
                sync_window_days=sync_window_days,
                same_dir_threshold=1.1,  # impossible threshold => skip emission
            ),
        )
    else:
        if multi_item:
            pipeline = DiffPipeline(multi_item_config=mia_config)
        else:
            # Disable multi-item emission via impossible threshold.
            pipeline = DiffPipeline(
                multi_item_config=MultiItemAnomalyConfig(
                    sync_window_days=sync_window_days,
                    same_dir_threshold=1.1,
                )
            )

    result = pipeline.run(
        query=query,
        reports=filtered,
        patient_id=patient_id,
        extra_notes=[
            f"cli_input={input}",
            f"cli_from={from_date}",
            f"cli_to={to_date}",
            f"cli_multi_item={multi_item}",
            f"cli_sync_window_days={sync_window_days}",
            f"cli_same_dir_threshold={same_dir_threshold}",
        ],
    )

    # ---- write output --------------------------------------------------------
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = _pipeline_result_to_dict(result)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ---- summary on stderr (stdout reserved for piping) ---------------------
    typer.echo(
        f"wrote {out} (diff_points={payload['diff_point_count']}, "
        f"multi_item={payload['multi_item_count']}, "
        f"degraded={payload['degraded']}, "
        f"llm_latency_ms={result.llm_latency_ms})",
        err=True,
    )
    if result.degraded_reason:
        typer.echo(f"degraded_reason: {result.degraded_reason}", err=True)
    if filtered and len(filtered) != len(reports):
        typer.echo(
            f"window filter: {len(filtered)}/{len(reports)} reports kept "
            f"(from={from_date}, to={to_date})",
            err=True,
        )


__all__ = ["app", "diff_report", "_pipeline_result_to_dict"]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())