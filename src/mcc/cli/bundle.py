"""``mcc bundle`` Typer CLI — bundle a patient's reports.

This subcommand is the canonical human-facing entry point for the M2
bundle assembler. It reads JSON-described reports (output of the
ingest pipeline) and emits the assembled bundle to disk — Markdown for
human review, JSON for downstream consumers.

Reads / writes
--------------

* Input: one or more JSON files containing a list of :class:`Report`
  payloads (the JSON form produced by ``Report.model_dump(mode='json')``).
  By default the CLI also reads a directory of such JSON files.
* Output: ``--out`` is a directory; the CLI writes two files:

  * ``<patient>.bundle.md`` — Markdown timeline
  * ``<patient>.bundle.json`` — JSON timeline (stats + anchors + gaps)

The CLI deliberately does **not** talk to a database — keeping it pure
``stdin → stdout`` style makes it trivially scriptable, easy to test,
and obviously auditable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

import typer

from ..bundle import (
    DEFAULT_CONTEXT_WINDOW,
    BundleStats,
    PatientReportBundle,
    PatientReportBundleAssembler,
    TruncatedReportInfo,
)
from ..ingest.schema import Report


app = typer.Typer(
    name="bundle",
    help="Bundle a patient's reports into a long-context timeline.",
    no_args_is_help=True,
    add_completion=False,
)


def _load_reports_from_path(path: Path) -> List[Report]:
    """Load reports from a JSON file or a directory of JSON files."""
    if path.is_dir():
        reports: List[Report] = []
        for p in sorted(path.glob("*.json")):
            reports.extend(_load_reports_from_path(p))
        return reports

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


def _resolve_patient_id(reports: List[Report], override: Optional[str]) -> str:
    if override:
        return override
    pids = sorted({r.patient_id for r in reports})
    if not pids:
        raise typer.BadParameter(
            "no reports supplied and no --patient-id given; cannot infer patient_id"
        )
    if len(pids) > 1:
        typer.echo(
            f"warning: multiple patient_ids found in input ({pids}); "
            "selecting the first deterministically. Pass --patient-id to be explicit.",
            err=True,
        )
    return pids[0]


@app.command()
def bundle(
    patient_id: Optional[str] = typer.Option(
        None,
        "--patient-id",
        "-p",
        help="Patient id; if omitted, inferred from the first report.",
    ),
    context_window: int = typer.Option(
        DEFAULT_CONTEXT_WINDOW,
        "--context-window",
        "-c",
        min=1024,
        help="Token budget for the assembled bundle.",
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
        ...,
        "--out",
        "-o",
        help="Output directory; bundle.md + bundle.json are written here.",
    ),
    save_reports_index: bool = typer.Option(
        False,
        "--save-reports-index/--no-save-reports-index",
        help="Also write a reports_index.json summarising included + truncated reports.",
    ),
) -> None:
    """Assemble a PatientReportBundle from ingested reports."""
    reports = _load_reports_from_path(input)
    pid = _resolve_patient_id(reports, patient_id)

    bundle = PatientReportBundleAssembler().assemble(
        reports, patient_id=pid, context_window=context_window
    )

    out.mkdir(parents=True, exist_ok=True)
    md_path = out / f"{pid}.bundle.md"
    js_path = out / f"{pid}.bundle.json"

    md_path.write_text(bundle.markdown, encoding="utf-8")
    js_path.write_text(
        json.dumps(bundle.json_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if save_reports_index:
        idx_path = out / "reports_index.json"
        idx_path.write_text(
            json.dumps(
                _build_reports_index(bundle),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # Brief summary on stderr (stdout reserved for future piping).
    typer.echo(
        f"wrote {md_path} ({len(bundle.markdown)} chars, "
        f"{bundle.stats.tokens_est} tokens) and {js_path}",
        err=True,
    )
    typer.echo(
        f"patient={pid} reports={bundle.stats.reports_count} "
        f"included={bundle.stats.included_count} "
        f"truncated={bundle.stats.truncated_reports_count} "
        f"time_breaks={bundle.stats.time_break_count}",
        err=True,
    )


def _build_reports_index(bundle: PatientReportBundle) -> dict:
    """Lightweight index useful for orchestrators / audit drill-down."""
    return {
        "patient_id": bundle.patient_id,
        "included": [
            {
                "accession_no": a.accession_no,
                "observed_at": a.observed_at.strftime("%Y-%m-%dT%H:%MZ"),
                "report_type": a.report_type,
                "source_kind": a.source_kind,
                "is_unparsed": a.is_unparsed,
            }
            for a in bundle.anchors
        ],
        "truncated": [
            {
                "accession_no": t.accession_no,
                "observed_at": t.observed_at.strftime("%Y-%m-%dT%H:%MZ"),
                "reason": t.reason,
            }
            for t in bundle.stats.truncated_reports
        ],
    }


__all__ = ["app"]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
