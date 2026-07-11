"""``mcc bundle bundle-append`` / ``mcc bundle-append`` Typer CLI (T25).

Incrementally append one report to a patient's cached bundle without
re-running the full assembler. Useful for hospital streams where one
FHIR subscription delivers one report at a time.

This command is intentionally split from :mod:`mcc.cli.bundle` into
its own Typer sub-app so the original ``bundle`` CLI remains a
single-command Typer app (preserves T6 / T13 / T25 backward
compatibility with ``runner.invoke(bundle_cli, [...])``).

Top-level entry points:

* ``mcc bundle-append --patient-id ... --report ...``  (registered in cli/main.py)
* ``mcc bundle bundle-append --patient-id ... --report ...`` (mounted under the bundle subcommand)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

import typer

from ..bundle import DEFAULT_CONTEXT_WINDOW
from ..bundle.incremental import PatientReportBundleCache
from ..ingest.schema import Report
from .bundle import _load_reports_from_path


app = typer.Typer(
    name="bundle-append",
    help="Incrementally append a single report to the cached bundle (T25).",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def bundle_append(
    patient_id: str = typer.Option(
        ...,
        "--patient-id",
        "-p",
        help="Patient id (must match --report's patient_id).",
    ),
    report: Path = typer.Option(
        ...,
        "--report",
        "-r",
        exists=True,
        readable=True,
        help="Path to a JSON file containing a single Report payload.",
    ),
    cache_dir: Path = typer.Option(
        Path("./data/bundle_cache"),
        "--cache-dir",
        help="Directory holding the persistent bundle cache.",
    ),
    context_window: int = typer.Option(
        DEFAULT_CONTEXT_WINDOW,
        "--context-window",
        "-c",
        min=1024,
        help="Token budget; if it differs from the cached one the cache is rebuilt.",
    ),
    report_lookup_dir: Optional[Path] = typer.Option(
        None,
        "--report-lookup-dir",
        help="Optional directory of pre-existing Report JSON files; used as "
        "the source of truth for cold-cache rebuilds.",
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Optional path to write the StatsDelta JSON to.",
    ),
) -> None:
    """Incrementally append a single report to the cached bundle (T25).

    Avoids re-running the full bundle assembly on every event after the
    first. The cache lives on disk under ``--cache-dir`` so the operation
    survives process restarts.
    """
    with report.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise typer.BadParameter(
            f"--report must be a JSON object; got {type(payload).__name__}"
        )
    if payload.get("patient_id") not in (None, patient_id):
        raise typer.BadParameter(
            f"report.patient_id ({payload.get('patient_id')!r}) does not "
            f"match --patient-id ({patient_id!r})"
        )
    payload["patient_id"] = patient_id
    new_report = Report.model_validate(payload)

    lookup_reports: List[Report] = []
    if report_lookup_dir is not None and report_lookup_dir.exists():
        lookup_reports = _load_reports_from_path(report_lookup_dir)
        lookup_reports = [
            r
            for r in lookup_reports
            if not (
                r.patient_id == new_report.patient_id
                and r.accession_no == new_report.accession_no
                and r.observed_at == new_report.observed_at
            )
        ]

    def _lookup(pid: str) -> List[Report]:
        return list(lookup_reports)

    cache = PatientReportBundleCache(cache_dir=cache_dir, context_window=context_window)
    cache.warm_from_disk()

    delta = cache.append_report(
        patient_id,
        new_report,
        report_lookup=_lookup,
        context_window=context_window,
    )

    payload_out = delta.to_dict()
    typer.echo(json.dumps(payload_out, ensure_ascii=False, indent=2))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(payload_out, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        typer.echo(f"wrote {out}", err=True)


__all__ = ["app"]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())