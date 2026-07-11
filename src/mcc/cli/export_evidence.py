"""``mcc export-evidence`` Typer CLI — export a flight-check evidence ZIP.

Usage example::

    mcc export-evidence --patient-id P-0001 \\
        --audit-dir ./data/audit \\
        --out ./data/evidence/P-0001.zip

The CLI reads events from an ``AuditChain`` rooted at ``--audit-dir``
and writes a ZIP containing the canonical evidence-package layout
described in :mod:`mcc.audit.evidence_export`.

If ``--session-id`` is supplied the bundle is restricted to that
session; otherwise all events for the patient across sessions are
included.

The CLI is deliberately **non-network** — it never talks to a database
or an LLM endpoint. Reviewers should be able to run it on a laptop
with just the audit log directory copied over.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

import typer

from ..audit.evidence_export import EvidenceExporter
from ..audit.sm3_chain import AuditChain
from ..config.model_registry import get_registry


app = typer.Typer(
    name="export-evidence",
    help="Export a flight-check evidence ZIP for one patient.",
    no_args_is_help=True,
    add_completion=False,
)


def _resolve_chain(audit_dir: Path) -> AuditChain:
    if not audit_dir.exists():
        raise typer.BadParameter(f"audit directory not found: {audit_dir}")
    return AuditChain(log_dir=audit_dir)


@app.command()
def export(
    patient_id: str = typer.Option(
        ..., "--patient-id", "-p", help="Patient id (required)."
    ),
    out: Path = typer.Option(
        ..., "--out", "-o", help="Output ZIP path."
    ),
    audit_dir: Path = typer.Option(
        Path("./data/audit"),
        "--audit-dir",
        "-a",
        help="Directory holding audit_chain.jsonl + audit_chain.meta.json.",
    ),
    session_id: Optional[str] = typer.Option(
        None,
        "--session-id",
        "-s",
        help="Restrict the bundle to a single clinical session.",
    ),
    diff_points_json: Optional[Path] = typer.Option(
        None,
        "--diff-points",
        help="Optional JSON file containing a list of DiffPoint payloads to embed.",
    ),
    include_model_registry: bool = typer.Option(
        True,
        "--model-registry/--no-model-registry",
        help="Embed the active model + prompt + schema versions in the package.",
    ),
) -> None:
    """Export an evidence ZIP for ``--patient-id``."""
    chain = _resolve_chain(audit_dir)
    diff_points: List[dict] = []
    if diff_points_json is not None:
        if not diff_points_json.exists():
            raise typer.BadParameter(f"diff_points file not found: {diff_points_json}")
        try:
            with diff_points_json.open("r", encoding="utf-8") as f:
                raw = json.load(f)
        except json.JSONDecodeError as exc:
            raise typer.BadParameter(
                f"diff_points file is not valid JSON: {exc}"
            ) from exc
        if isinstance(raw, list):
            diff_points = [e for e in raw if isinstance(e, dict)]
        elif isinstance(raw, dict) and isinstance(raw.get("items"), list):
            diff_points = [e for e in raw["items"] if isinstance(e, dict)]
        else:
            raise typer.BadParameter(
                "diff_points JSON must be a list or {'items': [...]} envelope"
            )

    model_registry = None
    if include_model_registry:
        from dataclasses import asdict as _asdict
        model_registry = _asdict(get_registry().to_snapshot())

    exporter = EvidenceExporter(chain=chain)
    package = exporter.build_package(
        patient_id=patient_id,
        session_id=session_id,
        diff_points=diff_points,
        model_registry=model_registry,
    )
    out_path = exporter.export_zip(package, out)

    typer.echo(
        f"wrote evidence package to {out_path}",
        err=True,
    )
    typer.echo(
        f"patient={patient_id} events={len(package.audit_events)} "
        f"diff_points={len(package.diff_points)} "
        f"llm_outputs={len(package.llm_outputs)} "
        f"verified={package.chain_verification.ok if package.chain_verification else 'n/a'}",
        err=True,
    )
    if package.warnings:
        typer.echo("warnings:", err=True)
        for w in package.warnings:
            typer.echo(f"  - {w}", err=True)


__all__ = ["app"]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())