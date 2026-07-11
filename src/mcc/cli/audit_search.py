"""``mcc audit-search`` Typer CLI — full-text + structured audit search.

T32 brings the same flight-check query view to the terminal that the
audit-search API endpoint exposes to the SPA. Reviewers can search by
patient / session / subtype / outcome / override-decision / time window
and either render a compact table to stdout or dump a JSON/JSON-LD/CSV
file for sharing.

Example::

    mcc audit-search \\
        --audit-dir ./data/audit \\
        --patient-id P-0001 \\
        --subtype override,llm_output \\
        --page 1 --page-size 50 \\
        --format json \\
        --out ./out/search.json

The CLI deliberately uses **no DB / no network**. It walks the on-disk
JSONL audit chain the same way the API does, so what you see on the
terminal is byte-identical to what the SPA would render.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer

from ..audit.search import AuditSearch, AuditSearchQuery
from ..audit.sm3_chain import AuditChain


app = typer.Typer(
    name="audit-search",
    help="Search the audit chain (filters: patient / subtype / outcome / override / time / free-text).",
    no_args_is_help=True,
    add_completion=False,
)


def _resolve_chain(audit_dir: Path) -> AuditChain:
    if not audit_dir.exists():
        raise typer.BadParameter(f"audit directory not found: {audit_dir}")
    return AuditChain(log_dir=audit_dir)


def _split_csv(value: Optional[str]) -> Optional[list[str]]:
    if value is None:
        return None
    parts = [p.strip() for p in value.split(",")]
    parts = [p for p in parts if p]
    return parts or None


def _parse_iso_dt(value: Optional[str], name: str) -> Optional[datetime]:
    if value is None or value == "":
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise typer.BadParameter(
            f"{name}={value!r} is not a valid ISO-8601 timestamp"
        ) from exc


@app.command("query")
def query(
    patient_id: Optional[str] = typer.Option(
        None, "--patient-id", "-p", help="Restrict by patient MPI id."
    ),
    session_id: Optional[str] = typer.Option(
        None, "--session-id", "-s", help="Restrict by clinical session id."
    ),
    subtype: Optional[str] = typer.Option(
        None,
        "--subtype",
        help="Comma-separated subtypes (query/prompt/llm_output/diff/override/ingest/evidence/search/bundle).",
    ),
    outcome: Optional[str] = typer.Option(
        None,
        "--outcome",
        help="Comma-separated outcomes (success/minor/serious/critical).",
    ),
    override_decision: Optional[str] = typer.Option(
        None,
        "--override-decision",
        help="Comma-separated override decisions (accept/amend/reject).",
    ),
    recorded_from: Optional[str] = typer.Option(
        None, "--recorded-from", help="Lower bound (ISO-8601) on recorded_at (inclusive).",
    ),
    recorded_to: Optional[str] = typer.Option(
        None, "--recorded-to", help="Upper bound (ISO-8601) on recorded_at (inclusive).",
    ),
    free_text: Optional[str] = typer.Option(
        None, "--free-text", "-q", help="Free-text substring across action / payload / agent / entity."
    ),
    page: int = typer.Option(1, "--page", min=1, help="1-based page index."),
    page_size: int = typer.Option(
        50, "--page-size", min=1, max=500, help="Page size (1..500)."
    ),
    audit_dir: Path = typer.Option(
        Path("./data/audit"),
        "--audit-dir",
        "-a",
        help="Directory holding audit_chain.jsonl + audit_chain.meta.json.",
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Optional output file path (JSON / JSON-LD / CSV).",
    ),
    fmt: str = typer.Option(
        "json",
        "--format",
        "-f",
        help="Output format: 'json' (default) / 'jsonld' / 'csv' / 'table'.",
    ),
) -> None:
    """Search the audit chain with structured + free-text filters."""
    chain = _resolve_chain(audit_dir)
    search = AuditSearch(chain=chain)
    q = AuditSearchQuery(
        patient_id=patient_id,
        session_id=session_id,
        subtypes=_split_csv(subtype),
        outcomes=_split_csv(outcome),
        override_decisions=_split_csv(override_decision),
        recorded_from=_parse_iso_dt(recorded_from, "--recorded-from"),
        recorded_to=_parse_iso_dt(recorded_to, "--recorded-to"),
        free_text=free_text,
        page=page,
        page_size=page_size,
    )
    result = search.search(q)

    body: str
    if fmt == "jsonld":
        body = json.dumps(result.to_jsonld(), ensure_ascii=False, indent=2)
    elif fmt == "csv":
        body = result.to_csv()
    elif fmt == "table":
        body = _render_table(result)
    else:
        body = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body, encoding="utf-8")
        typer.echo(
            f"wrote {out} (total={result.total}, returned={len(result.events)}, "
            f"page={result.page}/{result.page_count})",
            err=True,
        )
    else:
        typer.echo(body)

    if result.warnings:
        typer.echo("warnings:", err=True)
        for w in result.warnings:
            typer.echo(f"  - {w}", err=True)


def _render_table(result) -> str:
    """Render a compact human-readable table to stdout.

    Columns are kept short so it fits on a narrow terminal; full event
    payloads are dumped via ``--format json --out <file>``.
    """
    lines = [
        f"{'event_id':<24} {'recorded_at':<20} {'subtype':<11} {'outcome':<8} "
        f"{'patient_id':<10} {'session_id':<22} {'action'}",
        "-" * 110,
    ]
    for event in result.events:
        patient = (event.get("patient") or {}).get("patient_id") or ""
        lines.append(
            f"{str(event.get('event_id') or '')[:23]:<24} "
            f"{str(event.get('recorded_at') or '')[:19]:<20} "
            f"{str(event.get('subtype') or ''):<11} "
            f"{str(event.get('outcome') or ''):<8} "
            f"{patient[:9]:<10} "
            f"{str(event.get('session_id') or ''):<22} "
            f"{str(event.get('action') or '')}"
        )
    lines.append("-" * 110)
    lines.append(
        f"total={result.total} page={result.page}/{result.page_count} returned={len(result.events)}"
    )
    if result.warnings:
        lines.append("warnings:")
        for w in result.warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines)


__all__ = ["app", "query"]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
