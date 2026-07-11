"""M2 · ``query-inspect`` CLI (T18).

A standalone CLI to manually inspect how the natural-language query
parser would tokenize / segment a clinical question.  Useful for QA,
benchmark construction, and letting clinicians preview the structured
intent before sending a request to ``/search`` or ``/diff``.

Examples
--------

::

    $ mcc query-inspect "近三年空腹血糖变化趋势"
    $ mcc query-inspect "过去 12 个月 CT 肺结节直径" --patient-id P-0001 --json
    $ mcc query-inspect -                  # read from stdin

Implementation note
-------------------

The Typer app sets ``allow_interspersed_args=True`` so that natural
``query-inspect QUERY --json`` argument order (dash-options after the
positional query) is honored by Click 8.x.  Without this, Click refuses
to parse ``--json`` once a positional argument has been consumed.
"""

from __future__ import annotations

import json
import sys
from typing import Optional

import typer

from ..retrieve.query_parser import QueryParser, parse_query


app = typer.Typer(
    name="query-inspect",
    help="Inspect how the NL query parser tokenizes a clinical question.",
    no_args_is_help=False,
    add_completion=False,
    pretty_exceptions_enable=False,
    context_settings={"allow_interspersed_args": True},
)


def _render_human(plan) -> str:
    """Render a QueryPlan in human-readable text (Chinese-leaning)."""
    lines: list[str] = []
    lines.append(f"原始查询 (raw_query):       {plan.raw_query}")
    if plan.patient_id:
        lines.append(f"患者 ID (patient_id):       {plan.patient_id}")
    tw = plan.time_window
    lines.append(
        f"时间窗 (time_window):       start={tw.start.isoformat() if tw.start else 'None'} "
        f"end={tw.end.isoformat() if tw.end else 'None'} label='{tw.label}'"
    )
    if plan.items:
        lines.append("识别到的指标 (items):")
        for m in plan.items:
            lines.append(
                f"  - {m.primary!r:20s}  surface={m.surface!r:14s}  "
                f"offset=[{m.start},{m.end})  category={m.category}"
            )
    else:
        lines.append("识别到的指标 (items):       (none — will fall back to keyword-only)")
    lines.append(f"操作 (op):                  {plan.op.value}")
    if plan.abnormal_kpi:
        lines.append(f"异常 KPI 提示 (kpi):        {plan.abnormal_kpi}")
    lines.append(f"结果上限 (limit):           {plan.limit}")
    flags = plan.flags
    lines.append(
        f"Flags: degraded={flags.degraded}  force_keyword={flags.force_keyword}"
    )
    if plan.warnings:
        lines.append("Warnings:")
        for w in plan.warnings:
            lines.append(f"  ! {w}")
    else:
        lines.append("Warnings:                    (none)")
    return "\n".join(lines)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    query: Optional[str] = typer.Argument(
        None,
        help="自然语言查询（中文/英文）。省略或传 ``-`` 时从 stdin 读取。",
    ),
    patient_id: Optional[str] = typer.Option(
        None,
        "--patient-id",
        "-p",
        help="可选的患者 ID，透传到 QueryPlan.patient_id。",
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="输出 JSON（QueryPlan.to_dict()）而非人类可读文本。",
    ),
) -> None:
    # Stdin path: ``-`` or empty + piped stdin
    text = query
    if text is None or text == "-":
        if not sys.stdin.isatty():
            text = sys.stdin.read()
        else:
            typer.echo(
                "Usage: mcc query-inspect '近三年空腹血糖变化趋势'",
                err=True,
            )
            raise typer.Exit(code=2)
    if text is None:
        typer.echo("empty query", err=True)
        raise typer.Exit(code=2)

    parser = QueryParser()
    plan = parser.parse(text, patient_id=patient_id)

    if as_json:
        typer.echo(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
    else:
        typer.echo(_render_human(plan))

    # Exit non-zero only when no items + no time window — a soft warning.
    if not plan.items and not plan.time_window.label:
        raise typer.Exit(code=1)


__all__ = ["app"]