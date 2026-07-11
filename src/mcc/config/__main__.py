"""``mcc-config-print`` — print the effective runtime configuration.

Used for ops debugging ("why isn't the LLM endpoint pointing where I
expected?") and for flight-check audits ("show me exactly what config
was active when this session was opened").

Usage
-----

    # Human-readable table
    mcc-config-print

    # JSON, for piping to jq / audit logs
    mcc-config-print --json

    # A single group, masking sensitive fields by default
    mcc-config-print --key llm

    # Print WITHOUT masking (e.g. when running offline in an isolated
    # audit room). Prints a red banner so it doesn't get piped anywhere
    # accidentally.
    mcc-config-print --no-mask

The CLI never exits non-zero for "expected" conditions (missing
optional YAML, fallback to defaults); it DOES exit 1 when the
pydantic-settings layer itself refuses to construct — that almost
always means a typo in ``config.yaml`` which the operator must fix.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, Optional

import typer

from mcc.config.settings import (
    Settings,
    get_settings,
    is_sensitive_field,
    reset_settings_for_tests,
)


def _red(value: str) -> str:
    return f"\x1b[31m{value}\x1b[0m"


def _dim(value: str) -> str:
    return f"\x1b[2m{value}\x1b[0m"


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "~"
    if isinstance(value, str) and value == "":
        return '""'
    return str(value)


def _walk(obj: Any, prefix: str = "") -> Dict[str, Any]:
    """Flatten nested dicts into ``{dotted.path: value}`` rows."""
    rows: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                rows.update(_walk(v, path))
            else:
                rows[path] = v
    return rows


def _render_table(rows: Dict[str, Any], *, mask: bool) -> str:
    if not rows:
        return "(empty configuration)"
    width = max(len(p) for p in rows.keys())
    lines: list[str] = []
    for path in sorted(rows.keys()):
        v = rows[path]
        if mask and isinstance(v, str) and is_sensitive_field(path):
            shown = _red("***")
        else:
            shown = _format_scalar(v)
        label = path.ljust(width)
        lines.append(f"{label}  {shown}")
    return "\n".join(lines)


def _run(
    *,
    json_output: bool,
    key: Optional[str],
    no_mask: bool,
    refresh: bool,
) -> None:
    """Pure logic — split out so the Typer ``main`` callback stays trivial."""
    if refresh:
        reset_settings_for_tests()

    try:
        settings: Settings = get_settings()
    except Exception as exc:  # noqa: BLE001 — we want a human-friendly message
        typer.echo(f"error: failed to load settings: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    payload = settings.model_dump() if no_mask else settings.masked_dump()

    if key:
        key_norm = key.strip().lower()
        rows = _walk(payload)
        filtered = {
            path: value
            for path, value in rows.items()
            if path.split(".")[0].lower() == key_norm
        }
        if not filtered:
            typer.echo(
                f"warning: no top-level group matches --key {key!r}", err=True,
            )
        payload = filtered

    if no_mask and not json_output:
        typer.echo(_red("!! WARNING: sensitive fields printed verbatim !!"))
        typer.echo("")

    if json_output:
        # JSON keeps the nested structure intact (operators pipe to jq);
        # the table renderer is the one that flattens to dotted rows.
        if isinstance(payload, dict):
            typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            typer.echo(json.dumps(payload, ensure_ascii=False))
        return

    if isinstance(payload, dict):
        typer.echo(_render_table(_walk(payload), mask=not no_mask))
    else:
        typer.echo(str(payload))

    typer.echo("")
    typer.echo(_dim(f"# active db dsn = {settings.active_db_dsn()}"))


def _typer_main(
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit one JSON object (with sensitive fields masked unless --no-mask).",
    ),
    key: Optional[str] = typer.Option(
        None,
        "--key",
        help="Limit output to a single dotted prefix (e.g. 'llm' or 'audit'). "
             "Case-insensitive; matches on path prefix.",
    ),
    no_mask: bool = typer.Option(
        False,
        "--no-mask",
        help="Print sensitive fields verbatim. Shows a red banner. "
             "Use with care — the output may include API keys.",
    ),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help="Drop the cached singleton and re-read all sources before printing.",
    ),
) -> None:
    """Typer entry point — keep the parameter list here, the logic in ``_run``."""
    _run(
        json_output=json_output,
        key=key,
        no_mask=no_mask,
        refresh=refresh,
    )


# A plain Typer app with the callback registered as the single command.
# We use ``invoke_without_command=True`` so the callback fires whether or
# not the user typed a sub-command name (there are none). This shape
# is friendly to ``typer.testing.CliRunner``.
app = typer.Typer(
    name="mcc-config-print",
    help="Print MedReport Context Correlator's effective runtime configuration.",
    no_args_is_help=False,
    add_completion=False,
    invoke_without_command=True,
)


@app.callback()
def _callback(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="JSON output."),
    key: Optional[str] = typer.Option(None, "--key", help="Filter to a top-level group."),
    no_mask: bool = typer.Option(False, "--no-mask", help="Print sensitive fields verbatim."),
    refresh: bool = typer.Option(False, "--refresh", help="Reset cached settings first."),
) -> None:
    if ctx.invoked_subcommand is not None:
        # No sub-commands defined; this branch is defensive.
        return
    _run(
        json_output=json_output,
        key=key,
        no_mask=no_mask,
        refresh=refresh,
    )


def main() -> None:
    """``console_scripts`` entry point — delegates to the Typer app."""
    sys.exit(app() or 0)


if __name__ == "__main__":
    main()
