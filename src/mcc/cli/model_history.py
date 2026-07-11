"""``mcc model-history`` Typer CLI — model / prompt / schema version audit (T33).

This CLI is the on-disk companion to the ``/audit/model-diff`` HTTP route.
It answers the flight-check question "which exact model + prompt + schema
produced this answer?" by:

1. Walking the append-only :class:`ModelRegistry` version-history ledger.
2. Filtering audit events from the SM3 chain by their ``policy`` triple.
3. Diffing two versions (or two audit-event snapshots) and rendering a
   structured report (table / JSON / Markdown) so the reviewer can paste
   the result into a flight-check log.

Examples
--------

List every recorded version flip (JSON, default)::

    mcc model-history list --registry-snapshot ./out/registry.json

Diff the prompt-template versions for two sessions::

    mcc model-history diff \\
        --audit-dir ./data/audit \\
        --left-session S-A --right-session S-B \\
        --format table

Find the model that was active on a specific date (ISO-8601 UTC)::

    mcc model-history find --at 2026-07-01T00:00:00Z
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer

from ..audit.search import AuditSearch, AuditSearchQuery
from ..audit.sm3_chain import AuditChain
from ..config.model_registry import ModelRegistry, get_registry


app = typer.Typer(
    name="model-history",
    help=(
        "Inspect model / prompt-template / output-schema version history; "
        "diff two sessions to see exactly which version triple produced "
        "each LLM answer."
    ),
    no_args_is_help=True,
    add_completion=False,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_chain(audit_dir: Path) -> AuditChain:
    if not audit_dir.exists():
        raise typer.BadParameter(f"audit directory not found: {audit_dir}")
    return AuditChain(log_dir=audit_dir)


def _resolve_registry(registry_snapshot: Optional[Path]) -> ModelRegistry:
    """Return the process-wide registry (optionally primed from a snapshot).

    If ``registry_snapshot`` points to an existing JSON file (e.g. a dump
    captured by ``mcc model-history dump``), we register every model it
    declares before the rest of the CLI runs. This lets a reviewer
    reconstruct the registry state offline.
    """
    registry = get_registry()
    if registry_snapshot is not None and registry_snapshot.exists():
        try:
            payload = json.loads(registry_snapshot.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise typer.BadParameter(
                f"registry snapshot is not valid JSON: {exc}"
            ) from exc
        for model in payload.get("models", []) or []:
            try:
                from ..config.model_registry import ModelSpec
                registry.register(
                    ModelSpec(
                        name=str(model.get("name", "")),
                        endpoint_kind=str(model.get("endpoint_kind", "primary")),
                        endpoint=model.get("endpoint"),
                        prompt_template_version=str(
                            model.get("prompt_template_version", "v1.0.0")
                        ),
                        output_schema_version=str(
                            model.get("output_schema_version", "v1.0.0")
                        ),
                        expected_token_usage=int(
                            model.get("expected_token_usage", 4096) or 4096
                        ),
                        quantization=model.get("quantization"),
                        description=str(model.get("description", "")),
                        model_version=model.get("model_version"),
                    )
                )
            except Exception as exc:  # pragma: no cover — defensive
                typer.echo(
                    f"warning: skipped malformed registry entry {model!r}: {exc}",
                    err=True,
                )
    return registry


def _session_events(chain: AuditChain, session_id: str) -> List[Any]:
    """Return every event attached to ``session_id``, in chain order."""
    out: List[Any] = []
    for event in chain.iter_events():
        if event.session_id == session_id:
            out.append(event)
    return out


def _diff_events(left: List[Any], right: List[Any]) -> Dict[str, Any]:
    """Compare two ``session`` lists and produce a version-diff report.

    The report has three sections:

    * ``policy`` — the version triple on the leftmost and rightmost LLM
      events of each session.
    * ``diff_points`` — set-difference over (event_id, chunk_id) pairs so
      the reviewer can see which evidence was available on each side.
    * ``prompt_outputs`` — side-by-side ``summary_text`` of the LLM
      outputs (truncated for readability).
    """
    left_llm = [e for e in left if getattr(e, "subtype", None) and e.subtype.value == "llm_output"]
    right_llm = [e for e in right if getattr(e, "subtype", None) and e.subtype.value == "llm_output"]

    def _policy_summary(events: List[Any]) -> Dict[str, Any]:
        if not events:
            return {"count": 0}
        first, last = events[0], events[-1]
        return {
            "count": len(events),
            "first_event_id": first.event_id,
            "last_event_id": last.event_id,
            "model_name": getattr(first.policy, "model_name", None) if first.policy else None,
            "model_version": getattr(first.policy, "model_version", None) if first.policy else None,
            "prompt_template_version": getattr(first.policy, "prompt_template_version", None) if first.policy else None,
            "output_schema_version": getattr(first.policy, "output_schema_version", None) if first.policy else None,
            "quantization": getattr(first.policy, "quantization", None) if first.policy else None,
            "first_to_last_prompt_changed": (
                getattr(last.policy, "prompt_template_version", None) if last.policy else None
            ) != (getattr(first.policy, "prompt_template_version", None) if first.policy else None),
            "first_to_last_model_changed": (
                getattr(last.policy, "model_name", None) if last.policy else None
            ) != (getattr(first.policy, "model_name", None) if first.policy else None),
        }

    def _payload_digest(events: List[Any]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for e in events:
            payload = e.payload or {}
            summary = str(payload.get("summary_text", ""))[:200]
            out.append({
                "event_id": e.event_id,
                "recorded_at": e.recorded_at.isoformat() if e.recorded_at else None,
                "referenced_chunk_ids": list(payload.get("referenced_chunk_ids", [])),
                "summary_text_preview": summary,
                "degraded": bool(payload.get("degraded", False)),
            })
        return out

    def _chunk_id_set(events: List[Any]) -> List[str]:
        seen: List[str] = []
        for e in events:
            for cid in (e.payload or {}).get("referenced_chunk_ids", []) or []:
                if cid not in seen:
                    seen.append(cid)
        return seen

    left_chunks = _chunk_id_set(left_llm)
    right_chunks = _chunk_id_set(right_llm)
    return {
        "policy": {
            "left": _policy_summary(left_llm),
            "right": _policy_summary(right_llm),
        },
        "chunk_ids": {
            "left_only": sorted(set(left_chunks) - set(right_chunks)),
            "right_only": sorted(set(right_chunks) - set(left_chunks)),
            "both": sorted(set(left_chunks) & set(right_chunks)),
        },
        "llm_outputs": {
            "left": _payload_digest(left_llm),
            "right": _payload_digest(right_llm),
        },
    }


def _render_table(diff: Dict[str, Any]) -> str:
    """Render the diff as a compact, terminal-friendly table."""
    lines = []
    left = diff["policy"]["left"]
    right = diff["policy"]["right"]
    lines.append("Policy triple (LLM events only)")
    lines.append("-" * 80)
    header = f"{'field':<28} {'left':<24} {'right':<24}"
    lines.append(header)
    lines.append("-" * 80)
    rows = [
        ("count", str(left.get("count", 0)), str(right.get("count", 0))),
        ("model_name", str(left.get("model_name") or ""), str(right.get("model_name") or "")),
        ("model_version", str(left.get("model_version") or ""), str(right.get("model_version") or "")),
        ("prompt_template_version", str(left.get("prompt_template_version") or ""), str(right.get("prompt_template_version") or "")),
        ("output_schema_version", str(left.get("output_schema_version") or ""), str(right.get("output_schema_version") or "")),
        ("quantization", str(left.get("quantization") or ""), str(right.get("quantization") or "")),
        ("first->last prompt changed", str(left.get("first_to_last_prompt_changed")), str(right.get("first_to_last_prompt_changed"))),
    ]
    for name, l, r in rows:
        lines.append(f"{name:<28} {l[:23]:<24} {r[:23]:<24}")
    lines.append("")
    lines.append("Chunk ID set diff")
    lines.append("-" * 80)
    cid = diff["chunk_ids"]
    lines.append(f"left_only  ({len(cid['left_only'])}): {', '.join(cid['left_only']) or '(none)'}")
    lines.append(f"right_only ({len(cid['right_only'])}): {', '.join(cid['right_only']) or '(none)'}")
    lines.append(f"both       ({len(cid['both'])}): {', '.join(cid['both'])[:160] or '(none)'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


@app.command("list")
def list_history(
    registry_snapshot: Optional[Path] = typer.Option(
        None, "--registry-snapshot",
        help="Optional registry snapshot JSON to prime the in-memory registry.",
    ),
    fmt: str = typer.Option(
        "json", "--format", "-f",
        help="Output format: 'json' (default), 'table', 'markdown'.",
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Optional output file path.",
    ),
) -> None:
    """Print the append-only version-history ledger."""
    registry = _resolve_registry(registry_snapshot)
    history = registry.version_history()

    if fmt == "table":
        body = _render_history_table(history)
    elif fmt == "markdown":
        body = _render_history_markdown(history)
    else:
        body = json.dumps(
            {
                "registry_active": registry.active().to_dict(),
                "version_history": history,
            },
            ensure_ascii=False,
            indent=2,
        )

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body, encoding="utf-8")
        typer.echo(f"wrote {out} ({len(history)} ledger entries)", err=True)
    else:
        typer.echo(body)


@app.command("dump")
def dump_registry(
    registry_snapshot: Optional[Path] = typer.Option(
        None, "--registry-snapshot",
        help="Optional registry snapshot JSON to prime the in-memory registry.",
    ),
    out: Path = typer.Option(
        Path("./out/registry_snapshot.json"), "--out", "-o",
        help="Where to write the registry JSON snapshot.",
    ),
) -> None:
    """Snapshot the registry (active spec + models + history) to JSON."""
    registry = _resolve_registry(registry_snapshot)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(registry.to_snapshot().to_json(), encoding="utf-8")
    typer.echo(f"wrote {out}", err=True)


@app.command("find")
def find_at(
    at: str = typer.Option(
        ..., "--at",
        help="ISO-8601 timestamp (UTC). Returns the most recent ledger entry with recorded_at <= ts.",
    ),
    registry_snapshot: Optional[Path] = typer.Option(
        None, "--registry-snapshot",
        help="Optional registry snapshot JSON to prime the in-memory registry.",
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Optional output file path.",
    ),
) -> None:
    """Find which model triple was active at a given timestamp."""
    try:
        datetime.fromisoformat(at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise typer.BadParameter(
            f"--at={at!r} is not a valid ISO-8601 timestamp"
        ) from exc
    registry = _resolve_registry(registry_snapshot)
    entry = registry.find_history_at(at)
    if entry is None:
        typer.echo(f"no version-history entry found with recorded_at <= {at}", err=True)
        raise typer.Exit(code=1)
    body = json.dumps({"at": at, "entry": entry}, ensure_ascii=False, indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body, encoding="utf-8")
        typer.echo(f"wrote {out}", err=True)
    else:
        typer.echo(body)


@app.command("diff")
def diff_sessions(
    left_session: str = typer.Option(
        ..., "--left-session", help="Left-hand session id.",
    ),
    right_session: str = typer.Option(
        ..., "--right-session", help="Right-hand session id.",
    ),
    audit_dir: Path = typer.Option(
        Path("./data/audit"), "--audit-dir", "-a",
        help="Directory holding the SM3 audit chain JSONL.",
    ),
    registry_snapshot: Optional[Path] = typer.Option(
        None, "--registry-snapshot",
        help="Optional registry snapshot JSON to prime the in-memory registry.",
    ),
    fmt: str = typer.Option(
        "table", "--format", "-f",
        help="Output format: 'table' (default) / 'json' / 'markdown'.",
    ),
    actor: Optional[str] = typer.Option(
        None, "--actor",
        help="Reviewer id to record in the version-history ledger for this diff run.",
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Optional output file path.",
    ),
) -> None:
    """Diff two clinical sessions' LLM event policies + outputs."""
    chain = _resolve_chain(audit_dir)
    registry = _resolve_registry(registry_snapshot)

    left_events = _session_events(chain, left_session)
    right_events = _session_events(chain, right_session)
    if not left_events:
        raise typer.BadParameter(
            f"left session {left_session!r} not found in audit chain ({audit_dir})"
        )
    if not right_events:
        raise typer.BadParameter(
            f"right session {right_session!r} not found in audit chain ({audit_dir})"
        )

    diff = _diff_events(left_events, right_events)

    if fmt == "json":
        body = json.dumps(diff, ensure_ascii=False, indent=2)
    elif fmt == "markdown":
        body = _render_diff_markdown(left_session, right_session, diff)
    else:
        body = _render_table(diff)

    # Record the diff invocation in the version-history ledger so future
    # flight-checks can see who ran which diff and when.
    registry.append_history(
        actor=actor or "model-history-diff",
        note=f"diff left={left_session} right={right_session} audit_dir={audit_dir}",
    )

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body, encoding="utf-8")
        typer.echo(f"wrote {out}", err=True)
    else:
        typer.echo(body)


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------


def _render_history_table(history: List[Dict[str, Any]]) -> str:
    lines = [
        f"{'recorded_at':<22} {'model_name':<28} {'prompt_v':<10} {'output_v':<10} {'quant':<6} {'actor':<22} {'note'}",
        "-" * 130,
    ]
    for entry in history:
        lines.append(
            f"{str(entry.get('recorded_at', ''))[:21]:<22} "
            f"{str(entry.get('model_name', ''))[:27]:<28} "
            f"{str(entry.get('prompt_template_version', ''))[:9]:<10} "
            f"{str(entry.get('output_schema_version', ''))[:9]:<10} "
            f"{str(entry.get('quantization', '') or ''):<6} "
            f"{str(entry.get('actor', '') or '')[:21]:<22} "
            f"{str(entry.get('note', '') or '')}"
        )
    return "\n".join(lines)


def _render_history_markdown(history: List[Dict[str, Any]]) -> str:
    out = ["# Model version history\n",
           "| recorded_at | model_name | prompt_template_version | output_schema_version | quantization | actor | note |",
           "|---|---|---|---|---|---|---|"]
    for entry in history:
        out.append(
            "| {recorded_at} | {model_name} | {prompt} | {output} | {quant} | {actor} | {note} |".format(
                recorded_at=entry.get("recorded_at", ""),
                model_name=entry.get("model_name", ""),
                prompt=entry.get("prompt_template_version", ""),
                output=entry.get("output_schema_version", ""),
                quant=entry.get("quantization") or "",
                actor=entry.get("actor") or "",
                note=(entry.get("note") or "").replace("|", "\\|"),
            )
        )
    return "\n".join(out) + "\n"


def _render_diff_markdown(left: str, right: str, diff: Dict[str, Any]) -> str:
    pol = diff["policy"]
    cid = diff["chunk_ids"]
    out = [
        f"# Model-version diff — {left} vs {right}\n",
        "## Policy triple",
        "",
        "| field | left | right |",
        "|---|---|---|",
        f"| count | {pol['left'].get('count', 0)} | {pol['right'].get('count', 0)} |",
        f"| model_name | {pol['left'].get('model_name') or ''} | {pol['right'].get('model_name') or ''} |",
        f"| model_version | {pol['left'].get('model_version') or ''} | {pol['right'].get('model_version') or ''} |",
        f"| prompt_template_version | {pol['left'].get('prompt_template_version') or ''} | {pol['right'].get('prompt_template_version') or ''} |",
        f"| output_schema_version | {pol['left'].get('output_schema_version') or ''} | {pol['right'].get('output_schema_version') or ''} |",
        f"| quantization | {pol['left'].get('quantization') or ''} | {pol['right'].get('quantization') or ''} |",
        "",
        "## Chunk-id set diff",
        "",
        f"- left_only ({len(cid['left_only'])}): {', '.join(cid['left_only']) or '(none)'}",
        f"- right_only ({len(cid['right_only'])}): {', '.join(cid['right_only']) or '(none)'}",
        f"- both ({len(cid['both'])}): {', '.join(cid['both'])[:200] or '(none)'}",
        "",
    ]
    return "\n".join(out)


__all__ = [
    "app",
    "diff_sessions",
    "dump_registry",
    "find_at",
    "list_history",
]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())