"""CLI wrapper for the citation graph (T22).

Exposes a single ``mcc citation <subcmd>`` Typer group with three
operations:

* ``build``         — read reports JSON + diff_points JSON, build the
                      graph, dump it (JSON or JSON-LD) to disk.
* ``path-to-chunk`` — given a chunk_id + previously-built graph file,
                      emit every citation path that lands on the chunk.
* ``path-to-dp``    — given a diff_point_id + previously-built graph
                      file, emit every provenance path that lands on the
                      diff_point.
* ``stats``         — print node/edge counts for a previously-built
                      graph file.

The CLI is fully offline (file-in / file-out). It deliberately does not
touch the API so reviewers running on a flight-check workstation can
trace provenance without standing up FastAPI.

CLI contract
------------

::

    mcc citation build --reports <file|dir> --diff-points <file> \\
                       --out <path> [--format json|jsonld] [--patient-id <PID>]
    mcc citation path-to-chunk --graph <file> --chunk-id <id> \\
                               [--max-paths 8] [--max-hops 6] [--out <file>]
    mcc citation path-to-dp --graph <file> --diff-point-id <id> \\
                            [--max-paths 4] [--max-hops 4] [--out <file>]
    mcc citation stats --graph <file> [--out <file>]

When ``--out`` is omitted, output goes to stdout (a JSON document for
the path subcommands, a brief table for ``stats``).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import typer

from ..audit.disclaimer import DISCLAIMER_TEXT, WATERMARK_VALUE
from ..diff.citation_graph import (
    CitationGraph,
    EdgeKind,
    NodeKind,
    build_citation_graph,
)

logger = logging.getLogger(__name__)


app = typer.Typer(
    name="citation",
    help="Citation graph offline tools (T22).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


_DISCLAIMER_FOOTER = {
    "disclaimer": DISCLAIMER_TEXT,
    "watermark": WATERMARK_VALUE,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_reports_from_path(path: Path) -> List[Dict[str, Any]]:
    """Load Report-shaped dicts from a file or directory of *.json files.

    The CLI is permissive about file layout: a single file may be a
    list, a single dict, or a JSONL stream. Directory mode walks
    ``*.json`` non-recursively.
    """
    payloads: List[Dict[str, Any]] = []

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix == ".json")
        for fp in files:
            payloads.extend(_load_reports_from_path(fp))
        return payloads

    text = path.read_text(encoding="utf-8")

    # JSONL?
    if text.lstrip().startswith("{") and "\n" in text.strip():
        # Detect JSONL: more than one non-empty line, each begins with '{'
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) >= 2 and all(ln.startswith("{") for ln in lines):
            for ln in lines:
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        payloads.append(obj)
                except json.JSONDecodeError:
                    continue
            return payloads

    # Single JSON document
    obj = json.loads(text)
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                payloads.append(item)
    elif isinstance(obj, dict):
        # Detect "items" wrapper that the API uses.
        for key in ("reports", "items", "data"):
            if key in obj and isinstance(obj[key], list):
                payloads.extend(item for item in obj[key] if isinstance(item, dict))
                return payloads
        payloads.append(obj)
    return payloads


def _load_diff_points_from_path(path: Path) -> List[Dict[str, Any]]:
    """Diff-points CLI loader (same convention as reports)."""
    payloads: List[Dict[str, Any]] = []
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix == ".json")
        for fp in files:
            payloads.extend(_load_diff_points_from_path(fp))
        return payloads
    text = path.read_text(encoding="utf-8")
    obj = json.loads(text)
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                payloads.append(item)
    elif isinstance(obj, dict):
        for key in ("diff_points", "items", "data"):
            if key in obj and isinstance(obj[key], list):
                payloads.extend(item for item in obj[key] if isinstance(item, dict))
                return payloads
        payloads.append(obj)
    return payloads


class _ReportShim:
    """Lightweight adapter that mimics the subset of the Report interface
    the citation graph consumes (``accession_no`` / ``patient_id`` /
    ``source_kind`` / ``observed_at`` / ``ref_snapshot_at`` / ``items``
    / ``text_chunks``).

    Used by the CLI to avoid importing pydantic models when the input is
    plain JSON.
    """

    class _ChunkShim:
        """Minimal TextChunk shim carrying the stable ``chunk_id`` attribute."""

        def __init__(self, payload: Dict[str, Any]) -> None:
            self.payload = payload
            self.chunk_id = (
                payload.get("chunk_id")
                or payload.get("chunkId")
                or payload.get("id")
            )
            self.section = payload.get("section")
            self.text = payload.get("text") or ""

    def __init__(self, payload: Dict[str, Any]) -> None:
        self.payload = payload
        self.accession_no = payload.get("accession_no") or payload.get("accessionNo")
        self.patient_id = payload.get("patient_id") or payload.get("patientId")
        sk = payload.get("source_kind") or payload.get("sourceKind") or "UNKNOWN"
        self.source_kind = sk
        self.observed_at = payload.get("observed_at") or payload.get("observedAt")
        self.ref_snapshot_at = (
            payload.get("ref_snapshot_at") or payload.get("refSnapshotAt")
        )
        self.items = payload.get("items") or []
        # Wrap text_chunks dicts so the citation graph sees ``chunk_id``
        # via the same attribute path it expects from the real schema.
        raw_chunks = (
            payload.get("text_chunks") or payload.get("textChunks") or []
        )
        self.text_chunks = [
            self._ChunkShim(c) for c in raw_chunks if isinstance(c, dict)
        ]


class _DiffPointShim:
    """Same trick for diff-point dicts."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        self.payload = payload
        self.item_name = (
            payload.get("item_name") or payload.get("itemName") or "unknown"
        )
        self.item_code = payload.get("item_code") or payload.get("itemCode")
        self.prev_value = payload.get("prev_value") or payload.get("prevValue")
        self.curr_value = payload.get("curr_value") or payload.get("currValue")
        self.delta = payload.get("delta")
        self.abs_delta = payload.get("abs_delta") or payload.get("absDelta")
        self.value_axis = payload.get("value_axis") or payload.get("valueAxis")
        self.status = payload.get("status")
        self.is_abnormal_now = (
            payload.get("is_abnormal_now")
            if payload.get("is_abnormal_now") is not None
            else payload.get("isAbnormalNow")
        )
        self.abnormal_flag_change = (
            payload.get("abnormal_flag_change") or payload.get("abnormalFlagChange")
        )
        self.prev_observed_at = (
            payload.get("prev_observed_at") or payload.get("prevObservedAt")
        )
        self.curr_observed_at = (
            payload.get("curr_observed_at") or payload.get("currObservedAt")
        )
        ev = payload.get("evidence") or {}
        self.evidence = type("_E", (), {})()
        self.evidence.prev_report_id = (
            ev.get("prev_report_id") or ev.get("prevReportId")
        )
        self.evidence.curr_report_id = (
            ev.get("curr_report_id") or ev.get("currReportId")
        )
        self.evidence.prev_chunk_id = (
            ev.get("prev_chunk_id") or ev.get("prevChunkId")
        )
        self.evidence.curr_chunk_id = (
            ev.get("curr_chunk_id") or ev.get("currChunkId")
        )
        self.evidence.prev_item_sub_id = (
            ev.get("prev_item_sub_id") or ev.get("prevItemSubId")
        )
        self.evidence.curr_item_sub_id = (
            ev.get("curr_item_sub_id") or ev.get("currItemSubId")
        )


def _load_graph_from_file(path: Path) -> CitationGraph:
    """Rehydrate a graph from a JSON dump produced by ``build``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("format") != "citation_graph_v1":
        raise ValueError(
            f"unrecognised graph dump format: {raw.get('format')!r}; "
            "expected 'citation_graph_v1'"
        )
    inner = raw.get("graph", {})
    if not isinstance(inner, dict):
        raise ValueError("malformed graph dump: missing 'graph' envelope")
    return _rehydrate_graph_from_v1(inner)


def _rehydrate_graph_from_v1(inner: Dict[str, Any]) -> CitationGraph:
    """Rebuild an in-memory CitationGraph from the v1 inner dump."""
    graph = CitationGraph()
    # Nodes — node_kind_counts reported in the dump must match what's stored.
    for node in inner.get("nodes", []):
        if not isinstance(node, dict):
            continue
        try:
            kind = NodeKind(node["kind"])
        except Exception:
            continue
        if not node.get("node_id"):
            continue
        graph.add_node(
            node["node_id"], kind,
            payload=node.get("payload", {}),
            metadata=node.get("metadata", {}),
        )
    # Edges — best-effort, missing endpoints are skipped.
    for edge in inner.get("edges", []):
        if not isinstance(edge, dict):
            continue
        try:
            kind = EdgeKind(edge["kind"])
        except Exception:
            continue
        if not edge.get("from") or not edge.get("to"):
            continue
        try:
            graph.add_edge(
                edge["from"], edge["to"], kind,
                metadata=edge.get("metadata", {}),
                require_nodes=True,
            )
        except KeyError:
            continue
    return graph


def _dump_graph(graph: CitationGraph, *, fmt: str, patient_id: Optional[str]) -> Dict[str, Any]:
    """Render graph as the chosen format (json or jsonld)."""
    if fmt == "jsonld":
        body = graph.to_jsonld()
    else:
        body = graph.to_dict()
    # Single on-disk format label so the rehydrator (`_load_graph_from_file`)
    # has a stable contract regardless of which projection was used.
    return {
        "format": "citation_graph_v1",
        "patient_id": patient_id,
        "render": fmt,
        "graph": body,
        "disclaimer": DISCLAIMER_TEXT,
        "watermark": WATERMARK_VALUE,
    }


def _emit_json(obj: Any, out: Optional[Path]) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    if out is None:
        typer.echo(text)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    typer.echo(f"wrote {out} ({len(text)} bytes)", err=True)


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


@app.command("build")
def build(
    reports: Path = typer.Option(..., "--reports", help="Path to reports JSON / JSONL / directory."),
    diff_points: Optional[Path] = typer.Option(
        None, "--diff-points", help="Path to diff_points JSON / JSONL / directory (optional).",
    ),
    out: Path = typer.Option(..., "--out", help="Where to write the graph dump."),
    fmt: str = typer.Option("json", "--format", help="Output format: json or jsonld.", case_sensitive=False),
    patient_id: Optional[str] = typer.Option(None, "--patient-id", help="Optional patient label to embed."),
) -> None:
    """Build the citation graph and dump it to ``--out``."""
    fmt_normalised = (fmt or "json").lower()
    if fmt_normalised not in ("json", "jsonld"):
        typer.echo("error: --format must be 'json' or 'jsonld'", err=True)
        raise typer.Exit(code=2)

    report_dicts = _load_reports_from_path(reports)
    diff_payloads = (
        _load_diff_points_from_path(diff_points) if diff_points is not None else []
    )

    report_objs = [_ReportShim(d) for d in report_dicts]
    diff_objs = [_DiffPointShim(d) for d in diff_payloads]

    graph = build_citation_graph(diff_objs, report_objs)

    payload = _dump_graph(graph, fmt=fmt_normalised, patient_id=patient_id)
    _emit_json(payload, out)


@app.command("path-to-chunk")
def path_to_chunk(
    graph_file: Path = typer.Option(..., "--graph", help="Path to a graph dump produced by `citation build`."),
    chunk_id: str = typer.Option(..., "--chunk-id", help="chunk_id to resolve (with or without 'chunk:' prefix)."),
    max_paths: int = typer.Option(8, "--max-paths", min=1, max=64),
    max_hops: int = typer.Option(6, "--max-hops", min=1, max=12),
    out: Optional[Path] = typer.Option(None, "--out", help="Optional output file (default stdout)."),
) -> None:
    """List every citation path that ends at the given chunk."""
    graph = _load_graph_from_file(graph_file)
    paths = graph.query_paths_to_chunk(chunk_id, max_paths=max_paths, max_hops=max_hops)

    response = {
        "chunk_id": chunk_id if chunk_id.startswith("chunk:") else f"chunk:{chunk_id}",
        "path_count": len(paths),
        "paths": [p.to_dict() for p in paths],
        **_DISCLAIMER_FOOTER,
    }
    _emit_json(response, out)


@app.command("path-to-dp")
def path_to_dp(
    graph_file: Path = typer.Option(..., "--graph"),
    diff_point_id: str = typer.Option(..., "--diff-point-id"),
    max_paths: int = typer.Option(4, "--max-paths", min=1, max=32),
    max_hops: int = typer.Option(4, "--max-hops", min=1, max=10),
    out: Optional[Path] = typer.Option(None, "--out"),
) -> None:
    """List every citation path that ends at the given diff_point."""
    graph = _load_graph_from_file(graph_file)
    paths = graph.query_paths_to_diff_point(diff_point_id, max_paths=max_paths, max_hops=max_hops)

    response = {
        "diff_point_id": diff_point_id if diff_point_id.startswith("dp:") else f"dp:{diff_point_id}",
        "path_count": len(paths),
        "paths": [p.to_dict() for p in paths],
        **_DISCLAIMER_FOOTER,
    }
    _emit_json(response, out)


@app.command("stats")
def stats(
    graph_file: Path = typer.Option(..., "--graph"),
    out: Optional[Path] = typer.Option(None, "--out"),
) -> None:
    """Print node / edge counts for a graph dump."""
    graph = _load_graph_from_file(graph_file)
    counts = graph._node_kind_counts()  # noqa: SLF001 - intentional, internal helper
    body = {
        "node_count": graph.node_count,
        "edge_count": graph.edge_count,
        "node_kind_counts": counts,
        **_DISCLAIMER_FOOTER,
    }
    if out is None:
        typer.echo(f"nodes: {body['node_count']}  edges: {body['edge_count']}  breakdown: {counts}")
        typer.echo(f"{DISCLAIMER_TEXT}  watermark={WATERMARK_VALUE}")
        return
    _emit_json(body, out)


__all__ = ["app"]
