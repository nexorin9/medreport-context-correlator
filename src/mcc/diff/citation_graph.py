"""Citation graph linking DiffPoints ↔ Reports ↔ TextChunks.

A flight-check reviewer or a clinician seeing an LLM-generated summary needs
to be able to click from a paragraph in the summary back to the verbatim
report passage the model *should* have used. This module builds the
in-memory graph that supports that lookup without depending on networkx
(deterministic, pure-Python, easily serialisable to JSON-LD).

Node types
----------

* ``diff_point`` — a :class:`~mcc.diff.models.DiffPoint` identified by its
  deterministic ``diff_point_id`` (see :func:`diff_point_id_for`).
* ``report``     — a :class:`~mcc.ingest.schema.Report` identified by
  ``accession_no`` (or a generated ``r:<uuid>`` placeholder if the
  accession is missing).
* ``chunk``      — a :class:`~mcc.ingest.schema.TextChunk` identified by
  ``chunk_id`` (adapter-stable).

Edges
-----

* ``diff_point -> prev_report`` / ``diff_point -> curr_report``
* ``diff_point -> prev_chunk``  / ``diff_point -> curr_chunk``
* ``report -> contains -> chunk``  (one per text_chunks entry)
* ``report -> derived -> diff_point`` (incoming reverse of above)
* ``chunk -> cited_by -> diff_point``

All edges carry a ``kind`` so the JSON-LD output is human-typed.

Public surface
--------------

* :class:`CitationGraph`
* :func:`build_citation_graph` (high-level helper)
* :func:`diff_point_id_for` (deterministic id derivation)
* :func:`report_node_id_for` / :func:`chunk_node_id_for` (stable id derivation)

The graph is intentionally *append-only* and *idempotent*: calling
:meth:`CitationGraph.add_diff_point` twice with the same logical point
updates edges but never produces duplicate nodes.

All public methods are pure (no I/O); the module itself never opens a
file. The exporter (see :mod:`mcc.audit.evidence_export`) and CLI/API
wrappers do the serialising.
"""

from __future__ import annotations

import hashlib
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import (
    Any,
    Deque,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Node kind enum + id generation
# ---------------------------------------------------------------------------


class NodeKind(str, Enum):
    """The three node flavours in the citation graph."""

    DIFF_POINT = "diff_point"
    REPORT = "report"
    CHUNK = "chunk"


class EdgeKind(str, Enum):
    """Typed edges between nodes.

    Every edge in the graph carries exactly one of these labels. Keeping the
    set closed prevents silent typos from producing orphan edges.

    Forward edges describe the natural direction of "DP cites report /
    chunk". Reverse edges are added automatically so callers can walk
    *into* a leaf (DP) from its provenance without manually flipping
    the graph.
    """

    DP_PREV_REPORT = "dp_prev_report"
    DP_CURR_REPORT = "dp_curr_report"
    DP_PREV_CHUNK = "dp_prev_chunk"
    DP_CURR_CHUNK = "dp_curr_chunk"
    REPORT_CONTAINS_CHUNK = "report_contains_chunk"

    # Reverse edges (incoming provenance navigation). Auto-added by
    # :meth:`CitationGraph.add_diff_point` so a reviewer / SPA can walk
    # backwards from a DiffPoint to the chunk / report it cited.
    CHUNK_CITED_BY_DP = "chunk_cited_by_dp"
    REPORT_CITED_BY_DP = "report_cited_by_dp"


# Reverse lookup for human-readable JSON-LD style output.
_EDGE_JSONLD_LABELS: Dict[EdgeKind, str] = {
    EdgeKind.DP_PREV_REPORT: "diff_point:prev_report",
    EdgeKind.DP_CURR_REPORT: "diff_point:curr_report",
    EdgeKind.DP_PREV_CHUNK: "diff_point:prev_chunk",
    EdgeKind.DP_CURR_CHUNK: "diff_point:curr_chunk",
    EdgeKind.REPORT_CONTAINS_CHUNK: "report:contains_chunk",
    EdgeKind.CHUNK_CITED_BY_DP: "chunk:cited_by_diff_point",
    EdgeKind.REPORT_CITED_BY_DP: "report:cited_by_diff_point",
}


def diff_point_id_for(diff_point: Any) -> str:
    """Derive a stable id for a DiffPoint.

    The id shape is ``dp:<item>:<prev_report_id>:<curr_report_id>:<sub>``
    where ``<sub>`` is ``prev_sub|curr_sub``. If the DiffPoint carries the
    fingerprint-shaped ids (T20/T21 emit
    ``dp:<item>:<prev_report_id>:<curr_report_id>``) we preserve them;
    otherwise we fall back to this construction so the graph stays
    deterministic across adapters that didn't pre-compute a fingerprint.
    """

    ev = getattr(diff_point, "evidence", None)
    if ev is None:
        return _hash_based_id("dp", diff_point)

    prev_rid = getattr(ev, "prev_report_id", None)
    curr_rid = getattr(ev, "curr_report_id", None)
    item = getattr(diff_point, "item_name", None) or "unknown"

    if not prev_rid or not curr_rid:
        return _hash_based_id("dp", diff_point)

    prev_sub = getattr(ev, "prev_item_sub_id", None) or "_"
    curr_sub = getattr(ev, "curr_item_sub_id", None) or "_"
    return f"dp:{item}:{prev_rid}:{curr_rid}:{prev_sub}|{curr_sub}"


def _hash_based_id(prefix: str, obj: Any) -> str:
    """Last-resort deterministic id when structural fields are missing."""
    try:
        if hasattr(obj, "model_dump_json"):
            blob = obj.model_dump_json()
        elif hasattr(obj, "__dict__"):
            blob = repr(obj.__dict__)
        else:
            blob = repr(obj)
    except Exception:  # pragma: no cover - pathological serialiser failure
        blob = repr(type(obj))
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:hash:{digest}"


def report_node_id_for(report: Any) -> str:
    """Report node id = ``report:<accession_no>``. Falls back to a stable hash
    when accession_no is empty/None (some ingest pipelines emit empty
    accession for UNPARSED reports).
    """

    accession = getattr(report, "accession_no", None)
    patient = getattr(report, "patient_id", None)
    source_kind = getattr(report, "source_kind", None) or "UNKNOWN"
    observed_at = getattr(report, "observed_at", None)

    if accession:
        return f"report:{accession}"

    # Compose a fallback from patient + source + observed_at so re-ingesting
    # the same report gives the same node id.
    fallback_blob = f"{patient}|{source_kind}|{observed_at.isoformat() if observed_at else ''}"
    digest = hashlib.sha256(fallback_blob.encode("utf-8")).hexdigest()[:16]
    return f"report:hash:{digest}"


def chunk_node_id_for(chunk: Any) -> str:
    """Chunk node id = the chunk's stable ``chunk_id`` field."""
    cid = getattr(chunk, "chunk_id", None)
    if cid:
        return f"chunk:{cid}"
    # Last-resort fallback (should rarely happen).
    text = getattr(chunk, "text", None) or ""
    section = getattr(chunk, "section", None) or ""
    digest = hashlib.sha256(f"{section}|{text}".encode("utf-8")).hexdigest()[:16]
    return f"chunk:hash:{digest}"


# ---------------------------------------------------------------------------
# Node / Edge data containers
# ---------------------------------------------------------------------------


@dataclass
class GraphNode:
    """A node in the citation graph."""

    node_id: str
    kind: NodeKind
    payload: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind.value,
            "payload": dict(self.payload),
            "metadata": dict(self.metadata),
        }


@dataclass
class GraphEdge:
    """A directed edge in the citation graph.

    ``from_id`` and ``to_id`` are node ids (with kind prefix). ``kind``
    is one of :class:`EdgeKind`.
    """

    from_id: str
    to_id: str
    kind: EdgeKind
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "from": self.from_id,
            "to": self.to_id,
            "kind": self.kind.value,
            "jsonld_label": _EDGE_JSONLD_LABELS[self.kind],
            "metadata": dict(self.metadata),
        }


@dataclass
class CitationPath:
    """A single path through the graph (ordered list of node ids + edges)."""

    nodes: List[GraphNode]
    edges: List[GraphEdge]
    length: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "length": self.length,
            "node_ids": [n.node_id for n in self.nodes],
            "node_kinds": [n.kind.value for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


class CitationGraph:
    """In-memory citation graph, adjacency-list backed.

    The graph is keyed by string node ids of the form
    ``report:<accession>`` / ``chunk:<chunk_id>`` /
    ``dp:<item>:<prev>:<curr>:<sub>``. Edges are stored as a flat list
    for deterministic JSON-LD output; per-source adjacency is mirrored
    in a dict for O(1) neighbour lookups.
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, GraphNode] = {}
        self._edges: List[GraphEdge] = []
        self._out: Dict[str, List[Tuple[str, EdgeKind]]] = {}
        self._in: Dict[str, List[Tuple[str, EdgeKind]]] = {}
        self._edge_index: Set[Tuple[str, str, str]] = set()  # (from, to, kind)

    # ----------------------- insertion primitives -----------------------

    def add_node(self, node_id: str, kind: NodeKind, *, payload: Optional[Mapping[str, Any]] = None,
                 metadata: Optional[Mapping[str, Any]] = None) -> GraphNode:
        """Insert or update a node. ``add_node`` is idempotent on ``node_id``."""
        if not node_id:
            raise ValueError("node_id must be a non-empty string")
        if node_id in self._nodes:
            existing = self._nodes[node_id]
            if payload:
                existing.payload.update(dict(payload))
            if metadata:
                existing.metadata.update(dict(metadata))
            return existing
        node = GraphNode(
            node_id=node_id,
            kind=kind,
            payload=dict(payload or {}),
            metadata=dict(metadata or {}),
        )
        self._nodes[node_id] = node
        return node

    def add_edge(self, from_id: str, to_id: str, kind: EdgeKind,
                 *, metadata: Optional[Mapping[str, Any]] = None,
                 require_nodes: bool = True) -> GraphEdge:
        """Insert an edge. Both endpoints should exist (created lazily only
        if ``require_nodes=False`` is set; default behaviour raises).
        """
        if not isinstance(kind, EdgeKind):
            raise ValueError(f"unknown edge kind: {kind!r}")
        if require_nodes:
            missing = [x for x in (from_id, to_id) if x not in self._nodes]
            if missing:
                raise KeyError(f"missing node(s) before edge: {missing}")
        edge_key = (from_id, to_id, kind.value)
        if edge_key in self._edge_index:
            existing_meta = next(
                (e for e in self._edges if (e.from_id, e.to_id, e.kind.value) == edge_key),
                None,
            )
            if existing_meta is not None and metadata:
                existing_meta.metadata.update(dict(metadata))
            return existing_meta if existing_meta is not None else GraphEdge(from_id, to_id, kind)
        edge = GraphEdge(from_id, to_id, kind, metadata=dict(metadata or {}))
        self._edges.append(edge)
        self._edge_index.add(edge_key)
        self._out.setdefault(from_id, []).append((to_id, kind))
        self._in.setdefault(to_id, []).append((from_id, kind))
        return edge

    # ----------------------- construction -----------------------

    def add_report(self, report: Any) -> Tuple[str, List[str]]:
        """Insert a Report node and its chunk children. Returns the report
        node id and the list of chunk node ids added.
        """
        report_id = report_node_id_for(report)

        payload = {
            "accession_no": getattr(report, "accession_no", None),
            "patient_id": getattr(report, "patient_id", None),
            "source_kind": getattr(report, "source_kind", None)
            and getattr(report.source_kind, "value", str(report.source_kind)),
            "observed_at": _iso(getattr(report, "observed_at", None)),
            "ref_snapshot_at": _iso(getattr(report, "ref_snapshot_at", None)),
            "item_count": _safe_len(getattr(report, "items", [])),
            "text_chunk_count": _safe_len(getattr(report, "text_chunks", [])),
        }
        self.add_node(report_id, NodeKind.REPORT, payload=payload)

        added_chunk_ids: List[str] = []
        for chunk in _iter_chunks(report):
            chunk_id = chunk_node_id_for(chunk)
            payload = {
                "section": getattr(chunk, "section", None),
                "char_length": _safe_len(getattr(chunk, "text", "")),
                "text_preview": _preview(getattr(chunk, "text", "")),
            }
            self.add_node(chunk_id, NodeKind.CHUNK, payload=payload)
            metadata = {"report_id": report_id, "seq": len(added_chunk_ids)}
            self.add_edge(
                report_id, chunk_id, EdgeKind.REPORT_CONTAINS_CHUNK,
                metadata=metadata,
            )
            added_chunk_ids.append(chunk_id)
        return report_id, added_chunk_ids

    def add_diff_point(self, diff_point: Any) -> str:
        """Insert a DiffPoint node plus all edges into existing report/chunk
        nodes. The report/chunk endpoints must have been added with
        :meth:`add_report` already; missing endpoints raise ``KeyError``
        (we never fabricate provenance).

        Atomicity
        ---------
        When *any* endpoint is missing, the DP node is **not** added —
        the insertion is rolled back so the graph never holds a node
        with dangling edges. Callers (e.g. :meth:`build`) catch the
        ``KeyError`` to skip DPs with sparse provenance gracefully.
        """
        dp_id = diff_point_id_for(diff_point)
        ev = getattr(diff_point, "evidence", None)
        item = getattr(diff_point, "item_name", None)
        prev_value = getattr(diff_point, "prev_value", None)
        curr_value = getattr(diff_point, "curr_value", None)
        status = getattr(diff_point, "status", None)
        status_value = status.value if hasattr(status, "value") else str(status) if status else None

        prev_report = getattr(ev, "prev_report_id", None) if ev else None
        curr_report = getattr(ev, "curr_report_id", None) if ev else None
        prev_chunk = getattr(ev, "prev_chunk_id", None) if ev else None
        curr_chunk = getattr(ev, "curr_chunk_id", None) if ev else None

        # Build the planned edge list first so a missing endpoint can
        # abort before any state is mutated.
        planned: List[Tuple[str, str, EdgeKind]] = []
        if prev_report:
            planned.append((dp_id, f"report:{prev_report}", EdgeKind.DP_PREV_REPORT))
        if curr_report:
            planned.append((dp_id, f"report:{curr_report}", EdgeKind.DP_CURR_REPORT))
        if prev_chunk:
            planned.append((dp_id, f"chunk:{prev_chunk}", EdgeKind.DP_PREV_CHUNK))
        if curr_chunk:
            planned.append((dp_id, f"chunk:{curr_chunk}", EdgeKind.DP_CURR_CHUNK))

        for _from, _to, _kind in planned:
            if _to not in self._nodes:
                raise KeyError(f"missing endpoint node {_to!r} for edge {_from!r}->{_to!r}")

        # All endpoints exist; commit the node + edges.
        payload = {
            "item_name": item,
            "item_code": getattr(diff_point, "item_code", None),
            "prev_value": prev_value,
            "curr_value": curr_value,
            "delta": getattr(diff_point, "delta", None),
            "abs_delta": getattr(diff_point, "abs_delta", None),
            "value_axis": getattr(diff_point, "value_axis", None),
            "status": status_value,
            "is_abnormal_now": getattr(diff_point, "is_abnormal_now", None),
            "abnormal_flag_change": getattr(diff_point, "abnormal_flag_change", None),
            "prev_observed_at": _iso(getattr(diff_point, "prev_observed_at", None)),
            "curr_observed_at": _iso(getattr(diff_point, "curr_observed_at", None)),
        }
        self.add_node(dp_id, NodeKind.DIFF_POINT, payload=payload)

        for from_id, to_id, ek in planned:
            self.add_edge(from_id, to_id, ek)
            # Add reverse edge so we can walk *into* the DP from its
            # provenance in O(1) via predecessors(chunk) / predecessors(report).
            if ek == EdgeKind.DP_PREV_CHUNK or ek == EdgeKind.DP_CURR_CHUNK:
                reverse_kind = EdgeKind.CHUNK_CITED_BY_DP
            elif ek == EdgeKind.DP_PREV_REPORT or ek == EdgeKind.DP_CURR_REPORT:
                reverse_kind = EdgeKind.REPORT_CITED_BY_DP
            else:
                reverse_kind = None  # pragma: no cover - exhaustive
            if reverse_kind is not None:
                self.add_edge(to_id, from_id, reverse_kind)

        logger.debug(
            "citation_graph: added %s with %d forward edges (prev_report=%s curr_report=%s)",
            dp_id, len(planned), prev_report, curr_report,
        )
        return dp_id

    # ----------------------- bulk construction -----------------------

    def build(self, diff_points: Sequence[Any], reports: Sequence[Any]) -> "CitationGraph":
        """Convenience: insert reports first (so chunk endpoints exist), then
        every diff_point. Existing nodes/edges are kept (idempotent).
        """
        for r in reports:
            try:
                self.add_report(r)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("citation_graph: failed to add report: %s", exc)
        for dp in diff_points:
            try:
                self.add_diff_point(dp)
            except KeyError as exc:
                # The diff_point references a report/chunk we don't have.
                # Log and continue; the citation graph is best-effort, the
                # build should never fail just because provenance is sparse.
                logger.debug(
                    "citation_graph: skipping dp (missing provenance node): %s",
                    exc,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("citation_graph: failed to add diff_point: %s", exc)
        return self

    # ----------------------- query -----------------------

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        return self._nodes.get(node_id)

    def neighbours(self, node_id: str) -> List[Tuple[str, EdgeKind]]:
        """Outgoing neighbours: ``[(neighbour_id, edge_kind)]``."""
        return list(self._out.get(node_id, []))

    def predecessors(self, node_id: str) -> List[Tuple[str, EdgeKind]]:
        """Incoming neighbours: ``[(predecessor_id, edge_kind)]``."""
        return list(self._in.get(node_id, []))

    def edges_between(self, from_id: str, to_id: str) -> List[GraphEdge]:
        return [
            e for e in self._edges
            if e.from_id == from_id and e.to_id == to_id
        ]

    def shortest_path(self, src_id: str, dst_id: str,
                      max_hops: int = 6) -> Optional[CitationPath]:
        """BFS from ``src_id`` to ``dst_id``; returns ``None`` when unreachable
        or when the path would exceed ``max_hops`` (default 6, empirically
        sufficient: dp -> (prev|curr)_report -> contains -> chunk has length 3).
        """
        if src_id not in self._nodes or dst_id not in self._nodes:
            return None
        if src_id == dst_id:
            node = self._nodes[src_id]
            return CitationPath(nodes=[node], edges=[], length=0)

        visited = {src_id}
        # Queue entries: (current_id, path_nodes, path_edges)
        queue: Deque[Tuple[str, List[GraphNode], List[GraphEdge]]] = deque()
        src_node = self._nodes[src_id]
        queue.append((src_id, [src_node], []))
        while queue:
            cur_id, nodes, edges = queue.popleft()
            if len(edges) >= max_hops:
                continue
            for (next_id, edge_kind) in self._out.get(cur_id, []):
                if next_id in visited:
                    continue
                visited.add(next_id)
                next_node = self._nodes[next_id]
                new_edges = edges + [
                    next(e for e in self._edges
                         if e.from_id == cur_id and e.to_id == next_id
                         and e.kind == edge_kind)
                ]
                new_nodes = nodes + [next_node]
                if next_id == dst_id:
                    return CitationPath(
                        nodes=new_nodes,
                        edges=new_edges,
                        length=len(new_edges),
                    )
                queue.append((next_id, new_nodes, new_edges))
        return None

    def all_paths(self, src_id: str, dst_id: str, *,
                  max_paths: int = 8, max_hops: int = 6) -> List[CitationPath]:
        """Enumerate distinct simple paths (DFS with visited-set; bounded by
        ``max_paths`` and ``max_hops`` to keep the worst case bounded).
        """
        if src_id not in self._nodes or dst_id not in self._nodes:
            return []
        if src_id == dst_id:
            node = self._nodes[src_id]
            return [CitationPath(nodes=[node], edges=[], length=0)]

        paths: List[CitationPath] = []
        stack: List[Tuple[str, List[GraphNode], List[GraphEdge], Set[str]]] = []
        stack.append((src_id, [self._nodes[src_id]], [], {src_id}))
        while stack:
            cur_id, nodes, edges, visited = stack.pop()
            if len(edges) >= max_hops:
                continue
            for (next_id, edge_kind) in self._out.get(cur_id, []):
                if next_id in visited:
                    continue
                edge_obj = next(
                    (e for e in self._edges
                     if e.from_id == cur_id and e.to_id == next_id
                     and e.kind == edge_kind),
                    None,
                )
                if edge_obj is None:
                    continue
                new_nodes = nodes + [self._nodes[next_id]]
                new_edges = edges + [edge_obj]
                new_visited = visited | {next_id}
                if next_id == dst_id:
                    paths.append(CitationPath(
                        nodes=new_nodes,
                        edges=new_edges,
                        length=len(new_edges),
                    ))
                    if len(paths) >= max_paths:
                        return paths
                    continue
                stack.append((next_id, new_nodes, new_edges, new_visited))
        return paths

    # ----------------------- typed queries -----------------------

    def query_paths_to_chunk(self, chunk_id: str, *,
                             max_paths: int = 8,
                             max_hops: int = 6) -> List[CitationPath]:
        """Find every path that *ends at* the given chunk.

        Typical use: clinician clicks a paragraph in the LLM summary that
        cited ``chunk:HL7|...|section=FINDING|s=3`` and we want to surface
        ``report -> contains -> chunk`` and ``diff_point -> curr_chunk ->
        chunk`` so the click is reproducible.

        Internally this is an inverse BFS: for every diff_point whose
        evidence.curr_chunk_id (or prev_chunk_id) matches, return the
        shortest path from that DP to the chunk; *also* return the path
        from the enclosing report (so reviewers see the upstream context).
        """
        target = f"chunk:{chunk_id}" if not chunk_id.startswith("chunk:") else chunk_id
        target_node = self._nodes.get(target)
        if target_node is None:
            return []

        seen_signatures: Set[Tuple[str, ...]] = set()
        output: List[CitationPath] = []

        # (a) Direct diff_point paths
        for pred_id, kind in self._in.get(target, []):
            if len(output) >= max_paths:
                break
            path = self.shortest_path(pred_id, target, max_hops=max_hops)
            if path is None:
                continue
            sig = tuple(n.node_id for n in path.nodes)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            output.append(path)

        # (b) Report -> chunk paths (always length 1)
        for pred_id, kind in self._in.get(target, []):
            if len(output) >= max_paths:
                break
            if kind != EdgeKind.REPORT_CONTAINS_CHUNK:
                continue
            node = self._nodes.get(pred_id)
            if node is None:
                continue
            edges = [next(
                (e for e in self._edges
                 if e.from_id == pred_id and e.to_id == target
                 and e.kind == EdgeKind.REPORT_CONTAINS_CHUNK),
                GraphEdge(pred_id, target, EdgeKind.REPORT_CONTAINS_CHUNK),
            )]
            sig = (pred_id, target)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            output.append(CitationPath(
                nodes=[node, target_node],
                edges=edges,
                length=1,
            ))

        return output[:max_paths]

    def query_paths_to_diff_point(self, dp_id: str, *, max_paths: int = 4,
                                  max_hops: int = 4) -> List[CitationPath]:
        """For a DiffPoint, return every path *into* it from its provenance
        (prev/curr report, prev/curr chunk). Short by design — DPs are the
        leaf of the citation flow.
        """
        if not dp_id.startswith("dp:"):
            dp_id = f"dp:{dp_id}"
        if dp_id not in self._nodes:
            return []
        paths: List[CitationPath] = []
        seen: Set[Tuple[str, ...]] = set()
        for pred_id, _kind in self._in.get(dp_id, []):
            path = self.shortest_path(pred_id, dp_id, max_hops=max_hops)
            if path is None:
                continue
            sig = tuple(n.node_id for n in path.nodes)
            if sig in seen:
                continue
            seen.add(sig)
            paths.append(path)
            if len(paths) >= max_paths:
                break
        return paths

    def query_chunks_for_diff_point(self, dp_id: str) -> List[str]:
        """Immediate chunk node ids reachable from the given diff_point."""
        if not dp_id.startswith("dp:"):
            dp_id = f"dp:{dp_id}"
        if dp_id not in self._nodes:
            return []
        return [
            cid for cid, kind in self._out.get(dp_id, [])
            if kind in (EdgeKind.DP_PREV_CHUNK, EdgeKind.DP_CURR_CHUNK)
        ]

    def query_reports_for_diff_point(self, dp_id: str) -> List[str]:
        """Immediate report node ids reachable from the given diff_point."""
        if not dp_id.startswith("dp:"):
            dp_id = f"dp:{dp_id}"
        if dp_id not in self._nodes:
            return []
        return [
            rid for rid, kind in self._out.get(dp_id, [])
            if kind in (EdgeKind.DP_PREV_REPORT, EdgeKind.DP_CURR_REPORT)
        ]

    def iter_diff_points(self) -> Iterator[GraphNode]:
        for n in self._nodes.values():
            if n.kind == NodeKind.DIFF_POINT:
                yield n

    def iter_reports(self) -> Iterator[GraphNode]:
        for n in self._nodes.values():
            if n.kind == NodeKind.REPORT:
                yield n

    def iter_chunks(self) -> Iterator[GraphNode]:
        for n in self._nodes.values():
            if n.kind == NodeKind.CHUNK:
                yield n

    # ----------------------- export -----------------------

    def to_dict(self, *, include_payloads: bool = True) -> Dict[str, Any]:
        edges = list(self._edges)
        if include_payloads:
            nodes_out = [n.to_dict() for n in self._nodes.values()]
        else:
            # Minimal projection: just id and kind.
            nodes_out = [
                {"node_id": n.node_id, "kind": n.kind.value}
                for n in self._nodes.values()
            ]
        return {
            "node_count": len(nodes_out),
            "edge_count": len(edges),
            "node_kind_counts": self._node_kind_counts(),
            "nodes": nodes_out,
            "edges": [e.to_dict() for e in edges],
        }

    def to_jsonld(self, *, include_payloads: bool = True) -> Dict[str, Any]:
        """Render the graph as a minimal JSON-LD document.

        The shape follows the JSON-LD recommendation of
        ``{"@context": {...}, "@graph": [...]}``. Each node is an
        ``@id``-keyed entry; edges become JSON-LD properties by kind
        name. Lightweight on purpose — flight-check reviewers do not need
        a full OWL/RDF graph, just enough to click through.
        """
        context = {
            "@vocab": "https://mcc.local/citation/",
            "diff_point": "diff_point",
            "report": "report",
            "chunk": "chunk",
            "node_id": "@id",
            "kind": "@type",
        }
        graph_entries = []
        for n in self._nodes.values():
            entry: Dict[str, Any] = {
                "@id": n.node_id,
                "@type": n.kind.value,
            }
            if include_payloads:
                entry["payload"] = dict(n.payload)
                entry["metadata"] = dict(n.metadata)
            graph_entries.append(entry)

        # Edge list as a separate @graph entry (typed relationships).
        rels: Dict[str, List[Dict[str, Any]]] = {}
        for e in self._edges:
            rels.setdefault(e.kind.value, []).append({
                "@id": f"urn:mcc:edge:{e.from_id}->{e.to_id}:{e.kind.value}",
                "from": e.from_id,
                "to": e.to_id,
                "label": _EDGE_JSONLD_LABELS[e.kind],
                "metadata": dict(e.metadata),
            })

        return {
            "@context": context,
            "@graph": graph_entries,
            "@relations": rels,
            "summary": {
                "node_count": len(graph_entries),
                "edge_count": len(self._edges),
                "node_kind_counts": self._node_kind_counts(),
            },
        }

    def _node_kind_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for n in self._nodes.values():
            out[n.kind.value] = out.get(n.kind.value, 0) + 1
        return out

    # ----------------------- properties -----------------------

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return len(self._edges)


# ---------------------------------------------------------------------------
# Convenience: high-level builder
# ---------------------------------------------------------------------------


def build_citation_graph(
    diff_points: Iterable[Any],
    reports: Iterable[Any],
) -> CitationGraph:
    """Build a :class:`CitationGraph` from a stream of diff points + reports.

    Order matters: reports first (so chunk endpoints exist), then
    diff_points. Diff points whose provenance points at unknown
    reports/chunks are skipped with a debug log.
    """

    graph = CitationGraph()
    graph.build(list(diff_points), list(reports))
    return graph


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if not hasattr(value, "isoformat"):
        return None
    try:
        return value.isoformat()
    except Exception:  # pragma: no cover - defensive
        return None


def _safe_len(obj: Any) -> int:
    try:
        return len(obj)
    except TypeError:
        return 0


def _preview(text: str, *, limit: int = 120) -> str:
    if not text:
        return ""
    text = text.replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _iter_chunks(report: Any) -> Iterable[Any]:
    """Yield chunk-like objects, tolerating Report vs duck-typed mocks."""

    chunks = getattr(report, "text_chunks", None)
    if chunks is None:
        return
    if isinstance(chunks, Iterable) and not isinstance(chunks, (str, bytes)):
        for c in chunks:
            yield c


__all__ = [
    "CitationGraph",
    "CitationPath",
    "EdgeKind",
    "GraphEdge",
    "GraphNode",
    "NodeKind",
    "build_citation_graph",
    "chunk_node_id_for",
    "diff_point_id_for",
    "report_node_id_for",
]
