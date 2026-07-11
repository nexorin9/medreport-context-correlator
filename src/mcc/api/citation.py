"""FastAPI routes for the citation graph (T22).

Exposes three read-only endpoints that let a reviewer / SPA click from
any paragraph in an LLM summary back to the underlying reports and
DiffPoints.

Endpoints
---------

* ``GET /citation/health`` — liveness probe.
* ``GET /citation/chunk/{chunk_id}`` — every citation path that ends at
  the chunk. Returns the diff points + reports that *cite* the chunk.
* ``GET /citation/diff/{diff_point_id}`` — every citation path that ends
  at the diff point. Returns the provenance (prev/curr reports + chunks).
* ``GET /citation/graph`` — full graph dump (JSON-LD-ish) for the
  evidence package path. Filters by ``patient_id`` when supplied.

All endpoints are read-only and degrade gracefully when the graph is not
populated on ``app.state`` yet (they return 503 with a ``degraded=true``
body that includes a ``disclaimer`` + ``watermark`` so flight-check
scrapers can still parse the envelope).

The graph is built lazily on first access: the API pulls reports and
diff_points from ``app.state`` (``app.state.reports_by_patient``,
``app.state.diff_points_by_patient``) and caches the resulting
:class:`~mcc.diff.citation_graph.CitationGraph` on the app state for the
remainder of the lifespan.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from ..audit.disclaimer import DISCLAIMER_TEXT, WATERMARK_VALUE
from ..diff.citation_graph import (
    CitationGraph,
    EdgeKind,
    NodeKind,
    build_citation_graph,
)

logger = logging.getLogger(__name__)


router = APIRouter(prefix="/citation", tags=["citation"])


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class CitationPathPayload(BaseModel):
    """JSON shape for a single citation path."""

    length: int = Field(..., description="Number of edges in the path.")
    node_ids: List[str] = Field(default_factory=list)
    node_kinds: List[str] = Field(default_factory=list)
    edges: List[Dict[str, Any]] = Field(default_factory=list)


class ChunkCitationResponse(BaseModel):
    chunk_id: str
    paths: List[CitationPathPayload]
    report_ids: List[str] = Field(default_factory=list)
    diff_point_ids: List[str] = Field(default_factory=list)
    path_count: int
    disclaimer: str = DISCLAIMER_TEXT
    watermark: str = WATERMARK_VALUE


class DiffPointCitationResponse(BaseModel):
    diff_point_id: str
    paths: List[CitationPathPayload]
    report_ids: List[str] = Field(default_factory=list)
    chunk_ids: List[str] = Field(default_factory=list)
    path_count: int
    disclaimer: str = DISCLAIMER_TEXT
    watermark: str = WATERMARK_VALUE


class GraphSummaryResponse(BaseModel):
    patient_id: Optional[str] = None
    node_count: int
    edge_count: int
    node_kind_counts: Dict[str, int] = Field(default_factory=dict)
    nodes: List[Dict[str, Any]] = Field(default_factory=list)
    edges: List[Dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER_TEXT
    watermark: str = WATERMARK_VALUE


class HealthResponse(BaseModel):
    status: str = "ok"
    graph_populated: bool = False
    graph_node_count: int = 0
    graph_edge_count: int = 0
    disclaimer: str = DISCLAIMER_TEXT
    watermark: str = WATERMARK_VALUE


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _ensure_graph(request: Request, patient_id: Optional[str] = None) -> Optional[CitationGraph]:
    """Resolve the citation graph for the request.

    Resolution order:

    1. ``app.state.citation_graph`` — manually wired (tests).
    2. Build on demand from ``app.state.reports_by_patient`` and
       ``app.state.diff_points_by_patient``.
    3. Build on demand from ``app.state.report_registry`` / ``..._diff_points``
       (alternate spelling used by other middlewares).

    Returns ``None`` when no reports are available; the caller is then
    responsible for emitting a 503.
    """

    app = request.app
    state = getattr(app, "state", None)

    cached: Optional[CitationGraph] = getattr(state, "citation_graph", None)
    if cached is not None and getattr(cached, "node_count", 0) > 0:
        return cached

    # Lazy materialisation from typed registries.
    reports_by_patient: Dict[str, List[Any]] = getattr(state, "reports_by_patient", None) or {}
    diff_points_by_patient: Dict[str, List[Any]] = getattr(state, "diff_points_by_patient", None) or {}

    if not reports_by_patient and not diff_points_by_patient:
        # Look at alternate spellings before giving up.
        reports_by_patient = getattr(state, "report_registry", None) or reports_by_patient
        diff_points_by_patient = (
            getattr(state, "diff_points_registry", None)
            or getattr(state, "diff_points", None)
            or diff_points_by_patient
        )

    if patient_id:
        reports = reports_by_patient.get(patient_id, []) or []
        diffs = diff_points_by_patient.get(patient_id, []) or []
    else:
        reports: List[Any] = []
        diffs: List[Any] = []
        for v in reports_by_patient.values():
            if isinstance(v, list):
                reports.extend(v)
        for v in diff_points_by_patient.values():
            if isinstance(v, list):
                diffs.extend(v)

    if not reports and not diffs:
        return None

    graph = build_citation_graph(diffs, reports)
    try:
        state.citation_graph = graph
    except Exception:  # pragma: no cover - app.state may be read-only in tests
        pass
    return graph


def _path_to_payload(path) -> CitationPathPayload:
    return CitationPathPayload(
        length=path.length,
        node_ids=[n.node_id for n in path.nodes],
        node_kinds=[n.kind.value for n in path.nodes],
        edges=[e.to_dict() for e in path.edges],
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse)
def citation_health(request: Request) -> HealthResponse:
    """Liveness probe; reports whether the graph has been populated yet."""
    state = getattr(request.app, "state", None)
    graph = getattr(state, "citation_graph", None) if state else None
    return HealthResponse(
        status="ok",
        graph_populated=bool(graph is not None and graph.node_count > 0),
        graph_node_count=getattr(graph, "node_count", 0) or 0,
        graph_edge_count=getattr(graph, "edge_count", 0) or 0,
    )


@router.get("/chunk/{chunk_id}", response_model=ChunkCitationResponse)
def citation_for_chunk(
    chunk_id: str,
    request: Request,
    patient_id: Optional[str] = Query(default=None, description="Filter by patient."),
    max_paths: int = Query(default=8, ge=1, le=64),
    max_hops: int = Query(default=6, ge=1, le=12),
) -> ChunkCitationResponse:
    """Return every citation path that ends at ``chunk_id``.

    The response carries:
    - ``paths``: ordered list of paths (BFS shortest + report-direct).
    - ``report_ids``: distinct report node ids reached.
    - ``diff_point_ids``: distinct diff_point node ids reached.
    """
    graph = _ensure_graph(request, patient_id=patient_id)
    if graph is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "citation_graph_unavailable",
                "message": "no reports / diff_points registered for this app",
                "degraded": True,
                "disclaimer": DISCLAIMER_TEXT,
                "watermark": WATERMARK_VALUE,
            },
        )

    chunk_node_id = chunk_id if chunk_id.startswith("chunk:") else f"chunk:{chunk_id}"
    if graph.get_node(chunk_node_id) is None:
        # Soft 404 — distinguish from "graph empty" 503.
        raise HTTPException(
            status_code=404,
            detail={
                "error": "chunk_not_found",
                "chunk_id": chunk_node_id,
                "disclaimer": DISCLAIMER_TEXT,
                "watermark": WATERMARK_VALUE,
            },
        )

    paths = graph.query_paths_to_chunk(
        chunk_node_id, max_paths=max_paths, max_hops=max_hops,
    )

    report_ids_set = set()
    diff_point_ids_set = set()
    for p in paths:
        for n in p.nodes:
            if n.kind == NodeKind.REPORT:
                report_ids_set.add(n.node_id)
            elif n.kind == NodeKind.DIFF_POINT:
                diff_point_ids_set.add(n.node_id)

    return ChunkCitationResponse(
        chunk_id=chunk_node_id,
        paths=[_path_to_payload(p) for p in paths],
        report_ids=sorted(report_ids_set),
        diff_point_ids=sorted(diff_point_ids_set),
        path_count=len(paths),
    )


@router.get("/diff/{diff_point_id:path}", response_model=DiffPointCitationResponse)
def citation_for_diff_point(
    diff_point_id: str,
    request: Request,
    patient_id: Optional[str] = Query(default=None),
    max_paths: int = Query(default=4, ge=1, le=32),
    max_hops: int = Query(default=4, ge=1, le=10),
) -> DiffPointCitationResponse:
    """Return every provenance path that lands at ``diff_point_id``.

    URL pattern uses ``{diff_point_id:path}`` so dots / pipes / colons in
    the id survive URL decoding (FastAPI default restricts ``:`` etc.
    but ``:path`` is permissive).
    """
    graph = _ensure_graph(request, patient_id=patient_id)
    if graph is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "citation_graph_unavailable",
                "message": "no diff_points registered for this app",
                "degraded": True,
                "disclaimer": DISCLAIMER_TEXT,
                "watermark": WATERMARK_VALUE,
            },
        )

    dp_node_id = diff_point_id if diff_point_id.startswith("dp:") else f"dp:{diff_point_id}"
    if graph.get_node(dp_node_id) is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "diff_point_not_found",
                "diff_point_id": dp_node_id,
                "disclaimer": DISCLAIMER_TEXT,
                "watermark": WATERMARK_VALUE,
            },
        )

    paths = graph.query_paths_to_diff_point(
        dp_node_id, max_paths=max_paths, max_hops=max_hops,
    )

    report_ids_set = set()
    chunk_ids_set = set()
    for p in paths:
        for n in p.nodes:
            if n.kind == NodeKind.REPORT:
                report_ids_set.add(n.node_id)
            elif n.kind == NodeKind.CHUNK:
                chunk_ids_set.add(n.node_id)

    return DiffPointCitationResponse(
        diff_point_id=dp_node_id,
        paths=[_path_to_payload(p) for p in paths],
        report_ids=sorted(report_ids_set),
        chunk_ids=sorted(chunk_ids_set),
        path_count=len(paths),
    )


@router.get("/graph", response_model=GraphSummaryResponse)
def citation_graph_dump(
    request: Request,
    patient_id: Optional[str] = Query(default=None),
    include_payloads: bool = Query(default=True),
    max_nodes: int = Query(default=1000, ge=1, le=10000),
    max_edges: int = Query(default=5000, ge=1, le=50000),
) -> GraphSummaryResponse:
    """Dump the (optionally patient-filtered) citation graph.

    Used by:
    * the evidence exporter (writes JSON-LD into the flight-check ZIP).
    * the SPA `CitationDrawer` admin panel.
    * ad-hoc curl-based debugging.

    Bounded by ``max_nodes`` / ``max_edges`` so a runaway registry
    doesn't blow up the response. When truncated, a ``*_truncated=true``
    marker is included via headers by the SPA's instrumentation (the
    body itself stays valid JSON).
    """
    graph = _ensure_graph(request, patient_id=patient_id)
    if graph is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "citation_graph_unavailable",
                "message": "no reports / diff_points registered for this app",
                "degraded": True,
                "disclaimer": DISCLAIMER_TEXT,
                "watermark": WATERMARK_VALUE,
            },
        )

    dump = graph.to_dict(include_payloads=include_payloads)
    nodes = dump["nodes"][:max_nodes]
    edges = dump["edges"][:max_edges]

    return GraphSummaryResponse(
        patient_id=patient_id,
        node_count=len(nodes),
        edge_count=len(edges),
        node_kind_counts=dump.get("node_kind_counts", {}),
        nodes=nodes,
        edges=edges,
    )


__all__ = [
    "router",
    "CitationPathPayload",
    "ChunkCitationResponse",
    "DiffPointCitationResponse",
    "GraphSummaryResponse",
    "HealthResponse",
]
