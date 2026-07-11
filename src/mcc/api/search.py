"""FastAPI ``/search`` route — agentic retrieval over one patient's reports.

This module exposes a single POST endpoint that takes a natural-language
query (and optional filters) and returns a structured ``SearchResult``
JSON payload: ranked ``top_k_reports`` with their matched chunk_ids,
any LLM-hallucination warnings, and ``degraded=true`` when the LLM
re-ranker was unavailable.

Endpoint contract
-----------------

POST ``/search``

* Body (``application/json``):

  .. code-block:: json

     {
       "query": "近三年空腹血糖变化",
       "patient_id": "P-0001",
       "topk": 20,
       "force_degraded": false
     }

* 200 OK — :class:`SearchResult` JSON
* 422 — invalid body / missing ``query`` or ``patient_id``
* 503 — degraded retriever that refused to run (``force_degraded`` off
  *and* the LLM endpoint was down)

A future ``/search/stream`` (T29) will add SSE delivery for incremental
display; this endpoint stays batch-only so it is cheap to cache and easy
to audit.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..retrieve import (
    AgenticRetriever,
    Embedder,
    HashEmbedder,
    QueryPlan,
    SearchResult,
    SqliteVecStore,
    SynonymExpander,
    VectorStore,
    build_default_retriever,
    default_expander,
    parse_query,
)
from .sse import sse_response


router = APIRouter(prefix="/search", tags=["search"])


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    """POST /search body schema."""

    query: str = Field(..., min_length=1, description="Natural-language query.")
    patient_id: str = Field(..., min_length=1, description="MPI / local patient id.")
    topk: int = Field(20, ge=1, le=200, description="Maximum number of reports to return.")
    force_degraded: bool = Field(
        False,
        description="If true, skip the LLM re-ranker entirely and run keyword-only.",
    )
    stream: bool = Field(
        False,
        description="When true on /search/stream, deliver results as Server-Sent Events.",
    )


class SearchResponse(BaseModel):
    """POST /search response schema — mirrors SearchResult.to_dict()."""

    query: str
    patient_id: str
    top_k_reports: list
    raw_hits: list
    degraded: bool
    degraded_reason: Optional[str]
    warnings: list
    llm_called: bool
    hallucination_discarded: int
    used_rerank: bool
    stages_trace: list
    parsed_query: Optional[dict] = None  # QueryPlan.to_dict() (T18)


# ---------------------------------------------------------------------------
# App-state wiring (mirrors the /bundle/{patient_id} pattern)
# ---------------------------------------------------------------------------


def _resolve_retriever(request, force_degraded: bool) -> AgenticRetriever:
    """Build an AgenticRetriever from FastAPI app.state.

    * ``state.embedder`` (optional) — pre-built embedder instance
    * ``state.vector_store`` (optional) — pre-built vector store
    * ``state.reports_by_patient`` (required for keyword filter) — ``Dict[str, List[Report]]``
    * ``state.llm_client`` (optional) — pre-built LLMClient
    * ``state.synonym_expander`` (optional, T19) — pre-built
      :class:`SynonymExpander`; defaults to a fresh instance with the
      built-in medical terminology dictionary.

    If any are missing we fall back to :func:`build_default_retriever`,
    which always works (it returns a hash-embedder / sqlite-vec store
    and an SglangClient that auto-degrades when no endpoint is set).
    """
    state = request.app.state

    embedder: Embedder = getattr(state, "embedder", None) or HashEmbedder()
    vector_store: VectorStore = getattr(state, "vector_store", None)
    if vector_store is None:
        try:
            vector_store = SqliteVecStore()
        except Exception:
            # SQLite-vec requires SQLITE_DSN or the bundled extension.
            # Default to a hash-based vector store via build_default_retriever.
            vector_store = None  # type: ignore[assignment]

    # T19: synonym expander (bidirectional medical-term expansion for
    # vector recall + keyword filter).
    expander: SynonymExpander = getattr(state, "synonym_expander", None) or default_expander()

    # Reports lookup (for keyword filter + report_type enrichment).
    reports = []
    reports_by_patient = getattr(state, "reports_by_patient", None)
    if isinstance(reports_by_patient, dict):
        # We don't know the patient_id here yet — bind all known reports so
        # the router can search across them. The patient_id filter is still
        # applied at the vector-store level.
        for items in reports_by_patient.values():
            reports.extend(items)

    llm_client = getattr(state, "llm_client", None)
    if force_degraded:
        # Force the router down the degraded path by setting llm_client=None.
        llm_client = None

    # If we have a real vector_store, build a fully-wired retriever.
    if vector_store is not None:
        return AgenticRetriever(
            embedder=embedder,
            vector_store=vector_store,
            reports=reports,
            llm_client=llm_client,
            expander=expander,
        )

    # Otherwise fall back to the all-defaults factory; always succeeds.
    return build_default_retriever(
        reports=reports,
        llm_client=llm_client,
        expander=expander,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "",
    summary="Run an agentic retrieval query against one patient's reports.",
)
def search(req: SearchRequest, request: Request) -> SearchResponse:
    """Run the agentic retrieval pipeline and return a structured result."""
    # T18: parse the natural-language query into a structured QueryPlan
    # so downstream consumers (UI, audit, diff pipeline) can reason about
    # intent (time window, items, op) without re-parsing the raw text.
    plan: QueryPlan = parse_query(req.query, patient_id=req.patient_id)
    # Effective degraded flag: explicit force_degraded OR user-flagged in query.
    effective_force_degraded = bool(req.force_degraded or plan.flags.degraded)

    retriever = _resolve_retriever(request, force_degraded=effective_force_degraded)
    # T23: pass parsed time_window so the agentic retriever can apply
    # time-anchor validation. None → no validation (preserves prior behavior).
    result: SearchResult = retriever.search(
        req.query, req.patient_id, topk=req.topk, time_window=plan.time_window
    )
    if result.degraded and not retriever.allow_degraded:
        # Caller explicitly said no degraded mode allowed, so 503.
        raise HTTPException(
            status_code=503,
            detail={
                "degraded_reason": result.degraded_reason,
                "warnings": result.warnings,
            },
        )
    payload = result.to_dict()
    payload["parsed_query"] = plan.to_dict()
    return SearchResponse(**payload)


@router.post(
    "/stream",
    summary="Run search and stream the ranked findings as Server-Sent Events.",
)
def search_stream(req: SearchRequest, request: Request):
    """SSE variant of /search for low-latency UI rendering.

    The endpoint computes the same auditable SearchResponse as the batch route,
    then streams status, optional degraded notice, ranked hits, and final payload.
    Keeping the same SearchRequest contract lets the SPA switch between batch and
    streaming without changing validation or audit semantics.
    """

    response = search(req, request)
    payload = response.model_dump(mode="json")

    stream_degraded = bool(payload.get("degraded") or req.force_degraded)

    async def events() -> AsyncIterator[dict]:
        yield {
            "event": "status",
            "type": "status",
            "text": "正在检索患者历史医技报告…",
            "patient_id": payload["patient_id"],
        }
        if stream_degraded:
            yield {
                "event": "degraded",
                "type": "degraded",
                "text": payload.get("degraded_reason") or "LLM 精排已跳过或不可用，已切换为关键词+时间排序降级路径。",
                "degraded": True,
            }
        for idx, report in enumerate(payload.get("top_k_reports") or [], start=1):
            accession_no = report.get("accession_no") or report.get("report_id") or f"rank-{idx}"
            score = report.get("score") or report.get("rerank_score") or report.get("keyword_score")
            yield {
                "event": "hit",
                "type": "hit",
                "rank": idx,
                "accession_no": accession_no,
                "score": score,
                "text": f"命中报告 {idx}: {accession_no}",
                "report": report,
            }
        yield {
            "event": "done",
            "type": "done",
            "text": "检索完成，可点击命中报告查看原文段落。",
            "payload": payload,
            "degraded": stream_degraded,
        }

    return sse_response(events(), degraded=stream_degraded)


@router.get(
    "/stream",
    summary="EventSource-compatible search stream endpoint.",
)
def search_stream_get(
    query: str,
    patient_id: str,
    request: Request,
    topk: int = 20,
    force_degraded: bool = False,
):
    """GET variant for browser EventSource, which cannot send POST bodies."""

    req = SearchRequest(
        query=query,
        patient_id=patient_id,
        topk=topk,
        force_degraded=force_degraded,
        stream=True,
    )
    return search_stream(req, request)


@router.get(
    "/health",
    summary="Liveness probe for the search subsystem.",
)
def search_health() -> dict:
    return {"status": "ok", "module": "mcc.api.search"}


__all__ = ["router", "SearchRequest", "SearchResponse", "search_stream", "search_stream_get"]
