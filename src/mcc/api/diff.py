"""FastAPI ``/diff`` route — rule-channel + LLM-channel diff pipeline (T9 + T10).

This module exposes a single POST endpoint that takes a ``patient_id``
(plus optional ``query`` and ``force_degraded`` flags) and returns the
output of :class:`mcc.diff.pipeline.DiffPipeline.run`:

* a flat list of :class:`~mcc.diff.models.DiffPoint` records (rule channel);
* an LLM-produced :class:`~mcc.llm.summarizer.SummarizerResult` (or
  :class:`~mcc.llm.summarizer.DegradedSummary` when the LLM is
  unavailable / produced unverified references);
* pipeline latency + LLM call metrics for the ``/metrics`` endpoint.

Endpoint contract
-----------------

POST ``/diff``

* Body (``application/json``):

  .. code-block:: json

     {
       "patient_id": "P-0001",
       "query": "近三年空腹血糖变化趋势",
       "force_degraded": false
     }

* 200 OK — :class:`DiffResponse` JSON payload (rule + LLM combined).
* 422 — missing ``patient_id``.
* 503 — rule channel produced zero diff points AND ``force_degraded``
  is set (rare; usually the rule-only path is the *desired* degraded
  answer, so it just returns 200 with ``degraded=true``).

The route is stateless w.r.t. the report registry; it pulls reports via
the same ``state.reports_by_patient`` lookup as ``/bundle/{patient_id}``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ..diff import MultiItemAnomaly
from ..diff.pipeline import DiffPipeline, PipelineResult, keyword_summary
from ..ingest.schema import Report
from ..llm.summarizer import (
    DegradedSummary,
    HighLevelFinding,
    LlmSummarizer,
    SummarizerResult,
)
from ..retrieve.query_parser import QueryPlan, parse_query
from ..retrieve.router import SglangClient
from .sse import sse_response


router = APIRouter(prefix="/diff", tags=["diff"])


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class DiffRequest(BaseModel):
    """POST /diff body schema."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(..., min_length=1, description="MPI / local patient id.")
    query: Optional[str] = Field(
        default=None,
        description="Optional natural-language query; passed to the LLM channel.",
    )
    force_degraded: bool = Field(
        default=False,
        description="Skip the LLM entirely; return rule-only summary.",
    )
    multi_item: bool = Field(
        default=True,
        description=(
            "When true (default), also run the MultiItemAnomalyDetector (T20) "
            "and emit multi_item_anomalies in the response. Set to false to "
            "skip the cluster-level pass for the cheapest fast path."
        ),
    )
    stream: bool = Field(
        default=False,
        description="When true on /diff/stream, deliver summary and diff points as Server-Sent Events.",
    )


class DiffSummaryResponse(BaseModel):
    """Mirror of either SummarizerResult or DegradedSummary for transport."""

    model_config = ConfigDict(extra="ignore")

    summary_text: str
    referenced_chunk_ids: List[str] = Field(default_factory=list)
    high_level_findings: List[HighLevelFinding] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    notes: Optional[str] = None

    disclaimer: Optional[str] = None
    watermark: Optional[str] = None

    is_degraded: bool = False
    degraded_reason: Optional[str] = None

    prompt_template_version: Optional[str] = None
    output_schema_version: Optional[str] = None
    model: Optional[str] = None
    endpoint: Optional[str] = None
    latency_ms: int = 0


class DiffResponse(BaseModel):
    """Top-level response - rule channel + LLM channel + stats."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str
    query: Optional[str] = None
    diff_points: List[Dict[str, Any]] = Field(default_factory=list)
    summary: DiffSummaryResponse
    keyword_summary: Optional[str] = None
    diff_point_count: int = 0
    change_points: List[Dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Single-item statistical turning points (T21) detected with "
            "PELT / BOCPD / sliding Z-score and linked back to DiffPoint evidence."
        ),
    )
    change_point_count: int = Field(
        default=0, ge=0,
        description="Number of T21 change points emitted.",
    )
    multi_item_anomalies: List[Dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "High-level cross-item sync clusters (T20). Each entry is a "
            "JSON dump of MultiItemAnomaly.to_audit_safe_dict()."
        ),
    )
    multi_item_count: int = Field(
        default=0, ge=0,
        description="Number of T20 multi-item anomalies emitted.",
    )
    ref_range_drifts: List[Dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Reference range drifts emitted by T24. Each entry is a JSON dump "
            "of RefRangeDrift.to_audit_safe_dict() — surfaces 'this lab item "
            "had a different reference dictionary between report A and report B'."
        ),
    )
    ref_range_drift_count: int = Field(
        default=0, ge=0,
        description="Number of T24 reference range drifts emitted.",
    )
    degraded: bool = False
    pipeline_latency_ms: int = 0
    parsed_query: Optional[dict] = None  # QueryPlan.to_dict() (T18)


# ---------------------------------------------------------------------------
# App-state wiring (mirrors /search and /bundle patterns)
# ---------------------------------------------------------------------------


def _resolve_reports(request: Request, patient_id: str) -> List[Report]:
    """Pull reports for ``patient_id`` from ``state.reports_by_patient``."""
    lookup = getattr(request.app.state, "reports_by_patient", None)
    if lookup is None:
        raise HTTPException(
            status_code=503,
            detail="no reports registry wired into app.state.reports_by_patient",
        )
    if not isinstance(lookup, dict):
        raise HTTPException(
            status_code=500,
            detail="reports_by_patient must be a Dict[str, List[Report]]",
        )
    reports = list(lookup.get(patient_id, []))
    return reports


def _resolve_llm_client(request: Request, force_degraded: bool) -> Optional[SglangClient]:
    """Look up an SGLang client; honor ``force_degraded``."""
    if force_degraded:
        return None
    return getattr(request.app.state, "llm_client", None)


def _summary_to_response(summary) -> DiffSummaryResponse:
    """Coerce ``SummarizerResult | DegradedSummary`` into ``DiffSummaryResponse``."""
    if isinstance(summary, SummarizerResult):
        return DiffSummaryResponse(
            summary_text=summary.summary_text,
            referenced_chunk_ids=list(summary.referenced_chunk_ids),
            high_level_findings=list(summary.high_level_findings),
            warnings=list(summary.warnings),
            notes=summary.notes,
            disclaimer=summary.disclaimer,
            watermark=summary.watermark,
            is_degraded=False,
            degraded_reason=None,
            prompt_template_version=summary.prompt_template_version,
            output_schema_version=summary.output_schema_version,
            model=summary.model,
            endpoint=summary.endpoint,
            latency_ms=summary.latency_ms,
        )
    if isinstance(summary, DegradedSummary):
        return DiffSummaryResponse(
            summary_text=summary.summary_text,
            referenced_chunk_ids=list(getattr(summary, "referenced_chunk_ids", []) or []),
            high_level_findings=list(getattr(summary, "high_level_findings", []) or []),
            warnings=list(summary.warnings or []),
            notes=getattr(summary, "notes", None),
            disclaimer=getattr(summary, "disclaimer", None),
            watermark=getattr(summary, "watermark", None),
            is_degraded=True,
            degraded_reason=getattr(summary, "reason", None) or "llm_unavailable",
            prompt_template_version=None,
            output_schema_version=None,
            model=None,
            endpoint=None,
            latency_ms=int(getattr(summary, "latency_ms", 0) or 0),
        )
    # Fallback — best-effort mapping from dataclass / dict.
    return DiffSummaryResponse(
        summary_text=getattr(summary, "summary_text", "") or "",
        is_degraded=True,
        warnings=list(getattr(summary, "warnings", []) or []),
        degraded_reason="unknown_shape",
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "",
    summary="Run the diff pipeline (rule + LLM) for one patient.",
)
def diff_endpoint(req: DiffRequest, request: Request) -> DiffResponse:
    """Return the diff points + LLM summary (or degraded fallback)."""
    reports = _resolve_reports(request, req.patient_id)
    if not reports:
        raise HTTPException(
            status_code=404,
            detail={
                "patient_id": req.patient_id,
                "empty": True,
                "message": "no reports for this patient",
            },
        )

    # T18: parse the optional natural-language query into a QueryPlan so
    # downstream consumers (UI, audit, future diff routing) can reason
    # about intent.  Empty / None query → empty QueryPlan with warning.
    plan: Optional[QueryPlan] = (
        parse_query(req.query or "", patient_id=req.patient_id)
        if req.query
        else None
    )
    # Effective degraded flag: explicit OR user-flagged.
    effective_force_degraded = bool(
        req.force_degraded or (plan.flags.degraded if plan else False)
    )

    llm_client = _resolve_llm_client(request, effective_force_degraded)
    summarizer = LlmSummarizer(llm_client=llm_client) if llm_client is not None else None
    pipeline = DiffPipeline(summarizer=summarizer)

    try:
        result: PipelineResult = pipeline.run(
            reports=reports,
            query=req.query or "",
            patient_id=req.patient_id,
        )
    except ValueError as exc:  # noqa: BLE001 - propagate validation failures as 422
        raise HTTPException(
            status_code=422,
            detail={"error": "invalid_input", "message": str(exc)},
        ) from exc

    summary_resp = _summary_to_response(result.llm_summary)
    diff_points_dump: List[Dict[str, Any]] = []
    for dp in result.diff_points:
        # DiffPoint is a Pydantic model so model_dump(mode="json") is safe.
        try:
            diff_points_dump.append(dp.model_dump(mode="json"))
        except Exception:  # pragma: no cover - defensive
            diff_points_dump.append({"repr": repr(dp)})

    change_points_dump: List[Dict[str, Any]] = []
    for cp in result.change_points:
        try:
            change_points_dump.append(cp.model_dump(mode="json"))
        except Exception:  # pragma: no cover - defensive
            change_points_dump.append({"repr": repr(cp)})

    # T20: surface multi-item sync anomalies to the SPA. When the caller sets
    # multi_item=False we drop the cluster-level pass entirely; the rule
    # channel's diff_points still flow normally.
    multi_item_dump: List[Dict[str, Any]] = []
    if req.multi_item:
        for mia in result.multi_item_anomalies:
            try:
                multi_item_dump.append(mia.to_audit_safe_dict())
            except Exception:  # pragma: no cover - defensive
                multi_item_dump.append({"repr": repr(mia)})

    # T24: surface reference-range drifts (always emitted by the pipeline;
    #     not gated by ``multi_item`` since they answer a different question).
    drift_dump: List[Dict[str, Any]] = []
    for dr in result.ref_range_drifts:
        try:
            drift_dump.append(dr.to_audit_safe_dict())
        except Exception:  # pragma: no cover - defensive
            drift_dump.append({"repr": repr(dr)})

    ks = None
    if summary_resp.is_degraded and not summary_resp.summary_text:
        ks = keyword_summary(result.diff_points) or result.keyword_summary or None

    return DiffResponse(
        patient_id=req.patient_id,
        query=req.query,
        diff_points=diff_points_dump,
        summary=summary_resp,
        keyword_summary=ks,
        diff_point_count=len(result.diff_points),
        change_points=change_points_dump,
        change_point_count=len(change_points_dump),
        multi_item_anomalies=multi_item_dump,
        multi_item_count=len(multi_item_dump),
        ref_range_drifts=drift_dump,
        ref_range_drift_count=len(drift_dump),
        degraded=summary_resp.is_degraded,
        pipeline_latency_ms=int(result.total_latency_ms),
        parsed_query=plan.to_dict() if plan else None,
    )


def _chunk_text(text: str, size: int = 18) -> list[str]:
    """Small deterministic token-ish chunks for SSE rendering."""

    if not text:
        return []
    return [text[i : i + size] for i in range(0, len(text), size)]


@router.post(
    "/stream",
    summary="Run diff and stream summary tokens as Server-Sent Events.",
)
def diff_stream(req: DiffRequest, request: Request):
    """SSE variant of /diff for progressive clinical summary rendering."""

    response = diff_endpoint(req, request)
    payload = response.model_dump(mode="json")
    summary = payload.get("summary") or {}
    summary_text = summary.get("summary_text") or payload.get("keyword_summary") or ""

    async def events() -> AsyncIterator[dict]:
        yield {
            "event": "status",
            "type": "status",
            "text": "正在执行跨报告差异点对比…",
            "patient_id": payload["patient_id"],
        }
        if payload.get("degraded"):
            yield {
                "event": "degraded",
                "type": "degraded",
                "text": summary.get("degraded_reason") or "LLM 摘要不可用，已切换为规则通道摘要。",
                "degraded": True,
            }
        for diff_point in payload.get("diff_points") or []:
            yield {
                "event": "diff_point",
                "type": "diff_point",
                "text": f"差异点：{diff_point.get('item_name', 'unknown')}",
                "diff_point": diff_point,
            }
        for token in _chunk_text(str(summary_text)):
            yield {"event": "token", "type": "token", "text": token, "degraded": bool(payload.get("degraded"))}
        yield {
            "event": "done",
            "type": "done",
            "text": "差异对比完成，所有差异点均可回溯到原报告段落。",
            "payload": payload,
            "degraded": bool(payload.get("degraded")),
        }

    return sse_response(events(), degraded=bool(payload.get("degraded")))


@router.get(
    "/stream",
    summary="EventSource-compatible diff stream endpoint.",
)
def diff_stream_get(
    patient_id: str,
    request: Request,
    query: Optional[str] = None,
    force_degraded: bool = False,
    multi_item: bool = True,
):
    """GET variant for browser EventSource, which cannot send POST bodies."""

    req = DiffRequest(
        patient_id=patient_id,
        query=query,
        force_degraded=force_degraded,
        multi_item=multi_item,
        stream=True,
    )
    return diff_stream(req, request)


@router.get(
    "/health",
    summary="Liveness probe for the diff subsystem.",
)
def diff_health() -> dict:
    return {"status": "ok", "module": "mcc.api.diff"}


__all__ = ["router", "DiffRequest", "DiffResponse", "DiffSummaryResponse", "diff_stream", "diff_stream_get"]
