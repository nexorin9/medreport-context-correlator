"""FastAPI routes for the M4 audit subsystem (T11, T30).

Endpoints
---------

* ``POST /audit/event``       — append one event to the chain.
* ``POST /audit/override``    — clinician override留痕 (adopt / amend / reject)
                                with PKI dual-sign stub evaluation (T30).
* ``GET  /audit/{session_id}``— return all events for a session.
* ``POST /audit/verify``      — run :meth:`AuditChain.verify`.
* ``GET  /audit/head``        — return head_hash + length.
* ``POST /audit/evidence/{patient_id}`` — export evidence ZIP.

The router deliberately does **not** enforce authentication; auth is
the responsibility of an outer layer. T30 wires the
:mod:`mcc.api.auth` PKI dual-sign stub for the override route.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path as _PathLib
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from ..audit.audit_event import (
    AuditEvent,
    AuditSubtype,
    OverrideDecision,
    make_override_event,
)
from ..audit.evidence_export import EvidenceExporter
from ..audit.search import (
    AuditSearch,
    AuditSearchQuery,
    AuditSearchResult,
)
from ..audit.sm3_chain import AuditChain, get_default_chain
from ..audit.version_search import (
    VersionQuery,
    VersionSearchResult,
    diff_sessions_by_version,
    find_events_by_version,
)
from ..config.model_registry import get_registry
from .auth import DualSignSigner, evaluate_dual_sign_policy

logger = logging.getLogger(__name__)


router = APIRouter(prefix="/audit", tags=["audit"])


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class AppendEventRequest(BaseModel):
    """Body for POST /audit/event."""

    model_config = ConfigDict(extra="forbid")

    event: Dict[str, Any] = Field(
        ..., description="AuditEvent-shaped JSON object (event_id required)."
    )


class AppendEventResponse(BaseModel):
    """Response after append."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    prev_hash: Optional[str]
    curr_hash: Optional[str]
    length: int


class VerifyResponse(BaseModel):
    """Response from /audit/verify."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    length: int
    bad_index: Optional[int] = None
    bad_reason: Optional[str] = None
    head_hash: Optional[str] = None


class EvidenceExportRequest(BaseModel):
    """Body for POST /audit/evidence/{patient_id}."""

    model_config = ConfigDict(extra="forbid")

    session_id: Optional[str] = Field(default=None)
    diff_points: List[Dict[str, Any]] = Field(default_factory=list)
    out_filename: Optional[str] = Field(
        default=None,
        description="Optional file name. If omitted a timestamped name is generated.",
    )


# ---------------------------------------------------------------------------
# T30 — override request / response
# ---------------------------------------------------------------------------


class OverrideRequest(BaseModel):
    """Body for POST /audit/override.

    The clinician's override decision is captured here. ``free_text`` is
    mandatory: the schema validator refuses an empty rationale and the
    API also cross-checks it server-side so a misbehaving client cannot
    bypass the requirement by patching JSON.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1, description="Clinical session id.")
    patient_id: Optional[str] = Field(
        default=None,
        description="Patient id. Falls back to the most recent session event if omitted.",
    )
    decision: str = Field(..., description="accept / amend / reject.")
    diff_point_id: Optional[str] = Field(
        default=None,
        description="Stable diff_point id (item_name|curr_value) the override applies to.",
    )
    free_text: str = Field(..., min_length=1, description="Clinician free-text rationale.")
    username: Optional[str] = Field(default=None, description="Clinician display name.")
    staff_no: Optional[str] = Field(default=None, description="Clinician 工号.")
    role: Optional[str] = Field(default=None, description="Role hint (clinician / intern / ...).")
    force_dual_sign: Optional[bool] = Field(
        default=None,
        description="Force PKI dual-sign even if policy would not trigger it (manual override).",
    )
    extra: Optional[Dict[str, Any]] = Field(
        default=None, description="Free-form extras stashed in payload."
    )


class OverrideResponse(BaseModel):
    """Response after a successful override audit."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    session_id: str
    decision: str
    diff_point_id: Optional[str]
    dual_sign_required: bool
    dual_sign_reasons: List[str] = Field(default_factory=list)
    dual_sign_stub: Optional[Dict[str, Any]] = None
    prev_hash: Optional[str]
    curr_hash: Optional[str]
    length: int


# ---------------------------------------------------------------------------
# App-state helpers
# ---------------------------------------------------------------------------


def _resolve_chain(request) -> AuditChain:
    """Look up an AuditChain from app.state; fall back to the default."""
    chain: Optional[AuditChain] = getattr(request.app.state, "audit_chain", None)
    return chain or get_default_chain()


def _resolve_session_patient(
    request: Request,
    chain: AuditChain,
    session_id: str,
    explicit_patient_id: Optional[str],
) -> str:
    """Recover the patient id for a session when the client omitted it.

    Walks the existing chain tail backwards looking for the most recent
    event with ``session_id`` matching. Falls back to 'UNKNOWN' only if
    no prior events exist for the session (which the API also accepts so
    a brand-new client can still record the first override).
    """
    if explicit_patient_id:
        return explicit_patient_id
    for event in reversed(list(chain.iter_events())):
        if event.session_id != session_id:
            continue
        if event.patient is not None:
            return event.patient.patient_id
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "/event",
    summary="Append one AuditEvent to the chain.",
)
def append_event(req: AppendEventRequest, request: Request) -> AppendEventResponse:
    """Append an event. Returns the computed hash triple."""
    try:
        event = AuditEvent.model_validate(req.event)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": "invalid_event", "message": str(exc)},
        ) from exc

    chain = _resolve_chain(request)
    event = chain.append(event)
    head_hash, length = chain.head()
    return AppendEventResponse(
        event_id=event.event_id,
        prev_hash=event.prev_hash,
        curr_hash=event.curr_hash,
        length=length,
    )


# NOTE: Specific literal paths (``/verify``, ``/head``, ``/health``,
# ``/override``, ``/evidence``) MUST be declared BEFORE the parameterised
# ``/{session_id}`` route, otherwise Starlette matches ``/audit/head``
# against the path parameter and we return a session list instead of
# the chain head. Same for ``/audit/health``.


@router.post(
    "/override",
    summary="Record a clinician override (accept / amend / reject) on a DiffPoint.",
    response_model=OverrideResponse,
)
def post_override(req: OverrideRequest, request: Request) -> OverrideResponse:
    """Append a typed ``subtype='override'`` AuditEvent to the chain.

    Side effects (in order):

    1. Validate the decision enum and non-empty free text.
    2. Resolve the patient id (explicit or from the session history).
    3. Run the PKI dual-sign policy (see :mod:`mcc.api.auth`) to decide
       whether the override is high-sensitivity; when required, attach
       the deterministic stub payload.
    4. Build the :class:`AuditEvent` and append it to the SM3 chain.
    5. Return the chain head pointer + stub metadata to the SPA.
    """
    free_text = (req.free_text or "").strip()
    if not free_text:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "invalid_override",
                "message": "free_text 不能为空（医师必须填写留痕理由）",
            },
        )

    try:
        decision = OverrideDecision(req.decision)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "invalid_decision",
                "message": f"decision={req.decision!r} 不在 [accept, amend, reject] 之列",
                "allowed": [d.value for d in OverrideDecision],
            },
        ) from exc

    chain = _resolve_chain(request)
    patient_id = _resolve_session_patient(
        request, chain, req.session_id, req.patient_id
    )

    # Step 3 — PKI dual-sign policy evaluation. Force-on for explicit
    # ``force_dual_sign=True`` regardless of policy.
    decision_obj = evaluate_dual_sign_policy(
        decision=decision,
        diff_point_id=req.diff_point_id,
        role=req.role,
        free_text=free_text,
    )
    dual_sign_required = bool(req.force_dual_sign) or decision_obj.dual_sign_required
    # Re-issue stub if forced even when policy didn't trigger.
    dual_sign_stub = decision_obj.dual_sign_stub
    if dual_sign_required and dual_sign_stub is None:
        dual_sign_stub = DualSignSigner().issue_stub(
            diff_point_id=req.diff_point_id,
            decision=decision,
            free_text=free_text,
            username=req.username,
            staff_no=req.staff_no,
        )
    # Always keep the trigger reasons so reviewers can audit even
    # non-required overrides.
    dual_sign_reasons = list(decision_obj.reasons)
    if req.force_dual_sign and not dual_sign_reasons:
        dual_sign_reasons.append("manual force_dual_sign=true")

    event_id = f"ovr-{uuid.uuid4().hex}"
    event = make_override_event(
        event_id=event_id,
        patient_id=patient_id,
        decision=decision,
        diff_point_id=req.diff_point_id,
        free_text=free_text,
        username=req.username,
        staff_no=req.staff_no,
        role=req.role,
        dual_sign_required=dual_sign_required,
        dual_sign_stub=dual_sign_stub,
        session_id=req.session_id,
        extra=req.extra,
    )

    event = chain.append(event)
    head_hash, length = chain.head()

    logger.info(
        "audit/override event_id=%s decision=%s dual_sign=%s reasons=%s",
        event.event_id, decision.value, dual_sign_required, dual_sign_reasons,
    )

    return OverrideResponse(
        event_id=event.event_id,
        session_id=req.session_id,
        decision=decision.value,
        diff_point_id=req.diff_point_id,
        dual_sign_required=dual_sign_required,
        dual_sign_reasons=dual_sign_reasons,
        dual_sign_stub=dual_sign_stub,
        prev_hash=event.prev_hash,
        curr_hash=event.curr_hash,
        length=length,
    )


@router.post(
    "/verify",
    summary="Run SM3 chain verification end-to-end.",
)
def verify_chain(request: Request) -> VerifyResponse:
    chain = _resolve_chain(request)
    result = chain.verify()
    return VerifyResponse(**result.to_dict())


@router.get(
    "/head",
    summary="Return the chain head pointer + length.",
)
def head(request: Request) -> Dict[str, Any]:
    chain = _resolve_chain(request)
    h, n = chain.head()
    return {"head_hash": h, "length": n}


@router.get(
    "/health",
    summary="Liveness probe for the audit subsystem.",
)
def audit_health() -> dict:
    chain = get_default_chain()
    h, n = chain.head()
    return {
        "status": "ok",
        "module": "mcc.api.audit",
        "head_hash": h,
        "length": n,
        "supported_subtypes": [s.value for s in AuditSubtype],
        "override_decisions": [d.value for d in OverrideDecision],
    }


# ---------------------------------------------------------------------------
# T32 — full-text + structured audit search
# ---------------------------------------------------------------------------


@router.get(
    "/search",
    summary="Full-text + structured audit-event search (T32).",
)
def search_audit(
    request: Request,
    patient_id: Optional[str] = Query(
        default=None, description="Filter by patient MPI id.",
    ),
    session_id: Optional[str] = Query(
        default=None, description="Filter by clinical session id.",
    ),
    subtype: Optional[str] = Query(
        default=None,
        description=(
            "Comma-separated list of subtypes "
            "(query/prompt/llm_output/diff/override/ingest/evidence/search/bundle)."
        ),
    ),
    outcome: Optional[str] = Query(
        default=None,
        description="Comma-separated list of outcomes (success/minor/serious/critical).",
    ),
    override_decision: Optional[str] = Query(
        default=None,
        description="Comma-separated list of override decisions (accept/amend/reject).",
    ),
    recorded_from: Optional[str] = Query(
        default=None,
        description="Lower bound (ISO-8601) on recorded_at (inclusive).",
    ),
    recorded_to: Optional[str] = Query(
        default=None,
        description="Upper bound (ISO-8601) on recorded_at (inclusive).",
    ),
    free_text: Optional[str] = Query(
        default=None,
        description="Substring match over action / payload / agent / entity surfaces.",
    ),
    page: int = Query(default=1, ge=1, description="1-based page index."),
    page_size: int = Query(default=50, ge=1, le=500, description="Page size (1..500)."),
    fmt: str = Query(
        default="json",
        description="Response format: 'json' (default) or 'jsonld' or 'csv'.",
        pattern="^(json|jsonld|csv)$",
    ),
) -> Any:
    """Search the audit chain with structured + free-text filters.

    Supports pagination, subtype / outcome / override-decision filters and
    an ISO-8601 time window. The response carries ``disclaimer`` and
    ``watermark`` so any UI that renders the JSON can preserve the audit
    invariants.

    Format flags:

    * ``?fmt=json`` (default) — :meth:`AuditSearchResult.to_dict`.
    * ``?fmt=jsonld`` — :meth:`AuditSearchResult.to_jsonld`.
    * ``?fmt=csv`` — :meth:`AuditSearchResult.to_csv` (CSV text body).
    """
    chain = _resolve_chain(request)
    search = AuditSearch(chain=chain)

    # Parse comma-separated list filters via the same logic that the
    # underlying AuditSearch uses; empty / whitespace tokens are dropped.
    def _split(value: Optional[str]) -> Optional[List[str]]:
        if value is None:
            return None
        parts = [p.strip() for p in value.split(",")]
        parts = [p for p in parts if p]
        return parts or None

    q = AuditSearchQuery(
        patient_id=patient_id,
        session_id=session_id,
        subtypes=_split(subtype),
        outcomes=_split(outcome),
        override_decisions=_split(override_decision),
        recorded_from=_parse_iso_dt(recorded_from),
        recorded_to=_parse_iso_dt(recorded_to),
        free_text=free_text,
        page=page,
        page_size=page_size,
    )
    result: AuditSearchResult = search.search(q)

    if fmt == "csv":
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse(
            content=result.to_csv(),
            media_type="text/csv; charset=utf-8",
            headers={
                "X-MCC-Disclaimer": "injected",
                "X-MCC-Watermark": "ai_summary=true",
            },
        )
    if fmt == "jsonld":
        return result.to_jsonld()
    return result.to_dict()


def _parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if value is None or value == "":
        return None
    try:
        # Accept either 'Z' suffix or explicit offset
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "invalid_iso_datetime",
                "message": f"{value!r} is not a valid ISO-8601 timestamp",
            },
        ) from exc


# ---------------------------------------------------------------------------
# T33 — model / prompt / schema version search + diff
# ---------------------------------------------------------------------------


@router.get(
    "/model-version",
    summary="Search audit events by model / prompt / schema version (T33).",
)
def search_by_version(
    request: Request,
    model_name: Optional[str] = Query(
        default=None, description="Exact model name match (e.g. 'Qwen2.5-7B-Instruct-AWQ').",
    ),
    model_version: Optional[str] = Query(
        default=None, description="Exact model version match.",
    ),
    prompt_template_version: Optional[str] = Query(
        default=None, description="Exact prompt template version match (e.g. 'v1.0.0').",
    ),
    output_schema_version: Optional[str] = Query(
        default=None, description="Exact output schema version match (e.g. 'v1.0.0').",
    ),
    patient_id: Optional[str] = Query(default=None, description="Filter by patient id."),
    session_id: Optional[str] = Query(default=None, description="Filter by session id."),
    subtype: Optional[str] = Query(
        default=None,
        description="Comma-separated subtype filter (llm_output / diff / override / ...).",
    ),
    page: int = Query(default=1, ge=1, description="1-based page index."),
    page_size: int = Query(default=50, ge=1, le=500, description="Page size (1..500)."),
) -> Dict[str, Any]:
    """Search the audit chain by the model / prompt / schema version triple.

    Used by reviewers answering "did we ever run prompt-template v1.0.0?"
    or "which patients received answers from model X?". The result envelope
    carries the canonical disclaimer + watermark so downstream UIs can
    surface them unchanged.
    """
    chain = _resolve_chain(request)
    q = VersionQuery(
        model_name=model_name,
        model_version=model_version,
        prompt_template_version=prompt_template_version,
        output_schema_version=output_schema_version,
        patient_id=patient_id,
        session_id=session_id,
        subtypes=_split(subtype) if subtype else None,
        page=page,
        page_size=page_size,
    )
    result: VersionSearchResult = find_events_by_version(chain, q)
    return result.to_dict()


@router.get(
    "/model-diff",
    summary="Diff two clinical sessions by their LLM event version triples (T33).",
)
def diff_sessions_model_version(
    request: Request,
    left_session: str = Query(..., min_length=1, description="Left-hand session id."),
    right_session: str = Query(..., min_length=1, description="Right-hand session id."),
    actor: Optional[str] = Query(
        default=None, description="Reviewer id to record in the version-history ledger.",
    ),
) -> Dict[str, Any]:
    """Compare two sessions by their LLM-event model + prompt + schema triples.

    Side effects:

    * Appends a ``model-history-diff`` entry to the :class:`ModelRegistry`
      version-history ledger (the registry is the long-lived audit trail
      that survives audit-chain rotation).
    """
    chain = _resolve_chain(request)
    diff = diff_sessions_by_version(
        chain, left_session=left_session, right_session=right_session,
    )

    # Record the diff invocation so flight-check can see who ran which diff.
    try:
        get_registry().append_history(
            actor=actor or "audit.model-diff",
            note=f"diff left={left_session} right={right_session}",
        )
    except Exception as exc:  # pragma: no cover — defensive
        diff.setdefault("warnings", []).append(
            f"failed to record diff invocation in registry: {exc!r}"
        )

    return diff


@router.get(
    "/{session_id}",
    summary="List all events for a session (optionally scoped to a patient).",
)
def list_session(
    request: Request,
    session_id: str = Path(..., min_length=1),
    patient_id: Optional[str] = None,
    include_overrides_only: Optional[bool] = None,
) -> Dict[str, Any]:
    chain = _resolve_chain(request)
    out: List[AuditEvent] = []
    for event in chain.iter_events():
        if event.session_id != session_id:
            continue
        if patient_id is not None:
            if event.patient is None or event.patient.patient_id != patient_id:
                continue
        if include_overrides_only and event.subtype != AuditSubtype.OVERRIDE:
            continue
        out.append(event)
    return {
        "session_id": session_id,
        "patient_id": patient_id,
        "count": len(out),
        "events": [e.model_dump(mode="json") for e in out],
    }


@router.post(
    "/evidence/{patient_id}",
    summary="Export a flight-check evidence ZIP for one patient.",
)
def export_evidence(
    request: Request,
    patient_id: str = Path(..., min_length=1),
    req: EvidenceExportRequest = ...,
) -> Dict[str, Any]:
    chain = _resolve_chain(request)
    exporter = EvidenceExporter(chain=chain)
    snapshot = get_registry().to_snapshot()
    from dataclasses import asdict as _asdict
    model_registry = _asdict(snapshot)
    package = exporter.build_package(
        patient_id=patient_id,
        session_id=req.session_id,
        diff_points=req.diff_points,
        model_registry=model_registry,
    )
    out_dir = _PathLib(getattr(request.app.state, "evidence_dir", "./data/evidence"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = req.out_filename or f"{patient_id}-{uuid.uuid4().hex[:8]}.zip"
    out_path = exporter.export_zip(package, out_dir / out_name)
    return {
        "patient_id": patient_id,
        "session_id": req.session_id,
        "path": str(out_path),
        "manifest": package.to_dict(),
    }


__all__ = ["router"]
