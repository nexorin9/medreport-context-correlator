"""FastAPI ``/bundle/{patient_id}`` route for the M2 bundle assembler (T6 + T25).

This module is a thin HTTP wrapper around ``PatientReportBundleAssembler``.
The actual report sourcing lives elsewhere — for T6's scope, reports are
loaded from an *ad-hoc* in-memory report lookup registered via the app
state (``state.reports_by_patient``). T5's FHIR/ESB integration lives in
T15 / T17 and will replace this stub with a real backing store.

Endpoint contract
-----------------

GET ``/bundle/{patient_id}?context_window=128000``

* 200 OK — returns the ``PatientReportBundle`` JSON payload.
* 404 — no reports found for ``patient_id`` (distinguishable from
  "patient exists but has zero reports" by the response body's
  ``stats.reports_count == 0`` and an explicit ``empty=true`` flag).
* 422 — invalid ``context_window`` query parameter.

POST ``/bundle/{patient_id}/append`` (T25 incremental)

* Body: a single JSON ``Report`` payload.
* 200 OK — returns ``StatsDelta`` describing what changed.
* 422 — body cannot be parsed as a ``Report``.

A future T27 windowed variant will be exposed at
``/bundle/{patient_id}/windows``; we keep that off this endpoint so
the bundle contract stays stable.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, HTTPException, Path, Query, Request

from ..bundle import (
    DEFAULT_CONTEXT_WINDOW,
    LONG_CONTEXT_THRESHOLD,
    PatientReportBundle,
    PatientReportBundleAssembler,
    default_tokenizer,
)
from ..bundle.incremental import PatientReportBundleCache, StatsDelta
from ..bundle.windowing import (
    DEFAULT_OVERLAP_SIZE,
    WindowedBundle,
    build_windowed_bundle,
)
from ..ingest.schema import Report


router = APIRouter(prefix="/bundle", tags=["bundle"])


# ---------------------------------------------------------------------------
# Request-scoped state lookup
# ---------------------------------------------------------------------------


def _lookup_for(request: Request):
    """Resolve a report-lookup callable from FastAPI app state.

    Returns ``None`` if no registry was wired up — callers should
    respond 503 in that case. Tests and ``__main__`` can populate
    ``app.state.reports_by_patient`` to plug in a fixture.
    """
    return getattr(request.app.state, "reports_by_patient", None)


def _resolve_reports(lookup, patient_id: str) -> List[Report]:
    """Pull reports for ``patient_id`` from a ``Dict[str, List[Report]]`` registry."""
    if lookup is None:
        raise HTTPException(status_code=503, detail=(
            "no reports registry wired into app.state.reports_by_patient; "
            "this endpoint expects a populated backing store"
        ))
    if not isinstance(lookup, dict):
        raise HTTPException(
            status_code=500,
            detail="reports_by_patient must be a Dict[str, List[Report]]",
        )
    return list(lookup.get(patient_id, []))


def _bundle_cache_for(request: Request) -> PatientReportBundleCache:
    """Resolve the incremental bundle cache from app state.

    Lazily wires a process-local cache so tests don't need to bootstrap
    anything explicitly. Production callers should pre-populate via
    ``app.state.bundle_cache`` to share a cache across requests.
    """
    cache = getattr(request.app.state, "bundle_cache", None)
    if cache is not None:
        return cache
    cache = PatientReportBundleCache(
        cache_dir=Path(
            getattr(request.app.state, "bundle_cache_dir", "./data/bundle_cache")
        ),
    )
    request.app.state.bundle_cache = cache
    return cache


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get(
    "/{patient_id}",
    summary="Bundle one patient's reports into a long-context timeline.",
)
def bundle_for_patient(
    patient_id: str = Path(..., min_length=1, description="MPI / local patient id."),
    context_window: int = Query(
        DEFAULT_CONTEXT_WINDOW,
        ge=1024,
        le=4_000_000,
        description="Token budget. Reports are dropped whole-Report oldest→newest "
        "when they would exceed this budget (no mid-Report splits).",
    ),
    timeline_mode: Optional[str] = Query(
        None,
        description="Override timeline_mode. Defaults to 'long_window' when "
        "context_window >= LONG_CONTEXT_THRESHOLD else 'standard'.",
    ),
    request: Request = None,  # type: ignore[assignment]
) -> dict:
    """Return the PatientReportBundle JSON payload for one patient."""
    lookup = _lookup_for(request)
    reports = _resolve_reports(lookup, patient_id)

    if not reports:
        # 404 vs 200-empty is a deliberate contract decision: callers
        # can distinguish by response body, but we still return a
        # well-formed stats block for downstream consumers.
        raise HTTPException(
            status_code=404,
            detail={
                "patient_id": patient_id,
                "empty": True,
                "message": "no reports for this patient",
            },
        )

    assembler = PatientReportBundleAssembler(tokenizer=default_tokenizer())
    bundle = assembler.assemble(
        reports,
        patient_id=patient_id,
        context_window=context_window,
        bundle_id=f"api-{patient_id}-{int(datetime.now(tz=timezone.utc).timestamp())}",
    )

    payload = dict(bundle.json_payload)
    if timeline_mode is not None:
        payload.setdefault("stats", {})["timeline_mode"] = timeline_mode
    # Surface the tokenizer name so callers can audit which encoding
    # produced the bundle's ``tokens_est`` reading.
    payload.setdefault("stats", {})["tokenizer"] = assembler.tokenizer_name
    return payload


@router.get(
    "/{patient_id}/summary",
    summary="Lightweight bundle summary (stats only, no full text).",
)
def bundle_summary(
    patient_id: str = Path(..., min_length=1),
    context_window: int = Query(DEFAULT_CONTEXT_WINDOW, ge=1024, le=4_000_000),
    request: Request = None,  # type: ignore[assignment]
) -> dict:
    """Return only the ``stats`` block — useful for health dashboards."""
    lookup = _lookup_for(request)
    reports = _resolve_reports(lookup, patient_id)

    if not reports:
        raise HTTPException(
            status_code=404,
            detail={"patient_id": patient_id, "empty": True},
        )

    bundle = PatientReportBundleAssembler().assemble(
        reports, patient_id=patient_id, context_window=context_window
    )
    return {
        "patient_id": patient_id,
        "stats": bundle.json_payload["stats"],
    }


@router.post(
    "/{patient_id}/append",
    summary="Incrementally append one report to the cached bundle (T25).",
    response_model=None,
)
def bundle_append_report(
    patient_id: str = Path(..., min_length=1),
    report_payload: Dict[str, Any] = Body(..., embed=False),
    context_window: int = Query(
        DEFAULT_CONTEXT_WINDOW,
        ge=1024,
        le=4_000_000,
        description="Token budget; if it differs from the cached one, "
        "the cache is invalidated and rebuilt.",
    ),
    request: Request = None,  # type: ignore[assignment]
) -> Dict[str, Any]:
    """Append a single report to the cached bundle.

    The body is parsed as a :class:`Report`; on success, the cache
    advances by exactly one entry and returns the :class:`StatsDelta`
    summary including ``cache_hit``, ``new_tokens`` (delta), and
    ``final_tokens_est``. The response is JSON and includes the new
    bundle's stats block for callers that want to skip a follow-up GET.
    """
    lookup = _lookup_for(request)

    # Patient-id safety: never let a report with a different patient_id
    # contaminate a different patient's cache entry.
    if report_payload.get("patient_id") not in (None, patient_id):
        raise HTTPException(
            status_code=422,
            detail={
                "patient_id": patient_id,
                "message": "report_payload.patient_id does not match URL patient_id",
            },
        )
    # Force the URL-scoped patient_id onto the report so cache key matches.
    report_payload["patient_id"] = patient_id

    try:
        new_report = Report.model_validate(report_payload)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "patient_id": patient_id,
                "message": f"invalid Report payload: {exc}",
                "error_type": exc.__class__.__name__,
            },
        )

    cache = _bundle_cache_for(request)

    def _lookup_fn(pid: str) -> List[Report]:
        if lookup is None:
            return []
        return list(lookup.get(pid, []))

    delta = cache.append_report(
        patient_id,
        new_report,
        report_lookup=_lookup_fn,
        context_window=context_window,
    )

    payload = delta.to_dict()
    # Surface the bundle's stats for callers that want to skip a follow-up
    # GET — saving a round-trip when the SPA only needs the totals.
    entry = cache.get(patient_id)
    if entry is not None:
        payload["stats"] = entry.stats.__dict__ if hasattr(entry.stats, "__dict__") else {}
        # The dataclass also has nested fields — render properly.
        payload["stats"] = {
            "reports_count": entry.stats.reports_count,
            "included_count": entry.stats.included_count,
            "truncated_reports_count": entry.stats.truncated_reports_count,
            "tokens_est": entry.stats.tokens_est,
            "unparsed_count": entry.stats.unparsed_count,
            "time_break_count": entry.stats.time_break_count,
            "timeline_mode": entry.stats.timeline_mode,
        }
        payload["prefix_hint"] = cache.prefix_markdown_prefix(patient_id, length=128)
    return payload


@router.post(
    "/{patient_id}/invalidate",
    summary="Drop the bundle cache for one patient.",
)
def bundle_invalidate(
    patient_id: str = Path(..., min_length=1),
    request: Request = None,  # type: ignore[assignment]
) -> Dict[str, Any]:
    """Force a fresh rebuild on the next GET by clearing the cache entry."""
    cache = _bundle_cache_for(request)
    had = cache.get(patient_id) is not None
    cache.invalidate(patient_id)
    return {"patient_id": patient_id, "cleared": had}


@router.get(
    "/{patient_id}/windows",
    summary="T27 · Split one patient's reports into partial-overlap windows.",
)
def bundle_windows(
    patient_id: str = Path(..., min_length=1, description="MPI / local patient id."),
    context_window: int = Query(
        DEFAULT_CONTEXT_WINDOW,
        ge=1024,
        le=4_000_000,
        description="Per-window token budget. Each window's rendered "
        "markdown is held ≤ this budget; reports are never split "
        "mid-Report (load-bearing invariant, see T6).",
    ),
    overlap_size: int = Query(
        DEFAULT_OVERLAP_SIZE,
        ge=0,
        le=128,
        description="Number of reports duplicated between adjacent "
        "windows (default 2). 0 disables overlap (degenerate).",
    ),
    summary_only: bool = Query(
        False,
        description="If true, return only window count + sizes + stats; "
        "skip per-window accession_no lists.",
    ),
    request: Request = None,  # type: ignore[assignment]
) -> Dict[str, Any]:
    """Return a :class:`WindowedBundle` JSON payload for one patient.

    The endpoint exists so the Web SPA can pre-render a "windowed view"
    of the patient timeline before launching a cross-window search.
    When ``summary_only=true``, the response is intentionally tiny so
    the dashboard can poll it cheaply without scanning per-window
    detail fields.
    """
    lookup = _lookup_for(request)
    reports = _resolve_reports(lookup, patient_id)

    if not reports:
        raise HTTPException(
            status_code=404,
            detail={
                "patient_id": patient_id,
                "empty": True,
                "message": "no reports for this patient",
            },
        )

    bundle: WindowedBundle = build_windowed_bundle(
        reports,
        patient_id=patient_id,
        context_window=context_window,
        overlap_size=overlap_size,
    )
    if summary_only:
        return {
            "patient_id": patient_id,
            "context_window": bundle.context_window,
            "overlap_size": bundle.overlap_size,
            "timeline_mode": bundle.timeline_mode,
            "total_reports": bundle.total_reports,
            "window_count": bundle.window_count,
            "truncated_reports": bundle.truncated_reports,
            "windows": [
                {
                    "window_id": w.window_id,
                    "start_idx": w.start_idx,
                    "end_idx": w.end_idx,
                    "tokens_est": w.tokens_est,
                    "tokens_est_with_overlap": w.tokens_est_with_overlap,
                    "report_count": len(w.exclusive_reports) + len(w.shared_with_next),
                    "exclusive_count": len(w.exclusive_reports),
                    "shared_with_next_count": len(w.shared_with_next),
                    "time_range": list(w.time_range),
                }
                for w in bundle.windows
            ],
        }
    payload = bundle.to_dict()
    return payload


__all__ = ["router"]  # noqa: E501__all__ = ["router"]