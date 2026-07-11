"""Top-level FastAPI app wiring for MedReport Context Correlator (T12).

Responsibilities
---------------

* Build the single ``fastapi.FastAPI`` instance that all routers
  (search / bundle / diff / audit) hang off of.
* Mount the middleware stack in the documented order:

  1. ``RequestIdMiddleware``  — outermost; stable request id on every
     request and response.
  2. ``TimingMiddleware``     — records per-request latency on
     ``scope['state']`` so the audit chain can attribute slow requests.
  3. ``DisclaimerMiddleware``  — innermost; closest to the route
     handler so its JSON rewrite wins over anything else (T11).

* Register operational endpoints:

  * ``GET /health``   — liveness (always 200).
  * ``GET /ready``    — dependency readiness (embedder / vector store /
    audit chain); LLM is optional.
  * ``GET /metrics``  — Prometheus text format.

* Wire exception handlers:

  * ``LLMUnavailable``       → 503 with ``degraded=true`` body.
  * ``HTTPException``         → uniform ``{"error", "message", "request_id"}``
    body so the SPA can render consistent toasts.
  * ``RequestValidationError``→ 422 with the same envelope.
  * any uncaught ``Exception`` → 500 with redacted body; audit chain
    write is best-effort.

* Run ``lifespan`` that warms up embedder / vector store / audit chain /
  optional LLM client at startup so ``/ready`` can attest to them.

Design notes
------------

* This module deliberately does **not** own the clinical data layer; it
  pulls reports from ``app.state.reports_by_patient`` which is
  populated by an outer composition root (CLI / docker entrypoint).
* The default behaviour with no state wired up is *degraded but honest*:
  every endpoint returns 404 / 503 with a descriptive body rather than
  500 — this keeps the SPA stable in early bring-up.

Configuration knobs (env)
-------------------------

``MCC_DISABLE_LIFESPAN_WARMUP=1``  → skip embedder / LLM warmup at
startup (useful for unit tests where the embedder model isn't installed).

``MCC_AUDIT_LOG_DIR``              → override audit chain storage
directory (default ``./data/audit``).
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..audit.disclaimer import (
    DISCLAIMER_TEXT,
    WATERMARK_VALUE,
    inject_disclaimer,
)
from ..audit.sm3_chain import AuditChain, get_default_chain
from ..ingest.schema import Report
from ..llm.client import LlmUnavailable
from ..llm.router import LLMRouter, get_default_router, reset_default_router
from ..retrieve import (
    Embedder,
    HashEmbedder,
    SqliteVecStore,
    VectorStore,
    select_embedder,
)
from .audit import router as audit_router
from .bundle import router as bundle_router
from .citation import router as citation_router
from .diff import router as diff_router
from .middleware import (
    DisclaimerMiddleware,
    REQUEST_ID_ATTR,
    RequestIdMiddleware,
    ResponsePostprocessorMiddleware,
    TimingMiddleware,
)
from .search import router as search_router

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prometheus registry (one app-local registry, not the default)
# ---------------------------------------------------------------------------


class _MccMetrics:
    """Process-local Prometheus metrics with stable label cardinality."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "mcc_http_requests_total",
            "Total HTTP requests served by the MCC FastAPI app.",
            labelnames=("method", "path", "status"),
            registry=self.registry,
        )
        self.request_latency_ms = Histogram(
            "mcc_http_request_latency_ms",
            "Per-request latency in milliseconds.",
            labelnames=("method", "path"),
            buckets=(5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
            registry=self.registry,
        )
        self.degraded_responses_total = Counter(
            "mcc_http_degraded_responses_total",
            "Responses that carried degraded=true (LLM unavailable or fallback).",
            labelnames=("path",),
            registry=self.registry,
        )
        self.audit_events_total = Counter(
            "mcc_audit_events_total",
            "AuditEvents appended to the SM3 chain.",
            labelnames=("subtype",),
            registry=self.registry,
        )
        self.ready_embedder = Gauge(
            "mcc_ready_embedder_loaded",
            "1 when the local embedder is loaded into memory, 0 otherwise.",
            registry=self.registry,
        )
        self.ready_vector_store = Gauge(
            "mcc_ready_vector_store_connected",
            "1 when the vector store reports ready, 0 otherwise.",
            registry=self.registry,
        )
        self.ready_audit = Gauge(
            "mcc_ready_audit_chain",
            "1 when the SM3 audit chain is openable, 0 otherwise.",
            registry=self.registry,
        )
        self.ready_llm = Gauge(
            "mcc_ready_llm_endpoint",
            "1 when the LLM endpoint responded to a probe, 0 otherwise.",
            registry=self.registry,
        )
        # T34 — LLMRouter (GPU / CPU auto-fallback) gauges. Label ``active``
        # takes one of {"primary", "fallback"} so Prometheus consumers can
        # alert on the GPU service being down for too long.
        self.llm_router_active_kind = Gauge(
            "mcc_llm_router_active_kind",
            "Currently active LLM endpoint kind (0=primary/GPU, 1=fallback/CPU, 2=degraded).",
            labelnames=("kind",),
            registry=self.registry,
        )
        self.llm_router_using_gpu = Gauge(
            "mcc_llm_router_using_gpu",
            "1 when the router is currently serving the GPU primary endpoint, 0 otherwise.",
            registry=self.registry,
        )
        self.llm_router_primary_failures = Gauge(
            "mcc_llm_router_consecutive_primary_failures",
            "Number of consecutive failed probes against the GPU primary endpoint.",
            registry=self.registry,
        )
        self.llm_router_transitions_total = Gauge(
            "mcc_llm_router_transitions_total",
            "Total number of active-endpoint transitions observed by the router.",
            registry=self.registry,
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)

    def refresh_router_metrics(self, router: Optional["LLMRouter"]) -> None:
        """Refresh LLMRouter-derived gauges from the current router state.

        Called from ``/metrics`` and from the lifespan shutdown hook so
        flight inspectors can scrape ``mcc_llm_router_using_gpu`` and
        ``mcc_llm_router_active_kind`` without hitting the router
        thread directly. No-op when ``router`` is None (tests that
        never wire one up).
        """
        if router is None:
            # Mark all kinds as 0 so absent routers don't lie.
            for kind in ("primary", "fallback", "degraded"):
                try:
                    self.llm_router_active_kind.labels(kind=kind).set(0)
                except Exception:  # pragma: no cover
                    pass
            try:
                self.llm_router_using_gpu.set(0)
                self.llm_router_primary_failures.set(0)
                self.llm_router_transitions_total.set(0)
            except Exception:  # pragma: no cover
                pass
            return

        snap = router.metrics_snapshot()
        kind_to_value = {"primary": 0, "fallback": 0, "degraded": 0}
        active = snap.get("active_kind") or "degraded"
        kind_to_value[active] = 1
        for kind, value in kind_to_value.items():
            try:
                self.llm_router_active_kind.labels(kind=kind).set(int(value))
            except Exception:  # pragma: no cover
                pass
        try:
            self.llm_router_using_gpu.set(int(snap.get("is_using_gpu") or 0))
            self.llm_router_primary_failures.set(
                int(snap.get("consecutive_primary_failures") or 0)
            )
            self.llm_router_transitions_total.set(
                int(snap.get("total_transitions") or 0)
            )
        except Exception:  # pragma: no cover
            pass


METRICS = _MccMetrics()


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------


def _request_id_from_scope(scope: Dict[str, Any]) -> Optional[str]:
    return scope.get(REQUEST_ID_ATTR)


def _error_envelope(
    code: str,
    message: str,
    *,
    request_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "error": code,
        "message": message,
        "disclaimer": DISCLAIMER_TEXT,
        "watermark": WATERMARK_VALUE,
    }
    if request_id:
        body["request_id"] = request_id
    if extra:
        body.update(extra)
    return body


def _best_effort_audit_500(request: Request, exc: Exception) -> None:
    """Log a server-error event. Never raises.

    Patient-less server errors are intentionally NOT appended to the
    audit chain — the audit log is patient-scoped by contract
    (T11). We surface a structured warning for ops consoles instead,
    so the audit chain stays clean and verifiable.
    """
    try:
        logger.error(
            "mcc_server_error",
            extra={
                "path": request.url.path,
                "method": request.method,
                "request_id": _request_id_from_scope(request.scope),
                "error_type": exc.__class__.__name__,
            },
        )
    except Exception:  # pragma: no cover — best-effort
        logger.exception("best-effort server-error log failed")


async def http_exception_handler(
    request: Request, exc: HTTPException
) -> JSONResponse:
    code = f"http_{exc.status_code}"
    message = exc.detail if isinstance(exc.detail, str) else "request failed"
    extra = None
    if isinstance(exc.detail, dict):
        extra = dict(exc.detail)
        message = str(exc.detail.get("message", message))

    body = _error_envelope(
        code=code,
        message=str(message),
        request_id=_request_id_from_scope(request.scope),
        extra=extra,
    )
    # Inject disclaimer / watermark even on error bodies.
    body = inject_disclaimer(body)
    status = exc.status_code
    headers = {"X-MCC-Disclaimer": "injected"}
    if status >= 500:
        _best_effort_audit_500(request, exc)
    return JSONResponse(status_code=status, content=body, headers=headers)


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    body = _error_envelope(
        code="http_422",
        message="request validation failed",
        request_id=_request_id_from_scope(request.scope),
        extra={"errors": exc.errors()},
    )
    body = inject_disclaimer(body)
    return JSONResponse(
        status_code=422,
        content=body,
        headers={"X-MCC-Disclaimer": "injected"},
    )


async def llm_unavailable_handler(
    request: Request, exc: LlmUnavailable
) -> JSONResponse:
    METRICS.degraded_responses_total.labels(path=request.url.path).inc()
    body = _error_envelope(
        code="llm_unavailable",
        message=str(exc) or "LLM endpoint unavailable",
        request_id=_request_id_from_scope(request.scope),
        extra={"degraded": True},
    )
    body = inject_disclaimer(body)
    return JSONResponse(
        status_code=503,
        content=body,
        headers={"X-MCC-Disclaimer": "injected"},
    )


async def unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    logger.exception("unhandled exception serving %s", request.url.path)
    _best_effort_audit_500(request, exc)
    body = _error_envelope(
        code="internal_error",
        message="internal server error",
        request_id=_request_id_from_scope(request.scope),
        extra={"error_type": exc.__class__.__name__},
    )
    body = inject_disclaimer(body)
    return JSONResponse(
        status_code=500,
        content=body,
        headers={"X-MCC-Disclaimer": "injected"},
    )


# ---------------------------------------------------------------------------
# Lifespan — warm up embedder / vector store / audit chain
# ---------------------------------------------------------------------------


async def _probe_llm(endpoint_url: Optional[str]) -> bool:
    """Cheap readiness probe — ``None`` endpoint means degraded mode is fine."""
    if not endpoint_url:
        return False
    try:
        import httpx  # local import so lightweight tests can skip it

        url = endpoint_url.rstrip("/")
        if not url.endswith(("/v1", "/v1/")):
            url = url + "/v1/models"
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(url)
            return r.status_code == 200
    except Exception:
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Bring up embedder / vector store / audit chain; let the API serve."""
    skip_warmup = os.environ.get("MCC_DISABLE_LIFESPAN_WARMUP") == "1"

    state = app.state

    if not skip_warmup:
        try:
            embedder: Embedder = select_embedder()
            state.embedder = embedder
            METRICS.ready_embedder.set(1)
        except Exception:
            logger.exception("embedder warmup failed; falling back to HashEmbedder")
            state.embedder = HashEmbedder()
            METRICS.ready_embedder.set(0)

        try:
            vs: VectorStore = SqliteVecStore()
            state.vector_store = vs
            ok = bool(getattr(vs, "is_ready", lambda: True)())
            METRICS.ready_vector_store.set(1 if ok else 0)
        except Exception:
            logger.exception("vector store warmup failed")
            state.vector_store = SqliteVecStore()
            METRICS.ready_vector_store.set(0)

    audit_log_dir = os.environ.get("MCC_AUDIT_LOG_DIR", "./data/audit")
    try:
        chain = AuditChain(log_dir=audit_log_dir)
        chain.head()  # forces the log file to open
        state.audit_chain = chain
        METRICS.ready_audit.set(1)
    except Exception:
        logger.exception("audit chain warmup failed; using default")
        state.audit_chain = get_default_chain()
        METRICS.ready_audit.set(0)

    state.reports_by_patient = getattr(state, "reports_by_patient", None) or {}
    state.evidence_dir = getattr(state, "evidence_dir", None) or "./data/evidence"

    # Optional LLM client — leave as None unless an outer composition root
    # has populated ``state.llm_client`` ahead of time.
    state.llm_client = getattr(state, "llm_client", None)
    if state.llm_client is not None:
        endpoint = getattr(state.llm_client, "config", None)
        endpoint_url = getattr(endpoint, "base_url", None) if endpoint else None
        METRICS.ready_llm.set(1 if await _probe_llm(endpoint_url) else 0)
    else:
        METRICS.ready_llm.set(0)

    state.metrics = METRICS

    try:
        yield
    finally:
        # No teardown required — embedder / vector store / chain have
        # process-local resource handles closed on GC.
        return


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Build and return a fully-wired FastAPI app instance."""
    app = FastAPI(
        title="MedReport Context Correlator",
        version="0.1.0",
        description=(
            "Long-context semantic retrieval and cross-year comparison engine "
            "for hospital LIS / PACS / RIS / EMR reports. All LLM outputs carry "
            "an audit-safe disclaimer + watermark and the SM3-hashed audit "
            "chain is exportable for flight-check (飞检) inspection."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ----------------- middleware -----------------
    # Order matters: outer → inner
    # RequestId  wraps Timing;  Timing wraps Disclaimer;  Disclaimer wraps router.
    # T31 second gate: ResponsePostprocessorMiddleware is registered **outside**
    # DisclaimerMiddleware so it sees the already-rewritten response and can
    # catch any leakage past the path-prefix allow-list (e.g. a future
    # /patient/{id}/summary endpoint that returns ``summary`` without being
    # on the allow-list).
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(TimingMiddleware)
    app.add_middleware(DisclaimerMiddleware)
    app.add_middleware(ResponsePostprocessorMiddleware)

    # ----------------- routers -----------------
    app.include_router(search_router)
    app.include_router(bundle_router)
    app.include_router(diff_router)
    app.include_router(audit_router)
    app.include_router(citation_router)

    # ----------------- exception handlers -----------------
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(LlmUnavailable, llm_unavailable_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    # ----------------- operational endpoints -----------------

    @app.get("/health", tags=["ops"], summary="Liveness probe (always 200).")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "module": "mcc.api.main",
            "version": app.version,
        }

    @app.get("/ready", tags=["ops"], summary="Readiness probe (deps loaded).")
    def ready(request: Request) -> Dict[str, Any]:
        state = request.app.state
        embedder_ok = bool(getattr(state, "embedder", None) is not None)
        vs_ok = bool(getattr(state, "vector_store", None) is not None)
        audit_ok = bool(getattr(state, "audit_chain", None) is not None)
        llm_optional_ok = True  # LLM is optional — degraded mode is fine
        ready_overall = (
            embedder_ok
            and vs_ok
            and audit_ok
            and llm_optional_ok
        )
        metrics_obj = getattr(state, "metrics", None) or METRICS
        try:
            metrics_obj.ready_embedder.set(1 if embedder_ok else 0)
            metrics_obj.ready_vector_store.set(1 if vs_ok else 0)
            metrics_obj.ready_audit.set(1 if audit_ok else 0)
        except Exception:  # pragma: no cover — gauge updates are best-effort
            pass
        payload = {
            "ready": bool(ready_overall),
            "checks": {
                "embedder_loaded": embedder_ok,
                "vector_store_connected": vs_ok,
                "audit_chain_open": audit_ok,
                "llm_endpoint_optional": llm_optional_ok,
            },
        }
        if not ready_overall:
            # 503 so k8s readiness / load balancers can decide, but keep
            # body shape consistent with other handlers.
            payload = inject_disclaimer(payload)
            return JSONResponse(
                status_code=503,
                content=payload,
                headers={"X-MCC-Disclaimer": "injected"},
            )
        return payload

    @app.get("/metrics", tags=["ops"], summary="Prometheus text-format metrics.")
    def metrics(request: Request) -> Response:
        state = request.app.state
        metrics_obj = getattr(state, "metrics", None) or METRICS
        try:
            body = metrics_obj.render()
        except Exception:  # pragma: no cover — never fail /metrics
            body = generate_latest()
        return PlainTextResponse(
            content=body,
            media_type=CONTENT_TYPE_LATEST,
        )

    # ----------------- request-level metric hooks -----------------

    @app.middleware("http")
    async def _record_metrics(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        start = time.perf_counter()
        method = request.method
        # Use the route template (e.g. /bundle/{patient_id}) when available
        # so cardinality stays low; fall back to the raw path.
        path_label = request.url.path
        try:
            route = request.scope.get("route")
            if route is not None and getattr(route, "path", None):
                path_label = route.path
        except Exception:  # pragma: no cover
            pass
        response: Response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        METRICS.requests_total.labels(
            method=method,
            path=path_label,
            status=str(response.status_code),
        ).inc()
        METRICS.request_latency_ms.labels(method=method, path=path_label).observe(elapsed_ms)
        # surface request id downstream
        rid = _request_id_from_scope(request.scope)
        if rid and "x-request-id" not in {h.lower() for h in response.headers.keys()}:
            response.headers["X-Request-Id"] = rid
        return response

    return app


# Module-level app for ``uvicorn mcc.api.main:app``.
app = create_app()


__all__ = [
    "METRICS",
    "create_app",
    "lifespan",
    "app",
]
