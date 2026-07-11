"""FastAPI routers for the MedReport Context Correlator (T12 + T29 + T30).

The package is intentionally lightweight — the routers are mounted
into a single :class:`fastapi.FastAPI` instance by
:func:`mcc.api.main.create_app`. Each router exports ``router`` so the
composition root can ``include_router`` it without touching individual
endpoints.
"""

from __future__ import annotations

from .audit import router as audit_router
from .auth import (
    MAJOR_DIFF_INDICATORS,
    SENSITIVE_ROLES,
    DualSignDecision,
    DualSignSigner,
    evaluate_dual_sign_policy,
)
from .bundle import router as bundle_router
from .citation import router as citation_router
from .diff import router as diff_router
from .search import router as search_router
from .main import create_app

__all__ = [
    # auth (T30 PKI dual-sign stub)
    "DualSignDecision",
    "DualSignSigner",
    "MAJOR_DIFF_INDICATORS",
    "SENSITIVE_ROLES",
    "evaluate_dual_sign_policy",
    # routers
    "audit_router",
    "bundle_router",
    "citation_router",
    "diff_router",
    "search_router",
    # composition root
    "create_app",
]
