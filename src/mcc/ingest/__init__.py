"""MedReport Context Correlator — M1 ingest pipeline.

Public surface for T2 (schema + adapter interface + UnparsedAdapter fallback),
T3 (HL7 v2 LIS), T4 (PACS PDF/RTF/DICOM-SR) and T5 (FHIR R4 DiagnosticReport /
DocumentReference + top-level ingest entry points).
"""

from __future__ import annotations

from .adapter_base import (
    AbstractReportAdapter,
    AdapterRegistry,
    IngestParseError,
)
from .adapters import (
    FhirDiagnosticAdapter,
    FhirDocumentReferenceAdapter,
    Hl7OruAdapter,
    PacsDicomSRAdapter,
    PacsPdfAdapter,
    PacsRtfAdapter,
)
from .audit_hook import (
    IngestAuditCache,
    build_ingest_event,
    compute_observed_at_range,
    compute_source_kind_histogram,
    get_default_cache,
    new_batch_id,
    record_ingest,
    reset_default_cache_for_tests,
)
from .router import SourceRouter
from .schema import (
    AbnormalFlag,
    IngestResult,
    RefSnapshot,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
    UnparsedItem,
)
from .unparsed import UnparsedAdapter


# ---------------------------------------------------------------------------
# Convenience top-level functions used by the rest of the codebase.
# ---------------------------------------------------------------------------


def build_default_router(include_real_adapters: bool = True) -> SourceRouter:
    """Construct a SourceRouter pre-loaded with the standard adapter set.

    Parameters
    ----------
    include_real_adapters : bool, default True
        When True, register HL7 / PACS / FHIR adapters on top of the
        UnparsedAdapter fallback. Tests that want a guaranteed "never
        invent values" router should pass ``include_real_adapters=False``
        so only the UnparsedAdapter is wired up.
    """
    registry = AdapterRegistry()
    if include_real_adapters:
        # Order matters — sniffier / more specific adapters go first so
        # the AdapterRegistry.pick() first-match wins for ambiguous
        # payloads. DocumentReference sits before DiagnosticReport so a
        # payload whose resourceType is DocumentReference doesn't get
        # mis-claimed by the DiagnosticReport adapter.
        registry.register(FhirDocumentReferenceAdapter())
        registry.register(FhirDiagnosticAdapter())
        registry.register(Hl7OruAdapter())
        registry.register(PacsDicomSRAdapter())
        registry.register(PacsPdfAdapter())
        registry.register(PacsRtfAdapter())
    return SourceRouter(registry)


def ingest_payload(
    payload,
    *,
    content_type=None,
    route_hint=None,
    source_tag=None,
    received_at=None,
    router=None,
):
    """Module-level convenience wrapper around ``SourceRouter.ingest_payload``.

    A ``router`` argument is accepted so production code can inject a
    registry-with-real-adapters while tests use the bare unparsed router.
    """
    r = router if router is not None else build_default_router()
    return r.ingest_payload(
        payload,
        content_type=content_type,
        route_hint=route_hint,
        source_tag=source_tag,
        received_at=received_at,
    )


def ingest_batch(
    payloads,
    *,
    content_types=None,
    route_hints=None,
    source_tags=None,
    received_at=None,
    router=None,
):
    """Module-level convenience wrapper around ``SourceRouter.ingest_batch``."""
    r = router if router is not None else build_default_router()
    return r.ingest_batch(
        payloads,
        content_types=content_types,
        route_hints=route_hints,
        source_tags=source_tags,
        received_at=received_at,
    )


__all__ = [
    "AbstractReportAdapter",
    "AbnormalFlag",
    "AdapterRegistry",
    "FhirDiagnosticAdapter",
    "FhirDocumentReferenceAdapter",
    "Hl7OruAdapter",
    "IngestAuditCache",
    "IngestParseError",
    "IngestResult",
    "PacsDicomSRAdapter",
    "PacsPdfAdapter",
    "PacsRtfAdapter",
    "RefSnapshot",
    "Report",
    "ReportItem",
    "SourceKind",
    "SourceRouter",
    "TextChunk",
    "UnparsedAdapter",
    "UnparsedItem",
    "build_default_router",
    "build_ingest_event",
    "compute_observed_at_range",
    "compute_source_kind_histogram",
    "get_default_cache",
    "ingest_batch",
    "ingest_payload",
    "new_batch_id",
    "record_ingest",
    "reset_default_cache_for_tests",
]
