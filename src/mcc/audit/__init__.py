"""Audit subsystem (M4).

This subpackage contains everything required to record tamper-evident
audit events for the MedReport Context Correlator:

* :mod:`mcc.audit.audit_event`  — FHIR-flavored Pydantic AuditEvent model.
* :mod:`mcc.audit.sm3_chain`    — append-only SM3-hashed AuditChain.
* :mod:`mcc.audit.disclaimer`   — forced disclaimer / watermark injector.
* :mod:`mcc.audit.evidence_export` — flight-check evidence ZIP exporter.
* :mod:`mcc.audit.search`       — full-text + structured audit search (T32).

It is deliberately **importable in isolation**: the chain + event
modules only depend on Pydantic and ``gmssl``; the disclaimer,
evidence and search modules only depend on the chain + event modules.
This makes the audit code easy to unit-test and re-use in other projects.
"""

from .audit_event import (
    AuditAgent,
    AuditEntity,
    AuditEvent,
    AuditOutcome,
    AuditPatient,
    AuditPolicy,
    AuditSource,
    AuditSubtype,
    OverrideDecision,
    PurposeOfUse,
    make_ingest_event,
    make_llm_output_event,
    make_override_event,
    make_query_event,
)
from .disclaimer import (
    DISCLAIMER_TEXT,
    LLM_OUTPUT_KEYS,
    WATERMARK_VALUE,
    DisclaimerMiddleware,
    assert_llm_output_safe,
    audit_safe_output_dict,
    enforce,
    has_disclaimer,
    has_watermark,
    inject_disclaimer,
    make_disclaimer_payload,
    wrap_llm_output,
)
from .evidence_export import (
    EvidenceExporter,
    EvidencePackage,
    build_manifest,
    build_readme,
    collect_llm_outputs,
    collect_override_events,
    export_evidence,
    filter_events_for_session,
)
from .search import (
    AuditSearch,
    AuditSearchQuery,
    AuditSearchResult,
    search_to_csv,
    search_to_jsonld,
)
from .sm3_chain import (
    AuditChain,
    ChainVerificationResult,
    GENESIS_PREV_HASH,
    get_default_chain,
    reset_default_chain_for_tests,
)
from .version_search import (
    VersionQuery,
    VersionSearchResult,
    diff_sessions_by_version,
    find_events_by_version,
)


__all__ = [
    # audit_event
    "AuditAgent",
    "AuditEntity",
    "AuditEvent",
    "AuditOutcome",
    "AuditPatient",
    "AuditPolicy",
    "AuditSource",
    "AuditSubtype",
    "OverrideDecision",
    "PurposeOfUse",
    "make_ingest_event",
    "make_llm_output_event",
    "make_override_event",
    "make_query_event",
    # disclaimer
    "DISCLAIMER_TEXT",
    "LLM_OUTPUT_KEYS",
    "WATERMARK_VALUE",
    "DisclaimerMiddleware",
    "assert_llm_output_safe",
    "audit_safe_output_dict",
    "enforce",
    "has_disclaimer",
    "has_watermark",
    "inject_disclaimer",
    "make_disclaimer_payload",
    "wrap_llm_output",
    # evidence_export
    "EvidenceExporter",
    "EvidencePackage",
    "build_manifest",
    "build_readme",
    "collect_llm_outputs",
    "collect_override_events",
    "export_evidence",
    "filter_events_for_session",
    # search (T32)
    "AuditSearch",
    "AuditSearchQuery",
    "AuditSearchResult",
    "search_to_csv",
    "search_to_jsonld",
    # version_search (T33)
    "VersionQuery",
    "VersionSearchResult",
    "diff_sessions_by_version",
    "find_events_by_version",
    # sm3_chain
    "AuditChain",
    "ChainVerificationResult",
    "GENESIS_PREV_HASH",
    "get_default_chain",
    "reset_default_chain_for_tests",
]
