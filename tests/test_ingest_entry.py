"""Top-level ``ingest_payload`` / ``ingest_batch`` entry-point tests (T5).

Exercises the convenience wrappers exposed by :mod:`mcc.ingest` plus the
auto-wired adapter registry that T5 installs via ``build_default_router``.
These tests demonstrate the public contract the rest of the codebase
will rely on (ESB consumer threads, batch listeners, etc.).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pytest

from mcc.ingest import (
    AdapterRegistry,
    FhirDiagnosticAdapter,
    FhirDocumentReferenceAdapter,
    Hl7OruAdapter,
    PacsDicomSRAdapter,
    PacsPdfAdapter,
    PacsRtfAdapter,
    SourceKind,
    UnparsedAdapter,
    build_default_router,
    ingest_batch,
    ingest_payload,
)
from mcc.ingest.schema import AbnormalFlag


UTC = timezone.utc


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _aware_now():
    return datetime(2024, 5, 1, 12, 0, tzinfo=UTC)


def _load(name: str) -> Dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# build_default_router — the real-adapter router is the public surface
# ---------------------------------------------------------------------------


def test_build_default_router_registers_all_real_adapters() -> None:
    router = build_default_router()
    kinds = [a.source_kind() for a in router.adapters()]
    assert SourceKind.FHIR_DIAGNOSTIC_REPORT in kinds
    assert SourceKind.FHIR_DOCUMENT_REFERENCE in kinds
    assert SourceKind.LIS_HL7 in kinds
    assert SourceKind.PACS_PDF in kinds
    assert SourceKind.PACS_RTF in kinds
    assert SourceKind.PACS_DICOM_SR in kinds
    # UnparsedAdapter is always present and registered last as the fallback.
    assert SourceKind.UNPARSED in kinds
    assert kinds[-1] is SourceKind.UNPARSED


def test_build_default_router_can_disable_real_adapters_for_tests() -> None:
    router = build_default_router(include_real_adapters=False)
    kinds = [a.source_kind() for a in router.adapters()]
    assert kinds == [SourceKind.UNPARSED]


# ---------------------------------------------------------------------------
# ingest_payload — top-level dispatch
# ---------------------------------------------------------------------------


def test_ingest_payload_routes_fhir_diagnostic_report_via_default_router() -> None:
    payload = _load("fhir_diagnostic_panel.json")
    result = ingest_payload(payload, received_at=_aware_now())
    assert result.report_count == 1
    assert result.unparsed_count == 0
    assert result.reports[0].source_kind is SourceKind.FHIR_DIAGNOSTIC_REPORT
    assert result.reports[0].patient_id == "P-T-EXAMPLE"
    assert result.reports[0].items  # at least one structured item


def test_ingest_payload_routes_fhir_bundle_via_default_router() -> None:
    payload = _load("fhir_bundle_diagnostic.json")
    result = ingest_payload(payload, received_at=_aware_now())
    assert result.report_count == 2
    accs = {r.accession_no for r in result.reports}
    assert accs == {"fhir-bundle-001", "fhir-bundle-002"}


def test_ingest_payload_falls_back_to_unparsed_when_fhir_malformed() -> None:
    payload = {"resourceType": "DiagnosticReport", "id": "missing-time"}
    # No effectiveDateTime, no issued → IngestParseError → router fallback.
    result = ingest_payload(payload, received_at=_aware_now())
    assert result.report_count == 1  # UNPARSED Report
    assert result.unparsed_count == 1
    assert result.reports[0].source_kind is SourceKind.UNPARSED
    assert "FHIR_DIAGNOSTIC_REPORT" in result.unparsed_items[0].source_kind_attempted[0].value


def test_ingest_payload_with_random_bytes_falls_back_to_unparsed() -> None:
    result = ingest_payload(b"\x00\x01\x02 garbage", received_at=_aware_now())
    assert result.report_count == 1
    assert result.reports[0].source_kind is SourceKind.UNPARSED
    assert result.unparsed_items[0].raw_excerpt  # original bytes survived


def test_ingest_payload_accepts_custom_router() -> None:
    # Build a router that has only the LIS adapter (no FHIR) so we can
    # prove the wrapper accepts injected routers.
    reg = AdapterRegistry()
    reg.register(Hl7OruAdapter())
    from mcc.ingest.router import SourceRouter

    custom = SourceRouter(reg)
    hl7 = (
        "MSH|^~\\&|LIS|HOSP|EMR|HOSP|202405011200||ORU^R01|MSG00001|P|2.5\r"
        "PID|||P-LIS-EXAMPLE^^^HOSP^MR||DOE^JANE\r"
        "OBR|1||LAB00001|GLU^GLUCOSE^L|||202405011130|||||||||DOC1\r"
        "OBX|1|NM|GLU^GLUCOSE^L||5.6|mmol/L|3.9-6.1|N|||F\r"
    )
    result = ingest_payload(hl7, received_at=_aware_now(), router=custom)
    assert result.reports[0].source_kind is SourceKind.LIS_HL7


# ---------------------------------------------------------------------------
# ingest_batch — aggregates mixed sources + warnings
# ---------------------------------------------------------------------------


def test_ingest_batch_mixed_sources_yields_combined_in_result() -> None:
    payloads = [
        _load("fhir_diagnostic_panel.json"),
        _load("fhir_document_reference_pacs.json"),
        b"plain garbage bytes",
    ]
    result = ingest_batch(payloads, received_at=_aware_now())
    parsed_kinds = {r.source_kind for r in result.reports}
    assert SourceKind.FHIR_DIAGNOSTIC_REPORT in parsed_kinds
    assert SourceKind.FHIR_DOCUMENT_REFERENCE in parsed_kinds
    assert SourceKind.UNPARSED in parsed_kinds
    assert result.unparsed_count >= 1


def test_ingest_batch_warnings_propagate_from_ingestresult() -> None:
    result = ingest_batch([None, b""], received_at=_aware_now())
    # Truly empty payloads surface as warnings (T2 contract).
    assert any("empty payload" in w for w in result.warnings)


def test_ingest_batch_with_misaligned_optional_sequences_uses_none_defaults() -> None:
    # content_types / route_hints / source_tags can be shorter than payloads;
    # the wrapper should fall back to None for the missing entries.
    payloads = [
        _load("fhir_diagnostic_panel.json"),
        _load("fhir_bundle_diagnostic.json"),
    ]
    result = ingest_batch(
        payloads,
        content_types=["application/fhir+json"],  # only one CT for two payloads
        received_at=_aware_now(),
    )
    assert result.report_count >= 3


# ---------------------------------------------------------------------------
# Real adapter list completeness — every adapter from T3..T5 is wired
# ---------------------------------------------------------------------------


def test_real_adapter_classes_all_present_in_default_router() -> None:
    real_classes = (
        FhirDiagnosticAdapter,
        FhirDocumentReferenceAdapter,
        Hl7OruAdapter,
        PacsDicomSRAdapter,
        PacsPdfAdapter,
        PacsRtfAdapter,
    )
    router = build_default_router()
    present = {type(a) for a in router.adapters()}
    for cls in real_classes:
        assert cls in present, f"{cls.__name__} missing from build_default_router()"


# ---------------------------------------------------------------------------
# Module-level re-exports keep the public surface small and explicit
# ---------------------------------------------------------------------------


def test_top_level_ingest_module_does_not_export_pydantic_internals() -> None:
    import mcc.ingest as ing

    # Schema classes are intentionally exposed; configuration plumbing
    # (BaseModel / Field / validators) should not leak.
    leaked = {"BaseModel", "Field", "model_validator"}
    for sym in leaked:
        assert not hasattr(ing, sym), f"unexpected leak of internal symbol {sym!r}"