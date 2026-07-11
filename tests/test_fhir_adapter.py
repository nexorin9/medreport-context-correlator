"""Unit tests for the FHIR R4 adapter (T5).

Covers:

* ``FhirDiagnosticAdapter.can_handle`` accepts DiagnosticReport / Bundle /
  DocumentReference payloads; rejects non-FHIR payloads.
* ``FhirDiagnosticAdapter.parse`` produces one Report per DiagnosticReport
  with contained Observations flattened into ``items[]``, ref ranges
  honored, abnormal flags derived from ``interpretation`` or numeric
  fallback.
* ``FhirDocumentReferenceAdapter`` handles base64-encoded attachments
  inside a DocumentReference and surfaces the decoded bytes in a text
  chunk so the original payload is never lost.
* Time-zone normalization: ``+08:00`` and ``Z`` both end up UTC.
* Effective-only-issued fallback when ``effectiveDateTime`` is absent.
* Bad / unparseable input routes via ``IngestParseError`` so the router
  can fall back to UnparsedAdapter without losing the original bytes.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import pytest

from mcc.ingest.adapter_base import IngestParseError
from mcc.ingest.adapters.fhir_diagnostic import (
    FhirDiagnosticAdapter,
    FhirDocumentReferenceAdapter,
)
from mcc.ingest.schema import AbnormalFlag, SourceKind


UTC = timezone.utc


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _aware_dt(**delta):
    base = datetime(2024, 5, 1, 12, 0, tzinfo=UTC)
    return base + timedelta(**delta)


def _load(name: str) -> Dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# can_handle — accept the three resource shapes, reject everything else
# ---------------------------------------------------------------------------


def test_can_handle_accepts_diagnostic_report_dict() -> None:
    assert FhirDiagnosticAdapter().can_handle(_load("fhir_diagnostic_panel.json"))


def test_can_handle_accepts_bundle() -> None:
    assert FhirDiagnosticAdapter().can_handle(_load("fhir_bundle_diagnostic.json"))


def test_can_handle_accepts_document_reference() -> None:
    assert FhirDiagnosticAdapter().can_handle(_load("fhir_document_reference_pacs.json"))


def test_can_handle_accepts_json_string_with_fhir_content_type() -> None:
    raw = json.dumps(_load("fhir_diagnostic_panel.json"))
    assert FhirDiagnosticAdapter().can_handle(raw, content_type="application/fhir+json")


def test_can_handle_accepts_bytes_with_fhir_content_type() -> None:
    raw = json.dumps(_load("fhir_diagnostic_panel.json")).encode("utf-8")
    assert FhirDiagnosticAdapter().can_handle(raw, content_type="application/fhir+json")


def test_can_handle_rejects_unrelated_dict() -> None:
    assert not FhirDiagnosticAdapter().can_handle({"resourceType": "Patient"})
    assert not FhirDiagnosticAdapter().can_handle({"foo": "bar"})


def test_can_handle_rejects_binary_garbage() -> None:
    assert not FhirDiagnosticAdapter().can_handle(b"\x00\x01\x02\x03 not text")
    assert not FhirDiagnosticAdapter().can_handle("not json at all")


# ---------------------------------------------------------------------------
# DiagnosticReport — happy path with contained Observations
# ---------------------------------------------------------------------------


def test_parse_diagnostic_report_with_contained_observations_yields_items() -> None:
    payload = _load("fhir_diagnostic_panel.json")
    reports = list(FhirDiagnosticAdapter().parse(payload))
    assert len(reports) == 1
    report = reports[0]
    assert report.source_kind is SourceKind.FHIR_DIAGNOSTIC_REPORT
    assert report.accession_no == "fhir-dr-2024-001"
    assert report.patient_id == "P-T-EXAMPLE"
    # effectiveDateTime was 2024-05-12T08:30:00+08:00 → 2024-05-12T00:30:00Z
    assert report.observed_at == datetime(2024, 5, 12, 0, 30, tzinfo=UTC)
    # ref_snapshot_at defaults to observed_at when no separate snapshot is set.
    assert report.ref_snapshot_at == report.observed_at
    # Two contained Observations ⇒ two ReportItem rows.
    names = {item.name for item in report.items}
    assert "Glucose [Mass/volume] in Blood" in names or any("Glucose" in n for n in names)
    assert any("Sodium" in n for n in names)
    # Glucose was 7.4 mmol/L vs reference 3.9-6.1 → HIGH (also stated via
    # interpretation coding). Sodium 138 vs 135-145 → NORMAL.
    glucose_item = next(i for i in report.items if "Glucose" in i.name)
    sodium_item = next(i for i in report.items if "Sodium" in i.name)
    assert glucose_item.value == pytest.approx(7.4)
    assert glucose_item.unit == "mmol/L"
    assert glucose_item.abnormal_flag is AbnormalFlag.HIGH
    assert sodium_item.value == pytest.approx(138.0)
    assert sodium_item.abnormal_flag is AbnormalFlag.NORMAL
    # Conclusion surfaces as a TextChunk with the FHIR narrative section label.
    assert any(c.section == "CONCLUSION" for c in report.text_chunks)
    assert any(
        "fasting glucose recheck" in c.text.lower() for c in report.text_chunks
    )


def test_parse_diagnostic_report_normalizes_zh_offset_to_utc() -> None:
    payload = _load("fhir_diagnostic_panel.json")
    # The fixture's effectiveDateTime is "+08:00"; verify the adapter
    # round-trips it to UTC equivalent (08:30 +08:00 == 00:30Z).
    reports = list(FhirDiagnosticAdapter().parse(payload))
    assert reports[0].observed_at.utcoffset() == timedelta(0)
    assert reports[0].observed_at.hour == 0
    assert reports[0].observed_at.minute == 30


def test_parse_diagnostic_report_uses_issued_when_effective_missing() -> None:
    payload = _load("fhir_diagnostic_panel.json")
    payload.pop("effectiveDateTime")
    payload["issued"] = "2024-05-12T09:15:00+08:00"
    reports = list(FhirDiagnosticAdapter().parse(payload))
    assert reports[0].observed_at == datetime(2024, 5, 12, 1, 15, tzinfo=UTC)


def test_parse_diagnostic_report_rejects_when_no_time_field() -> None:
    payload = _load("fhir_diagnostic_panel.json")
    payload.pop("effectiveDateTime", None)
    payload.pop("issued", None)
    with pytest.raises(IngestParseError):
        list(FhirDiagnosticAdapter().parse(payload))


def test_parse_diagnostic_report_without_observations_emits_warning_only() -> None:
    payload = _load("fhir_diagnostic_panel.json")
    payload.pop("contained", None)
    payload.pop("result", None)
    reports = list(FhirDiagnosticAdapter().parse(payload))
    assert len(reports) == 1
    assert reports[0].items == []
    assert any("no Observation" in w for w in reports[0].warnings)


def test_parse_diagnostic_report_handles_value_string_when_not_numeric() -> None:
    payload = _load("fhir_diagnostic_panel.json")
    # Replace the Glucose Observation with a qualitative result.
    payload["contained"] = [
        {
            "resourceType": "Observation",
            "id": "obs-glucose",
            "status": "final",
            "code": {"text": "Glucose (qualitative)"},
            "valueString": "Positive",
            "interpretation": [
                {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                            "code": "A",
                            "display": "Abnormal"
                        }
                    ]
                }
            ],
        }
    ]
    reports = list(FhirDiagnosticAdapter().parse(payload))
    item = reports[0].items[0]
    assert item.value is None
    assert item.value_text == "Positive"
    # ABOVE_HIGH comes from the interpretation code "A" mapping.
    assert item.abnormal_flag is AbnormalFlag.ABOVE_HIGH


# ---------------------------------------------------------------------------
# Bundle — multi-report payload
# ---------------------------------------------------------------------------


def test_parse_bundle_yields_one_report_per_diagnostic_report() -> None:
    payload = _load("fhir_bundle_diagnostic.json")
    reports = list(FhirDiagnosticAdapter().parse(payload))
    assert len(reports) == 2
    accs = {r.accession_no for r in reports}
    assert accs == {"fhir-bundle-001", "fhir-bundle-002"}
    # The first entry has a contained Observation with a HbA1c value.
    hba1c_report = next(r for r in reports if r.accession_no == "fhir-bundle-001")
    assert hba1c_report.items
    assert hba1c_report.items[0].value == pytest.approx(7.8)
    assert hba1c_report.items[0].abnormal_flag is AbnormalFlag.HIGH
    # The second entry has no contained Observations (result is a fragment
    # that isn't contained) ⇒ warning + empty items.
    empty_report = next(r for r in reports if r.accession_no == "fhir-bundle-002")
    assert empty_report.items == []
    assert any("no Observation" in w for w in empty_report.warnings)


def test_parse_bundle_with_no_diagnostic_report_raises() -> None:
    payload = {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [{"resource": {"resourceType": "Patient", "id": "P1"}}],
    }
    with pytest.raises(IngestParseError):
        list(FhirDiagnosticAdapter().parse(payload))


# ---------------------------------------------------------------------------
# DocumentReference — decoded attachment re-routed as raw text chunk
# ---------------------------------------------------------------------------


def test_document_reference_adapter_decodes_base64_attachment() -> None:
    payload = _load("fhir_document_reference_pacs.json")
    reports = list(FhirDocumentReferenceAdapter().parse(payload))
    assert len(reports) == 1
    report = reports[0]
    assert report.source_kind is SourceKind.FHIR_DOCUMENT_REFERENCE
    assert report.patient_id == "P-DOC-EXAMPLE"
    # The base64 payload above is a tiny but real PDF; the decoded text
    # chunk must contain "%PDF-" so we know the bytes survived intact.
    assert any("%PDF-" in c.text for c in report.text_chunks)
    assert any("DocumentReference" in w for w in report.warnings)


def test_document_reference_adapter_rejects_empty_content() -> None:
    payload = {"resourceType": "DocumentReference", "id": "x", "content": []}
    with pytest.raises(IngestParseError):
        list(FhirDocumentReferenceAdapter().parse(payload))


def test_document_reference_adapter_can_handle_accepts_only_documents() -> None:
    assert FhirDocumentReferenceAdapter().can_handle(
        _load("fhir_document_reference_pacs.json")
    )
    assert not FhirDocumentReferenceAdapter().can_handle(
        _load("fhir_diagnostic_panel.json")
    )
    assert not FhirDocumentReferenceAdapter().can_handle({"foo": "bar"})


# ---------------------------------------------------------------------------
# Failure modes — parse() raises so the router can fall back
# ---------------------------------------------------------------------------


def test_parse_raises_on_non_fhir_dict() -> None:
    with pytest.raises(IngestParseError):
        list(FhirDiagnosticAdapter().parse({"foo": "bar"}))


def test_parse_raises_on_unsupported_resource_type() -> None:
    with pytest.raises(IngestParseError):
        list(FhirDiagnosticAdapter().parse({"resourceType": "Patient"}))


def test_parse_raises_on_invalid_json_string() -> None:
    with pytest.raises(IngestParseError):
        list(FhirDiagnosticAdapter().parse("{not really json}"))


def test_parse_raises_on_binary_garbage_bytes() -> None:
    with pytest.raises(IngestParseError):
        list(FhirDiagnosticAdapter().parse(b"\x00\x01\x02 not json"))


# ---------------------------------------------------------------------------
# DocumentReference decode-attachment helper is robust to bad base64
# ---------------------------------------------------------------------------


def test_decode_attachment_skips_invalid_base64_silently() -> None:
    payload = {
        "resourceType": "DocumentReference",
        "id": "fhir-dr-ref-bad",
        "status": "current",
        "subject": {"reference": "Patient/P-BAD"},
        "content": [
            {"attachment": {"contentType": "application/pdf", "data": "!!not-base64!!"}}
        ],
    }
    # Bad base64 → no decoded bytes → no Reports yielded → IngestParseError
    # (matches the documented contract: no Reports means the router will
    # record the original payload as UnparsedItem).
    with pytest.raises(IngestParseError):
        list(FhirDocumentReferenceAdapter().parse(payload))