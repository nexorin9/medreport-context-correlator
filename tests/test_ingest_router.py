"""Routing tests for :mod:`mcc.ingest.router` and :mod:`mcc.ingest.unparsed`.

Each test installs *stub* adapters via ``AdapterRegistry`` so we exercise
the router without depending on the real HL7 / PACS / FHIR adapters that
land in T3..T5. The real adapters will use the same registration API.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterator

import pytest

from mcc.ingest.adapter_base import (
    AbstractReportAdapter,
    AdapterRegistry,
    IngestParseError,
)
from mcc.ingest.router import SourceRouter
from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)
from mcc.ingest.unparsed import UnparsedAdapter


UTC = timezone.utc


def _aware_dt(**delta):
    base = datetime(2024, 5, 1, 12, 0, tzinfo=UTC)
    return base + timedelta(**delta)


def _aware_now():
    return datetime(2024, 5, 1, 12, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Stub adapters used throughout the suite
# ---------------------------------------------------------------------------


class _LisStubAdapter(AbstractReportAdapter):
    """Pretends to understand a payload shaped like a tiny HL7 v2 message."""

    def source_kind(self) -> SourceKind:
        return SourceKind.LIS_HL7

    def can_handle(self, payload, content_type=None) -> bool:
        return isinstance(payload, dict) and payload.get("kind") == "lis-stub"

    def parse(self, payload, content_type=None) -> Iterator[Report]:
        if not self.can_handle(payload, content_type=content_type):
            raise IngestParseError("not a lis-stub")
        report = Report(
            type="LIS - stub",
            source_kind=SourceKind.LIS_HL7,
            patient_id=payload["patient_id"],
            accession_no=payload.get("accession_no"),
            observed_at=_aware_dt(),
            items=[
                ReportItem(
                    name="HbA1c",
                    value=payload["hba1c"],
                    unit="%",
                    ref_low=4.0,
                    ref_high=6.0,
                    abnormal_flag=(
                        AbnormalFlag.HIGH if payload["hba1c"] > 6.0 else AbnormalFlag.NORMAL
                    ),
                )
            ],
            text_chunks=[TextChunk(chunk_id="c1", section="COMMENT", text="ok")],
            ref_snapshot_at=_aware_dt(),
        )
        yield report


class _FhirStubAdapter(AbstractReportAdapter):
    """Pretends to understand FHIR DiagnosticReport-shaped dicts."""

    def source_kind(self) -> SourceKind:
        return SourceKind.FHIR_DIAGNOSTIC_REPORT

    def can_handle(self, payload, content_type=None) -> bool:
        return (
            isinstance(payload, dict)
            and payload.get("resourceType") == "DiagnosticReport"
        )

    def parse(self, payload, content_type=None) -> Iterator[Report]:
        if not self.can_handle(payload, content_type=content_type):
            raise IngestParseError("not a DiagnosticReport")
        report = Report(
            type="FHIR - DiagnosticReport",
            source_kind=SourceKind.FHIR_DIAGNOSTIC_REPORT,
            patient_id=payload.get("subject", {}).get("reference", "UNKNOWN").split("/")[-1],
            observed_at=_aware_dt(),
            items=[],
            text_chunks=[
                TextChunk(
                    chunk_id="fhir-c1",
                    section="CONCLUSION",
                    text="Concluded without structured findings.",
                )
            ],
            ref_snapshot_at=_aware_dt(),
        )
        yield report


class _ExplodingAdapter(AbstractReportAdapter):
    """Always claims a payload then always raises — used to exercise fallback."""

    def source_kind(self) -> SourceKind:
        return SourceKind.PACS_PDF

    def can_handle(self, payload, content_type=None) -> bool:
        # Claim everything that came with PACS-like marker, so the router
        # routes to us and then we explode.
        if isinstance(payload, dict):
            return payload.get("__force_explode__") is True
        return False

    def parse(self, payload, content_type=None) -> Iterator[Report]:
        raise IngestParseError("forced boom for test")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_router(*adapters: AbstractReportAdapter) -> SourceRouter:
    reg = AdapterRegistry()
    for a in adapters:
        reg.register(a)
    return SourceRouter(reg)


# ---------------------------------------------------------------------------
# Router — happy path: LIS + FHIR stubs route correctly, unparsed fallback
# never fires
# ---------------------------------------------------------------------------


def test_router_dispatches_to_lis_stub_when_payload_matches():
    router = _build_router(_LisStubAdapter(), _FhirStubAdapter())
    res = router.ingest_payload(
        {"kind": "lis-stub", "patient_id": "P001", "accession_no": "A1", "hba1c": 7.2},
        content_type="application/hl7-v2",
        received_at=_aware_now(),
    )
    assert res.report_count == 1
    assert res.unparsed_count == 0
    assert res.reports[0].source_kind is SourceKind.LIS_HL7
    assert res.reports[0].items[0].abnormal_flag is AbnormalFlag.HIGH


def test_router_dispatches_to_fhir_stub_when_payload_is_diagnostic_report():
    router = _build_router(_LisStubAdapter(), _FhirStubAdapter())
    res = router.ingest_payload(
        {"resourceType": "DiagnosticReport", "subject": {"reference": "Patient/P002"}},
        content_type="application/fhir+json",
        received_at=_aware_now(),
    )
    assert res.report_count == 1
    assert res.reports[0].source_kind is SourceKind.FHIR_DIAGNOSTIC_REPORT


def test_router_route_hint_overrides_sniffing():
    router = _build_router(_LisStubAdapter(), _FhirStubAdapter())
    # Payload is LIS-shaped but we force FHIR route via the hint.
    res = router.ingest_payload(
        {"kind": "lis-stub", "patient_id": "P003", "hba1c": 5.0},
        content_type="application/fhir+json",
        route_hint=SourceKind.FHIR_DIAGNOSTIC_REPORT,
        received_at=_aware_now(),
    )
    # LIS stub can_handle() returns True for the payload, but route_hint
    # takes precedence so we go to FHIR — and FHIR stub raises because
    # the payload isn't shaped right. Result: unparsed.
    assert res.unparsed_count == 1
    assert res.unparsed_items[0].source_kind_attempted[0] is SourceKind.FHIR_DIAGNOSTIC_REPORT


# ---------------------------------------------------------------------------
# Router — fallback path: explosion + garbage + corrupt PDF
# ---------------------------------------------------------------------------


def test_router_falls_back_to_unparsed_when_adapter_raises():
    router = _build_router(_ExplodingAdapter())
    res = router.ingest_payload(
        {"__force_explode__": True, "fake": "pdf bytes here"},
        content_type="application/pdf",
        received_at=_aware_now(),
    )
    # Reports: one UNPARSED Report with raw text. unparsed_items: one entry
    # noting the attempted source and reason.
    assert res.report_count == 1
    assert res.unparsed_count == 1
    assert res.reports[0].source_kind is SourceKind.UNPARSED
    assert res.unparsed_items[0].source_kind_attempted == [SourceKind.PACS_PDF]
    assert "boom" in res.unparsed_items[0].reason
    # The raw_excerpt MUST NOT be lost.
    assert res.unparsed_items[0].raw_excerpt  # non-empty


def test_router_routes_unparseable_garbage_to_unparsed_directly():
    """No source-specific adapter claims random garbage → unparsed fallback."""
    router = _build_router(_LisStubAdapter(), _FhirStubAdapter())
    res = router.ingest_payload(
        b"\x00\x01\x02\x03\xff\xfe not even text",
        content_type="application/octet-stream",
        received_at=_aware_now(),
    )
    assert res.report_count == 1
    assert res.reports[0].source_kind is SourceKind.UNPARSED
    # Only the unparsed fallback should have run — no other adapter was tried.
    assert res.unparsed_items[0].source_kind_attempted == [SourceKind.UNPARSED]


def test_router_unparsed_keeps_original_bytes_intact_in_raw_excerpt():
    """Even binary / non-text payloads must survive losslessly into raw_excerpt."""
    router = _build_router()
    payload = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    res = router.ingest_payload(
        payload,
        content_type="image/png",
        received_at=_aware_now(),
    )
    assert res.report_count == 1
    assert res.unparsed_count == 1
    # The PNG signature must appear (lossy 'replace' uses U+FFFD, but the
    # surrounding ASCII bits MUST survive).
    assert "PNG" in res.unparsed_items[0].raw_excerpt


# ---------------------------------------------------------------------------
# AdapterRegistry — ordering, can_handle errors, validation
# ---------------------------------------------------------------------------


def test_registry_picks_first_adapter_whose_can_handle_returns_true():
    reg = AdapterRegistry()
    a = _LisStubAdapter()
    b = _FhirStubAdapter()
    reg.register(a)
    reg.register(b)
    # LIS-stub claims payloads of shape {"kind": "lis-stub", ...}
    picked = reg.pick({"kind": "lis-stub", "patient_id": "P1", "hba1c": 5.0})
    assert picked is a
    picked_fhir = reg.pick({"resourceType": "DiagnosticReport"})
    assert picked_fhir is b


def test_registry_pick_returns_none_when_nothing_matches_and_no_unparsed_registered():
    reg = AdapterRegistry()
    reg.register(_LisStubAdapter())
    # No unparsed adapter registered and LIS won't claim a DiagnosticReport.
    picked = reg.pick({"resourceType": "DiagnosticReport"})
    assert picked is None


def test_registry_rejects_non_adapter_registrations():
    reg = AdapterRegistry()
    with pytest.raises(TypeError):
        reg.register("not-an-adapter")


def test_registry_pick_swallows_can_handle_exceptions():
    """A flaky can_handle MUST NOT block the chain of remaining adapters."""

    class BrokenAdapter(AbstractReportAdapter):
        def source_kind(self) -> SourceKind:
            return SourceKind.RIS_TEXT

        def can_handle(self, payload, content_type=None) -> bool:
            raise RuntimeError("intentional boom")

        def parse(self, payload, content_type=None) -> Iterator[Report]:
            yield from ()

    reg = AdapterRegistry()
    reg.register(BrokenAdapter())
    reg.register(_FhirStubAdapter())
    picked = reg.pick({"resourceType": "DiagnosticReport"})
    assert picked is not None and picked.source_kind() is SourceKind.FHIR_DIAGNOSTIC_REPORT


# ---------------------------------------------------------------------------
# SourceRouter — auto-registers UnparsedAdapter when missing
# ---------------------------------------------------------------------------


def test_router_auto_registers_unparsed_when_missing_from_registry():
    router = _build_router(_LisStubAdapter())  # no explicit unparsed
    # Last-registered adapter should be UnparsedAdapter.
    kinds = [a.source_kind() for a in router.adapters()]
    assert SourceKind.UNPARSED in kinds
    # And in fact the very last one (so it wins the can_handle fallback).
    assert kinds[-1] is SourceKind.UNPARSED


def test_router_rejects_unparsed_factory_with_wrong_source_kind():
    class FakeUnparsed(AbstractReportAdapter):
        def source_kind(self) -> SourceKind:
            return SourceKind.LIS_HL7  # wrong

        def can_handle(self, payload, content_type=None) -> bool:
            return True

        def parse(self, payload, content_type=None) -> Iterator[Report]:
            yield from ()

    with pytest.raises(TypeError):
        SourceRouter(AdapterRegistry(), default_unparsed=FakeUnparsed())


# ---------------------------------------------------------------------------
# batch entry + received_at validation
# ---------------------------------------------------------------------------


def test_ingest_batch_aggregates_reports_and_unparsed():
    router = _build_router(_LisStubAdapter(), _FhirStubAdapter())
    payloads = [
        {"kind": "lis-stub", "patient_id": "P1", "hba1c": 5.0},
        {"resourceType": "DiagnosticReport", "subject": {"reference": "Patient/P2"}},
        b"corrupt garbage",
    ]
    res = router.ingest_batch(payloads, received_at=_aware_now())
    assert res.report_count == 3  # 2 parsed + 1 unparsed
    assert res.unparsed_count == 1
    parsed_source_kinds = {r.source_kind for r in res.reports}
    assert SourceKind.LIS_HL7 in parsed_source_kinds
    assert SourceKind.FHIR_DIAGNOSTIC_REPORT in parsed_source_kinds
    assert SourceKind.UNPARSED in parsed_source_kinds


def test_router_rejects_naive_received_at():
    router = _build_router(_LisStubAdapter())
    naive = datetime(2024, 1, 1, 0, 0)  # no tzinfo
    with pytest.raises(ValueError):
        router.ingest_payload({"kind": "lis-stub", "patient_id": "P1"}, received_at=naive)


def test_router_unparsed_emits_warning_for_truly_empty_payload():
    router = _build_router(_LisStubAdapter())
    res = router.ingest_payload(None, received_at=_aware_now())
    # Empty payload cannot produce a meaningful UnparsedItem; we surface a
    # warning instead of fabricating a fake.
    assert res.report_count == 0
    assert res.unparsed_count == 0
    assert any("empty payload" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# UnparsedAdapter direct usage
# ---------------------------------------------------------------------------


def test_unparsed_adapter_chunks_blob_with_stable_chunk_id():
    adapter = UnparsedAdapter()
    chunks = list(
        adapter.parse(
            b"example garbage",
            content_type="text/plain",
            source_tag="esb_msg_4711",
            received_at=_aware_now(),
        )
    )
    assert len(chunks) == 1
    assert chunks[0].source_kind is SourceKind.UNPARSED
    assert "esb_msg_4711" in chunks[0].text_chunks[0].chunk_id
    assert chunks[0].items == []


def test_unparsed_adapter_section_label_sanitized_from_content_type():
    adapter = UnparsedAdapter()
    chunks = list(
        adapter.parse(
            b"x",
            content_type="application/hl7-v2+ER; charset=utf-8",
            received_at=_aware_now(),
        )
    )
    section = chunks[0].text_chunks[0].section
    assert ";" not in section
    assert "/" not in section
    # Whitelisted character class only.
    assert all(c.isalnum() or c in ("_", "-") for c in section)


def test_unparsed_adapter_truncates_huge_payload():
    adapter = UnparsedAdapter()
    huge = ("x" * 200_000).encode("utf-8")
    chunks = list(adapter.parse(huge, received_at=_aware_now()))
    assert len(chunks[0].text_chunks[0].text) < 70_000  # 64KiB cap + truncation marker
    assert "truncated" in chunks[0].text_chunks[0].text


def test_unparsed_adapter_extracts_accession_no_when_present():
    adapter = UnparsedAdapter()
    chunks = list(
        adapter.parse(
            {"accession_no": "ACC-12345", "raw": "blob"},
            content_type="application/json",
            received_at=_aware_now(),
        )
    )
    assert chunks[0].accession_no == "ACC-12345"
