"""Unit tests for :class:`Hl7OruAdapter` (T3).

Covers the three fixture files shipped under ``tests/fixtures/`` plus the
critical structural failure modes:

* Happy-path LIS ORU^R01 with three OBX and two NTE rows.
* Missing reference range (ref_low/ref_high are None, abnormal_flag comes
  from OBX-8).
* Repeated OBX with the same coded name (sub_id distinguishing rows).
* A non-HL7 payload that ``can_handle`` rejects at the router level.
* A "looks HL7 but corrupt" message that ``parse`` rejects via
  ``IngestParseError`` so the router falls back to UnparsedAdapter.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from mcc.ingest import (
    AbnormalFlag,
    SourceKind,
    UnparsedAdapter,
    build_default_router,
    ingest_payload,
)
from mcc.ingest.adapter_base import IngestParseError
from mcc.ingest.adapters.hl7_oru import Hl7OruAdapter


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _read(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# can_handle sniffing
# ---------------------------------------------------------------------------


def test_can_handle_accepts_oru_r01_normal() -> None:
    adapter = Hl7OruAdapter()
    raw = _read("hl7_oru_normal.txt")
    assert adapter.can_handle(raw) is True


def test_can_handle_rejects_non_hl7() -> None:
    adapter = Hl7OruAdapter()
    raw = _read("hl7_oru_invalid.txt")
    assert adapter.can_handle(raw) is False


def test_can_handle_rejects_empty() -> None:
    adapter = Hl7OruAdapter()
    assert adapter.can_handle("") is False
    assert adapter.can_handle(None) is False


def test_can_handle_accepts_with_content_type_hint() -> None:
    """Even when content_type mislabels the message, sniffing still
    validates the MSH-9 type code."""
    adapter = Hl7OruAdapter()
    raw = _read("hl7_oru_normal.txt")
    assert adapter.can_handle(raw, content_type="application/hl7-v2") is True
    assert adapter.can_handle(_read("hl7_oru_invalid.txt"), content_type="application/pdf") is False


# ---------------------------------------------------------------------------
# Happy-path parsing
# ---------------------------------------------------------------------------


def test_parse_normal_oru_produces_one_report_with_three_items() -> None:
    adapter = Hl7OruAdapter()
    reports = list(adapter.parse(_read("hl7_oru_normal.txt")))
    assert len(reports) == 1
    r = reports[0]
    assert r.source_kind is SourceKind.LIS_HL7
    assert r.patient_id == "PAT0001"
    # OBR-3 (Filler Order Number) is the canonical accession; OBR-2 is
    # the placer-side number which we surface via raw_excerpt for audit
    # but never substitute as the canonical accession_no.
    assert r.accession_no == "FILL0001"
    assert r.type.startswith("LIS")
    assert r.observed_at == datetime(2024, 7, 15, 9, 30, tzinfo=timezone.utc)
    assert r.ref_snapshot_at == datetime(2024, 7, 15, 9, 30, tzinfo=timezone.utc)
    assert len(r.items) == 3
    assert {it.name for it in r.items} == {"Glucose", "Hemoglobin", "White Blood Cells"}
    by_name = {it.name: it for it in r.items}
    glu = by_name["Glucose"]
    assert glu.value == pytest.approx(5.6)
    assert glu.unit == "mmol/L"
    assert glu.ref_low == pytest.approx(3.9)
    assert glu.ref_high == pytest.approx(6.1)
    assert glu.abnormal_flag is AbnormalFlag.NORMAL
    hgb = by_name["Hemoglobin"]
    assert hgb.value == pytest.approx(120)
    assert hgb.abnormal_flag is AbnormalFlag.LOW  # OBX-8 = 'L'
    assert len(r.text_chunks) == 2
    assert all(c.section == "COMMENT" for c in r.text_chunks)
    assert any("fasting" in c.text for c in r.text_chunks)


def test_parse_normal_oru_items_carry_raw_excerpt() -> None:
    adapter = Hl7OruAdapter()
    [r] = list(adapter.parse(_read("hl7_oru_normal.txt")))
    glu = next(it for it in r.items if it.name == "Glucose")
    assert glu.raw_excerpt is not None
    assert "GLU" in glu.raw_excerpt
    assert "5.6" in glu.raw_excerpt


# ---------------------------------------------------------------------------
# Missing reference range handling
# ---------------------------------------------------------------------------


def test_parse_missing_ref_range_does_not_fabricate() -> None:
    """When OBX-7 is empty, ref_low/ref_high must be None — never
    substituted with today's reference dictionary."""
    adapter = Hl7OruAdapter()
    [r] = list(adapter.parse(_read("hl7_oru_missing_ref.txt")))
    assert len(r.items) == 3
    for it in r.items:
        assert it.ref_low is None
        assert it.ref_high is None
        # abnormal_flag comes from OBX-8 (here 'N' → NORMAL); we never
        # auto-derive it from value vs absent range.
        assert it.abnormal_flag is AbnormalFlag.NORMAL
    assert not r.warnings


# ---------------------------------------------------------------------------
# Repeated OBX (same coded name) handling
# ---------------------------------------------------------------------------


def test_parse_repeated_obx_with_subid() -> None:
    adapter = Hl7OruAdapter()
    [r] = list(adapter.parse(_read("hl7_oru_repeated_obx.txt")))
    assert len(r.items) == 3
    orgs = [it for it in r.items if it.name == "Organism 1" or "Organism" in (it.name or "")]
    # Both organism rows survive (we keyed by name+sub_id, so the second
    # 'Organism' is preserved as a separate TextChunk-equivalent Item with
    # the same name).
    org_names = [it.name for it in r.items if "Organism" in (it.name or "")]
    assert len(org_names) == 2
    # Non-numeric text observations land in value_text (not value).
    for it in r.items:
        if "Organism" in it.name:
            assert it.value is None
            assert it.value_text in {"E. coli", "K. pneumoniae"}
            assert it.abnormal_flag is AbnormalFlag.ABOVE_HIGH  # 'A'


# ---------------------------------------------------------------------------
# SourceRouter integration: invalid payload falls back to UnparsedAdapter
# ---------------------------------------------------------------------------


def test_router_routes_non_hl7_to_unparsed_adapter() -> None:
    """A plain-text payload must not raise; it must become an UnparsedItem.

    Note on registry order: the default router registers the
    UnparsedAdapter first (because it is the universal fallback whose
    ``can_handle`` always returns True). When the HL7 adapter's
    ``can_handle`` returns False (e.g. plain text), the router walks the
    registry and falls through to the UnparsedAdapter — so the
    ``attempted`` list naturally contains only ``UNPARSED`` in this case.
    """
    adapter = Hl7OruAdapter()
    router = build_default_router()
    router._registry.register(adapter)  # type: ignore[attr-defined]

    raw = _read("hl7_oru_invalid.txt")
    result = router.ingest_payload(raw)
    assert len(result.unparsed_items) == 1
    item = result.unparsed_items[0]
    assert item.raw_excerpt == raw
    # The unparsed Report must also exist and be UNPARSED-shaped.
    assert any(r.source_kind is SourceKind.UNPARSED for r in result.reports)


def test_router_routes_hl7_to_hl7_adapter() -> None:
    """With a route_hint, the router short-circuits sniffing and dispatches
    to the LIS_HL7 adapter even though the UnparsedAdapter is registered
    first. This is the contract ESB listeners use when they already know
    the message type."""
    adapter = Hl7OruAdapter()
    router = build_default_router()
    router._registry.register(adapter)  # type: ignore[attr-defined]

    result = router.ingest_payload(
        _read("hl7_oru_normal.txt"), route_hint=SourceKind.LIS_HL7
    )
    assert len(result.unparsed_items) == 0
    assert len(result.reports) == 1
    assert result.reports[0].source_kind is SourceKind.LIS_HL7


def test_router_falls_back_on_structural_failure() -> None:
    """A payload that can_handle accepts but parse rejects must fall back
    to the UnparsedAdapter (i.e. ``IngestParseError`` is caught by the
    router and the bytes are preserved)."""
    adapter = Hl7OruAdapter()
    router = build_default_router()
    router._registry.register(adapter)  # type: ignore[attr-defined]

    # Hand-craft an HL7-shaped message that sniffs as ORU^R01 but lacks OBR.
    raw = (
        "MSH|^~\\&|LIS|HIS|LIS|HIS|20240715103000||ORU^R01|MSG00099|P|2.5\r"
        "PID|1||PAT_NO_OBR|||19800101|M\r"
    )
    # can_handle should accept (MSH + ORU^R01 in field 9).
    assert adapter.can_handle(raw) is True
    # parse() raises:
    with pytest.raises(IngestParseError):
        list(adapter.parse(raw))
    # Router translates the raise into an UnparsedItem — we drive it via
    # route_hint so the HL7 adapter (not the UnparsedAdapter) is picked.
    result = router.ingest_payload(raw, route_hint=SourceKind.LIS_HL7)
    assert len(result.unparsed_items) == 1
    assert result.unparsed_items[0].raw_excerpt == raw


# ---------------------------------------------------------------------------
# Top-level convenience entry point
# ---------------------------------------------------------------------------


def test_ingest_payload_convenience_with_registered_router() -> None:
    adapter = Hl7OruAdapter()
    router = build_default_router()
    router._registry.register(adapter)  # type: ignore[attr-defined]

    result = ingest_payload(
        _read("hl7_oru_normal.txt"), router=router, route_hint=SourceKind.LIS_HL7
    )
    assert result.reports and result.reports[0].source_kind is SourceKind.LIS_HL7


# ---------------------------------------------------------------------------
# Ref-snapshot-at == OBR-7 invariant (NEWS_SEED audit hook)
# ---------------------------------------------------------------------------


def test_ref_snapshot_at_uses_obr7_not_now() -> None:
    """ref_snapshot_at must come from OBR-7 / OBR-22, not from clock-now.

    This is the audit-critical invariant that prevents the DiffPoint
    engine from misclassifying old lab values against today's reference
    dictionary (see CLAUDE.md and T24).
    """
    adapter = Hl7OruAdapter()
    [r] = list(adapter.parse(_read("hl7_oru_normal.txt")))
    assert r.ref_snapshot_at == datetime(2024, 7, 15, 9, 30, tzinfo=timezone.utc)
    assert r.observed_at == r.ref_snapshot_at


# ---------------------------------------------------------------------------
# UnparsedAdapter direct sanity (proves the fallback target is healthy)
# ---------------------------------------------------------------------------


def test_unparsed_adapter_is_present_in_default_router() -> None:
    router = build_default_router()
    kinds = [a.source_kind() for a in router.adapters()]
    assert SourceKind.UNPARSED in kinds
