"""Boundary tests for :mod:`mcc.ingest.schema`.

These tests pin down the invariants every downstream stage relies on:

* Timezone-awareness for ``observed_at`` / ``ref_snapshot_at``.
* ``ref_low <= ref_high`` when both present.
* Either ``value`` or non-empty ``value_text`` must be present (no silently
  empty rows).
* Unparsed reports must NOT carry structured items.
* Unparsed reports MUST carry at least one ``TextChunk``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from mcc.ingest.schema import (
    AbnormalFlag,
    IngestResult,
    RefSnapshot,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
    UnparsedItem,
)


UTC = timezone.utc


# ---------------------------------------------------------------------------
# ReportItem — ref_low <= ref_high + value-or-text invariants
# ---------------------------------------------------------------------------


def _aware_dt(**delta):
    base = datetime(2024, 1, 15, 9, 30, tzinfo=UTC)
    return base + timedelta(**delta)


def test_report_item_accepts_basic_numeric_item():
    item = ReportItem(
        name="空腹血糖",
        code="GLU",
        value=5.6,
        unit="mmol/L",
        ref_low=3.9,
        ref_high=6.1,
        abnormal_flag=AbnormalFlag.NORMAL,
    )
    assert item.value == 5.6
    assert item.ref_low == 3.9
    assert item.abnormal_flag is AbnormalFlag.NORMAL


def test_report_item_rejects_ref_low_greater_than_ref_high():
    with pytest.raises(ValidationError) as exc_info:
        ReportItem(
            name="ALT",
            value=42.0,
            unit="U/L",
            ref_low=50.0,
            ref_high=10.0,  # inverted
            abnormal_flag=AbnormalFlag.NORMAL,
        )
    assert "ref_low" in str(exc_info.value) and "ref_high" in str(exc_info.value)


def test_report_item_allows_only_one_ref_bound():
    # Half-open ranges are legitimate (e.g. "anything > 0 is normal").
    item = ReportItem(
        name="pH",
        value=7.4,
        ref_low=7.35,
        ref_high=None,
        unit="-",
    )
    assert item.ref_high is None and item.ref_low == 7.35


def test_report_item_rejects_fully_empty_value():
    with pytest.raises(ValidationError) as exc_info:
        ReportItem(name="Bogus", value=None, value_text="   ")
    assert "value" in str(exc_info.value).lower()


def test_report_item_accepts_non_numeric_value_text():
    item = ReportItem(name="尿蛋白", value_text="阴性", ref_low=None, ref_high=None)
    assert item.value is None
    assert item.value_text == "阴性"


def test_report_item_preserves_sub_id_for_repeated_observations():
    item = ReportItem(
        name="WBC",
        value=4.5,
        unit="10^9/L",
        ref_low=4.0,
        ref_high=10.0,
        abnormal_flag=AbnormalFlag.NORMAL,
        sub_id="1",
    )
    assert item.sub_id == "1"


# ---------------------------------------------------------------------------
# Report — observed_at / ref_snapshot_at timezone invariants
# ---------------------------------------------------------------------------


def _valid_items() -> list[ReportItem]:
    return [
        ReportItem(name="WBC", value=4.5, unit="10^9/L", ref_low=4.0, ref_high=10.0),
    ]


def _valid_chunks() -> list[TextChunk]:
    return [TextChunk(chunk_id="c1", section="FINDING", text="Patient stable.")]


def test_report_normalizes_naive_dt_to_error():
    """Naive datetimes must be rejected."""
    with pytest.raises(ValidationError) as exc_info:
        Report(
            type="LIS - 血常规",
            source_kind=SourceKind.LIS_HL7,
            patient_id="P123",
            observed_at=datetime(2024, 1, 15, 9, 30),  # naive!
            items=_valid_items(),
            text_chunks=_valid_chunks(),
            ref_snapshot_at=_aware_dt(),
        )
    assert "timezone" in str(exc_info.value).lower()


def test_report_accepts_aware_dt():
    r = Report(
        type="LIS - 血常规",
        source_kind=SourceKind.LIS_HL7,
        patient_id="P123",
        observed_at=_aware_dt(),
        items=_valid_items(),
        text_chunks=_valid_chunks(),
        ref_snapshot_at=_aware_dt(),
    )
    assert r.observed_at.tzinfo is UTC
    assert r.ref_snapshot_at.tzinfo is UTC


def test_report_unknown_source_payload_without_matching_adapter_uses_unparsed():
    """An UNPARSED report must NOT carry structured items."""
    with pytest.raises(ValidationError) as exc_info:
        Report(
            type="UNPARSED",
            source_kind=SourceKind.UNPARSED,
            patient_id="UNKNOWN",
            observed_at=_aware_dt(),
            items=_valid_items(),  # forbidden
            text_chunks=_valid_chunks(),
            ref_snapshot_at=_aware_dt(),
        )
    assert "unparsed" in str(exc_info.value).lower()


def test_report_unparsed_requires_at_least_one_text_chunk():
    with pytest.raises(ValidationError) as exc_info:
        Report(
            type="UNPARSED",
            source_kind=SourceKind.UNPARSED,
            patient_id="UNKNOWN",
            observed_at=_aware_dt(),
            items=[],
            text_chunks=[],
            ref_snapshot_at=_aware_dt(),
        )
    assert "textchunk" in str(exc_info.value).lower() or "text_chunk" in str(exc_info.value).lower()


def test_report_unparsed_with_only_raw_text_chunk_is_valid():
    r = Report(
        type="UNPARSED",
        source_kind=SourceKind.UNPARSED,
        patient_id="UNKNOWN",
        observed_at=_aware_dt(),
        items=[],
        text_chunks=[TextChunk(chunk_id="u1", section="raw", text="binary blob here")],
        ref_snapshot_at=_aware_dt(),
    )
    assert r.source_kind is SourceKind.UNPARSED
    assert r.items == []
    assert len(r.text_chunks) == 1


def test_report_attaches_ref_snapshot_pointer():
    snap = RefSnapshot(
        snapshot_id="ref-2024-01-01",
        snapshot_at=_aware_dt(),
        source="file",
    )
    r = Report(
        type="LIS - 血常规",
        source_kind=SourceKind.LIS_HL7,
        patient_id="P123",
        observed_at=_aware_dt(),
        items=_valid_items(),
        text_chunks=_valid_chunks(),
        ref_snapshot_at=_aware_dt(),
        ref_snapshot=snap,
    )
    assert r.ref_snapshot is not None
    assert r.ref_snapshot.snapshot_id == "ref-2024-01-01"


def test_report_to_audit_safe_dict_is_json_round_trippable():
    import json

    r = Report(
        type="LIS - 血常规",
        source_kind=SourceKind.LIS_HL7,
        patient_id="P123",
        observed_at=_aware_dt(),
        items=_valid_items(),
        text_chunks=_valid_chunks(),
        ref_snapshot_at=_aware_dt(),
    )
    blob = r.to_audit_safe_dict()
    # Datetimes must be strings now, not datetime objects.
    assert isinstance(blob["observed_at"], str)
    # Whole blob must be JSON-serializable (AuditEvent uses json.dumps).
    json.dumps(blob)


# ---------------------------------------------------------------------------
# IngestResult — collection container
# ---------------------------------------------------------------------------


def test_ingest_result_counters():
    ir = IngestResult()
    ir.reports.append(
        Report(
            type="LIS",
            source_kind=SourceKind.LIS_HL7,
            patient_id="P1",
            observed_at=_aware_dt(),
            items=_valid_items(),
            text_chunks=_valid_chunks(),
            ref_snapshot_at=_aware_dt(),
        )
    )
    ir.unparsed_items.append(
        UnparsedItem(
            source_kind_attempted=[SourceKind.LIS_HL7],
            raw_excerpt="broken payload",
            reason="demo",
            received_at=_aware_dt(),
        )
    )
    assert ir.report_count == 1
    assert ir.unparsed_count == 1


def test_unparsed_item_requires_timezone_aware_received_at():
    with pytest.raises(ValidationError):
        UnparsedItem(
            source_kind_attempted=[SourceKind.LIS_HL7],
            raw_excerpt="x",
            reason="y",
            received_at=datetime(2024, 1, 1, 0, 0),  # naive!
        )


def test_unparsed_item_rejects_empty_raw_excerpt():
    with pytest.raises(ValidationError):
        UnparsedItem(
            source_kind_attempted=[SourceKind.LIS_HL7],
            raw_excerpt="",
            reason="y",
            received_at=_aware_dt(),
        )
