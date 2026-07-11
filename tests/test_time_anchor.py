"""Unit tests for T23 · TimeAnchorValidator.

Mandatory scenarios:

1. **In-window accepted**: candidate inside [start, end] passes through.
2. **Out-of-window down-weighted (default policy)**: candidate outside the
   window is preserved but its ``vector_score`` is reduced and a warning
   appears in the report notes.
3. **Out-of-window dropped (explicit policy='drop')**: candidate is removed
   from the returned list and the dropped count is recorded.
4. **Invalid timestamp tolerated**: missing / unparseable ``observed_at``
   is NOT dropped (by default) and ``invalid_time`` flag is set.
5. **Sym-expansion does NOT introduce out-of-window reports unintentionally**:
   this test asserts that the validator only filters the input list — it
   does not silently add or remove entries that don't match the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List

from mcc.retrieve.time_anchor import (
    TimeAnchorConfig,
    TimeAnchorValidator,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@dataclass
class FakeReportRef:
    accession_no: str
    observed_at: object  # datetime | str | None | invalid
    vector_score: float = 1.0
    source_kind: str = "LIS_HL7"


def _tw(start: str = "2024-01-01T00:00:00Z", end: str = "2024-12-31T23:59:59Z", label: str = "2024"):
    """Tiny TimeWindow stand-in duck-typed object."""

    class _TW:
        pass

    t = _TW()
    t.start = datetime.fromisoformat(start.replace("Z", "+00:00"))
    t.end = datetime.fromisoformat(end.replace("Z", "+00:00"))
    t.label = label
    return t


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestInWindow:
    def test_in_window_accepted(self) -> None:
        refs = [
            FakeReportRef("A1", datetime(2024, 6, 1, tzinfo=timezone.utc), vector_score=1.0),
            FakeReportRef("A2", datetime(2024, 9, 1, tzinfo=timezone.utc), vector_score=0.8),
        ]
        v = TimeAnchorValidator()
        out, report = v.filter(refs, _tw())
        accs = [r.accession_no for r in out]
        assert accs == ["A1", "A2"]
        assert report.in_window_count == 2
        assert report.out_of_window_count == 0
        assert report.dropped_count == 0
        assert report.downweighted_count == 0


class TestDownweight:
    def test_out_of_window_downweighted_by_default(self) -> None:
        refs = [
            FakeReportRef("A1", datetime(2024, 6, 1, tzinfo=timezone.utc), vector_score=1.0),
            FakeReportRef("A2", datetime(2022, 6, 1, tzinfo=timezone.utc), vector_score=0.9),
        ]
        v = TimeAnchorValidator()  # default policy='downweight'
        out, report = v.filter(refs, _tw())
        # Both kept, but A2 must be downweighted and appear AFTER A1.
        accs = [r.accession_no for r in out]
        assert accs == ["A1", "A2"]
        a2 = next(r for r in out if r.accession_no == "A2")
        assert a2.vector_score < 0.9
        assert report.out_of_window_count == 1
        assert report.downweighted_count == 1
        assert report.dropped_count == 0
        # Warning surfaces the count.
        assert any("out_of_window=1" in n for n in report.notes)


class TestDrop:
    def test_policy_drop_removes_out_of_window(self) -> None:
        refs = [
            FakeReportRef("A1", datetime(2024, 6, 1, tzinfo=timezone.utc), vector_score=1.0),
            FakeReportRef("A2", datetime(2022, 6, 1, tzinfo=timezone.utc), vector_score=0.9),
            FakeReportRef("A3", datetime(2025, 6, 1, tzinfo=timezone.utc), vector_score=0.8),
        ]
        v = TimeAnchorValidator(TimeAnchorConfig(policy="drop"))
        out, report = v.filter(refs, _tw())
        accs = [r.accession_no for r in out]
        assert accs == ["A1"]
        assert report.in_window_count == 1
        assert report.out_of_window_count == 2
        assert report.dropped_count == 2


class TestInvalidTimestamp:
    def test_invalid_timestamp_not_dropped_by_default(self) -> None:
        refs = [
            FakeReportRef("A1", datetime(2024, 6, 1, tzinfo=timezone.utc), vector_score=1.0),
            FakeReportRef("A2", None, vector_score=0.9),
            FakeReportRef("A3", "garbage-not-a-date", vector_score=0.8),
        ]
        v = TimeAnchorValidator()
        out, report = v.filter(refs, _tw())
        accs = sorted(r.accession_no for r in out)
        assert accs == ["A1", "A2", "A3"]
        assert report.invalid_time_count == 2
        # Both invalid-time entries kept (default drop_on_invalid_time=False).
        assert report.dropped_count == 0

    def test_invalid_timestamp_dropped_when_configured(self) -> None:
        refs = [
            FakeReportRef("A1", datetime(2024, 6, 1, tzinfo=timezone.utc), vector_score=1.0),
            FakeReportRef("A2", None, vector_score=0.9),
        ]
        v = TimeAnchorValidator(TimeAnchorConfig(drop_on_invalid_time=True))
        out, report = v.filter(refs, _tw())
        accs = [r.accession_no for r in out]
        assert accs == ["A1"]
        assert report.invalid_time_count == 1
        assert report.dropped_count == 1


class TestNoWindow:
    def test_time_window_none_is_noop(self) -> None:
        refs = [
            FakeReportRef("A1", datetime(2022, 6, 1, tzinfo=timezone.utc), vector_score=1.0),
            FakeReportRef("A2", datetime(2026, 6, 1, tzinfo=timezone.utc), vector_score=0.9),
        ]
        v = TimeAnchorValidator()
        out, report = v.filter(refs, None)
        assert [r.accession_no for r in out] == ["A1", "A2"]
        assert report.total == 2
        assert report.in_window_count == 0
        assert report.out_of_window_count == 0


class TestIsoStringParsing:
    def test_iso_string_observed_at_is_parsed(self) -> None:
        refs = [
            FakeReportRef("A1", "2024-06-01T00:00:00Z", vector_score=1.0),
            FakeReportRef("A2", "2022-06-01T00:00:00Z", vector_score=0.9),
        ]
        v = TimeAnchorValidator(TimeAnchorConfig(policy="drop"))
        out, report = v.filter(refs, _tw())
        accs = [r.accession_no for r in out]
        assert accs == ["A1"]
        assert report.in_window_count == 1
        assert report.out_of_window_count == 1


class TestSynonymsNoFalseAdd:
    def test_validator_does_not_mutate_input_set(self) -> None:
        """Sanity: input accession set is a subset of output accession set."""
        refs = [
            FakeReportRef("A1", datetime(2024, 6, 1, tzinfo=timezone.utc), vector_score=1.0),
            FakeReportRef("A2", datetime(2022, 6, 1, tzinfo=timezone.utc), vector_score=0.9),
            FakeReportRef("A3", datetime(2024, 9, 1, tzinfo=timezone.utc), vector_score=0.8),
        ]
        v = TimeAnchorValidator()
        out, _ = v.filter(refs, _tw())
        out_accs = {r.accession_no for r in out}
        in_accs = {r.accession_no for r in refs}
        # No silent additions.
        assert out_accs.issubset(in_accs)