"""DiffEngine — multi-report, time-ordered aggregation around DiffPointDetector.

The engine (T9 part 2) is responsible for choosing *which pairs of
ReportItems to compare*. It does not invent pairs; it walks the time-sorted
list of reports for a single patient and, for each item name observed
across at least one report, emits a DiffPoint between the two
time-adjacent reports carrying that item (rolling pairwise).

Public surface
--------------

* :func:`detect_all` — takes an iterable of :class:`Report` for one patient
  and returns a deterministic :class:`DiffEngineResult`.
* :class:`DiffEngineResult` — thin wrapper providing helpers the LLM
  summarizer (T10) and the multi-item anomaly detector (T20) consume.

Determinism
-----------

* Reports are sorted by ``observed_at`` ascending; ties broken by
  ``accession_no`` (None last).
* For each ``item_name`` observed in at least one report, we walk the
  chronologically-ordered list of (report, item) observations and emit a
  DiffPoint per adjacent pair (rolling). This means the diff *stream*
  captures all transitions, including mid-range "value went up then down".
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from mcc.diff.diff_point_detector import detect
from mcc.diff.models import DiffPoint
from mcc.ingest.schema import Report, ReportItem


class DiffEngineResult(BaseModel):
    """Output of :func:`detect_all` — a list of diff points plus provenance."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(..., min_length=1)
    diff_points: List[DiffPoint] = Field(default_factory=list)
    skipped_item_names: List[str] = Field(
        default_factory=list,
        description="Item names that only appeared once; no diff emitted.",
    )
    report_count: int = Field(default=0, ge=0)
    pair_count: int = Field(default=0, ge=0)

    @property
    def count(self) -> int:
        return len(self.diff_points)

    def by_item(self, item_name: str) -> List[DiffPoint]:
        return [d for d in self.diff_points if d.item_name == item_name]

    def only_abnormal(self) -> List[DiffPoint]:
        return [d for d in self.diff_points if d.is_abnormal_now]


def _stable_sort_key(report: Report) -> Tuple:
    """Sort key: observed_at first, None accession last, accession then."""
    return (report.observed_at, report.accession_no is None, report.accession_no or "")


def _rolling_pairs(reports: List[Report]) -> Iterable[Tuple[Report, Report]]:
    """Yield adjacent (prev, curr) report pairs in observed_at order."""
    for i in range(len(reports) - 1):
        yield reports[i], reports[i + 1]


def detect_all(reports: Iterable[Report], patient_id: str) -> DiffEngineResult:
    """Compute time-ordered diff points for one patient."""
    sorted_reports = sorted(list(reports), key=_stable_sort_key)
    sorted_reports = [r for r in sorted_reports if r.patient_id == patient_id]

    # Collect the union of all item names we observed across the patient.
    observed_items: dict[str, int] = {}
    for r in sorted_reports:
        for it in r.items:
            observed_items[it.name] = observed_items.get(it.name, 0) + 1

    diff_points: List[DiffPoint] = []
    pair_count = 0

    for prev_report, curr_report in _rolling_pairs(sorted_reports):
        pair_count += 1
        # Only diff items that BOTH reports carry — anything else is a
        # MISSING diff and gets handled by the inner detect() path.
        prev_names = {it.name for it in prev_report.items}
        curr_names = {it.name for it in curr_report.items}
        common_names = prev_names & curr_names

        # Also carry items that appear only on one side so MISSING diffs
        # are surfaced with explicit provenance.
        all_names = prev_names | curr_names

        for item_name in sorted(all_names):
            dp = detect(
                prev_report=prev_report,
                curr_report=curr_report,
                item_name=item_name,
            )
            # If both sides are absent (item not in either report — should
            # not happen since we iterate over the union — defensive).
            if item_name not in common_names:
                # This is already the MISSING path inside detect(); just keep it.
                pass
            diff_points.append(dp)

    skipped = sorted(name for name, n in observed_items.items() if n < 2)

    return DiffEngineResult(
        patient_id=patient_id,
        diff_points=diff_points,
        skipped_item_names=skipped,
        report_count=len(sorted_reports),
        pair_count=pair_count,
    )


__all__ = [
    "DiffEngineResult",
    "detect_all",
]
