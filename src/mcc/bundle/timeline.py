"""Timeline schema + rendering for ``PatientReportBundle``.

The timeline is the **single** canonical rendering of a patient's report
history. It is rendered to both Markdown (for human review, citation in
audit exports, and LLM pre-prompt inspection) and JSON (for downstream
``/bundle/{patient_id}`` API consumers).

Design notes
------------

* Each Report becomes one **anchor** block on the timeline. Anchors are
  always sorted by ``observed_at`` ascending so the resulting text reads
  chronologically. Ties (identical timestamps) are broken by
  ``accession_no`` then by the order received.
* Between adjacent reports, if the gap exceeds ``time_break_threshold`` a
  ``time_break`` sentinel is inserted so downstream readers (clinicians
  and LLMs alike) can immediately see where a year-long clinical gap
  occurred. Default threshold is 30 days.
* We **never split** a single Report across two anchors. This is the
  load-bearing invariant cited in T6's description and reused by T27
  partial-overlap windowing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, List, Optional

from ..ingest.schema import Report, ReportItem, TextChunk


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


DEFAULT_TIME_BREAK_THRESHOLD_DAYS = 30
"""Reports whose ``observed_at`` is more than this many days after the
previous one earn a ``time_break`` marker in the timeline render."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class TimelineConfig:
    """Render-time configuration knobs for the timeline."""

    time_break_threshold_days: int = DEFAULT_TIME_BREAK_THRESHOLD_DAYS
    include_unparsed: bool = True
    """Whether to render UNPARSED reports as their raw text chunks."""

    include_warnings: bool = True
    """Whether to surface Report.warnings in the timeline."""

    max_items_per_report: Optional[int] = None
    """If set, truncate per-report item tables to this many rows."""

    max_text_chars_per_chunk: Optional[int] = None
    """If set, truncate chunk text to this many characters."""


@dataclass
class TimelineItem:
    """A single item row in the rendered timeline."""

    name: str
    value_repr: str  # Stringified value: "5.6 mmol/L" or "see text"
    ref_range: str  # e.g. "3.9 - 6.1 mmol/L" or ""
    abnormal_flag: str
    code: Optional[str] = None
    raw_excerpt: Optional[str] = None
    sub_id: Optional[str] = None


@dataclass
class TimelineChunk:
    """A free-text chunk rendered onto the timeline."""

    chunk_id: str
    section: str
    text: str


@dataclass
class TimelineAnchor:
    """One anchor per Report on the timeline."""

    patient_id: str
    accession_no: Optional[str]
    report_type: str
    source_kind: str
    observed_at: datetime
    ref_snapshot_at: datetime
    items: List[TimelineItem] = field(default_factory=list)
    chunks: List[TimelineChunk] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    is_unparsed: bool = False

    @property
    def short_label(self) -> str:
        """Stable human-readable label, e.g. ``LIS - 血常规 @ 2024-05-12T08:30Z``."""
        ts = self.observed_at.strftime("%Y-%m-%dT%H:%MZ")
        return f"{self.report_type} @ {ts} [{self.source_kind}]"


@dataclass
class TimelineGap:
    """A sentinel inserted between two anchors whose observed_at is far apart."""

    from_observed_at: datetime
    to_observed_at: datetime
    delta_days: int
    label: str  # e.g. "[time_break: 412 days]"


# ---------------------------------------------------------------------------
# Anchor construction
# ---------------------------------------------------------------------------


def _stringify_item_value(item: ReportItem) -> str:
    """Render ``ReportItem`` into a single-line value string."""
    parts: List[str] = []
    if item.value is not None:
        parts.append(f"{item.value:g}")
    elif item.value_text is not None and item.value_text.strip():
        parts.append(item.value_text.strip())
    else:
        parts.append("(no value)")
    if item.unit:
        parts.append(item.unit)
    return " ".join(parts)


def _stringify_ref_range(item: ReportItem) -> str:
    """Render ``ReportItem.ref_low/ref_high`` as a compact range string."""
    lo, hi = item.ref_low, item.ref_high
    if lo is None and hi is None:
        return ""
    if lo is not None and hi is not None:
        return f"{lo:g} - {hi:g}"
    if lo is not None:
        return f"≥ {lo:g}"
    return f"≤ {hi:g}"


def _truncate(s: str, limit: Optional[int]) -> str:
    if limit is None:
        return s
    if len(s) <= limit:
        return s
    suffix = "…"
    return s[: max(0, limit - len(suffix))] + suffix


def report_to_anchor(
    report: Report,
    *,
    config: Optional[TimelineConfig] = None,
) -> TimelineAnchor:
    """Convert one ``Report`` into a ``TimelineAnchor``."""
    cfg = config or TimelineConfig()
    is_unparsed = report.source_kind.value == "UNPARSED"

    items: List[TimelineItem] = []
    if not is_unparsed:
        for item in report.items:
            items.append(
                TimelineItem(
                    name=item.name,
                    value_repr=_stringify_item_value(item),
                    ref_range=_stringify_ref_range(item),
                    abnormal_flag=item.abnormal_flag.value,
                    code=item.code,
                    raw_excerpt=item.raw_excerpt,
                    sub_id=item.sub_id,
                )
            )
        if cfg.max_items_per_report is not None:
            items = items[: cfg.max_items_per_report]

    chunks: List[TimelineChunk] = []
    for c in report.text_chunks:
        chunks.append(
            TimelineChunk(
                chunk_id=c.chunk_id,
                section=c.section,
                text=_truncate(c.text, cfg.max_text_chars_per_chunk),
            )
        )

    warnings: List[str] = []
    if cfg.include_warnings:
        warnings = list(report.warnings)

    return TimelineAnchor(
        patient_id=report.patient_id,
        accession_no=report.accession_no,
        report_type=report.type,
        source_kind=report.source_kind.value,
        observed_at=report.observed_at,
        ref_snapshot_at=report.ref_snapshot_at,
        items=items,
        chunks=chunks,
        warnings=warnings,
        is_unparsed=is_unparsed,
    )


# ---------------------------------------------------------------------------
# Sorting + gap detection
# ---------------------------------------------------------------------------


def sort_reports_for_timeline(reports: Iterable[Report]) -> List[Report]:
    """Return reports sorted chronologically; ties broken deterministically."""
    return sorted(
        reports,
        key=lambda r: (
            r.observed_at,
            r.accession_no or "",
            r.source_kind.value,
        ),
    )


def detect_timeline_gaps(
    anchors: List[TimelineAnchor],
    *,
    threshold_days: int = DEFAULT_TIME_BREAK_THRESHOLD_DAYS,
) -> List[TimelineGap]:
    """Insert gap sentinels between anchors whose times are far apart."""
    gaps: List[TimelineGap] = []
    for prev, curr in zip(anchors, anchors[1:]):
        delta = curr.observed_at - prev.observed_at
        delta_days = delta.days
        if delta_days >= threshold_days:
            gaps.append(
                TimelineGap(
                    from_observed_at=prev.observed_at,
                    to_observed_at=curr.observed_at,
                    delta_days=delta_days,
                    label=f"[time_break: {delta_days} days between reports]",
                )
            )
    return gaps


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def render_timeline_markdown(
    anchors: List[TimelineAnchor],
    gaps: List[TimelineGap],
    *,
    patient_id: str,
) -> str:
    """Render the timeline to a Markdown string.

    The output is deliberately simple — pure Markdown, no HTML, no
    escape sequences — so it survives ``copy-paste`` into an LLM chat,
    a Markdown editor, or a printed audit packet.
    """
    lines: List[str] = []
    lines.append(f"# Patient Timeline — {patient_id}")
    lines.append("")
    lines.append(f"Report anchors: {len(anchors)}; time breaks: {len(gaps)}.")
    lines.append("")

    if not anchors:
        lines.append("_(no reports)_")
        return "\n".join(lines)

    gap_iter = iter(gaps)

    for idx, anchor in enumerate(anchors, start=1):
        # gap before this anchor?
        gap = next(gap_iter, None)
        if gap is not None:
            lines.append("")
            lines.append(f"> **{gap.label}**")
            lines.append("")

        lines.append(f"## Anchor {idx} — {anchor.short_label}")
        if anchor.accession_no:
            lines.append(f"- accession_no: `{anchor.accession_no}`")
        lines.append(f"- patient_id: `{anchor.patient_id}`")
        lines.append(
            f"- ref_snapshot_at: `{anchor.ref_snapshot_at.strftime('%Y-%m-%dT%H:%MZ')}`"
        )
        if anchor.is_unparsed:
            lines.append("- _unparsed payload preserved verbatim below_")

        if anchor.items:
            lines.append("")
            lines.append("### Items")
            lines.append("")
            lines.append("| name | value | ref range | flag |")
            lines.append("|------|-------|-----------|------|")
            for it in anchor.items:
                lines.append(
                    f"| {it.name} | {it.value_repr} | {it.ref_range} | {it.abnormal_flag} |"
                )

        for chunk in anchor.chunks:
            lines.append("")
            lines.append(f"### {chunk.section} (`{chunk.chunk_id}`)")
            lines.append("")
            for line in chunk.text.splitlines() or [""]:
                lines.append(line if line else "")

        if anchor.warnings:
            lines.append("")
            lines.append("### Warnings")
            for w in anchor.warnings:
                lines.append(f"- {w}")

    return "\n".join(lines) + "\n"


__all__ = [
    "DEFAULT_TIME_BREAK_THRESHOLD_DAYS",
    "TimelineAnchor",
    "TimelineChunk",
    "TimelineConfig",
    "TimelineGap",
    "TimelineItem",
    "detect_timeline_gaps",
    "render_timeline_markdown",
    "report_to_anchor",
    "sort_reports_for_timeline",
]
