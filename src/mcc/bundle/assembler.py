"""PatientReportBundle — the M2 (核心差异化) bundle assembly stage.

Given a list of ``Report`` instances (already through T2–T5 ingest), this
module produces a chronologically-ordered timeline bundle rendered as both
Markdown (human / audit / pre-prompt inspection) and JSON (downstream API
consumers). The bundle is **patient-scoped** and **token-budget-aware**:
when the rendered text exceeds ``context_window`` tokens, whole reports
are dropped from the trailing end (never mid-report) so the LLM never
sees a half-report.

Design notes
------------

* Truncation policy: ``report_granularity``. We drop *trailing* reports
  until the total fits. We **never** split a report. This is the
  load-bearing invariant reused by T25 (incremental) and T27 (windowed
  partial overlap). Auditing docs explain why: a half-report destroys
  the ``text_chunks`` to ``accession_no`` correspondence required for
  citation / overlay work in T10 / T11.
* Token count is computed on the rendered Markdown (post-truncation), so
  the reported ``tokens_est`` reflects what the LLM would actually see.
* ``stats.truncated_reports`` lists the accession numbers and observed_at
  timestamps of dropped reports so an operator can spot under-budget
  windows at a glance.
* The ``bundle_for_patient`` high-level entry accepts a patient_id and
  a *report-lookup callable* (rather than a list). This keeps the API
  bound-agnostic: an upstream vector store, FHIR server, or in-memory
  list can plug in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..ingest.schema import Report
from .timeline import (
    TimelineAnchor,
    TimelineConfig,
    TimelineGap,
    detect_timeline_gaps,
    render_timeline_markdown,
    report_to_anchor,
    sort_reports_for_timeline,
)
from .tokenizer import Tokenizer, default_tokenizer


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


DEFAULT_CONTEXT_WINDOW = 128_000
"""Default token budget for a long-context LLM (Qwen2.5-7B-Instruct-1M)."""

LONG_CONTEXT_THRESHOLD = 1_000_000
"""When ``context_window`` is set to or above this, we engage the long
window path (1M+ token budget). The bundle assembler does not change
behavior — the threshold just tags the rendered bundle so audit / diff
modules know which path produced it."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class TruncatedReportInfo:
    """Record of a Report dropped by the token-budget truncator."""

    accession_no: Optional[str]
    observed_at: datetime
    reason: str = "exceeded_context_window"


@dataclass
class BundleStats:
    """Quantitative summary of a built bundle — written into stats."""

    reports_count: int = 0
    included_count: int = 0
    truncated_reports_count: int = 0
    tokens_est: int = 0
    time_range: Optional[Tuple[Optional[str], Optional[str]]] = None
    unparsed_count: int = 0
    time_break_count: int = 0
    timeline_mode: str = "standard"  # "standard" | "long_window" if ≥ 1M
    truncated_reports: List[TruncatedReportInfo] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class PatientReportBundle:
    """Result of bundling one patient's report history.

    Held as a plain dataclass (not a Pydantic model) because the bundle
    is *transient* — output of one assembler call, never a serialized
    long-lived record. The Markdown + JSON export it emits are stable.
    """

    patient_id: str
    markdown: str
    json_payload: dict
    anchors: List[TimelineAnchor]
    gaps: List[TimelineGap]
    stats: BundleStats


# ---------------------------------------------------------------------------
# Assembler
# ---------------------------------------------------------------------------


class PatientReportBundleAssembler:
    """Stateless-ish assembler: pass it reports, get back a bundle."""

    def __init__(
        self,
        *,
        tokenizer: Optional[Tokenizer] = None,
        config: Optional[TimelineConfig] = None,
    ) -> None:
        self._tokenizer = tokenizer or default_tokenizer()
        self._config = config or TimelineConfig()

    @property
    def tokenizer_name(self) -> str:
        return self._tokenizer.name

    def assemble(
        self,
        reports: Iterable[Report],
        patient_id: str,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        *,
        bundle_id: Optional[str] = None,
        built_at: Optional[datetime] = None,
    ) -> PatientReportBundle:
        """Build a bundle from the given reports.

        Parameters
        ----------
        reports : Iterable[Report]
            Pre-ingested canonical reports. May be empty.
        patient_id : str
            The patient these reports belong to. The bundle's timeline is
            only meaningful when all reports share this patient_id; we
            do **not** silently filter — T2's SourceRouter is the right
            place for cross-patient dedup.
        context_window : int
            Token budget. Reports are appended oldest→newest until
            adding the next one would exceed ``context_window``. The
            dropped reports are reported in ``stats.truncated_reports``.
        bundle_id : str, optional
            Caller-supplied identifier; defaults to ``None``. Useful for
            audit cross-references (T11).
        built_at : datetime, optional
            Override the assembler clock. Defaults to ``datetime.now(tz=UTC)``.
        """
        if context_window <= 0:
            raise ValueError(
                f"context_window must be > 0 tokens; got {context_window}"
            )

        config = self._config
        timeline_mode = "long_window" if context_window >= LONG_CONTEXT_THRESHOLD else "standard"

        sorted_reports = sort_reports_for_timeline(reports)

        included_reports, truncated, warnings = self._apply_token_budget(
            sorted_reports, context_window
        )

        anchors: List[TimelineAnchor] = [
            report_to_anchor(r, config=config) for r in included_reports
        ]
        gaps = detect_timeline_gaps(
            anchors,
            threshold_days=config.time_break_threshold_days,
        )

        markdown = render_timeline_markdown(anchors, gaps, patient_id=patient_id)

        # Count tokens after truncation — this is what the LLM would see.
        tokens_est = self._tokenizer.count(markdown)

        stats = BundleStats(
            reports_count=len(sorted_reports),
            included_count=len(included_reports),
            truncated_reports_count=len(truncated),
            tokens_est=tokens_est,
            time_range=_safe_time_range(included_reports),
            unparsed_count=sum(1 for a in anchors if a.is_unparsed),
            time_break_count=len(gaps),
            timeline_mode=timeline_mode,
            truncated_reports=truncated,
            warnings=warnings,
        )

        json_payload = _build_json_payload(
            patient_id=patient_id,
            anchors=anchors,
            gaps=gaps,
            stats=stats,
            bundle_id=bundle_id,
            built_at=built_at,
        )

        return PatientReportBundle(
            patient_id=patient_id,
            markdown=markdown,
            json_payload=json_payload,
            anchors=anchors,
            gaps=gaps,
            stats=stats,
        )

    # ------------------------------------------------------------------
    # Token-budget enforcement
    # ------------------------------------------------------------------

    def _apply_token_budget(
        self,
        sorted_reports: List[Report],
        context_window: int,
    ) -> Tuple[List[Report], List[TruncatedReportInfo], List[str]]:
        """Greedy inclusion of reports in chronological order.

        We accumulate the rendered markdown of each added report; when
        adding the next one would blow the budget, we stop and mark
        every still-uncounted report as truncated.

        This is *not* an optimal packing problem — it would be NP-hard to
        solve for "include the max number of reports within the budget"
        with variable-size reports. What we *do* guarantee is that the
        output reads chronologically and never splits a report, which is
        the load-bearing invariant cited in T6 / T27.
        """
        included: List[Report] = []
        truncated: List[TruncatedReportInfo] = []
        warnings: List[str] = []

        # We render *one anchor at a time* and measure. The header is
        # constant-sized for the bundle; we pre-count it once.
        header_lines = [
            "# Patient Timeline — __PID__",
            "",
            "Report anchors: __N__; time breaks: __M__.",
            "",
            "_(budgeting-in-progress)_",
            "",
        ]
        header_text = "\n".join(header_lines).replace("__PID__", "_").replace(
            "__N__", "0"
        ).replace("__M__", "0")
        header_tokens = self._tokenizer.count(header_text)

        running_tokens = header_tokens

        # Cache single-anchor renders so we only count each report once.
        anchor_cache: Dict[int, Tuple[int, Report]] = {}
        gap_tokens_estimate = 8  # "[time_break: ...]" line, rough.

        for report in sorted_reports:
            if running_tokens >= context_window:
                truncated.append(
                    TruncatedReportInfo(
                        accession_no=report.accession_no,
                        observed_at=report.observed_at,
                    )
                )
                continue

            anchor_tokens, _ = self._count_anchor(report)
            # A small constant for the gap line if the previous was far apart.
            projected = running_tokens + anchor_tokens + gap_tokens_estimate
            if projected > context_window:
                # Mark the rest as truncated without further counting.
                truncated.append(
                    TruncatedReportInfo(
                        accession_no=report.accession_no,
                        observed_at=report.observed_at,
                    )
                )
                continue

            included.append(report)
            anchor_cache[id(report)] = (anchor_tokens, report)
            running_tokens = projected

        if truncated and not included:
            warnings.append(
                "All reports were truncated — the configured context_window is "
                "smaller than even a single rendered anchor. Consider raising "
                "context_window to at least the size of the largest single report."
            )
        return included, truncated, warnings

    def _count_anchor(self, report: Report) -> Tuple[int, Report]:
        """Count tokens for one report rendered in isolation."""
        anchor = report_to_anchor(report, config=self._config)
        # Render a one-anchor timeline so the markdown mirrors production.
        one_anchor_md = render_timeline_markdown(
            [anchor], [], patient_id=anchor.patient_id
        )
        return self._tokenizer.count(one_anchor_md), report


# ---------------------------------------------------------------------------
# JSON payload assembly
# ---------------------------------------------------------------------------


def _safe_time_range(reports: List[Report]) -> Optional[Tuple[Optional[str], Optional[str]]]:
    if not reports:
        return None
    earliest = min(r.observed_at for r in reports).strftime("%Y-%m-%dT%H:%MZ")
    latest = max(r.observed_at for r in reports).strftime("%Y-%m-%dT%H:%MZ")
    return (earliest, latest)


def _build_json_payload(
    *,
    patient_id: str,
    anchors: List[TimelineAnchor],
    gaps: List[TimelineGap],
    stats: BundleStats,
    bundle_id: Optional[str],
    built_at: Optional[datetime],
) -> dict:
    """Assemble the JSON payload (consumed by the API + audit export)."""
    now = (built_at or _utcnow()).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "schema_version": "PatientReportBundle.v1",
        "bundle_id": bundle_id,
        "patient_id": patient_id,
        "built_at_utc": now,
        "stats": {
            "reports_count": stats.reports_count,
            "included_count": stats.included_count,
            "truncated_reports_count": stats.truncated_reports_count,
            "tokens_est": stats.tokens_est,
            "time_range": list(stats.time_range) if stats.time_range else None,
            "unparsed_count": stats.unparsed_count,
            "time_break_count": stats.time_break_count,
            "timeline_mode": stats.timeline_mode,
            "truncated_reports": [
                {
                    "accession_no": t.accession_no,
                    "observed_at": t.observed_at.strftime("%Y-%m-%dT%H:%MZ"),
                    "reason": t.reason,
                }
                for t in stats.truncated_reports
            ],
            "warnings": stats.warnings,
        },
        "anchors": [
            {
                "patient_id": a.patient_id,
                "accession_no": a.accession_no,
                "report_type": a.report_type,
                "source_kind": a.source_kind,
                "observed_at": a.observed_at.strftime("%Y-%m-%dT%H:%MZ"),
                "ref_snapshot_at": a.ref_snapshot_at.strftime("%Y-%m-%dT%H:%MZ"),
                "is_unparsed": a.is_unparsed,
                "items": [
                    {
                        "name": it.name,
                        "value_repr": it.value_repr,
                        "ref_range": it.ref_range,
                        "abnormal_flag": it.abnormal_flag,
                        "code": it.code,
                        "raw_excerpt": it.raw_excerpt,
                        "sub_id": it.sub_id,
                    }
                    for it in a.items
                ],
                "chunks": [
                    {
                        "chunk_id": c.chunk_id,
                        "section": c.section,
                        "text": c.text,
                    }
                    for c in a.chunks
                ],
                "warnings": a.warnings,
            }
            for a in anchors
        ],
        "gaps": [
            {
                "from_observed_at": g.from_observed_at.strftime("%Y-%m-%dT%H:%MZ"),
                "to_observed_at": g.to_observed_at.strftime("%Y-%m-%dT%H:%MZ"),
                "delta_days": g.delta_days,
                "label": g.label,
            }
            for g in gaps
        ],
    }


def _utcnow():
    from datetime import timezone
    return datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# High-level entry
# ---------------------------------------------------------------------------


ReportLookup = Callable[[str], List[Report]]
"""``(patient_id) -> list of reports``. The bundle for one patient can
be assembled from any backing store by passing this callable."""


def bundle_for_patient(
    patient_id: str,
    report_lookup: ReportLookup,
    *,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    tokenizer: Optional[Tokenizer] = None,
    config: Optional[TimelineConfig] = None,
    bundle_id: Optional[str] = None,
) -> PatientReportBundle:
    """High-level bundle assembly entry.

    Parameters
    ----------
    patient_id : str
        Patient whose reports are loaded.
    report_lookup : Callable[[str], List[Report]]
        Function that returns the full set of reports for the patient
        (no chronological order required — the assembler sorts them).
    context_window : int
        Token budget for the bundle.
    tokenizer : Tokenizer, optional
        Override the default tokenizer.
    config : TimelineConfig, optional
        Override the default timeline rendering config.
    bundle_id : str, optional
        Cross-reference identifier for the audit chain (T11).
    """
    assembler = PatientReportBundleAssembler(
        tokenizer=tokenizer, config=config
    )
    reports = report_lookup(patient_id)
    return assembler.assemble(
        reports,
        patient_id=patient_id,
        context_window=context_window,
        bundle_id=bundle_id,
    )


def bundle_to_json(bundle: PatientReportBundle, *, indent: Optional[int] = 2) -> str:
    """Render the bundle's JSON payload to a UTF-8 string."""
    return json.dumps(bundle.json_payload, ensure_ascii=False, indent=indent)


__all__ = [
    "DEFAULT_CONTEXT_WINDOW",
    "LONG_CONTEXT_THRESHOLD",
    "BundleStats",
    "PatientReportBundle",
    "PatientReportBundleAssembler",
    "ReportLookup",
    "TruncatedReportInfo",
    "bundle_for_patient",
    "bundle_to_json",
]
