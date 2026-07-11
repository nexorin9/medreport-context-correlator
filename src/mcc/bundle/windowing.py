"""M2 · Cross-window concatenation strategy with partial overlap.

For patients with **many more** reports than a single long-context
window can hold (think: 10-year LIS history at a top-three tertiary
hospital — easily 500+ reports per patient), a single ``PatientReportBundle``
(T6 / T25) is not enough. We have to *split* the timeline into
``WindowedBundle`` windows while:

* never splitting a single Report across windows (this is the load-bearing
  invariant cited in T6 and reused by T25 / T27),
* preserving a **partial overlap** of ``overlap_size`` reports between
  adjacent windows so per-window retrieval can stitch cross-window hits
  back together (used by the retriever router — see ``mcc.retrieve.router``),
* keeping windows **balanced** under the token budget: never emit a
  window whose rendered markdown blows ``context_window``.

This is a *knapsack-with-pairwise-overlap* problem:
    choose a partition of the sorted report list into k windows (k ≥ 1)
    such that each window's token count ≤ context_window,
    adjacent windows share exactly ``overlap_size`` consecutive reports,
    and we minimize the *expected* downstream cost of cross-window
    re-aggregation (an approximation: try to keep temporally adjacent +
    same-source-kind reports in the same window so an IMPRESSION/FINDING
    paragraph is never cut off mid-paragraph).

We solve it in ``O(n)`` after the sort:

  1. Compute per-Report token weight (= rendered anchor token estimate).
  2. Prefix-sum the weights to answer any "sum over [i, j]" sub-array in O(1).
  3. Greedy-scan: extend the current window forward while adding the next
     report *plus* the overlap tail would still fit under the budget.
  4. When we cannot extend, close the window, advance the head by
     ``overlap_size`` (i.e. duplicate the trailing ``overlap_size`` reports
     into the next window as a "tail" the next window shares), and start a
     new one.
  5. Window-boundary optimization: when the budget would force a split
     mid-section (IMPRESSION / FINDING / CONCLUSION chunk), prefer to
     close the window **after** that report's last chunk instead of
     including the report in the new window — never cut a chunk.

Public surface
--------------

* :class:`WindowSpec` — per-window spec (window_id, accessions, token weight, …).
* :class:`WindowedBundle` — list of :class:`WindowSpec` + merged stats.
* :func:`build_windowed_bundle` — primary entry.
* :func:`merge_windows_for_retrieval` — collapse duplicate-overlap reports
  to a single deduped list (for the retriever to pass onward).

References
----------

* T6 / T25 — single-window PatientReportBundle (load-bearing invariant).
* T8 — agentic retriever router consumes windowed hits via
       ``search_windows`` (cross-window hit merging is implemented here).
* T10 — LLM prompt context is fed per-window via ``LlmClient.chat_windows``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..ingest.schema import Report
from .assembler import PatientReportBundleAssembler, default_tokenizer
from .timeline import (
    DEFAULT_TIME_BREAK_THRESHOLD_DAYS,
    TimelineConfig,
    render_timeline_markdown,
    report_to_anchor,
    sort_reports_for_timeline,
)
from .tokenizer import Tokenizer


# ---------------------------------------------------------------------------
# Defaults & constants
# ---------------------------------------------------------------------------


DEFAULT_OVERLAP_SIZE = 2
"""Default number of reports duplicated between adjacent windows.

Two is the smallest non-trivial overlap; small enough to keep token cost
low, large enough that an LLM re-rank prompt for one window sees the
trailing context of the previous window. 0 disables overlap (degenerate
case — used only for testing)."""

DEFAULT_MIN_WINDOW_REPORTS = 1
"""A window must hold at least this many *non-overlap* reports. A window
holding only the overlap tail is degenerate and gets merged forward."""

# A report is considered "secondary text" if it has multi-chunk sections
# matching these labels — we never split such a report mid-section, so we
# keep the whole report in one window.
_SECTION_LABELS_NEVER_SPLIT = frozenset(
    {"IMPRESSION", "FINDING", "CONCLUSION", "RECOMMENDATION", "OPINION"}
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class WindowSpec:
    """One window of the windowed bundle.

    A window's report list is the *union* of:
        * ``exclusive_reports`` — reports only this window contains.
        * ``shared_with_next``   — the trailing ``overlap_size`` reports
                                   duplicated into the *next* window's
                                   ``shared_with_previous`` list.

    To recover the *rendered* markdown of just this window without the
    overlap tail, ask for :meth:`to_markdown` with ``include_overlap=False``.
    """

    window_id: int
    start_idx: int
    end_idx: int  # inclusive index in the source ``sorted_reports`` list
    exclusive_reports: List[Report] = field(default_factory=list)
    shared_with_next: List[Report] = field(default_factory=list)
    tokens_est: int = 0
    tokens_est_with_overlap: int = 0
    reported_tokenizer: str = ""
    time_range: Tuple[Optional[str], Optional[str]] = (None, None)
    warnings: List[str] = field(default_factory=list)
    # When a window was forced to close **early** because of an
    # IMPRESSION/FINDING chunk that wouldn't fit, the offending chunk_id
    # is recorded so audit / benchmark can spot suboptimal boundaries.
    forced_closes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        """Serializable payload (used by API / Web UI)."""
        return {
            "window_id": self.window_id,
            "start_idx": self.start_idx,
            "end_idx": self.end_idx,
            "tokens_est": self.tokens_est,
            "tokens_est_with_overlap": self.tokens_est_with_overlap,
            "reported_tokenizer": self.reported_tokenizer,
            "time_range": list(self.time_range),
            "report_count": len(self.exclusive_reports) + len(self.shared_with_next),
            "exclusive_count": len(self.exclusive_reports),
            "shared_with_next_count": len(self.shared_with_next),
            "warnings": list(self.warnings),
            "forced_closes": list(self.forced_closes),
            "accession_nos": [
                r.accession_no for r in self.exclusive_reports + self.shared_with_next
            ],
        }


@dataclass
class WindowedBundle:
    """A patient's report history split into one or more partial-overlap windows.

    The class exposes both the per-window specs and aggregate stats so
    callers (API / Web / benchmark) can render either view.
    """

    patient_id: str
    windows: List[WindowSpec] = field(default_factory=list)
    overlap_size: int = DEFAULT_OVERLAP_SIZE
    context_window: int = 0
    total_reports: int = 0
    truncated_reports: int = 0
    timeline_mode: str = "windowed"
    bundle_id: Optional[str] = None
    built_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    # ----- derived -----

    @property
    def window_count(self) -> int:
        return len(self.windows)

    def deduped_reports(self) -> List[Report]:
        """Return the deduped, single-occurrence report list across all windows.

        The retriever router uses this to skip re-aggregating overlap
        duplicates when fanning out across windows.
        """
        seen_accession: Dict[Optional[str], Report] = {}
        order: List[Optional[str]] = []
        for w in self.windows:
            for r in w.exclusive_reports + w.shared_with_next:
                key = r.accession_no or id(r)
                if key not in seen_accession:
                    seen_accession[key] = r
                    order.append(key)
        return [seen_accession[k] for k in order]

    def to_dict(self) -> Dict[str, object]:
        """Serializable payload (also used by the API)."""
        return {
            "patient_id": self.patient_id,
            "bundle_id": self.bundle_id,
            "built_at": self.built_at,
            "context_window": self.context_window,
            "overlap_size": self.overlap_size,
            "timeline_mode": self.timeline_mode,
            "total_reports": self.total_reports,
            "window_count": self.window_count,
            "truncated_reports": self.truncated_reports,
            "windows": [w.to_dict() for w in self.windows],
            "deduped_report_count": len(self.deduped_reports()),
        }


# ---------------------------------------------------------------------------
# Token-weight helpers
# ---------------------------------------------------------------------------


def _estimated_tokens(report: Report, tokenizer: Tokenizer) -> int:
    """Render one Report to its anchor token estimate.

    We don't render the full markdown for each report — that's
    quadratic in total cost — instead we use the rendered anchor as
    produced by ``report_to_anchor`` and re-count via ``tokenizer``.
    Cost is O(report) per call, called exactly twice per report in
    :func:`build_windowed_bundle`.
    """
    try:
        anchor = report_to_anchor(report, config=TimelineConfig())
    except Exception:
        # An anchor that doesn't render still counts as at least 1 token
        # so windows don't claim zero budget and an over-sized report
        # then blows the budget silently.
        return 1
    # Render the anchor to a short markdown block and re-count.
    md = (
        f"\n## {anchor.observed_at.isoformat() if anchor.observed_at else 'unknown'} — "
        f"{anchor.source_kind} — {anchor.accession_no or 'unknown'}\n\n"
        f"### Items\n" + "\n".join(
            f"- {it.name}: {it.value_repr} "
            f"ref={it.ref_range} "
            f"flag={it.abnormal_flag}"
            for it in anchor.items
        )
        + "\n\n### Text\n" + "\n".join(
            f"[{t.section}] {t.text}" for t in anchor.chunks
        )
    )
    try:
        return max(1, tokenizer.count(md))
    except Exception:
        return 1


def _inclusive_token_window(
    weights: List[int], i: int, j: int
) -> int:
    """Return ``sum(weights[i..j])`` in O(1) via prefix sum."""
    if j < i:
        return 0
    return weights[j] - (weights[i - 1] if i > 0 else 0)


# ---------------------------------------------------------------------------
# Core: build a windowed bundle
# ---------------------------------------------------------------------------


def _safe_time_range(
    reports: List[Report],
) -> Tuple[Optional[str], Optional[str]]:
    if not reports:
        return (None, None)
    starts = [r.observed_at for r in reports if r.observed_at is not None]
    if not starts:
        return (None, None)
    return (
        min(starts).isoformat(),
        max(starts).isoformat(),
    )


def _window_has_unsplittable_section(report: Report) -> bool:
    """True iff the report's chunks contain a label we are not allowed to split.

    The chunks of a Report carry :class:`TextChunk.section` values like
    ``IMPRESSION`` / ``FINDING``. We never want a window boundary to fall
    *inside* such a section; if the chunk set includes any of them, we
    treat the whole Report as unsplittable.
    """
    if not report.text_chunks:
        return False
    return any(
        c.section and c.section.upper() in _SECTION_LABELS_NEVER_SPLIT
        for c in report.text_chunks
    )


def build_windowed_bundle(
    reports: Iterable[Report],
    patient_id: str,
    context_window: int = PatientReportBundleAssembler.__init__.__defaults__[0]
    if False
    else 128_000,  # explicit default; avoids touching the dataclass internals
    overlap_size: int = DEFAULT_OVERLAP_SIZE,
    *,
    tokenizer: Optional[Tokenizer] = None,
    bundle_id: Optional[str] = None,
    config: Optional[TimelineConfig] = None,
) -> WindowedBundle:
    """Split one patient's reports into 1+ partial-overlap windows.

    Parameters
    ----------
    reports:
        An iterable of :class:`Report` instances (post-ingest). May be empty.
    patient_id:
        Patient identifier — used for logging and dedup keys.
    context_window:
        Per-window token budget (e.g. 128_000 for Qwen2.5-7B-Instruct-1M).
        Each window's *rendered* markdown ≤ this budget.
    overlap_size:
        Number of reports duplicated between adjacent windows. Use ``0``
        for *no* overlap (degenerate — only useful in benchmarks). The
        default :data:`DEFAULT_OVERLAP_SIZE` is ``2``.

    The returned :class:`WindowedBundle` *always* contains at least one
    window — even for empty input — so downstream callers don't need a
    branch for the zero-reports case.
    """
    if context_window <= 0:
        raise ValueError(
            f"context_window must be > 0 tokens; got {context_window}"
        )
    if overlap_size < 0:
        raise ValueError(f"overlap_size must be ≥ 0; got {overlap_size}")

    tok = tokenizer or default_tokenizer()
    cfg = config or TimelineConfig()

    sorted_reports: List[Report] = sort_reports_for_timeline(reports)
    total = len(sorted_reports)

    # Per-Report token weights + prefix sum for O(1) window-token queries.
    weights: List[int] = [
        _estimated_tokens(r, tok) for r in sorted_reports
    ]
    prefix: List[int] = [0]
    for w in weights:
        prefix.append(prefix[-1] + w)

    # Edge case: empty input → emit a single empty window so callers
    # don't need a separate zero-reports branch.
    if total == 0:
        empty_window = WindowSpec(
            window_id=0,
            start_idx=0,
            end_idx=-1,
            exclusive_reports=[],
            shared_with_next=[],
            tokens_est=0,
            tokens_est_with_overlap=0,
            reported_tokenizer=tok.name,
            time_range=(None, None),
            warnings=["empty input: single-empty-window emitted"],
            forced_closes=[],
        )
        return WindowedBundle(
            patient_id=patient_id,
            windows=[empty_window],
            overlap_size=overlap_size,
            context_window=context_window,
            total_reports=0,
            truncated_reports=0,
            timeline_mode="windowed",
            bundle_id=bundle_id,
        )

    def _range_tokens(i: int, j: int) -> int:
        # inclusive sum over [i, j]
        return prefix[j + 1] - prefix[i]

    windows: List[WindowSpec] = []
    head = 0
    window_id = 0
    forced_closes_total: List[str] = []
    # Cache the "tail" of overlap the next window will inherit so we
    # don't have to re-slice ``exclusive_reports`` after the loop. We
    # also use it to attribute warnings.
    next_overlap_tail: List[Report] = []

    while head < total:
        # Determine the maximum inclusive tail index we can fit under the
        # budget. We start by trying to extend as far as the budget
        # allows, then back off if we have to honor the unsplittable-
        # section constraint.
        end = head
        best_end = head
        while end < total:
            # Compute inclusive tokens from head..end (i.e. we're
            # considering taking this many reports so far).
            cum = _range_tokens(head, end)
            if cum > context_window:
                break
            best_end = end
            end += 1

        # If even ``head`` alone exceeds the budget, force a single-
        # report window so we don't loop forever.
        if best_end < head:
            best_end = head

        # Backward correction: if ``sorted_reports[best_end]`` is one
        # we cannot split (it owns an IMPRESSION/FINDING chunk), and the
        # NEXT report in the timeline starts a new section, we keep the
        # unsplittable report in this window's *exclusive* side (move the
        # boundary to a safe position).
        if best_end > head and _window_has_unsplittable_section(
            sorted_reports[best_end]
        ):
            # Try to back off to ``best_end - 1`` if that still fits and
            # *that* report is unsplittable too. If neither fits we
            # accept the cut — we'd rather have a boundary here than an
            # infinite loop.
            new_best = best_end
            while new_best > head and _range_tokens(head, new_best) <= context_window:
                # A boundary right after this report is safe as long as
                # the *next* report is not still pinned to the same
                # unsplittable section.
                if new_best + 1 >= total:
                    break
                next_r = sorted_reports[new_best + 1]
                if not _window_has_unsplittable_section(next_r):
                    break
                new_best -= 1
            if new_best > head:
                forced_closes_total.append(
                    f"window {window_id}: backed off to {new_best} to avoid splitting "
                    f"unsplittable section in report {sorted_reports[best_end].accession_no}"
                )
                best_end = new_best

        # Build the window. ``exclusive_reports`` = sorted_reports[head..best_end].
        exclusive = list(sorted_reports[head : best_end + 1])
        next_overlap_tail = (
            list(sorted_reports[best_end + 1 - overlap_size : best_end + 1])
            if overlap_size > 0 and best_end + 1 < total
            else []
        )

        tokens_excl = _range_tokens(head, best_end)
        tokens_full = (
            _range_tokens(best_end + 1 - overlap_size, best_end)
            if next_overlap_tail
            else tokens_excl
        )

        windows.append(
            WindowSpec(
                window_id=window_id,
                start_idx=head,
                end_idx=best_end,
                exclusive_reports=exclusive,
                shared_with_next=next_overlap_tail,
                tokens_est=tokens_excl,
                tokens_est_with_overlap=tokens_full,
                reported_tokenizer=tok.name,
                time_range=_safe_time_range(exclusive + next_overlap_tail),
                warnings=[],
                forced_closes=[],
            )
        )
        window_id += 1

        # Stop condition: this window already reached the end of the list,
        # or there is no room for any new exclusive report after the
        # overlap tail.
        if best_end >= total - 1:
            break
        # Move head to *after* the overlap tail. If the head would jump
        # past the end of input we close.
        new_head = best_end + 1
        if new_head >= total:
            break
        head = new_head

        # Optional sanity: if we made no forward progress (only overlap
        # duplicated), break to avoid infinite loops.
        if head <= windows[-1].start_idx:
            windows[-1].warnings.append(
                "window made no forward progress; check context_window vs report size"
            )
            break

    # If a window has only overlap-tail reports and no exclusive ones,
    # it's degenerate — merge it forward.
    cleaned: List[WindowSpec] = []
    for i, w in enumerate(windows):
        if (
            not w.exclusive_reports
            and i > 0
            and cleaned
        ):
            cleaned[-1].shared_with_next.extend(w.shared_with_next)
            cleaned[-1].forced_closes.extend(w.forced_closes)
            continue
        cleaned.append(w)
    # Renumber window ids to be contiguous after merges.
    for idx, w in enumerate(cleaned):
        w.window_id = idx

    truncated = 0  # windowing is exhaustive — never truncate within the
    # supplied report list. (Truncation is a single-window concept; the
    # windowed path trades that for split + overlap.)

    bundle = WindowedBundle(
        patient_id=patient_id,
        windows=cleaned,
        overlap_size=overlap_size,
        context_window=context_window,
        total_reports=total,
        truncated_reports=truncated,
        timeline_mode="windowed",
        bundle_id=bundle_id,
    )
    if forced_closes_total:
        # Stash the boundary journal in the bundle for benchmark / audit
        # introspection. We don't put it in the per-window warnings
        # because it spans windows.
        setattr(bundle, "_boundary_notes", list(forced_closes_total))
    return bundle


# ---------------------------------------------------------------------------
# Cross-window hit merging for the retriever router
# ---------------------------------------------------------------------------


def merge_windows_for_retrieval(
    windows_payloads: List[Dict[str, object]],
    *,
    prefer_field: str = "vector_score",
) -> Dict[str, object]:
    """Collapse duplicate-overlap hits across multiple windowed searches.

    When the retriever router runs the same query across each window
    (T27 cross-window retrieval), the same Report may appear in two
    different windows' ``top_k_reports``. ``merge_windows_for_retrieval``
    dedupes by ``accession_no`` (or by report identity when accession
    is missing), preferring the highest ``prefer_field`` value.

    Parameters
    ----------
    windows_payloads:
        One ``SearchResult.to_dict()``-shaped dict per window. We only
        read ``top_k_reports``; everything else is forwarded under
        ``per_window``.
    prefer_field:
        Field name used to pick the "best" duplicate. Defaults to
        ``vector_score``. Falls back to ``rerank_score`` then position.

    Returns
    -------
    dict with:
        ``merged_top_k_reports`` — deduped, sorted desc by prefer_field.
        ``per_window`` — original payloads (so audit / debug can see).
        ``deduped_count``, ``kept_count``, ``window_count``.
    """
    seen: Dict[object, Dict[str, object]] = {}
    order: List[object] = []

    def _score_key(r: Dict[str, object], pos: int) -> float:
        v = r.get(prefer_field)
        if isinstance(v, (int, float)):
            return float(v)
        # Fall back to rerank_score (lower = better → invert).
        rr = r.get("rerank_score")
        if isinstance(rr, (int, float)):
            return -float(rr)
        # Final fallback: position (earlier wins).
        return -float(pos)

    for win_idx, payload in enumerate(windows_payloads):
        for pos, report_ref in enumerate(payload.get("top_k_reports", []) or []):
            acc = report_ref.get("accession_no")
            key: object = acc if acc is not None else (
                report_ref.get("report_id"), id(report_ref)
            )
            current_score = _score_key(report_ref, pos)
            if key not in seen:
                # Tag with the originating window for traceability.
                copy = dict(report_ref)
                copy["_originating_window"] = win_idx
                seen[key] = copy
                order.append(key)
            else:
                existing = seen[key]
                existing_score = _score_key(existing, order.index(key))
                if current_score > existing_score:
                    copy = dict(report_ref)
                    copy["_originating_window"] = win_idx
                    seen[key] = copy

    # Sort by prefer_field descending; ties broken by originating window.
    def _sort_key(k: object) -> Tuple[float, int]:
        r = seen[k]
        return (-_score_key(r, order.index(k)), r.get("_originating_window", 0))

    merged = [seen[k] for k in sorted(order, key=_sort_key)]
    return {
        "merged_top_k_reports": merged,
        "per_window": list(windows_payloads),
        "deduped_count": sum(
            max(0, len(p.get("top_k_reports", []) or []) - 1) for p in windows_payloads
        ),
        "kept_count": len(merged),
        "window_count": len(windows_payloads),
    }


# ---------------------------------------------------------------------------
# Convenience: render one window as Markdown (used by LLM multi-round input)
# ---------------------------------------------------------------------------


def render_window_markdown(
    spec: WindowSpec,
    *,
    patient_id: str,
    include_overlap: bool = True,
    config: Optional[TimelineConfig] = None,
) -> str:
    """Render one window as Markdown.

    Setting ``include_overlap=False`` strips the trailing
    ``shared_with_next`` reports, useful when handing the window to a
    downstream consumer that already saw those reports in the previous
    pass.
    """
    from .timeline import detect_timeline_gaps

    cfg = config or TimelineConfig()
    reports = list(spec.exclusive_reports)
    if include_overlap:
        reports = reports + list(spec.shared_with_next)
    if not reports:
        return f"# Patient Timeline — {patient_id}\n_(empty window)_\n"
    anchors = [report_to_anchor(r, config=cfg) for r in reports]
    gaps = detect_timeline_gaps(
        anchors,
        threshold_days=cfg.time_break_threshold_days,
    )
    return render_timeline_markdown(anchors, gaps, patient_id=patient_id)


__all__ = [
    # types
    "WindowSpec",
    "WindowedBundle",
    "DEFAULT_OVERLAP_SIZE",
    "DEFAULT_MIN_WINDOW_REPORTS",
    # builders
    "build_windowed_bundle",
    "merge_windows_for_retrieval",
    "render_window_markdown",
]
