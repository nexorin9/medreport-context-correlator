"""MCC M2 · PatientReportBundle assembly (T6).

Public surface:

* :class:`PatientReportBundleAssembler` — primary class.
* :func:`bundle_for_patient` — high-level entry backed by a user-supplied
  ``ReportLookup`` callable.
* :class:`PatientReportBundle` / :class:`BundleStats` / :class:`TruncatedReportInfo`
  — output data classes.

This module contains *no* I/O; CLI/API surfaces (T6's ``bundle`` Typer
command and ``/bundle/{patient_id}`` FastAPI route) call into
``PatientReportBundleAssembler`` after sourcing reports.
"""

from __future__ import annotations

from .assembler import (
    DEFAULT_CONTEXT_WINDOW,
    LONG_CONTEXT_THRESHOLD,
    BundleStats,
    PatientReportBundle,
    PatientReportBundleAssembler,
    ReportLookup,
    TruncatedReportInfo,
    bundle_for_patient,
    bundle_to_json,
)
from .timeline import (
    DEFAULT_TIME_BREAK_THRESHOLD_DAYS,
    TimelineAnchor,
    TimelineChunk,
    TimelineConfig,
    TimelineGap,
    TimelineItem,
    render_timeline_markdown,
    report_to_anchor,
    sort_reports_for_timeline,
)
from .tokenizer import (
    CharCountTokenizer,
    TiktokenCl100kTokenizer,
    Tokenizer,
    WhitespaceTokenizer,
    default_tokenizer,
)
from .windowing import (
    DEFAULT_OVERLAP_SIZE,
    WindowSpec,
    WindowedBundle,
    build_windowed_bundle,
    merge_windows_for_retrieval,
    render_window_markdown,
)

__all__ = [
    # assembler
    "DEFAULT_CONTEXT_WINDOW",
    "LONG_CONTEXT_THRESHOLD",
    "BundleStats",
    "PatientReportBundle",
    "PatientReportBundleAssembler",
    "ReportLookup",
    "TruncatedReportInfo",
    "bundle_for_patient",
    "bundle_to_json",
    # timeline
    "DEFAULT_TIME_BREAK_THRESHOLD_DAYS",
    "TimelineAnchor",
    "TimelineChunk",
    "TimelineConfig",
    "TimelineGap",
    "TimelineItem",
    "render_timeline_markdown",
    "report_to_anchor",
    "sort_reports_for_timeline",
    # tokenizer
    "CharCountTokenizer",
    "TiktokenCl100kTokenizer",
    "Tokenizer",
    "WhitespaceTokenizer",
    "default_tokenizer",
    # windowing (T27)
    "DEFAULT_OVERLAP_SIZE",
    "WindowSpec",
    "WindowedBundle",
    "build_windowed_bundle",
    "merge_windows_for_retrieval",
    "render_window_markdown",
]
