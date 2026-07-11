"""DiffPipeline — orchestration layer that joins the rule channel (T9) and the LLM channel (T10).

The pipeline is the **only** place where the rule-based DiffPointDetector
output and the LLM-generated summary come together. It is intentionally
simple:

1. Compute :class:`~mcc.diff.diff_point_detector.detect` diff points for
   every adjacent pair of reports (delegated to the rule channel — no
   behaviour change vs. :func:`mcc.diff.diff_engine.detect_all`).
2. Hand the diff points + reports + query to
   :class:`~mcc.llm.summarizer.LlmSummarizer`. The summarizer either
   returns a :class:`~mcc.llm.summarizer.SummarizerResult` or, on any
   failure (timeout, JSON parse error, hallucinated chunk_id), a
   :class:`~mcc.llm.summarizer.DegradedSummary`.
3. Wrap the result in a typed :class:`PipelineResult` so the API layer
   (T12) can render the response without re-shaping.

Why a separate pipeline (vs. calling summarizer directly from the API)
---------------------------------------------------------------------

* The pipeline owns the *contract* between rule and LLM — it normalizes
  both branches into the same shape so the SPA never has to know which
  one fired.
* It enforces ``degraded=true`` semantics, attaches it to the audit
  payload, and computes a deterministic ``keyword_summary`` fallback so
  rule-only mode is still useful.
* It captures a small ``PipelineStats`` (latency, call counts) so the
  benchmark runner (T28) and the ``/metrics`` endpoint can record
  per-stage timing without poking the client directly.

Public surface
--------------

* :class:`PipelineResult` — typed outcome with rule / LLM fields.
* :class:`DiffPipeline` — orchestrator.
* :func:`keyword_summary` — pure helper that produces a short
  bullet-style summary from a list of diff points so the degraded path
  has something useful to show.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field

from mcc.diff.change_point_detector import ChangePointDetector
from mcc.diff.diff_engine import detect_all
from mcc.diff.diff_point_detector import detect
from mcc.diff.diff_point_detector import DiffPointDetector
from mcc.diff.models import (
    ChangePoint,
    DiffPoint,
    MultiItemAnomaly,
    RefRangeDrift,
)
from mcc.diff.multi_item_anomaly import (
    MultiItemAnomalyConfig,
    MultiItemAnomalyDetector,
    detect_multi_item_anomalies,
)
from mcc.diff.ref_range_drift import (
    DEFAULT_DRIFT_POLICY,
    DriftPolicy,
    RefRangeDriftDetector,
)
from mcc.ingest.schema import Report
from mcc.llm.summarizer import (
    DegradedSummary,
    HighLevelFinding,
    LlmSummarizer,
    SummarizerResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


class PipelineResult(BaseModel):
    """Unified pipeline output (rule + LLM, possibly degraded).

    The LLM branch is always represented as a :class:`SummarizerResult`
    so the API layer can serialize a single shape regardless of whether
    the LLM actually ran. ``degraded=True`` flips the SPA banner from
    "AI summary" to "rule-only summary".

    ``multi_item_anomalies`` (T20) is the high-level cluster-level context
    fed to the LLM channel; the API exposes it as a separate top-level
    list so the SPA can render a "synchronous trends" panel without
    re-deriving clusters from raw diff points.
    """

    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(..., min_length=1)
    query: str = Field(default="", max_length=2000)
    diff_points: List[DiffPoint] = Field(default_factory=list)
    change_points: List[ChangePoint] = Field(
        default_factory=list,
        description=(
            "Single-item statistical turning points emitted by T21. These "
            "augment DiffPoint evidence and are exposed to the API/LLM context."
        ),
    )
    multi_item_anomalies: List[MultiItemAnomaly] = Field(
        default_factory=list,
        description="High-level cross-item sync clusters emitted by T20.",
    )
    ref_range_drifts: List[RefRangeDrift] = Field(
        default_factory=list,
        description=(
            "Reference range drifts emitted by T24. Each record signals that "
            "the same lab item changed its reference window (low/high/unit) "
            "between two reports — the LLM channel + SPA must use the per-"
            "report self-ref (never the current dictionary) when judging "
            "abnormality."
        ),
    )
    llm_summary: SummarizerResult = Field(...)
    degraded: bool = Field(...)
    degraded_reason: Optional[str] = Field(default=None)
    keyword_summary: str = Field(default="")
    notes: List[str] = Field(default_factory=list)

    rule_latency_ms: int = Field(default=0, ge=0)
    llm_latency_ms: int = Field(default=0, ge=0)
    total_latency_ms: int = Field(default=0, ge=0)


# ---------------------------------------------------------------------------
# Pure helpers (no I/O — usable from tests and from degraded mode)
# ---------------------------------------------------------------------------


def keyword_summary(diff_points: Sequence[DiffPoint], max_lines: int = 12) -> str:
    """Render a deterministic, human-readable summary from diff points.

    Used as the "rule-only" fallback when the LLM channel is unavailable.
    The function is a pure formatter so it stays testable without an LLM.
    """
    if not diff_points:
        return "（无差异点）"

    lines: List[str] = []
    for dp in diff_points[:max_lines]:
        prev = _render_value(dp.prev_value, dp.prev_value_text, dp.prev_unit)
        curr = _render_value(dp.curr_value, dp.curr_value_text, dp.curr_unit)
        delta = ""
        if dp.delta is not None:
            delta = f"（Δ={dp.delta:+.3f}）"
        flag_marker = "⚠" if dp.is_abnormal_now else "·"
        lines.append(
            f"{flag_marker} {dp.item_name}: {prev} → {curr}{delta}"
        )
    extra = ""
    if len(diff_points) > max_lines:
        extra = f"\n…另有 {len(diff_points) - max_lines} 条差异点未列出。"
    return "\n".join(lines) + extra


def _render_value(value, value_text, unit) -> str:
    if value is not None:
        rendered = f"{value:.3f}".rstrip("0").rstrip(".")
        if unit:
            rendered = f"{rendered} {unit}"
        return rendered
    if value_text:
        return value_text
    return "—"


def _diff_point_fingerprint(dp: DiffPoint) -> str:
    """Stable DiffPoint id used to cross-link T21 ChangePoints.

    This mirrors the fingerprint documented by ``MultiItemAnomaly`` and the
    ChangePoint detector: ``dp:<item>:<prev_report_id>:<curr_report_id>``.
    """
    ev = dp.evidence
    return f"dp:{dp.item_name}:{ev.prev_report_id or '_'}:{ev.curr_report_id or '_'}"


def _detect_report_change_points(
    reports: Sequence[Report],
    diff_points: Sequence[DiffPoint],
    detector: ChangePointDetector,
) -> List[ChangePoint]:
    """Detect single-item statistical turning points from Report.items.

    The detector consumes the raw report series (not LLM output) so it remains
    a deterministic weak-intelligence channel. Each emitted ChangePoint carries
    the accession_no of the post-shift report and supporting DiffPoint ids when
    a rule-channel DiffPoint has the same ``item_name`` and ``curr_observed_at``.
    """
    rows_by_item: dict[str, list[tuple[float, object, str | None, str | None]]] = {}
    for report in sorted(reports, key=lambda r: (r.observed_at, r.accession_no or "")):
        for item in report.items:
            if item.value is None:
                continue
            rows_by_item.setdefault(item.name, []).append(
                (float(item.value), report.observed_at, report.accession_no, item.code)
            )

    records_by_item: dict[str, list[tuple[str, str | None, str | None, object]]] = {}
    for dp in diff_points:
        if dp.curr_observed_at is None:
            continue
        ev = dp.evidence
        records_by_item.setdefault(dp.item_name, []).append(
            (
                _diff_point_fingerprint(dp),
                ev.prev_report_id,
                ev.curr_report_id,
                dp.curr_observed_at,
            )
        )

    change_points: List[ChangePoint] = []
    for item_name, rows in rows_by_item.items():
        if not rows:
            continue
        values = [r[0] for r in rows]
        times = [r[1] for r in rows]
        report_ids = [r[2] for r in rows]
        item_code = next((r[3] for r in rows if r[3]), None)
        change_points.extend(
            detector.detect(
                values=values,
                times=times,
                item_name=item_name,
                item_code=item_code,
                evidence_report_ids=report_ids,
                diff_point_records=records_by_item.get(item_name, []),
            )
        )

    return sorted(change_points, key=lambda cp: (cp.item_name, cp.at_time, cp.change_point_id))


def _attach_change_point_evidence(
    diff_points: Sequence[DiffPoint],
    change_points: Sequence[ChangePoint],
) -> List[DiffPoint]:
    """Copy DiffPoints with ``evidence.change_point_ids`` filled in."""
    ids_by_dp_id: dict[str, list[str]] = {}
    ids_by_item_time: dict[tuple[str, object], list[str]] = {}
    for cp in change_points:
        ids_by_item_time.setdefault((cp.item_name, cp.at_time), []).append(cp.change_point_id)
        for fp in cp.supporting_diff_point_ids:
            ids_by_dp_id.setdefault(fp, []).append(cp.change_point_id)

    out: List[DiffPoint] = []
    for dp in diff_points:
        cp_ids = list(dp.evidence.change_point_ids)
        for candidate in ids_by_dp_id.get(_diff_point_fingerprint(dp), []):
            if candidate not in cp_ids:
                cp_ids.append(candidate)
        if dp.curr_observed_at is not None:
            for candidate in ids_by_item_time.get((dp.item_name, dp.curr_observed_at), []):
                if candidate not in cp_ids:
                    cp_ids.append(candidate)
        if cp_ids == dp.evidence.change_point_ids:
            out.append(dp)
            continue
        evidence = dp.evidence.model_copy(update={"change_point_ids": cp_ids})
        out.append(dp.model_copy(update={"evidence": evidence}))
    return out


# ---------------------------------------------------------------------------
# Pipeline implementation
# ---------------------------------------------------------------------------


@dataclass
class PipelineStats:
    """Lightweight per-call telemetry; not persisted unless explicitly logged."""

    rule_latency_ms: int = 0
    llm_latency_ms: int = 0
    rule_call_count: int = 0
    llm_call_count: int = 0
    degraded: bool = False
    degraded_reason: Optional[str] = None


class DiffPipeline:
    """Orchestrate rule + LLM channels into one :class:`PipelineResult`.

    Construction is cheap; the pipeline holds no per-call state and is
    safe to share across FastAPI workers / threads.
    """

    def __init__(
        self,
        summarizer: Optional[LlmSummarizer] = None,
        *,
        detector: Optional[DiffPointDetector] = None,
        multi_item_detector: Optional[MultiItemAnomalyDetector] = None,
        multi_item_config: Optional[MultiItemAnomalyConfig] = None,
        change_point_detector: Optional[ChangePointDetector] = None,
        drift_detector: Optional[RefRangeDriftDetector] = None,
        drift_policy: Optional[DriftPolicy] = None,
    ) -> None:
        self.summarizer = summarizer or LlmSummarizer()
        self._detector = detector or DiffPointDetector()
        self._change_point_detector = change_point_detector or ChangePointDetector()
        self._multi_item_detector: MultiItemAnomalyDetector = (
            multi_item_detector
            or MultiItemAnomalyDetector(config=multi_item_config)
        )
        self._drift_detector: RefRangeDriftDetector = (
            drift_detector
            or RefRangeDriftDetector(policy=drift_policy or DEFAULT_DRIFT_POLICY)
        )

    # ---- main entry point ------------------------------------------------

    def run(
        self,
        *,
        query: str,
        reports: Iterable[Report],
        patient_id: str,
        time_window: Optional[Any] = None,
        extra_notes: Optional[List[str]] = None,
    ) -> PipelineResult:
        """Run the full diff pipeline for a single patient.

        ``time_window`` is currently informational — the diff channel
        already operates on the entire report list passed in, so any
        pre-filtering should happen at the call site. The parameter is
        accepted (and threaded into the LLM prompt) so the query-parser
        layer (T18) can pass it through without an API change later.
        """
        report_list: List[Report] = list(reports)
        report_list = [r for r in report_list if r.patient_id == patient_id]

        # ---- rule channel ------------------------------------------------
        diff_points: List[DiffPoint] = []
        try:
            engine_result = detect_all(reports=report_list, patient_id=patient_id)
            diff_points = list(engine_result.diff_points)
        except Exception as exc:
            logger.exception("Rule channel failed; continuing without diff points")
            diff_points = []

        # ---- change-point detection (T21) -----------------------------------
        # This is a deterministic statistical channel. It consumes the report
        # value series directly and then annotates DiffPoint.evidence with
        # supporting change_point_ids so the LLM prompt / SPA can surface the
        # '拐点时刻' without asking the model to infer it from raw tables.
        change_points: List[ChangePoint] = []
        try:
            change_points = _detect_report_change_points(
                report_list,
                diff_points,
                self._change_point_detector,
            )
            diff_points = _attach_change_point_evidence(diff_points, change_points)
        except Exception as exc:
            logger.exception("Change-point detector failed; continuing without change points")
            change_points = []

        # ---- multi-item sync anomaly (T20) --------------------------------
        # The MultiItemAnomalyDetector walks the diff-point stream and emits
        # one record per cluster of items that co-varied in the same direction
        # across at least ``min_co_windows`` sliding windows. The output is
        # exposed in PipelineResult so the LLM channel gets a pre-computed
        # high-level context (the model is not asked to discover patterns in
        # raw CSV) and so the SPA / API / audit trail can surface clusters
        # without re-deriving them.
        multi_item_anomalies: List[MultiItemAnomaly] = []
        try:
            multi_item_anomalies = self._multi_item_detector.detect(diff_points)
        except Exception as exc:
            logger.exception("Multi-item sync detector failed; continuing without anomalies")
            multi_item_anomalies = []

        # ---- reference-range drift (T24) --------------------------------
        # The RefRangeDriftDetector walks the raw report list (NOT the diff
        # stream — the diff stream already collapses the per-report ref
        # window into a single curr_ref per DiffPoint) and emits one record
        # per item per adjacent pair whenever the ref window changed. The
        # output is *observational*: we explicitly surface "this lab item's
        # dictionary changed between report A and report B" so the LLM
        # channel + SPA can flag a banner and reviewers can decide. We never
        # retro-apply the new dictionary onto old reports — the rule channel
        # in T9 / diff_point_detector.py already evaluates abnormal_flag
        # against each report's own ``ref_snapshot_at``.
        ref_range_drifts: List[RefRangeDrift] = []
        try:
            ref_range_drifts = self._drift_detector.detect(report_list)
        except Exception as exc:
            logger.exception("Reference-range drift detector failed; continuing without drifts")
            ref_range_drifts = []

        # ---- LLM channel -------------------------------------------------
        notes: List[str] = []
        if extra_notes:
            notes.extend(extra_notes)

        llm_output: Union[SummarizerResult, DegradedSummary]
        try:
            llm_output = self.summarizer.summarize_diff(
                query=query,
                diff_points=diff_points,
                reports=report_list,
                patient_id=patient_id,
                extra_notes=notes,
            )
        except Exception as exc:
            # The summarizer is documented to never raise, but we keep the
            # belt-and-braces catch so a future regression cannot crash
            # the API.
            logger.exception("Summarizer raised unexpectedly")
            llm_output = DegradedSummary(
                warnings=["LLM 通道异常，已切换至规则通道（degraded 模式）。"],
                notes=f"summarizer_unexpected: {exc!r}",
                is_degraded=True,
            )

        if isinstance(llm_output, DegradedSummary):
            degraded = True
            degraded_reason = llm_output.notes or "llm_unavailable"
            llm_summary = llm_output.to_summarizer_result()
            kw = keyword_summary(diff_points)
            summary_text = kw or "（无可用差异点）"
            llm_summary = llm_summary.model_copy(update={
                "summary_text": summary_text,
                "warnings": [
                    *llm_summary.warnings,
                    "degraded=true：当前输出由规则通道 + 关键词摘要生成。",
                ],
            })
        else:
            degraded = False
            degraded_reason = None
            llm_summary = llm_output
            if not llm_summary.summary_text:
                # Defensive: an OK result must still carry *some* text.
                llm_summary = llm_summary.model_copy(update={
                    "summary_text": keyword_summary(diff_points),
                    "warnings": [
                        *llm_summary.warnings,
                        "LLM 返回空 summary_text；已用规则通道摘要回填。",
                    ],
                })

        # ---- totals ------------------------------------------------------
        llm_latency = getattr(llm_summary, "latency_ms", 0) or 0
        rule_latency = 0  # detect_all does not currently measure; reserved.

        result = PipelineResult(
            patient_id=patient_id,
            query=query,
            diff_points=diff_points,
            change_points=change_points,
            multi_item_anomalies=multi_item_anomalies,
            ref_range_drifts=ref_range_drifts,
            llm_summary=llm_summary,
            degraded=degraded,
            degraded_reason=degraded_reason,
            keyword_summary=keyword_summary(diff_points),
            notes=notes,
            rule_latency_ms=rule_latency,
            llm_latency_ms=int(llm_latency),
            total_latency_ms=int(llm_latency + rule_latency),
        )
        return result


__all__ = [
    "DiffPipeline",
    "PipelineResult",
    "PipelineStats",
    "keyword_summary",
]