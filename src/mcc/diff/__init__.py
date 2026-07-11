"""MedReport Context Correlator - M2 diff package (rule channel).

Public surface:

* :class:`~mcc.diff.models.DiffPoint` - atomic comparison record.
* :class:`~mcc.diff.models.RefRangeWindow` - embeddable reference window.
* :class:`~mcc.diff.models.DeltaStatus` - disposition enum (OK / MISSING / ...).
* :class:`~mcc.diff.diff_point_detector.DiffPointDetector` - single-pair
  detector.
* :func:`~mcc.diff.diff_point_detector.detect` - module-level shortcut.
* :func:`~mcc.diff.diff_engine.detect_all` - time-ordered aggregation.
* :class:`~mcc.diff.diff_engine.DiffEngineResult` - engine output.
* :class:`~mcc.diff.pipeline.DiffPipeline` - rule + LLM orchestrator (T10).
* :class:`~mcc.diff.pipeline.PipelineResult` - typed pipeline output.
* :func:`~mcc.diff.pipeline.keyword_summary` - pure formatter (degraded mode).
* :class:`~mcc.diff.models.MultiItemAnomaly` - multi-item sync anomaly (T20).
* :class:`~mcc.diff.multi_item_anomaly.MultiItemAnomalyDetector` - detector.
* :class:`~mcc.diff.multi_item_anomaly.MultiItemAnomalyConfig` - tuning knobs.
* :func:`~mcc.diff.multi_item_anomaly.detect_multi_item_anomalies` - shortcut.
* :class:`~mcc.diff.models.ChangePoint` - statistical turning point (T21).
* :class:`~mcc.diff.change_point_detector.ChangePointDetector` - detector.
* :class:`~mcc.diff.change_point_detector.ChangePointDetectorConfig` - tuning.
* :func:`~mcc.diff.change_point_detector.detect_change_points` - shortcut.
* :class:`~mcc.diff.citation_graph.CitationGraph` - DiffPoint ↔ Report ↔
  TextChunk provenance graph (T22). Read-only offline graph that
  answers "which DiffPoint cites this chunk?" and vice-versa.
* :class:`~mcc.diff.citation_graph.CitationPath` / :class:`GraphEdge` /
  :class:`GraphNode` — graph primitives.
* :func:`~mcc.diff.citation_graph.build_citation_graph` - high-level
  builder (reports first, then diff points).
* :func:`~mcc.diff.citation_graph.diff_point_id_for` - stable id
  derivation for DiffPoints (used by both API and CLI layers).
* :mod:`~mcc.diff.unit_convert` - substance to axis lookup table.
* :class:`~mcc.diff.coverage.DiffCoverageScorer` - precision/recall/F1/coverage
  scorer (T26). Used by the M6 benchmark runner (T38) and Phase 6
  ``score.json`` producer.
* :class:`~mcc.diff.coverage.DiffCoverageScore` - end-to-end scoring output
  with per-item breakdown + single-point traceability.
* :class:`~mcc.diff.coverage.PerItemBreakdown` - precision/recall/F1 for a
  single ``item_name``.
* :func:`~mcc.diff.coverage.score_coverage` - functional shortcut.
* :func:`~mcc.diff.coverage.expected_diff_points_from_reports` - extract
  embedded expected DiffPoints from synthetic-generator ``Report.extra``
  payloads (T36 hooks into this).
"""

from __future__ import annotations

from mcc.diff.change_point_detector import (
    ChangePointDetector,
    ChangePointDetectorConfig,
    detect_change_points,
)
from mcc.diff.coverage import (
    DiffCoverageScore,
    DiffCoverageScorer,
    PerItemBreakdown,
    expected_diff_points_from_reports,
    score_coverage,
)
from mcc.diff.citation_graph import (
    CitationGraph,
    CitationPath,
    EdgeKind,
    GraphEdge,
    GraphNode,
    NodeKind,
    build_citation_graph,
    chunk_node_id_for,
    diff_point_id_for,
    report_node_id_for,
)
from mcc.diff.diff_engine import DiffEngineResult, detect_all
from mcc.diff.diff_point_detector import DiffPointDetector, detect
from mcc.diff.models import (
    ChangePoint,
    ChangePointMethod,
    DeltaStatus,
    DiffEvidence,
    DiffPoint,
    MultiItemAnomaly,
    RefRangeDrift,
    RefRangeDriftKind,
    RefRangeWindow,
)
from mcc.diff.multi_item_anomaly import (
    MultiItemAnomalyConfig,
    MultiItemAnomalyDetector,
    detect_multi_item_anomalies,
)
from mcc.diff.pipeline import DiffPipeline, PipelineResult, keyword_summary
from mcc.diff.ref_range_drift import (
    DEFAULT_DRIFT_POLICY,
    DriftPolicy,
    RefRangeDriftDetector,
    detect_ref_range_drifts,
)
from mcc.diff.unit_convert import (
    AXES,
    SUBSTANCE_HINTS,
    UnitAxis,
    axis_for,
    convert_to_base,
    identify_substance,
)

__all__ = [
    "AXES",
    "ChangePoint",
    "ChangePointDetector",
    "ChangePointDetectorConfig",
    "ChangePointMethod",
    "CitationGraph",
    "CitationPath",
    "DEFAULT_DRIFT_POLICY",
    "DeltaStatus",
    "DiffCoverageScore",
    "DiffCoverageScorer",
    "DiffEngineResult",
    "DiffEvidence",
    "DiffPoint",
    "DiffPointDetector",
    "DriftPolicy",
    "EdgeKind",
    "GraphEdge",
    "GraphNode",
    "MultiItemAnomaly",
    "MultiItemAnomalyConfig",
    "MultiItemAnomalyDetector",
    "NodeKind",
    "PerItemBreakdown",
    "PipelineResult",
    "RefRangeDrift",
    "RefRangeDriftDetector",
    "RefRangeDriftKind",
    "RefRangeWindow",
    "SUBSTANCE_HINTS",
    "UnitAxis",
    "axis_for",
    "build_citation_graph",
    "chunk_node_id_for",
    "convert_to_base",
    "detect",
    "detect_all",
    "detect_change_points",
    "detect_multi_item_anomalies",
    "detect_ref_range_drifts",
    "diff_point_id_for",
    "expected_diff_points_from_reports",
    "identify_substance",
    "keyword_summary",
    "report_node_id_for",
    "score_coverage",
]
