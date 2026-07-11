"""LLM behavior snapshot loader + assertions (T35).

Background
----------

NEWS_SEED's source-news mechanism explicitly notes that the upstream model
shells (e.g. Muse Spark 1.1) flip between paid / open-source and update
versions frequently.  A silent contract change in either the prompt
template OR the output schema OR the per-call token budget is the kind of
regression that would invalidate an entire hospital deployment.  The
:mod:`mcc.llm.snapshots` package is the **lightweight, dependency-free
safety net** that turns that risk into a deterministic test-suite failure.

Each snapshot file (``snapshot_*.json`` under this directory) carries:

* ``snapshot_id``       — stable, human-readable key.
* ``prompt_template_version`` / ``output_schema_version`` / ``expected_token_usage``
                          — the **contract triple** the registry pins (T33).
* ``query`` / ``patient_id`` / ``reports`` — frozen inputs to the
                          summarizer.  Reports are stored as Pydantic-style
                          dicts so the loader can rebuild typed ``Report``
                          objects without inventing data.
* ``diff_points``       — pre-computed diff-points the summarizer is asked
                          to summarize (in production the pipeline would
                          compute these via ``DiffPointDetector``).
* ``llm_response_simulated`` — OPTIONAL pre-recorded LLM response used by
                          the VCR-style mock transport in
                          :mod:`tests.conftest`.  When absent the test
                          runner falls back to a deterministic stub.
* ``expected``          — structural expectations only (no token-literal
                          assertions).  See :class:`SnapshotExpectation`
                          for the supported fields.

The test layer (:mod:`tests.test_model_snapshot_regression`) loads every
snapshot, drives the real :class:`~mcc.llm.summarizer.LlmSummarizer`
through the VCR mock transport, then enforces structural invariants.

Why a dedicated module instead of inlining in the test
------------------------------------------------------

* ``upgrade_check.py`` (T35 sub-task) reuses the loader to replay the
  same snapshots against a candidate endpoint.
* Future tasks (e.g. CI dashboards) can introspect the snapshot set
  without parsing the test module.
* The loader also acts as a **self-documenting manifest** for reviewers
  asking "what behavior is pinned?"
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# This directory itself — resolved at import time so the loader can be
# imported from anywhere in the test process.
SNAPSHOTS_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SnapshotExpectation:
    """Structural expectation for one snapshot run.

    Every field is optional except those that affect safety. The defaults
    are conservative: if a field is missing we treat the expectation as
    "no constraint", which is permissive on purpose — the loader's job
    is to *not* false-positive.
    """

    schema_required_fields: Tuple[str, ...] = field(default_factory=tuple)
    referenced_chunk_ids_subset: Tuple[str, ...] = field(default_factory=tuple)
    referenced_chunk_ids_min_count: int = 0
    referenced_chunk_ids_must_be_subset_of_real_chunks: bool = False
    high_level_findings_min_count: int = 0
    summary_text_max_chars: int = 4000
    summary_text_must_be_string: bool = True
    watermark_must_equal: str = "ai_summary=true"
    disclaimer_must_contain: str = "不构成诊断建议"
    warnings_min_count: int = 0
    warnings_should_mention: Tuple[str, ...] = field(default_factory=tuple)
    notes_must_contain: Optional[str] = None
    summary_text_must_equal: Optional[str] = None
    summary_text_should_mention_diff: Optional[str] = None
    summary_text_should_not_hard_code_current_ref: bool = False
    referenced_chunk_ids_must_equal: Optional[Tuple[str, ...]] = None
    high_level_findings_must_equal: Optional[int] = None
    is_degraded_allowed: bool = False
    is_degraded_required: bool = False
    degraded_reason_if_present_should_match: Optional[str] = None
    supporting_chunk_ids_must_exist_in_reports: bool = False
    real_chunk_ids: Tuple[str, ...] = field(default_factory=tuple)
    invalid_chunk_ids_detected: Tuple[str, ...] = field(default_factory=tuple)
    warnings_must_contain: Tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SnapshotExpectation":
        """Build from the ``expected`` block of a snapshot JSON."""
        kwargs: Dict[str, Any] = {}

        def _tuple(value: Any) -> Tuple[str, ...]:
            if value is None:
                return ()
            if isinstance(value, (list, tuple)):
                return tuple(str(v) for v in value)
            return (str(value),)

        # field-name → JSON-key alias (kept simple)
        aliases = {
            "schema_required_fields": "schema_required_fields",
            "referenced_chunk_ids_subset": "referenced_chunk_ids_subset",
            "referenced_chunk_ids_min_count": "referenced_chunk_ids_min_count",
            "referenced_chunk_ids_must_be_subset_of_real_chunks": "referenced_chunk_ids_must_be_subset_of_real_chunks",
            "high_level_findings_min_count": "high_level_findings_min_count",
            "summary_text_max_chars": "summary_text_max_chars",
            "summary_text_must_be_string": "summary_text_must_be_string",
            "watermark_must_equal": "watermark_must_equal",
            "disclaimer_must_contain": "disclaimer_must_contain",
            "warnings_min_count": "warnings_min_count",
            "warnings_should_mention": "warnings_should_mention",
            "notes_must_contain": "notes_must_contain",
            "summary_text_must_equal": "summary_text_must_equal",
            "summary_text_should_mention_diff": "summary_text_should_mention_diff",
            "summary_text_should_not_hard_code_current_ref": "summary_text_should_not_hard_code_current_ref",
            "referenced_chunk_ids_must_equal": "referenced_chunk_ids_must_equal",
            "high_level_findings_must_equal": "high_level_findings_must_equal",
            "is_degraded_allowed": "is_degraded_allowed",
            "is_degraded_required": "is_degraded_required",
            "degraded_reason_if_present_should_match": "degraded_reason_if_present_should_match",
            "supporting_chunk_ids_must_exist_in_reports": "supporting_chunk_ids_must_exist_in_reports",
            "real_chunk_ids": "real_chunk_ids",
            "invalid_chunk_ids_detected": "invalid_chunk_ids_detected",
            "warnings_must_contain": "warnings_must_contain",
        }
        for fld, key in aliases.items():
            if key in data:
                raw = data[key]
                if fld in {
                    "referenced_chunk_ids_subset",
                    "warnings_should_mention",
                    "real_chunk_ids",
                    "invalid_chunk_ids_detected",
                    "warnings_must_contain",
                }:
                    kwargs[fld] = _tuple(raw)
                elif fld in {
                    "referenced_chunk_ids_must_equal",
                }:
                    kwargs[fld] = _tuple(raw) if raw is not None else None
                else:
                    kwargs[fld] = raw
        return cls(**kwargs)


@dataclass(frozen=True)
class SnapshotRecord:
    """One snapshot file fully parsed into typed structures."""

    snapshot_id: str
    description: str
    prompt_template_version: str
    output_schema_version: str
    expected_token_usage: int
    query: str
    patient_id: str
    raw_reports: Tuple[Dict[str, Any], ...]
    raw_diff_points: Tuple[Dict[str, Any], ...]
    llm_response_simulated: Optional[Dict[str, Any]]
    expectation: SnapshotExpectation
    source_path: Path

    # ---- typed accessors ---------------------------------------------

    def reports(self) -> List[Any]:
        """Build typed :class:`Report` instances from the snapshot's raw dicts.

        The conversion is deferred to call time so tests can opt to feed
        ``raw_reports`` directly into an adapter mock without instantiating
        the full Report model (some test fixtures want to inject
        ``warnings=`` fields that the strict Report model would reject).
        """
        from mcc.ingest.schema import (
            AbnormalFlag,
            Report,
            ReportItem,
            SourceKind,
            TextChunk,
        )

        out: List[Report] = []
        for raw in self.raw_reports:
            items: List[ReportItem] = []
            for it in raw.get("items", []) or []:
                items.append(
                    ReportItem(
                        name=it["name"],
                        code=it.get("code"),
                        value=it.get("value"),
                        value_text=it.get("value_text"),
                        unit=it.get("unit"),
                        ref_low=it.get("ref_low"),
                        ref_high=it.get("ref_high"),
                        abnormal_flag=AbnormalFlag(it.get("abnormal_flag", "N")),
                        raw_excerpt=it.get("raw_excerpt"),
                        sub_id=it.get("sub_id"),
                    )
                )
            chunks: List[TextChunk] = []
            for tc in raw.get("text_chunks", []) or []:
                chunks.append(
                    TextChunk(
                        chunk_id=tc["chunk_id"],
                        section=tc.get("section", "OTHER"),
                        text=tc["text"],
                    )
                )
            from datetime import datetime

            observed_at_raw = raw["observed_at"]
            ref_snapshot_at_raw = raw.get("ref_snapshot_at") or observed_at_raw
            out.append(
                Report(
                    type=raw["type"],
                    source_kind=SourceKind(raw["source_kind"]),
                    patient_id=raw["patient_id"],
                    accession_no=raw.get("accession_no"),
                    observed_at=datetime.fromisoformat(
                        observed_at_raw.replace("Z", "+00:00")
                    ),
                    items=items,
                    text_chunks=chunks,
                    ref_snapshot_at=datetime.fromisoformat(
                        ref_snapshot_at_raw.replace("Z", "+00:00")
                    ),
                )
            )
        return out

    def real_chunk_ids(self) -> Tuple[str, ...]:
        """Flatten every chunk_id reachable from this snapshot's reports.

        Used to assert that LLM ``referenced_chunk_ids`` don't escape the
        supplied set (the foundational hallucination guard).
        """
        ids: List[str] = []
        for raw in self.raw_reports:
            for tc in raw.get("text_chunks", []) or []:
                cid = tc.get("chunk_id")
                if cid:
                    ids.append(cid)
        return tuple(ids)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class SnapshotLoadError(Exception):
    """Raised when a snapshot file is malformed or missing required fields."""


def list_snapshot_paths(directory: Path = SNAPSHOTS_DIR) -> List[Path]:
    """Return every ``snapshot_*.json`` file under ``directory``.

    Sorted for deterministic test ordering.
    """
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.glob("snapshot_*.json") if p.is_file())


def load_snapshot(path: Path) -> SnapshotRecord:
    """Parse one snapshot file into a typed :class:`SnapshotRecord`.

    Raises :class:`SnapshotLoadError` for malformed inputs.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SnapshotLoadError(f"{path}: not valid JSON: {exc}") from exc

    required = (
        "snapshot_id",
        "prompt_template_version",
        "output_schema_version",
        "expected_token_usage",
        "query",
        "patient_id",
        "reports",
        "expected",
    )
    for key in required:
        if key not in data:
            raise SnapshotLoadError(f"{path}: missing required field {key!r}")

    return SnapshotRecord(
        snapshot_id=str(data["snapshot_id"]),
        description=str(data.get("description", "")),
        prompt_template_version=str(data["prompt_template_version"]),
        output_schema_version=str(data["output_schema_version"]),
        expected_token_usage=int(data["expected_token_usage"]),
        query=str(data["query"]),
        patient_id=str(data["patient_id"]),
        raw_reports=tuple(data["reports"]),
        raw_diff_points=tuple(data.get("diff_points", []) or []),
        llm_response_simulated=data.get("llm_response_simulated"),
        expectation=SnapshotExpectation.from_dict(data["expected"]),
        source_path=path,
    )


def load_all(directory: Path = SNAPSHOTS_DIR) -> List[SnapshotRecord]:
    """Load every snapshot under ``directory``.

    On any single failure the entire load aborts (no partial result) so
    CI cannot pass by silently skipping broken files.
    """
    paths = list_snapshot_paths(directory)
    if not paths:
        raise SnapshotLoadError(
            f"No snapshot files found under {directory}; "
            "did T35 forget to commit the fixtures?"
        )
    records: List[SnapshotRecord] = []
    for p in paths:
        records.append(load_snapshot(p))
    return records


def diff_records(
    before: SnapshotRecord,
    after: SnapshotRecord,
) -> Dict[str, Any]:
    """Compute a structural diff between two same-id snapshot records.

    Used by :mod:`mcc.llm.upgrade_check` to flag whether a candidate
    endpoint's behavior shifted. Only structural / contract-level fields
    are compared — token-literal differences are intentionally ignored.
    """
    fields = (
        "prompt_template_version",
        "output_schema_version",
        "expected_token_usage",
        "description",
    )
    diff: Dict[str, Any] = {"snapshot_id": after.snapshot_id, "changed_fields": {}}
    for fld in fields:
        before_val = getattr(before, fld, None)
        after_val = getattr(after, fld, None)
        if before_val != after_val:
            diff["changed_fields"][fld] = {"before": before_val, "after": after_val}
    diff["report_count_before"] = len(before.raw_reports)
    diff["report_count_after"] = len(after.raw_reports)
    return diff


__all__ = [
    "SNAPSHOTS_DIR",
    "SnapshotExpectation",
    "SnapshotLoadError",
    "SnapshotRecord",
    "diff_records",
    "list_snapshot_paths",
    "load_all",
    "load_snapshot",
]