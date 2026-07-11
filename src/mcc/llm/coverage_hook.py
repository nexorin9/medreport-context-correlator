"""Optional diff-coverage eval hook for the LLM channel (T26 / T10).

The LLM channel (:class:`~mcc.llm.summarizer.LlmSummarizer`) emits a
:class:`~mcc.llm.summarizer.SummarizerResult` whose ``referenced_chunk_ids``
and ``high_level`` payload implicitly cite DiffPoints. The M6 benchmark
runner (T38) and snapshot regression tests (T35) want a single,
side-effect-free helper that asks: *"how well does this LLM output line up
with the rule-channel ground-truth DiffPoints?"*

This module provides that helper without coupling the LLM summarizer to
the diff coverage scorer. The summarizer never imports this module; the
benchmark runner (T38) and Phase 6 evaluator call
:func:`score_llm_against_ground_truth` explicitly.

Stable inter-module contract
---------------------------

* :func:`extract_referenced_diff_points` — pull a synthetic ``DiffPoint``
  list out of a :class:`SummarizerResult` (chunk_ids → DP-shaped shims).
* :func:`score_llm_against_ground_truth` — run the coverage scorer on
  (extracted DPs, expected DPs); returns a :class:`DiffCoverageScore`.
* :func:`summarizer_to_audit_safe` — JSON-safe dict of a SummarizerResult
  for benchmark snapshots (does NOT touch any other side effect).

The hook is deliberately optional: every other LLM-side module can be
used without it. If the summarizer is replaced (e.g. by a future M2.5
local-only path) this hook keeps working as long as the new summarizer
exposes the same ``referenced_chunk_ids`` / ``disclaimer`` / ``watermark``
shape on its result object.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from mcc.diff.coverage import DiffCoverageScore, DiffCoverageScorer
from mcc.diff.models import DeltaStatus, DiffEvidence, DiffPoint
from mcc.ingest.schema import Report


# ---------------------------------------------------------------------------
# Public data shapes
# ---------------------------------------------------------------------------


class LLMCoverageHookResult(BaseModel):
    """Composite result of an LLM-channel coverage evaluation.

    Stable shape: ``score`` is the canonical T26 :class:`DiffCoverageScore`;
    ``extracted_predicted_count`` is how many DiffPoint-shaped shims were
    synthesized from the LLM output before scoring; ``notes`` carries
    soft warnings (e.g. 'LLM output was degraded; coverage is still
    computed but reflects the degraded branch').
    """

    model_config = ConfigDict(extra="forbid")

    score: DiffCoverageScore = Field(...)
    extracted_predicted_count: int = Field(..., ge=0)
    notes: List[str] = Field(default_factory=list)

    def to_audit_safe_dict(self) -> dict:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# SummarizerResult shim layer
# ---------------------------------------------------------------------------


def _summarizer_to_predicted_dps(
    summarizer_result: object,
    *,
    fallback_query: Optional[str] = None,
) -> List[DiffPoint]:
    """Synthesize :class:`DiffPoint` objects from a SummarizerResult-like object.

    The summarizer result carries ``referenced_chunk_ids`` and a list of
    :class:`HighLevelFinding` items; we don't have the original prev/curr
    report ids at this layer (the LLM only sees the assembled bundle), so
    the synthesized DiffPoints carry ``evidence.prev_report_id = None`` /
    ``evidence.curr_report_id = None`` and an ``expected_tags=['llm_only']``
    marker.

    These predicted points are matched against the expected DPs via the
    same ``(item_name, prev_report_id, curr_report_id)`` tuple as the
    rule channel — and because the synthesized DPs carry ``None`` on both
    sides, they only match expected points that themselves lack
    prev/curr ids. That is the intended semantics: the LLM coverage hook
    measures how often the LLM output's *cited chunk ids* correspond to
    expected diff points that are also chunk-id-only.

    For practical use, callers should prefer
    :func:`score_llm_against_ground_truth` which threads the real diff
    points through this shim and returns a coverage score; this lower-
    level helper exists for tests / benchmark scaffolding.

    Accepts any object with the following duck-typed attributes (all
    optional except where noted):

    * ``referenced_chunk_ids`` — :class:`Sequence[str]`, optional.
    * ``supporting_chunk_ids`` — :class:`Sequence[str]`, optional.
    * ``high_level`` — :class:`Sequence[HighLevelFinding]`-like, optional.
      Each item may expose ``chunk_ids`` or ``referenced_chunk_ids``.
    """
    referenced: List[str] = []
    ref = getattr(summarizer_result, "referenced_chunk_ids", None)
    if ref:
        referenced.extend(str(x) for x in ref if x)
    supp = getattr(summarizer_result, "supporting_chunk_ids", None)
    if supp:
        referenced.extend(str(x) for x in supp if x)

    high_level = getattr(summarizer_result, "high_level", None) or []
    for finding in high_level:
        if finding is None:
            continue
        ids = getattr(finding, "chunk_ids", None) or getattr(
            finding, "referenced_chunk_ids", None
        )
        if ids:
            referenced.extend(str(x) for x in ids if x)

    # de-dupe, preserve order
    seen: set[str] = set()
    deduped: List[str] = []
    for cid in referenced:
        if cid in seen:
            continue
        seen.add(cid)
        deduped.append(cid)

    out: List[DiffPoint] = []
    for cid in deduped:
        evidence = DiffEvidence(
            prev_chunk_id=cid,
            curr_chunk_id=cid,
            prev_report_id=None,
            curr_report_id=None,
        )
        # item_name is required for matching; we synthesize a synthetic
        # name from the chunk id so the coverage scorer can match
        # against expected points whose item_name is also derived the
        # same way.
        item_name = _synthesize_item_name_from_chunk(cid, fallback_query=fallback_query)
        out.append(
            DiffPoint(
                item_name=item_name,
                prev_value=None,
                curr_value=None,
                prev_unit=None,
                curr_unit=None,
                value_axis=None,
                delta=None,
                evidence=evidence,
                status=DeltaStatus.OK,
                expected_tags=["llm_only"],
            )
        )
    return out


def _synthesize_item_name_from_chunk(chunk_id: str, *, fallback_query: Optional[str]) -> str:
    """Build a stable item_name from a chunk_id.

    The LLM coverage hook uses the same item_name derivation as the rule
    channel so the coverage scorer can match ``(item_name, prev, curr)``
    tuples end-to-end. When a chunk id has the canonical
    ``"chunk::<item>::<report>::<section>"`` shape we lift the item;
    otherwise we fall back to the query (which is the best signal we
    have at this layer).
    """
    cid = (chunk_id or "").strip()
    if cid.startswith("chunk::"):
        parts = cid.split("::")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return (fallback_query or cid or "llm_referenced").strip()[:120]


# ---------------------------------------------------------------------------
# Public hook
# ---------------------------------------------------------------------------


def extract_referenced_diff_points(
    summarizer_result: object,
    *,
    fallback_query: Optional[str] = None,
) -> List[DiffPoint]:
    """Public shim layer: convert a SummarizerResult into DiffPoint-shaped shims.

    Useful for benchmark snapshots that want to record what the LLM
    "saw" without running the rule channel alongside.
    """
    return _summarizer_to_predicted_dps(summarizer_result, fallback_query=fallback_query)


def score_llm_against_ground_truth(
    summarizer_result: object,
    expected_diff_points: Sequence[DiffPoint],
    *,
    reports: Optional[Sequence[Report]] = None,
    fallback_query: Optional[str] = None,
    scorer: Optional[DiffCoverageScorer] = None,
) -> LLMCoverageHookResult:
    """Compute diff-coverage score for an LLM-channel result vs. ground truth.

    The LLM channel produces a :class:`SummarizerResult` whose
    ``referenced_chunk_ids`` and ``high_level`` payload implicitly cite
    DiffPoints. This hook extracts them into DP-shaped shims, runs the
    canonical T26 :class:`DiffCoverageScorer` against the supplied
    ground-truth list, and returns a :class:`LLMCoverageHookResult`.

    The hook never raises on summarizer malformation — empty / None
    inputs degrade to a coverage=0.0 result with a soft note.

    Parameters
    ----------
    summarizer_result:
        A :class:`~mcc.llm.summarizer.SummarizerResult`,
        :class:`DegradedSummary`, or any duck-typed object exposing
        ``referenced_chunk_ids`` / ``high_level``.
    expected_diff_points:
        Ground-truth DiffPoints (typically from T36's generator).
    reports:
        Optional report list for single-point traceability.
    fallback_query:
        Optional query string used to synthesize ``item_name`` for
        chunk ids whose canonical shape doesn't carry an item.
    scorer:
        Optional pre-built :class:`DiffCoverageScorer` (defaults to a
        fresh instance; tests pass a stub to capture calls).
    """
    notes: List[str] = []

    extracted = _summarizer_to_predicted_dps(
        summarizer_result, fallback_query=fallback_query
    )
    if not extracted:
        notes.append("LLM output cited 0 chunk ids; coverage = 0.0")
    if getattr(summarizer_result, "is_degraded", False):
        notes.append("LLM output was degraded; coverage reflects the degraded branch")

    scorer = scorer or DiffCoverageScorer()
    score = scorer.score(
        predicted=extracted,
        expected=list(expected_diff_points),
        reports=reports,
    )
    return LLMCoverageHookResult(
        score=score,
        extracted_predicted_count=len(extracted),
        notes=notes,
    )


def summarizer_to_audit_safe(summarizer_result: object) -> dict:
    """JSON-safe dict for benchmark snapshots.

    The function ducks-types on the summarizer result — accepts any
    object with ``model_dump(mode='json')``, ``__dict__``, or the legacy
    dataclass shape. Never raises on shape mismatch; returns an empty
    ``{}`` when nothing can be extracted.
    """
    # Pydantic v2 path
    if hasattr(summarizer_result, "model_dump"):
        try:
            return summarizer_result.model_dump(mode="json")  # type: ignore[attr-defined]
        except Exception:
            pass
    # Pydantic v1 fallback
    if hasattr(summarizer_result, "dict"):
        try:
            return summarizer_result.dict()  # type: ignore[attr-defined]
        except Exception:
            pass
    # dataclass / __dict__ fallback
    d = getattr(summarizer_result, "__dict__", None)
    if isinstance(d, dict):
        out: dict = {}
        for k, v in d.items():
            if isinstance(v, (str, int, float, bool, list, dict)) or v is None:
                out[k] = v
        return out
    return {}


__all__ = [
    "LLMCoverageHookResult",
    "extract_referenced_diff_points",
    "score_llm_against_ground_truth",
    "summarizer_to_audit_safe",
]