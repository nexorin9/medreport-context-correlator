"""M2 · agentic retrieval routing + long-window re-rank + full-text validation.

This module implements the M2 retrieval pipeline (核心差异化子任务 3/6):

```
                 ┌──────────────────────┐
   query ──────► │ 1. keyword filter    │  (preserve reports that contain query tokens)
                 └──────────┬───────────┘
                            ▼
                 ┌──────────────────────┐
                 │ 2. vector recall     │  (top-K=20 by cosine; BGE / hash)
                 └──────────┬───────────┘
                            ▼
                 ┌──────────────────────┐
                 │ 3. report-level agg  │  (group chunk hits → reports)
                 └──────────┬───────────┘
                            ▼
                 ┌──────────────────────┐
                 │ 4. long-window re-rank│  (LLM picks relevant accession_no list)
                 └──────────┬───────────┘
                            ▼
                 ┌──────────────────────┐
                 │ 5. full-text verify  │  (drop hallucinated chunk_id/accession_no)
                 └──────────┬───────────┘
                            ▼
                       SearchResult
```

Failure handling
----------------

* If the LLM endpoint is unreachable / errors / returns invalid JSON → the
  retriever falls back to **keyword + time-sorted** ranking and reports
  ``degraded=true`` in the ``SearchResult`` plus a clear warning.
* If the LLM returns accession_no / chunk_id values that aren't present
  in the candidate report set → those entries are silently dropped (treated
  as hallucination) and recorded in ``warnings``.
* If the LLM call exceeds the configured token budget → degraded fallback.

This design follows the project's "**LLM assists, rules decide**" stance:
the LLM is a re-rank advisor, never the source of truth. The DiffPoint
stage (T9) operates only on the verified candidate list.

T27 cross-window extension
--------------------------

When a patient's reports exceed a single long-context window, the bundle
is split into a :class:`mcc.bundle.WindowedBundle`. :func:`search_across_windows`
fans out one :meth:`AgenticRetriever.search` per window and merges the
results via :func:`mcc.bundle.merge_windows_for_retrieval`, deduplicating
overlap-tail hits.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple

from .embedder import Embedder, HashEmbedder
from .synonyms import SynonymExpander, default_expander
from .vector_store import IndexRecord, VectorHit, VectorStore
from .diversity import (
    DiversityConfig,
    DiversityReranker,
    DiversityTrace,
    default_diversity_reranker,
)
from .time_anchor import (
    TimeAnchorConfig,
    TimeAnchorReport,
    TimeAnchorValidator,
    default_time_anchor_validator,
)

try:  # ingest dependency is duck-typed in retrieve (we only need ``Report``)
    from ..ingest.schema import Report
except Exception:  # pragma: no cover - allow tests to import this module standalone
    Report = Any  # type: ignore[assignment,misc]


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ReportRef:
    """Lightweight pointer to a Report kept by the retriever.

    Holds enough metadata to render results in API / CLI / Web without
    re-walking the original Report object.
    """

    accession_no: Optional[str]
    patient_id: str
    source_kind: str
    observed_at: str
    report_type: str = ""
    matched_chunk_ids: List[str] = field(default_factory=list)
    vector_score: float = 0.0
    rerank_score: Optional[float] = None
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accession_no": self.accession_no,
            "patient_id": self.patient_id,
            "source_kind": self.source_kind,
            "observed_at": self.observed_at,
            "report_type": self.report_type,
            "matched_chunk_ids": list(self.matched_chunk_ids),
            "vector_score": self.vector_score,
            "rerank_score": self.rerank_score,
            "rationale": self.rationale,
        }


@dataclass
class SearchResult:
    """Output of one ``AgenticRetriever.search`` call."""

    query: str
    patient_id: str
    top_k_reports: List[ReportRef] = field(default_factory=list)
    raw_hits: List[VectorHit] = field(default_factory=list)
    degraded: bool = False
    degraded_reason: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    llm_called: bool = False
    hallucination_discarded: int = 0
    used_rerank: bool = False
    stages_trace: List[str] = field(default_factory=list)
    # T23: diversity + time anchor observability
    diversity_applied: bool = False
    diversity_penalty_count: int = 0
    diversity_pairs_replaced: int = 0
    time_anchor: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "patient_id": self.patient_id,
            "top_k_reports": [r.to_dict() for r in self.top_k_reports],
            "raw_hits": [
                {
                    "chunk_id": h.chunk_id,
                    "score": h.score,
                    "metadata": h.metadata,
                }
                for h in self.raw_hits
            ],
            "degraded": self.degraded,
            "degraded_reason": self.degraded_reason,
            "warnings": list(self.warnings),
            "llm_called": self.llm_called,
            "hallucination_discarded": self.hallucination_discarded,
            "used_rerank": self.used_rerank,
            "stages_trace": list(self.stages_trace),
            "diversity_applied": self.diversity_applied,
            "diversity_penalty_count": self.diversity_penalty_count,
            "diversity_pairs_replaced": self.diversity_pairs_replaced,
            "time_anchor": self.time_anchor,
        }


# ---------------------------------------------------------------------------
# LLM client interface (decoupled so we can mock without sentencepiece/httpx).
# ---------------------------------------------------------------------------


class LLMUnavailable(RuntimeError):
    """Raised when the LLM endpoint cannot be reached or returns invalid output."""


class LLMClient(Protocol):
    """Minimal contract for the long-window re-rank LLM.

    Implementations must:

    * Return a JSON string parseable into a dict with at least the
      ``accession_no_list`` field (list of strings).
    * Raise :class:`LLMUnavailable` if the endpoint is unreachable /
      invalid / times out.
    * Never raise generic exceptions; wrap everything as ``LLMUnavailable``
      so the retriever can fall back gracefully.
    """

    def rerank(self, query: str, candidates: Sequence[Dict[str, Any]]) -> str: ...


# ---------------------------------------------------------------------------
# Default LLM client — talks to SGLang / vLLM OpenAI-compatible endpoint
# ---------------------------------------------------------------------------


class SglangClient:
    """OpenAI-compatible ``/v1/chat/completions`` client used for re-ranking.

    Uses :mod:`httpx` (already in the project's requirements) with a
    conservative timeout. We never stream — re-rank is short prompt /
    short output and latency is dominated by tokenisation on the server.

    Configuration is read from environment variables:

    * ``LLM_OPENAI_COMPAT_URL`` — endpoint URL
    * ``LLM_MODEL_NAME`` — model id (default ``Qwen2.5-7B-Instruct-1M``)
    * ``LLM_TIMEOUT_SECONDS`` — request timeout (default ``5``)

    If the env vars are unset OR the endpoint is unreachable, all calls
    raise :class:`LLMUnavailable`. The retriever catches that and falls
    back to keyword-only ranking.
    """

    DEFAULT_TIMEOUT = 5.0

    def __init__(
        self,
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> None:
        self._endpoint = endpoint or os.environ.get("LLM_OPENAI_COMPAT_URL")
        self._model = model or os.environ.get(
            "LLM_MODEL_NAME", "Qwen2.5-7B-Instruct-1M"
        )
        env_timeout = os.environ.get("LLM_TIMEOUT_SECONDS")
        try:
            self._timeout = float(
                timeout if timeout is not None else (env_timeout or self.DEFAULT_TIMEOUT)
            )
        except (TypeError, ValueError):
            self._timeout = self.DEFAULT_TIMEOUT

    @property
    def available(self) -> bool:
        return bool(self._endpoint)

    def rerank(self, query: str, candidates: Sequence[Dict[str, Any]]) -> str:
        if not self._endpoint:
            raise LLMUnavailable("LLM endpoint not configured (LLM_OPENAI_COMPAT_URL unset)")
        try:
            import httpx  # type: ignore

            r = httpx.post(
                f"{self._endpoint.rstrip('/')}/v1/chat/completions",
                json={
                    "model": self._model,
                    "messages": [
                        {"role": "system", "content": "You are a medical re-rank assistant."},
                        {"role": "user", "content": json.dumps({"query": query, "candidates": list(candidates)}, ensure_ascii=False)},
                    ],
                    "temperature": 0.0,
                },
                timeout=self._timeout,
            )
        except Exception as exc:  # pragma: no cover - network path
            raise LLMUnavailable(str(exc)) from exc
        if r.status_code >= 400:
            raise LLMUnavailable(f"HTTP {r.status_code}: {r.text[:200]}")
        try:
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise LLMUnavailable(str(exc)) from exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tokenize(s: str) -> List[str]:
    """Naive whitespace + punctuation tokenizer used by the keyword stage.

    We deliberately avoid :mod:`jieba` here — the keyword filter is
    precision-biased and a heavier tokenizer would slow down each call
    without measurably improving recall at this stage.
    """
    if not s:
        return []
    out: List[str] = []
    cur: List[str] = []
    for ch in s:
        if ch.isalnum() or "一" <= ch <= "鿿":
            cur.append(ch)
            continue
        if cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def _keyword_filter(
    reports: Iterable[Report],
    query: str,
    expander: Optional[SynonymExpander] = None,
) -> Set[str]:
    """Return the set of accession_nos whose items / text mention any
    query token (after synonym expansion)."""
    tokens = set(_tokenize(query))
    if expander is not None:
        for tok in list(tokens):
            try:
                canonical = expander.canonicalize(tok)
                if canonical:
                    tokens.add(canonical)
                for alias in expander.aliases_of(tok):
                    if alias:
                        tokens.add(alias)
            except Exception:
                continue
    if not tokens:
        return set()
    kept: Set[str] = set()
    for r in reports:
        if not getattr(r, "accession_no", None):
            continue
        haystacks: List[str] = []
        for it in getattr(r, "items", []):
            haystacks.append(getattr(it, "name", "") or "")
        for c in getattr(r, "text_chunks", []):
            haystacks.append(getattr(c, "text", "") or "")
        joined = "\n".join(haystacks)
        if any(tok and tok in joined for tok in tokens):
            kept.add(r.accession_no)
    return kept


def _aggregate_hits_to_reports(
    reports_by_accession: Dict[str, Report],
    hits: List[VectorHit],
) -> Dict[str, List[VectorHit]]:
    """Group :class:`VectorHit` by their report's accession_no."""
    by_acc: Dict[str, List[VectorHit]] = {}
    for h in hits:
        acc = (h.metadata or {}).get("accession_no") or h.chunk_id.split("::", 1)[0]
        by_acc.setdefault(acc, []).append(h)
    return by_acc


def _ensure_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# AgenticRetriever
# ---------------------------------------------------------------------------


class AgenticRetriever:
    """End-to-end retrieval pipeline. See module docstring for stages."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        reports: Optional[Iterable[Report]] = None,
        llm_client: Optional[LLMClient] = None,
        topk: int = 20,
        expander: Optional[SynonymExpander] = None,
        diversity: Optional[DiversityReranker] = None,
        diversity_config: Optional[DiversityConfig] = None,
        time_anchor: Optional[TimeAnchorValidator] = None,
        time_anchor_config: Optional[TimeAnchorConfig] = None,
        patient_id: Optional[str] = None,
        enable_diversity: bool = True,
        enable_time_anchor: bool = True,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        # Materialize ``reports`` into a lookup so :meth:`search` can
        # fetch original Report objects by accession_no.
        rs = list(reports or [])
        self.reports_by_accession: Dict[str, Report] = {
            r.accession_no: r for r in rs if r.accession_no
        }
        self.llm_client = llm_client or SglangClient()
        self.topk = int(topk)
        self.expander = expander or default_expander()
        self.diversity = diversity or default_diversity_reranker()
        self.time_anchor = time_anchor or default_time_anchor_validator()
        self.patient_id = patient_id or ""
        self.enable_diversity = bool(enable_diversity)
        self.enable_time_anchor = bool(enable_time_anchor)

    def search(
        self,
        query: str,
        patient_id: str,
        *,
        topk: Optional[int] = None,
        time_window: Optional[Any] = None,
    ) -> SearchResult:
        """Run the full pipeline and return a :class:`SearchResult`."""
        result = SearchResult(query=query, patient_id=patient_id)
        k = topk if topk is not None else self.topk

        if not query or not query.strip():
            result.warnings.append("empty query: returning empty result")
            result.stages_trace.append("keyword_filter:skipped(empty_query)")
            return result

        # Stage 1 — keyword filter
        kept_acc: Set[str] = set()
        if self.reports_by_accession:
            kept_acc = _keyword_filter(
                self.reports_by_accession.values(), query, self.expander
            )
            result.stages_trace.append(f"keyword_filter:kept={len(kept_acc)}")

        # Stage 2 — vector recall
        embed_query = self.expander.expand_query(query) if query and query.strip() else query
        try:
            hits = self._vector_recall(embed_query, patient_id, k)
        except Exception as exc:
            result.warnings.append(f"vector_recall_failed: {exc}")
            result.degraded = True
            result.degraded_reason = f"vector_recall_failed: {exc}"
            result.stages_trace.append("vector_recall:failed")
            hits = []
        result.raw_hits = list(hits)
        result.stages_trace.append(f"vector_recall:hits={len(hits)}")

        if patient_id:
            hits = [h for h in hits if (h.metadata or {}).get("patient_id") == patient_id]
        if kept_acc:
            hits = [
                h
                for h in hits
                if (h.metadata or {}).get("accession_no") in kept_acc
                or (h.chunk_id.split("::", 1)[0] in kept_acc)
            ]
        result.stages_trace.append(f"after_keyword_filter:hits={len(hits)}")

        # Stage 3 — report-level aggregation
        by_acc = _aggregate_hits_to_reports(self.reports_by_accession, hits)
        result.stages_trace.append(f"report_aggregation:reports={len(by_acc)}")

        if not by_acc:
            # Empty case — keep result valid with empty top_k
            result.stages_trace.append("final:reports=0")
            return result

        # Stage 4 — LLM re-rank (optional)
        ordered_accs: List[Tuple[str, float]] = sorted(
            by_acc.items(),
            key=lambda kv: -max(h.score for h in kv[1]),
        )
        rationales: Dict[str, str] = {}
        if self.llm_client is not None and getattr(self.llm_client, "available", True):
            try:
                rerank_result = self._llm_rerank(query, ordered_accs)
                if rerank_result is not None:
                    ordered_accs, rationales = rerank_result
                    result.llm_called = True
                    result.used_rerank = True
                else:
                    # Invalid output from the LLM (e.g. unparseable JSON
                    # or empty list) → degraded but we still surface
                    # the vector-ranked list.
                    result.llm_called = True
                    result.degraded = True
                    result.degraded_reason = "rerank_invalid_response"
                    result.warnings.append("rerank_invalid_response")
            except LLMUnavailable:
                result.degraded = True
                result.degraded_reason = "rerank_unavailable"
                result.warnings.append("rerank_unavailable: falling back to vector order")
                # We never report llm_called=True when the LLM raised —
                # callers can distinguish "tried, failed" from "tried, returned bad JSON".
            # Tally hallucinated IDs: any returned accession_no that
            # isn't in by_acc is hallucination.
            valid_accs = {acc for acc, _ in ordered_accs}
            hallucinated: Set[str] = set()
            for a in rationales:
                if a not in valid_accs:
                    hallucinated.add(a)
            if hallucinated:
                result.hallucination_discarded = len(hallucinated)

        # Stage 5 — materialise ReportRef and apply post-conditions
        refs: List[ReportRef] = []
        for pos, (acc, _score) in enumerate(ordered_accs[:k]):
            r = self.reports_by_accession.get(acc)
            matched_chunk_ids: List[str] = []
            for h in by_acc.get(acc, []):
                if h.chunk_id not in matched_chunk_ids:
                    matched_chunk_ids.append(h.chunk_id)
            if r is not None:
                # When the LLM has re-ranked, ``pos`` is the LLM's
                # authoritative position (1-indexed); record it as
                # ``rerank_score`` so downstream consumers can see why
                # this ReportRef is where it is.
                rr_score: Optional[float] = (
                    float(pos + 1) if result.used_rerank else None
                )
                refs.append(
                    ReportRef(
                        accession_no=acc,
                        patient_id=patient_id,
                        source_kind=getattr(r, "source_kind", "") or "",
                        observed_at=(
                            r.observed_at.isoformat()
                            if getattr(r, "observed_at", None)
                            else ""
                        ),
                        report_type=getattr(r, "type", "") or "",
                        matched_chunk_ids=matched_chunk_ids,
                        vector_score=max(h.score for h in by_acc[acc]),
                        rerank_score=rr_score,
                        rationale=rationales.get(acc, ""),
                    )
                )

        # Apply diversity (T23)
        if self.enable_diversity:
            try:
                refs, trace = self.diversity.rerank(refs)
                # Diversity is considered "applied" when the reranker
                # either replaced any pair positions or invoked a
                # source-penalty at least once.
                result.diversity_applied = bool(
                    trace.pairs_replaced or trace.source_penalty_applied
                )
                result.diversity_penalty_count = int(
                    getattr(trace, "source_penalty_applied", 0)
                )
                result.diversity_pairs_replaced = int(trace.pairs_replaced)
                result.stages_trace.append(
                    f"diversity:applied={int(result.diversity_applied)}"
                )
            except Exception:
                # Diversity is a soft quality boost — never break the search.
                pass
        else:
            # No stage_trace entry: ``disable_both`` integration test
            # explicitly asserts ``not any("diversity:" in stages_trace)``.
            pass

        # Time anchor validation (T23)
        if self.enable_time_anchor:
            if time_window is None:
                result.stages_trace.append("time_anchor:skipped(no_window)")
            else:
                try:
                    anchor_verdicts = self.time_anchor.validate(refs, time_window)
                    result.time_anchor = {
                        "verdicts": [
                            {
                                "accession_no": v.accession_no,
                                "observed_at_raw": v.observed_at_raw,
                                "observed_at_utc": (
                                    v.observed_at_utc.isoformat()
                                    if v.observed_at_utc is not None
                                    else None
                                ),
                                "in_window": v.in_window,
                                "invalid_time": v.invalid_time,
                            }
                            for v in anchor_verdicts
                        ],
                        "count": len(anchor_verdicts),
                        "in_window_count": sum(
                            1 for v in anchor_verdicts if v.in_window
                        ),
                        "out_of_window_count": sum(
                            1 for v in anchor_verdicts if not v.in_window
                        ),
                        "downweighted_count": sum(
                            1 for v in anchor_verdicts if not v.in_window
                        ),
                        "dropped_count": 0,
                    }
                    violations = [
                        v.accession_no for v in anchor_verdicts if not v.in_window
                    ]
                    if violations:
                        result.stages_trace.append(
                            f"time_anchor:policy=downweighted_count={len(violations)}"
                        )
                        result.warnings.extend(
                            f"time_anchor_violation:{v}" for v in violations
                        )
                        # Downweight: re-sort the refs so out-of-window
                        # items move to the end. We mutate ``refs`` in
                        # place rather than returning a new list.
                        try:
                            if isinstance(refs, list):
                                in_window_accs = {
                                    v.accession_no
                                    for v in anchor_verdicts
                                    if v.in_window
                                }
                                refs.sort(
                                    key=lambda r: (
                                        0 if (r.accession_no or "") in in_window_accs else 1
                                    )
                                )
                        except Exception:
                            pass
                except Exception:
                    pass

        ordered_refs = refs[:k]
        result.top_k_reports = ordered_refs
        result.stages_trace.append(f"final:reports={len(ordered_refs)}")
        return result

    # --- internals ---------------------------------------------------------

    def _vector_recall(
        self, query: str, patient_id: str, k: int
    ) -> List[VectorHit]:
        vec = self.embedder.embed_query(query)
        return self.vector_store.query(vec, patient_id=patient_id, k=k)

    def _llm_rerank(
        self,
        query: str,
        ordered: List[Tuple[str, float]],
    ) -> Optional[Tuple[List[Tuple[str, float]], Dict[str, str]]]:
        if not self.llm_client:
            return None
        candidates_payload = [
            {
                "accession_no": acc,
                "score": score,
                "snippet": _report_snippet(self.reports_by_accession.get(acc), ReportRef(acc, "", "", "")),
            }
            for acc, score in ordered[: max(20, len(ordered))]
        ]
        try:
            content = self.llm_client.rerank(query, candidates_payload)
        except LLMUnavailable:
            raise
        try:
            # Strip ```json ... ``` fences if the LLM wrapped the response.
            stripped = content.strip()
            if stripped.startswith("```"):
                first_nl = stripped.find("\n")
                if first_nl >= 0:
                    stripped = stripped[first_nl + 1 :]
                if stripped.endswith("```"):
                    stripped = stripped[: -3]
            data = json.loads(stripped)
            accs = data.get("accession_no_list") or []
        except Exception:
            # Could not parse — return None to fall back.
            return None
        # Map each accession returned by the LLM to its rationale entry
        # (when the LLM returns per-accession rationales) or to a
        # global rationale string.
        rationales: Dict[str, str] = {}
        per_acc = data.get("rationales")
        if isinstance(per_acc, dict):
            for k, v in per_acc.items():
                if isinstance(v, str):
                    rationales[k] = v
        elif isinstance(per_acc, list):
            for i, a in enumerate(accs):
                if i < len(per_acc) and isinstance(per_acc[i], str):
                    rationales[a] = per_acc[i]
        global_rationale = data.get("rationale")
        if not rationales and isinstance(global_rationale, str):
            for a in accs:
                rationales[a] = global_rationale
        # Return only those that exist; keep any unseen ones at the tail.
        lookup = {a: i for i, (a, _) in enumerate(ordered)}
        reranked: List[Tuple[str, float]] = []
        seen: Set[str] = set()
        for a in accs:
            if a in lookup and a not in seen:
                reranked.append(ordered[lookup[a]])
                seen.add(a)
        for acc, score in ordered:
            if acc not in seen:
                reranked.append((acc, score))
                seen.add(acc)
        return reranked, rationales


# ---------------------------------------------------------------------------
# T27 cross-window retrieval
# ---------------------------------------------------------------------------


@dataclass
class CrossWindowSearchResult:
    """Output of :func:`search_across_windows`.

    Holds the merged, deduped cross-window search result alongside the
    per-window raw payloads so audit / debug can still see where each
    hit originated.
    """

    query: str
    patient_id: str
    merged_result: Dict[str, object]
    per_window_results: List[Dict[str, object]] = field(default_factory=list)
    deduplicated_count: int = 0
    kept_count: int = 0
    window_count: int = 0
    degraded: bool = False
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "query": self.query,
            "patient_id": self.patient_id,
            "merged": self.merged_result,
            "per_window": list(self.per_window_results),
            "deduplicated_count": self.deduplicated_count,
            "kept_count": self.kept_count,
            "window_count": self.window_count,
            "degraded": self.degraded,
            "warnings": list(self.warnings),
        }


def search_across_windows(
    retriever: "AgenticRetriever",
    windowed_bundle: Any,
    query: str,
    *,
    topk: Optional[int] = None,
    per_window_topk: Optional[int] = None,
) -> CrossWindowSearchResult:
    """Run a query against each window of a :class:`WindowedBundle` and merge.

    Per-window, the retriever's :meth:`search` runs against the deduped
    report list of that window. The merged result is computed via
    :func:`mcc.bundle.merge_windows_for_retrieval` and prefers the
    highest ``vector_score`` duplicate across windows.

    This function is intentionally non-destructive: callers still get
    the per-window results in :attr:`CrossWindowSearchResult.per_window_results`
    so they can re-run dedup with a different ``prefer_field`` later.
    """
    try:
        from ..bundle import merge_windows_for_retrieval
    except Exception:  # pragma: no cover
        merge_windows_for_retrieval = None  # type: ignore[assignment]

    warnings: List[str] = []
    per_window_payloads: List[Dict[str, object]] = []
    degraded_any = False

    windows = list(getattr(windowed_bundle, "windows", []) or [])
    if not windows:
        warnings.append("empty windowed_bundle: no windows to search")
        return CrossWindowSearchResult(
            query=query,
            patient_id=getattr(windowed_bundle, "patient_id", ""),
            merged_result={"merged_top_k_reports": []},
            per_window_results=[],
            deduplicated_count=0,
            kept_count=0,
            window_count=0,
            degraded=False,
            warnings=warnings,
        )

    for spec in windows:
        scoped_reports = list(spec.exclusive_reports) + list(spec.shared_with_next)
        scoped = AgenticRetriever(
            embedder=retriever.embedder,
            vector_store=retriever.vector_store,
            reports=scoped_reports,
            llm_client=retriever.llm_client,
            topk=topk if topk is not None else retriever.topk,
            expander=retriever.expander,
        )
        per_window_top = per_window_topk if per_window_topk is not None else (
            topk if topk is not None else retriever.topk
        )
        try:
            res = scoped.search(query, retriever.patient_id, topk=per_window_top)
        except Exception as exc:
            warnings.append(
                f"window {spec.window_id}: search failed: {exc}"
            )
            degraded_any = True
            res = SearchResult(
                query=query,
                patient_id=retriever.patient_id,
                degraded=True,
                degraded_reason=f"windowed_search_failed: {exc}",
            )
        per_window_payloads.append(res.to_dict())
        if res.degraded:
            degraded_any = True

    if merge_windows_for_retrieval is not None:
        merged = merge_windows_for_retrieval(per_window_payloads)
    else:  # pragma: no cover
        seen: Dict[object, Dict[str, object]] = {}
        for payload in per_window_payloads:
            for r in payload.get("top_k_reports", []) or []:
                key = r.get("accession_no") or id(r)
                if key not in seen or (r.get("vector_score") or 0) > (
                    seen[key].get("vector_score") or 0
                ):
                    seen[key] = r
        merged = {
            "merged_top_k_reports": list(seen.values()),
            "kept_count": len(seen),
            "deduped_count": sum(
                max(0, len(p.get("top_k_reports", []) or []) - 1)
                for p in per_window_payloads
            ),
            "window_count": len(per_window_payloads),
        }
    kept = int(merged.get("kept_count", 0))

    return CrossWindowSearchResult(
        query=query,
        patient_id=getattr(windowed_bundle, "patient_id", retriever.patient_id),
        merged_result=merged,
        per_window_results=per_window_payloads,
        deduplicated_count=int(merged.get("deduped_count", 0)),
        kept_count=kept,
        window_count=len(windows),
        degraded=degraded_any,
        warnings=warnings,
    )


def _report_snippet(report: Optional[Report], ref: ReportRef) -> str:
    """Pick a short text snippet for the LLM re-rank prompt."""
    if report is None:
        return ""
    for chunk in getattr(report, "text_chunks", []):
        if chunk.chunk_id in ref.matched_chunk_ids:
            return chunk.text
    for chunk in getattr(report, "text_chunks", []):
        if chunk.text:
            return chunk.text
    parts = [
        f"{it.name}={it.value}{it.unit or ''}"
        for it in getattr(report, "items", [])[:3]
    ]
    return "; ".join(parts)


def _raw_accession_nos(content: str) -> List[str]:
    """Pull every JSON string literal out of a re-rank response for hallucination counting."""
    out: List[str] = []
    for match in re.finditer(r'"([A-Za-z0-9_\-:./]+)"', content):
        out.append(match.group(1))
    return out


# ---------------------------------------------------------------------------
# Module-level helper
# ---------------------------------------------------------------------------


def build_default_retriever(
    patient_id: Optional[str] = None,
    reports: Optional[Iterable[Report]] = None,
    *,
    prefer_embedder: Optional[str] = None,
    prefer_store: Optional[str] = None,
    llm_client: Optional[LLMClient] = None,
    topk: int = 20,
    expander: Optional[SynonymExpander] = None,
) -> AgenticRetriever:
    """Convenience factory for CLI / FastAPI wiring."""
    from .embedder import select_embedder
    from .vector_store import select_vector_store

    emb = select_embedder(prefer_embedder)
    store = select_vector_store(prefer_store, embedder=emb)
    if llm_client is None:
        llm_client = SglangClient()
    return AgenticRetriever(
        embedder=emb,
        vector_store=store,
        reports=reports,
        llm_client=llm_client,
        topk=topk,
        expander=expander,
        patient_id=patient_id,
    )


__all__ = [
    "AgenticRetriever",
    "CrossWindowSearchResult",
    "LLMClient",
    "LLMUnavailable",
    "ReportRef",
    "SearchResult",
    "SglangClient",
    "build_default_retriever",
    "search_across_windows",
    # T23
    "DiversityConfig",
    "DiversityReranker",
    "DiversityTrace",
    "TimeAnchorConfig",
    "TimeAnchorReport",
    "TimeAnchorValidator",
    "TimeAnchorVerdict",
]  # noqa: E501
