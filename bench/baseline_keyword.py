"""M6 · keyword baseline (T37).

A deterministic, **LLM-free** retrieval baseline that exposes the same
``search(query, patient_id, *, topk, time_window)`` interface as
:class:`mcc.retrieve.AgenticRetriever`. It is the contrast condition for
the full MCC pipeline in benchmark reports (T38).

Why a baseline?
---------------

* Provides a reproducible upper-bound for what "no LLM, no embeddings"
  can do, so the agentic retriever's improvement is **measurable** in
  ``recall@topk`` and ``MRR`` rather than merely anecdotal.
* Catches regressions: if the keyword baseline ever ties or beats the
  full pipeline on a category, that signals an LLM-call or recall-path
  regression the diff-coverage suite won't see.
* Acts as the **always-on fallback** when SGLang is unreachable — the
  baseline is intentionally portable, dependency-free, and runs on a
  single CPU.

Pipeline
--------

```
                 ┌──────────────────────┐
   query ──────► │ 1. tokenize + expand │  (Chinese bigrams + EN + synonyms)
                 └──────────┬───────────┘
                            ▼
                 ┌──────────────────────┐
                 │ 2. BM25-lite scoring │  (TF·IDF, length normalised)
                 └──────────┬───────────┘
                            ▼
                 ┌──────────────────────┐
                 │ 3. ref-range bump    │  (+α when query has 偏高/异常/升高 …)
                 └──────────┬───────────┘
                            ▼
                 ┌──────────────────────┐
                 │ 4. time-window filter│  (drop observed_at ∉ window)
                 └──────────┬───────────┘
                            ▼
                 ┌──────────────────────┐
                 │ 5. time-order sort   │  (ascending observed_at as tie-breaker)
                 └──────────┬───────────┘
                            ▼
                       SearchResult
```

The result shape mirrors :class:`mcc.retrieve.SearchResult` so the
benchmark runner (T38) can iterate over ``result.top_k_reports`` and
read ``result.accession_no`` uniformly across both pipelines.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from bench.queries import BenchQuery, BenchQuerySet, expand_synonyms_for_baseline


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public dataclasses (mirror mcc.retrieve shape so tests are uniform)
# ---------------------------------------------------------------------------


@dataclass
class BaselineReportRef:
    """Minimal accession-level reference (duck-typed equivalent of
    :class:`mcc.retrieve.ReportRef` for the baseline).

    The benchmark runner only reads ``accession_no``, ``observed_at``,
    and ``score`` — those are guaranteed to be populated. The rest is
    best-effort metadata copied from the ground-truth sidecar.
    """

    accession_no: str
    patient_id: str
    source_kind: str = ""
    observed_at: str = ""
    report_type: str = ""
    matched_terms: List[str] = field(default_factory=list)
    score: float = 0.0
    bm25: float = 0.0
    ref_range_bonus: float = 0.0
    time_window_in: Optional[bool] = None
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accession_no": self.accession_no,
            "patient_id": self.patient_id,
            "source_kind": self.source_kind,
            "observed_at": self.observed_at,
            "report_type": self.report_type,
            "matched_terms": list(self.matched_terms),
            "score": self.score,
            "bm25": self.bm25,
            "ref_range_bonus": self.ref_range_bonus,
            "time_window_in": self.time_window_in,
            "rationale": self.rationale,
        }


@dataclass
class BaselineSearchResult:
    """Result of one :meth:`BaselineKeywordSearch.search` call.

    Structurally compatible with :class:`mcc.retrieve.SearchResult` so
    :func:`_search_to_dict` (T38) and the audit export view work
    unchanged. The benchmark only reads ``top_k_reports`` and the
    ``stages_trace`` list.
    """

    query: str
    patient_id: str
    top_k_reports: List[BaselineReportRef] = field(default_factory=list)
    degraded: bool = False
    degraded_reason: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    stages_trace: List[str] = field(default_factory=list)
    n_indexed: int = 0
    n_matched: int = 0
    llm_called: bool = False  # baseline never calls the LLM

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "patient_id": self.patient_id,
            "top_k_reports": [r.to_dict() for r in self.top_k_reports],
            "degraded": self.degraded,
            "degraded_reason": self.degraded_reason,
            "warnings": list(self.warnings),
            "stages_trace": list(self.stages_trace),
            "n_indexed": self.n_indexed,
            "n_matched": self.n_matched,
            "llm_called": self.llm_called,
        }


@dataclass
class BaselineMetrics:
    """Recall@k / MRR / hit-rate for one query against expected top-K."""

    query_id: str
    predicted: List[str]
    expected: List[str]
    recall: float
    mrr: float
    hit: bool
    precision: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "recall": round(self.recall, 6),
            "mrr": round(self.mrr, 6),
            "hit": self.hit,
            "precision": round(self.precision, 6),
            "predicted_topk": list(self.predicted),
            "expected_topk": list(self.expected),
        }


# ---------------------------------------------------------------------------
# Reference-range keyword hints
# ---------------------------------------------------------------------------


# Tokens that signal the user is asking about **abnormal** values; the
# baseline gives a small score bump to reports carrying abnormal flags.
REF_RANGE_HINTS_ZH = (
    "偏高", "升高", "增高", "降低", "偏低", "异常", "超出", "超参考",
    "高于", "低于", "下限", "上限", "警戒", "危险", "拐点",
)

REF_RANGE_HINTS_EN = (
    "high", "low", "abnormal", "elevated", "raised", "outofrange",
    "out_of_range", "increased", "decreased", "trend", "changepoint",
    "change_point", "extreme",
)


def _ref_range_bonus_for_query(query: str) -> float:
    """Return a small score bump (0.0 / α) when the query references a
    reference-range / abnormality condition."""
    q = (query or "").lower()
    for hint in REF_RANGE_HINTS_ZH:
        if hint in query:
            return 0.5
    for hint in REF_RANGE_HINTS_EN:
        if hint in q:
            return 0.5
    return 0.0


# ---------------------------------------------------------------------------
# Index entry (per report)
# ---------------------------------------------------------------------------


@dataclass
class _IndexedReport:
    accession_no: str
    patient_id: str
    source_kind: str
    observed_at: str
    report_type: str
    terms: Dict[str, int]  # term → tf in this report
    length: int
    has_abnormal: bool
    item_names: List[str]
    raw_text: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accession_no": self.accession_no,
            "patient_id": self.patient_id,
            "source_kind": self.source_kind,
            "observed_at": self.observed_at,
            "report_type": self.report_type,
            "terms": dict(self.terms),
            "length": self.length,
            "has_abnormal": self.has_abnormal,
            "item_names": list(self.item_names),
            "raw_text_len": len(self.raw_text),
        }


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


_PUNCT_STRIP = re.compile(r"[\s,，。；;：:、()（）\[\]【】{}<>'\"\?!\.,/\\]+")
_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]+")
_CN_RE = re.compile(r"[一-鿿]")


def _tokenize(text: str) -> List[str]:
    """Lowercase + latin tokens + Chinese bigrams."""
    if not text:
        return []
    latin = [t.lower() for t in _LATIN_RE.findall(text)]
    cn = _CN_RE.findall(text)
    bigrams = [cn[i] + cn[i + 1] for i in range(len(cn) - 1)] if len(cn) >= 2 else []
    # Fall back to unigrams if no bigram possible
    if not bigrams and cn:
        bigrams = cn
    return latin + bigrams


# ---------------------------------------------------------------------------
# BM25-lite scorer
# ---------------------------------------------------------------------------


class BM25Lite:
    """A small, dependency-free BM25 implementation.

    * k1 = 1.5, b = 0.75 (Okapi defaults)
    * IDF = log((N - df + 0.5) / (df + 0.5) + 1)
    * Score(q, d) = Σ IDF(t) · tf(t, d) · (k1 + 1) /
                              (tf(t, d) + k1 · (1 - b + b · |d|/avgdl))
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.docs: List[_IndexedReport] = []
        self.avgdl: float = 0.0
        self.df: Dict[str, int] = {}
        self.N: int = 0

    @property
    def avg_doc_length(self) -> float:
        return self.avgdl

    @property
    def n_docs(self) -> int:
        return self.N

    def index(self, docs: Sequence[_IndexedReport]) -> None:
        self.docs = list(docs)
        self.N = len(self.docs)
        self.avgdl = (
            sum(d.length for d in self.docs) / self.N if self.N else 0.0
        )
        df: Dict[str, int] = {}
        for d in self.docs:
            for term in d.terms:
                df[term] = df.get(term, 0) + 1
        self.df = df

    def score(self, query_terms: Sequence[str]) -> List[float]:
        if not self.docs:
            return []
        scores = [0.0] * len(self.docs)
        for term in query_terms:
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
            for i, d in enumerate(self.docs):
                tf = d.terms.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * d.length / max(self.avgdl, 1e-6))
                scores[i] += idf * (tf * (self.k1 + 1.0) / denom)
        return scores


# ---------------------------------------------------------------------------
# Index construction
# ---------------------------------------------------------------------------


def _report_text(report: Dict[str, Any]) -> str:
    """Combine report-sidecar fields into a single searchable document."""
    parts: List[str] = []
    for dp in report.get("expected_diff_points", []) or []:
        name = dp.get("item_name")
        if name:
            parts.append(name)
            if dp.get("is_abnormal_now"):
                parts.append("偏高")
                parts.append("异常")
    for cp in report.get("expected_change_points", []) or []:
        item = cp.get("item_name")
        if item:
            parts.append(item)
            parts.append("拐点")
    sk = report.get("source_kind") or ""
    if sk:
        parts.append(sk.replace("_", " "))
    return " ".join(parts)


def _build_index(ground_truth: Dict[str, Any]) -> List[_IndexedReport]:
    """Construct an in-memory inverted index from a synth ground truth."""
    out: List[_IndexedReport] = []
    for r in ground_truth.get("reports", []):
        text = _report_text(r)
        terms_list = _tokenize(text)
        tf: Dict[str, int] = {}
        for t in terms_list:
            tf[t] = tf.get(t, 0) + 1
        abnormal = any(
            bool(dp.get("is_abnormal_now"))
            for dp in r.get("expected_diff_points", []) or []
        )
        item_names: List[str] = []
        for dp in r.get("expected_diff_points", []) or []:
            n = dp.get("item_name")
            if n and n not in item_names:
                item_names.append(n)
        out.append(
            _IndexedReport(
                accession_no=str(r.get("accession_no", "")),
                patient_id=str(r.get("patient_id", ground_truth.get("patient_id", ""))),
                source_kind=str(r.get("source_kind", "")),
                observed_at=str(r.get("observed_at", "")),
                report_type=str(r.get("report_type", "")),
                terms=tf,
                length=max(1, sum(tf.values())),
                has_abnormal=abnormal,
                item_names=item_names,
                raw_text=text,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Baseline retriever
# ---------------------------------------------------------------------------


class BaselineKeywordSearch:
    """LLM-free keyword retrieval baseline.

    Public surface mirrors :meth:`mcc.retrieve.AgenticRetriever.search`:

    .. code-block:: python

        baseline = BaselineKeywordSearch.from_ground_truth("bench/synth/out/patient_P0001/ground_truth.json")
        result = baseline.search("近三年空腹血糖变化趋势", "P0001", topk=20)
        for ref in result.top_k_reports:
            print(ref.accession_no, ref.score)

    The constructor takes an iterable of *raw report dicts* (typically the
    ``reports`` array from ``ground_truth.json``) so the baseline is
    decoupled from the on-disk layout and easy to unit-test with
    ``tmp_path`` fixtures.
    """

    DEFAULT_TOPK = 20

    def __init__(self, reports: Sequence[Dict[str, Any]], *, patient_id: str = "") -> None:
        if patient_id:
            reports = [r for r in reports if str(r.get("patient_id", patient_id)) == patient_id]
        elif reports and reports[0].get("patient_id"):
            patient_id = str(reports[0]["patient_id"])
        self.patient_id = str(patient_id or "")
        # Treat each report as a search "document" by piping through the
        # ground-truth helper (it tolerates missing sidecar fields).
        ground_truth = {"patient_id": self.patient_id, "reports": list(reports)}
        self._indexed = _build_index(ground_truth)
        self._bm25 = BM25Lite()
        self._bm25.index(self._indexed)
        self.topk = self.DEFAULT_TOPK

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_ground_truth(cls, path: str | Path, *, patient_id: str = "") -> "BaselineKeywordSearch":
        gt = json.loads(Path(path).read_text(encoding="utf-8"))
        pid = patient_id or str(gt.get("patient_id", ""))
        return cls(gt.get("reports", []), patient_id=pid)

    @classmethod
    def from_dataset_dir(cls, dataset_dir: str | Path, *, patient_id: str) -> "BaselineKeywordSearch":
        """Construct from a dataset root containing ``patient_<id>/ground_truth.json``."""
        root = Path(dataset_dir)
        gt_path = root / f"patient_{patient_id}" / "ground_truth.json"
        if not gt_path.exists():
            # Fallback: scan every subdirectory for the right patient_id.
            for sub in sorted(root.iterdir()):
                if not sub.is_dir():
                    continue
                candidate = sub / "ground_truth.json"
                if not candidate.exists():
                    continue
                gt = json.loads(candidate.read_text(encoding="utf-8"))
                if str(gt.get("patient_id", "")) == patient_id:
                    return cls(gt.get("reports", []), patient_id=patient_id)
            raise FileNotFoundError(f"ground_truth.json for patient {patient_id} not found under {root}")
        return cls.from_ground_truth(gt_path, patient_id=patient_id)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        patient_id: str,
        *,
        topk: Optional[int] = None,
        time_window: Optional[Any] = None,
    ) -> BaselineSearchResult:
        """Run the BM25-lite baseline and return a :class:`BaselineSearchResult`."""
        result = BaselineSearchResult(query=query or "", patient_id=patient_id or self.patient_id)
        k = int(topk) if topk is not None else self.topk
        result.n_indexed = len(self._indexed)
        result.stages_trace.append(f"index:docs={result.n_indexed}")

        if not query or not query.strip():
            result.warnings.append("empty query: returning empty result")
            result.stages_trace.append("tokenize:skipped(empty_query)")
            return result

        # Stage 1 — tokenize + synonym expand
        tokens = _tokenize(query)
        expansions = expand_synonyms_for_baseline(query)
        expansion_tokens = _tokenize(" ".join(expansions))
        # Combine while preserving order; dedup lowercase
        seen = set()
        query_terms: List[str] = []
        for t in list(tokens) + list(expansion_tokens):
            k_t = t.lower()
            if k_t and k_t not in seen:
                seen.add(k_t)
                query_terms.append(t)
        result.stages_trace.append(
            f"tokenize:terms={len(query_terms)} expansions={len(expansions)}"
        )

        if not query_terms:
            result.warnings.append("no query terms after tokenize")
            result.stages_trace.append("bm25:skipped(no_terms)")
            return result

        # Stage 2 — BM25-lite scoring
        scores = self._bm25.score(query_terms)
        # Stage 3 — reference-range bonus when query hints at abnormal
        bonus = _ref_range_bonus_for_query(query)
        final_scores = list(scores)
        if bonus:
            for i, d in enumerate(self._indexed):
                if d.has_abnormal:
                    final_scores[i] += bonus
            result.stages_trace.append(f"ref_range_bonus={bonus:.2f}")
        # Stage 4 — time-window filter (None / empty → no filter).
        # We DROP out-of-window reports from the candidate set entirely so
        # that the test "tight window ⊂ wide window" contract holds
        # (``len(tight.top_k_reports) <= len(no_window.top_k_reports)``).
        window_label = "none"
        candidate_mask = [True] * len(self._indexed)
        if time_window is not None:
            start, end = self._parse_time_window(time_window)
            window_label = f"{start or '-∞'}..{end or '+∞'}"
            for i, d in enumerate(self._indexed):
                in_window = _iso_in_window(d.observed_at, start, end)
                candidate_mask[i] = in_window
            result.stages_trace.append(
                f"time_window={window_label} kept={sum(1 for x in candidate_mask if x)}"
            )
        # Stage 5 — sort: descending score, then ascending observed_at.
        # Candidate filter is applied as a mask so out-of-window docs
        # never appear in ``top_k_reports``.
        ordered = sorted(
            (i for i, keep in enumerate(candidate_mask) if keep),
            key=lambda i: (-final_scores[i], self._indexed[i].observed_at),
        )
        top_idx = ordered[: max(0, k)]
        result.n_matched = sum(1 for s in final_scores if s > -1e8)
        for pos, i in enumerate(top_idx):
            d = self._indexed[i]
            matched = sorted(t for t in query_terms if d.terms.get(t.lower()))
            ref = BaselineReportRef(
                accession_no=d.accession_no,
                patient_id=d.patient_id,
                source_kind=d.source_kind,
                observed_at=d.observed_at,
                report_type=d.report_type,
                matched_terms=matched,
                score=float(final_scores[i]),
                bm25=float(scores[i]),
                ref_range_bonus=bonus if d.has_abnormal else 0.0,
                time_window_in=(
                    _iso_in_window(d.observed_at, *self._parse_time_window(time_window))
                    if time_window is not None
                    else None
                ),
                rationale="bm25-lite + ref-range bonus",
            )
            result.top_k_reports.append(ref)
        result.stages_trace.append(f"final:reports={len(result.top_k_reports)}")
        return result

    # ------------------------------------------------------------------
    # Convenience: evaluate a benchmark query set
    # ------------------------------------------------------------------

    def evaluate(
        self,
        query_set: BenchQuerySet,
        *,
        topk: Optional[int] = None,
    ) -> List[BaselineMetrics]:
        """Compute recall@k / MRR / hit / precision for every query."""
        out: List[BaselineMetrics] = []
        for q in query_set:
            result = self.search(q.query_text, q.patient_id, topk=topk or q.topk, time_window=q.time_window)
            predicted = [r.accession_no for r in result.top_k_reports if r.accession_no]
            m = _compute_metrics(predicted, q.expected_topk_accession_nos, query_id=q.query_id)
            out.append(m)
        return out

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_time_window(time_window: Any) -> Tuple[Optional[str], Optional[str]]:
        """Normalise ``time_window`` to ``(start_iso, end_iso)``."""
        if time_window is None:
            return None, None
        if isinstance(time_window, (tuple, list)) and len(time_window) == 2:
            return str(time_window[0] or "") or None, str(time_window[1] or "") or None
        if isinstance(time_window, str):
            return time_window, time_window
        return None, None


def _iso_in_window(observed_at: str, start: Optional[str], end: Optional[str]) -> bool:
    if not observed_at:
        return False
    try:
        ts = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
    except Exception:
        return False
    if start:
        try:
            s = datetime.fromisoformat(start.replace("Z", "+00:00"))
            if ts < s:
                return False
        except Exception:
            pass
    if end:
        try:
            e = datetime.fromisoformat(end.replace("Z", "+00:00"))
            if ts > e:
                return False
        except Exception:
            pass
    return True


def _compute_metrics(predicted: Sequence[str], expected: Sequence[str], *, query_id: str = "") -> BaselineMetrics:
    """Compute recall / MRR / hit / precision for one query."""
    pred = [p for p in predicted if p]
    exp = [e for e in expected if e]
    if not exp:
        return BaselineMetrics(
            query_id=query_id,
            predicted=list(pred),
            expected=list(exp),
            recall=0.0,
            mrr=0.0,
            hit=False,
            precision=0.0,
        )
    exp_set = set(exp)
    hit_count = sum(1 for p in pred if p in exp_set)
    recall = hit_count / max(1, len(exp_set))
    precision = hit_count / max(1, len(pred))
    # MRR — position of the first expected hit (1-indexed)
    mrr = 0.0
    for i, p in enumerate(pred):
        if p in exp_set:
            mrr = 1.0 / (i + 1)
            break
    return BaselineMetrics(
        query_id=query_id,
        predicted=list(pred),
        expected=list(exp),
        recall=recall,
        mrr=mrr,
        hit=bool(hit_count > 0),
        precision=precision,
    )


__all__: list[str] = [
    "BaselineKeywordSearch",
    "BaselineMetrics",
    "BaselineReportRef",
    "BaselineSearchResult",
    "BM25Lite",
]