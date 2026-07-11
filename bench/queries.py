"""M6 · benchmark query set (T37, paired with :mod:`bench.baseline_keyword`).

Defines :class:`BenchQuery` (a single clinical benchmark question) and
:class:`BenchQuerySet` (a deterministic set of ≥10 queries used by
:mod:`bench.run_benchmark` and the ``BaselineKeywordSearch`` smoke tests).

Each query carries:

* ``query_id``           — stable kebab-case slug used as JSON key.
* ``category``           — one of ``time_window`` / ``multi_item`` / ``trend``
                           / ``find`` / ``abnormal`` / ``change_point``.
* ``query_text``         — the natural-language question asked of the system.
* ``patient_id``         — which patient's reports to search.
* ``items``              — canonical item names (e.g. ``空腹血糖``) the
                           benchmark expects to surface.
* ``time_window``        — optional ``(start_iso, end_iso)`` tuple.
* ``op``                 — query op (e.g. ``trend_diff``, ``find_abnormal``).
* ``expected_topk_accession_nos``
                         — list of accession_no values the full MCC
                           pipeline is expected to surface in ``top_k``.
                           Derived from :file:`ground_truth.json` written
                           by :mod:`bench.synth.generator` (T36).
* ``expected_min_recall`` — minimum recall@topk the baseline must hit
                           (typically low — the baseline is intentionally
                           weaker than the full agentic retriever).
* ``notes``              — free-form context for humans / docs.

``BenchQuerySet.derive_expected_from_ground_truth(ground_truth_path)`` is
a thin helper that builds the expected ``accession_no`` list from the
synth sidecars; it lets the benchmark author upgrade queries without
hand-counting accession numbers when the synth seed changes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Canonical Chinese / English item names used by the benchmark queries.
# Mirrors :mod:`src.mcc.config.terminology` but kept as a frozen literal
# here so the benchmark is self-contained (doesn't require runtime config
# files to load).
_CANONICAL_ITEMS: Dict[str, List[str]] = {
    "空腹血糖": ["空腹血糖", "FPG", "葡萄糖", "GLU"],
    "糖化血红蛋白": ["糖化血红蛋白", "HbA1c", "HbA1C"],
    "血红蛋白": ["血红蛋白", "Hb", "HGB"],
    "血小板计数": ["血小板计数", "PLT"],
    "白细胞计数": ["白细胞计数", "WBC"],
    "肌酐": ["肌酐", "Cr", "CREA"],
    "尿素氮": ["尿素氮", "BUN"],
    "总胆固醇": ["总胆固醇", "TC", "CHOL"],
    "甘油三酯": ["甘油三酯", "TG", "TRIG"],
    "丙氨酸氨基转移酶": ["丙氨酸氨基转移酶", "ALT"],
    "天门冬氨酸氨基转移酶": ["天门冬氨酸氨基转移酶", "AST"],
}


def _iso_in_window(observed_at: str, start: Optional[str], end: Optional[str]) -> bool:
    """Inclusive ``[start, end]`` window check on ISO8601 timestamps."""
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


def _items_match(query_items: Sequence[str], report_items: Iterable[str]) -> bool:
    """Return True iff any canonical item in ``query_items`` overlaps
    with any token in ``report_items`` (case-insensitive substring match)."""
    if not query_items or not report_items:
        return False
    qset = {str(q).strip().lower() for q in query_items if q}
    rset = {str(r).strip().lower() for r in report_items if r}
    if not qset or not rset:
        return False
    for q in qset:
        for r in rset:
            if q == r or q in r or r in q:
                return True
    return False


# ---------------------------------------------------------------------------
# Query dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchQuery:
    """One clinical benchmark question.

    See module docstring for field semantics.
    """

    query_id: str
    category: str
    query_text: str
    patient_id: str
    items: List[str] = field(default_factory=list)
    time_window: Optional[Tuple[str, str]] = None
    op: str = "trend_diff"
    expected_topk_accession_nos: List[str] = field(default_factory=list)
    expected_min_recall: float = 0.0
    topk: int = 20
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # tuple → list for JSON friendliness
        if d.get("time_window"):
            d["time_window"] = list(d["time_window"])
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchQuery":
        tw = data.get("time_window")
        if isinstance(tw, (list, tuple)) and len(tw) == 2:
            tw_t = (str(tw[0]), str(tw[1]))
        else:
            tw_t = None
        return cls(
            query_id=data["query_id"],
            category=data["category"],
            query_text=data["query_text"],
            patient_id=data["patient_id"],
            items=list(data.get("items", [])),
            time_window=tw_t,
            op=data.get("op", "trend_diff"),
            expected_topk_accession_nos=list(data.get("expected_topk_accession_nos", [])),
            expected_min_recall=float(data.get("expected_min_recall", 0.0)),
            topk=int(data.get("topk", 20)),
            notes=data.get("notes", ""),
        )


# ---------------------------------------------------------------------------
# Query set
# ---------------------------------------------------------------------------


class BenchQuerySet:
    """A deterministic set of ≥10 clinical benchmark queries.

    The default set targets a synth dataset of 5 patients × 6 years with
    ~30+ reports each (see :mod:`bench.synth.generator`). It is the
    "small/standard" benchmark; T38 wraps it with a multi-scale runner.
    """

    DEFAULT_QUERIES: Tuple[Dict[str, Any], ...] = (
        # ── time-window ─────────────────────────────────────────────
        {
            "query_id": "fpg-trend-3y",
            "category": "time_window",
            "query_text": "近三年空腹血糖变化趋势",
            "items": ["空腹血糖"],
            "time_window": ("2022-07-11T00:00:00+00:00", "2025-07-11T23:59:59+00:00"),
            "op": "trend_diff",
            "expected_min_recall": 0.20,
            "notes": "近三年空腹血糖趋势；评估时间窗过滤能力",
        },
        {
            "query_id": "pacs-imaging-2y",
            "category": "time_window",
            "query_text": "近两年的影像检查（CT/胸片）",
            "items": ["CT", "影像", "胸片"],
            "time_window": ("2023-07-11T00:00:00+00:00", "2025-07-11T23:59:59+00:00"),
            "op": "find",
            "expected_min_recall": 0.20,
            "notes": "近两年 PACS 报告；评估时间窗 + 来源类型过滤",
        },
        # ── multi-item ──────────────────────────────────────────────
        {
            "query_id": "hba1c-fpg-sync",
            "category": "multi_item",
            "query_text": "糖化血红蛋白和空腹血糖同期对照",
            "items": ["糖化血红蛋白", "空腹血糖"],
            "op": "multi_item_sync",
            "expected_min_recall": 0.20,
            "notes": "跨指标同步；评估多关键词召回",
        },
        {
            "query_id": "liver-panel",
            "category": "multi_item",
            "query_text": "肝功能全套（ALT/AST/胆红素）异常",
            "items": ["丙氨酸氨基转移酶", "天门冬氨酸氨基转移酶"],
            "op": "find_abnormal",
            "expected_min_recall": 0.20,
            "notes": "肝功能多指标；评估跨 item 召回",
        },
        # ── trend ───────────────────────────────────────────────────
        {
            "query_id": "hba1c-trend",
            "category": "trend",
            "query_text": "糖化血红蛋白上升趋势",
            "items": ["糖化血红蛋白"],
            "op": "trend_diff",
            "expected_min_recall": 0.20,
            "notes": "长程 HbA1c 趋势；评估 item + 时间排序",
        },
        {
            "query_id": "tc-trend",
            "category": "trend",
            "query_text": "总胆固醇长期趋势",
            "items": ["总胆固醇"],
            "op": "trend_diff",
            "expected_min_recall": 0.20,
            "notes": "总胆固醇趋势；评估长程时序召回",
        },
        # ── find ────────────────────────────────────────────────────
        {
            "query_id": "plt-low",
            "category": "find",
            "query_text": "血小板计数最低的报告",
            "items": ["血小板计数"],
            "op": "find_extreme",
            "expected_min_recall": 0.20,
            "notes": "极值检索；评估 item + abnormal 关键词命中",
        },
        {
            "query_id": "crea-high",
            "category": "find",
            "query_text": "肌酐升高的报告",
            "items": ["肌酐"],
            "op": "find_abnormal",
            "expected_min_recall": 0.20,
            "notes": "肌酐异常检索",
        },
        # ── abnormal ────────────────────────────────────────────────
        {
            "query_id": "tg-abnormal",
            "category": "abnormal",
            "query_text": "甘油三酯超出参考范围的报告",
            "items": ["甘油三酯"],
            "op": "find_abnormal",
            "expected_min_recall": 0.20,
            "notes": "甘油三酯 abnormal 命中",
        },
        {
            "query_id": "wbc-abnormal",
            "category": "abnormal",
            "query_text": "白细胞计数异常的检验",
            "items": ["白细胞计数"],
            "op": "find_abnormal",
            "expected_min_recall": 0.20,
            "notes": "白细胞异常命中",
        },
        # ── change_point ────────────────────────────────────────────
        {
            "query_id": "hb-change-point",
            "category": "change_point",
            "query_text": "血红蛋白的拐点报告",
            "items": ["血红蛋白"],
            "op": "find_change_point",
            "expected_min_recall": 0.20,
            "notes": "Hb 拐点；评估 change_point 召回",
        },
    )

    def __init__(self, queries: Optional[Sequence[BenchQuery]] = None) -> None:
        self._queries: List[BenchQuery] = list(queries) if queries is not None else []

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def default(cls, patient_id: str = "P0001") -> "BenchQuerySet":
        """Build the canonical ≥10-query set for the default patient."""
        out: List[BenchQuery] = []
        for q in cls.DEFAULT_QUERIES:
            data = dict(q)
            data["patient_id"] = patient_id
            out.append(BenchQuery.from_dict(data))
        return cls(out)

    @classmethod
    def from_json(cls, path: str | Path) -> "BenchQuerySet":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, list):
            return cls([BenchQuery.from_dict(d) for d in data])
        if isinstance(data, dict) and "queries" in data:
            return cls([BenchQuery.from_dict(d) for d in data["queries"]])
        raise ValueError(f"unrecognised query file format: {path}")

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                [q.to_dict() for q in self._queries],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._queries)

    def __iter__(self):
        return iter(self._queries)

    def __getitem__(self, idx: int) -> BenchQuery:
        return self._queries[idx]

    def by_id(self, query_id: str) -> Optional[BenchQuery]:
        for q in self._queries:
            if q.query_id == query_id:
                return q
        return None

    def by_category(self, category: str) -> List[BenchQuery]:
        return [q for q in self._queries if q.category == category]

    # ------------------------------------------------------------------
    # Ground-truth derivation
    # ------------------------------------------------------------------

    @staticmethod
    def _report_items(report: Dict[str, Any]) -> List[str]:
        """Pull every item_name that the synth sidecar mentions for a report."""
        out: List[str] = []
        for dp in report.get("expected_diff_points", []) or []:
            name = dp.get("item_name")
            if name and name not in out:
                out.append(name)
        return out

    def derive_expected_from_ground_truth(
        self,
        ground_truth_path: str | Path,
        *,
        patient_id: Optional[str] = None,
        max_topk: int = 20,
    ) -> "BenchQuerySet":
        """Build / overwrite ``expected_topk_accession_nos`` for every query
        whose ``patient_id`` matches the ground truth file.

        A report matches a query when **any** of the query's ``items``
        appears in ``expected_diff_points`` for that report **and** (if a
        time window is set) the report's ``observed_at`` falls within it.
        The resulting accession list is sorted by ``observed_at`` ascending
        and capped to ``max_topk`` entries.

        This helper is intentionally simple — the baseline only needs a
        recall/MRR signal — and keeps the benchmark declarative: change
        the query text / items and the expected list updates automatically
        from the same synth sidecar used by the full pipeline.
        """
        gt_path = Path(ground_truth_path)
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_patient = gt.get("patient_id")
        target_patient = patient_id or gt_patient
        if not target_patient:
            raise ValueError("ground_truth.json missing patient_id")

        # Index synth reports by accession_no for O(1) lookups.
        reports = list(gt.get("reports", []))
        for q in self._queries:
            if q.patient_id != target_patient:
                continue
            matched: List[Tuple[str, str]] = []
            for r in reports:
                r_items = self._report_items(r)
                if not _items_match(q.items, r_items):
                    continue
                if not _iso_in_window(
                    r.get("observed_at", ""),
                    q.time_window[0] if q.time_window else None,
                    q.time_window[1] if q.time_window else None,
                ):
                    continue
                matched.append((r.get("accession_no", ""), r.get("observed_at", "")))
            # Sort by observed_at ascending; stable.
            matched.sort(key=lambda kv: kv[1] or "")
            expected = [acc for acc, _ in matched if acc]
            q_new = BenchQuery(
                query_id=q.query_id,
                category=q.category,
                query_text=q.query_text,
                patient_id=q.patient_id,
                items=list(q.items),
                time_window=q.time_window,
                op=q.op,
                expected_topk_accession_nos=expected[:max_topk],
                expected_min_recall=q.expected_min_recall,
                topk=q.topk,
                notes=q.notes,
            )
            # Replace the in-place query with the updated one.
            for idx, existing in enumerate(self._queries):
                if existing.query_id == q.query_id:
                    self._queries[idx] = q_new
                    break
        return self


# ---------------------------------------------------------------------------
# Convenience: token synonym map for baseline keyword normalization
# ---------------------------------------------------------------------------


# Built from the canonical item table; allows the baseline to treat
# "FPG" and "空腹血糖" as overlapping keywords.
_SYNONYM_MAP: Dict[str, List[str]] = {}
for canonical, alts in _CANONICAL_ITEMS.items():
    for term in alts:
        _SYNONYM_MAP.setdefault(term.lower(), []).append(canonical)


def expand_synonyms_for_baseline(query: str) -> List[str]:
    """Return a list of expanded keyword tokens for a benchmark query.

    Combines:
    * Chinese character bigrams (single characters are noisy; bigrams
      strike a balance between recall and precision).
    * Lower-cased English tokens.
    * Synonym expansions (e.g. ``FPG`` → ``空腹血糖``) from the canonical
      table.
    """
    if not query:
        return []
    # English word tokens
    eng = re.findall(r"[A-Za-z][A-Za-z0-9_]+", query)
    # Chinese chars (skip punctuation and spaces)
    cn = [ch for ch in query if "一" <= ch <= "鿿"]
    # Bigrams for Chinese
    cn_bigrams = [cn[i] + cn[i + 1] for i in range(len(cn) - 1)] if len(cn) >= 2 else cn

    # Synonyms
    expansions: List[str] = []
    for tok in list(eng) + cn_bigrams + cn:
        for canonical in _SYNONYM_MAP.get(tok.lower(), []):
            expansions.append(canonical)
            for bigram in ([canonical[i] + canonical[i + 1] for i in range(len(canonical) - 1)] if len(canonical) >= 2 else [canonical]):
                expansions.append(bigram)

    out: List[str] = []
    seen = set()
    for term in eng + cn_bigrams + cn + expansions:
        key = term.lower()
        if key and key not in seen:
            out.append(term)
            seen.add(key)
    return out


__all__: list[str] = [
    "BenchQuery",
    "BenchQuerySet",
    "expand_synonyms_for_baseline",
]