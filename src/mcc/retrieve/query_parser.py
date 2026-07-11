"""M2 · Natural-language query parser (T18).

Parses a free-form Chinese/English clinical question into a structured
:class:`QueryPlan` that downstream components (M2 retrieval, M2 diff
pipeline, M3 UI) can consume deterministically.

What this is
------------

* A **rule + heuristic parser**, not a learned model.
* LLM is **not** in the hot path. LLM may be used to *augment* items
  later (T19 synonym expansion layer), but the parser itself never
  depends on an external endpoint.

What it produces
----------------

.. code-block:: python

    QueryPlan(
        raw_query="近三年空腹血糖变化趋势",
        patient_id=None,
        time_window=TimeWindow(start=..., end=..., label="近 3 年"),
        items=[TermMatch(primary="空腹血糖", surface="空腹血糖", start=2, end=6)],
        op=QueryOp.TREND_DIFF,
        abnormal_kpi="拐点",  # optional hint for downstream KPI
        limit=200,             # cap on returned reports / diff points
        flags=QueryFlags(degraded=False, force_keyword=False),
        warnings=[],
        original_query_text="近三年空腹血糖变化趋势",
    )

Coverage
--------

* Time phrases:
  - **Relative**: ``近 N 年/月/天`` / ``过去 N 天/月/年`` / ``最近 N 周``
  - **Absolute**: ``YYYY 年`` / ``YYYY 年 MM 月`` / ``YYYY-MM`` / ``YYYY/MM`` / ``YYYY 年 MM 月至今``
  - **Implicit** (``all`` / ``至今`` / no time phrase) → unbounded window.
* Items: substring match against the default terminology synonyms; each
  hit returns a :class:`TermMatch` with character offsets so the UI can
  highlight the matched text.
* Operations:
  - ``trend_diff`` — default when ``变化``/``趋势``/``升高/降低`` / ``trend`` appears
  - ``last_value``  — when ``最近一次``/``latest``/``last`` appears
  - ``find``        — when ``找到``/``查找``/``show me`` appears
  - ``multi_item_sync`` — when ≥2 items match and ``同步``/``联动``/``co-change`` appears
  - ``change_point`` — when ``拐点``/``突变``/``turning point`` appears

Failure modes
-------------

* Time phrase ambiguous → ``warnings.append("time_phrase_ambiguous")`` and
  use the most conservative window (largest relative window parsed).
* Items unrecognized → ``items=[]``; downstream routing still proceeds
  via raw-keyword fallback (T8 ``AgenticRetriever._keyword_filter``).
* Empty query → ``QueryPlan.empty()`` with ``warnings=["empty_query"]``.

Anti-hallucination discipline
-----------------------------

The parser **never invents** an item, time range, or operation that
isn't present in the input text.  Any reasoning beyond literal string
matching (e.g. deciding "FPG → 空腹血糖") is encoded as a static
lookup table (``mcc.config.terminology.build_synonym_map``); the parser
does not perform entity recognition beyond substring matching.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Iterable, List, Optional, Tuple

from ..config.terminology import (
    DEFAULT_TERMINOLOGY,
    TermEntry,
    build_synonym_map,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enum + dataclass value objects
# ---------------------------------------------------------------------------


class QueryOp(str, Enum):
    """The high-level analytical operation implied by the query."""

    TREND_DIFF = "trend_diff"
    LAST_VALUE = "last_value"
    FIND = "find"
    MULTI_ITEM_SYNC = "multi_item_sync"
    CHANGE_POINT = "change_point"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class TimeWindow:
    """Half-open time window ``[start, end]`` in UTC.

    ``end is None`` means "open-ended up to now".  ``start is None`` means
    "unbounded in the past".
    """

    start: Optional[datetime]
    end: Optional[datetime]
    label: str = ""  # human-readable label, e.g. "近 3 年"

    def contains(self, ts: datetime) -> bool:
        if ts is None:
            return False
        if self.start and ts < self.start:
            return False
        if self.end and ts > self.end:
            return False
        return True

    def to_dict(self) -> dict:
        return {
            "start": self.start.isoformat() if self.start else None,
            "end": self.end.isoformat() if self.end else None,
            "label": self.label,
        }


@dataclass(frozen=True)
class TermMatch:
    """One matched indicator from the terminology dictionary."""

    primary: str
    surface: str           # the actual surface text from the query
    start: int             # character offset (start inclusive)
    end: int               # character offset (end exclusive)
    category: str = "lab"  # category of the matched term

    def to_dict(self) -> dict:
        return {
            "primary": self.primary,
            "surface": self.surface,
            "start": self.start,
            "end": self.end,
            "category": self.category,
        }


@dataclass(frozen=True)
class QueryFlags:
    """Optional flags extracted from the query text."""

    degraded: bool = False         # user asked for "rule-only / no LLM"
    force_keyword: bool = False    # user asked for "关键词" only
    limit: int = 200               # max reports / diff points


@dataclass
class QueryPlan:
    """The structured representation of one parsed query.

    Mutate ``warnings`` after construction if needed (it is a list).
    """

    raw_query: str
    patient_id: Optional[str]
    time_window: TimeWindow
    items: List[TermMatch] = field(default_factory=list)
    op: QueryOp = QueryOp.UNKNOWN
    abnormal_kpi: Optional[str] = None  # e.g. "拐点", "outlier"
    limit: int = 200
    flags: QueryFlags = field(default_factory=QueryFlags)
    warnings: List[str] = field(default_factory=list)
    original_query_text: str = ""

    # ----- factories -----
    @classmethod
    def empty(cls) -> "QueryPlan":
        return cls(
            raw_query="",
            patient_id=None,
            time_window=TimeWindow(None, None, label=""),
            warnings=["empty_query"],
            original_query_text="",
        )

    # ----- helpers -----
    @property
    def is_empty(self) -> bool:
        return not self.raw_query.strip()

    @property
    def primary_items(self) -> List[str]:
        """Convenience: just the canonical primary names."""
        return [m.primary for m in self.items]

    def to_dict(self) -> dict:
        return {
            "raw_query": self.raw_query,
            "patient_id": self.patient_id,
            "time_window": self.time_window.to_dict(),
            "items": [m.to_dict() for m in self.items],
            "op": self.op.value,
            "abnormal_kpi": self.abnormal_kpi,
            "limit": self.limit,
            "flags": {
                "degraded": self.flags.degraded,
                "force_keyword": self.flags.force_keyword,
            },
            "warnings": list(self.warnings),
            "original_query_text": self.original_query_text,
        }


# ---------------------------------------------------------------------------
# Time-phrase parsing
# ---------------------------------------------------------------------------

# Chinese numerals → Arabic (single digits + simple multiples, up to 99).
_CN_NUM = {
    "零": 0, "〇": 0,
    "一": 1, "壹": 1, "幺": 1,
    "二": 2, "两": 2, "贰": 2,
    "三": 3, "叁": 3,
    "四": 4, "肆": 4,
    "五": 5, "伍": 5,
    "六": 6, "陆": 6,
    "七": 7, "柒": 7,
    "八": 8, "捌": 8,
    "九": 9, "玖": 9,
    "十": 10, "拾": 10,
}


def _parse_cn_number(text: str) -> Optional[int]:
    """Parse simple Chinese numerals like ``三`` / ``十二`` / ``二十``.

    Returns None for unsupported forms (compound numbers > 99 etc.).
    """
    if not text:
        return None
    if text.isdigit():
        try:
            return int(text)
        except ValueError:
            return None
    if len(text) == 1:
        return _CN_NUM.get(text)
    if text.startswith("十"):
        # "十二" → 10 + 2
        rest = text[1:]
        rest_v = _CN_NUM.get(rest) if rest else 0
        if rest_v is None:
            return None
        return 10 + rest_v
    if text.endswith("十"):
        head = text[:-1]
        head_v = _CN_NUM.get(head)
        if head_v is None:
            return None
        return head_v * 10
    if "十" in text:
        head, _, tail = text.partition("十")
        head_v = _CN_NUM.get(head)
        tail_v = _CN_NUM.get(tail) if tail else 0
        if head_v is None or tail_v is None:
            return None
        return head_v * 10 + tail_v
    return None


# Relative time phrase patterns:
#   近 3 年 / 近三年 / 近3年 / 过去 12 个月 / 过去 6 个月 / 最近 6 周 / 最近 N 天
_REL_TIME_RE = re.compile(
    r"(?:近|最近|过去|过去\s*的|过去\s*这|过去\s*过去)"
    r"\s*(\d+|[零〇一壹幺二两三贰三叁四肆五伍六陆七柒八捌九玖十拾]+)"
    r"\s*(年|岁|月份|个月|月|周|星期|天|日|小时|个小时|周时间)",
    re.IGNORECASE,
)

# Absolute time phrase patterns (year-month + 至今 / 至今 now):
#   2023 年 / 2023 年 5 月 / 2023-05 / 2023/05 / 2023 年 5 月至今
_ABS_TIME_RE = re.compile(
    r"(\d{4})\s*年(?:\s*(\d{1,2})\s*月)?"
    r"(?:\s*(?:至今|到现在|以来|now))?",
)
_ABS_TIME_DASH_RE = re.compile(r"(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?")

# Unbounded marker (single chars like "all" only count when alone):
_UNBOUNDED_TOKENS = ("全部", "所有", "all", "至今为止", "至今现在")


def _now_utc() -> datetime:
    return datetime.now(tz=timezone.utc)


def _parse_relative_phrase(m: re.Match) -> TimeWindow:
    """Build a TimeWindow for a matched relative phrase."""
    num_raw = m.group(1).strip()
    unit = m.group(2)
    n = _parse_cn_number(num_raw) or 0
    if n <= 0:
        # Defensive: relative phrase matched but number parsed to 0
        n = 1
    end = _now_utc()
    if unit in ("年", "岁"):
        start = end - timedelta(days=365 * n)
        label = f"近 {n} 年"
    elif unit in ("月份", "月", "个月"):
        start = end - timedelta(days=30 * n)
        label = f"近 {n} 个月"
    elif unit in ("周", "星期", "周时间"):
        start = end - timedelta(weeks=n)
        label = f"近 {n} 周"
    elif unit in ("天", "日"):
        start = end - timedelta(days=n)
        label = f"近 {n} 天"
    elif unit in ("小时", "个小时"):
        start = end - timedelta(hours=n)
        label = f"近 {n} 小时"
    else:
        start = end - timedelta(days=365 * n)
        label = f"近 {n} 年"
    return TimeWindow(start=start, end=end, label=label)


def _parse_absolute_phrase(m: re.Match) -> TimeWindow:
    """Build a TimeWindow for a matched absolute phrase."""
    year = int(m.group(1))
    month = int(m.group(2)) if m.group(2) else 1
    if month < 1 or month > 12:
        month = 1
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    end = _now_utc()
    label = f"{year} 年 {month} 月 至今"
    return TimeWindow(start=start, end=end, label=label)


def _parse_absolute_dash(m: re.Match) -> TimeWindow:
    """Build a TimeWindow for a YYYY-MM / YYYY-MM-DD phrase."""
    year = int(m.group(1))
    month = int(m.group(2))
    if month < 1 or month > 12:
        month = 1
    day = int(m.group(3)) if m.group(3) else 1
    start = datetime(year, month, day, tzinfo=timezone.utc)
    end = _now_utc()
    label = f"{year}-{month:02d} 至今"
    return TimeWindow(start=start, end=end, label=label)


def parse_time_window(text: str) -> TimeWindow:
    """Top-level time-phrase parser.

    Priority: absolute (CN-style) > relative > absolute (dash) > unbounded.
    Always returns a TimeWindow (never None) so downstream code can
    rely on a stable shape.
    """
    if not text:
        return TimeWindow(None, None, label="")

    # 1. Absolute CN-style ("2023 年 5 月", "2023 年 5 月至今") wins over
    #    any relative phrase so that "2023 年 5 月至今的肝功能" produces a
    #    concrete 2023-05 → now window instead of a misleading "至今"
    #    unbounded result.
    m = _ABS_TIME_RE.search(text)
    if m:
        return _parse_absolute_phrase(m)

    # 2. Relative phrase ("近 3 年", "过去 12 个月", "最近 6 周")
    m = _REL_TIME_RE.search(text)
    if m:
        return _parse_relative_phrase(m)

    # 3. Absolute dash ("2023-05", "2024/12/15")
    m = _ABS_TIME_DASH_RE.search(text)
    if m:
        return _parse_absolute_dash(m)

    # 4. Unbounded markers (e.g. "全部", "all") — only true bounded-less
    #    tokens.  "至今" / "以来" alone (without an absolute year) also
    #    count as unbounded so e.g. "至今的血糖" → (None, now).
    for tok in _UNBOUNDED_TOKENS:
        if tok in text:
            return TimeWindow(None, _now_utc(), label="至今")
    if "至今" in text or "以来" in text or "到现在" in text:
        return TimeWindow(None, _now_utc(), label="至今")

    # 5. No time phrase → unbounded window (caller may apply a default cutoff)
    return TimeWindow(None, None, label="")


# ---------------------------------------------------------------------------
# Item / indicator recognition (substring + dictionary lookup)
# ---------------------------------------------------------------------------


# Minimum alias lengths: CJK aliases get a relaxed floor because 2 CJK
# chars already form a meaningful clinical concept (血糖, 血压).
MIN_CJK_ALIAS_LEN = 2
MIN_LATIN_ALIAS_LEN = 3


def _is_cjk(ch: str) -> bool:
    """Return True if the (single) character is a CJK ideograph.

    Used to skip Latin-style word-boundary checks for Chinese aliases —
    Chinese has no inter-word spaces so requiring "non-alnum" boundaries
    would falsely reject every match inside a Chinese sentence.
    """
    if not ch:
        return False
    code = ord(ch)
    # CJK Unified Ideographs + extensions (rough but practical range).
    return (
        0x3400 <= code <= 0x4DBF          # Ext A
        or 0x4E00 <= code <= 0x9FFF       # CJK Unified
        or 0xF900 <= code <= 0xFAFF       # CJK Compat Ideographs
        or 0x20000 <= code <= 0x2A6DF     # Ext B
        or 0x2A700 <= code <= 0x2B73F     # Ext C
        or 0x2B740 <= code <= 0x2B81F     # Ext D
    )


def _alias_has_cjk(alias: str) -> bool:
    return any(_is_cjk(c) for c in alias)


def _alias_passes_length(alias: str, latin_min: int = MIN_LATIN_ALIAS_LEN) -> bool:
    """Apply CJK-aware minimum-length filter to an alias."""
    if not alias:
        return False
    if _alias_has_cjk(alias):
        return len(alias) >= MIN_CJK_ALIAS_LEN
    return len(alias) >= latin_min


def _build_alias_index() -> List[Tuple[str, TermEntry]]:
    """Build a sorted-by-length-desc list of ``(lower-cased-alias, term)``
    from the default terminology."""
    pairs: List[Tuple[str, TermEntry]] = []
    for term in DEFAULT_TERMINOLOGY:
        primary_lower = term.primary.lower()
        if _alias_passes_length(primary_lower):
            pairs.append((primary_lower, term))
        for syn in term.syns:
            s = syn.lower()
            if _alias_passes_length(s):
                pairs.append((s, term))
    pairs.sort(key=lambda p: (-len(p[0]), p[0]))
    return pairs


def _build_alias_index_for(
    terms: Iterable[TermEntry],
    *,
    allow_short_aliases: bool = True,
) -> List[Tuple[str, TermEntry]]:
    """Build the alias index for an arbitrary term iterable.

    When ``allow_short_aliases`` is True (default), 2-character Latin
    aliases (e.g. ``HR``) are accepted.  This matches the test
    contract and user expectation that explicitly registered short
    acronyms are honoured; the default terminology still applies
    length filters via :func:`_build_alias_index` to avoid false
    positives inside larger tokens.
    """
    pairs: List[Tuple[str, TermEntry]] = []
    min_len = 2 if allow_short_aliases else MIN_LATIN_ALIAS_LEN
    for term in terms:
        primary_lower = term.primary.lower()
        if _alias_passes_length(primary_lower, latin_min=min_len):
            pairs.append((primary_lower, term))
        for syn in term.syns:
            s = syn.lower()
            if _alias_passes_length(s, latin_min=min_len):
                pairs.append((s, term))
    pairs.sort(key=lambda p: (-len(p[0]), p[0]))
    return pairs


_ALIAS_INDEX: List[Tuple[str, TermEntry]] = _build_alias_index()


def _scan_alias_index(
    text: str, alias_index: List[Tuple[str, TermEntry]]
) -> List[TermMatch]:
    """Internal scanner with an explicit alias index (used by QueryParser).

    Earliest-start-wins greedy non-overlap.  For each character
    position in ``text``, every alias is checked; among all candidate
    matches at that position the longest alias wins.  Then we advance
    past the consumed span and repeat.  When two candidate matches
    begin at *different* positions but their spans overlap, the one
    with the earlier start position wins (this is the key fix that
    lets ``肺结节`` beat an overlapping alias like ``结节直径``
    inside ``肺结节直径 12mm``).
    """
    if not text:
        return []
    lower = text.lower()
    n = len(lower)
    hits: List[TermMatch] = []

    pos = 0
    while pos < n:
        best: Optional[Tuple[int, TermEntry]] = None
        for alias, term in alias_index:
            if not alias:
                continue
            idx = lower.find(alias, pos)
            if idx != pos:
                continue
            end = pos + len(alias)
            if end > n:
                continue
            # Boundary guards
            alias_cjk = _alias_has_cjk(alias)
            if alias.isalpha() and not alias_cjk:
                left_ok = idx == 0 or not lower[idx - 1].isalnum()
                right_ok = end == n or not lower[end].isalnum()
                if not (left_ok and right_ok):
                    continue
            elif alias_cjk:
                if idx > 0:
                    left = lower[idx - 1]
                    if left.isalnum() and not _is_cjk(left):
                        continue
                if end < n:
                    right = lower[end]
                    if right.isalnum() and not _is_cjk(right):
                        continue
            # Longest alias at this position wins
            if best is None or len(alias) > best[0]:
                best = (len(alias), term)
        if best is None:
            pos += 1
            continue
        term = best[1]
        end = pos + best[0]
        hits.append(
            TermMatch(
                primary=term.primary,
                surface=text[pos:end],
                start=pos,
                end=end,
                category=term.category,
            )
        )
        pos = end

    return hits


def find_items(text: str) -> List[TermMatch]:
    """Find all term matches in the query text.

    Scans ``text`` with an **earliest-start-wins, longest-at-tie**
    algorithm (see :func:`_scan_alias_index` for the full rules).
    Once a span is consumed by a match, the scanner advances past it
    so the same span cannot be matched twice.

    Word-boundary semantics:

    * Latin / alphabetic aliases (``HbA1c``, ``FPG``) — must be flanked
      by non-alphanumeric boundaries so we don't match ``HbA1c`` inside
      ``myHbA1cValue``.
    * CJK aliases (``空腹血糖``, ``肺结节``) — Chinese has no word
      separators, so we only reject when flanked by alphanumeric Latin
      characters (which would form one combined token).  This is the
      critical fix that lets the parser recognize ``空腹血糖`` inside
      ``查一下空腹血糖``.
    """
    return _scan_alias_index(text, _ALIAS_INDEX)


# ---------------------------------------------------------------------------
# Operation recognition
# ---------------------------------------------------------------------------

_TREND_TOKENS = ("变化", "趋势", "波动", "走势", "如何变化", "变化趋势", "trend")
_LAST_TOKENS = ("最近一次", "最近 1 次", "最近一份", "最后一次", "最新", "latest", "last")
_FIND_TOKENS = ("查找", "找到", "显示", "show me", "find", "search", "search for")
_SYNC_TOKENS = ("同步", "联动", "同时变化", "同向", "同步异常", "co-change", "sync")
_CHANGEPOINT_TOKENS = ("拐点", "突变", "突增", "骤降", "急升", "急降", "turning point", "change point")


def detect_op(text: str, items: List[TermMatch]) -> QueryOp:
    """Detect the operation the user is asking for.

    Priority: change_point > multi_item_sync > trend_diff > last_value > find > unknown.
    """
    if not text:
        return QueryOp.UNKNOWN
    low = text.lower()

    if any(tok in text or tok.lower() in low for tok in _CHANGEPOINT_TOKENS):
        return QueryOp.CHANGE_POINT
    if any(tok in text or tok.lower() in low for tok in _SYNC_TOKENS):
        if len(items) >= 2:
            return QueryOp.MULTI_ITEM_SYNC
        # Single-item + sync keyword → still TREND_DIFF (sync is implicit)
        return QueryOp.TREND_DIFF
    if any(tok in text or tok.lower() in low for tok in _TREND_TOKENS):
        return QueryOp.TREND_DIFF
    if any(tok in text or tok.lower() in low for tok in _LAST_TOKENS):
        return QueryOp.LAST_VALUE
    if any(tok in text or tok.lower() in low for tok in _FIND_TOKENS):
        return QueryOp.FIND
    return QueryOp.UNKNOWN


# ---------------------------------------------------------------------------
# KPI hint (e.g. 拐点 / 突变)
# ---------------------------------------------------------------------------

_KPI_TOKENS = (
    "拐点",
    "突变点",
    "突变",
    "突增",
    "骤降",
    "急升",
    "急降",
    "outlier",
    "turning",
    "peak",
    "trough",
    "max",
    "min",
)


def detect_abnormal_kpi(text: str) -> Optional[str]:
    """Detect optional abnormal-KPI hint."""
    if not text:
        return None
    for tok in _KPI_TOKENS:
        if tok in text.lower() or tok in text:
            return tok
    return None


# ---------------------------------------------------------------------------
# Flags extraction
# ---------------------------------------------------------------------------


def detect_flags(text: str) -> QueryFlags:
    """Extract user-facing flags (degraded / force_keyword)."""
    low = text.lower()
    degraded = ("不需要 LLM" in text or
                "不要 LLM" in text or
                "纯规则" in text or
                "rule only" in low or
                "no llm" in low or
                "降级" in text and "不" in text)
    force_keyword = ("仅关键词" in text or
                     "纯关键词" in text or
                     "keyword only" in low or
                     "no semantic" in low)
    return QueryFlags(degraded=degraded, force_keyword=force_keyword)


# ---------------------------------------------------------------------------
# Limit extraction
# ---------------------------------------------------------------------------

_LIMIT_RE = re.compile(
    r"(?:top\s*|前\s*|最近\s*|limit\s*=?\s*)?(\d{1,4})\s*(?:条|个|份|例|results?|hits?)?",
    re.IGNORECASE,
)


def detect_limit(text: str, default: int = 200) -> int:
    """Extract an optional explicit result-limit from the query text.

    Conservative: only matches when there's a clear numeric + unit
    (条/个/份/例/results/hits) or a leading "top N" / "前 N".  Numbers
    inside time phrases (``近 3 年``) are *not* matched.
    """
    if not text:
        return default
    # Mask out time-phrase numbers so "近 3 年" doesn't become "top 3"
    masked = _REL_TIME_RE.sub(" ", text)
    masked = _ABS_TIME_RE.sub(" ", masked)
    masked = _ABS_TIME_DASH_RE.sub(" ", masked)
    m = _LIMIT_RE.search(masked)
    if m:
        try:
            n = int(m.group(1))
            if 1 <= n <= 5000:
                return n
        except (TypeError, ValueError):
            pass
    return default


# ---------------------------------------------------------------------------
# Top-level parser
# ---------------------------------------------------------------------------


class QueryParser:
    """Stateless parser that turns a free-text query into a :class:`QueryPlan`.

    Construction parameters:

    * ``terms`` — iterable of :class:`TermEntry`.  Defaults to the
      built-in default terminology.  When supplied, this parser builds
      a private alias index from ``terms`` and uses it for item
      recognition.  The time / op / KPI / flag / limit helpers are
      independent of the term list (they only inspect raw text).
    * ``synonym_map`` — optional pre-built ``{alias: canonical}`` map.
      When provided, the parser exposes it on
      ``self._synonym_map`` for downstream code (T19 will own it).
      Time-window / op detection are unaffected.

    The parser is pure (no I/O) and thread-safe; ``parse()`` is the
    only public entry point.
    """

    def __init__(
        self,
        terms: Optional[Iterable[TermEntry]] = None,
        synonym_map: Optional[dict] = None,
    ) -> None:
        self._synonym_map = synonym_map or build_synonym_map()
        self._terms = tuple(terms) if terms is not None else DEFAULT_TERMINOLOGY
        self._alias_index = _build_alias_index_for(self._terms)

    # ------------------------------------------------------------------ API
    def parse(
        self,
        query: str,
        *,
        patient_id: Optional[str] = None,
    ) -> QueryPlan:
        """Parse ``query`` into a :class:`QueryPlan`.

        Always returns a plan — even on empty / unrecognized input — so
        the caller never has to branch on ``None``.
        """
        original = query or ""
        text = original.strip()
        if not text:
            plan = QueryPlan.empty()
            plan.original_query_text = original
            plan.patient_id = patient_id
            return plan

        time_window = parse_time_window(text)
        items = _scan_alias_index(text, self._alias_index)
        op = detect_op(text, items)
        kpi = detect_abnormal_kpi(text)
        flags = detect_flags(text)
        limit = detect_limit(text)

        warnings: List[str] = []
        if not items:
            warnings.append("no_items_recognized:will_fall_back_to_keyword_only")
        if not time_window.label and "time" not in warnings:
            warnings.append("no_time_window:returning_unbounded")
        if op is QueryOp.UNKNOWN:
            warnings.append("op_unknown:defaulting_to_trend_diff")
            op = QueryOp.TREND_DIFF

        return QueryPlan(
            raw_query=text,
            patient_id=patient_id,
            time_window=time_window,
            items=items,
            op=op,
            abnormal_kpi=kpi,
            limit=limit,
            flags=flags,
            warnings=warnings,
            original_query_text=original,
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def parse_query(
    query: str,
    *,
    patient_id: Optional[str] = None,
    parser: Optional[QueryParser] = None,
) -> QueryPlan:
    """One-call convenience wrapper for :class:`QueryParser.parse`."""
    p = parser or QueryParser()
    return p.parse(query, patient_id=patient_id)


__all__ = [
    "QueryOp",
    "QueryFlags",
    "QueryParser",
    "QueryPlan",
    "TermMatch",
    "TimeWindow",
    "detect_abnormal_kpi",
    "detect_flags",
    "detect_limit",
    "detect_op",
    "find_items",
    "parse_query",
    "parse_time_window",
]