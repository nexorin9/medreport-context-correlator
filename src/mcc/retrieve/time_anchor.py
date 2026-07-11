"""M2 · 时间锚定校验（time anchor validator）。

Why this exists
---------------

``AgenticRetriever`` 在做向量召回 + LLM re-rank 时，常会"借"到时间窗外
的报告。例：

* 用户查询 ``近三年空腹血糖变化`` → QueryPlan.time_window ≈ (today-3y, today)
* 但向量召回把 6 年前的一份历史报告也召回了（因为 text-chunk 高度相似）
* LLM 又在 re-rank 里把它排到第 3 位

临床上这是**误导**：医师看到 top-K 时会以为所有命中都在期望时间窗内。
本模块提供：

1. ``TimeAnchorValidator.validate(ref, time_window)`` —— 把 time_window 外的
   ``ReportRef`` 标记为 ``out_of_window``（不删除，由调用方决定策略）；
2. ``TimeAnchorValidator.filter(refs, time_window, *, policy='drop'|'downweight')``
   —— 按 policy 过滤或降权；
3. ``TimeAnchorValidator.explain(...)`` —— 把越界信息结构化输出，供
   ``SearchResult.warnings`` / API 渲染使用。

时间窗边界：

* ``start=None`` → 不约束下界（隐含 "all" / "至今"）。
* ``end=None``   → 不约束上界（"至今" / 无结束时间）。
* ``start``/``end`` 均为 ``datetime``（aware）；本模块统一按 UTC 比较。
* 输入 ``observed_at`` 可为 ``datetime`` 或 ISO-8601 字符串；解析失败
  → **不剔除**（仅记录 warning），避免误杀。

设计取舍：

* **不删除观察窗** —— 临床上有时恰恰需要"超窗关联"（如近 5 年趋势报告引用
  8 年前基线）。默认 ``policy='downweight'``，保留但排序靠后；显式传
  ``policy='drop'`` 才硬剔除。
* **软警告** —— 即便 policy=drop，也把 ``out_of_window_count`` 写进
  warnings，让 API 调用方可审计。
* **不依赖 LLM** —— 纯规则 + datetime 比较。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

try:
    from .query_parser import TimeWindow
except Exception:  # pragma: no cover - allow standalone tests
    TimeWindow = Any  # type: ignore[assignment,misc]


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeAnchorConfig:
    """TimeAnchorValidator 的可配置策略。

    Attributes
    ----------
    policy
        ``'drop'``：剔除 time-window 外的候选；
        ``'downweight'``（默认）：保留但下调 vector_score（×downweight_factor）。
    downweight_factor
        当 policy='downweight' 时，越界候选的 vector_score 乘以该因子。
        默认 0.3。
    drop_on_invalid_time
        当 ``observed_at`` 解析失败时是否剔除。默认 False —— 宁可保留
        也别误杀，因为缺失时间戳往往来自 UNPARSED 报告，已不可信。
    """

    policy: str = "downweight"
    downweight_factor: float = 0.3
    drop_on_invalid_time: bool = False


# ---------------------------------------------------------------------------
# 时间工具
# ---------------------------------------------------------------------------


def _parse_observed_at(value: Any) -> Optional[datetime]:
    """把 ``observed_at`` 各种表示归一到 ``datetime`` (UTC)。

    支持：

    * ``datetime`` 实例（带/不带 tzinfo；无 tzinfo 视为 UTC）
    * ISO-8601 字符串（含 'Z' 后缀）
    * 其他 → 返回 None
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        # Python 3.11+ 接受 'Z' 后缀；3.10 需替换为 +00:00
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    return None


def _tw_start(tw: Any) -> Optional[datetime]:
    return getattr(tw, "start", None)


def _tw_end(tw: Any) -> Optional[datetime]:
    return getattr(tw, "end", None)


def _tw_label(tw: Any) -> str:
    return getattr(tw, "label", "") or ""


def _in_window(observed_utc: datetime, start: Optional[datetime], end: Optional[datetime]) -> bool:
    """半开半闭区间 [start, end]；start/end 为 None 时不约束对应侧。"""
    if start is not None and observed_utc < start:
        return False
    if end is not None and observed_utc > end:
        return False
    return True


# ---------------------------------------------------------------------------
# 校验器
# ---------------------------------------------------------------------------


@dataclass
class TimeAnchorVerdict:
    """对单个 ``ReportRef`` 的时间锚定结论。"""

    accession_no: str
    observed_at_raw: Any
    observed_at_utc: Optional[datetime]
    in_window: bool
    invalid_time: bool = False
    downweighted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accession_no": self.accession_no,
            "observed_at": self.observed_at_raw,
            "observed_at_utc": (
                self.observed_at_utc.isoformat() if self.observed_at_utc else None
            ),
            "in_window": self.in_window,
            "invalid_time": self.invalid_time,
            "downweighted": self.downweighted,
        }


@dataclass
class TimeAnchorReport:
    """一批候选的批量校验结果 + 解释。"""

    policy: str
    window_label: str
    total: int
    in_window_count: int
    out_of_window_count: int
    invalid_time_count: int
    downweighted_count: int
    dropped_count: int
    verdicts: List[TimeAnchorVerdict] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy": self.policy,
            "window_label": self.window_label,
            "total": self.total,
            "in_window_count": self.in_window_count,
            "out_of_window_count": self.out_of_window_count,
            "invalid_time_count": self.invalid_time_count,
            "downweighted_count": self.downweighted_count,
            "dropped_count": self.dropped_count,
            "notes": list(self.notes),
        }


class TimeAnchorValidator:
    """对候选 ``ReportRef`` 列表按 time-window 做时间锚定校验。

    Usage
    -----

    .. code-block:: python

        validator = TimeAnchorValidator()
        result = validator.filter(refs, plan.time_window)
        # result.refs (重排后的列表)
        # result.report.notes (写入 SearchResult.warnings)

    兼容 ``time_window=None`` —— 不做任何过滤（视为"全部时间"）。
    """

    def __init__(self, config: Optional[TimeAnchorConfig] = None) -> None:
        self.config = config or TimeAnchorConfig()

    # --- public -----------------------------------------------------------

    def validate(self, refs: Sequence[Any], time_window: Any) -> List[TimeAnchorVerdict]:
        """只判 in_window，不动 refs。"""
        start = _parse_observed_at(_tw_start(time_window)) if time_window is not None else None
        end = _parse_observed_at(_tw_end(time_window)) if time_window is not None else None
        out: List[TimeAnchorVerdict] = []
        for r in refs:
            raw = getattr(r, "observed_at", None)
            acc = getattr(r, "accession_no", None) or ""
            ts = _parse_observed_at(raw)
            if ts is None:
                out.append(
                    TimeAnchorVerdict(
                        accession_no=acc,
                        observed_at_raw=raw,
                        observed_at_utc=None,
                        in_window=True,  # 无时间戳不视为越界
                        invalid_time=True,
                    )
                )
                continue
            in_win = _in_window(ts, start, end)
            out.append(
                TimeAnchorVerdict(
                    accession_no=acc,
                    observed_at_raw=raw,
                    observed_at_utc=ts,
                    in_window=in_win,
                )
            )
        return out

    def filter(
        self, refs: Sequence[Any], time_window: Any
    ) -> tuple[List[Any], TimeAnchorReport]:
        """按 policy 返回过滤后的 refs + 解释报告。

        * ``time_window is None`` → 原样返回 + 空报告。
        * ``policy='drop'``：移除 out-of-window 候选。
        * ``policy='downweight'``：保留，但 vector_score *= downweight_factor
          并把 ref 排到 in-window 之后（不让它们霸榜）。
        """
        refs = list(refs)
        cfg = self.config
        report = TimeAnchorReport(
            policy=cfg.policy,
            window_label=_tw_label(time_window) if time_window is not None else "",
            total=len(refs),
            in_window_count=0,
            out_of_window_count=0,
            invalid_time_count=0,
            downweighted_count=0,
            dropped_count=0,
        )
        if not refs or time_window is None:
            return refs, report

        verdicts = self.validate(refs, time_window)
        report.verdicts = verdicts

        # 索引化
        acc_to_ref = {getattr(r, "accession_no", None) or f"__idx_{i}": r for i, r in enumerate(refs)}
        acc_to_verdict = {v.accession_no: v for v in verdicts if v.accession_no}

        in_win_refs: List[Any] = []
        out_win_refs: List[Any] = []
        for v in verdicts:
            ref = acc_to_ref.get(v.accession_no)
            if ref is None:
                continue
            if v.invalid_time:
                report.invalid_time_count += 1
                # 按 drop_on_invalid_time 决定
                if cfg.drop_on_invalid_time:
                    report.dropped_count += 1
                    continue
                in_win_refs.append(ref)
                continue
            if v.in_window:
                report.in_window_count += 1
                in_win_refs.append(ref)
            else:
                report.out_of_window_count += 1
                if cfg.policy == "drop":
                    report.dropped_count += 1
                    continue
                # downweight
                v.downweighted = True
                old_score = float(getattr(ref, "vector_score", 0.0) or 0.0)
                new_score = old_score * cfg.downweight_factor
                # 优先用 dataclasses.replace 风格的子对象；失败则 setattr
                try:
                    object.__setattr__(ref, "vector_score", new_score)
                except Exception:
                    try:
                        ref.vector_score = new_score
                    except Exception:
                        logger.debug("vector_score not settable on %r", ref)
                report.downweighted_count += 1
                # rationale 也加一句说明
                old_rat = getattr(ref, "rationale", "") or ""
                if "out_of_window" not in old_rat:
                    ref.rationale = (old_rat + " [time_anchor:out_of_window]").strip()
                out_win_refs.append(ref)

        final_refs: List[Any] = in_win_refs + out_win_refs

        # 生成 notes
        if report.out_of_window_count:
            note = (
                f"time_anchor:out_of_window={report.out_of_window_count}/"
                f"{report.total};policy={cfg.policy};window='{report.window_label}'"
            )
            report.notes.append(note)
        if report.dropped_count:
            report.notes.append(f"time_anchor:dropped={report.dropped_count}")
        if report.downweighted_count:
            report.notes.append(f"time_anchor:downweighted={report.downweighted_count}")
        if report.invalid_time_count:
            report.notes.append(f"time_anchor:invalid_time={report.invalid_time_count}")

        return final_refs, report

    # --- explain ----------------------------------------------------------

    def explain(self, report: TimeAnchorReport) -> List[str]:
        """把 ``TimeAnchorReport`` 拍平成 warnings。"""
        return list(report.notes)


# ---------------------------------------------------------------------------
# 顶层便捷
# ---------------------------------------------------------------------------


def default_time_anchor_validator() -> TimeAnchorValidator:
    return TimeAnchorValidator()


__all__ = [
    "TimeAnchorConfig",
    "TimeAnchorValidator",
    "TimeAnchorReport",
    "TimeAnchorVerdict",
    "default_time_anchor_validator",
]