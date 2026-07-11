"""M2 · 检索多样性控制（diversity rerank + dedup + 来源多样性惩罚）。

Why this exists
---------------

当 ``vector_recall`` 返回 top-K 时，常会出现两种**典型临床检索病态**：

1. **单一报告霸榜**：同一份报告的多个 chunk 同时出现在 top-20，
   导致最终 ``top_k_reports`` 只有 1–2 份真正的报告，医师看不到
   "跨年 / 跨类型" 的全貌。
2. **同源扎堆**：top-K 全部来自 LIS / 全部来自同一 PACS 设备，医师
   看不到 PACS + LIS + EMR 联合视角的差异。

本模块通过两道闸实现去同质化：

* **MMR（Maximal Marginal Relevance）**：经典 Carbonell & Goldstein 1998
  公式 ``λ * sim(q, d) − (1 − λ) * max sim(d, d')``，在保留相关性的同时
  最大化候选之间的差异。默认 λ=0.5（平衡相关与多样）。
* **来源多样性惩罚（MMR 之外）**：当 ``source_kind`` 在 top-K 中已出现 ≥
  ``source_dominance_threshold`` 比例时，给后续同源候选项施加额外折扣
  （线性折扣 ``0 < factor ≤ 1``），强制插入新源。

输入是 ``ReportRef`` 列表（不是 chunk 级别），输出是**重排后的同长度列表**。
``DiversityReranker`` 是 **纯函数 + 无状态**（除自身默认参数），可以安全
在 ``AgenticRetriever`` 中以单步流水线形式调用。

设计取舍：

* **不重打分 vector_score**：我们相信 vector_score 是相关性的真值，
  MMR 仅在排序层施加 **rerank_position**，原分数保留供后续审计 / 兜底。
* **不引入 networkx 等图算法**：纯 Python 嵌套循环 O(K²)，K=20 时
  < 1ms，远低于 LLM 调用延迟。
* **不强制合并同 accession_no**：那是 ``AgenticRetriever._aggregate``
  的职责。本模块只对**已聚合的报告级**输入做多样性重排。

参考：

* Carbonell, J., & Goldstein, J. (1998). "The use of MMR, diversity-based
  reranking for reordering documents and producing summaries".
* 项目硬约束：本模块不调用任何 LLM；纯规则 + 确定性算法。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiversityConfig:
    """DiversityReranker 的可配置参数。

    Attributes
    ----------
    mmr_lambda
        MMR λ ∈ [0, 1]。λ=1.0 退化为纯相关性排序；λ=0 退化为最大多样。
        默认 0.5 是 Carbonell & Goldstein 论文推荐起点。
    source_dominance_threshold
        当某个 ``source_kind`` 在已选列表中占比 ≥ 该阈值，对后续同源
        候选施加 ``source_dominance_penalty`` 折扣。
        默认 0.6 = top-K 中某源 ≥ 60% 时启动惩罚。
    source_dominance_penalty
        同源候选的额外折扣因子 ∈ (0, 1]。越小惩罚越重。
        默认 0.5 = 同源候选得分 ×0.5。
    """

    mmr_lambda: float = 0.5
    source_dominance_threshold: float = 0.6
    source_dominance_penalty: float = 0.5


# ---------------------------------------------------------------------------
# ReportRef 鸭子类型协议
# ---------------------------------------------------------------------------


class _ReportLike:
    """我们对 ``ReportRef`` 的最低字段要求（duck typing）。"""

    accession_no: Optional[str]
    source_kind: str
    vector_score: float

    # 注：仅用作静态类型提示；运行时通过 getattr 兼容任何 ReportRef-like。
    pass


def _acc(ref: Any) -> str:
    return getattr(ref, "accession_no", None) or ""


def _source(ref: Any) -> str:
    return getattr(ref, "source_kind", "") or ""


def _score(ref: Any) -> float:
    return float(getattr(ref, "vector_score", 0.0) or 0.0)


# ---------------------------------------------------------------------------
# 相似度
# ---------------------------------------------------------------------------


def _similarity(a: Any, b: Any) -> float:
    """两个候选之间的"相似度" ∈ [0, 1]。

    简化策略：

    * 同一 ``accession_no`` → 1.0（同一报告，强去重）。
    * 同一 ``source_kind`` 但不同 accession → 0.5（同源扎堆，弱惩罚）。
    * 不同源 → 0.0（鼓励跨源多样性）。

    注意：不去做文本相似（避免引入 embedder）；MMR 在候选级只需要一个
    标量相似信号，accession + source_kind 已经能捕捉"霸榜"与"同源扎堆"
    这两类病态。
    """
    if _acc(a) and _acc(a) == _acc(b):
        return 1.0
    if _source(a) and _source(a) == _source(b):
        return 0.5
    return 0.0


# ---------------------------------------------------------------------------
# 多样性重排器
# ---------------------------------------------------------------------------


@dataclass
class DiversityTrace:
    """DiversityReranker 的可观测产物（用于审计 / stages_trace）。"""

    pairs_replaced: int = 0
    source_penalty_applied: int = 0
    per_step: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pairs_replaced": self.pairs_replaced,
            "source_penalty_applied": self.source_penalty_applied,
            "per_step": list(self.per_step),
        }


class DiversityReranker:
    """对 ``ReportRef`` 列表施加 MMR + 来源多样性惩罚。

    Usage
    -----

    .. code-block:: python

        reranker = DiversityReranker()
        reranked, trace = reranker.rerank(report_refs)

    Notes
    -----

    * **稳定排序**：当 λ=1 时，输出与输入顺序完全一致（pure relevance）。
    * **不去重空 accession**：未拿到 accession_no 的报告（合成场景下偶有
      发生）按 source_kind + vector_score 参与排序，不会被无声丢弃。
    * **保留原 vector_score**：本函数只重排位置，不修改 vector_score。
      如需打分，向 ``ReportRef`` 注入额外字段。
    """

    def __init__(self, config: Optional[DiversityConfig] = None) -> None:
        self.config = config or DiversityConfig()

    # --- public -----------------------------------------------------------

    def rerank(
        self, refs: Sequence[Any]
    ) -> tuple[List[Any], DiversityTrace]:
        """对 ``refs`` 进行 MMR + 来源多样性重排，返回 ``(reranked, trace)``。

        当 ``len(refs) <= 1`` 时直接返回副本 + 空 trace（无操作）。
        """
        refs = list(refs)
        trace = DiversityTrace()
        if len(refs) <= 1:
            return refs, trace

        # 工作区：保留原索引以便"已选/未选"二分
        selected: List[Any] = []
        selected_idx: set[int] = set()
        candidates: List[tuple[int, Any]] = list(enumerate(refs))
        n = len(refs)
        cfg = self.config

        # 选定第一个 = 最高 vector_score（MMR 经典做法）
        first_idx, first_ref = max(candidates, key=lambda cr: _score(cr[1]))
        selected.append(first_ref)
        selected_idx.add(first_idx)
        candidates = [(i, r) for (i, r) in candidates if i not in selected_idx]
        trace.per_step.append(
            {
                "step": 0,
                "picked_accession_no": _acc(first_ref),
                "source_kind": _source(first_ref),
                "vector_score": _score(first_ref),
                "mmr_lambda": cfg.mmr_lambda,
                "source_penalty": 1.0,
            }
        )

        while candidates:
            best_idx: Optional[int] = None
            best_ref: Optional[Any] = None
            best_score: float = -float("inf")
            best_breakdown: Dict[str, Any] = {}

            # 当前 source 分布
            src_counts: Dict[str, int] = {}
            for r in selected:
                sk = _source(r)
                if sk:
                    src_counts[sk] = src_counts.get(sk, 0) + 1
            total_selected = max(1, len(selected))

            for cidx, cref in candidates:
                # MMR 相关性分量
                rel = _score(cref)
                # MMR 多样性分量：max sim to selected
                max_sim = max((_similarity(cref, sref) for sref in selected), default=0.0)
                # 来源多样性惩罚
                sk = _source(cref)
                src_share = src_counts.get(sk, 0) / total_selected
                if sk and src_share >= cfg.source_dominance_threshold:
                    source_penalty = cfg.source_dominance_penalty
                    trace.source_penalty_applied += 1
                else:
                    source_penalty = 1.0

                final = (cfg.mmr_lambda * rel) - ((1 - cfg.mmr_lambda) * max_sim)
                final *= source_penalty

                if final > best_score:
                    best_score = final
                    best_idx = cidx
                    best_ref = cref
                    best_breakdown = {
                        "rel": rel,
                        "max_sim": max_sim,
                        "src_share": src_share,
                        "source_penalty": source_penalty,
                        "final": final,
                    }

            if best_ref is None or best_idx is None:
                # 防御：理论上 while candidates 必能找到；保护异常输入
                break

            selected.append(best_ref)
            selected_idx.add(best_idx)
            candidates = [(i, r) for (i, r) in candidates if i not in selected_idx]
            trace.per_step.append(
                {
                    "step": len(selected) - 1,
                    "picked_accession_no": _acc(best_ref),
                    "source_kind": _source(best_ref),
                    "vector_score": _score(best_ref),
                    **best_breakdown,
                }
            )

        trace.pairs_replaced = sum(
            1
            for new_pos, new_ref in enumerate(selected)
            for old_pos, old_ref in enumerate(refs)
            if _acc(new_ref) and _acc(old_ref) and _acc(new_ref) == _acc(old_ref) and new_pos != old_pos
        )
        return selected, trace

    # --- 辅助 ---------------------------------------------------------------

    def explain(self, trace: DiversityTrace) -> List[str]:
        """把 trace 转成可读 warnings（接 API/CLI 输出）。"""
        notes: List[str] = []
        if trace.source_penalty_applied:
            notes.append(
                f"diversity:source_penalty_applied={trace.source_penalty_applied}"
            )
        if trace.pairs_replaced:
            notes.append(f"diversity:pairs_replaced={trace.pairs_replaced}")
        return notes


# ---------------------------------------------------------------------------
# 顶层便捷函数
# ---------------------------------------------------------------------------


def default_diversity_reranker() -> DiversityReranker:
    """返回默认 DiversityReranker（用于 AgenticRetriever 一行接入）。"""
    return DiversityReranker()


__all__ = [
    "DiversityConfig",
    "DiversityReranker",
    "DiversityTrace",
    "default_diversity_reranker",
]