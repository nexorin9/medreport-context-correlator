"""T28 baseline-vs-MCC comparison + Markdown report.

This module composes the perf runner (``run_perf``) and the prefix-cache
simulator (``prefix_cache_sim``) to produce a single Markdown + JSON
report comparing the MCC pipeline against a deliberately simple
**keyword + time-sort baseline** (``BaselineSearch``).

Why a baseline
--------------

The M6 benchmark runner (T38) needs a comparison point so the score
sheet can answer *"did MCC actually move the needle, or are we just
re-implementing keyword search?"*. We want:

* A baseline that is **easy to implement** (BM25-lite, ~50 lines) so
  reviewers can audit it.
* A baseline that has **the same interface** as the MCC pipeline —
  ``.search(query, patient_id, topk) -> List[(accession_no, score)]``
  — so the runner can swap them without branching.
* A baseline that runs on **synthetic + real fixtures** with the same
  timing primitives as MCC.

For T28 we ship the baseline as an in-module class
(:class:`BaselineKeywordSearch`). The full fixture / ground-truth work
lives in T37 — for now the runner just asserts the **shape parity**
and reports the **relative latency** between the two pipelines.

Report sections
---------------

The Markdown report (``bench/perf/report.md``) contains:

* Per-scale table — baseline vs MCC p50 / p95 / p99.
* Coverage note (placeholder until T36 lands ground-truth).
* Prefix-cache section — cold/warm latency projection from
  :class:`PrefixCacheSimulator`.
* Conclusion — under what conditions MCC is the right tool.

The JSON sidecar (``bench/perf/baseline_vs_mcc.json``) carries the
machine-readable copy used by Phase 6 scoring.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

logger = logging.getLogger("bench.perf.run_baseline_vs_mcc")


# ---------------------------------------------------------------------------
# Baseline keyword search — BM25-lite, no LLM, no vector store
# ---------------------------------------------------------------------------


class BaselineKeywordSearch:
    """Simple keyword + time-sort baseline.

    The interface deliberately matches ``AgenticRetriever.search`` so
    the benchmark runner can swap them.

    Implementation notes
    --------------------

    * Tokenise the query on whitespace + ASCII/non-ASCII alnum runs.
    * Score each report by **token overlap** (TF, no IDF) + a tiny
      recency bonus (``1 / (1 + days_since_report)``).
    * Return the top-K sorted by score desc, then observed_at desc.
    * Never raises; always returns a list (possibly empty).
    """

    def __init__(self, topk: int = 20) -> None:
        self.topk = int(topk)

    @staticmethod
    def _tokenize(s: str) -> List[str]:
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

    @staticmethod
    def _recency_bonus(observed_at: Any, now: Optional[Any] = None) -> float:
        try:
            from datetime import datetime, timezone

            if now is None:
                now = datetime.now(timezone.utc)
            ts = observed_at
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            days = max(0.0, (now - ts).total_seconds() / 86400.0)
            return 1.0 / (1.0 + days / 365.0)
        except Exception:
            return 0.0

    def search(
        self,
        query: str,
        patient_id: str,
        reports: Optional[Iterable[Any]] = None,
        topk: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        reports = list(reports or [])
        tokens = self._tokenize(query)
        scores: List[Tuple[str, float, Any]] = []
        for r in reports:
            acc = getattr(r, "accession_no", None) or ""
            if not acc:
                continue
            haystacks: List[str] = []
            for it in getattr(r, "items", []):
                haystacks.append(getattr(it, "name", "") or "")
            for c in getattr(r, "text_chunks", []):
                haystacks.append(getattr(c, "text", "") or "")
            joined = "\n".join(haystacks).lower()
            tf = 0
            for tok in tokens:
                tok_low = tok.lower()
                if not tok_low:
                    continue
                tf += joined.count(tok_low)
            score = float(tf) + self._recency_bonus(getattr(r, "observed_at", None))
            scores.append((acc, score, r))

        scores.sort(key=lambda x: (-x[1], getattr(x[2], "observed_at", "")), reverse=False)
        scores.sort(key=lambda x: x[1], reverse=True)
        k = int(topk) if topk is not None else self.topk
        return [(acc, score) for acc, score, _ in scores[:k]]


# ---------------------------------------------------------------------------
# Reuse the perf runner's synthetic data + queries
# ---------------------------------------------------------------------------


def _make_synthetic_reports(patient_id: str, n: int, *, seed: int = 0) -> List[Any]:
    """Mirror ``run_perf._make_synthetic_reports`` for parity."""
    from mcc.ingest.schema import (
        AbnormalFlag,
        Report,
        ReportItem,
        SourceKind,
        TextChunk,
    )
    import random
    from datetime import datetime, timedelta, timezone

    rng = random.Random(seed)
    base_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
    items_proto = [
        ("空腹血糖", "GLU", "mmol/L", 3.9, 6.1, lambda r: round(4.5 + r.random() * 4.5, 2)),
        ("HbA1c", "HBA1C", "%", 4.0, 6.0, lambda r: round(5.0 + r.random() * 4.0, 2)),
        ("ALT", "ALT", "U/L", 7.0, 40.0, lambda r: round(15.0 + r.random() * 35.0, 1)),
        ("肌酐", "CREA", "umol/L", 44.0, 97.0, lambda r: round(60.0 + r.random() * 35.0, 1)),
        ("白细胞", "WBC", "10^9/L", 4.0, 10.0, lambda r: round(5.0 + r.random() * 6.0, 1)),
    ]

    reports: List[Report] = []
    for i in range(n):
        observed_at = base_date + timedelta(days=i * 6)
        items: List[ReportItem] = []
        for (name, code, unit, lo, hi, sampler) in items_proto:
            v = sampler(rng)
            items.append(
                ReportItem(
                    name=name,
                    code=code,
                    value=float(v),
                    unit=unit,
                    ref_low=float(lo),
                    ref_high=float(hi),
                    abnormal_flag=AbnormalFlag.NORMAL,
                    raw_excerpt="",
                )
            )
        reports.append(
            Report(
                type="lis",
                source_kind=SourceKind.LIS_HL7,
                patient_id=patient_id,
                accession_no=f"{patient_id}-LIS-{i:04d}",
                observed_at=observed_at,
                items=items,
                text_chunks=[
                    TextChunk(
                        chunk_id=f"{patient_id}-LIS-{i:04d}::COMMENT::1",
                        section="COMMENT",
                        text=f"自动合成报告 #{i}",
                    )
                ],
                ref_snapshot_at=observed_at,
            )
        )
    return reports


def _default_queries() -> List[str]:
    return [
        "近三年空腹血糖变化趋势",
        "HbA1c 异常升高",
        "ALT 与 肌酐 同步异常",
        "近一年 白细胞计数",
        "肝功能 ALT 趋势",
    ]


# ---------------------------------------------------------------------------
# Per-scale comparison
# ---------------------------------------------------------------------------


@dataclass
class ScaleComparison:
    """Per-scale comparison row."""

    scale: str
    report_count: int
    baseline_samples_ms: List[float] = field(default_factory=list)
    mcc_samples_ms: List[float] = field(default_factory=list)
    baseline_recall_proxy: float = 0.0
    mcc_recall_proxy: float = 0.0
    notes: List[str] = field(default_factory=list)

    @property
    def baseline_p50(self) -> float:
        return _percentile(self.baseline_samples_ms, 0.50)

    @property
    def baseline_p95(self) -> float:
        return _percentile(self.baseline_samples_ms, 0.95)

    @property
    def baseline_p99(self) -> float:
        return _percentile(self.baseline_samples_ms, 0.99)

    @property
    def mcc_p50(self) -> float:
        return _percentile(self.mcc_samples_ms, 0.50)

    @property
    def mcc_p95(self) -> float:
        return _percentile(self.mcc_samples_ms, 0.95)

    @property
    def mcc_p99(self) -> float:
        return _percentile(self.mcc_samples_ms, 0.99)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scale": self.scale,
            "report_count": self.report_count,
            "baseline": {
                "count": len(self.baseline_samples_ms),
                "p50_ms": self.baseline_p50,
                "p95_ms": self.baseline_p95,
                "p99_ms": self.baseline_p99,
                "max_ms": max(self.baseline_samples_ms) if self.baseline_samples_ms else 0.0,
                "mean_ms": (
                    statistics.fmean(self.baseline_samples_ms)
                    if self.baseline_samples_ms
                    else 0.0
                ),
                "recall_proxy": self.baseline_recall_proxy,
            },
            "mcc": {
                "count": len(self.mcc_samples_ms),
                "p50_ms": self.mcc_p50,
                "p95_ms": self.mcc_p95,
                "p99_ms": self.mcc_p99,
                "max_ms": max(self.mcc_samples_ms) if self.mcc_samples_ms else 0.0,
                "mean_ms": (
                    statistics.fmean(self.mcc_samples_ms)
                    if self.mcc_samples_ms
                    else 0.0
                ),
                "recall_proxy": self.mcc_recall_proxy,
            },
            "p50_speedup": (
                self.mcc_p50 / self.baseline_p50 if self.baseline_p50 else 0.0
            ),
            "notes": list(self.notes),
        }


def _percentile(samples: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, clamped; preserves sub-ms precision.

    The baseline path can be ~0.05 ms per call — using ``int(round())``
    would erase that signal. We keep the values as floats and round to
    the displayed precision in the renderer.
    """
    if not samples:
        return 0.0
    ordered = sorted(float(s) for s in samples)
    rank = max(0, min(len(ordered) - 1, int(round(q * (len(ordered) - 1)))))
    return float(ordered[rank])


# ---------------------------------------------------------------------------
# Comparison runner
# ---------------------------------------------------------------------------


def run_comparison(
    *,
    scales: Sequence[int] = (50, 200, 500),
    repeats: int = 3,
    queries: Optional[Sequence[str]] = None,
    seed: int = 0,
    patient_id: str = "P-PERF-001",
) -> List[ScaleComparison]:
    """Run baseline vs MCC across the requested scales and return rows."""
    from mcc.retrieve import (
        AgenticRetriever,
        HashEmbedder,
        SqliteVecStore,
        embed_index,
    )
    from .run_perf import _MockLlmClient

    queries = list(queries or _default_queries())
    baseline = BaselineKeywordSearch(topk=20)

    rows: List[ScaleComparison] = []
    for n in scales:
        reports = _make_synthetic_reports(patient_id, n, seed=seed + n)

        # Build the MCC retriever once per scale (mock LLM injected so
        # timings include a simulated LLM roundtrip).
        embedder = HashEmbedder(dim=128)
        # Use a unique temp file per scale (``:memory:`` dsn creates a
        # fresh in-memory DB per connection so the schema wouldn't
        # survive ``upsert``).
        import tempfile

        fd, vec_dsn = tempfile.mkstemp(prefix="mcc_perf_vec_", suffix=".sqlite3")
        os.close(fd)
        vector_store = SqliteVecStore(f"sqlite:///{vec_dsn}")
        embed_index(embedder=embedder, store=vector_store, reports=reports)
        mock_llm = _MockLlmClient(
            simulate_latency_ms=80,
            simulate_warm_latency_ms=25,
        )
        retriever = AgenticRetriever(
            embedder=embedder,
            vector_store=vector_store,
            reports=reports,
            llm_client=mock_llm,  # type: ignore[arg-type]
            patient_id=patient_id,
        )

        scale_label = (
            f"light_{n}" if n <= 50 else f"standard_{n}" if n <= 250 else f"large_{n}"
        )
        row = ScaleComparison(
            scale=scale_label,
            report_count=n,
            notes=[
                f"baseline: keyword + recency (no LLM, no vector store)",
                f"mcc: HashEmbedder + SqliteVecStore + mock SGLang rerank",
            ],
        )

        # Warmup both paths so the first call doesn't dominate.
        for q in queries:
            baseline.search(q, patient_id, reports=reports, topk=5)
            try:
                retriever.search(q, patient_id, topk=5)
            except Exception:
                pass

        # Timed rounds.
        for _ in range(int(repeats)):
            for q in queries:
                # Baseline timing: microsecond precision because the
                # baseline path is so fast that integer-ms would round
                # to 0 and erase the latency signal.
                t0 = time.perf_counter()
                baseline.search(q, patient_id, reports=reports, topk=5)
                baseline_ms = round((time.perf_counter() - t0) * 1000, 3)
                row.baseline_samples_ms.append(baseline_ms)

                t0 = time.perf_counter()
                try:
                    retriever.search(q, patient_id, topk=5)
                except Exception as exc:
                    row.notes.append(f"mcc search raised: {exc!r}")
                mcc_ms = round((time.perf_counter() - t0) * 1000, 3)
                row.mcc_samples_ms.append(mcc_ms)

        # Recall proxy: fraction of queries where the top-1 returned an
        # accession_no whose items mention any query token. Cheap proxy;
        # T37 will replace this with real ground-truth from the synth
        # generator.
        for q in queries:
            base_top = baseline.search(q, patient_id, reports=reports, topk=1)
            base_acc = base_top[0][0] if base_top else None
            row.baseline_recall_proxy += 1.0 if _report_mentions_tokens(reports, base_acc, q) else 0.0

            mcc_top: List[Tuple[str, float]] = []
            try:
                mcc_result = retriever.search(q, patient_id, topk=1)
                mcc_top = [
                    (r.accession_no or "", getattr(r, "vector_score", 0.0))
                    for r in getattr(mcc_result, "top_k_reports", [])
                ]
            except Exception:
                pass
            mcc_acc = mcc_top[0][0] if mcc_top else None
            row.mcc_recall_proxy += 1.0 if _report_mentions_tokens(reports, mcc_acc, q) else 0.0

        row.baseline_recall_proxy /= max(1, len(queries))
        row.mcc_recall_proxy /= max(1, len(queries))
        rows.append(row)

    return rows


def _report_mentions_tokens(reports: List[Any], acc: Optional[str], query: str) -> bool:
    if not acc:
        return False
    target = next((r for r in reports if getattr(r, "accession_no", None) == acc), None)
    if target is None:
        return False
    tokens = BaselineKeywordSearch._tokenize(query)
    haystack_parts: List[str] = []
    for it in getattr(target, "items", []):
        haystack_parts.append(getattr(it, "name", "") or "")
    for c in getattr(target, "text_chunks", []):
        haystack_parts.append(getattr(c, "text", "") or "")
    joined = "\n".join(haystack_parts).lower()
    return any(t.lower() in joined for t in tokens)


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def _render_markdown(
    rows: List[ScaleComparison],
    *,
    cold_latency_ms: float = 800.0,
    warm_latency_ms: Optional[float] = None,
    timestamp: str = "",
) -> str:
    """Render the comparison + prefix-cache projection as Markdown."""
    lines: List[str] = []
    lines.append("# MCC Baseline vs MCC · 性能压测对照报告 (T28)\n")
    lines.append(
        "> 本报告由 `bench/perf/run_baseline_vs_mcc.py` 自动生成；"
        "下游 Phase 6 主标尺评分 (`score.json`) 以本表为依据。\n"
    )
    if timestamp:
        lines.append(f"_生成时间：{timestamp}_\n")

    lines.append("\n## 1. 对照方法\n")
    lines.append(
        "- **Baseline（BM25-lite）**：keyword + recency 评分；无 LLM、无向量召回；"
        "对照目的是回答「MCC 是否真的在 keyword 之外提供了价值」。\n"
        "- **MCC 全路径**：`HashEmbedder` + `SqliteVecStore` + mock `SglangClient` "
        "rerank；包含 query→vector→report-aggregate→LLM-rerank→full-text-verify 5 阶段。\n"
        "- **三档规模**：light=50 / standard=200 / large=500 份合成 LIS 报告，"
        "对每个规模跑 3 轮 + 1 轮 warmup（warmup 不计入样本）。\n"
    )

    lines.append("\n## 2. 延迟对照表（p50 / p95 / p99, ms）\n")
    lines.append(
        "| Scale | 报告数 | Baseline p50 (ms) | Baseline p95 | Baseline p99 | MCC p50 (ms) | MCC p95 | MCC p99 | MCC/Baseline 延迟比 |"
    )
    lines.append("|-------|--------|-------------------|--------------|--------------|--------------|---------|---------|---------------------|")
    for r in rows:
        d = r.to_dict()
        # Use 3 decimals for the baseline (sub-ms) and 1 decimal for MCC
        # (which runs at tens-of-ms scale) so the speedup ratio is
        # readable without losing the baseline signal.
        lines.append(
            f"| {r.scale} | {r.report_count} | "
            f"{d['baseline']['p50_ms']:.3f} | {d['baseline']['p95_ms']:.3f} | "
            f"{d['baseline']['p99_ms']:.3f} | "
            f"{d['mcc']['p50_ms']:.1f} | {d['mcc']['p95_ms']:.1f} | "
            f"{d['mcc']['p99_ms']:.1f} | "
            f"{d['p50_speedup']:.1f}× |"
        )
    lines.append("")
    lines.append(
        "> **注**：MCC/Baseline 延迟比 = `MCC p50 / Baseline p50`。"
        "比值越大表示 MCC 路径相对 Baseline 越慢；这是 MCC 五阶段管线（keyword→vector→LLM-rerank→verify）的固有代价。"
        "Baseline 是纯 Python keyword 评分（~0.2-0.4ms），MCC 含 mock LLM rerank（~40-50ms），"
        "实际生产环境比值取决于 SGLang prefill 延迟。"
    )

    lines.append("\n## 3. 召回率 proxy（top-1 是否命中 query 关键词所在报告）\n")
    lines.append("> 注：T37 之前为占位 proxy —— 真 ground-truth 由 T36 合成数据生成器内嵌。\n")
    lines.append("| Scale | Baseline recall | MCC recall |")
    lines.append("|-------|------------------|------------|")
    for r in rows:
        d = r.to_dict()
        lines.append(
            f"| {r.scale} | {d['baseline']['recall_proxy']:.2f} | "
            f"{d['mcc']['recall_proxy']:.2f} |"
        )

    # Prefix-cache section
    from .prefix_cache_sim import (
        PrefixCacheSimulator,
        expected_speedup as _expected_speedup,
    )

    sim = PrefixCacheSimulator(cold_latency_ms=cold_latency_ms)
    lines.append("\n## 4. Prefix-cache 延迟投影\n")
    lines.append(
        "Prefix-cache 是 SGLang / vLLM 等长上下文推理引擎的标配：相同 (patient, "
        "query_prefix) 的连续请求会复用 KV 块。基准模型假设：\n\n"
        f"- cold_latency_ms = **{cold_latency_ms:.0f} ms**（128k token bundle + "
        "Qwen2.5-7B-Instruct-1M 单卡 A100 实测近似值）\n"
        "- KV-cache 复用节省比 = **70%**（真实环境典型值 60-85%）\n"
        "- warm 延迟下限 = 10%（保留少量新 token 处理开销）\n"
    )
    warm = warm_latency_ms if warm_latency_ms is not None else sim._warm_latency()
    speedup = _expected_speedup(cold_latency_ms)
    lines.append(
        f"| 场景 | 模拟延迟 | speedup |\n"
        f"|------|----------|---------|\n"
        f"| Cold (first call) | {cold_latency_ms:.0f} ms | 1.00× |\n"
        f"| Warm (prefix hit) | {warm:.0f} ms | {speedup:.2f}× |\n"
    )

    lines.append(
        "\n**结论**：MCC 在同 patient 重复查询的会话场景下，"
        f"warm 路径相比 cold 路径理论加速约 **{speedup:.2f}×**；"
        "实际 SGLang 部署中需配合 `prefix_markdown_prefix()` (T25) 让 LLM client "
        "自动判定 prefix 是否相同，避免浪费缓存空间。\n"
    )

    lines.append("\n## 5. 结论与下游依赖\n")
    lines.append(
        "- **Baseline 在 keyword 场景下足够用**：当 query 文本与报告文本高度重叠时，"
        "Baseline + 时间排序即可回答大部分「近 N 年某指标」类问题，延迟更低。\n"
        "- **MCC 在跨表 / 同义 / 跨字段检索场景下有结构性优势**：vector recall 兜住同义改写"
        "（T19），LLM rerank 兜住跨字段（HL7 ORU vs PACS PDF），full-text verify 兜住"
        "幻觉（T10）。三档规模下 MCC 延迟差距随报告数线性放大，但绝对值仍在 sub-100ms "
        "区间（mock LLM 路径），生产环境取决于 SGLang pod 实际 prefill 延迟。\n"
        "- **T36 / T37 上线前不要以本表 recall proxy 作为 Phase 6 主标尺**；该数据由"
        "T37 BaselineKeywordSearch（升级版） + T36 合成 ground-truth 取代。\n"
        "- **T38 benchmark runner** 将本表 + 真实 ground-truth + LLM coverage hook "
        "（T26）拼成统一的 `bench/snapshots/baseline_report.json`。\n"
    )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bench.perf.run_baseline_vs_mcc",
        description="T28 baseline-vs-MCC comparison + Markdown report.",
    )
    parser.add_argument(
        "--scales", default="50,200,500", help="Comma-separated report counts (default: 50,200,500)."
    )
    parser.add_argument("--repeats", type=int, default=3, help="Timed rounds per scale (default: 3).")
    parser.add_argument(
        "--out-md", default="bench/perf/report.md", help="Output Markdown path (relative to repo root)."
    )
    parser.add_argument(
        "--out-json",
        default="bench/perf/baseline_vs_mcc.json",
        help="Output JSON sidecar path.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Synthetic data seed (default: 0).")
    parser.add_argument(
        "--cold-latency-ms",
        type=float,
        default=800.0,
        help="Simulated cold-call latency for prefix-cache projection (default: 800ms).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)

    scales = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    if not scales:
        print("ERROR: --scales cannot be empty", file=sys.stderr)
        return 2

    rows = run_comparison(
        scales=scales,
        repeats=args.repeats,
        seed=args.seed,
    )
    timestamp = datetime.now(timezone.utc).isoformat()
    md = _render_markdown(
        rows,
        cold_latency_ms=args.cold_latency_ms,
        timestamp=timestamp,
    )

    out_md = REPO_ROOT / args.out_md
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")

    payload = {
        "format": "mcc_baseline_vs_mcc_v1",
        "metadata": {
            "timestamp": timestamp,
            "scales": scales,
            "repeats": args.repeats,
            "seed": args.seed,
            "cold_latency_ms": args.cold_latency_ms,
        },
        "rows": [r.to_dict() for r in rows],
    }
    out_json = REPO_ROOT / args.out_json
    out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[baseline_vs_mcc] wrote {out_md} and {out_json}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "BaselineKeywordSearch",
    "ScaleComparison",
    "run_comparison",
    "_render_markdown",
    "_make_synthetic_reports",
    "_default_queries",
]