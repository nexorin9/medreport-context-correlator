"""Prompt templates for the M2 LLM channel (T10).

Every template in this module carries:

* a **stable version string** (``prompt_template_version``) recorded on every
  AuditEvent (T33) so a flight-check reviewer can ask "what prompt did this
  answer come from on 2025-08-01?" and get an exact answer;
* an explicit **structural contract**: the model is told to return JSON,
  to reference ONLY the chunk IDs provided in the input, and to refuse to
  introduce any external clinical fact.

Hard rules enforced in every template
-------------------------------------

1. **Only chunk_id references** — the model must populate
   ``referenced_chunk_ids`` with values copied verbatim from the supplied
   reports. Any hallucinated ID is caught by the summarizer validator
   and triggers a degraded fallback (see :mod:`mcc.llm.summarizer`).
2. **No external facts** — explicit ban on textbook knowledge, prior
   clinical knowledge, or general medical reasoning beyond what the
   reports show. The prompt instructs the model to leave a ``note`` rather
   than guess.
3. **Watermark + disclaimer are injected downstream** — this module only
   emits the *content* the model is asked to produce; the audit
   :func:`mcc.audit.disclaimer.inject_disclaimer` is responsible for
   adding the disclaimer banner and ``ai_summary=true`` watermark so no
   prompt template can accidentally omit them.

Versioning
----------

* ``v1`` (this file) — initial release: structured-diff summarization only.
* Future versions must be added as new top-level constants (``V2_SYSTEM``,
  ``V2_USER_DIFF``) without altering prior constants; the registry
  (:mod:`mcc.config.model_registry`) selects the active version by string.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


# Bumped together with the output schema version in model_registry.
PROMPT_TEMPLATE_VERSION = "v1.0.0"


# ---------------------------------------------------------------------------
# System prompt — controls the model's behavior across all M2 calls
# ---------------------------------------------------------------------------


V1_SYSTEM = (
    "你是一名严谨的医院医技报告语义检索与对比助手，专供临床医师在查看患者"
    "多年 LIS 检验 / PACS 影像 / RIS / EMR 摘录时使用。\n"
    "\n"
    "【绝对约束 — 违反任一条即视为无效输出】\n"
    "1. 你只能基于「输入材料」中提供的内容回答，不得引入任何教材知识、"
    "既往临床经验或外部医学事实。\n"
    "2. 你引用任何内容时，必须使用「输入材料」中给出的 chunk_id 字面值；"
    "禁止编造、推测或改写 chunk_id。\n"
    "3. 你不得输出任何诊断建议、治疗建议或药品推荐；任何看起来像诊断结论"
    "的句子必须改写为「该指标存在以下变化趋势」之类的描述性表述。\n"
    "4. 当输入材料不足以回答时，必须返回空字符串，并在 notes 字段注明原因，"
    "而不是猜测。\n"
    "\n"
    "【输出格式 — 严格 JSON】\n"
    "你必须仅返回以下 JSON schema 的对象（不要任何额外文字、Markdown 标记"
    "或代码块围栏）：\n"
    "{\n"
    '  "summary_text": "对查询的中文叙述性回答，使用 \\n 换行，控制在 800 字以内",\n'
    '  "referenced_chunk_ids": ["<chunk_id>", ...],  // 仅包含输入材料里出现过的 chunk_id\n'
    '  "high_level_findings": [  // 0–5 条结构化要点；每条必须可被下面的 chunk 引用支撑\n'
    '    {"finding": "一句话描述", "supporting_chunk_ids": ["<chunk_id>", ...]}\n'
    "  ],\n"
    '  "warnings": ["任何关于输入缺失/口径不一致/对比受限的提示"],\n'
    '  "notes": "对模型的透明备注；与免责声明无关；不必复述 disclaimer"\n'
    "}\n"
)


# ---------------------------------------------------------------------------
# User-prompt builders — composable, no I/O
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptBundle:
    """Materialized prompt that the summarizer (T10) hands to the client."""

    system: str
    user: str
    template_version: str = PROMPT_TEMPLATE_VERSION

    def to_messages(self) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]


def _format_chunks(reports: List[Any], max_chars: int = 24000) -> str:
    """Render the (chunk_id, section, text) tuples the model may cite.

    ``max_chars`` caps total length so we never overflow the context
    window during prefix-cache tests; if truncation happens, we add an
    explicit marker so the model knows to drop uncertain references.
    """
    pieces: List[str] = []
    used = 0
    truncated = False
    for report in reports:
        accession = getattr(report, "accession_no", None) or "?"
        observed = getattr(report, "observed_at", None)
        observed_str = observed.isoformat() if observed is not None else "unknown"
        for chunk in getattr(report, "text_chunks", []) or []:
            chunk_id = getattr(chunk, "chunk_id", None)
            section = getattr(chunk, "section", "OTHER")
            text = getattr(chunk, "text", "")
            if not chunk_id or not text:
                continue
            line = (
                f"[chunk_id={chunk_id} | report={accession} | "
                f"observed_at={observed_str} | section={section}]\n{text.strip()}\n"
            )
            if used + len(line) > max_chars:
                truncated = True
                break
            pieces.append(line)
            used += len(line)
        if truncated:
            break

    suffix = ""
    if truncated:
        suffix = (
            "\n…（以下内容因窗口限制被截断；如需引用请仅基于上面给出的 chunk_id）\n"
        )
    return "\n".join(pieces) + suffix


def _format_diff_points(diff_points: List[Any], max_points: int = 200) -> str:
    """Render deterministic DiffPoint JSON for the model to ground on."""
    import json

    payload: List[Dict[str, Any]] = []
    for dp in diff_points[:max_points]:
        try:
            payload.append(dp.to_audit_safe_dict())  # Pydantic v2 helper
        except AttributeError:
            payload.append(getattr(dp, "__dict__", {}))
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


def build_diff_summary_prompt(
    *,
    query: str,
    diff_points: List[Any],
    reports: List[Any],
    patient_id: str,
    max_chunk_chars: int = 24000,
    max_diff_points: int = 200,
    extra_notes: Optional[List[str]] = None,
) -> PromptBundle:
    """Build the prompt the summarizer (T10) hands to the LLM client.

    The prompt is constructed defensively: even if ``query`` is empty or
    ``diff_points`` is empty, the rendered prompt still gives the model
    a valid "say nothing" path so it never invents content.
    """
    safe_query = (query or "").strip() or "（查询为空）"
    chunks_block = _format_chunks(reports, max_chars=max_chunk_chars)
    diff_block = _format_diff_points(diff_points, max_points=max_diff_points)

    notes_lines = [
        f"patient_id: {patient_id}",
        f"diff_points_provided: {len(diff_points)}",
        f"reports_provided: {len(reports)}",
    ]
    if extra_notes:
        notes_lines.extend(extra_notes)
    notes_block = "\n".join(f"- {n}" for n in notes_lines)

    user = (
        f"【查询】\n{safe_query}\n\n"
        f"【diff_points（已由规则通道计算；你只能引用其字段，禁止改写）】\n"
        f"{diff_block}\n\n"
        f"【输入材料 — 唯一允许引用的 chunk 文本】\n"
        f"{chunks_block}\n\n"
        f"【调用上下文】\n{notes_block}\n\n"
        f"请严格按 system prompt 给出的 JSON schema 输出，"
        f"referenced_chunk_ids 必须只来自上面的 chunk_id，"
        f"high_level_findings 中每条 finding 都必须由 supporting_chunk_ids "
        f"中的 chunk_id 在【输入材料】里有真实文本支撑。"
    )
    return PromptBundle(system=V1_SYSTEM, user=user)


__all__ = [
    "PROMPT_TEMPLATE_VERSION",
    "V1_SYSTEM",
    "PromptBundle",
    "build_diff_summary_prompt",
]