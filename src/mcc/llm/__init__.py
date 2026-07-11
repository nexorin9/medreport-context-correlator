"""MedReport Context Correlator — M2 LLM channel (T10).

Public surface:

* :class:`~mcc.llm.client.SglangClient` — OpenAI-compatible HTTP client.
* :class:`~mcc.llm.client.SglangClientConfig` — frozen config dataclass.
* :class:`~mcc.llm.client.LlmCallResult` — successful-call telemetry container.
* :class:`~mcc.llm.client.LlmUnavailable` — typed failure exception.
* :func:`~mcc.llm.prompt_templates.build_diff_summary_prompt` — prompt builder.
* :class:`~mcc.llm.prompt_templates.PromptBundle` — typed prompt.
* :data:`~mcc.llm.prompt_templates.PROMPT_TEMPLATE_VERSION` — current version.
* :class:`~mcc.llm.summarizer.LlmSummarizer` — validate-and-shape wrapper.
* :class:`~mcc.llm.summarizer.SummarizerResult` — successful audit-safe output.
* :class:`~mcc.llm.summarizer.DegradedSummary` — degraded-mode fallback shape.
* :class:`~mcc.llm.summarizer.HighLevelFinding` — structured bullet.
* :class:`~mcc.llm.summarizer.LlmValidationError` — raised on bad LLM output.
* :func:`~mcc.llm.coverage_hook.score_llm_against_ground_truth` — optional
  T26 coverage eval hook (M6 benchmark + Phase 6 ``score.json``).
* :func:`~mcc.llm.coverage_hook.extract_referenced_diff_points` — pull
  DiffPoint-shaped shims out of a SummarizerResult for benchmark snapshots.
* :func:`~mcc.llm.coverage_hook.summarizer_to_audit_safe` — JSON-safe dict
  helper for benchmark snapshots.
* :class:`~mcc.llm.coverage_hook.LLMCoverageHookResult` — composite result.
* :class:`~mcc.llm.router.LLMRouter` — auto-detecting GPU/CPU endpoint
  multiplexer (T34; one-shot docker-compose deployment).
* :class:`~mcc.llm.router.LLMRouterConfig` — frozen router config.
* :class:`~mcc.llm.router.RouterState` — current active endpoint state.
* :func:`~mcc.llm.router.get_default_router` — process-level singleton.

Stable inter-module contracts:

* The summarizer never raises on LLM failure — it returns a
  :class:`DegradedSummary` so the diff pipeline can render degraded mode
  uniformly. Callers detect the degraded branch via ``is_degraded`` or
  by comparing types.
* Every successful result carries ``watermark='ai_summary=true'`` and
  ``disclaimer='本输出为信息汇总参考，不构成诊断建议。'`` so the audit
  middleware (T31) can assert presence without reconstructing them.
* The coverage hook (T26) is *optional* — the summarizer never imports
  it. Benchmark runners and Phase 6 producers call it explicitly.
* The router exposes ``is_using_gpu`` / ``active_endpoint`` / state
  transitions via :func:`LLMRouter.metrics_snapshot`; the FastAPI
  ``/metrics`` endpoint (T12 + T34) re-exports them as Prometheus
  gauges so flight inspectors can verify the GPU fallback path.
"""

from __future__ import annotations

from mcc.llm.client import (
    LlmCallResult,
    LlmUnavailable,
    SglangClient,
    SglangClientConfig,
)
from mcc.llm.coverage_hook import (
    LLMCoverageHookResult,
    extract_referenced_diff_points,
    score_llm_against_ground_truth,
    summarizer_to_audit_safe,
)
from mcc.llm.prompt_templates import (
    PROMPT_TEMPLATE_VERSION,
    PromptBundle,
    build_diff_summary_prompt,
)
from mcc.llm.router import (
    LLMRouter,
    LLMRouterConfig,
    RouterState,
    get_default_router,
    reset_default_router,
)
from mcc.llm.summarizer import (
    DegradedSummary,
    HighLevelFinding,
    LlmSummarizer,
    LlmValidationError,
    SummarizerResult,
)
from mcc.llm.streaming import stream_chat_completions

__all__ = [
    "DegradedSummary",
    "HighLevelFinding",
    "LLMCoverageHookResult",
    "LLMRouter",
    "LLMRouterConfig",
    "LlmCallResult",
    "LlmSummarizer",
    "LlmUnavailable",
    "LlmValidationError",
    "PROMPT_TEMPLATE_VERSION",
    "PromptBundle",
    "RouterState",
    "SglangClient",
    "SglangClientConfig",
    "SummarizerResult",
    "build_diff_summary_prompt",
    "extract_referenced_diff_points",
    "get_default_router",
    "reset_default_router",
    "score_llm_against_ground_truth",
    "summarizer_to_audit_safe",
    "stream_chat_completions",
]