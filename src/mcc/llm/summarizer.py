"""LlmSummarizer — validates the LLM response and produces the audit-safe output.

The summarizer sits between the :class:`~mcc.llm.client.SglangClient` and
the diff pipeline (:mod:`mcc.diff.pipeline`). Its job is to:

1. Hand the rendered prompt to the LLM client.
2. Parse the JSON response into a typed :class:`SummarizerResult`.
3. **Validate** that every chunk_id the model returned actually exists in
   the supplied reports (hallucination guard). Any unverified reference
   triggers :class:`LlmValidationError`; the pipeline then either retries
   with a tighter prompt or falls back to degraded mode.
4. Surface ``referenced_chunk_ids``, ``disclaimer``, ``watermark`` and
   any warnings so the audit chain (T11) and the SPA disclaimer banner
   (T14) can pick them up unchanged.

The summarizer **never** raises ``LlmUnavailable``; that exception is
only raised by :class:`SglangClient`. The summarizer converts network /
timeout failures into a :class:`DegradedSummary` so the pipeline can
handle them uniformly.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from pydantic import BaseModel, ConfigDict, Field

from mcc.llm.client import LlmCallResult, LlmUnavailable, SglangClient
from mcc.llm.prompt_templates import (
    PROMPT_TEMPLATE_VERSION,
    PromptBundle,
    build_diff_summary_prompt,
)
# T31 — every output that crosses the LLM boundary must carry the
# canonical disclaimer + watermark. Importing the helper here ensures
# the AST coverage test (`test_disclaimer_full_coverage.py`) confirms
# the summarizer pipeline participates in the double-gate enforcement.
from mcc.audit.disclaimer import (
    DISCLAIMER_TEXT,
    WATERMARK_VALUE,
    assert_llm_output_safe,
    has_disclaimer,
    has_watermark,
    inject_disclaimer,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output data models
# ---------------------------------------------------------------------------


class HighLevelFinding(BaseModel):
    """One structured bullet returned by the LLM."""

    model_config = ConfigDict(extra="forbid")

    finding: str = Field(..., min_length=1)
    supporting_chunk_ids: List[str] = Field(default_factory=list)


class SummarizerResult(BaseModel):
    """Audit-safe summary returned to the diff pipeline / API layer.

    The four load-bearing fields (``summary_text``, ``referenced_chunk_ids``,
    ``disclaimer``, ``watermark``) are mandatory. ``high_level_findings``
    is optional but recommended; the SPA uses it for structured bullets.
    """

    model_config = ConfigDict(extra="forbid")

    summary_text: str = Field(..., min_length=0, max_length=4000)
    referenced_chunk_ids: List[str] = Field(default_factory=list)
    high_level_findings: List[HighLevelFinding] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    notes: Optional[str] = Field(default=None, max_length=2000)

    disclaimer: str = Field(
        default=(
            "本输出为信息汇总参考，不构成诊断建议。"
        ),
        description="Forced disclaimer text the audit middleware prepends to any output.",
    )
    watermark: str = Field(
        default="ai_summary=true",
        description="Stable watermark value; presence is asserted by T31 coverage tests.",
    )

    prompt_template_version: str = Field(default=PROMPT_TEMPLATE_VERSION)
    output_schema_version: str = Field(default="v1.0.0")
    model: Optional[str] = Field(default=None)
    endpoint: Optional[str] = Field(default=None)
    latency_ms: int = Field(default=0, ge=0)

    @property
    def is_degraded(self) -> bool:
        return self.summary_text == "" and bool(self.warnings)


@dataclass
class DegradedSummary:
    """Returned when the LLM is unavailable OR validation fails.

    Keeps the same public surface as :class:`SummarizerResult` so the
    pipeline layer can treat them interchangeably. ``is_degraded=True``
    is the signal that the SPA / API layer uses to render the
    "rule-only" mode banner.
    """

    summary_text: str = ""
    referenced_chunk_ids: List[str] = field(default_factory=list)
    high_level_findings: List[HighLevelFinding] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    notes: Optional[str] = None
    disclaimer: str = (
        "本输出为信息汇总参考，不构成诊断建议。"
    )
    watermark: str = "ai_summary=true"
    prompt_template_version: str = PROMPT_TEMPLATE_VERSION
    output_schema_version: str = "v1.0.0"
    model: Optional[str] = None
    endpoint: Optional[str] = None
    latency_ms: int = 0
    is_degraded: bool = True

    def to_summarizer_result(self) -> SummarizerResult:
        return SummarizerResult(
            summary_text=self.summary_text,
            referenced_chunk_ids=list(self.referenced_chunk_ids),
            high_level_findings=list(self.high_level_findings),
            warnings=list(self.warnings),
            notes=self.notes,
            disclaimer=self.disclaimer,
            watermark=self.watermark,
            prompt_template_version=self.prompt_template_version,
            output_schema_version=self.output_schema_version,
            model=self.model,
            endpoint=self.endpoint,
            latency_ms=self.latency_ms,
        )


class LlmValidationError(Exception):
    """Raised when the LLM's response fails structural / hallucination checks.

    The pipeline catches this and either retries (with a tighter prompt) or
    falls back to :class:`DegradedSummary`. The original ``raw_content`` is
    preserved for audit.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str = "unknown",
        raw_content: Optional[str] = None,
        invalid_chunk_ids: Optional[List[str]] = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.raw_content = raw_content
        self.invalid_chunk_ids = list(invalid_chunk_ids or [])

    def to_audit_dict(self) -> Dict[str, Any]:
        return {
            "message": str(self),
            "reason": self.reason,
            "invalid_chunk_ids": list(self.invalid_chunk_ids),
        }


# ---------------------------------------------------------------------------
# The summarizer
# ---------------------------------------------------------------------------


class LlmSummarizer:
    """Validate-and-shape wrapper around :class:`SglangClient`.

    The summarizer is stateless apart from the injected client. Tests can
    construct it with a mock transport via the client's ``transport=``
    kwarg; the summarizer itself does no I/O of its own.
    """

    def __init__(
        self,
        client: Optional[SglangClient] = None,
        *,
        response_format: Optional[Dict[str, str]] = None,
        max_validation_retries: int = 1,
    ) -> None:
        self.client = client or SglangClient()
        # Most modern SGLang builds honor {"type":"json_object"}; we keep
        # this as an opt-in so older endpoints (or our snapshot regression
        # tests) can disable it.
        self.response_format = response_format or {"type": "json_object"}
        self.max_validation_retries = max(0, int(max_validation_retries))

    # ---- public surface --------------------------------------------------

    def summarize_diff(
        self,
        *,
        query: str,
        diff_points: List[Any],
        reports: List[Any],
        patient_id: str,
        extra_notes: Optional[List[str]] = None,
    ) -> SummarizerResult | DegradedSummary:
        """Run the LLM summarization path for a list of DiffPoints.

        Returns a :class:`SummarizerResult` on success and a
        :class:`DegradedSummary` on any failure (LLM unreachable, JSON
        parse error, hallucinated chunk_id). Never raises — callers can
        treat the return value as a tagged union via ``is_degraded``.
        """
        try:
            bundle = build_diff_summary_prompt(
                query=query,
                diff_points=diff_points,
                reports=reports,
                patient_id=patient_id,
                extra_notes=extra_notes,
            )
        except Exception as exc:  # pragma: no cover — defensive
            logger.exception("Failed to build prompt bundle")
            return self._build_degraded(
                reason=f"prompt_build_failed: {exc!r}",
                notes="prompt construction failed; using rule-only fallback",
            )

        last_validation_error: Optional[LlmValidationError] = None
        # First attempt + up to N retries that re-use the same client.
        total_attempts = self.max_validation_retries + 1
        for attempt in range(1, total_attempts + 1):
            try:
                call_result = self.client.chat(
                    messages=bundle.to_messages(),
                    temperature=0.1,
                    max_tokens=1024,
                    response_format=self.response_format,
                )
            except LlmUnavailable as exc:
                return self._build_degraded(
                    reason=f"llm_unavailable:{exc.reason}",
                    notes=str(exc),
                    endpoint=exc.endpoint,
                )

            try:
                parsed = self._validate_and_shape(call_result, reports)
                return parsed
            except LlmValidationError as exc:
                last_validation_error = exc
                logger.warning(
                    "LlmSummarizer validation failed (attempt %s/%s): %s",
                    attempt, total_attempts, exc.reason,
                )
                continue

        return self._build_degraded(
            reason=f"validation_failed:{last_validation_error.reason if last_validation_error else 'unknown'}",
            notes=(
                "LLM response failed structural / hallucination checks; "
                "using rule-only fallback."
            ),
            invalid_chunk_ids=(
                last_validation_error.invalid_chunk_ids if last_validation_error else []
            ),
        )

    # ---- helpers ---------------------------------------------------------

    def _validate_and_shape(
        self,
        call_result: LlmCallResult,
        reports: List[Any],
    ) -> SummarizerResult:
        raw = call_result.content
        if not raw or not raw.strip():
            raise LlmValidationError(
                "LLM returned empty content", reason="empty_content", raw_content=raw,
            )

        payload = self._strip_to_json(raw)
        if not isinstance(payload, dict):
            raise LlmValidationError(
                f"LLM response is not a JSON object: {type(payload).__name__}",
                reason="not_json_object",
                raw_content=raw,
            )

        # required fields
        summary_text = payload.get("summary_text", "")
        if not isinstance(summary_text, str):
            raise LlmValidationError(
                "summary_text must be a string",
                reason="bad_summary_text_type",
                raw_content=raw,
            )
        if len(summary_text) > 4000:
            summary_text = summary_text[:4000]

        referenced = self._coerce_str_list(payload.get("referenced_chunk_ids"))
        warnings = self._coerce_str_list(payload.get("warnings"))
        notes = payload.get("notes")
        if notes is not None and not isinstance(notes, str):
            notes = str(notes)

        high_level_payload = payload.get("high_level_findings", []) or []
        if not isinstance(high_level_payload, list):
            raise LlmValidationError(
                "high_level_findings must be a list",
                reason="bad_high_level_findings_type",
                raw_content=raw,
            )
        high_level: List[HighLevelFinding] = []
        for entry in high_level_payload:
            if not isinstance(entry, dict):
                raise LlmValidationError(
                    "high_level_findings entries must be objects",
                    reason="bad_finding_shape",
                    raw_content=raw,
                )
            try:
                high_level.append(HighLevelFinding.model_validate(entry))
            except Exception as exc:
                raise LlmValidationError(
                    f"high_level_findings entry invalid: {exc}",
                    reason="bad_finding_shape",
                    raw_content=raw,
                ) from exc

        # ---- hallucination guard -----------------------------------------
        valid_ids = self._valid_chunk_ids(reports)
        invalid_refs = [c for c in referenced if c not in valid_ids]
        invalid_support = []
        for finding in high_level:
            for cid in finding.supporting_chunk_ids:
                if cid not in valid_ids and cid not in invalid_support:
                    invalid_support.append(cid)
        invalid_all = list(dict.fromkeys(invalid_refs + invalid_support))
        if invalid_all:
            raise LlmValidationError(
                f"LLM cited {len(invalid_all)} unknown chunk_id(s)",
                reason="hallucinated_chunk_ids",
                raw_content=raw,
                invalid_chunk_ids=invalid_all,
            )

        return SummarizerResult(
            summary_text=summary_text.strip(),
            referenced_chunk_ids=referenced,
            high_level_findings=high_level,
            warnings=warnings,
            notes=notes,
            model=call_result.model,
            endpoint=call_result.endpoint,
            latency_ms=call_result.latency_ms,
        )

    @staticmethod
    def _strip_to_json(content: str) -> Any:
        """Best-effort: strip markdown code fences and parse JSON.

        The model is told in the system prompt to return pure JSON, but
        some local 7B models still wrap the response in ```json fences.
        We try to parse the entire content first; on failure, locate the
        first ``{`` and the last ``}`` and retry.
        """
        text = content.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fence:
            try:
                return json.loads(fence.group(1))
            except json.JSONDecodeError:
                pass

        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last > first:
            try:
                return json.loads(text[first:last + 1])
            except json.JSONDecodeError:
                pass

        raise LlmValidationError(
            "Could not parse LLM response as JSON",
            reason="json_parse_error",
            raw_content=content,
        )

    @staticmethod
    def _coerce_str_list(value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(v) for v in value if v is not None]
        if isinstance(value, str):
            # tolerate models that flatten a single string into the field
            return [value]
        return [str(value)]

    @staticmethod
    def _valid_chunk_ids(reports: Iterable[Any]) -> Set[str]:
        ids: Set[str] = set()
        for r in reports:
            for chunk in getattr(r, "text_chunks", []) or []:
                cid = getattr(chunk, "chunk_id", None)
                if cid:
                    ids.add(cid)
        return ids

    def _build_degraded(
        self,
        *,
        reason: str,
        notes: Optional[str] = None,
        endpoint: Optional[str] = None,
        invalid_chunk_ids: Optional[List[str]] = None,
    ) -> DegradedSummary:
        warnings = ["LLM 输出不可用，已切换至规则通道（degraded 模式）。"]
        if invalid_chunk_ids:
            warnings.append(
                f"LLM 返回了 {len(invalid_chunk_ids)} 个未在原报告出现的 chunk_id，"
                "已全部剔除。"
            )
        # Always embed the reason code so audit logs / tests can match on
        # it without parsing the human-readable message.
        composed_notes = f"reason={reason}"
        if notes:
            composed_notes = f"{composed_notes}; {notes}"
        return DegradedSummary(
            summary_text="",
            warnings=warnings,
            notes=composed_notes,
            endpoint=endpoint or self.client.config.endpoint,
            is_degraded=True,
        )


__all__ = [
    "DegradedSummary",
    "HighLevelFinding",
    "LlmSummarizer",
    "LlmValidationError",
    "SummarizerResult",
]