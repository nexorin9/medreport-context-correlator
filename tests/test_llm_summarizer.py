"""Tests for mcc.llm.summarizer.LlmSummarizer (T10).

Coverage matrix:

1. Happy path — LLM returns a clean JSON object that references real
   chunk IDs → SummarizerResult with disclaimer + watermark present.
2. **Hallucinated chunk_id** — LLM cites a chunk_id that does not exist
   in any of the provided reports → falls back to DegradedSummary.
3. **JSON parse error** — LLM returns a non-JSON body → DegradedSummary.
4. **LLM unavailable** — SglangClient.chat raises LlmUnavailable →
   DegradedSummary with reason in notes.
5. **Forced degraded mode** — summarizer built with a degraded client →
   DegradedSummary without ever hitting the network.
6. **Disclaimer + watermark invariants** — every successful result MUST
   carry ``watermark='ai_summary=true'`` and the standard disclaimer
   string. Required by T31 coverage tests; asserted here as the
   contract source.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from mcc.diff.diff_engine import detect_all
from mcc.diff.diff_point_detector import DiffPointDetector, detect
from mcc.diff.models import DiffPoint
from mcc.diff.pipeline import DiffPipeline, PipelineResult, keyword_summary
from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)
from mcc.llm.client import LlmUnavailable, SglangClient, SglangClientConfig
from mcc.llm.prompt_templates import (
    PROMPT_TEMPLATE_VERSION,
    build_diff_summary_prompt,
)
from mcc.llm.summarizer import (
    DegradedSummary,
    LlmSummarizer,
    SummarizerResult,
)


# ---------------------------------------------------------------------------
# Helpers — synthetic reports + diff points
# ---------------------------------------------------------------------------


def _mk_report(
    *,
    accession: str,
    patient_id: str,
    items: List[ReportItem],
    observed_at: datetime,
    chunks: List[TextChunk],
) -> Report:
    return Report(
        type="LIS - 血常规",
        source_kind=SourceKind.LIS_HL7,
        patient_id=patient_id,
        accession_no=accession,
        observed_at=observed_at,
        items=items,
        text_chunks=chunks,
        ref_snapshot_at=observed_at,
    )


def _mk_chunk(chunk_id: str, text: str, section: str = "IMPRESSION") -> TextChunk:
    return TextChunk(chunk_id=chunk_id, section=section, text=text)


def _mk_item(name: str, value: float, unit: str = "mmol/L") -> ReportItem:
    return ReportItem(name=name, value=value, unit=unit, abnormal_flag=AbnormalFlag.NORMAL)


@pytest.fixture()
def sample_patient() -> Dict[str, Any]:
    patient_id = "PID-TEST-001"
    base = datetime(2023, 1, 1, tzinfo=timezone.utc)
    reports = [
        _mk_report(
            accession="ACC-1",
            patient_id=patient_id,
            items=[_mk_item("空腹血糖", 6.2)],
            observed_at=base,
            chunks=[
                _mk_chunk("chunk-1-1", "空腹血糖 6.2 mmol/L，在参考范围 3.9-6.1 上限附近。", "COMMENT"),
            ],
        ),
        _mk_report(
            accession="ACC-2",
            patient_id=patient_id,
            items=[_mk_item("空腹血糖", 7.1)],
            observed_at=base.replace(year=2024),
            chunks=[
                _mk_chunk("chunk-2-1", "空腹血糖 7.1 mmol/L，已超过 6.1 上限。", "COMMENT"),
            ],
        ),
    ]
    diff_points = detect_all(reports=reports, patient_id=patient_id).diff_points
    assert diff_points, "fixture invariant: at least one diff point expected"
    return {"patient_id": patient_id, "reports": reports, "diff_points": diff_points}


# ---------------------------------------------------------------------------
# Transport helpers — return canned JSON the way SGLang would
# ---------------------------------------------------------------------------


def _llm_response(content: str) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "model": "Qwen2.5-7B-Instruct-AWQ",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }


def _ok_summary_payload(referenced_ids: List[str]) -> str:
    payload = {
        "summary_text": "近两年空腹血糖从 6.2 上升至 7.1，跨过参考上限。",
        "referenced_chunk_ids": referenced_ids,
        "high_level_findings": [
            {
                "finding": "空腹血糖持续升高",
                "supporting_chunk_ids": [referenced_ids[0]] if referenced_ids else [],
            }
        ],
        "warnings": [],
        "notes": "rule channel provided 1 diff point",
    }
    return json.dumps(payload, ensure_ascii=False)


def _make_client(handler) -> SglangClient:
    cfg = SglangClientConfig(
        endpoint="http://mock-llm.local/v1",
        model_name="mock-llm",
        timeout_s=2.0,
        max_retries=0,
    )
    return SglangClient(config=cfg, transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_summarizer_happy_path_returns_summarizer_result(sample_patient) -> None:
    pid = sample_patient["patient_id"]
    referenced = ["chunk-1-1", "chunk-2-1"]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_llm_response(_ok_summary_payload(referenced)))

    client = _make_client(handler)
    summarizer = LlmSummarizer(client=client)
    result = summarizer.summarize_diff(
        query="近两年空腹血糖变化",
        diff_points=sample_patient["diff_points"],
        reports=sample_patient["reports"],
        patient_id=pid,
    )

    assert isinstance(result, SummarizerResult)
    assert not isinstance(result, DegradedSummary)
    assert result.summary_text.startswith("近两年空腹血糖")
    assert result.referenced_chunk_ids == referenced
    assert result.disclaimer == "本输出为信息汇总参考，不构成诊断建议。"
    assert result.watermark == "ai_summary=true"
    assert result.prompt_template_version == PROMPT_TEMPLATE_VERSION
    assert result.high_level_findings and result.high_level_findings[0].finding


# ---------------------------------------------------------------------------
# Hallucinated chunk_id → degraded
# ---------------------------------------------------------------------------


def test_summarizer_hallucinated_chunk_id_falls_back_to_degraded(sample_patient) -> None:
    pid = sample_patient["patient_id"]
    payload = {
        "summary_text": "此回答引用了不存在的 chunk。",
        "referenced_chunk_ids": ["chunk-1-1", "chunk-FAKE-001"],
        "high_level_findings": [],
        "warnings": [],
        "notes": "",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_llm_response(json.dumps(payload, ensure_ascii=False)))

    client = _make_client(handler)
    summarizer = LlmSummarizer(client=client)
    result = summarizer.summarize_diff(
        query="any",
        diff_points=sample_patient["diff_points"],
        reports=sample_patient["reports"],
        patient_id=pid,
    )

    assert isinstance(result, DegradedSummary)
    assert result.is_degraded is True
    assert result.warnings and any("LLM 输出不可用" in w for w in result.warnings)
    assert any("未在原报告出现" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# JSON parse error → degraded
# ---------------------------------------------------------------------------


def test_summarizer_json_parse_error_falls_back_to_degraded(sample_patient) -> None:
    pid = sample_patient["patient_id"]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_llm_response("not-json-at-all"))

    client = _make_client(handler)
    summarizer = LlmSummarizer(client=client)
    result = summarizer.summarize_diff(
        query="q",
        diff_points=sample_patient["diff_points"],
        reports=sample_patient["reports"],
        patient_id=pid,
    )
    assert isinstance(result, DegradedSummary)
    assert result.is_degraded is True
    assert any("LLM 输出不可用" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# LLM unavailable → degraded
# ---------------------------------------------------------------------------


def test_summarizer_llm_unavailable_falls_back_to_degraded(sample_patient) -> None:
    pid = sample_patient["patient_id"]

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("simulated timeout", request=request)

    client = _make_client(handler)
    summarizer = LlmSummarizer(client=client)
    result = summarizer.summarize_diff(
        query="q",
        diff_points=sample_patient["diff_points"],
        reports=sample_patient["reports"],
        patient_id=pid,
    )
    assert isinstance(result, DegradedSummary)
    assert result.is_degraded is True
    assert result.notes and "timeout" in result.notes
    assert any("LLM 输出不可用" in w for w in result.warnings)
    assert result.disclaimer == "本输出为信息汇总参考，不构成诊断建议。"
    assert result.watermark == "ai_summary=true"


# ---------------------------------------------------------------------------
# Forced-degraded (MCC_DEGRADED=true) → degraded without I/O
# ---------------------------------------------------------------------------


def test_summarizer_forced_degraded_short_circuits(sample_patient) -> None:
    cfg = SglangClientConfig(
        endpoint="http://mock-llm.local/v1",
        model_name="mock-llm",
        timeout_s=2.0,
        max_retries=0,
        force_degraded=True,
    )
    # Transport that explodes if used.
    client = SglangClient(config=cfg, transport=httpx.MockTransport(
        lambda req: (_ for _ in ()).throw(AssertionError("should not be called"))
    ))
    summarizer = LlmSummarizer(client=client)
    result = summarizer.summarize_diff(
        query="q",
        diff_points=sample_patient["diff_points"],
        reports=sample_patient["reports"],
        patient_id="PID-TEST-001",
    )
    assert isinstance(result, DegradedSummary)
    assert result.is_degraded is True
    assert result.notes and "force_degraded" in result.notes


# ---------------------------------------------------------------------------
# Watermark / disclaimer invariants — required by T31 coverage tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", [
    "happy",
    "hallucinated",
    "json_parse",
    "timeout",
    "force_degraded",
])
def test_summarizer_disclaimer_and_watermark_present(scenario, sample_patient) -> None:
    """No matter which branch fires, the output MUST carry disclaimer + watermark."""
    pid = sample_patient["patient_id"]
    referenced = ["chunk-1-1", "chunk-2-1"]

    def json_handler(_request: httpx.Request) -> httpx.Response:
        if scenario == "happy":
            body = _llm_response(_ok_summary_payload(referenced))
        elif scenario == "hallucinated":
            payload = {
                "summary_text": "x",
                "referenced_chunk_ids": ["chunk-FAKE"],
                "high_level_findings": [],
                "warnings": [],
                "notes": "",
            }
            body = _llm_response(json.dumps(payload, ensure_ascii=False))
        elif scenario == "json_parse":
            body = _llm_response("not-json")
        elif scenario == "timeout":
            raise httpx.TimeoutException("simulated", request=_request)
        else:  # pragma: no cover — not used
            body = _llm_response("{}")

        if scenario == "timeout":
            raise httpx.TimeoutException("simulated", request=_request)
        return httpx.Response(200, json=body)

    if scenario == "force_degraded":
        cfg = SglangClientConfig(
            endpoint="http://mock-llm.local/v1",
            model_name="mock-llm",
            timeout_s=2.0,
            max_retries=0,
            force_degraded=True,
        )
        client = SglangClient(config=cfg)
    else:
        client = _make_client(json_handler)

    summarizer = LlmSummarizer(client=client)
    result = summarizer.summarize_diff(
        query="q",
        diff_points=sample_patient["diff_points"],
        reports=sample_patient["reports"],
        patient_id=pid,
    )
    assert result.disclaimer == "本输出为信息汇总参考，不构成诊断建议。"
    assert result.watermark == "ai_summary=true"


# ---------------------------------------------------------------------------
# DiffPipeline integration
# ---------------------------------------------------------------------------


def test_pipeline_degraded_branch_uses_keyword_summary(sample_patient) -> None:
    pid = sample_patient["patient_id"]

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("simulated", request=_request)

    client = _make_client(handler)
    summarizer = LlmSummarizer(client=client)
    pipeline = DiffPipeline(summarizer=summarizer)

    result = pipeline.run(
        query="近两年空腹血糖变化",
        reports=sample_patient["reports"],
        patient_id=pid,
    )
    assert isinstance(result, PipelineResult)
    assert result.degraded is True
    assert result.degraded_reason and "timeout" in result.degraded_reason
    assert result.keyword_summary
    assert "空腹血糖" in result.keyword_summary or "无差异点" in result.keyword_summary
    assert result.llm_summary.disclaimer == "本输出为信息汇总参考，不构成诊断建议。"
    assert result.llm_summary.watermark == "ai_summary=true"


def test_pipeline_happy_path_carries_llm_text(sample_patient) -> None:
    pid = sample_patient["patient_id"]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_llm_response(_ok_summary_payload(["chunk-1-1", "chunk-2-1"])))

    client = _make_client(handler)
    summarizer = LlmSummarizer(client=client)
    pipeline = DiffPipeline(summarizer=summarizer)

    result = pipeline.run(
        query="近两年空腹血糖变化",
        reports=sample_patient["reports"],
        patient_id=pid,
    )
    assert result.degraded is False
    assert result.llm_summary.summary_text.startswith("近两年空腹血糖")
    assert result.keyword_summary  # always populated
    assert result.diff_points  # rule channel ran