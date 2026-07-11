"""Unit tests for the M2 AgenticRetriever (T8).

Three scenarios are mandatory per the task:

1. **Happy-path recall**: query → keyword filter + vector recall → at
   least one relevant report returned.
2. **Hallucination pruning**: a fake LLM returns accession_no values
   that aren't in the candidate set; those values must be discarded
   and counted in ``hallucination_discarded``.
3. **Degraded fallback**: LLM client raises ``LLMUnavailable``; the
   retriever must still return a non-empty ``top_k_reports`` ranked by
   vector score (with ``degraded=True``).

The tests use the deterministic ``HashEmbedder`` + ``SqliteVecStore``
wiring (see ``conftest.py``) so no model download or external DB is
needed.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List

import pytest

from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)
from mcc.retrieve import (
    AgenticRetriever,
    HashEmbedder,
    LLMUnavailable,
    SqliteVecStore,
    embed_index,
)
from mcc.retrieve.router import SglangClient


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _ts(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


@pytest.fixture()
def sample_reports() -> List[Report]:
    """A handful of synthetic reports covering LIS + PACS shapes."""
    r1 = Report(
        type="LIS - 血脂血糖",
        source_kind=SourceKind.LIS_HL7,
        patient_id="P-0001",
        accession_no="A20240115-LIS",
        observed_at=_ts(2024, 1, 15),
        items=[
            ReportItem(
                name="空腹血糖",
                code="FPG",
                value=6.2,
                unit="mmol/L",
                ref_low=3.9,
                ref_high=6.1,
                abnormal_flag=AbnormalFlag.HIGH,
                raw_excerpt="FPG: 6.2",
            ),
            ReportItem(
                name="糖化血红蛋白",
                code="HbA1c",
                value=5.4,
                unit="%",
                ref_low=4.0,
                ref_high=6.0,
                abnormal_flag=AbnormalFlag.NORMAL,
                raw_excerpt="HbA1c: 5.4",
            ),
        ],
        text_chunks=[
            TextChunk(
                chunk_id="r1::comment-1",
                section="COMMENT",
                text="无明显临床症状，建议定期随访",
            ),
        ],
        ref_snapshot_at=_ts(2024, 1, 1),
    )
    r2 = Report(
        type="PACS - 胸部CT",
        source_kind=SourceKind.PACS_PDF,
        patient_id="P-0001",
        accession_no="A20240320-CT",
        observed_at=_ts(2024, 3, 20),
        items=[],
        text_chunks=[
            TextChunk(
                chunk_id="r2::impression-1",
                section="IMPRESSION",
                text="右肺下叶磨玻璃影约 8mm，边界欠清，建议随访。",
            ),
            TextChunk(
                chunk_id="r2::finding-1",
                section="FINDING",
                text="右下叶后基底段见部分实性结节。",
            ),
        ],
        ref_snapshot_at=_ts(2024, 3, 20),
    )
    r3 = Report(
        type="LIS - 血脂血糖",
        source_kind=SourceKind.LIS_HL7,
        patient_id="P-0001",
        accession_no="A20240710-LIS",
        observed_at=_ts(2024, 7, 10),
        items=[
            ReportItem(
                name="空腹血糖",
                code="FPG",
                value=7.1,
                unit="mmol/L",
                ref_low=3.9,
                ref_high=6.1,
                abnormal_flag=AbnormalFlag.HIGH,
                raw_excerpt="FPG: 7.1",
            ),
        ],
        text_chunks=[
            TextChunk(
                chunk_id="r3::comment-1",
                section="COMMENT",
                text="建议复查糖化血红蛋白",
            ),
        ],
        ref_snapshot_at=_ts(2024, 7, 1),
    )
    return [r1, r2, r3]


@pytest.fixture()
def vec_store(tmp_data_dir, sample_reports) -> SqliteVecStore:
    """An indexed SqliteVecStore with all sample reports."""
    store = SqliteVecStore(dsn=f"sqlite:///{tmp_data_dir / 'router_vec.sqlite3'}")
    embed_index(HashEmbedder(dim=128), store, sample_reports)
    return store


# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------


class _StubLLM:
    """Generic stub LLM client that returns a configurable string."""

    def __init__(self, content: str = "", raise_unavailable: bool = False) -> None:
        self._content = content
        self._raise = raise_unavailable
        self.call_count = 0

    def rerank(self, query: str, candidates) -> str:  # type: ignore[override]
        self.call_count += 1
        if self._raise:
            raise LLMUnavailable("simulated LLM unavailable")
        return self._content


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestHappyPath:
    def test_keyword_only_recall_returns_relevant_reports(
        self, vec_store, sample_reports
    ) -> None:
        """No LLM (degraded), keyword filter still surfaces relevant reports."""
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=sample_reports,
            llm_client=None,
        )
        result = retriever.search("空腹血糖", "P-0001")
        assert not result.degraded  # keyword-only is not "degraded"
        # Both LIS reports mention 空腹血糖; PACS CT does not.
        accession_nos = [r.accession_no for r in result.top_k_reports]
        assert "A20240115-LIS" in accession_nos
        assert "A20240710-LIS" in accession_nos
        assert "A20240320-CT" not in accession_nos
        # Stages trace records the path.
        assert any("keyword_filter" in s for s in result.stages_trace)
        assert any("vector_recall" in s for s in result.stages_trace)
        assert result.llm_called is False

    def test_rerank_with_llm_orders_top_match_first(
        self, vec_store, sample_reports
    ) -> None:
        """LLM re-rank correctly promotes the LIS report for a 糖化 query."""
        llm = _StubLLM(
            content=json.dumps(
                {
                    "accession_no_list": [
                        "A20240115-LIS",
                        "A20240710-LIS",
                        "A20240320-CT",
                    ],
                    "rationale": "HbA1c 在 LIS 报告中",
                },
                ensure_ascii=False,
            )
        )
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=sample_reports,
            llm_client=llm,
        )
        result = retriever.search("糖化血红蛋白", "P-0001")
        assert llm.call_count == 1
        assert result.llm_called is True
        assert result.used_rerank is True
        assert not result.degraded
        # The first result must be the LIS report the LLM ranked #1.
        assert result.top_k_reports[0].accession_no == "A20240115-LIS"
        assert result.top_k_reports[0].rerank_score == 1.0
        # Rationale is surfaced on the top-1.
        assert "HbA1c" in result.top_k_reports[0].rationale

    def test_empty_query_returns_empty_result_with_warning(
        self, vec_store, sample_reports
    ) -> None:
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=sample_reports,
            llm_client=None,
        )
        result = retriever.search("", "P-0001")
        assert result.top_k_reports == []
        assert result.raw_hits == []
        assert any("empty query" in w for w in result.warnings)


class TestHallucination:
    def test_llm_hallucinated_accession_nos_are_discarded(
        self, vec_store, sample_reports
    ) -> None:
        """LLM returns a fake accession_no that isn't in the candidates."""
        llm = _StubLLM(
            content=json.dumps(
                {
                    "accession_no_list": [
                        "FAKE-9999-LIS",          # not in candidates
                        "A20240115-LIS",          # real
                        "ANOTHER-FAKE",           # not in candidates
                        "A20240710-LIS",          # real
                    ],
                    "rationale": "I made some up",
                },
                ensure_ascii=False,
            )
        )
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=sample_reports,
            llm_client=llm,
        )
        result = retriever.search("血糖 趋势", "P-0001")
        # Hallucinated IDs must be dropped, real IDs preserved.
        ordered = [r.accession_no for r in result.top_k_reports if r.accession_no]
        assert "FAKE-9999-LIS" not in ordered
        assert "ANOTHER-FAKE" not in ordered
        # At least one hallucination was discarded.
        assert result.hallucination_discarded >= 1
        # The valid IDs are still surfaced.
        assert "A20240115-LIS" in ordered
        assert "A20240710-LIS" in ordered

    def test_llm_code_fence_wrapping_still_parses(
        self, vec_store, sample_reports
    ) -> None:
        """Some LLMs wrap JSON in ```json ... ```; we should still parse it."""
        content = (
            "```json\n"
            + json.dumps(
                {
                    "accession_no_list": ["A20240115-LIS"],
                    "rationale": "top match",
                },
                ensure_ascii=False,
            )
            + "\n```"
        )
        llm = _StubLLM(content=content)
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=sample_reports,
            llm_client=llm,
        )
        result = retriever.search("HbA1c 变化", "P-0001")
        assert result.used_rerank
        assert result.top_k_reports[0].accession_no == "A20240115-LIS"

    def test_llm_invalid_json_is_treated_as_degraded(
        self, vec_store, sample_reports
    ) -> None:
        llm = _StubLLM(content="not-json-at-all")
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=sample_reports,
            llm_client=llm,
        )
        result = retriever.search("血糖", "P-0001")
        # Even when LLM is bad, we still surface the vector-ranked reports.
        assert result.degraded
        assert any("rerank" in w for w in result.warnings)
        accession_nos = [r.accession_no for r in result.top_k_reports]
        assert "A20240115-LIS" in accession_nos


class TestDegradedFallback:
    def test_llm_unavailable_triggers_keyword_fallback(
        self, vec_store, sample_reports
    ) -> None:
        llm = _StubLLM(raise_unavailable=True)
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=sample_reports,
            llm_client=llm,
        )
        result = retriever.search("肺结节 CT", "P-0001")
        # LLM was attempted but raised; retriever degrades gracefully.
        assert result.llm_called is False  # we catch before marking success
        assert result.degraded is True
        assert result.degraded_reason and "rerank_unavailable" in result.degraded_reason
        # But we still surface the relevant CT report via vector+keyword.
        accession_nos = [r.accession_no for r in result.top_k_reports]
        assert "A20240320-CT" in accession_nos
        # Hallucination count is zero — we never got past the LLM call.
        assert result.hallucination_discarded == 0

    def test_no_llm_client_means_keyword_only_no_degraded_flag(
        self, vec_store, sample_reports
    ) -> None:
        """If the caller never wires an LLM, that's not 'degraded' — it's deliberate."""
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=sample_reports,
            llm_client=None,
        )
        result = retriever.search("糖化血红蛋白", "P-0001")
        assert result.degraded is False
        assert result.llm_called is False
        assert result.used_rerank is False
        # At least the LIS report with HbA1c must be in the top-K.
        accession_nos = [r.accession_no for r in result.top_k_reports]
        assert "A20240115-LIS" in accession_nos


class TestSglangClient:
    def test_unconfigured_endpoint_raises(self) -> None:
        import os

        saved = os.environ.pop("LLM_OPENAI_COMPAT_URL", None)
        try:
            client = SglangClient()
            assert client.available is False
            with pytest.raises(LLMUnavailable):
                client.rerank("test", [{"accession_no": "x", "text_snippet": ""}])
        finally:
            if saved is not None:
                os.environ["LLM_OPENAI_COMPAT_URL"] = saved


class TestSearchResultSerialization:
    def test_to_dict_round_trip(
        self, vec_store, sample_reports
    ) -> None:
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=sample_reports,
            llm_client=None,
        )
        result = retriever.search("HbA1c", "P-0001")
        d = result.to_dict()
        assert d["query"] == "HbA1c"
        assert d["patient_id"] == "P-0001"
        assert isinstance(d["top_k_reports"], list)
        assert isinstance(d["raw_hits"], list)
        assert isinstance(d["warnings"], list)
        assert isinstance(d["stages_trace"], list)
        # JSON-roundtrip is safe.
        json.dumps(d, ensure_ascii=False)


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------


class TestSearchReportCLI:
    def test_search_report_help_runs(self) -> None:
        from typer.testing import CliRunner

        from mcc.cli.search_report import app

        runner = CliRunner()
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "agentic retrieval" in result.output.lower()