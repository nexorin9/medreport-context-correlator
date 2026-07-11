"""Integration tests for T23 · diversity reranker + time anchor through AgenticRetriever.

These tests verify the **end-to-end** wiring: the ``AgenticRetriever``
pipeline applies diversity + time-anchor stages after LLM re-rank, and
the resulting ``SearchResult`` carries the expected observability fields.

Scenarios:

1. **Diversity applied by default**: even without LLM, the re-rank
   stage uses diversity → ``diversity_applied=True`` in result.
2. **Time anchor accepted**: passing a window that covers all reports →
   ``out_of_window_count=0`` and all reports kept.
3. **Time anchor filters**: passing a narrow window drops / down-weights
   out-of-window reports and emits the time_anchor payload.
4. **Disabling both**: setting ``enable_diversity=False`` and
   ``enable_time_anchor=False`` preserves the previous T8 ordering
   without any diversity / time-anchor output.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List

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
    SqliteVecStore,
    embed_index,
)


def _ts(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


class _TW:
    """Tiny TimeWindow stand-in for the T23 integration test."""

    def __init__(self, start: str, end: str, label: str) -> None:
        self.start = datetime.fromisoformat(start.replace("Z", "+00:00"))
        self.end = datetime.fromisoformat(end.replace("Z", "+00:00"))
        self.label = label


@pytest.fixture()
def multi_year_reports() -> List[Report]:
    """Three LIS + one PACS across two years (2022 + 2024)."""
    return [
        Report(
            type="LIS - 血脂血糖",
            source_kind=SourceKind.LIS_HL7,
            patient_id="P-0001",
            accession_no="A20220601-LIS",
            observed_at=_ts(2022, 6, 1),
            items=[ReportItem(name="空腹血糖", code="FPG", value=5.5, unit="mmol/L",
                              ref_low=3.9, ref_high=6.1, abnormal_flag=AbnormalFlag.NORMAL,
                              raw_excerpt="FPG: 5.5")],
            text_chunks=[TextChunk(chunk_id="r1::c1", section="COMMENT", text="2022 baseline")],
            ref_snapshot_at=_ts(2022, 6, 1),
        ),
        Report(
            type="LIS - 血脂血糖",
            source_kind=SourceKind.LIS_HL7,
            patient_id="P-0001",
            accession_no="A20240115-LIS",
            observed_at=_ts(2024, 1, 15),
            items=[ReportItem(name="空腹血糖", code="FPG", value=6.5, unit="mmol/L",
                              ref_low=3.9, ref_high=6.1, abnormal_flag=AbnormalFlag.HIGH,
                              raw_excerpt="FPG: 6.5")],
            text_chunks=[TextChunk(chunk_id="r2::c1", section="COMMENT", text="2024 Q1")],
            ref_snapshot_at=_ts(2024, 1, 1),
        ),
        Report(
            type="LIS - 血脂血糖",
            source_kind=SourceKind.LIS_HL7,
            patient_id="P-0001",
            accession_no="A20240710-LIS",
            observed_at=_ts(2024, 7, 10),
            items=[ReportItem(name="空腹血糖", code="FPG", value=7.2, unit="mmol/L",
                              ref_low=3.9, ref_high=6.1, abnormal_flag=AbnormalFlag.HIGH,
                              raw_excerpt="FPG: 7.2")],
            text_chunks=[TextChunk(chunk_id="r3::c1", section="COMMENT", text="2024 Q3")],
            ref_snapshot_at=_ts(2024, 7, 1),
        ),
        Report(
            type="PACS - 胸部CT",
            source_kind=SourceKind.PACS_PDF,
            patient_id="P-0001",
            accession_no="A20240320-CT",
            observed_at=_ts(2024, 3, 20),
            items=[],
            text_chunks=[TextChunk(chunk_id="r4::c1", section="IMPRESSION",
                                   text="右肺下叶磨玻璃影约 8mm")],
            ref_snapshot_at=_ts(2024, 3, 20),
        ),
    ]


@pytest.fixture()
def vec_store(tmp_data_dir, multi_year_reports) -> SqliteVecStore:
    store = SqliteVecStore(dsn=f"sqlite:///{tmp_data_dir / 'integration_vec.sqlite3'}")
    embed_index(HashEmbedder(dim=128), store, multi_year_reports)
    return store


class TestDiversityApplied:
    def test_diversity_runs_by_default(self, vec_store, multi_year_reports) -> None:
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=multi_year_reports,
            llm_client=None,
        )
        result = retriever.search("空腹血糖", "P-0001")
        assert result.diversity_applied is True
        # trace records the diversity stage
        assert any("diversity:" in s for s in result.stages_trace)


class TestTimeAnchorEndToEnd:
    def test_window_covers_all_keeps_all(self, vec_store, multi_year_reports) -> None:
        tw = _TW("2022-01-01T00:00:00Z", "2025-01-01T00:00:00Z", "2022-2025")
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=multi_year_reports,
            llm_client=None,
        )
        result = retriever.search("空腹血糖", "P-0001", time_window=tw)
        assert result.time_anchor is not None
        # Keyword filter on "空腹血糖" only keeps LIS reports (PACS CT is text-only
        # about lung GGO → doesn't share the term). So 3 reports reach the time
        # anchor stage. All 3 are in window.
        assert result.time_anchor["in_window_count"] == 3
        assert result.time_anchor["out_of_window_count"] == 0
        assert result.time_anchor["dropped_count"] == 0
        # All three LIS accession_nos kept.
        accs = sorted(r.accession_no for r in result.top_k_reports if r.accession_no)
        assert accs == sorted([
            "A20220601-LIS", "A20240115-LIS", "A20240710-LIS"
        ])

    def test_narrow_window_demotes_2022(self, vec_store, multi_year_reports) -> None:
        tw = _TW("2023-12-01T00:00:00Z", "2025-12-31T23:59:59Z", "近 2 年")
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=multi_year_reports,
            llm_client=None,
        )
        result = retriever.search("空腹血糖", "P-0001", time_window=tw)
        assert result.time_anchor is not None
        # 2022 report is out-of-window; default policy is 'downweight' → kept but
        # reported as downweighted.
        assert result.time_anchor["out_of_window_count"] == 1
        assert result.time_anchor["downweighted_count"] == 1
        # The 2022 accession is still present (downweight policy) but ranked last.
        accs = [r.accession_no for r in result.top_k_reports if r.accession_no]
        assert "A20220601-LIS" in accs
        # Last position is the 2022 report.
        assert accs[-1] == "A20220601-LIS"
        # Stage trace records the time_anchor step.
        assert any("time_anchor:" in s for s in result.stages_trace)

    def test_no_window_means_no_time_anchor(self, vec_store, multi_year_reports) -> None:
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=multi_year_reports,
            llm_client=None,
        )
        result = retriever.search("空腹血糖", "P-0001")
        # time_window is None → time_anchor stays None and trace is "skipped".
        assert result.time_anchor is None
        assert any("time_anchor:skipped" in s for s in result.stages_trace)


class TestDisabledFlags:
    def test_disable_both(self, vec_store, multi_year_reports) -> None:
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=multi_year_reports,
            llm_client=None,
            enable_diversity=False,
            enable_time_anchor=False,
        )
        result = retriever.search("空腹血糖", "P-0001", time_window=_TW(
            "2024-01-01T00:00:00Z", "2024-12-31T23:59:59Z", "2024"
        ))
        # Both disabled → no diversity_applied and no time_anchor payload.
        assert result.diversity_applied is False
        assert result.time_anchor is None
        # stages_trace records neither diversity nor time_anchor.
        assert not any("diversity:" in s for s in result.stages_trace)
        assert not any("time_anchor:policy=" in s for s in result.stages_trace)


class TestSearchResultShape:
    def test_search_result_to_dict_has_new_fields(self, vec_store, multi_year_reports) -> None:
        retriever = AgenticRetriever(
            embedder=HashEmbedder(dim=128),
            vector_store=vec_store,
            reports=multi_year_reports,
            llm_client=None,
        )
        result = retriever.search("空腹血糖", "P-0001")
        d = result.to_dict()
        assert "diversity_applied" in d
        assert "diversity_penalty_count" in d
        assert "diversity_pairs_replaced" in d
        assert "time_anchor" in d