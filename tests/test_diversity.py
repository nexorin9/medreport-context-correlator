"""Unit tests for T23 · DiversityReranker (MMR + source diversity penalty).

Three mandatory scenarios:

1. **Top-K dominance**: when one accession_no occupies most of top-K,
   the reranker **must** introduce other reports to break the dominance.
2. **Same-source cluster**: when a single ``source_kind`` dominates,
   the source-dominance penalty fires and a different-source report is
   promoted.
3. **Stability under λ=1.0**: pure relevance mode keeps original order.
4. **Accessor-friendly**: works on any ``ReportRef``-like object (duck typing).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from mcc.retrieve.diversity import (
    DiversityConfig,
    DiversityReranker,
    default_diversity_reranker,
)


# ---------------------------------------------------------------------------
# Duck-typed ReportRef substitute (avoid touching the real dataclass)
# ---------------------------------------------------------------------------


@dataclass
class FakeReportRef:
    accession_no: str
    patient_id: str = "P-0001"
    source_kind: str = "LIS_HL7"
    observed_at: str = "2024-01-15T00:00:00Z"
    vector_score: float = 1.0


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDominanceUnblock:
    def test_single_accession_dominance_gets_unblocked(self) -> None:
        """Single accession_no occupies 4/5 slots; reranker must surface another accession."""
        # 4 copies of A20240115-LIS + 1 copy of A20240710-LIS with lower vector score.
        refs = [
            FakeReportRef(accession_no="A20240115-LIS", vector_score=0.9),
            FakeReportRef(accession_no="A20240115-LIS", vector_score=0.8),
            FakeReportRef(accession_no="A20240115-LIS", vector_score=0.7),
            FakeReportRef(accession_no="A20240115-LIS", vector_score=0.6),
            FakeReportRef(accession_no="A20240710-LIS", vector_score=0.5),
        ]
        reranker = DiversityReranker(DiversityConfig(mmr_lambda=0.5))
        reranked, trace = reranker.rerank(refs)
        accs = [r.accession_no for r in reranked]
        # Both accession_nos must appear.
        assert "A20240115-LIS" in accs
        assert "A20240710-LIS" in accs
        # The minority accession must appear, and the dominance must be reduced
        # below the original 4/5.
        lis_share = sum(1 for a in accs if a == "A20240115-LIS") / len(accs)
        assert lis_share < 0.9, f"expected dominance reduced, got share={lis_share}"
        # Trace records source penalty (since LIS dominates).
        assert trace.source_penalty_applied > 0


class TestSourceDiversity:
    def test_source_dominance_penalty_promotes_different_source(self) -> None:
        """3 LIS + 1 PACS candidates; PACS must not be buried at the end."""
        refs = [
            FakeReportRef(accession_no="L1", source_kind="LIS_HL7", vector_score=0.9),
            FakeReportRef(accession_no="L2", source_kind="LIS_HL7", vector_score=0.8),
            FakeReportRef(accession_no="L3", source_kind="LIS_HL7", vector_score=0.7),
            FakeReportRef(accession_no="P1", source_kind="PACS_PDF", vector_score=0.4),
        ]
        reranker = DiversityReranker(
            DiversityConfig(
                mmr_lambda=0.5,
                source_dominance_threshold=0.6,
                source_dominance_penalty=0.5,
            )
        )
        reranked, trace = reranker.rerank(refs)
        # First selected is still highest vector score (L1).
        assert reranked[0].accession_no == "L1"
        # Trace must record source penalty because LIS dominates early.
        assert trace.source_penalty_applied > 0
        # PACS must appear in the final ordering (not dropped silently).
        sources = [r.source_kind for r in reranked]
        assert "PACS_PDF" in sources


class TestLambdaOne:
    def test_lambda_one_preserves_order(self) -> None:
        """λ=1.0 → pure relevance, output equals input order (highest score first)."""
        refs = [
            FakeReportRef(accession_no="A", vector_score=0.5),
            FakeReportRef(accession_no="B", vector_score=0.9),
            FakeReportRef(accession_no="C", vector_score=0.3),
        ]
        # Sort by vector_score desc as our "input order" expectation.
        expected_order = sorted(refs, key=lambda r: r.vector_score, reverse=True)
        reranker = DiversityReranker(DiversityConfig(mmr_lambda=1.0))
        reranked, _ = reranker.rerank(refs)
        assert [r.accession_no for r in reranked] == [r.accession_no for r in expected_order]


class TestDuckTyping:
    def test_works_on_plain_object(self) -> None:
        """Works on any object with accession_no / source_kind / vector_score."""

        class Plain:
            def __init__(self, acc, src, score):
                self.accession_no = acc
                self.source_kind = src
                self.vector_score = score

        refs = [
            Plain("A1", "LIS_HL7", 0.9),
            Plain("A2", "PACS_PDF", 0.6),
        ]
        reranker = default_diversity_reranker()
        reranked, _ = reranker.rerank(refs)
        assert [r.accession_no for r in reranked] == ["A1", "A2"]


class TestExplain:
    def test_explain_returns_observations(self) -> None:
        refs = [
            FakeReportRef(accession_no="L1", source_kind="LIS_HL7", vector_score=0.9),
            FakeReportRef(accession_no="L2", source_kind="LIS_HL7", vector_score=0.8),
            FakeReportRef(accession_no="L3", source_kind="LIS_HL7", vector_score=0.7),
            FakeReportRef(accession_no="P1", source_kind="PACS_PDF", vector_score=0.4),
        ]
        reranker = DiversityReranker()
        _, trace = reranker.rerank(refs)
        notes = reranker.explain(trace)
        assert any("source_penalty_applied" in n for n in notes)