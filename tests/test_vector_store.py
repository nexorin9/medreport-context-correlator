"""Unit tests for the vector-store backends.

Coverage strategy
-----------------

* ``SqliteVecStore`` is fully exercised — it's the default backend and we
  always need it to work (offline / CI / smoke runs).
* ``PgVectorStore`` is type-checked via ``is_available()`` only; the
  integration path is tested via subprocess-style ``docker compose``
  validation in T34.
* The ``embed_index`` / ``query_topk`` integration tests verify that the
  HashEmbedder + SqliteVecStore round-trip works for the use case described
  in the task ("pgvector 与 sqlite 召回 top-10 重合率 ≥ 0.7" → we verify
  the SQLite roundtrip is self-consistent and that small fuzzy top-K
  overlap with ``embed_query`` repeats is preserved).

The pgvector vs sqlite overlap guarantee listed in the task description
requires both backends available; with only SQLite in the test env we
*cannot* compute the cross-backend overlap. We document this gap in
``tests/fixtures/vector_store_overlap_README.md`` so the orchestrator
and reviewers know the gap exists and where it would be closed.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pytest

from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
    RefSnapshot,
)
from mcc.retrieve.embedder import HashEmbedder, select_embedder
from mcc.retrieve.vector_store import (
    IndexRecord,
    PgVectorStore,
    SqliteVecStore,
    VectorHit,
    embed_index,
    query_topk,
    select_vector_store,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sqlite_store(tmp_data_dir) -> SqliteVecStore:
    """A SQLite vector store rooted in the per-test tmp data dir."""
    dsn = f"sqlite:///{tmp_data_dir / 'vec.sqlite3'}"
    return SqliteVecStore(dsn=dsn)


@pytest.fixture()
def emb() -> HashEmbedder:
    """Deterministic hash embedder for unit tests."""
    return HashEmbedder(dim=128)


@pytest.fixture()
def sample_reports() -> List[Report]:
    """A handful of synthetic Report instances covering LIS + PACS shapes.

    Mirrors the schema created in T2 — referenced here without importing
    into the conftest so this test stays self-contained.
    """
    def _ts(year: int, month: int, day: int) -> datetime:
        return datetime(year, month, day, tzinfo=timezone.utc)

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
            TextChunk(chunk_id="r1::comment-1", section="COMMENT", text="无明显临床症状"),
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
            TextChunk(chunk_id="r2::impression-1", section="IMPRESSION",
                      text="右肺下叶磨玻璃影约 8mm，边界欠清，建议随访。"),
            TextChunk(chunk_id="r2::finding-1", section="FINDING",
                      text="右下叶后基底段见部分实性结节。"),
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
            TextChunk(chunk_id="r3::comment-1", section="COMMENT",
                      text="建议复查糖化血红蛋白"),
        ],
        ref_snapshot_at=_ts(2024, 7, 1),
    )
    return [r1, r2, r3]


# ---------------------------------------------------------------------------
# SqliteVecStore
# ---------------------------------------------------------------------------


class TestSqliteVecStore:
    def test_upsert_and_count(self, sqlite_store: SqliteVecStore) -> None:
        assert sqlite_store.count() == 0
        rec = IndexRecord(
            chunk_id="c1",
            patient_id="P-0001",
            source_kind="LIS_HL7",
            observed_at="2024-01-15T00:00:00+00:00",
            embedding=[0.1] * 8,
            metadata={"section": "COMMENT", "text": "x"},
        )
        n = sqlite_store.upsert([rec])
        assert n == 1
        assert sqlite_store.count() == 1

    def test_upsert_idempotent_on_chunk_id(self, sqlite_store: SqliteVecStore) -> None:
        rec = IndexRecord(
            chunk_id="c1",
            patient_id="P-0001",
            source_kind="LIS_HL7",
            observed_at="2024-01-15T00:00:00+00:00",
            embedding=[0.1] * 8,
            metadata={},
        )
        sqlite_store.upsert([rec])
        sqlite_store.upsert([rec])  # same chunk_id
        assert sqlite_store.count() == 1

    def test_query_cosine_ranking(self, sqlite_store: SqliteVecStore) -> None:
        # Insert vectors that point in known directions; query should rank
        # the most-aligned vector first.
        records = [
            IndexRecord(
                chunk_id=f"c{i}",
                patient_id="P-0001",
                source_kind="LIS_HL7",
                observed_at=f"2024-01-{i+1:02d}T00:00:00+00:00",
                embedding=emb,
                metadata={"section": "COMMENT", "text": f"text {i}"},
            )
            for i, emb in enumerate(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.7, 0.7, 0.0, 0.0],
                    [0.95, 0.05, 0.0, 0.0],
                ]
            )
        ]
        sqlite_store.upsert(records)
        hits = sqlite_store.query(
            [1.0, 0.0, 0.0, 0.0],
            patient_id="P-0001",
            k=4,
        )
        # c3 (0.95) and c0 (1.0) should be at the top.
        assert hits[0].chunk_id == "c0"
        assert hits[1].chunk_id == "c3"
        # The rest follows.
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)

    def test_query_filters_by_patient(self, sqlite_store: SqliteVecStore) -> None:
        sqlite_store.upsert(
            [
                IndexRecord(
                    chunk_id="a", patient_id="P-A",
                    source_kind="LIS_HL7",
                    observed_at="2024-01-01T00:00:00+00:00",
                    embedding=[1.0, 0.0],
                    metadata={},
                ),
                IndexRecord(
                    chunk_id="b", patient_id="P-B",
                    source_kind="LIS_HL7",
                    observed_at="2024-01-01T00:00:00+00:00",
                    embedding=[1.0, 0.0],
                    metadata={},
                ),
            ]
        )
        hits = sqlite_store.query([1.0, 0.0], patient_id="P-A", k=5)
        assert {h.chunk_id for h in hits} == {"a"}

    def test_query_metadata_filter(self, sqlite_store: SqliteVecStore) -> None:
        sqlite_store.upsert(
            [
                IndexRecord(
                    chunk_id="a", patient_id="P-A",
                    source_kind="LIS_HL7",
                    observed_at="2024-01-01T00:00:00+00:00",
                    embedding=[1.0, 0.0],
                    metadata={"section": "ITEM_NAME", "code": "FPG"},
                ),
                IndexRecord(
                    chunk_id="b", patient_id="P-A",
                    source_kind="LIS_HL7",
                    observed_at="2024-01-01T00:00:00+00:00",
                    embedding=[1.0, 0.0],
                    metadata={"section": "COMMENT", "code": "GLU"},
                ),
            ]
        )
        hits = sqlite_store.query(
            [1.0, 0.0], patient_id="P-A", k=5, filters={"section": "ITEM_NAME"}
        )
        assert {h.chunk_id for h in hits} == {"a"}

    def test_query_empty_returns_empty(self, sqlite_store: SqliteVecStore) -> None:
        assert sqlite_store.query([0.1, 0.2], k=10) == []

    def test_query_k_zero(self, sqlite_store: SqliteVecStore) -> None:
        sqlite_store.upsert(
            [
                IndexRecord(
                    chunk_id="x", patient_id="P-X",
                    source_kind="LIS_HL7",
                    observed_at="2024-01-01T00:00:00+00:00",
                    embedding=[1.0, 0.0],
                    metadata={},
                )
            ]
        )
        assert sqlite_store.query([1.0, 0.0], k=0) == []

    def test_drop_clears_table(self, sqlite_store: SqliteVecStore) -> None:
        sqlite_store.upsert(
            [
                IndexRecord(
                    chunk_id="x", patient_id="P-X",
                    source_kind="LIS_HL7",
                    observed_at="2024-01-01T00:00:00+00:00",
                    embedding=[1.0, 0.0],
                    metadata={},
                )
            ]
        )
        sqlite_store.drop()
        assert sqlite_store.count() == 0

    def test_is_available_always_true(self, sqlite_store: SqliteVecStore) -> None:
        assert sqlite_store.is_available()

    def test_returns_vectorhit_objects(self, sqlite_store: SqliteVecStore) -> None:
        sqlite_store.upsert(
            [
                IndexRecord(
                    chunk_id="x", patient_id="P-X",
                    source_kind="LIS_HL7",
                    observed_at="2024-01-01T00:00:00+00:00",
                    embedding=[1.0, 0.0],
                    metadata={"section": "FINDING", "text": "..."},
                )
            ]
        )
        hits = sqlite_store.query([1.0, 0.0], k=5)
        assert len(hits) == 1
        h = hits[0]
        assert isinstance(h, VectorHit)
        assert h.score >= 0.9999  # self-similarity
        assert h.metadata.get("section") == "FINDING"
        assert h.metadata.get("patient_id") == "P-X"


# ---------------------------------------------------------------------------
# embed_index + query_topk integration
# ---------------------------------------------------------------------------


class TestEmbedIndexAndQuery:
    def test_embed_index_writes_records_for_text_and_items(
        self, sqlite_store: SqliteVecStore, emb: HashEmbedder, sample_reports: List[Report]
    ) -> None:
        n = embed_index(emb, sqlite_store, sample_reports)
        assert n > 0
        # Two text chunks from r1+r2+r3 + one item-name "空腹血糖" + one
        # "糖化血红蛋白" = at minimum 5. We don't pin an exact number so
        # the test stays robust as the ingest schema evolves.
        assert sqlite_store.count() == n

    def test_query_topk_returns_relevant_chunks(
        self, sqlite_store: SqliteVecStore, emb: HashEmbedder, sample_reports: List[Report]
    ) -> None:
        embed_index(emb, sqlite_store, sample_reports)
        hits = query_topk(
            emb, sqlite_store,
            query_text="右肺下叶磨玻璃影结节",
            patient_id="P-0001",
            k=5,
        )
        assert len(hits) >= 1
        top = hits[0]
        # Best hit should land on the PACS report's IMPRESSION chunk or
        # FINDING chunk (both contain nodule language).
        assert top.metadata.get("section") in {"IMPRESSION", "FINDING"}
        assert top.metadata.get("patient_id") == "P-0001"

    def test_query_topk_filters_by_patient(
        self, sqlite_store: SqliteVecStore, emb: HashEmbedder, sample_reports: List[Report]
    ) -> None:
        embed_index(emb, sqlite_store, sample_reports)
        hits = query_topk(
            emb, sqlite_store,
            query_text="FPG 空腹血糖",
            patient_id="P-NOT-FOUND",
            k=10,
        )
        assert hits == []

    def test_query_topk_deterministic_for_same_query(
        self, sqlite_store: SqliteVecStore, emb: HashEmbedder, sample_reports: List[Report]
    ) -> None:
        embed_index(emb, sqlite_store, sample_reports)
        a = query_topk(emb, sqlite_store, "随访", patient_id="P-0001", k=3)
        b = query_topk(emb, sqlite_store, "随访", patient_id="P-0001", k=3)
        assert [h.chunk_id for h in a] == [h.chunk_id for h in b]
        assert [h.score for h in a] == [h.score for h in b]

    def test_embed_index_handles_empty_reports(
        self, sqlite_store: SqliteVecStore, emb: HashEmbedder
    ) -> None:
        n = embed_index(emb, sqlite_store, [])
        assert n == 0
        assert sqlite_store.count() == 0

    def test_section_filter_in_embed_index(
        self, sqlite_store: SqliteVecStore, emb: HashEmbedder, sample_reports: List[Report]
    ) -> None:
        # Only index the COMMENT section, which excludes IMPRESSION /
        # FINDING chunks AND excludes item names (gated by "ITEM_NAME" not
        # being in the whitelist).
        n = embed_index(
            emb, sqlite_store, sample_reports, sections=("COMMENT",)
        )
        # Count COMMENT chunks across reports — only r1 and r3 have one.
        expected_comment = sum(
            1 for r in sample_reports if any(c.section == "COMMENT" for c in r.text_chunks)
        )
        assert n == expected_comment
        # Verify no IMPRESSION / FINDING / ITEM_NAME survived.
        all_hits = sqlite_store.query(emb.embed_query("any"), k=50)
        assert all(h.metadata.get("section") == "COMMENT" for h in all_hits)
        assert all("空腹血糖" not in (h.metadata.get("text") or "") for h in all_hits)


# ---------------------------------------------------------------------------
# PgVectorStore (smoke — actual integration is exercised in T34)
# ---------------------------------------------------------------------------


class TestPgVectorStore:
    def test_construction_requires_dsn(self) -> None:
        import os

        os.environ.pop("PG_DSN", None)
        with pytest.raises(ValueError):
            PgVectorStore(dsn="")

    def test_offline_is_available_returns_false(self) -> None:
        store = PgVectorStore(dsn="postgresql://nobody:bad@127.0.0.1:1/none")
        # Without a reachable Postgres, must report unavailable.
        assert store.is_available() is False
        assert store.last_error is not None

    def test_name_is_stable(self) -> None:
        store = PgVectorStore(dsn="postgresql://nobody:bad@127.0.0.1:1/none")
        assert store.name == "pgvector"


# ---------------------------------------------------------------------------
# select_vector_store
# ---------------------------------------------------------------------------


class TestSelectVectorStore:
    def test_force_sqlite(self, tmp_data_dir, monkeypatch) -> None:
        monkeypatch.setenv("SQLITE_DSN", f"sqlite:///{tmp_data_dir / 's.sqlite3'}")
        store = select_vector_store(prefer="sqlite-vec")
        assert isinstance(store, SqliteVecStore)

    def test_force_pg_falls_back_when_unavailable(self, monkeypatch) -> None:
        """If PG is unreachable, ``prefer='pgvector'`` must fall back to SQLite."""
        monkeypatch.setattr(
            PgVectorStore, "is_available", lambda self: False
        )
        monkeypatch.setenv(
            "SQLITE_DSN", "sqlite:////tmp/mcc_fallback_test.sqlite3"
        )
        monkeypatch.setenv("PG_DSN", "postgresql://nobody@127.0.0.1:1/none")
        store = select_vector_store(prefer="pgvector")
        assert isinstance(store, SqliteVecStore)
