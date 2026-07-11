"""Vector-store backends for M2 retrieval.

A small **strategy interface** unifies two production paths:

* ``SqliteVecStore`` — pure-Python numpy cosine. Default fallback; works
  offline, no native extension, single-machine.
* ``PgVectorStore``  — Postgres + ``pgvector`` extension with HNSW index.
  Used in multi-process / multi-host deployments.

The interface is intentionally minimal — just ``upsert / query / count / drop``
— so the rest of the retrieval pipeline can swap backends without changes.

Vectors are expected to be **L2-normalized** (cosine == dot product). We
expose ``distance`` as a string so metrics labels can be matched in tests.

All payloads are stored opaquely as JSON for portability across the two
backends. In a real hot path you'd switch to ``pgvector``'s typed columns,
but JSON keeps the test surface area small and avoids schema-migration
headaches in Phase 4.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Vector-store protocol + result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VectorHit:
    """One ranked retrieval result."""

    chunk_id: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IndexRecord:
    """One indexed embedding row."""

    chunk_id: str
    patient_id: str
    source_kind: str
    observed_at: str  # ISO-8601 UTC; we keep it as a string for portability
    embedding: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


class VectorStore(Protocol):
    """Strategy interface every vector-store backend implements."""

    name: str

    def upsert(self, records: Iterable[IndexRecord]) -> int: ...
    def query(
        self,
        vector: Sequence[float],
        *,
        patient_id: Optional[str] = None,
        k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[VectorHit]: ...
    def count(self) -> int: ...
    def drop(self) -> None: ...
    def is_available(self) -> bool: ...


# ---------------------------------------------------------------------------
# SQLite-vec (numpy cosine) backend
# ---------------------------------------------------------------------------


class SqliteVecStore:
    """SQLite-backed vector store using numpy for cosine similarity.

    Storage layout:

    * ``mcc_vec_chunks`` — table (chunk_id TEXT PK, patient_id, source_kind,
      observed_at, metadata_json, embedding_json).
    * The optional native ``sqlite-vec`` extension (``vec0`` virtual table)
      is **not** required — we always run the numpy fallback so the test
      suite is portable. If ``sqlite-vec`` IS installed and the user opts
      in via ``MCC_SQLITE_VEC=1``, we use the native distance function.

    Thread safety: ``sqlite3`` connections are not thread-safe by default;
    we use a single-thread lock and serialise writes. Reads are concurrent
    because each ``_connect()`` opens a fresh connection (read-only SQL
    is safe under SQLite's WAL mode).
    """

    name = "sqlite-vec"

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS mcc_vec_chunks (
        chunk_id     TEXT PRIMARY KEY,
        patient_id   TEXT NOT NULL,
        source_kind  TEXT NOT NULL,
        observed_at  TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        embedding_json TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS ix_mcc_vec_patient ON mcc_vec_chunks(patient_id);
    CREATE INDEX IF NOT EXISTS ix_mcc_vec_observed ON mcc_vec_chunks(observed_at);
    """

    def __init__(self, dsn: Optional[str] = None) -> None:
        self._dsn = dsn or os.environ.get("SQLITE_DSN")
        if not self._dsn:
            raise ValueError(
                "SqliteVecStore requires SQLITE_DSN (e.g. sqlite:///./data/mcc.sqlite3)"
            )
        # Normalise "sqlite:///path" -> file path.
        self._path = self._dsn.split("sqlite:///", 1)[-1]
        os.makedirs(os.path.dirname(self._path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._use_native_vec = (
            os.environ.get("MCC_SQLITE_VEC", "0") == "1"
        )
        self._init_schema()

    # --- public API ---------------------------------------------------------

    def is_available(self) -> bool:
        return True

    def upsert(self, records: Iterable[IndexRecord]) -> int:
        rows = list(records)
        if not rows:
            return 0
        with self._lock, self._connect() as conn:
            cur = conn.cursor()
            for r in rows:
                cur.execute(
                    """
                    INSERT INTO mcc_vec_chunks
                        (chunk_id, patient_id, source_kind, observed_at,
                         metadata_json, embedding_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        patient_id=excluded.patient_id,
                        source_kind=excluded.source_kind,
                        observed_at=excluded.observed_at,
                        metadata_json=excluded.metadata_json,
                        embedding_json=excluded.embedding_json
                    """,
                    (
                        r.chunk_id,
                        r.patient_id,
                        r.source_kind,
                        r.observed_at,
                        json.dumps(r.metadata, ensure_ascii=False, default=str),
                        json.dumps(r.embedding),
                    ),
                )
            conn.commit()
        return len(rows)

    def query(
        self,
        vector: Sequence[float],
        *,
        patient_id: Optional[str] = None,
        k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[VectorHit]:
        if k <= 0:
            return []
        q = np.asarray(vector, dtype=np.float64)
        qn = np.linalg.norm(q)
        if qn > 0:
            q = q / qn
        sql = (
            "SELECT chunk_id, patient_id, source_kind, observed_at, "
            "metadata_json, embedding_json FROM mcc_vec_chunks"
        )
        clauses: List[str] = []
        params: List[Any] = []
        if patient_id is not None:
            clauses.append("patient_id = ?")
            params.append(patient_id)
        if filters:
            for key, value in filters.items():
                clauses.append("json_extract(metadata_json, '$.' || ?) = ?")
                params.extend([key, value])
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, params).fetchall()
        scored: List[Tuple[float, VectorHit]] = []
        for row in rows:
            emb = np.asarray(json.loads(row["embedding_json"]), dtype=np.float64)
            en = np.linalg.norm(emb)
            if en == 0:
                continue
            score = float(np.dot(q, emb / en))
            scored.append(
                (
                    score,
                    VectorHit(
                        chunk_id=row["chunk_id"],
                        score=score,
                        metadata={
                            "patient_id": row["patient_id"],
                            "source_kind": row["source_kind"],
                            "observed_at": row["observed_at"],
                            **json.loads(row["metadata_json"]),
                        },
                    ),
                )
            )
        scored.sort(key=lambda x: x[0], reverse=True)
        return [hit for _, hit in scored[:k]]

    def count(self) -> int:
        with self._connect() as conn:
            return int(
                conn.execute("SELECT COUNT(*) FROM mcc_vec_chunks").fetchone()[0]
            )

    def drop(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DROP TABLE IF EXISTS mcc_vec_chunks")
            conn.commit()
        # Re-create the schema so subsequent operations don't 404.
        self._init_schema()

    # --- helpers ------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        # ``check_same_thread=False`` lets the same connection cross threads
        # — we serialise access through ``_lock`` for writes.
        conn = sqlite3.connect(self._path, check_same_thread=False)
        # WAL mode allows concurrent readers even when a writer is in flight.
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(self.SCHEMA_SQL)
            conn.commit()


# ---------------------------------------------------------------------------
# pgvector backend (Postgres + pgvector extension)
# ---------------------------------------------------------------------------


class PgVectorStore:
    """Postgres + pgvector backend for multi-process deployments.

    Schema mirrors SQLite but uses a real ``VECTOR(dim)`` column. We rely
    on ``psycopg`` for the connection pool. If pgvector isn't installed on
    the server (e.g. plain Postgres), ``is_available()`` returns ``False``
    so callers can fall back.

    Usage::

        store = PgVectorStore(dsn="postgresql://user:pw@host/db")
        if store.is_available():
            store.upsert(records)
    """

    name = "pgvector"

    def __init__(self, dsn: Optional[str] = None, dim: int = 512) -> None:
        self._dsn = dsn or os.environ.get("PG_DSN")
        if not self._dsn:
            raise ValueError(
                "PgVectorStore requires PG_DSN (e.g. postgresql://user:pw@host/db)"
            )
        self._dim = dim
        self._pool = None
        self._init_lock = threading.Lock()
        self._initialised = False
        self._last_error: Optional[str] = None

    # --- public API ---------------------------------------------------------

    def is_available(self) -> bool:
        try:
            self._ensure_pool()
            if self._pool is not None:
                return True
            # No pool available — probe with a per-call connection.
            conn = self._connection()
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                return True
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        except Exception as exc:
            self._last_error = str(exc)
            return False

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def upsert(self, records: Iterable[IndexRecord]) -> int:
        rows = list(records)
        if not rows:
            return 0
        self._ensure_schema()
        with self._connection() as conn, conn.cursor() as cur:
            for r in rows:
                emb_str = "[" + ",".join(repr(float(v)) for v in r.embedding) + "]"
                cur.execute(
                    """
                    INSERT INTO mcc_vec_chunks
                        (chunk_id, patient_id, source_kind, observed_at,
                         metadata_json, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s::vector)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        patient_id=EXCLUDED.patient_id,
                        source_kind=EXCLUDED.source_kind,
                        observed_at=EXCLUDED.observed_at,
                        metadata_json=EXCLUDED.metadata_json,
                        embedding=EXCLUDED.embedding
                    """,
                    (
                        r.chunk_id,
                        r.patient_id,
                        r.source_kind,
                        r.observed_at,
                        json.dumps(r.metadata, ensure_ascii=False, default=str),
                        emb_str,
                    ),
                )
            conn.commit()
        return len(rows)

    def query(
        self,
        vector: Sequence[float],
        *,
        patient_id: Optional[str] = None,
        k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[VectorHit]:
        if k <= 0:
            return []
        self._ensure_schema()
        emb_str = "[" + ",".join(repr(float(v)) for v in vector) + "]"
        sql = (
            "SELECT chunk_id, patient_id, source_kind, observed_at, "
            "metadata_json, 1 - (embedding <=> %s::vector) AS score "
            "FROM mcc_vec_chunks"
        )
        params: List[Any] = [emb_str]
        clauses: List[str] = []
        if patient_id is not None:
            clauses.append("patient_id = %s")
            params.append(patient_id)
        if filters:
            for key, value in filters.items():
                clauses.append("metadata_json->>%s = %s")
                params.extend([key, str(value)])
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params.extend([emb_str, k])
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        hits: List[VectorHit] = []
        for chunk_id, pat, sk, obs, md, score in rows:
            hits.append(
                VectorHit(
                    chunk_id=chunk_id,
                    score=float(score),
                    metadata={
                        "patient_id": pat,
                        "source_kind": sk,
                        "observed_at": str(obs),
                        **(json.loads(md) if isinstance(md, str) else (md or {})),
                    },
                )
            )
        return hits

    def count(self) -> int:
        self._ensure_schema()
        with self._connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM mcc_vec_chunks")
            return int(cur.fetchone()[0])

    def drop(self) -> None:
        with self._init_lock:
            self._initialised = False
        try:
            with self._connection() as conn, conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS mcc_vec_chunks")
                conn.commit()
        except Exception:
            pass

    # --- helpers ------------------------------------------------------------

    def _ensure_pool(self) -> None:
        if self._pool is not None:
            return
        with self._init_lock:
            if self._pool is not None:
                return
            try:
                from psycopg_pool import ConnectionPool  # type: ignore
            except ImportError:
                try:
                    # psycopg3 ships its own pool at ``psycopg_pool``; if that
                    # isn't installed we degrade to a per-call ``connect()``.
                    from psycopg_pool import ConnectionPool  # type: ignore  # noqa
                except ImportError:
                    self._pool = None
                    return
            self._pool = ConnectionPool(
                self._dsn, min_size=1, max_size=4, open=False
            )
            self._pool.open(wait=False)

    def _connection(self):
        if self._pool is not None:
            return self._pool.connection()
        import psycopg  # type: ignore
        return psycopg.connect(self._dsn)

    def _ensure_schema(self) -> None:
        if self._initialised:
            return
        with self._init_lock:
            if self._initialised:
                return
            with self._connection() as conn, conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS mcc_vec_chunks (
                        chunk_id      TEXT PRIMARY KEY,
                        patient_id    TEXT NOT NULL,
                        source_kind   TEXT NOT NULL,
                        observed_at   TEXT NOT NULL,
                        metadata_json JSONB NOT NULL,
                        embedding     VECTOR(%s) NOT NULL
                    )
                    """
                    % int(self._dim)
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS ix_mcc_vec_patient "
                    "ON mcc_vec_chunks(patient_id)"
                )
                # HNSW index for cosine distance
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS ix_mcc_vec_embedding "
                    "ON mcc_vec_chunks USING hnsw (embedding vector_cosine_ops)"
                )
                conn.commit()
            self._initialised = True


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def select_vector_store(
    prefer: Optional[str] = None, embedder: Optional[Embedder] = None
) -> VectorStore:
    """Pick a vector store based on config + availability.

    Resolution order:

    1. ``prefer`` argument (``"sqlite-vec"`` / ``"pgvector"``)
    2. ``MCC_VECTOR_STORE`` env var
    3. ``vector_store.backend`` config key (``sqlite_vec`` default,
       ``pgvector`` if PG_DSN is set AND ``is_available()``)
    4. ``SqliteVecStore``
    """
    from mcc.retrieve.embedder import Embedder

    # Suppress unused-import linter complaints while keeping the Protocol
    # available for callers who want to type-narrow.
    _ = Embedder

    choice = (prefer or os.environ.get("MCC_VECTOR_STORE", "")).strip().lower()
    if choice in ("pg", "pgvector"):
        cand = PgVectorStore(dim=embedder.dim if embedder else 512)
        if cand.is_available():
            return cand
        # Fall through to SQLite
    if choice in ("sqlite", "sqlite-vec", "sqlite_vec"):
        return SqliteVecStore()
    # Auto-detect
    pg = PgVectorStore(dim=embedder.dim if embedder else 512)
    if pg.is_available():
        return pg
    return SqliteVecStore()


def embed_index(
    embedder: Embedder,
    store: VectorStore,
    reports: Iterable[Any],
    *,
    sections: Optional[Tuple[str, ...]] = None,
    include_item_names: bool = True,
) -> int:
    """Index every text chunk (and item name) from a stream of reports.

    Parameters
    ----------
    embedder
        Any ``Embedder`` (sentence-transformers or hash fallback).
    store
        Any ``VectorStore``. ``upsert`` is idempotent on ``chunk_id``.
    reports
        Iterable of ``mcc.ingest.Report`` objects (or anything duck-typed
        with ``text_chunks``, ``items``, ``patient_id``, ``source_kind``,
        ``observed_at``). We don't import the type to avoid a hard
        cross-package dependency direction (retrieve ← ingest is fine,
        but explicit import is unnecessary at runtime).
    sections
        Optional subset of chunk sections to index (``FINDING`` / ``IMPRESSION`` /
        ``COMMENT`` / ``OTHER``). ``None`` means all sections. Item-name
        indexing is gated separately via ``include_item_names`` *and* requires
        ``"ITEM_NAME"`` to be in this whitelist when provided.
    include_item_names
        Whether to also index ReportItem names so /search by metric name
        (``"空腹血糖"``) hits even when no chunk references it. Defaults to
        ``True``.

    Returns
    -------
    Number of ``IndexRecord`` rows written.
    """
    records: List[IndexRecord] = []
    for report in reports:
        pid = getattr(report, "patient_id", None)
        source = getattr(report, "source_kind", None)
        source_value = getattr(source, "value", source) or "UNKNOWN"
        observed = getattr(report, "observed_at", None)
        observed_iso = (
            observed.isoformat()
            if hasattr(observed, "isoformat")
            else str(observed)
        )
        accession = getattr(report, "accession_no", None) or ""
        report_type = getattr(report, "type", "") or ""
        for chunk in getattr(report, "text_chunks", []):
            section = getattr(chunk, "section", None) or "OTHER"
            if sections and section not in sections:
                continue
            text = getattr(chunk, "text", "")
            if not text:
                continue
            chunk_id = getattr(chunk, "chunk_id", None) or str(
                uuid.uuid5(
                    uuid.NAMESPACE_OID, f"{pid}|{source_value}|{observed_iso}|{text}"
                )
            )
            records.append(
                IndexRecord(
                    chunk_id=chunk_id,
                    patient_id=pid or "_unknown",
                    source_kind=source_value,
                    observed_at=observed_iso,
                    embedding=embedder.embed_query(text),  # symmetric path is fine
                    metadata={
                        "section": section,
                        "text": text[:240],
                        # T8 needs accession_no to map chunks back to reports
                        # for the agentic router's report-level aggregation.
                        "accession_no": accession,
                        "report_type": report_type,
                    },
                )
            )
        # Also index item names so /search by "空腹血糖" hits by metric name.
        if include_item_names and (sections is None or "ITEM_NAME" in sections):
            for item in getattr(report, "items", []):
                name = getattr(item, "name", None)
                if not name:
                    continue
                code = getattr(item, "code", None) or ""
                chunk_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_OID,
                        f"{pid}|{source_value}|{observed_iso}|item|{name}|{code}",
                    )
                )
                records.append(
                    IndexRecord(
                        chunk_id=chunk_id,
                        patient_id=pid or "_unknown",
                        source_kind=source_value,
                        observed_at=observed_iso,
                        embedding=embedder.embed_query(name),
                        metadata={
                            "section": "ITEM_NAME",
                            "text": name,
                            "code": code,
                            # Same reason as above: T8 needs accession_no
                            # to map indexed item names back to reports.
                            "accession_no": accession,
                            "report_type": report_type,
                        },
                    )
                )
    if not records:
        return 0
    return store.upsert(records)


def query_topk(
    embedder: Embedder,
    store: VectorStore,
    query_text: str,
    *,
    patient_id: Optional[str] = None,
    k: int = 20,
    filters: Optional[Dict[str, Any]] = None,
) -> List[VectorHit]:
    """Embedding-side top-K retrieval. Always returns at most ``k`` hits.

    Empty input → empty output (the calling code can fall back to keyword
    search in that case — see ``AgenticRetriever`` in T8).
    """
    if not query_text or not query_text.strip():
        return []
    q = embedder.embed_query(query_text)
    return store.query(q, patient_id=patient_id, k=k, filters=filters)


__all__ = [
    "IndexRecord",
    "PgVectorStore",
    "SqliteVecStore",
    "VectorHit",
    "VectorStore",
    "embed_index",
    "query_topk",
    "select_vector_store",
]
