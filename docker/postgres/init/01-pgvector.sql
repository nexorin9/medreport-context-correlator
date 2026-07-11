-- =====================================================================
-- pgvector extension bootstrap
--
-- The MedReport Context Correlator uses pgvector for cosine-similarity
-- search over BGE embeddings (T7 vector_store.backend == "pgvector").
-- This script is mounted at /docker-entrypoint-initdb.d in the postgres
-- container; the official pgvector image ships the extension so CREATE
-- EXTENSION suffices.
-- =====================================================================

-- Required for vector index support.
CREATE EXTENSION IF NOT EXISTS vector;

-- Optional: pg_trgm for full-text-fallback on rare cases (kept for parity
-- with the SQLite FTS5 path; ignored by the app right now).
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Grant the application user schema-modify rights so the runtime can
-- install the HNSW index lazily via PgVectorStore.init_schema().
GRANT ALL ON SCHEMA public TO mcc;