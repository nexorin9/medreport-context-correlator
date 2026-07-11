# docker/postgres/init — Postgres init scripts

Files in this directory are mounted at `/docker-entrypoint-initdb.d/` in
the `postgres` service. The official `pgvector/pgvector:pg16` image runs
all `*.sql` / `*.sh` files in alphabetical order **on first boot only**
(the volume must be empty for this to fire).

| File | Purpose |
|------|---------|
| `01-pgvector.sql` | `CREATE EXTENSION vector` + `pg_trgm` + grant the `mcc` user schema-modify rights so the runtime `PgVectorStore.init_schema()` can install the HNSW index lazily |

## Adding more init scripts

Append `NN-name.sql` (alphabetical order). Postgres re-runs **nothing**
once the volume exists; to re-trigger:

```bash
docker compose down -v
docker compose up -d postgres
```

## Skipping init

If you already have an existing Postgres + pgvector cluster, point the
app at it via the `PG_DSN` env var and remove the `postgres` service from
`docker-compose.yml`.