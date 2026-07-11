"""M2 vector retrieval subsystem.

Public API surface used by the agentic router (T8) and the cross-source
retrieval benchmark (T28):

* ``Embedder`` / ``HashEmbedder`` / ``SentenceTransformerEmbedder`` — embedding
  backends.
* ``VectorStore`` / ``SqliteVecStore`` / ``PgVectorStore`` — storage backends.
* ``VectorHit`` / ``IndexRecord`` — value objects returned/inserted by stores.
* ``embed_index`` / ``query_topk`` — high-level helpers that wire an embedder
  and store into an indexed, searchable database.
* ``AgenticRetriever`` / ``SearchResult`` / ``ReportRef`` — agentic
  router (T8) that wraps vector recall with keyword filtering,
  long-window LLM re-rank and full-text hallucination validation.
* ``SglangClient`` / ``LLMUnavailable`` — minimal OpenAI-compatible
  re-rank LLM client with explicit "unavailable" surfacing so the
  retriever can degrade gracefully.
* ``select_embedder`` / ``select_vector_store`` — factories that pick the
  best backend for the current environment (test vs. production).

The strategies are configured via env vars (see ``tests/conftest.py``):

* ``MCC_EMBEDDER``  — ``hash`` (default fallback) or ``sentence-transformers``
* ``MCC_VECTOR_STORE`` — ``sqlite-vec`` (default) or ``pgvector``
* ``MCC_SQLITE_VEC`` — ``1`` to opt into the native sqlite-vec extension
* ``SQLITE_DSN`` / ``PG_DSN`` — DSNs for the two backends
* ``EMBEDDING_MODEL_DIR`` — local model snapshot directory
* ``EMBEDDING_MODEL_NAME`` — override the default model name
* ``LLM_OPENAI_COMPAT_URL`` / ``LLM_MODEL_NAME`` / ``LLM_TIMEOUT_SECONDS``
  — LLM client config; when unset the retriever degrades to keyword-only.
"""

from __future__ import annotations

from mcc.retrieve.diversity import (
    DiversityConfig,
    DiversityReranker,
    DiversityTrace,
    default_diversity_reranker,
)
from mcc.retrieve.embedder import (
    Embedder,
    HashEmbedder,
    SentenceTransformerEmbedder,
    select_embedder,
)
from mcc.retrieve.query_parser import (
    QueryFlags,
    QueryOp,
    QueryParser,
    QueryPlan,
    TermMatch,
    TimeWindow,
    detect_abnormal_kpi,
    detect_flags,
    detect_limit,
    detect_op,
    find_items,
    parse_query,
    parse_time_window,
)
from mcc.retrieve.router import (
    AgenticRetriever,
    LLMClient,
    LLMUnavailable,
    ReportRef,
    SearchResult,
    SglangClient,
    build_default_retriever,
)
from mcc.retrieve.synonyms import (
    ExpansionTrace,
    OverrideEntry,
    SynonymExpander,
    default_expander,
)
from mcc.retrieve.time_anchor import (
    TimeAnchorConfig,
    TimeAnchorReport,
    TimeAnchorValidator,
    TimeAnchorVerdict,
    default_time_anchor_validator,
)
from mcc.retrieve.vector_store import (
    IndexRecord,
    PgVectorStore,
    SqliteVecStore,
    VectorHit,
    VectorStore,
    embed_index,
    query_topk,
    select_vector_store,
)

__all__ = [
    # diversity + time anchor (T23)
    "DiversityConfig",
    "DiversityReranker",
    "DiversityTrace",
    "default_diversity_reranker",
    "TimeAnchorConfig",
    "TimeAnchorReport",
    "TimeAnchorValidator",
    "TimeAnchorVerdict",
    "default_time_anchor_validator",
    # embedders
    "Embedder",
    "HashEmbedder",
    "SentenceTransformerEmbedder",
    "select_embedder",
    # vector stores
    "IndexRecord",
    "PgVectorStore",
    "SqliteVecStore",
    "VectorHit",
    "VectorStore",
    "embed_index",
    "query_topk",
    "select_vector_store",
    # agentic router
    "AgenticRetriever",
    "LLMClient",
    "LLMUnavailable",
    "ReportRef",
    "SearchResult",
    "SglangClient",
    "build_default_retriever",
    # query parser (T18)
    "QueryFlags",
    "QueryOp",
    "QueryParser",
    "QueryPlan",
    "TermMatch",
    "TimeWindow",
    "detect_abnormal_kpi",
    "detect_flags",
    "detect_limit",
    "detect_op",
    "find_items",
    "parse_query",
    "parse_time_window",
    # synonym expander (T19)
    "ExpansionTrace",
    "OverrideEntry",
    "SynonymExpander",
    "default_expander",
]