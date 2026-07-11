"""Embedding backends for the M2 retrieval module.

The retrieval stage ingests ``Report.text_chunks`` and ``Report.items[].name``
strings and turns them into dense vectors for cosine-similarity search.

We expose a small **strategy interface** so the rest of the pipeline can be
unit-tested without downloading multi-hundred-megabyte model weights. In
production we use ``sentence-transformers`` (default model
``BAAI/bge-small-zh-v1.5`` — Chinese, 512-dim, AWQ-quantizable), and in
tests / CPU-only fallback we use a deterministic character-hash embedder
that is fast and zero-deps.

The interface intentionally mirrors what real vector databases need:

* ``embed_documents(texts: Iterable[str]) -> List[List[float]]``
* ``embed_query(text: str) -> List[float]``  — asymmetric API (BGE recommends
  adding a query prefix in Chinese; we expose ``query_prefix`` option).
* ``dim`` property — required for building vector stores.

All embeddings are L2-normalized so cosine similarity == inner product, which
matches what ``pgvector`` and ``sqlite-vec`` expect when ``distance=cosine``.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from typing import Iterable, List, Optional, Protocol, Sequence, runtime_checkable

try:
    # Settings live in T15; prefer it when available so config flows through.
    from mcc.config.settings import get_settings
except Exception:  # pragma: no cover - config module may not be wired yet
    def get_settings(*_args, **_kwargs):  # type: ignore[no-redef]
        class _Empty:
            def __getattr__(self, name):
                return None
        return _Empty()


# ---------------------------------------------------------------------------
# Embedder protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Embedder(Protocol):
    """Minimal contract every embedder must satisfy."""

    name: str

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]: ...

    def embed_query(self, text: str) -> List[float]: ...

    def is_available(self) -> bool:
        """Whether this embedder is usable in the current environment.

        ``SentenceTransformerEmbedder`` returns ``False`` if the model weights
        cannot be located on disk (no network, missing local snapshot).
        ``HashEmbedder`` always returns ``True``.
        """
        ...


# ---------------------------------------------------------------------------
# Deterministic fallback embedder — used for tests and offline smoke runs.
# ---------------------------------------------------------------------------


class HashEmbedder:
    """Deterministic, dependency-free Chinese-friendly embedder.

    Maps each input string to a ``dim``-dimensional L2-normalized vector by
    hashing sliding character trigrams into buckets. Same text → same vector;
    semantically related Chinese phrases (shared radicals / n-grams) land in
    overlapping buckets so cosine similarity is *meaningful* (not random)
    for the test cases that look at it.

    NOT a production-quality embedding model — production uses
    ``SentenceTransformerEmbedder``. This exists so:

    * unit tests run without network access
    * the offline / one-machine sqlite-vec path still works on a fresh clone
    * smoke tests verify the wiring without spending 250 MB on model weights
    """

    name = "hash-fallback"

    def __init__(self, dim: int = 256, ngram: int = 3) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim
        self._ngram = max(1, ngram)

    @property
    def dim(self) -> int:
        return self._dim

    def is_available(self) -> bool:
        return True

    # --- public API ---------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        # HashEmbedder is symmetric; no query prefix is added.
        return self._embed(text)

    # --- internals ----------------------------------------------------------

    def _embed(self, text: str) -> List[float]:
        if text is None:
            text = ""
        vec = [0.0] * self._dim
        normalized = " ".join(text.strip().split())
        if not normalized:
            # Empty input → zero vector. Callers must tolerate that.
            return vec
        # Pad so trigrams near the boundaries are still captured.
        padded = f"  {normalized}  "
        for i in range(len(padded) - self._ngram + 1):
            gram = padded[i : i + self._ngram]
            h = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(h[:4], "big") % self._dim
            # +1 for normal grams, -1 for grams that contain digits (rough
            # signal booster) so "123" doesn't dominate every batch.
            sign = -1.0 if any(c.isdigit() for c in gram) and gram.strip() else 1.0
            vec[bucket] += sign
        # L2 normalize so cosine == dot product.
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


# ---------------------------------------------------------------------------
# sentence-transformers-backed embedder (production)
# ---------------------------------------------------------------------------


class SentenceTransformerEmbedder:
    """Production embedder backed by ``sentence-transformers``.

    Model weights are loaded lazily on first call so import cost stays low
    (and CI / unit tests don't pay the 250 MB price). The local snapshot
    directory is taken from ``EMBEDDING_MODEL_DIR`` env var; if that directory
    lacks the model files, we still try to load from the HF cache (and only
    fail at ``embed_*`` call time if the model isn't available anywhere).

    Supported models (configurable via ``EMBEDDING_MODEL_NAME``):

    * ``BAAI/bge-small-zh-v1.5`` — default; Chinese, 512-dim
    * ``shibing624/text2vec-base-chinese`` — alternate Chinese encoder

    Cosine similarity is recommended by both models; we L2-normalize.
    """

    name = "sentence-transformers"

    DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
    QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

    def __init__(
        self,
        model_name: Optional[str] = None,
        local_dir: Optional[str] = None,
        query_prefix: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        # Resolve model name with explicit fallback chain:
        #   explicit kwarg → env var → settings → DEFAULT_MODEL_NAME.
        env_model = os.environ.get("EMBEDDING_MODEL_NAME")
        self._model_name = (
            model_name
            or env_model
            or getattr(settings, "embedding_model_name", None)
            or self.DEFAULT_MODEL_NAME
        )
        self._local_dir = local_dir or os.environ.get(
            "EMBEDDING_MODEL_DIR", "./models/embedder"
        )
        self._query_prefix = (
            query_prefix
            if query_prefix is not None
            else os.environ.get("EMBEDDING_QUERY_PREFIX", self.QUERY_PREFIX)
        )
        self._device = device or os.environ.get("EMBEDDING_DEVICE", "cpu")
        self._model = None  # lazy
        self._dim = 0
        self._lock = threading.Lock()
        self._last_error: Optional[str] = None

    @property
    def dim(self) -> int:
        self._ensure_loaded()
        return self._dim

    def is_available(self) -> bool:
        try:
            self._ensure_loaded()
            return self._model is not None
        except Exception as exc:
            self._last_error = str(exc)
            return False

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    # --- public API ---------------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        self._ensure_loaded()
        if not texts:
            return []
        # BGE recommends NO prefix on the document side.
        vectors = self._model.encode(  # type: ignore[union-attr]
            list(texts),
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> List[float]:
        self._ensure_loaded()
        prefixed = f"{self._query_prefix}{text}" if self._query_prefix else text
        vec = self._model.encode(  # type: ignore[union-attr]
            [prefixed],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return vec.tolist()

    # --- internals ----------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            # Imports are deferred to give unit tests a fighting chance of
            # running without sentence-transformers installed.
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for the production "
                    "embedder; install it via `pip install sentence-transformers` "
                    "or use HashEmbedder for offline smoke tests."
                ) from exc
            try:
                self._model = SentenceTransformer(
                    self._model_name,
                    cache_folder=self._local_dir,
                    device=self._device,
                )
            except Exception as exc:
                # Re-raise so callers can fall back gracefully.
                raise RuntimeError(
                    f"Failed to load embedding model {self._model_name!r} "
                    f"from {self._local_dir!r}: {exc}"
                ) from exc
            self._dim = int(self._model.get_sentence_embedding_dimension())


# ---------------------------------------------------------------------------
# Factory / module-level helpers
# ---------------------------------------------------------------------------


def select_embedder(prefer: Optional[str] = None) -> Embedder:
    """Pick the best embedder available in this environment.

    Resolution order:

    1. ``prefer`` argument (``"hash"`` / ``"sentence-transformers"``)
    2. ``MCC_EMBEDDER`` env var
    3. If ``sentence-transformers`` is importable AND the model snapshot is
       reachable → ``SentenceTransformerEmbedder``
    4. Otherwise → ``HashEmbedder`` (deterministic, always works)

    Failures must NOT block the pipeline — the calling code falls back to
    keyword-only search via the ``degraded_retrieval`` flag in ``config.yaml``.
    """
    choice = (prefer or os.environ.get("MCC_EMBEDDER", "")).strip().lower()
    if choice in ("hash", "hash-fallback"):
        return HashEmbedder()
    if choice in ("st", "sentence-transformers", "bge", "sentence_transformers"):
        cand = SentenceTransformerEmbedder()
        if cand.is_available():
            return cand
        # Falling through to hash...
    # Auto-detect
    cand = SentenceTransformerEmbedder()
    if cand.is_available():
        return cand
    return HashEmbedder()


__all__ = [
    "Embedder",
    "HashEmbedder",
    "SentenceTransformerEmbedder",
    "select_embedder",
]
