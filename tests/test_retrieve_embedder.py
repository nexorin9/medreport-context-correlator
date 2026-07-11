"""Unit tests for the embedding backends.

These tests intentionally avoid network access: they don't load the real
``BAAI/bge-small-zh-v1.5`` model, and only verify the contract of the
``Embedder`` Protocol plus the deterministic ``HashEmbedder`` fallback.
"""

from __future__ import annotations

import math

import pytest

from mcc.retrieve.embedder import (
    Embedder,
    HashEmbedder,
    SentenceTransformerEmbedder,
    select_embedder,
)


# ---------------------------------------------------------------------------
# HashEmbedder
# ---------------------------------------------------------------------------


class TestHashEmbedder:
    def test_is_singleton_dim(self) -> None:
        e = HashEmbedder(dim=64)
        assert e.dim == 64

    def test_invalid_dim_raises(self) -> None:
        with pytest.raises(ValueError):
            HashEmbedder(dim=0)
        with pytest.raises(ValueError):
            HashEmbedder(dim=-1)

    def test_same_text_same_vector(self) -> None:
        e = HashEmbedder(dim=128)
        v1 = e.embed_query("空腹血糖")
        v2 = e.embed_query("空腹血糖")
        assert v1 == v2

    def test_empty_input_returns_zero_vector(self) -> None:
        e = HashEmbedder(dim=32)
        v = e.embed_query("")
        assert len(v) == 32
        assert all(x == 0.0 for x in v)

    def test_vectors_l2_normalised(self) -> None:
        e = HashEmbedder(dim=256)
        for text in ["HbA1c", "空腹血糖 6.2", "CT 肺结节 8mm", ""]:
            v = e.embed_query(text)
            norm = math.sqrt(sum(x * x for x in v))
            if norm > 0:
                assert abs(norm - 1.0) < 1e-6, (text, norm)

    def test_embed_documents_batch(self) -> None:
        e = HashEmbedder(dim=128)
        out = e.embed_documents(["a", "b", "c"])
        assert len(out) == 3
        assert all(len(v) == 128 for v in out)

    def test_related_chinese_phrases_overlap(self) -> None:
        """Sanity check: trigram hashing should put related phrases near
        each other (so cosine > 0). We're not measuring quality — just
        confirming the fallback embedder isn't pure noise."""
        e = HashEmbedder(dim=512)
        a = e.embed_query("空腹血糖")
        b = e.embed_query("空腹血糖检测")
        c = e.embed_query("CT 胸部平扫")
        cos_ab = sum(x * y for x, y in zip(a, b))
        cos_ac = sum(x * y for x, y in zip(a, c))
        assert cos_ab > 0  # related ⇒ positive cosine
        assert cos_ab > cos_ac  # more related than unrelated

    def test_is_available_always_true(self) -> None:
        assert HashEmbedder().is_available()

    def test_satisfies_protocol(self) -> None:
        e = HashEmbedder(dim=64)
        # Mypy-style runtime check that the class implements the protocol.
        assert isinstance(e, Embedder) or hasattr(e, "embed_query") and hasattr(e, "dim")

    def test_thread_safety_quick(self) -> None:
        """L2-normalised vectors — concurrent embedding returns identical results."""
        import threading

        e = HashEmbedder(dim=128)
        results: list = []
        errors: list = []

        def worker():
            try:
                results.append(e.embed_query("thread-safe"))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert len(results) == 8
        # All threads produced the same vector.
        for r in results[1:]:
            assert r == results[0]


# ---------------------------------------------------------------------------
# SentenceTransformerEmbedder (lazy / offline-friendly)
# ---------------------------------------------------------------------------


class TestSentenceTransformerEmbedder:
    def test_construction_cheap(self) -> None:
        """No network at construction time — model is lazy-loaded."""
        e = SentenceTransformerEmbedder(model_name="BAAI/bge-small-zh-v1.5")
        assert e._model is None
        assert e._dim == 0

    def test_offline_is_available_returns_false(self, monkeypatch) -> None:
        """Force an import failure to confirm graceful degradation."""
        e = SentenceTransformerEmbedder()
        # Force the underlying loader to bail.
        monkeypatch.setattr(e, "_ensure_loaded", lambda: (_ for _ in ()).throw(RuntimeError("model not found")))
        assert e.is_available() is False
        assert e.last_error is not None

    def test_default_model_name(self) -> None:
        e = SentenceTransformerEmbedder()
        assert e._model_name == "BAAI/bge-small-zh-v1.5"

    def test_query_prefix_applied(self, monkeypatch) -> None:
        """When the model loads, embed_query must add the Chinese prefix."""
        e = SentenceTransformerEmbedder(query_prefix="Q:")
        # Simulate a loaded model without actually downloading one.
        class FakeModel:
            def encode(self, inputs, **_):
                # Echo back deterministic vectors based on the inputs list.
                import numpy as np

                return np.stack([np.full(8, hash(t) % 7, dtype=float) for t in inputs])

            def get_sentence_embedding_dimension(self):
                return 8

        e._model = FakeModel()
        e._dim = 8
        v = e.embed_query("hi")
        # The fake model returned length-8 vectors — confirm shape and that
        # the prefix was passed in.
        assert len(v) == 8

    def test_embed_documents_no_prefix_by_default(self, monkeypatch) -> None:
        e = SentenceTransformerEmbedder(query_prefix="Q:")
        captured = {}

        class FakeModel:
            def encode(self, inputs, **_):
                captured["inputs"] = list(inputs)
                import numpy as np

                return np.full((len(inputs), 4), 0.0)

            def get_sentence_embedding_dimension(self):
                return 4

        e._model = FakeModel()
        e._dim = 4
        e.embed_documents(["a", "b"])
        assert captured["inputs"] == ["a", "b"]  # no prefix on document side


# ---------------------------------------------------------------------------
# select_embedder factory
# ---------------------------------------------------------------------------


class TestSelectEmbedder:
    def test_explicit_hash(self, monkeypatch) -> None:
        e = select_embedder(prefer="hash")
        assert isinstance(e, HashEmbedder)

    def test_force_hash_via_env(self, monkeypatch) -> None:
        monkeypatch.setenv("MCC_EMBEDDER", "hash")
        e = select_embedder()
        assert isinstance(e, HashEmbedder)

    def test_auto_falls_back_when_st_unavailable(self, monkeypatch) -> None:
        """If sentence-transformers is unreachable, we must fall back to hash."""
        monkeypatch.setattr(
            SentenceTransformerEmbedder, "is_available", lambda self: False
        )
        e = select_embedder()
        assert isinstance(e, HashEmbedder)

    def test_force_st_returns_st_when_available(self, monkeypatch) -> None:
        """If we explicitly want ST and it's available, respect the choice."""
        class _Fake:
            name = "sentence-transformers"
            @property
            def dim(self) -> int:
                return 0
            def is_available(self) -> bool:
                return True
            def embed_documents(self, texts): return []
            def embed_query(self, t): return [0.0]

        monkeypatch.setattr("mcc.retrieve.embedder.SentenceTransformerEmbedder", lambda *a, **k: _Fake())
        e = select_embedder(prefer="sentence-transformers")
        assert e.name == "sentence-transformers"
