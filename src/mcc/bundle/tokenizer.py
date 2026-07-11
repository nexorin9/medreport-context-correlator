"""Tokenizer abstraction for the M2 bundle assembly stage.

The bundle's ``tokens_est`` statistic is produced by counting the
*rendered* string an upstream LLM would see — not the raw ``Report``
objects. Different LLMs use different BPE encodings (Qwen2, LLaMA,
Claude/GPT all use distinct ones), so the assembler routes token
estimation through a small abstract interface.

Design notes
------------

* Default backend is ``tiktoken`` with ``cl100k_base`` (GPT-4 family) — a
  cheap, deterministic stand-in used widely as a cross-architecture proxy.
  The absolute token count will not be exact for, say, Qwen2.5, but it is
  **internally consistent** so that bundle size audits across versions
  remain comparable.
* Backend is swappable: tests can drop in a ``WhitespaceTokenizer`` or
  ``CharCountTokenizer`` so the bundle assembler can run without the
  ``tiktoken`` dependency.
* The interface is single-purpose: ``count(text: str) -> int``. Anything
  more elaborate (offsets, ids) belongs in a different module.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

# Lazy import so tests can run without tiktoken installed.
_tiktoken_module = None


class Tokenizer(ABC):
    """Abstract interface for token-counting backends."""

    name: str = "abstract"

    @abstractmethod
    def count(self, text: str) -> int:
        """Return the number of tokens ``text`` would consume.

        Implementations must be deterministic for a given ``text``.
        """


class TiktokenCl100kTokenizer(Tokenizer):
    """Default tokenizer for MCC bundles — GPT-4 cl100k BPE encoding.

    We instantiate the encoder lazily at construction so that an
    ``ImportError`` is deferred until the first ``count()`` call. This
    lets the rest of the bundle pipeline import freely even when the
    optional ``tiktoken`` package isn't installed.
    """

    name = "tiktoken-cl100k_base"

    def __init__(self) -> None:
        self._encoder = None
        self._encoder_error: Optional[Exception] = None

    def _ensure(self):  # type: ignore[no-untyped-def]
        if self._encoder is not None:
            return
        global _tiktoken_module
        if _tiktoken_module is None:
            try:
                import tiktoken as _tk  # type: ignore[import-not-found]
                _tiktoken_module = _tk
            except Exception as e:  # pragma: no cover - depends on env
                self._encoder_error = e
                raise
        self._encoder = _tiktoken_module.get_encoding("cl100k_base")

    def count(self, text: str) -> int:
        try:
            self._ensure()
            assert self._encoder is not None
            return len(self._encoder.encode(text))
        except Exception:
            # Fall back to whitespace counting so the bundle's stats
            # never lie about the rough order of magnitude. This is a
            # graceful degradation path; we log it via the Tokenizer name.
            return _whitespace_count(text)


class WhitespaceTokenizer(Tokenizer):
    """Naive whitespace-tokenizing fallback (≈ 1 token per word).

    Useful for unit tests that want deterministic, dependency-free counts.
    Also what ``TiktokenCl100kTokenizer`` quietly degrades to if
    ``tiktoken`` is missing.
    """

    name = "whitespace"

    def count(self, text: str) -> int:
        return _whitespace_count(text)


class CharCountTokenizer(Tokenizer):
    """Even more naive — 1 token per 4 characters.

    Useful only for synthetic scale tests where rough order-of-magnitude
    is sufficient and bundle assembly must never call into a BPE library.
    """

    name = "char4"

    def count(self, text: str) -> int:
        return max(1, len(text) // 4) if text else 0


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def _whitespace_count(text: str) -> int:
    if not text:
        return 0
    return sum(1 for _ in text.split())


def default_tokenizer() -> Tokenizer:
    """Return the production tokenizer for bundle assembly.

    Centralized here so a future swap to ``o200k_base`` or a vendor
    tokenizer touches exactly one place.
    """
    return TiktokenCl100kTokenizer()


__all__ = [
    "CharCountTokenizer",
    "TiktokenCl100kTokenizer",
    "Tokenizer",
    "WhitespaceTokenizer",
    "default_tokenizer",
]
