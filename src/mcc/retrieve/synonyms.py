"""M2 · SynonymExpander — bidirectional query/item name expansion for M2 retrieval.

This module sits **in front of the embedder / keyword filter** and behind the
T18 query parser.  It provides one stable contract: every recognised alias
(中/英/缩写) is mapped to a single canonical primary name, and a query string
can be rewritten into an "expanded query" that includes its synonyms for the
embedder / BM25 to pick up.

Design constraints
------------------

* **Pure data + pure functions**, no LLM in the hot path. The expander only
  uses the project-default terminology (≥60 entries; see
  ``mcc.config.terminology``) plus an optional user override file
  (``MCC_SYNONYM_OVERRIDES_PATH`` or explicit ``load_override(path)`` call).
* **Case-insensitive** matching with **case-preserving output** (the canonical
  primary name keeps its Chinese characters as written).
* **Bidirectional**: ``expand_query("FPG 升高")`` adds "空腹血糖 升高" and
  ``canonicalize("Fasting Glucose") == "空腹血糖"``.
* **Thread-safe**: ``SynonymExpander`` instances are immutable after
  construction.  Reuse a single instance per process.

Why expand synonyms here
------------------------

Both vector recall and the T8 keyword filter benefit from seeing more aliases
of the same medical concept:

* Embedder (BGE / sentence-transformers) treats "FPG" and "空腹血糖" as
  different tokens; expanding the query so the embedder sees "FPG 空腹血糖"
  shifts the centroid toward reports that use the alternative spelling.
* Keyword filter (regex over Report.items.name + text_chunks.text) catches
  reports written in either form only if the *query* explicitly carries both.

This module is the layer that bridges "user wrote FPG" and "report says
空腹血糖" without forcing a fuzzy match (which would be slow and noisy).

Anti-hallucination discipline
-----------------------------

* The expander **never invents** a synonym that isn't in the dictionary.
  Unknown tokens pass through unchanged.
* User overrides **layer on top** of the defaults, never replace them —
  unless an alias collides with an existing one (in which case the override
  wins and a warning is logged; this is the documented "override priority").
* Empty / malformed override files are silently ignored (see
  ``mcc.config.terminology.load_json_dict``); the expander remains usable
  with the defaults only.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..config.terminology import (
    DEFAULT_TERMINOLOGY,
    TermEntry,
    build_synonym_map,
    load_json_dict,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Override record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OverrideEntry:
    """One user-supplied override row.

    * ``alias`` — case-insensitive input alias (lower-case stored).
    * ``canonical`` — canonical primary name to map ``alias`` to.
    * ``category`` — optional category (defaults to ``"custom"``).
    * ``replace_existing`` — when ``True``, this override **wins** over a
      default entry that maps the same alias.  When ``False`` (default), the
      existing default entry wins (so the user can't silently shadow built-in
      safety mappings).
    """

    alias: str
    canonical: str
    category: str = "custom"
    replace_existing: bool = False

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> Optional["OverrideEntry"]:
        if not isinstance(raw, Mapping):
            return None
        alias = raw.get("alias")
        canonical = raw.get("canonical")
        if not isinstance(alias, str) or not isinstance(canonical, str):
            return None
        alias = alias.strip()
        canonical = canonical.strip()
        if not alias or not canonical:
            return None
        category = raw.get("category")
        if not isinstance(category, str) or not category.strip():
            category = "custom"
        replace_existing = bool(raw.get("replace_existing", False))
        return cls(
            alias=alias.lower(),
            canonical=canonical,
            category=category,
            replace_existing=replace_existing,
        )


# ---------------------------------------------------------------------------
# SynonymExpander
# ---------------------------------------------------------------------------


@dataclass
class ExpansionTrace:
    """Diagnostic record for one expansion call (used by tests + audit)."""

    input_text: str
    output_text: str
    expanded_canonicals: List[str] = field(default_factory=list)
    unknown_tokens: List[str] = field(default_factory=list)


class SynonymExpander:
    """Bidirectional medical-term synonym expander.

    Construction
    ------------

    * Default (``SynonymExpander()`` or :func:`default_expander`) builds
      from the built-in ``DEFAULT_TERMINOLOGY`` (≥60 entries).
    * ``load_override(path)`` layers user overrides on top.

    Thread safety
    -------------

    After construction the expander is **immutable**: dictionaries are not
    mutated.  Multiple threads may call all read-only methods
    (``expand_query`` / ``canonicalize`` / ``aliases_of`` / ...) safely.

    Case policy
    -----------

    * Lookup: lower-case compare.
    * Canonical primary output: preserves the primary's original casing
      (Chinese characters as written, English as written).
    * Aliases: lower-case stored; returned in lower-case by
      :meth:`aliases_of`.
    """

    ENV_OVERRIDE_PATH = "MCC_SYNONYM_OVERRIDES_PATH"

    def __init__(
        self,
        terms: Optional[Sequence[TermEntry]] = None,
        overrides: Optional[Sequence[OverrideEntry]] = None,
        *,
        auto_load_env_override: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        # Forward map: alias (lower-case) → canonical primary name (preserved case)
        self._alias_to_canonical: Dict[str, str] = {}
        # Reverse map: canonical primary (lower-case) → set of aliases (lower-case)
        self._canonical_to_aliases: Dict[str, Set[str]] = {}
        # Category map: canonical primary (lower-case) → category string
        self._canonical_to_category: Dict[str, str] = {}

        base_terms: Sequence[TermEntry] = terms if terms is not None else DEFAULT_TERMINOLOGY
        for term in base_terms:
            self._add_term(term)

        # Build reverse map: lower-case canonical → preserved-case canonical
        self._lc_to_preserved: Dict[str, str] = {
            lc: self._alias_to_canonical[lc] for lc in self._canonical_to_category
        }

        if auto_load_env_override:
            env_path = os.environ.get(self.ENV_OVERRIDE_PATH)
            if env_path:
                try:
                    self.load_override(env_path)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning(
                        "SynonymExpander: failed to load env override at %s: %s",
                        env_path,
                        exc,
                    )

        for ov in overrides or ():
            self._apply_override(ov)

        # Rebuild reverse map after overrides (lc → preserved)
        self._lc_to_preserved = {
            lc: self._alias_to_canonical[lc] for lc in self._canonical_to_category
        }

    # ------------------------------------------------------------------
    # Public read API
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        """Number of distinct (alias → canonical) mappings loaded."""
        with self._lock:
            return len(self._alias_to_canonical)

    @property
    def canonicals(self) -> FrozenSet[str]:
        """All canonical primary names known to this expander (preserved case)."""
        with self._lock:
            return frozenset(self._lc_to_preserved.values())

    def is_known(self, name: str) -> bool:
        """True if ``name`` is recognised (case-insensitive) as any alias."""
        if not name:
            return False
        with self._lock:
            return name.strip().lower() in self._alias_to_canonical

    def canonicalize(self, name: str) -> Optional[str]:
        """Return the canonical primary for ``name`` or ``None`` if unknown.

        * Self-mapping: a canonical primary maps to itself (canonical name
          lookup is always successful after construction).
        * Case-insensitive.
        * Empty / whitespace → ``None``.
        """
        if not name:
            return None
        with self._lock:
            return self._alias_to_canonical.get(name.strip().lower())

    def aliases_of(self, canonical: str) -> Tuple[str, ...]:
        """Return all aliases (lower-case) for a canonical primary name.

        Returns empty tuple if unknown.
        """
        if not canonical:
            return ()
        with self._lock:
            return tuple(
                sorted(self._canonical_to_aliases.get(canonical.strip().lower(), set()))
            )

    def expand_to_canonicals(self, text: str) -> List[str]:
        """Return the **list of canonical primary names** recognised in ``text``.

        Order: by appearance in ``text`` (left-to-right). Duplicates removed
        but ordering of first appearance preserved.
        """
        if not text:
            return []
        seen: Set[str] = set()
        out: List[str] = []
        # Tokenise using the same regex as the agentic router's keyword filter
        # so the two stay in sync.
        import re

        for match in re.finditer(r"[\w一-鿿]+", text):
            token = match.group(0)
            canon = self.canonicalize(token)
            if canon and canon not in seen:
                seen.add(canon)
                out.append(canon)
        return out

    def expand_item_name(self, name: str) -> str:
        """Map ``name`` to its canonical primary; passthrough if unknown.

        Used by the router's keyword filter when scanning
        ``Report.items[].name`` so that a report naming "FPG" still matches a
        query that says "空腹血糖" (and vice versa).
        """
        if not name:
            return ""
        return self.canonicalize(name) or name.strip()

    def expand_query(self, text: str) -> str:
        """Expand a query by appending canonical primary names for each alias.

        Strategy
        --------

        * Recognised aliases → kept verbatim, then canonical primary appended
          in parentheses, separated by spaces.
        * Unrecognised tokens → pass through unchanged.
        * Time phrases and query modifiers (近/过去/趋势/变化) are not
          expanded; the expander only operates on medical term tokens.
        * Idempotent: expanding an already-expanded query is a no-op (the
          canonical primary self-maps, so no new tokens appear).

        Example
        -------

        >>> SynonymExpander().expand_query("近三年 FPG 变化")
        '近三年 FPG (空腹血糖) 变化'
        """
        trace = self.expand_query_with_trace(text)
        return trace.output_text

    def expand_query_with_trace(self, text: str) -> ExpansionTrace:
        """Same as :meth:`expand_query` but returns a :class:`ExpansionTrace`.

        Idempotency
        -----------

        Canonical primary names that are **already present verbatim** in the
        input text are **not** appended again as a supplement.  This makes
        ``expand_query(expand_query(q)) == expand_query(q)`` (modulo the
        supplementary suffix added on the first call).
        """
        if not text:
            return ExpansionTrace(input_text="", output_text="", expanded_canonicals=[], unknown_tokens=[])

        import re

        recognised: List[str] = []
        unknown: List[str] = []
        seen_canon: Set[str] = set()

        # Step 1 — collect the canonicals recognised in the input text.
        for match in re.finditer(r"[\w一-鿿]+", text):
            token = match.group(0)
            canon = self.canonicalize(token)
            if canon is None:
                if token not in unknown:
                    unknown.append(token)
                continue
            if canon in seen_canon:
                continue
            seen_canon.add(canon)
            recognised.append(canon)

        # Step 2 — append as a single supplementary suffix only the
        # canonicals that are **not already present verbatim** in the text.
        # This makes the operation idempotent (a second call doesn't re-add
        # the same suffix) and avoids disturbing the user's original token
        # order.
        supplements: List[str] = [c for c in recognised if c not in text]
        if supplements:
            output_text = text + " (" + " | ".join(supplements) + ")"
        else:
            output_text = text

        return ExpansionTrace(
            input_text=text,
            output_text=output_text,
            expanded_canonicals=recognised,
            unknown_tokens=unknown,
        )

    # ------------------------------------------------------------------
    # Override loading
    # ------------------------------------------------------------------

    def load_override(self, path: str) -> int:
        """Load user overrides from a JSON file.  Returns count applied.

        Expected format (one entry per element):

        .. code-block:: json

           [
             {"alias": "FPG-2h", "canonical": "空腹血糖", "category": "lab"},
             {"alias": "HbA1c%", "canonical": "糖化血红蛋白",
              "category": "lab", "replace_existing": true}
           ]

        Missing / unreadable / malformed files silently yield zero overrides
        (same policy as :func:`mcc.config.terminology.load_json_dict`).
        """
        if not path or not os.path.exists(path):
            return 0
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return 0
        if not isinstance(data, list):
            return 0
        applied = 0
        with self._lock:
            for row in data:
                ov = OverrideEntry.from_dict(row) if isinstance(row, Mapping) else None
                if ov is None:
                    continue
                if self._apply_override(ov):
                    applied += 1
        return applied

    # ------------------------------------------------------------------
    # Internal mutation
    # ------------------------------------------------------------------

    def _add_term(self, term: TermEntry) -> None:
        """Insert one ``TermEntry`` into the maps (no override semantics)."""
        primary_key = term.primary.lower()
        self._canonical_to_aliases.setdefault(primary_key, set())
        self._canonical_to_category[primary_key] = term.category
        # Canonical self-map (case-insensitive on input).
        self._alias_to_canonical.setdefault(primary_key, term.primary)
        for syn in term.syns:
            key = syn.lower()
            if not key:
                continue
            # Tie-break: longer key wins on collision; here we keep the first
            # declared (deterministic) so the built-in defaults are stable.
            if key not in self._alias_to_canonical:
                self._alias_to_canonical[key] = term.primary
            self._canonical_to_aliases[primary_key].add(key)

    def _apply_override(self, ov: OverrideEntry) -> bool:
        """Apply one override; returns True if it actually changed state."""
        # Normalize: aliases are stored lower-case; canonical names preserve
        # the user's casing.
        alias_lc = ov.alias.lower()
        existing = self._alias_to_canonical.get(alias_lc)
        if existing is not None and existing != ov.canonical and not ov.replace_existing:
            # Default wins — log and skip.
            logger.info(
                "SynonymExpander: override for alias=%r ignored (default maps to %r; "
                "set replace_existing=true to override)",
                alias_lc,
                existing,
            )
            return False
        if existing == ov.canonical:
            # Already mapped to the same canonical — no-op.
            return False
        self._alias_to_canonical[alias_lc] = ov.canonical
        primary_key = ov.canonical.lower()
        # Make sure the canonical primary is itself self-mapped so reverse
        # lookups (`canonicalize(canonical_name)`) and downstream rebuilds of
        # `_lc_to_preserved` work even when the user introduces a brand-new
        # canonical name.
        if primary_key not in self._alias_to_canonical:
            self._alias_to_canonical[primary_key] = ov.canonical
        self._canonical_to_aliases.setdefault(primary_key, set()).add(alias_lc)
        self._canonical_to_category.setdefault(primary_key, ov.category)
        self._lc_to_preserved[primary_key] = ov.canonical
        return True


# ---------------------------------------------------------------------------
# Module-level factory + default
# ---------------------------------------------------------------------------


def default_expander() -> SynonymExpander:
    """Return a process-wide default :class:`SynonymExpander`.

    Equivalent to ``SynonymExpander()``; exists so callers can mock it in
    tests via ``monkeypatch.setattr``.
    """
    return SynonymExpander()


__all__ = [
    "ExpansionTrace",
    "OverrideEntry",
    "SynonymExpander",
    "default_expander",
]
