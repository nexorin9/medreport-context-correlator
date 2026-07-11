"""Tests for M2 synonym expansion layer (T19).

Covers
------

1. **Bidirectional expansion**: ``expand_query`` adds canonical primary names
   alongside aliases; ``canonicalize`` maps aliases back to canonicals.
2. **Case normalization**: ``fpg`` / ``FPG`` / ``Fpg`` all canonicalize the
   same; ``GLuCoSe`` → ``血糖``.
3. **User override priority**: default entries win when the user supplies
   a non-``replace_existing`` override; ``replace_existing=true`` shadows
   the default.
4. **Coverage**: ≥10 distinct synonym groups (LIS lab, PACS imaging, vitals,
   custom override).
5. **Router integration**: ``AgenticRetriever`` (T8) keyword filter bridges
   aliases ↔ canonicals end-to-end via the T19 expander.
6. **API integration**: FastAPI ``/search`` route wires the expander from
   ``app.state.synonym_expander`` (defaulting to a fresh ``SynonymExpander``).
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Iterable, List, Optional

import pytest

from mcc.config.terminology import (
    DEFAULT_TERMINOLOGY,
    build_synonym_map,
    load_json_dict,
)
from mcc.retrieve.embedder import HashEmbedder
from mcc.retrieve.synonyms import (
    ExpansionTrace,
    OverrideEntry,
    SynonymExpander,
    default_expander,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def expander() -> SynonymExpander:
    """A fresh expander (no env overrides)."""
    return SynonymExpander(auto_load_env_override=False)


@pytest.fixture
def tmp_override_path(tmp_path):
    """Helper to write a JSON override file in tmpdir and return its path."""

    def _make(entries: List[dict]) -> str:
        path = tmp_path / "overrides.json"
        path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        return str(path)

    return _make


# ---------------------------------------------------------------------------
# 1. Bidirectional expansion (≥10 synonym groups)
# ---------------------------------------------------------------------------


# Each row is (alias, expected_canonical). Cover LIS, PACS, vitals, abbreviations.
SYNONYM_GROUPS: List[tuple] = [
    # --- LIS ---
    ("FPG", "空腹血糖"),
    ("HbA1c", "糖化血红蛋白"),
    ("Fasting Glucose", "空腹血糖"),
    ("TC", "总胆固醇"),
    ("HDL", "高密度脂蛋白"),
    ("LDL", "低密度脂蛋白"),
    ("Cr", "肌酐"),
    ("ALT", "丙氨酸氨基转移酶"),
    ("AST", "天门冬氨酸氨基转移酶"),
    ("TBil", "总胆红素"),
    ("WBC", "白细胞"),
    ("PLT", "血小板"),
    ("CRP", "C反应蛋白"),
    ("TSH", "促甲状腺激素"),
    ("PCT", "降钙素原"),
    ("ESR", "血沉"),
    ("INR", "国际标准化比值"),
    ("OGTT", "糖耐量试验"),
    ("HOMA-IR", "胰岛素抵抗指数"),
    ("GA", "糖化白蛋白"),
    # --- PACS imaging ---
    ("GGO", "磨玻璃影"),
    ("LVEF", "心脏射血分数"),
    ("EF", "心脏射血分数"),
    ("IVS", "室间隔厚度"),
    # --- Vitals ---
    ("HR", "心率"),
    ("BP", "血压"),
    ("SpO2", "血氧饱和度"),
    ("BMI", "BMI"),
]


@pytest.mark.parametrize("alias,expected", SYNONYM_GROUPS)
def test_canonicalize_alias_maps_to_primary(expander: SynonymExpander, alias: str, expected: str) -> None:
    """Every documented alias maps to its canonical primary."""
    assert expander.canonicalize(alias) == expected


# ---------------------------------------------------------------------------
# 2. Case normalization
# ---------------------------------------------------------------------------


def test_case_insensitive_canonicalize(expander: SynonymExpander) -> None:
    """Lower/upper/mixed case all canonicalize identically."""
    assert expander.canonicalize("fpg") == "空腹血糖"
    assert expander.canonicalize("FPG") == "空腹血糖"
    assert expander.canonicalize("Fpg") == "空腹血糖"
    assert expander.canonicalize("hba1c") == "糖化血红蛋白"
    assert expander.canonicalize("HBA1C") == "糖化血红蛋白"
    # GLU is a duplicate alias across 空腹血糖 and 血糖; the first declared
    # wins (空腹血糖), so canonicalizing "glu" returns that.
    assert expander.canonicalize("glu") == "空腹血糖"
    assert expander.canonicalize("GLU") == "空腹血糖"


def test_canonicalize_passes_through_unknown(expander: SynonymExpander) -> None:
    """Unknown aliases → ``None`` (caller decides fallback)."""
    assert expander.canonicalize("NotARealTerm") is None
    assert expander.canonicalize("") is None
    assert expander.canonicalize("   ") is None


def test_canonical_self_map(expander: SynonymExpander) -> None:
    """Canonical primary names map to themselves (case-insensitive)."""
    assert expander.canonicalize("空腹血糖") == "空腹血糖"
    assert expander.canonicalize("FPG") == "空腹血糖"
    # Case-insensitive canonical lookup.
    assert expander.canonicalize("fpg") == "空腹血糖"


# ---------------------------------------------------------------------------
# 3. Bidirectional expand_query / expand_to_canonicals / expand_item_name
# ---------------------------------------------------------------------------


def test_expand_query_appends_canonical_as_supplement(expander: SynonymExpander) -> None:
    """``FPG 升高`` expands to ``FPG 升高 (空腹血糖)`` (supplemental suffix)."""
    out = expander.expand_query("FPG 升高")
    assert "FPG" in out
    assert "空腹血糖" in out
    assert "升高" in out
    # The original query text is preserved as-is, supplement appended.
    assert out.startswith("FPG 升高")


def test_expand_query_idempotent(expander: SynonymExpander) -> None:
    """Expanding an already-expanded query is a no-op (no duplicate supplement)."""
    once = expander.expand_query("FPG 升高")
    twice = expander.expand_query(once)
    # Canonical name appears the same number of times.
    assert twice.count("空腹血糖") == once.count("空腹血糖")


def test_expand_query_passthrough_unknown(expander: SynonymExpander) -> None:
    """Unknown tokens are preserved verbatim."""
    out = expander.expand_query("近三年 FPG 趋势 random_word 123")
    assert "FPG" in out
    assert "空腹血糖" in out
    assert "random_word" in out
    assert "123" in out
    assert "近三年" in out
    assert "趋势" in out


def test_expand_query_empty(expander: SynonymExpander) -> None:
    """Empty input returns empty string."""
    assert expander.expand_query("") == ""


def test_expand_to_canonicals_preserves_order(expander: SynonymExpander) -> None:
    """Canonical names appear in left-to-right order, deduped."""
    c = expander.expand_to_canonicals("查 HbA1c 和 FPG 还有 体重")
    assert c == ["糖化血红蛋白", "空腹血糖", "体重"]


def test_expand_item_name_canonicalizes(expander: SynonymExpander) -> None:
    """``expand_item_name`` maps an English item name to its Chinese canonical."""
    assert expander.expand_item_name("FPG") == "空腹血糖"
    assert expander.expand_item_name("Fasting Glucose") == "空腹血糖"
    # Passthrough for unknown.
    assert expander.expand_item_name("Unknown Item") == "Unknown Item"
    # Empty input → empty output.
    assert expander.expand_item_name("") == ""


def test_expand_query_with_trace_diagnostics(expander: SynonymExpander) -> None:
    """``expand_query_with_trace`` returns the structured expansion trace."""
    trace: ExpansionTrace = expander.expand_query_with_trace("查 HbA1c 和 FPG 还有 体重")
    assert trace.input_text == "查 HbA1c 和 FPG 还有 体重"
    # expanded_canonicals returns the canonical primary names (not aliases).
    assert "糖化血红蛋白" in trace.expanded_canonicals
    assert "空腹血糖" in trace.expanded_canonicals
    assert "体重" in trace.expanded_canonicals
    assert "HbA1c" not in trace.expanded_canonicals
    # Unknown tokens (CJK particles not in dictionary).
    assert "和" in trace.unknown_tokens
    assert "查" in trace.unknown_tokens
    # canonical names appear in output_text (as supplemental suffix).
    assert "糖化血红蛋白" in trace.output_text
    assert "空腹血糖" in trace.output_text
    # Original tokens preserved.
    assert "HbA1c" in trace.output_text
    assert "FPG" in trace.output_text
    assert "体重" in trace.output_text


def test_expand_query_no_duplicate_when_canonical_already_in_text(
    expander: SynonymExpander,
) -> None:
    """When the input already contains the canonical primary, no supplement appended."""
    # "空腹血糖" is the canonical; input already has it → no supplement added.
    out = expander.expand_query("空腹血糖 升高")
    # The supplement "(...)" must NOT be appended because the canonical is
    # already present.
    assert " 升高" in out
    # The canonical appears once.
    assert out.count("空腹血糖") == 1
    # No parenthetical supplement should be added.
    assert "(" not in out


# ---------------------------------------------------------------------------
# 4. User override priority
# ---------------------------------------------------------------------------


def test_user_override_replaces_default_when_replace_true(
    expander: SynonymExpander, tmp_override_path
) -> None:
    """``replace_existing=true`` shadows the default mapping."""
    path = tmp_override_path(
        [{"alias": "FPG", "canonical": "CUSTOM_FPG", "replace_existing": True}]
    )
    applied = expander.load_override(path)
    assert applied == 1
    assert expander.canonicalize("FPG") == "CUSTOM_FPG"


def test_user_override_ignored_when_replace_false(
    expander: SynonymExpander, tmp_override_path
) -> None:
    """Default mapping wins when user override has ``replace_existing=false``."""
    path = tmp_override_path(
        [{"alias": "FPG", "canonical": "CUSTOM_FPG", "replace_existing": False}]
    )
    applied = expander.load_override(path)
    assert applied == 0
    assert expander.canonicalize("FPG") == "空腹血糖"


def test_user_override_adds_new_alias(expander: SynonymExpander, tmp_override_path) -> None:
    """Override adds a new alias → it maps to the canonical primary."""
    path = tmp_override_path([{"alias": "MyHospitalFPG", "canonical": "空腹血糖"}])
    applied = expander.load_override(path)
    assert applied == 1
    assert expander.canonicalize("MyHospitalFPG") == "空腹血糖"
    # Original aliases still work.
    assert expander.canonicalize("FPG") == "空腹血糖"


def test_user_override_replaces_default_then_canonical_kept(
    expander: SynonymExpander, tmp_override_path
) -> None:
    """After replace, the **old canonical** still appears via the old alias."""
    # Add a second alias for an existing canonical primary (replace existing=true)
    path = tmp_override_path(
        [{"alias": "FPG-Custom", "canonical": "空腹血糖", "replace_existing": True}]
    )
    applied = expander.load_override(path)
    assert applied == 1
    assert expander.canonicalize("FPG-Custom") == "空腹血糖"
    # alias list contains both.
    aliases = expander.aliases_of("空腹血糖")
    assert "fpg-custom" in aliases
    assert "fpg" in aliases


def test_user_override_malformed_silently_ignored(
    expander: SynonymExpander, tmp_override_path
) -> None:
    """Bad entries (missing alias / canonical) don't crash, don't apply."""
    path = tmp_override_path(
        [
            {"alias": "", "canonical": "空腹血糖"},  # empty alias
            {"alias": "OK"},  # missing canonical
            {"canonical": "空腹血糖"},  # missing alias
            {"alias": 123, "canonical": 456},  # wrong types
            {"alias": "FPG-OK", "canonical": "空腹血糖"},  # valid entry
        ]
    )
    applied = expander.load_override(path)
    assert applied == 1
    assert expander.canonicalize("FPG-OK") == "空腹血糖"


def test_user_override_missing_file_returns_zero(expander: SynonymExpander) -> None:
    """Missing file → 0 applied, no crash."""
    assert expander.load_override("/nonexistent/path/overrides.json") == 0


def test_user_override_empty_path_returns_zero(expander: SynonymExpander) -> None:
    """Empty path → 0 applied."""
    assert expander.load_override("") == 0


def test_user_override_via_constructor(expander: SynonymExpander) -> None:
    """Overrides can be passed to the constructor directly."""
    e = SynonymExpander(
        overrides=[OverrideEntry(alias="FPG", canonical="CUSTOM_FPG", replace_existing=True)],
        auto_load_env_override=False,
    )
    assert e.canonicalize("FPG") == "CUSTOM_FPG"


# ---------------------------------------------------------------------------
# 5. Dictionary coverage (≥60 entries from DEFAULT_TERMINOLOGY)
# ---------------------------------------------------------------------------


def test_default_terminology_has_60_plus_entries() -> None:
    """The built-in dictionary must have ≥60 entries (T19 spec)."""
    assert len(DEFAULT_TERMINOLOGY) >= 60


def test_default_expander_loaded_with_all_defaults() -> None:
    """``default_expander()`` has the same size as the built-in dict (minus overrides)."""
    e = default_expander()
    # size = number of distinct (alias → canonical) mappings
    syn_map = build_synonym_map()
    assert e.size >= len(syn_map)


def test_terminology_json_loadable() -> None:
    """``terminology.json`` round-trips via ``load_json_dict`` (≥60 rows)."""
    json_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "src",
        "mcc",
        "config",
        "terminology.json",
    )
    json_path = os.path.normpath(json_path)
    assert os.path.exists(json_path), f"terminology.json not found at {json_path}"
    rows = load_json_dict(json_path)
    assert len(rows) >= 60
    # Each row has a non-empty primary.
    for row in rows:
        assert isinstance(row, dict)
        assert row["primary"]


# ---------------------------------------------------------------------------
# 6. is_known / canonicals / aliases_of
# ---------------------------------------------------------------------------


def test_is_known(expander: SynonymExpander) -> None:
    assert expander.is_known("FPG") is True
    assert expander.is_known("fpg") is True
    assert expander.is_known("Unknown") is False
    assert expander.is_known("") is False
    assert expander.is_known("   ") is False


def test_canonicals_property(expander: SynonymExpander) -> None:
    """``canonicals`` returns a frozenset of preserved-case canonical names."""
    c = expander.canonicals
    assert "空腹血糖" in c
    assert "FPG" not in c  # aliases not included
    assert "糖化血红蛋白" in c


def test_aliases_of(expander: SynonymExpander) -> None:
    aliases = expander.aliases_of("空腹血糖")
    assert "fpg" in aliases
    assert "fasting glucose" in aliases
    assert "空腹血糖" not in aliases  # primary not in own aliases (case-insens)
    # Unknown canonical → empty tuple.
    assert expander.aliases_of("UnknownCanonical") == ()


# ---------------------------------------------------------------------------
# 7. Router integration (T8 + T19)
# ---------------------------------------------------------------------------


def test_router_keyword_filter_bridges_aliases_and_canonicals(
    expander: SynonymExpander,
) -> None:
    """A query written in English matches a report whose items are in Chinese (and vice versa)."""
    from mcc.retrieve.router import _keyword_filter

    class _FakeItem:
        def __init__(self, name, raw_excerpt=""):
            self.name = name
            self.raw_excerpt = raw_excerpt

    class _FakeChunk:
        def __init__(self, chunk_id, text):
            self.chunk_id = chunk_id
            self.text = text

    class _FakeReport:
        def __init__(self, accession_no, items=None, chunks=None):
            self.accession_no = accession_no
            self.items = items or []
            self.text_chunks = chunks or []

    # Report uses the Chinese canonical primary.
    report_cn = _FakeReport(
        "ACC-CN",
        items=[_FakeItem("空腹血糖")],
        chunks=[_FakeChunk("c1", "近期空腹血糖偏高")],
    )
    # Report uses an English alias.
    report_en = _FakeReport(
        "ACC-EN",
        items=[_FakeItem("FPG"), _FakeItem("Fasting Glucose")],
        chunks=[_FakeChunk("c2", "FPG elevated")],
    )
    # Report that has nothing to do with glucose.
    report_other = _FakeReport(
        "ACC-OTHER",
        items=[_FakeItem("Heart Rate")],
        chunks=[_FakeChunk("c3", "Patient stable")],
    )

    # Query in English: should match BOTH the Chinese-canonical report and the
    # English-alias report via the T19 expander.
    kept = _keyword_filter([report_cn, report_en, report_other], "FPG elevated", expander)
    assert "ACC-CN" in kept
    assert "ACC-EN" in kept
    assert "ACC-OTHER" not in kept


# ---------------------------------------------------------------------------
# 8. AgenticRetriever end-to-end alias bridging
# ---------------------------------------------------------------------------


def test_agentic_retriever_uses_expander_in_keyword_filter(tmp_path) -> None:
    """``AgenticRetriever.search`` end-to-end via the T19 expander (no LLM)."""
    from mcc.retrieve.embedder import HashEmbedder
    from mcc.retrieve.router import AgenticRetriever
    from mcc.retrieve.vector_store import IndexRecord, SqliteVecStore

    class _FakeItem:
        def __init__(self, name):
            self.name = name
            self.raw_excerpt = ""

    class _FakeChunk:
        def __init__(self, chunk_id, text):
            self.chunk_id = chunk_id
            self.text = text

    class _FakeReport:
        def __init__(self, accession_no, items=None, chunks=None):
            self.accession_no = accession_no
            self.items = items or []
            self.text_chunks = chunks or []

    # One report uses Chinese canonical primary, no LLM, no real embedder load.
    report_cn = _FakeReport(
        "ACC-CN-001",
        items=[_FakeItem("空腹血糖")],
        chunks=[_FakeChunk("CHUNK-CN-1", "空腹血糖升高 7.5 mmol/L")],
    )
    report_cn.patient_id = "P-0001"  # type: ignore[attr-defined]
    embedder = HashEmbedder(dim=64)
    # Use a tmp_path SQLite DB so the schema persists across _connect() calls
    # (an :memory: DB is per-connection and would lose schema on upsert).
    db_path = tmp_path / "vec.sqlite3"
    store = SqliteVecStore(f"sqlite:///{db_path}")
    # Index the chunk via embedder.
    from mcc.retrieve.vector_store import embed_index

    embed_index(
        embedder=embedder,
        store=store,
        reports=[report_cn],
        sections=None,
    )

    retriever = AgenticRetriever(
        embedder=embedder,
        vector_store=store,
        reports=[report_cn],
        llm_client=None,  # always degraded
    )
    result = retriever.search("FPG 升高", patient_id="P-0001")
    # Without T19: FPG wouldn't match 空腹血糖 → 0 hits; with T19: matched.
    assert len(result.top_k_reports) >= 1
    assert any(r.accession_no == "ACC-CN-001" for r in result.top_k_reports)


# ---------------------------------------------------------------------------
# 9. API integration: /search route wires the expander from app.state
# ---------------------------------------------------------------------------


def test_api_search_resolves_expander_from_app_state(monkeypatch) -> None:
    """The /search route uses ``app.state.synonym_expander`` (or a default)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from mcc.api.main import create_app  # type: ignore
    from mcc.api.search import router as search_router

    # We don't want to spin up the full app — verify _resolve_retriever directly.
    from mcc.api.search import _resolve_retriever

    # Build a minimal app.state stub.
    app = FastAPI()
    app.include_router(search_router)

    class _FakeReq:
        def __init__(self, app):
            self.app = app

    # Patch state with a custom expander to verify it's used.
    sentinel = SynonymExpander(auto_load_env_override=False)
    sentinel.load_override = lambda *_a, **_k: 0  # type: ignore[assignment]
    sentinel.canonicalize = lambda name: "SENTINEL_CANON" if name else None  # type: ignore[assignment]

    class _State:
        pass

    state = _State()
    state.synonym_expander = sentinel  # type: ignore[attr-defined]
    state.embedder = HashEmbedder()  # type: ignore[attr-defined]
    state.vector_store = None  # type: ignore[attr-defined]
    state.reports_by_patient = {}  # type: ignore[attr-defined]
    state.llm_client = None  # type: ignore[attr-defined]

    class _App:
        def __init__(self, state):
            self.state = state

    req = _FakeReq(_App(state))
    retriever = _resolve_retriever(req, force_degraded=True)
    # The expander wired into the retriever must be the sentinel one.
    assert retriever.expander is sentinel
    assert retriever.expander.canonicalize("FPG") == "SENTINEL_CANON"


def test_api_search_default_expander_when_state_missing(monkeypatch) -> None:
    """When ``state.synonym_expander`` is absent, a fresh default expander is used."""
    from mcc.api.search import _resolve_retriever

    class _FakeReq:
        def __init__(self, app):
            self.app = app

    class _State:
        pass

    state = _State()
    # No synonym_expander attribute.
    state.embedder = None  # type: ignore[attr-defined]
    state.vector_store = None  # type: ignore[attr-defined]
    state.reports_by_patient = {}  # type: ignore[attr-defined]
    state.llm_client = None  # type: ignore[attr-defined]

    class _App:
        def __init__(self, state):
            self.state = state

    req = _FakeReq(_App(state))
    retriever = _resolve_retriever(req, force_degraded=True)
    # Must be a usable expander with the default dictionary loaded.
    assert retriever.expander.canonicalize("FPG") == "空腹血糖"
    assert retriever.expander.canonicalize("HbA1c") == "糖化血红蛋白"
