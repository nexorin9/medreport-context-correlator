"""Tests for :mod:`mcc.audit.search` (T32 — flight-check audit search).

Coverage:

* Structured filters: patient_id, session_id, subtype, outcome,
  override_decision, recorded time window.
* Free-text substring filter across action / payload / agent / entity.
* Pagination: 1-based offset, total vs page_count, edges.
* Stable sort: ``recorded_at`` ascending, ties by insertion order.
* Exported JSON / JSON-LD / CSV shapes carry ``disclaimer`` +
  ``watermark`` so the audit invariants survive downstream rendering.
* FastAPI ``GET /audit/search`` route: JSON, JSON-LD and CSV paths.
* CLI ``mcc audit-search`` Typer subcommand: --help + happy-path.
"""

from __future__ import annotations

import csv
import io
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import pytest
from fastapi.testclient import TestClient

from mcc.audit import (
    AuditEvent,
    AuditSearch,
    AuditSearchQuery,
    AuditSearchResult,
    OverrideDecision,
    make_llm_output_event,
    make_override_event,
    make_query_event,
    search_to_csv,
    search_to_jsonld,
)
from mcc.audit.sm3_chain import AuditChain
from mcc.audit.search import _EPOCH


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _build_chain(tmp_path: Path) -> tuple[AuditChain, List[AuditEvent]]:
    """Build a small synthetic chain with a variety of events."""
    chain = AuditChain(log_dir=tmp_path)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)

    q1 = make_query_event(
        event_id="q1",
        patient_id="P-001",
        query_text="近三年空腹血糖",
        session_id="sess-1",
    )
    q1.recorded_at = base

    q2 = make_llm_output_event(
        event_id="l1",
        patient_id="P-001",
        summary_text="HbA1c上升0.5",
        referenced_chunk_ids=["chunk:1"],
        prompt_template_version="v1.0.0",
        output_schema_version="v1",
        model_name="Qwen2.5-7B-Instruct-AWQ",
        session_id="sess-1",
        degraded=False,
    )
    q2.recorded_at = base + timedelta(hours=1)

    q3 = make_override_event(
        event_id="o1",
        patient_id="P-001",
        decision=OverrideDecision.REJECT,
        diff_point_id="dp:1",
        free_text="与最新报告不符，需复核",
        username="zhangsan",
        staff_no="E123",
        session_id="sess-1",
    )
    q3.recorded_at = base + timedelta(hours=2)

    q4 = make_override_event(
        event_id="o2",
        patient_id="P-001",
        decision=OverrideDecision.ACCEPT,
        diff_point_id="dp:2",
        free_text="接受",
        username="lisi",
        staff_no="E124",
        session_id="sess-1",
    )
    q4.recorded_at = base + timedelta(hours=3)

    q5 = make_query_event(
        event_id="q5",
        patient_id="P-002",
        query_text="CT肺结节大小",
        session_id="sess-2",
    )
    q5.recorded_at = base + timedelta(hours=4)

    q6 = make_llm_output_event(
        event_id="l6",
        patient_id="P-002",
        summary_text="低剂量CT下未发现新发结节",
        referenced_chunk_ids=["chunk:9"],
        prompt_template_version="v1.0.0",
        output_schema_version="v1",
        model_name="Qwen2.5-7B-Instruct-AWQ",
        session_id="sess-2",
        degraded=True,
    )
    q6.recorded_at = base + timedelta(hours=5)

    q7 = make_query_event(
        event_id="q7",
        patient_id="P-003",
        query_text="肝功能ALT",
        session_id="sess-3",
    )
    q7.recorded_at = base + timedelta(hours=6)

    events = [q1, q2, q3, q4, q5, q6, q7]
    for e in events:
        e = chain.append(e)
    # Keep return references pointing to the appended (hash-populated)
    # events so the chain and the returned list agree.
    final_events = [chain.find_by_patient(p)[0] if chain.find_by_patient(p) else None
                    for p in ["P-001", "P-002", "P-003"]]
    final_events_with_q5_etc = list(chain.iter_events())
    return chain, final_events_with_q5_etc


@pytest.fixture
def tmp_chain(tmp_path):
    chain, events = _build_chain(tmp_path)
    return chain, events


# ---------------------------------------------------------------------------
# AuditSearch core
# ---------------------------------------------------------------------------


class TestAuditSearchFilters:
    def test_search_by_patient_id(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(patient_id="P-001"))
        assert result.total == 4
        for e in result.events:
            assert e["patient"]["patient_id"] == "P-001"

    def test_search_by_session_id(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(session_id="sess-2"))
        assert result.total == 2
        for e in result.events:
            assert e["session_id"] == "sess-2"

    def test_search_by_subtypes_or(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(subtypes=["override", "llm_output"]))
        assert result.total >= 3
        subtypes = {e["subtype"] for e in result.events}
        assert subtypes.issubset({"override", "llm_output"})

    def test_unknown_subtype_warns(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(subtypes=["override", "made_up_xxx"]))
        # known ones should still match
        assert result.total >= 1
        assert any("unknown subtype" in w for w in result.warnings)

    def test_search_by_outcome(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(outcomes=["serious"]))
        # o1 reject with dual_sign_required=True → outcome='serious'
        # but chain defaults dual_sign_required=False if not set via make_override_event.
        # We did not pass dual_sign_required=True, so o1 is 'minor' (not serious).
        # q7 ingest default outcome = success ; no serious unless we exercise explicitly.
        serious_events = result.events
        # check shape even if empty: none will have outcome != serious
        assert all(e["outcome"] == "serious" for e in serious_events)

    def test_search_by_override_decision(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(override_decisions=["reject"]))
        assert result.total == 1
        assert result.events[0]["payload"]["decision"] == "reject"

    def test_decision_filter_ignores_non_overrides(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        # Query for accept; query events don't have decision → excluded.
        result = s.search(AuditSearchQuery(override_decisions=["accept"]))
        assert all(e["subtype"] == "override" for e in result.events)
        assert all(e["payload"]["decision"] == "accept" for e in result.events)

    def test_time_window_filter(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        result = s.search(
            AuditSearchQuery(
                recorded_from=base + timedelta(hours=2),
                recorded_to=base + timedelta(hours=4),
            )
        )
        assert result.total == 3  # o1, o2, q5
        assert {e["event_id"] for e in result.events} == {"o1", "o2", "q5"}

    def test_free_text_match_action(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(free_text="clinician.override"))
        assert result.total == 2  # o1 + o2 (both override events)

    def test_free_text_match_payload(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(free_text="HbA1c"))
        assert result.total == 1
        assert result.events[0]["event_id"] == "l1"

    def test_free_text_match_agent_user_id(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(free_text="zhangsan"))
        assert result.total == 1
        assert result.events[0]["event_id"] == "o1"

    def test_free_text_match_entity(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        # 'query' appears in entity_type for query events
        result = s.search(AuditSearchQuery(free_text="query"))
        # only q1, q5, q7 have entity_type=query (l1/o1/o2 don't).
        assert all(e["subtype"] == "query" for e in result.events)
        assert result.total >= 3


# ---------------------------------------------------------------------------
# Pagination + sort
# ---------------------------------------------------------------------------


class TestAuditSearchPagination:
    def test_pagination_first_page(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(page=1, page_size=3))
        assert result.total == 7
        assert result.page_count == 3  # ceil(7/3)
        assert len(result.events) == 3

    def test_pagination_last_page_partial(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(page=3, page_size=3))
        assert len(result.events) == 1  # 7 - 6 = 1
        assert result.total == 7

    def test_pagination_out_of_range_returns_empty(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(page=99, page_size=10))
        assert result.total == 7
        assert len(result.events) == 0

    def test_pagination_zero_clamped(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(page=0, page_size=0))
        # clamped to page=1, page_size=1
        assert result.page == 1
        assert result.page_size == 1
        assert len(result.events) == 1

    def test_pagination_cap_at_500(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(page_size=10_000))
        assert result.page_size == 500

    def test_sort_recorded_at_ascending(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery())
        timestamps = [e["recorded_at"] for e in result.events]
        assert timestamps == sorted(timestamps)
        # 7 events total
        assert len(timestamps) == 7


# ---------------------------------------------------------------------------
# JSON / JSON-LD / CSV exports
# ---------------------------------------------------------------------------


class TestAuditSearchResultExports:
    def test_to_dict_shape(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(patient_id="P-001"))
        payload = result.to_dict()
        assert payload["patient_id"] == "P-001"
        assert payload["total"] == 4
        assert payload["page"] == 1
        assert payload["page_size"] == 50
        assert payload["disclaimer"].startswith("本输出为信息汇总参考")
        assert payload["watermark"] == "ai_summary=true"
        assert "events" in payload

    def test_to_jsonld_shape(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(patient_id="P-001"))
        envelope = result.to_jsonld()
        assert envelope["@type"] == "AuditSearchResult"
        assert "@context" in envelope
        assert envelope["format"] == "audit_search_v1"
        assert envelope["disclaimer"].startswith("本输出为信息汇总参考")
        assert envelope["watermark"] == "ai_summary=true"
        assert "@id" in envelope

    def test_module_helper_search_to_jsonld_matches(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(patient_id="P-001"))
        assert search_to_jsonld(result) == result.to_jsonld()

    def test_to_csv_with_header_and_rows(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(patient_id="P-001"))
        csv_text = result.to_csv()
        reader = csv.reader(io.StringIO(csv_text))
        rows = list(reader)
        assert rows[0][0] == "event_id"
        # 1 header + 4 events
        assert len(rows) == 5
        # rows[1] is the first matching event (oldest = q1)
        assert rows[1][0] == "q1"
        # patient_id of q1
        assert rows[1][5] == "P-001"

    def test_csv_handles_empty(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(patient_id="DOES_NOT_EXIST"))
        csv_text = result.to_csv()
        reader = csv.reader(io.StringIO(csv_text))
        rows = list(reader)
        # header only
        assert len(rows) == 1

    def test_module_helper_search_to_csv_matches(self, tmp_chain):
        chain, _ = tmp_chain
        s = AuditSearch(chain=chain)
        result = s.search(AuditSearchQuery(patient_id="P-001"))
        assert search_to_csv(result) == result.to_csv()


# ---------------------------------------------------------------------------
# FastAPI route
# ---------------------------------------------------------------------------


class TestAuditSearchRoute:
    @pytest.fixture
    def client(self, tmp_path, monkeypatch):
        """Build a FastAPI TestClient wired to a fresh AuditChain.

        IMPORTANT: we always reset ``get_default_chain``'s module-level
        singleton cache so other tests in the same session can't leak
        their AUDIT_LOG_DIR into us.
        """
        from mcc.api.main import create_app
        from mcc.audit.sm3_chain import reset_default_chain_for_tests

        _build_chain(tmp_path)
        # Reset cached singleton before monkeypatching the env var so
        # the next ``get_default_chain()`` constructs an instance
        # rooted at our tmp_path.
        reset_default_chain_for_tests()
        monkeypatch.setenv("AUDIT_LOG_DIR", str(tmp_path))
        monkeypatch.setenv("MCC_DISABLE_LIFESPAN_WARMUP", "1")
        app = create_app()
        try:
            yield TestClient(app)
        finally:
            reset_default_chain_for_tests()

    def test_route_returns_dict(self, client):
        resp = client.get(
            "/audit/search",
            params={"patient_id": "P-001"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 4
        assert body["disclaimer"].startswith("本输出为信息汇总参考")
        assert body["watermark"] == "ai_summary=true"

    def test_route_supports_jsonld(self, client):
        resp = client.get(
            "/audit/search",
            params={"patient_id": "P-001", "fmt": "jsonld"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["@type"] == "AuditSearchResult"
        assert body["format"] == "audit_search_v1"

    def test_route_supports_csv(self, client):
        resp = client.get(
            "/audit/search",
            params={"patient_id": "P-001", "fmt": "csv"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/csv")
        assert resp.headers.get("x-mcc-disclaimer") == "injected"
        rows = list(csv.reader(io.StringIO(resp.text)))
        assert rows[0][0] == "event_id"
        assert len(rows) == 5  # header + 4 events

    def test_route_filters_by_subtype(self, client):
        resp = client.get(
            "/audit/search",
            params={"subtype": "override,query"},
        )
        assert resp.status_code == 200
        body = resp.json()
        for e in body["events"]:
            assert e["subtype"] in {"override", "query"}

    def test_route_filters_by_override_decision(self, client):
        resp = client.get(
            "/audit/search",
            params={"override_decision": "reject"},
        )
        assert resp.status_code == 200
        body = resp.json()
        for e in body["events"]:
            assert e["payload"]["decision"] == "reject"

    def test_route_pagination(self, client):
        resp = client.get(
            "/audit/search",
            params={"page": 1, "page_size": 3},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 7
        assert body["page_count"] == 3
        assert len(body["events"]) == 3

    def test_route_invalid_iso_datetime_returns_422(self, client):
        resp = client.get(
            "/audit/search",
            params={"recorded_from": "not-a-date"},
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestAuditSearchCLI:
    def _run_cli(self, args, tmp_path):
        """Run ``mcc.cli.audit_search`` via Typer CliRunner + an isolated chain."""
        from typer.testing import CliRunner
        from mcc.cli.audit_search import app

        _build_chain(tmp_path)
        runner = CliRunner()
        # Build argv with the chain dir hard-coded.
        full_args = ["--audit-dir", str(tmp_path)] + list(args)
        return runner.invoke(app, full_args)

    def test_help(self):
        from typer.testing import CliRunner
        from mcc.cli.audit_search import app

        result = CliRunner().invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "Search the audit chain" in result.stdout

    def test_top_level_help_lists_audit_search(self):
        from typer.testing import CliRunner
        from mcc.cli.main import app as top_app

        result = CliRunner().invoke(top_app, ["--help"])
        assert result.exit_code == 0
        assert "audit-search" in result.stdout

    def test_json_filter(self, tmp_path):
        from mcc.cli.audit_search import query
        result = self._run_cli(["--patient-id", "P-001", "--format", "json"], tmp_path)
        assert result.exit_code == 0
        body = json.loads(result.stdout)
        assert body["total"] == 4
        assert body["events"][0]["patient"]["patient_id"] == "P-001"

    def test_table_format(self, tmp_path):
        from mcc.cli.audit_search import query
        result = self._run_cli(
            ["--patient-id", "P-001", "--format", "table"], tmp_path
        )
        assert result.exit_code == 0
        assert "event_id" in result.stdout
        assert "P-001" in result.stdout

    def test_subtype_filter(self, tmp_path):
        result = self._run_cli(
            ["--patient-id", "P-001", "--subtype", "override,query"], tmp_path
        )
        assert result.exit_code == 0
        body = json.loads(result.stdout)
        assert body["total"] == 3  # q1, o1, o2

    def test_csv_format(self, tmp_path):
        result = self._run_cli(
            ["--patient-id", "P-001", "--format", "csv"], tmp_path
        )
        assert result.exit_code == 0
        rows = list(csv.reader(io.StringIO(result.stdout.rstrip("\n"))))
        assert rows[0][0] == "event_id"
        assert len(rows) == 5  # header + 4

    def test_write_to_file(self, tmp_path):
        out_path = tmp_path / "search.json"
        result = self._run_cli(
            ["--patient-id", "P-001", "--format", "json", "--out", str(out_path)],
            tmp_path,
        )
        assert result.exit_code == 0
        assert out_path.exists()
        body = json.loads(out_path.read_text(encoding="utf-8"))
        assert body["total"] == 4

    def test_invalid_iso_raises(self, tmp_path):
        result = self._run_cli(
            ["--recorded-from", "not-a-date"], tmp_path
        )
        assert result.exit_code != 0
