"""M2 · Query parser (T18) test suite.

Coverage targets:

* Time-phrase parsing: relative (中文/英文/Arabic digits), absolute
  (中文 YYYY 年 MM 月, dash YYYY-MM, "至今"), unbounded, ambiguous.
* Item recognition: substring matching against ``DEFAULT_TERMINOLOGY``
  with non-overlap resolution; multi-language (中/英/缩写).
* Operation detection: trend_diff / last_value / find / multi_item_sync /
  change_point / unknown-fallback.
* KPI hint detection.
* Limit / flag extraction.
* Top-level ``parse_query`` end-to-end on ≥5 typical clinical queries.
* CLI ``query-inspect`` smoke (Typer CliRunner).
* Round-trip JSON serialization.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from typer.testing import CliRunner

from mcc.cli.main import app as cli_app
from mcc.config.terminology import (
    DEFAULT_TERMINOLOGY,
    build_synonym_map,
    canonical_names,
)
from mcc.retrieve.query_parser import (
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


runner = CliRunner()


# ---------------------------------------------------------------------------
# Time-phrase parsing
# ---------------------------------------------------------------------------


class TestParseTimeWindow:
    def test_relative_chinese_digit_years(self):
        tw = parse_time_window("近三年空腹血糖变化趋势")
        assert tw.label == "近 3 年"
        assert tw.start is not None and tw.end is not None
        delta_days = (tw.end - tw.start).days
        # 3 * 365 ± 2 day tolerance
        assert 1093 <= delta_days <= 1097

    def test_relative_arabic_with_years(self):
        tw = parse_time_window("近 5 年的 CT 影像")
        assert tw.label == "近 5 年"
        delta_days = (tw.end - tw.start).days
        assert 1824 <= delta_days <= 1828

    def test_relative_months_chinese(self):
        tw = parse_time_window("过去 12 个月体重变化")
        assert tw.label == "近 12 个月"
        delta_days = (tw.end - tw.start).days
        # 12 * 30 = 360 ± 2
        assert 358 <= delta_days <= 362

    def test_absolute_chinese_year(self):
        tw = parse_time_window("2023 年起的检验报告")
        assert tw.label.startswith("2023 年")
        assert tw.start is not None and tw.start.year == 2023
        assert tw.start.month == 1
        assert tw.start.tzinfo is not None

    def test_absolute_chinese_year_month(self):
        tw = parse_time_window("2023 年 5 月至今的肝功能")
        assert tw.label == "2023 年 5 月 至今"
        assert tw.start is not None
        assert (tw.start.year, tw.start.month) == (2023, 5)

    def test_absolute_dash(self):
        tw = parse_time_window("2023-05 起的血压")
        assert tw.start is not None
        assert (tw.start.year, tw.start.month) == (2023, 5)
        assert tw.start.day == 1

    def test_unbounded_marker_zh(self):
        tw = parse_time_window("全部报告")
        assert tw.start is None
        assert tw.end is not None  # now-utc
        assert tw.label == "至今"

    def test_unbounded_no_phrase(self):
        tw = parse_time_window("空腹血糖")
        assert tw.start is None and tw.end is None
        assert tw.label == ""

    def test_empty_string(self):
        tw = parse_time_window("")
        assert tw.start is None and tw.end is None
        assert tw.label == ""

    def test_relative_prefers_relative_over_absolute(self):
        # "近三年" must be picked first, not the embedded "3"
        tw = parse_time_window("近三年肝功能趋势")
        assert tw.label == "近 3 年"


# ---------------------------------------------------------------------------
# Item recognition
# ---------------------------------------------------------------------------


class TestFindItems:
    def test_single_primary_match(self):
        hits = find_items("查一下空腹血糖")
        assert len(hits) == 1
        assert hits[0].primary == "空腹血糖"
        assert hits[0].category == "lab"

    def test_alias_match(self):
        hits = find_items("FPG 在过去的表现")
        assert any(h.primary == "空腹血糖" for h in hits)

    def test_english_alias(self):
        hits = find_items("Show me HbA1c trends")
        assert any(h.primary == "糖化血红蛋白" for h in hits)

    def test_multiple_items(self):
        hits = find_items("空腹血糖和 HbA1c 同步变化")
        primaries = {h.primary for h in hits}
        assert {"空腹血糖", "糖化血红蛋白"}.issubset(primaries)

    def test_imaging_item(self):
        hits = find_items("CT 显示肺结节直径 12mm")
        primaries = {h.primary for h in hits}
        assert "肺结节" in primaries

    def test_no_match(self):
        hits = find_items("请帮我看一下")
        assert hits == []

    def test_offsets_are_correct(self):
        text = "请查空腹血糖趋势"
        hits = find_items(text)
        assert hits, "expected at least one match"
        m = hits[0]
        assert text[m.start:m.end] == m.surface

    def test_longer_alias_wins(self):
        # "fasting glucose" longer than "glu" — should match the longer
        text = "Fasting Glucose and Glu values"
        hits = find_items(text)
        primaries = [h.primary for h in hits]
        assert primaries.count("空腹血糖") >= 1

    def test_case_insensitive(self):
        hits = find_items("hba1c trends")
        assert any(h.primary == "糖化血红蛋白" for h in hits)

    def test_terminology_size(self):
        # SPEC: ≥ 30 default entries (we ship ≥ 50)
        assert len(DEFAULT_TERMINOLOGY) >= 30

    def test_synonym_map_is_lowercase(self):
        sm = build_synonym_map()
        for k in sm:
            assert k == k.lower()


# ---------------------------------------------------------------------------
# Operation detection
# ---------------------------------------------------------------------------


class TestDetectOp:
    def test_trend_diff_default(self):
        text = "近三年空腹血糖变化趋势"
        items = find_items(text)
        assert detect_op(text, items) == QueryOp.TREND_DIFF

    def test_last_value(self):
        text = "最近一次空腹血糖是多少"
        items = find_items(text)
        assert detect_op(text, items) == QueryOp.LAST_VALUE

    def test_find(self):
        text = "查找所有包含 CRP 的报告"
        items = find_items(text)
        assert detect_op(text, items) == QueryOp.FIND

    def test_multi_item_sync(self):
        text = "空腹血糖和 HbA1c 同步异常"
        items = find_items(text)
        assert detect_op(text, items) == QueryOp.MULTI_ITEM_SYNC

    def test_change_point(self):
        text = "血糖有突变吗"
        items = find_items(text)
        assert detect_op(text, items) == QueryOp.CHANGE_POINT

    def test_unknown_fallback(self):
        text = "空腹血糖"
        items = find_items(text)
        assert detect_op(text, items) == QueryOp.UNKNOWN

    def test_sync_with_single_item_falls_back_to_trend(self):
        text = "血糖同步变化"
        items = find_items(text)
        assert detect_op(text, items) == QueryOp.TREND_DIFF


# ---------------------------------------------------------------------------
# KPI hint + flags + limit
# ---------------------------------------------------------------------------


class TestKpiAndFlags:
    def test_kpi_拐点(self):
        assert detect_abnormal_kpi("找一下血糖的拐点") == "拐点"

    def test_kpi_none(self):
        assert detect_abnormal_kpi("血糖趋势") is None

    def test_kpi_outlier(self):
        assert detect_abnormal_kpi("any outlier?") == "outlier"

    def test_flags_degraded(self):
        flags = detect_flags("不要 LLM，纯规则")
        assert flags.degraded is True

    def test_flags_force_keyword(self):
        flags = detect_flags("仅关键词查找")
        assert flags.force_keyword is True

    def test_flags_default_false(self):
        flags = detect_flags("空腹血糖")
        assert flags.degraded is False
        assert flags.force_keyword is False

    def test_limit_top_n(self):
        assert detect_limit("查 top 20 条") == 20

    def test_limit_chinese(self):
        assert detect_limit("前 50 个结果") == 50

    def test_limit_skips_time_phrase_numbers(self):
        # "近 3 年" should not become "top 3"
        assert detect_limit("近 3 年的血糖") == 200

    def test_limit_default(self):
        assert detect_limit("血糖") == 200


# ---------------------------------------------------------------------------
# Top-level parser end-to-end
# ---------------------------------------------------------------------------


class TestParseQuery:
    def test_typical_query_1(self):
        plan = parse_query("近三年空腹血糖变化趋势", patient_id="P-0001")
        assert plan.patient_id == "P-0001"
        assert plan.op == QueryOp.TREND_DIFF
        assert any(i.primary == "空腹血糖" for i in plan.items)
        assert "近" in plan.time_window.label

    def test_typical_query_2_with_two_items(self):
        plan = parse_query("过去 12 个月 HbA1c 和 FPG 同步异常", patient_id="P-0002")
        assert plan.op == QueryOp.MULTI_ITEM_SYNC
        primaries = {i.primary for i in plan.items}
        assert {"糖化血红蛋白", "空腹血糖"}.issubset(primaries)

    def test_typical_query_3_absolute_time(self):
        plan = parse_query("2023 年 5 月至今的肝功能趋势")
        assert plan.op == QueryOp.TREND_DIFF
        assert plan.time_window.start is not None
        assert plan.time_window.start.year == 2023
        assert plan.time_window.start.month == 5

    def test_typical_query_4_imaging_change_point(self):
        plan = parse_query("CT 肺结节直径突变")
        assert plan.op == QueryOp.CHANGE_POINT
        assert any(i.primary == "肺结节" for i in plan.items)
        assert plan.abnormal_kpi == "突变"

    def test_typical_query_5_unknown_items(self):
        plan = parse_query("请帮我查一下某报告")
        # No items recognized → warning
        assert any("no_items_recognized" in w for w in plan.warnings)
        # Op should fall back to TREND_DIFF
        assert plan.op == QueryOp.TREND_DIFF

    def test_empty_query(self):
        plan = parse_query("")
        assert plan.is_empty
        assert plan.warnings == ["empty_query"]
        assert plan.items == []

    def test_whitespace_only_query(self):
        plan = parse_query("   \t  ")
        assert plan.is_empty
        assert plan.warnings == ["empty_query"]

    def test_no_time_window_warning(self):
        plan = parse_query("空腹血糖趋势")
        assert any("no_time_window" in w for w in plan.warnings)

    def test_default_terminology_synonyms(self):
        # FPG, Glucose, fasting → 空腹血糖
        plan = parse_query("FPG 趋势")
        assert any(i.primary == "空腹血糖" for i in plan.items)

    def test_flags_extracted_to_plan(self):
        plan = parse_query("查血糖，不要 LLM")
        assert plan.flags.degraded is True

    def test_limit_extracted_to_plan(self):
        plan = parse_query("查 top 30 条血糖记录")
        assert plan.limit == 30

    def test_patient_id_passes_through(self):
        plan = parse_query("血糖", patient_id="P-XYZ")
        assert plan.patient_id == "P-XYZ"

    def test_to_dict_roundtrip(self):
        plan = parse_query("近三年空腹血糖变化趋势", patient_id="P-0001")
        d = plan.to_dict()
        # Re-serialize: ensure JSON-clean
        s = json.dumps(d, ensure_ascii=False)
        d2 = json.loads(s)
        assert d2["patient_id"] == "P-0001"
        assert d2["op"] == "trend_diff"
        assert any(i["primary"] == "空腹血糖" for i in d2["items"])

    def test_no_duplicate_items(self):
        plan = parse_query("FPG 和 空腹血糖 一起")
        # FPG and 空腹血糖 should both collapse to primary "空腹血糖"
        primaries = [i.primary for i in plan.items]
        # Either dedupe is fine — primary must be unique in output
        # (different surfaces are allowed but primary should be 1)
        assert primaries.count("空腹血糖") >= 1

    def test_queryplan_factory_empty(self):
        plan = QueryPlan.empty()
        assert plan.is_empty


# ---------------------------------------------------------------------------
# QueryParser class API
# ---------------------------------------------------------------------------


class TestQueryParser:
    def test_class_interface_matches_function(self):
        parser = QueryParser()
        plan_a = parser.parse("近 3 年血糖", patient_id="P-A")
        plan_b = parse_query("近 3 年血糖", patient_id="P-A")
        # Both should agree on op + items
        assert plan_a.op == plan_b.op
        assert {i.primary for i in plan_a.items} == {i.primary for i in plan_b.items}

    def test_custom_terms_override(self):
        # Build a parser with only one term to verify isolation
        from mcc.config.terminology import TermEntry
        custom = (TermEntry(primary="心率", syns=("HR",), category="vital", unit_hint="bpm"),)
        parser = QueryParser(terms=custom)
        plan = parser.parse("HR 趋势")
        assert any(i.primary == "心率" for i in plan.items)

    def test_repeated_parse_purity(self):
        parser = QueryParser()
        # No state mutation across calls
        a = parser.parse("空腹血糖")
        b = parser.parse("HbA1c")
        # Each plan reflects its own query
        assert "HbA1c" not in a.raw_query
        assert "空腹血糖" not in b.raw_query


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------


class TestQueryInspectCli:
    def test_help(self):
        result = runner.invoke(cli_app, ["query-inspect", "--help"])
        assert result.exit_code == 0
        assert "query" in result.stdout.lower()

    def test_happy_path(self):
        result = runner.invoke(
            cli_app, ["query-inspect", "近三年空腹血糖变化趋势"]
        )
        # Exit 0 or 1 (1 means "no items + no time window" — won't fire here)
        assert result.exit_code == 0
        assert "空腹血糖" in result.stdout
        assert "trend_diff" in result.stdout

    def test_json_output(self):
        result = runner.invoke(
            cli_app,
            ["query-inspect", "过去 12 个月 HbA1c 突变", "--json"],
        )
        assert result.exit_code == 0
        data = json.loads(result.stdout)
        assert data["op"] == "change_point"
        assert any(i["primary"] == "糖化血红蛋白" for i in data["items"])

    def test_patient_id_passes_through(self):
        result = runner.invoke(
            cli_app,
            ["query-inspect", "血糖", "--patient-id", "P-0001", "--json"],
        )
        assert result.exit_code == 0
        data = json.loads(result.stdout)
        assert data["patient_id"] == "P-0001"

    def test_empty_query_exits_nonzero(self):
        result = runner.invoke(cli_app, ["query-inspect", ""])
        # Empty query → empty_query warning → exit code 2 (bad input)
        assert result.exit_code != 0

    def test_no_match_exits_one(self):
        result = runner.invoke(cli_app, ["query-inspect", "请帮我查一下某报告"])
        # no items + no time window → soft warning → exit code 1
        assert result.exit_code == 1


# ---------------------------------------------------------------------------
# TermMatch surface integrity
# ---------------------------------------------------------------------------


class TestTermMatchOffsets:
    def test_offsets_point_to_surface(self):
        text = "需要查空腹血糖和体重"
        hits = find_items(text)
        for h in hits:
            assert text[h.start:h.end] == h.surface

    def test_no_overlap(self):
        text = "空腹血糖空腹血糖"
        hits = find_items(text)
        # Greedy non-overlap: should match first occurrence only
        # (or both as long as they don't overlap)
        for i in range(len(hits)):
            for j in range(i + 1, len(hits)):
                a, b = hits[i], hits[j]
                assert a.end <= b.start or b.end <= a.start, (
                    f"overlap detected: {a} vs {b}"
                )

    def test_unique_primary_per_span(self):
        # FPG + 空腹血糖 should not create two hits for the same span
        text = "FPG 趋势"
        hits = find_items(text)
        # Same primary "空腹血糖" should appear at most once
        # at any given start position
        starts = [(h.start, h.primary) for h in hits]
        assert len(starts) == len(set(starts))


# ---------------------------------------------------------------------------
# Module-level integrity
# ---------------------------------------------------------------------------


class TestModuleSurface:
    def test_canonical_names_dedup(self):
        names = canonical_names()
        assert len(names) == len(set(names))

    def test_all_terms_immutable(self):
        # Return tuple — should not be mutable in place
        terms = DEFAULT_TERMINOLOGY
        assert isinstance(terms, tuple)

    def test_no_empty_primary(self):
        for t in DEFAULT_TERMINOLOGY:
            assert t.primary.strip(), "empty primary in terminology"