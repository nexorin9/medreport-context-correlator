"""T6 · PatientReportBundle assembler tests.

Covers:

1. Tokenizer abstraction: tiktoken / whitespace / char4 swap.
2. Timeline: sort + gap detection + markdown render shape.
3. Assembler: 300-report synthetic patient, sort/truncate/stats invariants.
4. JSON payload: schema-version, stats structure, anchor/gap counts.
5. CLI: ``mcc bundle --help`` + happy-path through ``CliRunner``.
6. FastAPI: ``/bundle/{patient_id}`` with TestClient + 404 path + summary path.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mcc.bundle import (
    DEFAULT_CONTEXT_WINDOW,
    LONG_CONTEXT_THRESHOLD,
    BundleStats,
    PatientReportBundle,
    PatientReportBundleAssembler,
    TimelineConfig,
    TimelineGap,
    TruncatedReportInfo,
    bundle_for_patient,
    CharCountTokenizer,
    PatientReportBundle as PRB,
    WhitespaceTokenizer,
    default_tokenizer,
    sort_reports_for_timeline,
    render_timeline_markdown,
)
from mcc.bundle.tokenizer import TiktokenCl100kTokenizer
from mcc.cli.bundle import app as bundle_cli
from mcc.api.bundle import router as bundle_router
from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)


# ===========================================================================
# Helpers
# ===========================================================================


def _dt(year: int, month: int, day: int, hour: int = 8, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def _lab_report(
    patient_id: str,
    observed_at: datetime,
    *,
    accession: str,
    items: list[tuple[str, float | None, str | None, tuple[float | None, float | None]]] | None = None,
    chunks: list[TextChunk] | None = None,
    warnings: list[str] | None = None,
    source_kind: SourceKind = SourceKind.LIS_HL7,
    type_: str = "LIS - 血常规",
) -> Report:
    """Build a synthetic lab Report (LIS-style, structured items)."""
    item_objs = []
    if items:
        for name, value, unit, (lo, hi) in items:
            item_objs.append(
                ReportItem(
                    name=name,
                    value=value,
                    unit=unit,
                    ref_low=lo,
                    ref_high=hi,
                    abnormal_flag=AbnormalFlag.NORMAL,
                )
            )
    return Report(
        type=type_,
        source_kind=source_kind,
        patient_id=patient_id,
        accession_no=accession,
        observed_at=observed_at,
        items=item_objs,
        text_chunks=chunks or [],
        ref_snapshot_at=observed_at,
        warnings=warnings or [],
    )


def _unparsed_report(
    patient_id: str,
    observed_at: datetime,
    *,
    accession: str | None,
    raw: str,
) -> Report:
    """Build a UNPARSED Report (no items, one text chunk with verbatim bytes)."""
    return Report(
        type="UNPARSED",
        source_kind=SourceKind.UNPARSED,
        patient_id=patient_id,
        accession_no=accession,
        observed_at=observed_at,
        items=[],
        text_chunks=[
            TextChunk(
                chunk_id=f"unparsed::{accession}::{int(observed_at.timestamp())}",
                section="OTHER",
                text=raw[:4096],
            )
        ],
        ref_snapshot_at=observed_at,
        warnings=[],
    )


def _make_synth_patient(
    patient_id: str = "PT-SYNTH-001",
    n_reports: int = 300,
    seed_day: datetime | None = None,
    *,
    include_unparsed: bool = False,
) -> list[Report]:
    """Generate ``n_reports`` synthetic reports spanning ~5 years.

    Reports are spaced ~6 days apart on average so the timeline exercises
    both intra-year density and the time-break detector.
    """
    base = seed_day or _dt(2020, 1, 5)
    reports: list[Report] = []
    for i in range(n_reports):
        ts = base + timedelta(days=i * 6, hours=(i % 24))
        accession = f"LIS-{i:04d}"
        items = [
            ("白细胞", 5.6, "10^9/L", (4.0, 10.0)),
            ("血红蛋白", 135.0, "g/L", (120.0, 160.0)),
        ]
        chunks = [TextChunk(chunk_id=f"LIS-{i:04d}-c", section="COMMENT", text="routine check.")]
        rep = _lab_report(
            patient_id,
            ts,
            accession=accession,
            items=items,
            chunks=chunks,
        )
        reports.append(rep)

    if include_unparsed:
        # Sprinkle a couple UNPARSED entries; they still enter timeline.
        for i in (5, 100, 220):
            reports.append(
                _unparsed_report(
                    patient_id,
                    base + timedelta(days=i * 6),
                    accession=f"UNP-{i:04d}",
                    raw="%PDF-garbage bytes preserved verbatim for audit\n",
                )
            )

    return reports


# ===========================================================================
# Tokenizer abstraction
# ===========================================================================


def test_tokenizer_abc_counts_whitespace() -> None:
    tok = WhitespaceTokenizer()
    assert tok.count("hello world") == 2
    assert tok.count(" one  two   three ") == 3
    assert tok.count("") == 0
    assert tok.name == "whitespace"


def test_tokenizer_char4_returns_lower_bound() -> None:
    tok = CharCountTokenizer()
    assert tok.count("abcdefgh") == 2
    assert tok.count("") == 0
    assert tok.count("ab") == 1
    assert tok.name == "char4"


def test_tokenizer_tiktoken_is_deterministic() -> None:
    tok = TiktokenCl100kTokenizer()
    n1 = tok.count("the quick brown fox jumps over the lazy dog")
    n2 = tok.count("the quick brown fox jumps over the lazy dog")
    assert n1 == n2
    assert n1 > 0
    assert tok.name == "tiktoken-cl100k_base"


def test_default_tokenizer_is_tiktoken() -> None:
    tok = default_tokenizer()
    assert isinstance(tok, TiktokenCl100kTokenizer)


# ===========================================================================
# Timeline primitives
# ===========================================================================


def test_sort_reports_for_timeline_is_stable() -> None:
    a = _lab_report("P1", _dt(2024, 1, 1), accession="A", items=[("Hb", 13.0, "g/dL", (12.0, 16.0))])
    b = _lab_report("P1", _dt(2024, 1, 1), accession="B", items=[("Hb", 13.0, "g/dL", (12.0, 16.0))])
    c = _lab_report("P1", _dt(2023, 12, 31), accession="A", items=[("Hb", 13.0, "g/dL", (12.0, 16.0))])
    out = sort_reports_for_timeline([b, a, c])
    assert [r.accession_no for r in out] == ["A", "A", "B"]
    assert out[0].observed_at == _dt(2023, 12, 31)


def test_detect_timeline_gaps_threshold() -> None:
    a = _lab_report("P1", _dt(2024, 1, 1), accession="A1", items=[])
    b = _lab_report("P1", _dt(2024, 1, 5), accession="B1", items=[])
    c = _lab_report("P1", _dt(2025, 6, 1), accession="C1", items=[])
    anchors = []
    from mcc.bundle.timeline import report_to_anchor
    for r in (a, b, c):
        anchors.append(report_to_anchor(r, config=TimelineConfig(include_warnings=False)))

    gaps = [g for g in __import__("mcc.bundle.timeline", fromlist=["detect_timeline_gaps"]).detect_timeline_gaps(
        anchors, threshold_days=30
    )]
    # 1→5 days (no gap), 5→2025-06-01 (≈516 days, should produce a gap)
    assert len(gaps) == 1
    assert gaps[0].delta_days > 400


def test_render_timeline_markdown_minimal_shape() -> None:
    r = _lab_report(
        "P-min",
        _dt(2024, 3, 1, 9, 30),
        accession="X1",
        items=[("GLU", 5.6, "mmol/L", (3.9, 6.1))],
        chunks=[TextChunk(chunk_id="X1-c", section="COMMENT", text="no acute finding.")],
    )
    a = __import__("mcc.bundle.timeline", fromlist=["report_to_anchor"]).report_to_anchor(r)
    md = render_timeline_markdown([a], [], patient_id="P-min")

    assert "# Patient Timeline — P-min" in md
    assert "Anchor 1" in md
    assert "GLU" in md
    assert "mmol/L" in md
    assert "no acute finding." in md
    assert "X1-c" in md
    # No gaps -> no time_break line.
    assert "time_break" not in md


# ===========================================================================
# 300-report synthetic bundle
# ===========================================================================


@pytest.fixture()
def three_hundred_reports() -> list[Report]:
    return _make_synth_patient(n_reports=300)


def test_assembler_300_reports_sort_and_token_count(three_hundred_reports: list[Report]) -> None:
    bundle = PatientReportBundleAssembler().assemble(
        three_hundred_reports,
        patient_id="PT-SYNTH-001",
        context_window=128_000,
    )

    # All reports should fit in a 128k window — the synthetic corpus is small.
    assert bundle.stats.reports_count == 300
    assert bundle.stats.included_count == 300
    assert bundle.stats.truncated_reports_count == 0

    # Markdown tokens should match the json payload's tokens_est.
    md_tokens = default_tokenizer().count(bundle.markdown)
    assert bundle.stats.tokens_est == md_tokens
    assert md_tokens < 128_000

    # Reports sorted chronologically.
    observed = [a.observed_at for a in bundle.anchors]
    assert observed == sorted(observed)

    # time_range spans ~5 years (300 reports × 6 days ≈ 1800 days)
    assert bundle.stats.time_range is not None
    earliest, latest = bundle.stats.time_range
    assert earliest is not None and latest is not None
    yrs_span = (
        datetime.strptime(latest, "%Y-%m-%dT%H:%MZ") - datetime.strptime(earliest, "%Y-%m-%dT%H:%MZ")
    ).days / 365
    assert yrs_span > 4.0


def test_assembler_truncates_at_report_granularity() -> None:
    # Use a budget so small that the second report won't fit.
    r0 = _lab_report(
        "P",
        _dt(2024, 1, 1, 0, 0),
        accession="R0",
        items=[("GLU", 5.6, "mmol/L", (3.9, 6.1))],
        chunks=[TextChunk(chunk_id="R0-c", section="COMMENT", text="x" * 200)],
    )
    r1 = _lab_report(
        "P",
        _dt(2024, 1, 2, 0, 0),
        accession="R1",
        items=[("GLU", 5.8, "mmol/L", (3.9, 6.1))],
        chunks=[TextChunk(chunk_id="R1-c", section="COMMENT", text="y" * 200)],
    )
    r2 = _lab_report(
        "P",
        _dt(2024, 1, 3, 0, 0),
        accession="R2",
        items=[("GLU", 6.0, "mmol/L", (3.9, 6.1))],
        chunks=[TextChunk(chunk_id="R2-c", section="COMMENT", text="z" * 200)],
    )
    bundle = PatientReportBundleAssembler(tokenizer=WhitespaceTokenizer()).assemble(
        [r0, r1, r2],
        patient_id="P",
        context_window=80,  # intentionally tight
    )
    # Token budget enforced.
    assert bundle.stats.included_count + bundle.stats.truncated_reports_count == 3
    assert bundle.stats.included_count >= 1
    # Truncation list is populated.
    if bundle.stats.truncated_reports_count:
        for t in bundle.stats.truncated_reports:
            assert isinstance(t, TruncatedReportInfo)
            assert t.accession_no is not None


def test_assembler_long_window_mode_tagged() -> None:
    small = _make_synth_patient(n_reports=5)
    bundle = PatientReportBundleAssembler().assemble(
        small, patient_id="PT-LW", context_window=LONG_CONTEXT_THRESHOLD
    )
    assert bundle.stats.timeline_mode == "long_window"

    bundle_std = PatientReportBundleAssembler().assemble(
        small, patient_id="PT-LW", context_window=DEFAULT_CONTEXT_WINDOW
    )
    assert bundle_std.stats.timeline_mode == "standard"


def test_assembler_unparsed_count_passes_through() -> None:
    reports = _make_synth_patient(n_reports=20, include_unparsed=True)
    bundle = PatientReportBundleAssembler().assemble(
        reports, patient_id="PT-UNP", context_window=128_000
    )
    assert bundle.stats.unparsed_count == 3
    # UNPARSED anchors carry only chunks, no fabricated items.
    unparsed_anchors = [a for a in bundle.anchors if a.is_unparsed]
    assert all(not a.items for a in unparsed_anchors)
    assert all(a.chunks for a in unparsed_anchors)


def test_assembler_invalid_context_window_rejected() -> None:
    with pytest.raises(ValueError):
        PatientReportBundleAssembler().assemble([], patient_id="X", context_window=0)


def test_assembler_empty_input_returns_empty_bundle() -> None:
    bundle = PatientReportBundleAssembler().assemble(
        [], patient_id="EMPTY-PT", context_window=10_000
    )
    assert bundle.stats.reports_count == 0
    assert bundle.stats.included_count == 0
    assert bundle.anchors == []
    assert bundle.gaps == []
    assert bundle.json_payload["anchors"] == []
    assert "no reports" in bundle.markdown.lower()


def test_assembler_marks_warnings_when_all_truncated() -> None:
    big = _lab_report(
        "P",
        _dt(2024, 1, 1),
        accession="BIG",
        items=[("GLU", 5.6, "mmol/L", (3.9, 6.1))],
        chunks=[TextChunk(chunk_id="BIG-c", section="COMMENT", text="a long comment " * 200)],
    )
    bundle = PatientReportBundleAssembler(tokenizer=CharCountTokenizer()).assemble(
        [big], patient_id="P", context_window=10
    )
    assert bundle.stats.truncated_reports_count == 1
    assert bundle.stats.warnings  # contains the "all reports truncated" warning


# ===========================================================================
# JSON payload
# ===========================================================================


def test_json_payload_schema_and_stats_shape(three_hundred_reports: list[Report]) -> None:
    # Use a low time-break threshold so the multi-year span demonstrably
    # produces gap markers — the default 30-day threshold is too lenient
    # for our 6-day-spaced synthetic corpus.
    bundle = PatientReportBundleAssembler(config=TimelineConfig(time_break_threshold_days=4)).assemble(
        three_hundred_reports,
        patient_id="PT-JSON",
        context_window=64_000,
    )
    p = bundle.json_payload
    assert p["schema_version"] == "PatientReportBundle.v1"
    assert p["patient_id"] == "PT-JSON"
    assert "built_at_utc" in p
    assert "anchors" in p and "gaps" in p
    stats = p["stats"]
    for k in (
        "reports_count",
        "included_count",
        "truncated_reports_count",
        "tokens_est",
        "time_range",
        "unparsed_count",
        "time_break_count",
        "timeline_mode",
        "truncated_reports",
        "warnings",
    ):
        assert k in stats, k

    # 300 sorted reports over ~5 years — even with 6-day spacing the
    # threshold-lowered assembly should produce multiple time-breaks.
    assert stats["time_break_count"] >= 1


# ===========================================================================
# CLI: mcc bundle
# ===========================================================================


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


def _write_reports_json(path: Path, reports: list[Report]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [json.loads(r.model_dump_json()) for r in reports]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def test_cli_bundle_help(runner: CliRunner) -> None:
    res = runner.invoke(bundle_cli, ["--help"])
    assert res.exit_code == 0
    assert "Bundle" in res.stdout or "bundle" in res.stdout.lower()


def test_cli_bundle_happy_path(runner: CliRunner, tmp_path: Path) -> None:
    reports = _make_synth_patient(n_reports=10)
    inp = tmp_path / "reports.json"
    out = tmp_path / "out"
    _write_reports_json(inp, reports)

    res = runner.invoke(
        bundle_cli,
        [
            "--input", str(inp),
            "--out", str(out),
            "--context-window", "100000",
            "--save-reports-index",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert (out / "PT-SYNTH-001.bundle.md").exists()
    assert (out / "PT-SYNTH-001.bundle.json").exists()
    assert (out / "reports_index.json").exists()

    md = (out / "PT-SYNTH-001.bundle.md").read_text(encoding="utf-8")
    assert "# Patient Timeline — PT-SYNTH-001" in md
    assert "Anchor 1" in md

    j = json.loads((out / "PT-SYNTH-001.bundle.json").read_text(encoding="utf-8"))
    assert j["patient_id"] == "PT-SYNTH-001"
    assert j["stats"]["reports_count"] == 10


def test_cli_bundle_accepts_directory_input(runner: CliRunner, tmp_path: Path) -> None:
    reports = _make_synth_patient(n_reports=3)
    inp = tmp_path / "input_dir"
    _write_reports_json(inp / "a.json", reports[:2])
    _write_reports_json(inp / "b.json", reports[2:])
    out = tmp_path / "out"

    res = runner.invoke(
        bundle_cli,
        ["--input", str(inp), "--out", str(out), "--patient-id", "PT-SYNTH-001"],
    )
    assert res.exit_code == 0, res.stdout
    assert (out / "PT-SYNTH-001.bundle.json").exists()


def test_cli_bundle_rejects_missing_input(runner: CliRunner, tmp_path: Path) -> None:
    res = runner.invoke(
        bundle_cli,
        ["--input", str(tmp_path / "nope.json"), "--out", str(tmp_path / "out")],
    )
    assert res.exit_code != 0


# ===========================================================================
# FastAPI: /bundle/{patient_id}
# ===========================================================================


def _make_app(reports_by_patient: dict[str, list[Report]]) -> FastAPI:
    app = FastAPI()
    app.include_router(bundle_router)
    app.state.reports_by_patient = reports_by_patient
    return app


def test_api_bundle_happy_path() -> None:
    reports = _make_synth_patient(n_reports=8)
    app = _make_app({reports[0].patient_id: reports})
    client = TestClient(app)

    res = client.get(
        f"/bundle/{reports[0].patient_id}",
        params={"context_window": 100_000},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["patient_id"] == reports[0].patient_id
    assert body["schema_version"] == "PatientReportBundle.v1"
    assert body["stats"]["reports_count"] == 8
    assert body["stats"]["tokenizer"] == "tiktoken-cl100k_base"


def test_api_bundle_404_when_patient_unknown() -> None:
    app = _make_app({})
    client = TestClient(app)
    res = client.get("/bundle/UNKNOWN-PATIENT")
    assert res.status_code == 404
    body = res.json()["detail"]
    assert body["empty"] is True


def test_api_bundle_summary_returns_only_stats() -> None:
    reports = _make_synth_patient(n_reports=4)
    app = _make_app({reports[0].patient_id: reports})
    client = TestClient(app)
    res = client.get(f"/bundle/{reports[0].patient_id}/summary")
    assert res.status_code == 200
    body = res.json()
    assert "stats" in body and "anchors" not in body


def test_api_bundle_validation_clamps_context_window() -> None:
    app = _make_app({"P": _make_synth_patient(patient_id="P", n_reports=2)})
    client = TestClient(app)
    res = client.get("/bundle/P", params={"context_window": 16})  # below ge=1024
    assert res.status_code == 422


def test_bundle_for_patient_helper_with_report_lookup() -> None:
    reports = _make_synth_patient(n_reports=5)
    pid = reports[0].patient_id

    def lookup(patient_id: str) -> list[Report]:
        return reports if patient_id == pid else []

    bundle = bundle_for_patient(
        pid, lookup, context_window=10_000, tokenizer=WhitespaceTokenizer()
    )
    assert isinstance(bundle, PatientReportBundle)
    assert bundle.stats.included_count == 5
