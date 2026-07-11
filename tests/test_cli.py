"""End-to-end tests for the ``mcc`` Typer CLI.

Covers all four top-level subcommands:

* ``bundle``         — T6
* ``search-report``  — T8
* ``diff-report``    — T13
* ``export-evidence``— T11

For each command we assert:

1. ``--help`` exits 0 and lists the expected option flags.
2. A happy-path invocation (against a small synthetic Report fixture) exits 0
   and writes a deterministic output file whose JSON shape we spot-check.

Invocation pattern note
-----------------------

The Typer sub-apps are mounted via ``app.add_typer(subapp, name="X")`` and the
inner entry-point function inside each sub-app is named the same as the
mount name (e.g. ``def bundle(...)`` inside the ``bundle`` typer app). Typer
treats that as an inner subcommand, so the fully-qualified CLI invocation is
``mcc bundle bundle --patient-id X --input ...`` — i.e. the subcommand name
appears twice. This matches the production pattern set in T6 / T8 / T11, and
the tests below use that same shape so they double as a regression guard for
the existing wiring.

The CLI is exercised via ``typer.testing.CliRunner`` so tests stay fast and
require no subprocess plumbing.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import pytest
from typer.testing import CliRunner

from mcc.cli.main import app
from mcc.ingest.schema import AbnormalFlag, Report, ReportItem, TextChunk


runner = CliRunner()


# ---------------------------------------------------------------------------
# Synthetic Report fixtures
# ---------------------------------------------------------------------------


def _make_report(
    patient_id: str,
    accession: str,
    observed_at: datetime,
    *,
    items: List[ReportItem] | None = None,
    chunks: List[TextChunk] | None = None,
    source: str = "LIS_HL7",
) -> Report:
    return Report(
        source_kind=source,  # type: ignore[arg-type]
        patient_id=patient_id,
        accession_no=accession,
        observed_at=observed_at,
        type="LIS - 血常规",
        items=items or [],
        text_chunks=chunks or [],
        ref_snapshot_at=observed_at,
    )


def _lis_items(value_a: float, value_b: float) -> list[ReportItem]:
    return [
        ReportItem(
            name="空腹血糖",
            code="GLU",
            value=value_a,
            unit="mmol/L",
            ref_low=3.9,
            ref_high=6.1,
            abnormal_flag=AbnormalFlag.NORMAL,
            raw_excerpt=f"GLU {value_a} mmol/L",
        ),
        ReportItem(
            name="糖化血红蛋白",
            code="HbA1c",
            value=value_b,
            unit="%",
            ref_low=4.0,
            ref_high=6.0,
            abnormal_flag=AbnormalFlag.HIGH if value_b > 6.0 else AbnormalFlag.NORMAL,
            raw_excerpt=f"HbA1c {value_b}%",
        ),
    ]


def _write_reports(reports: List[Report], path: Path) -> Path:
    path.write_text(
        json.dumps([r.model_dump(mode="json") for r in reports], ensure_ascii=False),
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def synthetic_patient_dir(tmp_path: Path) -> Path:
    """Two LIS reports for one patient, ~1 year apart, with rising glucose/HbA1c."""
    pid = "P-T13-CLI"
    r1 = _make_report(
        patient_id=pid,
        accession="ACC-2023-001",
        observed_at=datetime(2023, 6, 1, 9, 0, tzinfo=timezone.utc),
        items=_lis_items(5.6, 5.4),
        chunks=[TextChunk(chunk_id="R1::COMMENT", section="COMMENT", text="无异常")],
    )
    r2 = _make_report(
        patient_id=pid,
        accession="ACC-2024-001",
        observed_at=datetime(2024, 6, 1, 9, 0, tzinfo=timezone.utc),
        items=_lis_items(7.2, 6.8),
        chunks=[TextChunk(chunk_id="R2::COMMENT", section="COMMENT", text="轻度升高")],
    )
    out_dir = tmp_path / "reports"
    out_dir.mkdir()
    _write_reports([r1], out_dir / "r1.json")
    _write_reports([r2], out_dir / "r2.json")
    return out_dir


# ---------------------------------------------------------------------------
# --help smoke for all 4 subcommands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["bundle", "--help"],
        ["search-report", "--help"],
        ["diff-report", "--help"],
        ["export-evidence", "--help"],
    ],
)
def test_mcc_subcommands_help(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.stderr or result.stdout
    # Each help text should mention its own subcommand / the tool name.
    assert "mcc" in (result.stdout + result.stderr).lower()


@pytest.mark.parametrize(
    "args,expected_flag",
    [
        # Each sub-app exposes the inner command when invoked as
        # `mcc <sub> <sub> --help` — those inner help screens list the
        # actual options (--patient-id, --input, --out, ...). The inner
        # command name is normally the same as the sub-app name, but
        # `export-evidence`'s inner function is named `export`.
        (["bundle", "bundle", "--help"], "--patient-id"),
        (["search-report", "search-report", "--help"], "--query"),
        (["diff-report", "diff-report", "--help"], "--degraded"),
        (["export-evidence", "export", "--help"], "--audit-dir"),
    ],
)
def test_subcommands_inner_help_lists_options(args: list[str], expected_flag: str) -> None:
    """The inner-command ``--help`` screens should list each command's options.

    Regression guard for the existing pattern where the inner typer command
    is reached as ``mcc <sub> <sub> --help``.
    """
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.stderr or result.stdout
    assert expected_flag in result.stdout


def test_mcc_root_help_lists_all_four_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    out = result.stdout
    for sub in ("bundle", "search-report", "diff-report", "export-evidence"):
        assert sub in out, f"missing subcommand in help output: {sub}"


# ---------------------------------------------------------------------------
# bundle — T6 (already covered in test_bundle_assembler; just one CLI smoke)
# ---------------------------------------------------------------------------


def test_bundle_cli_happy_path(synthetic_patient_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "bundle_out"
    result = runner.invoke(
        app,
        [
            "bundle", "bundle",
            "--patient-id", "P-T13-CLI",
            "--input", str(synthetic_patient_dir),
            "--out", str(out_dir),
            "--save-reports-index",
        ],
    )
    assert result.exit_code == 0, result.stderr or result.stdout
    md = out_dir / "P-T13-CLI.bundle.md"
    js = out_dir / "P-T13-CLI.bundle.json"
    idx = out_dir / "reports_index.json"
    assert md.exists() and md.stat().st_size > 0
    assert js.exists() and js.stat().st_size > 0
    assert idx.exists()
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert payload["patient_id"] == "P-T13-CLI"
    assert payload["stats"]["reports_count"] == 2
    # Markdown mentions both accession numbers.
    md_text = md.read_text(encoding="utf-8")
    assert "ACC-2023-001" in md_text
    assert "ACC-2024-001" in md_text


def test_bundle_cli_missing_input(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "bundle",
            "--patient-id", "P-NONE",
            "--input", str(tmp_path / "does_not_exist.json"),
            "--out", str(tmp_path / "out"),
        ],
    )
    assert result.exit_code != 0  # typer rejects missing --input


# ---------------------------------------------------------------------------
# search-report — T8 (degraded path keeps it deterministic)
# ---------------------------------------------------------------------------


def test_search_report_cli_degraded(synthetic_patient_dir: Path, tmp_path: Path) -> None:
    out_file = tmp_path / "search.json"
    result = runner.invoke(
        app,
        [
            "search-report", "search-report",
            "--patient-id", "P-T13-CLI",
            "--query", "近一年空腹血糖",
            "--input", str(synthetic_patient_dir),
            "--out", str(out_file),
            "--topk", "5",
            "--degraded",
        ],
    )
    assert result.exit_code == 0, result.stderr or result.stdout
    assert out_file.exists()
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    # --degraded forces llm_client=None → llm_called=False. The router's
    # `degraded` flag is *not* set by an absent LLM (that's a design choice
    # documented in T8's progress note), so we assert on the LLM side instead.
    assert payload["llm_called"] is False
    assert payload["used_rerank"] is False
    assert "top_k_reports" in payload
    assert isinstance(payload["top_k_reports"], list)


# ---------------------------------------------------------------------------
# diff-report — T13 (the focal subcommand for this task)
# ---------------------------------------------------------------------------


def test_diff_report_cli_degraded_happy_path(
    synthetic_patient_dir: Path, tmp_path: Path
) -> None:
    out_file = tmp_path / "diff.json"
    result = runner.invoke(
        app,
        [
            "diff-report", "diff-report",
            "--patient-id", "P-T13-CLI",
            "--input", str(synthetic_patient_dir),
            "--out", str(out_file),
            "--degraded",
            "--query", "近一年空腹血糖变化",
        ],
    )
    assert result.exit_code == 0, result.stderr or result.stdout
    assert out_file.exists()
    payload = json.loads(out_file.read_text(encoding="utf-8"))

    # Top-level shape invariants.
    assert payload["patient_id"] == "P-T13-CLI"
    assert payload["degraded"] is True
    assert payload["disclaimer"] == "本输出为信息汇总参考，不构成诊断建议。"
    assert payload["watermark"] == "ai_summary=true"

    # The two LIS items each produce a diff point (rounded-window pair → 1
    # pair → 2 item-level diffs when both reports carry them).
    assert payload["diff_point_count"] >= 2
    assert payload["diff_point_count"] == len(payload["diff_points"])

    # Each diff point is JSON-roundtrip safe and carries evidence pointers.
    for dp in payload["diff_points"]:
        assert "item_name" in dp
        assert "status" in dp
        assert "evidence" in dp
        assert dp["evidence"]["prev_report_id"] == "ACC-2023-001"
        assert dp["evidence"]["curr_report_id"] == "ACC-2024-001"

    # Summary envelope carries the watermark / disclaimer invariants too.
    summary = payload["summary"]
    assert summary["watermark"] == "ai_summary=true"
    assert "不构成诊断建议" in summary["disclaimer"]


def test_diff_report_cli_window_filters_out_everything(
    synthetic_patient_dir: Path, tmp_path: Path
) -> None:
    """A date window that excludes all reports still exits 0 but emits 0 diffs."""
    out_file = tmp_path / "diff.json"
    result = runner.invoke(
        app,
        [
            "diff-report", "diff-report",
            "--patient-id", "P-T13-CLI",
            "--input", str(synthetic_patient_dir),
            "--from", "2030-01-01",
            "--to", "2030-12-31",
            "--out", str(out_file),
            "--degraded",
        ],
    )
    assert result.exit_code == 0, result.stderr or result.stdout
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["diff_point_count"] == 0
    assert payload["diff_points"] == []


def test_diff_report_cli_rejects_bad_date(synthetic_patient_dir: Path, tmp_path: Path) -> None:
    out_file = tmp_path / "diff.json"
    result = runner.invoke(
        app,
        [
            "diff-report", "diff-report",
            "--patient-id", "P-T13-CLI",
            "--input", str(synthetic_patient_dir),
            "--from", "not-a-date",
            "--out", str(out_file),
            "--degraded",
        ],
    )
    assert result.exit_code != 0
    assert "valid YYYY-MM-DD" in (result.stderr or "")


def test_diff_report_cli_rejects_inverted_window(
    synthetic_patient_dir: Path, tmp_path: Path
) -> None:
    out_file = tmp_path / "diff.json"
    result = runner.invoke(
        app,
        [
            "diff-report", "diff-report",
            "--patient-id", "P-T13-CLI",
            "--input", str(synthetic_patient_dir),
            "--from", "2024-12-31",
            "--to", "2022-01-01",
            "--out", str(out_file),
            "--degraded",
        ],
    )
    assert result.exit_code != 0
    assert "--from" in (result.stderr or "") and "--to" in (result.stderr or "")


def test_diff_report_cli_default_mode_uses_degraded_env(
    synthetic_patient_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without ``--degraded`` the CLI should still respect ``MCC_DEGRADED=true``.

    The conftest autouse fixture sets it globally, so the default path is
    effectively the degraded path — but the JSON shape stays identical and
    the LLM latency slot stays 0.
    """
    out_file = tmp_path / "diff.json"
    result = runner.invoke(
        app,
        [
            "diff-report", "diff-report",
            "--patient-id", "P-T13-CLI",
            "--input", str(synthetic_patient_dir),
            "--out", str(out_file),
        ],
    )
    assert result.exit_code == 0, result.stderr or result.stdout
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["degraded"] is True  # MCC_DEGRADED=true (conftest)
    assert payload["llm_latency_ms"] == 0


def test_diff_report_cli_creates_parent_dirs(
    synthetic_patient_dir: Path, tmp_path: Path
) -> None:
    """The CLI must mkdir -p for nested --out paths."""
    out_file = tmp_path / "deep" / "nested" / "diff.json"
    result = runner.invoke(
        app,
        [
            "diff-report", "diff-report",
            "--patient-id", "P-T13-CLI",
            "--input", str(synthetic_patient_dir),
            "--out", str(out_file),
            "--degraded",
        ],
    )
    assert result.exit_code == 0, result.stderr or result.stdout
    assert out_file.exists()


# ---------------------------------------------------------------------------
# export-evidence — T11 (no real audit chain needed; we pass an empty dir)
# ---------------------------------------------------------------------------


def test_export_evidence_cli_minimal(
    synthetic_patient_dir: Path, tmp_path: Path, tmp_data_dir: Path
) -> None:
    out_zip = tmp_path / "evidence.zip"
    # Use the audit dir provisioned by the conftest autouse fixture.
    result = runner.invoke(
        app,
        [
            "export-evidence", "export",
            "--patient-id", "P-T13-CLI",
            "--audit-dir", str(tmp_data_dir / "audit"),
            "--out", str(out_zip),
            "--no-model-registry",
        ],
    )
    assert result.exit_code == 0, result.stderr or result.stdout
    assert out_zip.exists()
    # Inspect the ZIP layout quickly.
    import zipfile
    with zipfile.ZipFile(out_zip) as zf:
        names = zf.namelist()
    assert "manifest.json" in names
    assert "readme.txt" in names


# ---------------------------------------------------------------------------
# Top-level: ``mcc`` (no subcommand) prints help and exits 0
# ---------------------------------------------------------------------------


def test_mcc_no_args_shows_help() -> None:
    # ``no_args_is_help=True`` makes Typer print help to stderr and exit 2
    # (Typer's standard convention for --help without an explicit handler).
    result = runner.invoke(app, [])
    # exit_code 0 (some Typer versions) or 2 (Typer's stdlib Click convention)
    # are both acceptable; what matters is that help text reached the user.
    assert result.exit_code in (0, 2)
    out = (result.stdout or "") + (result.stderr or "")
    assert "MedReport Context Correlator" in out or "Usage" in out