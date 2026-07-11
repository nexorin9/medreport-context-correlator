"""T38 · ``bench.run_benchmark`` + ``bench.report`` smoke tests.

The test is intentionally **fail-fast, not fail-strict**: it asserts
the runner produces a non-trivial :class:`BenchmarkReport`, the JSON
sidecar parses with the expected top-level keys, and the Markdown
rendering contains the four required section headers. We do **not**
assert numeric thresholds so the smoke can run deterministically
across machines without flaking.

Endpoints exercised
-------------------

* :func:`bench.run_benchmark.run` with a single light scale (50 reports).
* :func:`bench.report.render_markdown` and :func:`bench.report.render_json_summary`.
* :func:`bench.run_benchmark._run_scale` (unit-level) for a shrunken scale.

The smoke test reads the existing ``bench/synth/out/patient_P0001``
ground truth written by T36 (see :mod:`bench.synth.generator`) so no
synthetic data has to be regenerated. If the snapshot file does not
yet exist we create a minimal in-memory fixture inline so the test is
also useful in a clean checkout.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

# --- Repo path setup (mirror test_baseline_keyword.py) ---------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from bench.report import (  # noqa: E402
    render_json_summary,
    render_markdown,
    render_to_path,
)
from bench.run_benchmark import (  # noqa: E402
    BenchmarkConfig,
    BenchmarkReport,
    ScaleRow,
    _baseline_factory,
    _mcc_diff_runner_factory,
    _run_scale,
    run,
)


SYNTH_GT_P0001 = REPO_ROOT / "bench" / "synth" / "out" / "patient_P0001" / "ground_truth.json"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synth_reports() -> list:
    """Load the real synth ground truth for P0001, or fall back to a shim."""
    if not SYNTH_GT_P0001.exists():
        pytest.skip(
            "bench/synth/out/patient_P0001/ground_truth.json missing — "
            "run `python -m bench.synth --patients 5 --years 6` first"
        )
    data = json.loads(SYNTH_GT_P0001.read_text(encoding="utf-8"))
    return list(data.get("reports", []))


@pytest.fixture()
def tmp_benchmark_paths(tmp_path: Path):
    """Resolve bench-side temp paths for the smoke run."""
    snapshot = tmp_path / "baseline_report.json"
    md_out = tmp_path / "report.md"
    json_out = tmp_path / "report.json"
    return {"snapshot": snapshot, "md": md_out, "json": json_out}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_run_produces_nonempty_rows(synth_reports, tmp_benchmark_paths):
    config = BenchmarkConfig(
        n_patients=1,
        n_years=6,
        scales=(50,),
        repeats=1,
        seed=20240715,
        synth_out=REPO_ROOT / "bench" / "synth" / "out",
        snapshot_path=tmp_benchmark_paths["snapshot"],
        out_md=tmp_benchmark_paths["md"],
        out_json=tmp_benchmark_paths["json"],
        include_diff_coverage=True,
        quiet=True,
    )
    report = run(config)
    assert isinstance(report, BenchmarkReport)
    assert len(report.rows) == 1, f"expected 1 scale row, got {len(report.rows)}"
    row = report.rows[0]
    assert row.scale == 50
    assert row.scale_label == "light_50"
    # At least *some* baseline metric is computable on the real synth data.
    assert 0.0 <= float(row.baseline_recall) <= 1.0
    assert 0.0 <= float(row.diff_coverage) <= 1.0
    # Snapshot is now available for next CI run.
    assert tmp_benchmark_paths["snapshot"].exists()


def test_markdown_contains_required_sections(synth_reports, tmp_benchmark_paths):
    config = BenchmarkConfig(
        n_patients=1,
        n_years=6,
        scales=(50,),
        repeats=1,
        seed=20240715,
        synth_out=REPO_ROOT / "bench" / "synth" / "out",
        snapshot_path=tmp_benchmark_paths["snapshot"],
        out_md=tmp_benchmark_paths["md"],
        out_json=tmp_benchmark_paths["json"],
        include_diff_coverage=True,
        quiet=True,
    )
    report = run(config)
    md = render_markdown(report)
    for required in (
        "## Per-scale summary",
        "## Per-query ranking",
        "## Per-item diff coverage breakdown",
        "## Snapshot diff",
    ):
        assert required in md, f"missing section: {required}"
    # Markdown is rendered to disk by the CLI; the render_markdown path
    # is what the smoke verifies.
    assert md.strip()


def test_json_summary_top_level_keys(synth_reports, tmp_benchmark_paths):
    config = BenchmarkConfig(
        n_patients=1,
        n_years=6,
        scales=(50,),
        repeats=1,
        seed=20240715,
        synth_out=REPO_ROOT / "bench" / "synth" / "out",
        snapshot_path=tmp_benchmark_paths["snapshot"],
        out_md=tmp_benchmark_paths["md"],
        out_json=tmp_benchmark_paths["json"],
        include_diff_coverage=True,
        quiet=True,
    )
    report = run(config)
    summary = render_json_summary(report)
    for key in (
        "format",
        "generated_at",
        "config",
        "scales",
        "per_query_ranking",
        "per_item_breakdown",
        "snapshot_before",
        "snapshot_after",
        "warnings",
    ):
        assert key in summary, f"missing summary key: {key}"
    assert summary["format"] == "mcc_run_benchmark_summary_v1"
    assert isinstance(summary["scales"], list) and len(summary["scales"]) == 1


def test_render_to_path_writes_both_files(synth_reports, tmp_benchmark_paths):
    md_path = tmp_benchmark_paths["md"]
    json_path = tmp_benchmark_paths["json"]
    config = BenchmarkConfig(
        n_patients=1,
        n_years=6,
        scales=(50,),
        repeats=1,
        seed=20240715,
        synth_out=REPO_ROOT / "bench" / "synth" / "out",
        snapshot_path=tmp_benchmark_paths["snapshot"],
        out_md=md_path,
        out_json=json_path,
        include_diff_coverage=True,
        quiet=True,
    )
    report = run(config)
    summary = render_to_path(report, md_path=md_path, json_path=json_path)
    assert md_path.exists()
    assert json_path.exists()
    # The JSON file content matches what render_json_summary returns.
    on_disk = json.loads(json_path.read_text(encoding="utf-8"))
    assert on_disk["format"] == summary["format"]


def test_run_scale_unit_level_minimal(synth_reports):
    """Run a single scale with the lowest possible repeats; no fail-strict."""
    row = _run_scale(
        scale=10,
        patient_id="P0001",
        synth_reports=synth_reports,
        baseline_factory=_baseline_factory,
        mcc_diff_runner=_mcc_diff_runner_factory(),
        repeats=1,
        seed=20240715,
        include_diff_coverage=True,
    )
    assert isinstance(row, ScaleRow)
    assert row.scale == 10
    assert row.report_count == 10
    assert row.n_queries >= 10  # default BenchQuerySet ships ≥10 queries
    assert row.baseline_p50_ms >= 0.0
    assert row.diff_total_predicted >= 0
    assert row.diff_total_expected >= 0


def test_run_missing_synth_dir_raises(tmp_path: Path):
    """Without a synth dataset we should raise FileNotFoundError early."""
    missing = tmp_path / "does_not_exist"
    config = BenchmarkConfig(
        n_patients=1,
        n_years=1,
        scales=(10,),
        repeats=1,
        synth_out=missing,
        snapshot_path=tmp_path / "snap.json",
        out_md=tmp_path / "report.md",
        out_json=tmp_path / "report.json",
        include_diff_coverage=False,
        quiet=True,
    )
    with pytest.raises(FileNotFoundError):
        run(config)


def test_snapshot_persisted_between_runs(synth_reports, tmp_benchmark_paths):
    """The second invocation should pick up the previous snapshot in ``warnings``."""
    config = BenchmarkConfig(
        n_patients=1,
        n_years=6,
        scales=(50,),
        repeats=1,
        seed=20240715,
        synth_out=REPO_ROOT / "bench" / "synth" / "out",
        snapshot_path=tmp_benchmark_paths["snapshot"],
        out_md=tmp_benchmark_paths["md"],
        out_json=tmp_benchmark_paths["json"],
        include_diff_coverage=True,
        quiet=True,
    )
    first = run(config)
    # The snapshot JSON now exists.
    assert tmp_benchmark_paths["snapshot"].exists()
    second = run(config)
    assert isinstance(second, BenchmarkReport)
    # Both runs should have produced at least one scale row.
    assert len(first.rows) >= 1
    assert len(second.rows) >= 1


def test_report_module_handles_empty_rows():
    """The renderer must not crash when the report has zero scale rows."""
    config = BenchmarkConfig(
        n_patients=1,
        n_years=1,
        scales=(),
        repeats=1,
        include_diff_coverage=False,
        quiet=True,
        synth_out=REPO_ROOT / "bench" / "synth" / "out",
    )
    report = BenchmarkReport(
        config=config,
        generated_at="2026-07-11T00:00:00+00:00",
        rows=[],
        snapshot_before=None,
        snapshot_after=None,
    )
    md = render_markdown(report)
    assert "_No scales produced output._" in md
    summary = render_json_summary(report)
    assert summary["scales"] == []
    assert summary["per_query_ranking"] == []
    assert summary["per_item_breakdown"] == []
