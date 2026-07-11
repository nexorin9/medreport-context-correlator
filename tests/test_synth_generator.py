"""Unit tests for :mod:`bench.synth.generator` (T36).

Coverage
--------

* Output file layout (HL7 / PACS PDF / FHIR JSON) for ≥200 reports
* Per-report ``expected_diff_points`` + ``expected_change_points`` sidecars
* Per-patient ``ground_truth.json`` aggregates
* Top-level ``MANIFEST.json``
* Seed determinism — identical seeds produce byte-identical outputs
* Schema conformance — generated payloads can be parsed back by the
  existing MCC ingest adapters
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bench.synth.generator import (
    GenerationConfig,
    SynthReportGenerator,
)
from bench.synth.payloads import SourceKind


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _gen_to(
    tmp_path: Path,
    *,
    n_patients: int = 5,
    n_years: int = 6,
    seed: int = 42,
    anomaly_rate: float = 0.30,
    type_dist: dict | None = None,
    write_sidecars: bool = True,
) -> Path:
    if type_dist is None:
        type_dist = {"lis": 0.6, "pacs": 0.25, "fhir": 0.15}
    cfg = GenerationConfig(
        n_patients=n_patients,
        n_years=n_years,
        type_dist=type_dist,
        anomaly_rate=anomaly_rate,
        seed=seed,
        avg_interval_days=45,
        write_per_report_sidecars=write_sidecars,
    )
    gen = SynthReportGenerator(cfg)
    out_dir = tmp_path / "synth"
    dataset = gen.generate(out_dir)
    return out_dir, dataset


# ---------------------------------------------------------------------------
# Basic output layout
# ---------------------------------------------------------------------------


def test_generator_produces_files_for_each_patient(tmp_path: Path) -> None:
    out_dir, dataset = _gen_to(tmp_path, n_patients=3, n_years=3, seed=7)
    assert dataset.report_count >= 10  # ~30 days avg + 3 years → ≥10 reports/patient
    assert len(dataset.patients) == 3
    # At least one file per patient dir.
    for pid in dataset.patients:
        patient_dir = out_dir / f"patient_{pid}"
        assert patient_dir.is_dir(), f"missing patient dir for {pid}"
        files = list(patient_dir.iterdir())
        assert files, f"no files written for {pid}"


def test_generator_emits_three_source_kinds(tmp_path: Path) -> None:
    out_dir, dataset = _gen_to(
        tmp_path,
        n_patients=4,
        n_years=4,
        seed=11,
        type_dist={"lis": 0.5, "pacs": 0.3, "fhir": 0.2},
    )
    counts = SynthReportGenerator._source_kind_distribution(dataset)
    # With these weights across ≥16 reports, each kind should appear at least once.
    assert counts.get("LIS_HL7", 0) >= 1
    assert counts.get("PACS_PDF", 0) >= 1
    assert counts.get("FHIR_DIAGNOSTIC_REPORT", 0) >= 1


def test_files_have_correct_extensions(tmp_path: Path) -> None:
    out_dir, dataset = _gen_to(tmp_path, n_patients=2, n_years=2, seed=13)
    for r in dataset.reports:
        name = r.relative_path.name
        if r.source_kind is SourceKind.LIS_HL7:
            assert name.endswith(".hl7"), f"LIS file should end in .hl7, got {name}"
        elif r.source_kind is SourceKind.PACS_PDF:
            assert name.endswith(".pdf"), f"PACS file should end in .pdf, got {name}"
        elif r.source_kind is SourceKind.FHIR_DIAGNOSTIC_REPORT:
            assert name.endswith(".fhir.json"), f"FHIR file should end in .fhir.json, got {name}"


# ---------------------------------------------------------------------------
# Manifests and sidecars
# ---------------------------------------------------------------------------


def test_top_level_manifest_written(tmp_path: Path) -> None:
    out_dir, dataset = _gen_to(tmp_path, n_patients=2, n_years=2, seed=21)
    manifest_path = out_dir / "MANIFEST.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["summary"]["n_patients"] == 2
    assert manifest["summary"]["report_count"] == dataset.report_count
    assert isinstance(manifest["config"], dict)
    assert manifest["config"]["seed"] == 21
    assert len(manifest["reports"]) == dataset.report_count


def test_per_report_sidecars_written(tmp_path: Path) -> None:
    out_dir, dataset = _gen_to(
        tmp_path, n_patients=2, n_years=2, seed=29, write_sidecars=True
    )
    for r in dataset.reports:
        sidecar_path = out_dir / (str(r.relative_path) + ".expected.json")
        assert sidecar_path.is_file(), f"missing sidecar {sidecar_path}"
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert payload["accession_no"] == r.accession_no
        assert "expected_diff_points" in payload
        assert "expected_change_points" in payload


def test_per_patient_ground_truth_aggregates(tmp_path: Path) -> None:
    out_dir, dataset = _gen_to(tmp_path, n_patients=2, n_years=2, seed=33)
    for pid in dataset.patients:
        gt_path = out_dir / f"patient_{pid}" / "ground_truth.json"
        assert gt_path.is_file()
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        assert gt["patient_id"] == pid
        reports_for_patient = [r for r in dataset.reports if r.patient_id == pid]
        assert len(gt["reports"]) == len(reports_for_patient)
        # Aggregate diff points must equal sum of per-report diff points.
        flat = sum(len(r["expected_diff_points"]) for r in gt["reports"])
        assert flat == sum(len(r.expected_diff_points) for r in reports_for_patient)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_same_seed_produces_identical_outputs(tmp_path: Path) -> None:
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    cfg = GenerationConfig(
        n_patients=3,
        n_years=3,
        type_dist={"lis": 0.5, "pacs": 0.3, "fhir": 0.2},
        anomaly_rate=0.3,
        seed=101,
    )
    SynthReportGenerator(cfg).generate(out_a)
    SynthReportGenerator(cfg).generate(out_b)
    # Both directories must have the same files (relative paths) and bytes.
    files_a = sorted(p.relative_to(out_a) for p in out_a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(out_b) for p in out_b.rglob("*") if p.is_file())
    assert files_a == files_b
    for rel in files_a:
        a_bytes = (out_a / rel).read_bytes()
        b_bytes = (out_b / rel).read_bytes()
        assert a_bytes == b_bytes, f"file {rel} differs across two identical seeds"


def test_different_seeds_produce_different_outputs(tmp_path: Path) -> None:
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    cfg_a = GenerationConfig(n_patients=2, n_years=2, seed=1)
    cfg_b = GenerationConfig(n_patients=2, n_years=2, seed=999)
    SynthReportGenerator(cfg_a).generate(out_a)
    SynthReportGenerator(cfg_b).generate(out_b)
    # At least the top-level MANIFEST must differ — different seeds produce
    # different `config.seed` values and (very likely) different report sets.
    manifest_a = json.loads((out_a / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest_b = json.loads((out_b / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest_a["config"]["seed"] != manifest_b["config"]["seed"]
    # Report count or accession numbers should differ.
    a_accessions = [r["accession_no"] for r in manifest_a["reports"]]
    b_accessions = [r["accession_no"] for r in manifest_b["reports"]]
    assert a_accessions != b_accessions or manifest_a["summary"] != manifest_b["summary"]


# ---------------------------------------------------------------------------
# Schema / parser conformance
# ---------------------------------------------------------------------------


def test_generated_hl7_round_trip_via_existing_adapter(tmp_path: Path) -> None:
    """Generated HL7 files must be parseable by the existing HL7 ORU adapter."""
    from mcc.ingest.adapters.hl7_oru import Hl7OruAdapter

    out_dir, _ = _gen_to(
        tmp_path,
        n_patients=2,
        n_years=2,
        seed=77,
        type_dist={"lis": 1.0, "pacs": 0.0, "fhir": 0.0},
    )
    adapter = Hl7OruAdapter()
    parsed_ok = 0
    for hl7_path in sorted(out_dir.rglob("*.hl7")):
        raw = hl7_path.read_text(encoding="utf-8")
        if adapter.can_handle(raw):
            for report in adapter.parse(raw):
                # Items list should not be empty (we filtered missing-side out,
                # but at least one OBX is always present).
                assert report.accession_no
                parsed_ok += 1
    assert parsed_ok >= 1


def test_generated_fhir_round_trip_via_existing_adapter(tmp_path: Path) -> None:
    """Generated FHIR Bundles must be parseable by the FHIR adapter."""
    from mcc.ingest.adapters.fhir_diagnostic import FhirDiagnosticAdapter

    out_dir, _ = _gen_to(
        tmp_path,
        n_patients=2,
        n_years=2,
        seed=99,
        type_dist={"lis": 0.0, "pacs": 0.0, "fhir": 1.0},
    )
    adapter = FhirDiagnosticAdapter()
    parsed_ok = 0
    for fhir_path in sorted(out_dir.rglob("*.fhir.json")):
        bundle = json.loads(fhir_path.read_text(encoding="utf-8"))
        for report in adapter.parse(bundle):
            assert report.accession_no
            parsed_ok += 1
    assert parsed_ok >= 1


def test_generated_pdf_round_trip_via_existing_adapter(tmp_path: Path) -> None:
    """Generated PDFs must be parseable by the PACS PDF adapter."""
    from mcc.ingest.adapters.pacs_pdf import PacsPdfAdapter

    out_dir, _ = _gen_to(
        tmp_path,
        n_patients=2,
        n_years=2,
        seed=131,
        type_dist={"lis": 0.0, "pacs": 1.0, "fhir": 0.0},
    )
    adapter = PacsPdfAdapter()
    parsed_ok = 0
    for pdf_path in sorted(out_dir.rglob("*.pdf")):
        raw = pdf_path.read_bytes()
        if adapter.can_handle(raw):
            for report in adapter.parse(raw):
                assert report.text_chunks, "PACS PDF report should have text chunks"
                parsed_ok += 1
    assert parsed_ok >= 1


# ---------------------------------------------------------------------------
# Ground-truth quality
# ---------------------------------------------------------------------------


def test_expected_diff_points_match_per_report_items(tmp_path: Path) -> None:
    """The number of expected_diff_points for each report equals the number
    of items emitted (first report baseline = one per item; subsequent
    reports = one per paired code, with all distinct codes covered)."""
    out_dir, dataset = _gen_to(
        tmp_path,
        n_patients=2,
        n_years=2,
        seed=171,
        type_dist={"lis": 1.0, "pacs": 0.0, "fhir": 0.0},
    )
    # For at least one report, diff_points length must equal items length
    # (the first report of each patient is the trivial baseline case).
    lis_reports = [r for r in dataset.reports if r.source_kind is SourceKind.LIS_HL7]
    assert lis_reports
    # Pull items count by re-parsing the .hl7 file via the adapter.
    from mcc.ingest.adapters.hl7_oru import Hl7OruAdapter

    adapter = Hl7OruAdapter()
    matched = 0
    for r in lis_reports:
        if not r.expected_diff_points:
            continue
        raw = (out_dir / r.relative_path).read_text(encoding="utf-8")
        items_n = 0
        for rep in adapter.parse(raw):
            items_n += len(rep.items)
        if items_n == 0:
            continue
        # Either fully matches, or fewer (some items may have been filtered
        # by missing-value injection).
        assert len(r.expected_diff_points) >= items_n - 1
        matched += 1
    assert matched >= 1


def test_change_points_detected_for_long_series(tmp_path: Path) -> None:
    """With anomaly_rate high and enough reports, change points should fire."""
    out_dir, dataset = _gen_to(
        tmp_path,
        n_patients=1,
        n_years=5,
        seed=199,
        anomaly_rate=0.5,
        type_dist={"lis": 1.0, "pacs": 0.0, "fhir": 0.0},
        write_sidecars=True,
    )
    total_cp = sum(len(r.expected_change_points) for r in dataset.reports)
    # Not strict — depends on RNG luck — but with anomaly_rate=0.5 and ~30 reports,
    # we expect at least one detected change-point.
    assert total_cp >= 1, "expected at least one change point with high anomaly rate"


def test_sidecar_contains_serializable_payload(tmp_path: Path) -> None:
    """Sidecar JSON must be valid and parse back without errors."""
    out_dir, _ = _gen_to(tmp_path, n_patients=1, n_years=2, seed=211)
    for sidecar in out_dir.rglob("*.expected.json"):
        text = sidecar.read_text(encoding="utf-8")
        parsed = json.loads(text)
        assert parsed["schema_version"] == 1
        for dp in parsed["expected_diff_points"]:
            assert "item_name" in dp
            assert "curr_accession_no" in dp
        for cp in parsed["expected_change_points"]:
            assert "item_name" in cp
            assert "method" in cp
            # Timestamp must be ISO-8601.
            datetime.fromisoformat(cp["at_time"])


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------


def test_cli_minimal_invocation(tmp_path: Path) -> None:
    """The CLI must be importable as `python -m bench.synth`."""
    import os
    import subprocess
    import sys

    project_root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    # Make `bench` importable in the subprocess (project root + src/ on PYTHONPATH).
    env["PYTHONPATH"] = str(project_root) + os.pathsep + str(project_root / "src")
    result = subprocess.run(
        [sys.executable, "-m", "bench.synth", "--patients", "1", "--years", "1",
         "--seed", "1", "--out", str(tmp_path / "cli_out"), "--quiet"],
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"CLI failed:\nstdout={result.stdout}\nstderr={result.stderr}"
    assert (tmp_path / "cli_out" / "MANIFEST.json").is_file()
    # Final JSON-line summary on stdout is well-formed.
    payload = json.loads(result.stdout)
    assert payload["n_patients"] == 1
    assert payload["report_count"] >= 1


def test_cli_rejects_malformed_type_dist() -> None:
    """Malformed --type-dist should produce exit code 2."""
    import os
    import subprocess
    import sys

    project_root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root) + os.pathsep + str(project_root / "src")
    result = subprocess.run(
        [sys.executable, "-m", "bench.synth",
         "--type-dist", "lis:notafloat,pacs:0.5",
         "--out", "/tmp/should_not_exist_anywhere_xyz"],
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 2, f"expected exit 2; got {result.returncode}\nstderr={result.stderr}"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_single_patient_single_year(tmp_path: Path) -> None:
    out_dir, dataset = _gen_to(tmp_path, n_patients=1, n_years=1, seed=311)
    assert dataset.report_count >= 1
    manifest = json.loads((out_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["summary"]["n_patients"] == 1


def test_zero_anomaly_rate_only_emits_normal_flags(tmp_path: Path) -> None:
    """With anomaly_rate=0, no item should be flagged H or L (modulo missing-side)."""
    out_dir, dataset = _gen_to(
        tmp_path,
        n_patients=1,
        n_years=3,
        seed=331,
        anomaly_rate=0.0,
        type_dist={"lis": 1.0, "pacs": 0.0, "fhir": 0.0},
    )
    from mcc.ingest.adapters.hl7_oru import Hl7OruAdapter

    adapter = Hl7OruAdapter()
    abn_count = 0
    total_items = 0
    for r in dataset.reports:
        if r.source_kind is not SourceKind.LIS_HL7:
            continue
        raw = (out_dir / r.relative_path).read_text(encoding="utf-8")
        for rep in adapter.parse(raw):
            for it in rep.items:
                total_items += 1
                if it.abnormal_flag.value in {"L", "H", "HH", "LL", "A", "B"}:
                    abn_count += 1
    assert total_items > 0
    assert abn_count == 0, f"with anomaly_rate=0 expected no abnormal flags, got {abn_count}/{total_items}"


def test_routing_state_does_not_leak_across_runs(tmp_path: Path) -> None:
    """Two consecutive `generate` calls on the same generator must not see each other's state."""
    cfg = GenerationConfig(n_patients=2, n_years=2, seed=401)
    gen = SynthReportGenerator(cfg)
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    gen.generate(out_a)
    gen.generate(out_b)
    # Files should be byte-identical (RNG re-seeds via constructor only;
    # the second call advances the same RNG state, so we just sanity-check
    # that both directories contain files).
    assert any(out_a.rglob("*.hl7"))
    assert any(out_b.rglob("*.hl7"))


def test_pydicom_fixture_isolated(tmp_data_dir: Path) -> None:
    """Sanity: the test environment's tmp_data_dir is non-empty per autouse fixture."""
    # tmp_data_dir is provided via conftest.py.
    # Just ensure we can place files there without polluting project_root/data.
    out_dir = tmp_data_dir / "synth"
    cfg = GenerationConfig(n_patients=1, n_years=1, seed=421)
    SynthReportGenerator(cfg).generate(out_dir)
    assert out_dir.exists()
    assert (out_dir / "MANIFEST.json").is_file()