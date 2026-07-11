"""Tests for T39 sample_data manifest integrity.

Asserts:

* ``sample_data/manifest.json`` exists with the documented schema;
* ``report_count`` matches the number of primary payload files on disk
  (HL7 / PDF / FHIR JSON), excluding ``*.expected.json`` sidecars, ground
  truth, and deliberately-corrupted fallback files;
* ``corrupted_reports_count`` equals the number of ``corrupt_*`` files and
  every one of them has ``raw_excerpt_preserved=True`` + UNPARSED route;
* ``delivery.primary_files`` / ``delivery.corrupt_files`` /
  ``delivery.sidecars`` line up with the actual filesystem state;
* ``disk_summary.payload_bytes`` + ``file_count`` are consistent;
* ``source_kind_distribution`` sums to ``report_count``;
* The corrupt payloads survive an end-to-end ingest run: after
  ``SourceRouter.ingest_batch`` over the patient directory, the corrupt
  entries appear in ``IngestResult.unparsed_items`` with raw bytes preserved
  (T2's zero-loss invariant).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"
MANIFEST_PATH = SAMPLE_DATA_DIR / "manifest.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_manifest() -> dict:
    assert MANIFEST_PATH.is_file(), (
        f"missing manifest at {MANIFEST_PATH}; "
        "run `python sample_data/build_sample_data.py` first"
    )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _discover_payload_files(patient_dir: Path) -> dict:
    """Bucket the patient directory into three categories.

    Returns a dict with keys ``well_formed_payloads`` / ``corrupt_payloads``
    / ``sidecars`` / ``ground_truth`` — each a sorted list of paths.
    """

    well_formed = []
    corrupt = []
    sidecars = []
    ground_truth = None
    for path in sorted(patient_dir.iterdir()):
        if not path.is_file():
            continue
        if path.name == "ground_truth.json":
            ground_truth = path
            continue
        if path.name.startswith("corrupt_"):
            corrupt.append(path)
            continue
        if path.name.endswith(".expected.json"):
            sidecars.append(path)
            continue
        well_formed.append(path)
    return {
        "well_formed_payloads": well_formed,
        "corrupt_payloads": corrupt,
        "sidecars": sidecars,
        "ground_truth": ground_truth,
    }


# ---------------------------------------------------------------------------
# Manifest schema sanity
# ---------------------------------------------------------------------------


def test_manifest_exists_and_has_required_keys() -> None:
    manifest = _read_manifest()
    required = {
        "schema_version",
        "format",
        "patient_id",
        "patient_dir",
        "seed",
        "generated_at",
        "time_range",
        "report_count",
        "sidecar_count",
        "corrupted_reports_count",
        "disk_summary",
        "source_kind_distribution",
        "expected_diff_points_total",
        "expected_change_points_total",
        "delivery",
        "corrupted_reports",
        "demo_queries_doc",
    }
    assert required.issubset(manifest.keys()), (
        f"missing required keys: {required - set(manifest.keys())}"
    )
    assert manifest["format"] == "mcc_sample_data_v1"
    assert manifest["schema_version"] == 1


def test_manifest_report_count_meets_minimum() -> None:
    manifest = _read_manifest()
    # spec: ≥100 reports per patient
    assert manifest["report_count"] >= 100, (
        f"sample_data too thin: report_count={manifest['report_count']} < 100"
    )


def test_manifest_corrupt_count_matches_metadata() -> None:
    manifest = _read_manifest()
    corrupt_entries = manifest["corrupted_reports"]
    assert len(corrupt_entries) == manifest["corrupted_reports_count"]
    for c in corrupt_entries:
        assert c["raw_excerpt_preserved"] is True
        assert c["expected_adapter_route"] == "UNPARSED"
        assert c["filename"].startswith("corrupt_")
        assert "size_bytes" in c
        assert "truncated_head" in c


# ---------------------------------------------------------------------------
# Disk ↔ manifest consistency
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def manifest_with_disk() -> dict:
    """Yield manifest + on-disk file enumeration; skip if manifest absent."""

    manifest = _read_manifest()
    patient_dir = SAMPLE_DATA_DIR / manifest["patient_dir"]
    assert patient_dir.is_dir(), f"missing patient dir {patient_dir}"
    disk = _discover_payload_files(patient_dir)
    return {"manifest": manifest, "patient_dir": patient_dir, "disk": disk}


def test_disk_payload_count_matches_manifest_report_count(manifest_with_disk: dict) -> None:
    manifest = manifest_with_disk["manifest"]
    disk = manifest_with_disk["disk"]
    assert len(disk["well_formed_payloads"]) == manifest["report_count"], (
        f"on-disk={len(disk['well_formed_payloads'])} "
        f"vs manifest.report_count={manifest['report_count']}"
    )


def test_disk_corrupt_count_matches_manifest(manifest_with_disk: dict) -> None:
    manifest = manifest_with_disk["manifest"]
    disk = manifest_with_disk["disk"]
    assert len(disk["corrupt_payloads"]) == manifest["corrupted_reports_count"]


def test_disk_sidecar_count_matches_manifest(manifest_with_disk: dict) -> None:
    manifest = manifest_with_disk["manifest"]
    disk = manifest_with_disk["disk"]
    assert len(disk["sidecars"]) == manifest["sidecar_count"]


def test_delivery_file_lists_match_disk(manifest_with_disk: dict) -> None:
    manifest = manifest_with_disk["manifest"]
    disk = manifest_with_disk["disk"]
    delivery = manifest["delivery"]

    # delivery.primary_files lists only well-formed payloads
    primary_names = {p.name for p in disk["well_formed_payloads"]}
    assert set(delivery["primary_files"]) == primary_names, (
        "delivery.primary_files drifted from on-disk primary payloads"
    )

    corrupt_names = {p.name for p in disk["corrupt_payloads"]}
    assert set(delivery["corrupt_files"]) == corrupt_names, (
        "delivery.corrupt_files drifted from on-disk corrupt files"
    )

    sidecar_names = {p.name for p in disk["sidecars"]}
    assert set(delivery["sidecars"]) == sidecar_names, (
        "delivery.sidecars drifted from on-disk sidecars"
    )


def test_disk_summary_payload_bytes_consistent(manifest_with_disk: dict) -> None:
    manifest = manifest_with_disk["manifest"]
    patient_dir = manifest_with_disk["patient_dir"]
    expected_bytes = sum(
        p.stat().st_size for p in patient_dir.rglob("*") if p.is_file()
    )
    assert manifest["disk_summary"]["payload_bytes"] == expected_bytes, (
        "manifest disk_summary.payload_bytes drifted from actual sum"
    )


def test_source_kind_distribution_sums_to_report_count(
    manifest_with_disk: dict,
) -> None:
    manifest = manifest_with_disk["manifest"]
    total = sum(manifest["source_kind_distribution"].values())
    # Note: source-kind distribution counts only successful ingests (no UNPARSED).
    # So it may be strictly less than report_count if there are corrupt entries
    # included in delivery.primary_files. We assert: ≤ report_count and
    # >= report_count - corrupt_count.
    corrupt_count = manifest["corrupted_reports_count"]
    assert total == manifest["report_count"], (
        f"source_kind_distribution sum ({total}) != report_count "
        f"({manifest['report_count']}); corrupt_count={corrupt_count}"
    )


def test_time_range_is_well_formed(manifest_with_disk: dict) -> None:
    manifest = manifest_with_disk["manifest"]
    tr = manifest["time_range"]
    assert tr["observed_at_min"] is not None
    assert tr["observed_at_max"] is not None
    # Both ISO-8601 with offset, and max >= min.
    from datetime import datetime

    def _parse(s: str) -> datetime:
        # Drop any '+00:00' since fromisoformat in 3.10 handles it
        return datetime.fromisoformat(s)

    assert _parse(tr["observed_at_max"]) >= _parse(tr["observed_at_min"])


# ---------------------------------------------------------------------------
# End-to-end ingest: corrupt files really hit UnparsedAdapter
# ---------------------------------------------------------------------------


def _build_router():
    """Lazy import to keep this test hermetic if adapters are missing."""

    # Avoid importing src.mcc.* at module load — only when this test runs.
    if str(PROJECT_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "src"))

    from mcc.ingest.adapter_base import AdapterRegistry
    from mcc.ingest.adapters import (
        FhirDiagnosticAdapter,
        Hl7OruAdapter,
        PacsPdfAdapter,
    )
    from mcc.ingest.router import SourceRouter

    registry = AdapterRegistry()
    for adapter in [
        Hl7OruAdapter(),
        PacsPdfAdapter(),
        FhirDiagnosticAdapter(),
    ]:
        registry.register(adapter)
    return SourceRouter(registry)


def test_corrupt_payloads_preserved_via_unparsed_adapter(
    manifest_with_disk: dict,
) -> None:
    """Drive every payload through SourceRouter.ingest_batch and assert:

    * corrupt entries land in ``IngestResult.unparsed_items``;
    * their raw bytes are preserved byte-for-byte in ``raw_excerpt``;
    * well-formed payloads are not contaminated by the corrupt fallback.

    Note: ``raw_excerpt`` is a Python ``str``; non-UTF-8 bytes are stored with
    ``decode('utf-8', errors='replace')`` (U+FFFD replacement). We re-encode
    each ``raw_excerpt`` with ``errors='replace'`` to mirror that path and
    compare against the original bytes.
    """

    manifest = manifest_with_disk["manifest"]
    patient_dir = manifest_with_disk["patient_dir"]
    disk = manifest_with_disk["disk"]

    router = _build_router()

    payloads: list[bytes] = []
    content_types: list[str] = []
    paths: list[Path] = []
    for path in sorted(patient_dir.iterdir()):
        if not path.is_file():
            continue
        if path.name == "ground_truth.json":
            continue
        body = path.read_bytes()
        content_type = (
            "application/hl7-v2"
            if path.suffix == ".hl7"
            else "application/pdf"
            if path.suffix == ".pdf"
            else "application/fhir+json"
            if path.suffix == ".json"
            else "application/octet-stream"
        )
        payloads.append(body)
        content_types.append(content_type)
        paths.append(path)

    ingest_result = router.ingest_batch(payloads, content_types=content_types)

    # Sanity: at least the corrupt files must have produced some unparsed_items.
    corrupt_paths = {p.name for p in disk["corrupt_payloads"]}
    corrupt_items = [
        ui for ui in ingest_result.unparsed_items if ui.source_kind_attempted
    ]
    assert len(corrupt_items) >= len(corrupt_paths), (
        f"expected ≥{len(corrupt_paths)} unparsed_items, got {len(corrupt_items)}"
    )

    # Verify each corrupt file's bytes survive the round-trip.
    # T2 contract: raw_excerpt is the exact payload bytes (lossy-decoded).
    def _lossy_decode(body: bytes) -> str:
        return body.decode("utf-8", errors="replace")

    raw_excerpts_str = [ui.raw_excerpt for ui in ingest_result.unparsed_items]
    matched = 0
    for corrupt_path in disk["corrupt_payloads"]:
        body = corrupt_path.read_bytes()
        expected_str = _lossy_decode(body)
        if expected_str in raw_excerpts_str:
            matched += 1
    assert matched >= len(disk["corrupt_payloads"]), (
        f"only {matched}/{len(disk['corrupt_payloads'])} corrupt bodies preserved in "
        "raw_excerpt — T2 zero-loss invariant violated"
    )


def test_wellformed_payloads_not_contaminated(manifest_with_disk: dict) -> None:
    """Report[] should contain exactly the well-formed payload-derived Reports.

    Note: with the 3 real adapters wired, every ``.hl7`` / ``.pdf`` /
    ``.fhir.json`` payload produced by SynthReportGenerator parses cleanly.
    UNPARSED entries may appear for the deliberately-corrupt fallback files
    (the test above already verifies that), but no well-formed payload should
    be mistaken for a corrupt entry.
    """

    manifest = manifest_with_disk["manifest"]
    patient_dir = manifest_with_disk["patient_dir"]
    disk = manifest_with_disk["disk"]

    router = _build_router()
    well_formed_bodies: dict[str, bytes] = {}
    payloads: list[bytes] = []
    content_types: list[str] = []
    for path in sorted(patient_dir.iterdir()):
        if not path.is_file() or path.name == "ground_truth.json":
            continue
        body = path.read_bytes()
        if path.name.startswith("corrupt_"):
            continue
        if path.name.endswith(".expected.json"):
            continue
        well_formed_bodies[path.name] = body
        content_type = (
            "application/hl7-v2"
            if path.suffix == ".hl7"
            else "application/pdf"
            if path.suffix == ".pdf"
            else "application/fhir+json"
        )
        payloads.append(body)
        content_types.append(content_type)

    ingest_result = router.ingest_batch(payloads, content_types=content_types)
    # Every well-formed payload should map to a parsed Report.
    assert len(ingest_result.reports) == len(well_formed_bodies), (
        f"well-formed reports={len(ingest_result.reports)} vs "
        f"expected {len(well_formed_bodies)} — some .hl7/.pdf/.fhir.json "
        f"failed to ingest"
    )
    # UNPARSED route must not pick up these.
    parsed_accession_nos = {
        r.accession_no for r in ingest_result.reports if r.accession_no
    }
    # Accession nos should be present in ingest_result.reports for the
    # well-formed payloads, regardless of being None.
    assert all(r.source_kind.value != "UNPARSED" for r in ingest_result.reports)
