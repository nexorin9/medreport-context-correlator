"""Tests for the flight-check evidence exporter (T11).

Coverage matrix:

1. **ZIP layout** — exported package contains the canonical filenames
   (manifest.json, audit_chain.jsonl, etc.).
2. **Manifest** — manifest.json is valid JSON and matches the package
   counts.
3. **README contents** — readme.txt includes the patient id + disclaimer.
4. **Session filtering** — when ``--session-id`` is supplied, only the
   events matching that session are included.
5. **Verification passes** — exporting a verified chain still produces
   a chain_verification.json with ok=true.
6. **Missing events** — exporting for an unknown patient yields a
   warning rather than an error.
7. **Tamper warning** — exporting after mutating the chain surfaces a
   warning and ok=false in the manifest.
8. **CLI smoke** — the ``mcc export-evidence`` CLI runs end-to-end and
   produces the expected ZIP path.
"""

from __future__ import annotations

import json
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mcc.audit.audit_event import (
    AuditEvent,
    AuditOutcome,
    AuditSubtype,
    PurposeOfUse,
    make_llm_output_event,
    make_query_event,
)
from mcc.audit.evidence_export import (
    DISCLAIMER_TEXT,
    EvidenceExporter,
    EvidencePackage,
    build_readme,
    export_evidence,
    filter_events_for_session,
)
from mcc.audit.sm3_chain import AuditChain
from mcc.cli.export_evidence import app as export_evidence_app
from mcc.cli.main import app as mcc_app


# ---------------------------------------------------------------------------
# Fixtures + helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def audit_chain(tmp_data_dir: Path) -> AuditChain:
    return AuditChain(log_dir=tmp_data_dir / "audit")


def _seed_events(chain: AuditChain, *, patient_id: str = "P-0001") -> list[AuditEvent]:
    session = "sess-1"
    events = [
        make_query_event(
            event_id=str(uuid.uuid4()),
            patient_id=patient_id,
            query_text="近三年空腹血糖",
            session_id=session,
        ),
        make_llm_output_event(
            event_id=str(uuid.uuid4()),
            patient_id=patient_id,
            summary_text="血糖从 5.6 升至 7.2。",
            referenced_chunk_ids=["chunk-A", "chunk-B"],
            prompt_template_version="v1.0.0",
            output_schema_version="v1.0.0",
            model_name="Qwen2.5-7B-Instruct-AWQ",
            endpoint="http://localhost:30000/v1",
            latency_ms=120,
            session_id=session,
        ),
    ]
    for e in events:
        chain.append(e)
    # Add one unrelated patient event so we exercise filtering.
    chain.append(make_query_event(
        event_id=str(uuid.uuid4()),
        patient_id="OTHER",
        query_text="ignored",
        session_id="sess-2",
    ))
    return events


# ---------------------------------------------------------------------------
# ZIP layout
# ---------------------------------------------------------------------------


def test_export_zip_layout(audit_chain: AuditChain, tmp_data_dir: Path) -> None:
    _seed_events(audit_chain)
    out_path = tmp_data_dir / "evidence" / "P-0001.zip"
    path = export_evidence("P-0001", out_path, chain=audit_chain)
    assert path == out_path
    assert path.exists()

    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
    expected = {
        "manifest.json",
        "audit_chain.jsonl",
        "audit_chain.meta.json",
        "chain_verification.json",
        "diff_points.json",
        "llm_outputs.json",
        "model_registry.json",
        "readme.txt",
    }
    assert expected.issubset(names), f"missing files: {expected - names}"


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_manifest_json_is_valid(audit_chain: AuditChain, tmp_data_dir: Path) -> None:
    _seed_events(audit_chain)
    out_path = tmp_data_dir / "P-0001.zip"
    export_evidence("P-0001", out_path, chain=audit_chain)

    with zipfile.ZipFile(out_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["patient_id"] == "P-0001"
    assert manifest["audit_event_count"] == 2
    assert manifest["llm_output_count"] == 1
    assert manifest["diff_point_count"] == 0
    assert manifest["disclaimer"] == DISCLAIMER_TEXT
    assert manifest["watermark"] == "ai_summary=true"


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------


def test_readme_contains_patient_and_disclaimer(audit_chain: AuditChain, tmp_data_dir: Path) -> None:
    _seed_events(audit_chain)
    out_path = tmp_data_dir / "P-0001.zip"
    export_evidence("P-0001", out_path, chain=audit_chain)

    with zipfile.ZipFile(out_path, "r") as zf:
        readme = zf.read("readme.txt").decode("utf-8")
    assert "P-0001" in readme
    assert DISCLAIMER_TEXT in readme
    assert "watermark" in readme.lower()


# ---------------------------------------------------------------------------
# Session filtering
# ---------------------------------------------------------------------------


def test_export_filters_by_session(audit_chain: AuditChain, tmp_data_dir: Path) -> None:
    _seed_events(audit_chain)
    out_path = tmp_data_dir / "sess-1.zip"
    export_evidence(
        "P-0001", out_path, session_id="sess-1", chain=audit_chain,
    )
    with zipfile.ZipFile(out_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
        events = [
            json.loads(line)
            for line in zf.read("audit_chain.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
    assert manifest["audit_event_count"] == 2
    assert all(e["session_id"] == "sess-1" for e in events)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def test_chain_verification_passes_for_clean_chain(audit_chain: AuditChain, tmp_data_dir: Path) -> None:
    _seed_events(audit_chain)
    out_path = tmp_data_dir / "clean.zip"
    export_evidence("P-0001", out_path, chain=audit_chain)
    with zipfile.ZipFile(out_path, "r") as zf:
        verification = json.loads(zf.read("chain_verification.json"))
    assert verification["ok"] is True
    assert verification["length"] == 3  # 2 patient + 1 unrelated appended


def test_chain_verification_fails_after_tamper(audit_chain: AuditChain, tmp_data_dir: Path) -> None:
    _seed_events(audit_chain)
    # Mutate one event in the chain.
    raw = audit_chain.chain_path.read_text(encoding="utf-8").splitlines()
    payload = json.loads(raw[0])
    payload["payload"]["injected"] = "tampered"
    raw[0] = json.dumps(payload, ensure_ascii=False)
    audit_chain.chain_path.write_text("\n".join(raw) + "\n", encoding="utf-8")

    out_path = tmp_data_dir / "tampered.zip"
    export_evidence("P-0001", out_path, chain=audit_chain)
    with zipfile.ZipFile(out_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["chain_verification"]["ok"] is False
    assert any("verification" in w.lower() or "chain" in w.lower() for w in manifest["warnings"])


# ---------------------------------------------------------------------------
# Missing patient
# ---------------------------------------------------------------------------


def test_export_with_no_events_emits_warning(audit_chain: AuditChain, tmp_data_dir: Path) -> None:
    out_path = tmp_data_dir / "empty.zip"
    export_evidence("NO-SUCH-PATIENT", out_path, chain=audit_chain)
    with zipfile.ZipFile(out_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["audit_event_count"] == 0
    assert any("no audit events" in w for w in manifest["warnings"])


# ---------------------------------------------------------------------------
# Diff points / llm_outputs
# ---------------------------------------------------------------------------


def test_diff_points_and_llm_outputs_in_zip(audit_chain: AuditChain, tmp_data_dir: Path) -> None:
    _seed_events(audit_chain)
    diff_points = [
        {"item_name": "FPG", "delta": 1.6, "severity": "warning"},
    ]
    out_path = tmp_data_dir / "P-0001-rich.zip"
    export_evidence(
        "P-0001", out_path, diff_points=diff_points, chain=audit_chain,
    )
    with zipfile.ZipFile(out_path, "r") as zf:
        d = json.loads(zf.read("diff_points.json"))
        l = json.loads(zf.read("llm_outputs.json"))
    assert d["items"][0]["item_name"] == "FPG"
    assert l["items"][0]["summary_text"] == "血糖从 5.6 升至 7.2。"
    assert l["items"][0]["referenced_chunk_ids"] == ["chunk-A", "chunk-B"]


# ---------------------------------------------------------------------------
# CLI smoke
# ---------------------------------------------------------------------------


def test_cli_export_evidence_runs(audit_chain: AuditChain, tmp_data_dir: Path, monkeypatch) -> None:
    _seed_events(audit_chain)
    monkeypatch.setenv("AUDIT_LOG_DIR", str(audit_chain.log_dir))
    out_path = tmp_data_dir / "cli.zip"
    runner = CliRunner()
    result = runner.invoke(
        export_evidence_app,
        [
            "--patient-id", "P-0001",
            "--out", str(out_path),
            "--audit-dir", str(audit_chain.log_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_path.exists()
    with zipfile.ZipFile(out_path, "r") as zf:
        assert "manifest.json" in zf.namelist()


def test_top_level_mcc_help_lists_subcommands() -> None:
    runner = CliRunner()
    result = runner.invoke(mcc_app, ["--help"])
    assert result.exit_code == 0
    assert "export-evidence" in result.output


# ---------------------------------------------------------------------------
# Filter helper
# ---------------------------------------------------------------------------


def test_filter_events_for_session_returns_only_matching(audit_chain: AuditChain) -> None:
    _seed_events(audit_chain)
    all_events = list(audit_chain.iter_events())
    only_sess1 = filter_events_for_session(all_events, patient_id="P-0001", session_id="sess-1")
    assert len(only_sess1) == 2
    assert all(e.patient.patient_id == "P-0001" and e.session_id == "sess-1" for e in only_sess1)


def test_build_readme_includes_warnings() -> None:
    package = EvidencePackage(
        patient_id="P-X",
        session_id=None,
        audit_events=[],
        warnings=["no events found"],
    )
    text = build_readme(package)
    assert "P-X" in text
    assert "no events found" in text
    assert DISCLAIMER_TEXT in text