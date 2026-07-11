"""Tests for the T22 citation graph + API + CLI.

Coverage map (the 7 T22 steps each get at least one test):

1. ``CitationGraph`` node/edge primitives — add/add_edge idempotency.
2. ``CitationGraph.build`` bulk insert (reports + diff_points).
3. ``query_paths_to_chunk`` BFS shortest + report-direct path.
4. FastAPI ``/citation/chunk/{chunk_id}`` and ``/citation/diff/{dp}``.
5. CLI ``citation build`` / ``path-to-chunk`` / ``path-to-dp`` / ``stats``.
6. ``evidence_export`` integration: ``citation_graph.json`` lands in ZIP.
7. ``CitationGraph.to_jsonld`` JSON-LD export shape.

Plus a couple of edge-case tests:

* multiple paths de-duplication
* max_hops cap
* missing-provenance nodes (diff_point referencing unknown report)
* 404 / 503 envelopes
"""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mcc.audit.disclaimer import DISCLAIMER_TEXT, WATERMARK_VALUE
from mcc.audit.sm3_chain import AuditChain
from mcc.cli.citation import app as citation_cli_app
from mcc.diff import (
    CitationGraph,
    DiffPoint,
    EdgeKind,
    NodeKind,
    build_citation_graph,
    diff_point_id_for,
)
from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)


UTC = timezone.utc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _aware(year: int, month: int, day: int, hour: int = 8, minute: int = 0):
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _item(name, value=None, *, value_text=None, **kw):
    if "abnormal_flag" not in kw:
        kw["abnormal_flag"] = AbnormalFlag.NORMAL
    return ReportItem(name=name, value=value, value_text=value_text, **kw)


def _chunk(text: str, section: str, chunk_id: str) -> TextChunk:
    return TextChunk(text=text, section=section, chunk_id=chunk_id)


def _report(
    accession: str,
    observed_at: datetime,
    *,
    chunks: List[TextChunk],
    items: List[ReportItem] | None = None,
    patient_id: str = "P001",
) -> Report:
    return Report(
        type="LIS - 综合",
        source_kind=SourceKind.LIS_HL7,
        patient_id=patient_id,
        accession_no=accession,
        observed_at=observed_at,
        items=items or [],
        text_chunks=chunks,
        ref_snapshot_at=observed_at,
    )


def _diff_point(
    item: str,
    prev_value: float | None,
    curr_value: float | None,
    *,
    prev_report: str,
    curr_report: str,
    prev_chunk: str | None = None,
    curr_chunk: str | None = None,
    prev_sub: str | None = None,
    curr_sub: str | None = None,
) -> DiffPoint:
    from mcc.diff.models import DiffEvidence, RefRangeWindow

    ev_kwargs: Dict[str, Any] = {
        "prev_report_id": prev_report,
        "curr_report_id": curr_report,
    }
    if prev_chunk is not None:
        ev_kwargs["prev_chunk_id"] = prev_chunk
    if curr_chunk is not None:
        ev_kwargs["curr_chunk_id"] = curr_chunk
    if prev_sub is not None:
        ev_kwargs["prev_item_sub_id"] = prev_sub
    if curr_sub is not None:
        ev_kwargs["curr_item_sub_id"] = curr_sub

    evidence = DiffEvidence(**ev_kwargs)
    delta = (
        (curr_value - prev_value)
        if (curr_value is not None and prev_value is not None)
        else None
    )
    return DiffPoint(
        item_name=item,
        item_code=item[:3].upper(),
        prev_value=prev_value,
        curr_value=curr_value,
        prev_unit="mmol/L",
        curr_unit="mmol/L",
        value_axis="mmol/L",
        delta=delta,
        abs_delta=abs(delta) if delta is not None else None,
        prev_ref=RefRangeWindow(),
        curr_ref=RefRangeWindow(),
        is_abnormal_now=False,
        evidence=evidence,
    )


@pytest.fixture
def sample_graph() -> CitationGraph:
    """Three reports, two diff_points, four chunks."""
    r1 = _report(
        "ACC-2024-001",
        _aware(2024, 1, 15),
        chunks=[
            _chunk("FPG 5.2 mmol/L (N)", "FINDING", "r1-c1"),
            _chunk("FPG within range", "IMPRESSION", "r1-c2"),
        ],
    )
    r2 = _report(
        "ACC-2024-031",
        _aware(2024, 6, 10),
        chunks=[
            _chunk("FPG 6.5 mmol/L (H)", "FINDING", "r2-c1"),
            _chunk("mildly elevated", "IMPRESSION", "r2-c2"),
        ],
    )
    r3 = _report(
        "ACC-2024-220",
        _aware(2024, 11, 5),
        chunks=[
            _chunk("FPG 7.1 mmol/L (H)", "FINDING", "r3-c1"),
            _chunk("diabetes suspected", "IMPRESSION", "r3-c2"),
        ],
    )

    dp_a = _diff_point(
        "FPG",
        5.2,
        6.5,
        prev_report="ACC-2024-001",
        curr_report="ACC-2024-031",
        prev_chunk="r1-c1",
        curr_chunk="r2-c1",
    )
    dp_b = _diff_point(
        "FPG",
        6.5,
        7.1,
        prev_report="ACC-2024-031",
        curr_report="ACC-2024-220",
        prev_chunk="r2-c1",
        curr_chunk="r3-c1",
    )

    return build_citation_graph([dp_a, dp_b], [r1, r2, r3])


# ---------------------------------------------------------------------------
# Step 1 — node + edge primitives
# ---------------------------------------------------------------------------


def test_add_node_is_idempotent():
    g = CitationGraph()
    g.add_node("chunk:abc", NodeKind.CHUNK, payload={"x": 1})
    g.add_node("chunk:abc", NodeKind.CHUNK, payload={"y": 2})
    # Same id → same node, payloads merged on update.
    n = g.get_node("chunk:abc")
    assert n is not None
    assert n.payload["x"] == 1
    assert n.payload["y"] == 2
    assert g.node_count == 1


def test_add_node_rejects_empty_id():
    g = CitationGraph()
    with pytest.raises(ValueError):
        g.add_node("", NodeKind.CHUNK)


def test_add_edge_requires_existing_nodes_by_default():
    g = CitationGraph()
    g.add_node("report:r1", NodeKind.REPORT)
    g.add_node("chunk:c1", NodeKind.CHUNK)
    g.add_edge("report:r1", "chunk:c1", EdgeKind.REPORT_CONTAINS_CHUNK)
    # Re-adding the same edge should NOT create a duplicate.
    g.add_edge("report:r1", "chunk:c1", EdgeKind.REPORT_CONTAINS_CHUNK)
    assert g.edge_count == 1


def test_add_edge_unknown_kind_rejected():
    g = CitationGraph()
    g.add_node("x", NodeKind.CHUNK)
    g.add_node("y", NodeKind.CHUNK)
    with pytest.raises(ValueError):
        g.add_edge("x", "y", "not_a_kind")  # type: ignore[arg-type]


def test_add_edge_missing_endpoint_raises_by_default():
    g = CitationGraph()
    g.add_node("chunk:c1", NodeKind.CHUNK)
    # Node chunk:c2 not present.
    with pytest.raises(KeyError):
        g.add_edge("chunk:c1", "chunk:c2", EdgeKind.REPORT_CONTAINS_CHUNK)


# ---------------------------------------------------------------------------
# Step 2 — bulk build (reports + diff_points)
# ---------------------------------------------------------------------------


def test_build_creates_expected_nodes_and_edges(sample_graph: CitationGraph):
    # 3 reports + 6 chunks + 2 diff_points = 11 nodes
    assert sample_graph.node_count == 11
    # Edges: 6 report->chunk contains + 8 forward (DP->provenance) + 8 reverse
    # edges (added in T22 so predecessors(DP) is non-empty) = 22.
    assert sample_graph.edge_count == 22


def test_node_kind_counts_match(sample_graph: CitationGraph):
    counts = sample_graph._node_kind_counts()  # noqa: SLF001
    assert counts["report"] == 3
    assert counts["chunk"] == 6
    assert counts["diff_point"] == 2


def test_diff_point_id_is_stable():
    dp = _diff_point(
        "FPG",
        5.2,
        6.5,
        prev_report="ACC-2024-001",
        curr_report="ACC-2024-031",
        prev_chunk="r1-c1",
        curr_chunk="r2-c1",
    )
    id1 = diff_point_id_for(dp)
    # Re-derive → identical.
    id2 = diff_point_id_for(dp)
    assert id1 == id2
    assert id1.startswith("dp:FPG:")
    assert "ACC-2024-001" in id1 and "ACC-2024-031" in id1


def test_diff_point_id_falls_back_to_hash_when_provenance_missing():
    dp = _diff_point(
        "FPG",
        5.2,
        6.5,
        prev_report="",
        curr_report="",
    )
    diff_id = diff_point_id_for(dp)
    assert diff_id.startswith("dp:hash:")


def test_build_skips_dp_with_missing_provenance_node():
    """A diff_point referencing a report that isn't present should be
    silently skipped (debug log), not raise.
    """
    r1 = _report(
        "ACC-OK",
        _aware(2024, 1, 1),
        chunks=[_chunk("text", "FINDING", "ok-c1")],
    )
    dp_strange = _diff_point(
        "FPG",
        1.0,
        2.0,
        prev_report="ACC-DOES-NOT-EXIST",
        curr_report="ACC-OK",
        prev_chunk="absent-c",
        curr_chunk="ok-c1",
    )
    g = build_citation_graph([dp_strange], [r1])
    # The graph still has the report + its chunk.
    assert any(n.node_id == "report:ACC-OK" for n in g.iter_reports())
    # The DP node wasn't created (its endpoints were missing).
    assert sum(1 for _ in g.iter_diff_points()) == 0


# ---------------------------------------------------------------------------
# Step 3 — query_paths_to_chunk / query_paths_to_diff_point
# ---------------------------------------------------------------------------


def test_query_paths_to_chunk_finds_report_direct(sample_graph: CitationGraph):
    """query_paths_to_chunk for the report's chunk should at least return the
    report-direct edge.
    """
    paths = sample_graph.query_paths_to_chunk("chunk:r2-c1", max_paths=8, max_hops=6)
    assert len(paths) >= 1
    # First path should be report:r2-...
    found_report_direct = any(
        any(n.kind == NodeKind.REPORT for n in p.nodes) for p in paths
    )
    assert found_report_direct, "expected a report-direct path"


def test_query_paths_to_chunk_finds_diff_point_path(sample_graph: CitationGraph):
    """For chunk r2-c1, there must be a path starting at dp:<...> via curr_chunk."""
    paths = sample_graph.query_paths_to_chunk("chunk:r2-c1", max_paths=8, max_hops=6)
    # We expect at least one DP-anchored path (dp -> chunk via curr_chunk).
    dp_paths = [
        p for p in paths
        if any(n.kind == NodeKind.DIFF_POINT for n in p.nodes)
    ]
    assert dp_paths, "expected a DP-anchored citation path"
    # Each DP path has length 1 (dp -> chunk).
    assert all(p.length == 1 for p in dp_paths)


def test_query_paths_to_chunk_dedups(sample_graph: CitationGraph):
    paths = sample_graph.query_paths_to_chunk("chunk:r1-c1", max_paths=8, max_hops=6)
    # All returned paths must have unique node_id sequences.
    sigs = [tuple(n.node_id for n in p.nodes) for p in paths]
    assert len(set(sigs)) == len(sigs)


def test_query_paths_to_chunk_missing_returns_empty():
    g = CitationGraph()
    paths = g.query_paths_to_chunk("chunk:nope", max_paths=8, max_hops=6)
    assert paths == []


def test_query_paths_to_diff_point(sample_graph: CitationGraph):
    dp_id = diff_point_id_for(
        _diff_point(
            "FPG",
            5.2,
            6.5,
            prev_report="ACC-2024-001",
            curr_report="ACC-2024-031",
            prev_chunk="r1-c1",
            curr_chunk="r2-c1",
        )
    )
    paths = sample_graph.query_paths_to_diff_point(dp_id)
    # 4 incoming reverse-edges (prev/curr report, prev/curr chunk) → 4 paths.
    assert len(paths) == 4
    # Every path ends at the DP node.
    assert all(path.nodes[-1].node_id == dp_id for path in paths)
    # The *origin* nodes of each path are REPORT and CHUNK kinds.
    origins = {path.nodes[0].kind for path in paths}
    assert NodeKind.REPORT in origins
    assert NodeKind.CHUNK in origins


def test_query_chunks_for_diff_point():
    g = CitationGraph()
    r = _report("ACC-1", _aware(2024, 1, 1), chunks=[
        _chunk("a", "FINDING", "c1"),
        _chunk("b", "IMPRESSION", "c2"),
    ])
    dp = _diff_point(
        "HbA1c",
        6.0,
        7.0,
        prev_report="ACC-1",
        curr_report="ACC-1",
        prev_chunk="c1",
        curr_chunk="c2",
    )
    g.add_report(r)
    g.add_diff_point(dp)
    dp_id = diff_point_id_for(dp)
    chunks = g.query_chunks_for_diff_point(dp_id)
    assert "chunk:c1" in chunks
    assert "chunk:c2" in chunks


def test_query_reports_for_diff_point(sample_graph: CitationGraph):
    dp_id = diff_point_id_for(
        _diff_point(
            "FPG",
            5.2,
            6.5,
            prev_report="ACC-2024-001",
            curr_report="ACC-2024-031",
            prev_chunk="r1-c1",
            curr_chunk="r2-c1",
        )
    )
    reports = sample_graph.query_reports_for_diff_point(dp_id)
    assert "report:ACC-2024-001" in reports
    assert "report:ACC-2024-031" in reports


def test_query_paths_to_chunk_respects_max_hops(sample_graph: CitationGraph):
    paths = sample_graph.query_paths_to_chunk(
        "chunk:r1-c1", max_paths=64, max_hops=2
    )
    # All paths should be of length ≤ 2.
    for path in paths:
        assert path.length <= 2


# ---------------------------------------------------------------------------
# Step 4 — FastAPI routes
# ---------------------------------------------------------------------------


def _build_app_with_graph(graph: CitationGraph):
    """Build a FastAPI app with the citation graph pre-populated on state."""
    from mcc.api.main import create_app

    app = create_app()
    app.state.citation_graph = graph
    app.state.reports_by_patient = {"P001": []}
    app.state.diff_points_by_patient = {"P001": []}
    return app


def test_api_citation_health_reports_graph_status(sample_graph: CitationGraph):
    app = _build_app_with_graph(sample_graph)
    client = TestClient(app)
    r = client.get("/citation/health")
    assert r.status_code == 200
    body = r.json()
    assert body["graph_populated"] is True
    assert body["graph_node_count"] == sample_graph.node_count
    assert body["disclaimer"] == DISCLAIMER_TEXT
    assert body["watermark"] == WATERMARK_VALUE


def test_api_citation_chunk_returns_paths(sample_graph: CitationGraph):
    app = _build_app_with_graph(sample_graph)
    client = TestClient(app)
    r = client.get("/citation/chunk/r2-c1")
    assert r.status_code == 200
    body = r.json()
    assert body["chunk_id"] == "chunk:r2-c1"
    assert body["path_count"] >= 1
    assert isinstance(body["paths"], list)
    assert body["disclaimer"] == DISCLAIMER_TEXT


def test_api_citation_chunk_404_when_not_found(sample_graph: CitationGraph):
    app = _build_app_with_graph(sample_graph)
    client = TestClient(app)
    r = client.get("/citation/chunk/does-not-exist")
    assert r.status_code == 404
    body = r.json()
    # Error envelope wraps the body detail.
    inner = body.get("error") or body.get("detail", {}).get("error")
    assert inner == "chunk_not_found"


def test_api_citation_diff_returns_provenance(sample_graph: CitationGraph):
    app = _build_app_with_graph(sample_graph)
    client = TestClient(app)
    dp_id = diff_point_id_for(
        _diff_point(
            "FPG",
            5.2,
            6.5,
            prev_report="ACC-2024-001",
            curr_report="ACC-2024-031",
            prev_chunk="r1-c1",
            curr_chunk="r2-c1",
        )
    )
    r = client.get(f"/citation/diff/{dp_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["diff_point_id"] == dp_id
    assert body["path_count"] >= 4  # prev/curr report + prev/curr chunk
    assert "report:ACC-2024-001" in body["report_ids"]
    assert "chunk:r2-c1" in body["chunk_ids"]


def test_api_citation_graph_dump_returns_summary(sample_graph: CitationGraph):
    app = _build_app_with_graph(sample_graph)
    client = TestClient(app)
    r = client.get("/citation/graph")
    assert r.status_code == 200
    body = r.json()
    assert body["node_count"] == sample_graph.node_count
    assert body["edge_count"] == sample_graph.edge_count
    assert body["node_kind_counts"]["report"] == 3
    assert isinstance(body["nodes"], list)


def test_api_citation_graph_503_when_unavailable():
    from mcc.api.main import create_app

    # Disable lifespan warmup & override the state to ensure the graph is empty
    # and ``reports_by_patient`` is also empty.
    import os

    os.environ["MCC_DISABLE_LIFESPAN_WARMUP"] = "1"
    app = create_app()
    app.state.reports_by_patient = {}
    app.state.diff_points_by_patient = {}
    client = TestClient(app)
    r = client.get("/citation/graph")
    assert r.status_code == 503
    inner = r.json().get("error") or r.json().get("detail", {}).get("error")
    assert inner == "citation_graph_unavailable"


# ---------------------------------------------------------------------------
# Step 5 — CLI
# ---------------------------------------------------------------------------


def test_cli_citation_help():
    runner = CliRunner()
    result = runner.invoke(citation_cli_app, ["--help"])
    assert result.exit_code == 0
    assert "build" in result.output
    assert "path-to-chunk" in result.output
    assert "path-to-dp" in result.output
    assert "stats" in result.output


def test_cli_citation_build_and_path_to_chunk(tmp_path: Path):
    from mcc.cli.main import app as mcc_app

    reports_payload = [
        {
            "accession_no": "ACC-001",
            "patient_id": "P1",
            "source_kind": "LIS_HL7",
            "items": [],
            "text_chunks": [
                {"text": "hello", "section": "FINDING", "chunk_id": "c1"},
                {"text": "world", "section": "IMPRESSION", "chunk_id": "c2"},
            ],
        },
        {
            "accession_no": "ACC-002",
            "patient_id": "P1",
            "source_kind": "LIS_HL7",
            "items": [],
            "text_chunks": [
                {"text": "next finding", "section": "FINDING", "chunk_id": "c3"},
            ],
        },
    ]
    dps_payload = [
        {
            "item_name": "FPG",
            "prev_value": 5.0,
            "curr_value": 6.0,
            "delta": 1.0,
            "abs_delta": 1.0,
            "value_axis": "mmol/L",
            "status": "OK",
            "is_abnormal_now": False,
            "abnormal_flag_change": True,
            "evidence": {
                "prev_report_id": "ACC-001",
                "curr_report_id": "ACC-002",
                "prev_chunk_id": "c1",
                "curr_chunk_id": "c3",
            },
        },
    ]
    reports_path = tmp_path / "reports.json"
    dps_path = tmp_path / "dps.json"
    out_path = tmp_path / "graph.json"
    reports_path.write_text(json.dumps(reports_payload), encoding="utf-8")
    dps_path.write_text(json.dumps(dps_payload), encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        mcc_app,
        [
            "citation", "build",
            "--reports", str(reports_path),
            "--diff-points", str(dps_path),
            "--out", str(out_path),
            "--patient-id", "P1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_path.exists()

    # Now query a path-to-chunk.
    out_query = tmp_path / "paths.json"
    result = runner.invoke(
        mcc_app,
        [
            "citation", "path-to-chunk",
            "--graph", str(out_path),
            "--chunk-id", "c3",
            "--out", str(out_query),
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(out_query.read_text(encoding="utf-8"))
    assert payload["chunk_id"] == "chunk:c3"
    assert payload["path_count"] >= 1
    assert payload["disclaimer"] == DISCLAIMER_TEXT

    # path-to-dp via mcc cli (use a clearly fabricated dp id to validate envelope)
    out_dp = tmp_path / "dpaths.json"
    result = runner.invoke(
        mcc_app,
        [
            "citation", "path-to-dp",
            "--graph", str(out_path),
            "--diff-point-id", "FPG",
            "--out", str(out_dp),
        ],
    )
    payload = json.loads(out_dp.read_text(encoding="utf-8"))
    assert payload["disclaimer"] == DISCLAIMER_TEXT
    assert payload["watermark"] == WATERMARK_VALUE


def test_cli_citation_stats(tmp_path: Path):
    from mcc.cli.main import app as mcc_app
    out_path = tmp_path / "graph.json"
    reports_payload = [{
        "accession_no": "ACC-1",
        "patient_id": "P1",
        "source_kind": "LIS_HL7",
        "items": [],
        "text_chunks": [
            {"text": "x", "section": "FINDING", "chunk_id": "c1"},
        ],
    }]
    reports_path = tmp_path / "reports.json"
    reports_path.write_text(json.dumps(reports_payload), encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(
        mcc_app,
        [
            "citation", "build",
            "--reports", str(reports_path),
            "--out", str(out_path),
        ],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        mcc_app,
        ["citation", "stats", "--graph", str(out_path)],
    )
    assert result.exit_code == 0, result.output
    assert "nodes:" in result.output
    assert "edges:" in result.output
    assert DISCLAIMER_TEXT in result.output


class _DummyDP:
    """Adapter used only by the CLI test that derives dp_id."""

    def __init__(self, item_name: str, prev: str, curr: str):
        self.item_name = item_name
        self.evidence = type("E", (), {})()
        self.evidence.prev_report_id = prev
        self.evidence.curr_report_id = curr
        self.evidence.prev_chunk_id = None
        self.evidence.curr_chunk_id = None
        self.evidence.prev_item_sub_id = None
        self.evidence.curr_item_sub_id = None


# ---------------------------------------------------------------------------
# Step 6 — evidence export integration
# ---------------------------------------------------------------------------


def test_evidence_export_contains_citation_graph_json(tmp_path: Path):
    chain = AuditChain(log_dir=tmp_path / "audit")
    # Append one event so the chain isn't empty.
    from mcc.audit.audit_event import make_query_event

    chain.append(
        make_query_event(
            event_id="ev-001",
            patient_id="P001",
            query_text="近三年空腹血糖",
            user_id="r1",
            session_id="sess-001",
        )
    )

    r1 = _report(
        "ACC-A", _aware(2024, 1, 1),
        chunks=[_chunk("a", "FINDING", "ca1")],
    )
    r2 = _report(
        "ACC-B", _aware(2024, 7, 1),
        chunks=[_chunk("b", "FINDING", "cb1")],
    )
    dp = _diff_point(
        "FPG", 5.0, 6.0,
        prev_report="ACC-A", curr_report="ACC-B",
        prev_chunk="ca1", curr_chunk="cb1",
    )
    graph = build_citation_graph([dp], [r1, r2])

    out_zip = tmp_path / "evidence.zip"
    from mcc.audit.evidence_export import export_evidence

    export_evidence(
        "P001",
        out_zip,
        chain=chain,
        diff_points=[{"a": 1}],
        reports=[r1, r2],
        citation_graph=graph,
    )
    assert out_zip.exists()
    with zipfile.ZipFile(out_zip) as zf:
        names = zf.namelist()
        assert "citation_graph.json" in names
        cg = json.loads(zf.read("citation_graph.json"))
        assert cg["format"] == "citation_graph_jsonld_v1"
        assert cg["graph"]["summary"]["node_count"] >= 4
        assert cg["disclaimer"] == DISCLAIMER_TEXT
        # Also check manifest contains citation_graph summary block.
        manifest = json.loads(zf.read("manifest.json"))
        assert "citation_graph" in manifest
        assert manifest["citation_graph"]["node_count"] >= 4


def test_evidence_export_no_graph_writes_placeholder(tmp_path: Path):
    chain = AuditChain(log_dir=tmp_path / "audit")
    out_zip = tmp_path / "evidence.zip"
    from mcc.audit.evidence_export import export_evidence

    export_evidence("P002", out_zip, chain=chain)
    with zipfile.ZipFile(out_zip) as zf:
        cg = json.loads(zf.read("citation_graph.json"))
        assert "note" in cg


# ---------------------------------------------------------------------------
# Step 7 — JSON-LD export shape
# ---------------------------------------------------------------------------


def test_to_jsonld_has_required_fields(sample_graph: CitationGraph):
    out = sample_graph.to_jsonld()
    assert "@context" in out
    assert "@graph" in out
    assert "@relations" in out
    assert "summary" in out
    # Every node should have @id and @type.
    for entry in out["@graph"]:
        assert "@id" in entry
        assert "@type" in entry
    # Relations group entries by enum *value* (e.g. 'dp_curr_report').
    rels = out["@relations"]
    assert "report_contains_chunk" in rels
    assert "dp_curr_report" in rels


def test_to_dict_excludes_payloads_when_requested(sample_graph: CitationGraph):
    out_with = sample_graph.to_dict(include_payloads=True)
    out_without = sample_graph.to_dict(include_payloads=False)
    # Same counts.
    assert out_with["node_count"] == out_without["node_count"]
    # At least one node in the full version has a non-empty payload.
    assert any(
        n.get("payload") for n in out_with["nodes"]
    ), "expected at least one node with non-empty payload"
    # Without payloads, every node payload/metadata should be empty dicts.
    for node in out_without["nodes"]:
        assert node.get("payload") in ({}, None)
        assert node.get("metadata") in ({}, None)


def test_to_dict_node_kind_counts(sample_graph: CitationGraph):
    out = sample_graph.to_dict()
    assert out["node_kind_counts"]["report"] == 3
    assert out["node_kind_counts"]["chunk"] == 6
    assert out["node_kind_counts"]["diff_point"] == 2


# ---------------------------------------------------------------------------
# Misc edge cases
# ---------------------------------------------------------------------------


def test_shortest_path_unreachable_returns_none(sample_graph: CitationGraph):
    g = CitationGraph()
    g.add_node("a", NodeKind.CHUNK)
    g.add_node("b", NodeKind.CHUNK)
    p = g.shortest_path("a", "b")
    assert p is None


def test_shortest_path_self_to_self():
    g = CitationGraph()
    g.add_node("x", NodeKind.CHUNK)
    p = g.shortest_path("x", "x")
    assert p is not None
    assert p.length == 0
    assert p.nodes[0].node_id == "x"


def test_shortest_path_nonexistent_nodes():
    g = CitationGraph()
    assert g.shortest_path("missing-a", "missing-b") is None


def test_all_paths_bounded():
    g = CitationGraph()
    # A triangle: a->b->c->a
    g.add_node("a", NodeKind.CHUNK)
    g.add_node("b", NodeKind.CHUNK)
    g.add_node("c", NodeKind.CHUNK)
    g.add_edge("a", "b", EdgeKind.REPORT_CONTAINS_CHUNK, require_nodes=False)
    g.add_edge("b", "c", EdgeKind.REPORT_CONTAINS_CHUNK, require_nodes=False)
    g.add_edge("c", "a", EdgeKind.REPORT_CONTAINS_CHUNK, require_nodes=False)
    paths = g.all_paths("a", "c", max_paths=8, max_hops=4)
    assert paths  # at least one
    for p in paths:
        # Simple-path guarantee: no repeated node ids.
        ids = [n.node_id for n in p.nodes]
        assert len(ids) == len(set(ids))
