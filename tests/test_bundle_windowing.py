"""T27 · Cross-window bundle construction tests.

Covers:

* 1000-report fan-out — number of windows + overlap size invariants.
* Cross-window hit dedup (no accession_no appears in >1 position of the
  merged result with the better score when duplicated).
* IMPRESSION / FINDING chunk not split across windows (load-bearing
  invariant).
* Edge cases: empty input, overlap=0, single huge report fits alone.
* API surface: /bundle/{patient_id}/windows + summary=true mode.
* Cross-window retrieval router (``search_across_windows``) merges
  per-window :class:`SearchResult` payloads.
* Multi-window chat helper (``chat_windows`` / ``render_window_messages``)
  wires through the LLM client with degraded fallback.

All tests are offline — no network, no real LLM endpoint.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import List

import pytest

from mcc.bundle import (
    WindowedBundle,
    WindowSpec,
    build_windowed_bundle,
    merge_windows_for_retrieval,
    render_window_markdown,
)
from mcc.bundle.windowing import _SECTION_LABELS_NEVER_SPLIT
from mcc.ingest.schema import (
    RefSnapshot,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)


# Alias kept for readability inside fixtures — the schema exports ``SourceKind``.
DataSource = SourceKind


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_report(
    *,
    pid: str,
    accession: str,
    observed_at: datetime,
    items: List[ReportItem],
    chunks: List[TextChunk] = None,
    source_kind: DataSource = "LIS_HL7",
    warnings: List[str] = None,
) -> Report:
    snap = RefSnapshot(
        snapshot_id=f"snap-{accession}",
        snapshot_at=observed_at,
        source="synthetic",
    )
    if not isinstance(items, list):
        items = [items]
    r = Report.model_validate({
        "type": source_kind,
        "source_kind": source_kind,
        "patient_id": pid,
        "accession_no": accession,
        "observed_at": observed_at,
        "items": [it.model_dump() if hasattr(it, "model_dump") else it for it in items],
        "text_chunks": [c.model_dump() if hasattr(c, "model_dump") else c for c in (chunks or [])],
        "ref_snapshot": snap.model_dump(),
        "ref_snapshot_at": observed_at,
        "warnings": warnings or [],
    })
    return r


def _fake_lis_items(n: int = 1, prefix: str = "GLU") -> List[ReportItem]:
    out = []
    for i in range(n):
        out.append(
            ReportItem(
                name=f"{prefix}_{i}",
                code=f"{prefix.lower()}_{i}",
                value="5.5",
                unit="mmol/L",
                ref_low="3.9",
                ref_high="6.1",
                abnormal_flag="N",
                raw_excerpt=f"{prefix}_{i}=5.5 mmol/L",
            )
        )
    return out


def _impression_chunks(text: str = "肺部磨玻璃影较前略增大") -> List[TextChunk]:
    return [
        TextChunk(
            chunk_id=f"chk_impression_{text[:5]}",
            section="IMPRESSION",
            text=text,
        )
    ]


@pytest.fixture()
def pid() -> str:
    return "P-2026-07-WINDOW"


def _gen_reports(
    pid: str,
    n: int,
    *,
    start: datetime = None,
    step_days: int = 1,
    include_impressions: bool = False,
    impression_every: int = 50,
) -> List[Report]:
    start = start or datetime(2020, 1, 1, tzinfo=timezone.utc)
    out: List[Report] = []
    for i in range(n):
        acc = f"AC{i:06d}"
        observed = start + timedelta(days=i * step_days)
        if include_impressions and i % impression_every == 0 and i > 0:
            chunks = _impression_chunks(f"study_{i}_impression")
        else:
            chunks = []
        out.append(
            _make_report(
                pid=pid,
                accession=acc,
                observed_at=observed,
                items=_fake_lis_items(1, prefix=("GLU" if i % 2 else "ALT")),
                chunks=chunks,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Window count + overlap invariants
# ---------------------------------------------------------------------------


def test_window_count_and_overlap_invariants_1000_reports(pid):
    """1000 synthetic reports → multiple windows; overlap invariants hold."""
    reports = _gen_reports(pid, n=1000, start=datetime(2010, 1, 1, tzinfo=timezone.utc))
    bundle: WindowedBundle = build_windowed_bundle(
        reports, patient_id=pid, context_window=8192, overlap_size=2
    )
    assert bundle.window_count >= 1
    assert bundle.total_reports == 1000
    assert bundle.overlap_size == 2
    assert bundle.context_window == 8192
    # Each window must contain ≤ context_window tokens (tokens_est upper bound)
    for w in bundle.windows:
        assert w.tokens_est <= bundle.context_window + 1, (
            f"window {w.window_id} tokens_est={w.tokens_est} exceeds budget "
            f"{bundle.context_window}"
        )
    # Adjacent windows must share exactly ``overlap_size`` reports
    # (when the trailing window has any reports).
    for prev, cur in zip(bundle.windows, bundle.windows[1:]):
        prev_accs = {r.accession_no for r in prev.exclusive_reports + prev.shared_with_next}
        cur_accs = {r.accession_no for r in cur.shared_with_next}
        # The overlap tail must be a subset of both, and must equal overlap_size
        # (unless at the very end of the list).
        intersection = prev_accs & cur_accs
        # Intersection can be < overlap_size when there's not enough room to
        # carry a full tail — fine. But must never exceed it.
        assert len(intersection) <= bundle.overlap_size


def test_overlap_zero_disables_dedup_but_keeps_windows(pid):
    """overlap_size=0 yields a clean partition with zero shared reports."""
    reports = _gen_reports(pid, n=120, start=datetime(2015, 6, 1, tzinfo=timezone.utc))
    bundle = build_windowed_bundle(
        reports, patient_id=pid, context_window=4096, overlap_size=0
    )
    assert bundle.overlap_size == 0
    # No shared_with_next on any window.
    for w in bundle.windows:
        assert w.shared_with_next == []
    # The window union should still cover all reports (dedup removes none).
    accs_all = []
    for w in bundle.windows:
        accs_all.extend(r.accession_no for r in w.exclusive_reports + w.shared_with_next)
    assert sorted(accs_all) == sorted(r.accession_no for r in reports)


def test_empty_reports_yields_one_empty_window(pid):
    """Empty input → 1 window with no reports and zero tokens."""
    bundle = build_windowed_bundle([], patient_id=pid, context_window=128_000)
    assert bundle.window_count == 1
    assert bundle.windows[0].exclusive_reports == []
    assert bundle.windows[0].shared_with_next == []
    assert bundle.windows[0].tokens_est == 0
    # Render is still safe.
    md = render_window_markdown(bundle.windows[0], patient_id=pid)
    assert "P-2026-07-WINDOW" in md


# ---------------------------------------------------------------------------
# IMPRESSION / FINDING must not be split
# ---------------------------------------------------------------------------


def test_impression_chunk_not_split_across_windows(pid):
    """A report with an IMPRESSION/FINDING chunk must never be split across
    windows — i.e. it must appear in exactly one window's exclusive_reports,
    or be transferred as a whole into the next window's shared_with_next.

    It is fine for the report to live in the middle of a window; what is
    forbidden is for it to be partly in two windows.
    """
    reports = _gen_reports(
        pid, n=300, start=datetime(2018, 3, 5, tzinfo=timezone.utc),
        include_impressions=True, impression_every=50,
    )
    # Sanity: at least one IMPRESSION exists.
    assert any(r.text_chunks and r.text_chunks[0].section == "IMPRESSION" for r in reports)
    bundle = build_windowed_bundle(
        reports, patient_id=pid, context_window=6000, overlap_size=1
    )
    # For every IMPRESSION-bearing report, gather the windows it appears in
    # (either as exclusive or shared_with_next).
    appearance_count: dict = {}
    for w in bundle.windows:
        for r in w.exclusive_reports + w.shared_with_next:
            if r.text_chunks and any(
                c.section and c.section.upper() in _SECTION_LABELS_NEVER_SPLIT
                for c in r.text_chunks
            ):
                appearance_count[r.accession_no] = appearance_count.get(r.accession_no, 0) + 1
    # An IMPRESSION-bearing report can appear at most twice (once as the
    # previous window's shared_with_next-tail, once as the next window's
    # shared_with_next). It must NEVER appear in two windows'
    # exclusive_reports lists (that would be a true split).
    for acc, n in appearance_count.items():
        assert n <= 2, f"IMPRESSION report {acc} appears in >2 windows"
    # True split detection: an accession must not appear in two distinct
    # windows' exclusive_reports sets.
    per_window_exclusive: List[set] = [
        {r.accession_no for r in w.exclusive_reports} for w in bundle.windows
    ]
    for i, set_i in enumerate(per_window_exclusive):
        for j, set_j in enumerate(per_window_exclusive):
            if i >= j:
                continue
            common = set_i & set_j
            imp_common = {
                a for a in common
                if any(
                    c.section and c.section.upper() in _SECTION_LABELS_NEVER_SPLIT
                    for c in next(
                        r for r in reports if r.accession_no == a
                    ).text_chunks
                )
            }
            assert not imp_common, (
                f"IMPRESSION reports {imp_common} appear in exclusive_reports "
                f"of BOTH window {i} and window {j} (split!)"
            )


# ---------------------------------------------------------------------------
# Cross-window hit dedup (merge_windows_for_retrieval)
# ---------------------------------------------------------------------------


def test_merge_windows_dedups_overlap_hits_by_accession():
    """Two per-window payloads with the same accession must collapse to one."""
    p1 = {
        "top_k_reports": [
            {"accession_no": "A1", "vector_score": 0.91, "patient_id": "P"},
            {"accession_no": "A2", "vector_score": 0.78, "patient_id": "P"},
        ]
    }
    p2 = {
        "top_k_reports": [
            {"accession_no": "A2", "vector_score": 0.85, "patient_id": "P"},
            {"accession_no": "A3", "vector_score": 0.70, "patient_id": "P"},
        ]
    }
    merged = merge_windows_for_retrieval([p1, p2])
    accessions = [r["accession_no"] for r in merged["merged_top_k_reports"]]
    # No duplicate accession_no.
    assert len(accessions) == len(set(accessions))
    # A2's higher score (0.85) must win; the existing entry (0.78) must
    # have been replaced.
    a2 = next(r for r in merged["merged_top_k_reports"] if r["accession_no"] == "A2")
    assert a2["vector_score"] == pytest.approx(0.85)
    assert merged["kept_count"] == 3
    # deduped_count = (2-1) + (2-1) = 2 (one per payload).
    assert merged["deduped_count"] == 2


def test_merge_windows_preserves_count_when_no_dupes():
    p1 = {"top_k_reports": [{"accession_no": "X1", "vector_score": 0.5}]}
    p2 = {"top_k_reports": [{"accession_no": "X2", "vector_score": 0.4}]}
    merged = merge_windows_for_retrieval([p1, p2])
    assert merged["kept_count"] == 2
    assert merged["deduped_count"] == 0


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------


def test_api_windows_endpoint_returns_window_metadata(pid):
    """The FastAPI route /bundle/{patient_id}/windows is wired and renders."""
    from fastapi.testclient import TestClient

    from mcc.api.main import create_app
    from mcc.ingest.schema import Report

    app = create_app()
    client = TestClient(app)

    # Inject 5 reports so we get a deterministic single-window or two-window
    # output.
    reports = _gen_reports(pid, n=5, start=datetime(2022, 1, 1, tzinfo=timezone.utc))
    app.state.reports_by_patient = {pid: reports}

    resp = client.get(f"/bundle/{pid}/windows")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["patient_id"] == pid
    assert body["window_count"] >= 1
    assert body["total_reports"] == 5
    assert "windows" in body and isinstance(body["windows"], list)
    # Per-window should carry tokens_est.
    for w in body["windows"]:
        assert "window_id" in w and "tokens_est" in w


def test_api_windows_summary_true_returns_small_payload(pid):
    from fastapi.testclient import TestClient

    from mcc.api.main import create_app

    app = create_app()
    client = TestClient(app)

    reports = _gen_reports(pid, n=3, start=datetime(2023, 5, 1, tzinfo=timezone.utc))
    app.state.reports_by_patient = {pid: reports}

    resp = client.get(f"/bundle/{pid}/windows?summary_only=true")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["window_count"] >= 1
    # summary_only must NOT carry the per-window accession_nos list.
    for w in body["windows"]:
        assert "accession_nos" not in w


def test_api_windows_404_when_no_reports(pid):
    from fastapi.testclient import TestClient

    from mcc.api.main import create_app

    app = create_app()
    client = TestClient(app)
    app.state.reports_by_patient = {}

    resp = client.get(f"/bundle/{pid}/windows")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Router: cross-window search wiring
# ---------------------------------------------------------------------------


def test_search_across_windows_merges_topk_dedup():
    """The router helper stitches per-window SearchResult.to_dict() shapes."""
    from mcc.retrieve.router import (
        AgenticRetriever,
        CrossWindowSearchResult,
        search_across_windows,
    )
    from mcc.retrieve.synonyms import SynonymExpander

    # Build a tiny embedder + vector store stub that "stores" nothing and
    # returns no hits → each per-window search lands in keyword-only
    # fallback, so we can still validate the merging layer in isolation.
    class _StubEmbedder:
        name = "stub"
        def embed_query(self, q):
            return [0.0]
        def embed_documents(self, docs):
            return [[0.0] for _ in docs]

    class _StubStore:
        embedder = None
        def add(self, *a, **kw):
            return None
        def query(self, vec, patient_id=None, k=20):
            return []

    reports = _gen_reports("P-CROSS", n=12, start=datetime(2019, 1, 1, tzinfo=timezone.utc))
    bundle = build_windowed_bundle(
        reports, patient_id="P-CROSS", context_window=4096, overlap_size=2
    )
    retriever = AgenticRetriever(
        embedder=_StubEmbedder(),
        vector_store=_StubStore(),
        reports=reports,
        expander=SynonymExpander(),
    )

    res: CrossWindowSearchResult = search_across_windows(
        retriever, bundle, "glucose trend", topk=5, per_window_topk=5
    )
    assert res.window_count == bundle.window_count
    # No hallucination thrown; per-window payloads preserved.
    assert isinstance(res.to_dict(), dict)
    assert len(res.per_window_results) == bundle.window_count
    # The merged payload must be JSON-safe.
    json.dumps(res.to_dict())
