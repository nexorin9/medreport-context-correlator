"""T35 · Model-upgrade snapshot regression tests.

Each snapshot under ``src/mcc/llm/snapshots/`` encodes one frozen
contract: ``query`` + ``reports`` + ``diff_points`` → expected structural
shape of the :class:`~mcc.llm.summarizer.SummarizerResult` /
:class:`~mcc.llm.summarizer.DegradedSummary` the LLM channel must produce.

The test exercises the **real** :class:`LlmSummarizer` against a VCR-style
mock transport (:func:`vcr_cassette_transport`) so the production code path
— prompt construction, JSON parsing, hallucination guard, disclaimer
injection — is exercised end-to-end.

Key design decisions
--------------------

* **Structural assertions only** — no token-literal checks, so a model
  upgrade that rephrases ``summary_text`` while keeping the contract is
  not a false-positive failure.
* **All snapshots always run** — there is no opt-in / opt-out so a
  silent regression cannot slip through CI.
* **Failure messages are self-explanatory** — the assertion message
  always names the snapshot_id and the specific contract that broke,
  so reviewers don't need to re-read the snapshot JSON to triage.

What this test is **not**
-------------------------

* It does NOT call a real SGLang / vLLM endpoint — that's the upgrade-
  check CLI's job (:mod:`mcc.llm.upgrade_check`).
* It does NOT verify prompt-template phrasing (that's the prompt-
  template's own tests' job); it verifies that whatever the LLM returned
  was shaped correctly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import httpx
import pytest

from mcc.llm.client import (
    LlmUnavailable,
    SglangClient,
    SglangClientConfig,
)
from mcc.llm.prompt_templates import (
    PROMPT_TEMPLATE_VERSION as DEFAULT_PROMPT_VERSION,
)
from mcc.llm.snapshots import (
    SNAPSHOTS_DIR,
    SnapshotExpectation,
    SnapshotLoadError,
    SnapshotRecord,
    list_snapshot_paths,
    load_all,
    load_snapshot,
)
from mcc.llm.summarizer import (
    DegradedSummary,
    LlmSummarizer,
    SummarizerResult,
)


# ---------------------------------------------------------------------------
# VCR-style cassette transport
# ---------------------------------------------------------------------------


def vcr_cassette_transport(
    response_payload: Optional[Dict[str, Any]],
) -> httpx.MockTransport:
    """Build a MockTransport that plays back one canned response.

    If ``response_payload`` is None the transport behaves as
    "endpoint unreachable" so tests can exercise the degraded path
    without writing a fake ``LlmUnavailable``.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if response_payload is None:
            return httpx.Response(
                503,
                content=json.dumps({"error": "cassette not loaded"}).encode("utf-8"),
                headers={"content-type": "application/json"},
            )
        body = {
            "id": "chatcmpl-snapshot-cassette",
            "object": "chat.completion",
            "model": "mock-snapshot",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(response_payload, ensure_ascii=False),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 96,
                "completion_tokens": 48,
                "total_tokens": 144,
            },
        }
        return httpx.Response(
            200,
            content=json.dumps(body).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    return httpx.MockTransport(handler)


def _client_for_snapshot(
    snapshot: SnapshotRecord,
) -> SglangClient:
    """Build a :class:`SglangClient` wired to the snapshot's cassette.

    ``force_degraded`` is False unless the snapshot explicitly opts in
    by setting ``expected.is_degraded_required`` AND providing no
    ``llm_response_simulated`` block.
    """
    payload = snapshot.llm_response_simulated
    cfg = SglangClientConfig(
        endpoint="http://mock-snapshot.local/v1",
        model_name="mock-llm",
        api_key="",
        timeout_s=2.0,
        max_retries=0,
        fallback_endpoint=None,
        force_degraded=False,
    )
    return SglangClient(
        config=cfg,
        transport=vcr_cassette_transport(payload),
    )


def _run_snapshot(snapshot: SnapshotRecord) -> Any:
    """Drive the summarizer end-to-end against the snapshot's cassette.

    Returns either a :class:`SummarizerResult` (happy path) or a
    :class:`DegradedSummary` (validation / LLM failure).
    """
    client = _client_for_snapshot(snapshot)
    summarizer = LlmSummarizer(client=client, response_format=None)
    reports = snapshot.reports()
    return summarizer.summarize_diff(
        query=snapshot.query,
        diff_points=list(snapshot.raw_diff_points),
        reports=reports,
        patient_id=snapshot.patient_id,
    )


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------


def _assert_field_names(
    result: Any,
    required: Iterable[str],
    snapshot_id: str,
) -> None:
    """Assert the result is a pydantic model exposing every required field.

    Both :class:`SummarizerResult` and :class:`DegradedSummary` are
    pydantic models (the latter is a dataclass with the same public
    surface, so we fall back to ``__dict__`` / ``__annotations__``).
    """
    cls = type(result)
    field_names: set = set()
    if hasattr(cls, "model_fields"):
        field_names = set(cls.model_fields.keys())
    else:
        field_names = set(getattr(result, "__annotations__", {}).keys())
    missing = set(required) - field_names
    assert not missing, (
        f"[{snapshot_id}] result is missing required fields: "
        f"{sorted(missing)}; "
        f"present fields: {sorted(field_names)}"
    )


def _summarizer_view(result: Any) -> Dict[str, Any]:
    """Project a result into the dict shape the assertions inspect.

    Works for both :class:`SummarizerResult` and :class:`DegradedSummary`.
    """
    if hasattr(result, "model_dump"):
        return result.model_dump()
    # DegradedSummary (dataclass) — manual projection
    findings = []
    for f in result.high_level_findings:
        if hasattr(f, "model_dump"):
            findings.append(f.model_dump())
        elif hasattr(f, "__dict__"):
            findings.append(dict(f.__dict__))
        else:
            findings.append(f)
    return {
        "summary_text": result.summary_text,
        "referenced_chunk_ids": list(result.referenced_chunk_ids),
        "high_level_findings": findings,
        "warnings": list(result.warnings),
        "notes": result.notes,
        "disclaimer": result.disclaimer,
        "watermark": result.watermark,
        "prompt_template_version": getattr(result, "prompt_template_version", None),
        "output_schema_version": getattr(result, "output_schema_version", None),
        "is_degraded": getattr(result, "is_degraded", False),
    }


def _assert_disclaimer_and_watermark(
    view: Dict[str, Any],
    expectation: SnapshotExpectation,
    snapshot_id: str,
) -> None:
    """Disclaimer + watermark double-gate (T31)."""
    assert view["watermark"] == expectation.watermark_must_equal, (
        f"[{snapshot_id}] watermark mismatch: got {view['watermark']!r} "
        f"expected {expectation.watermark_must_equal!r}"
    )
    assert expectation.disclaimer_must_contain in view["disclaimer"], (
        f"[{snapshot_id}] disclaimer must contain "
        f"{expectation.disclaimer_must_contain!r}; got {view['disclaimer']!r}"
    )


def _assert_referenced_chunk_ids(
    view: Dict[str, Any],
    expectation: SnapshotExpectation,
    real_chunks: Tuple[str, ...],
    snapshot_id: str,
) -> None:
    """Enforce referenced_chunk_ids invariants.

    Checks performed (any that are unconstrained by the expectation are
    skipped):

    * every expected-subset id is present (subset rule),
    * minimum-count rule,
    * "must be subset of real chunks" rule (hallucination guard).
    """
    referenced = list(view["referenced_chunk_ids"])
    real = set(real_chunks)

    if expectation.referenced_chunk_ids_must_equal is not None:
        assert sorted(referenced) == sorted(expectation.referenced_chunk_ids_must_equal), (
            f"[{snapshot_id}] referenced_chunk_ids mismatch: got {referenced!r}, "
            f"expected {list(expectation.referenced_chunk_ids_must_equal)!r}"
        )
    if expectation.referenced_chunk_ids_subset:
        missing = set(expectation.referenced_chunk_ids_subset) - set(referenced)
        assert not missing, (
            f"[{snapshot_id}] expected chunk_ids not referenced: "
            f"{sorted(missing)}; referenced={referenced}"
        )
    if expectation.referenced_chunk_ids_min_count:
        assert len(referenced) >= expectation.referenced_chunk_ids_min_count, (
            f"[{snapshot_id}] referenced_chunk_ids count too low: "
            f"{len(referenced)} < {expectation.referenced_chunk_ids_min_count}"
        )
    if expectation.referenced_chunk_ids_must_be_subset_of_real_chunks:
        hallucinated = [c for c in referenced if c not in real]
        assert not hallucinated, (
            f"[{snapshot_id}] referenced chunk_ids escape supplied set: "
            f"{hallucinated}; real chunks={sorted(real)}"
        )


def _assert_high_level_findings(
    view: Dict[str, Any],
    expectation: SnapshotExpectation,
    real_chunks: Tuple[str, ...],
    snapshot_id: str,
) -> None:
    findings = view["high_level_findings"]
    if expectation.high_level_findings_must_equal is not None:
        assert len(findings) == expectation.high_level_findings_must_equal, (
            f"[{snapshot_id}] high_level_findings count mismatch: "
            f"got {len(findings)}, expected {expectation.high_level_findings_must_equal}"
        )
    if expectation.high_level_findings_min_count:
        assert len(findings) >= expectation.high_level_findings_min_count, (
            f"[{snapshot_id}] high_level_findings count too low: "
            f"{len(findings)} < {expectation.high_level_findings_min_count}"
        )
    if expectation.supporting_chunk_ids_must_exist_in_reports:
        real = set(real_chunks)
        for idx, f in enumerate(findings):
            support = f.get("supporting_chunk_ids", []) if isinstance(f, dict) else []
            hallucinated = [c for c in support if c not in real]
            assert not hallucinated, (
                f"[{snapshot_id}] high_level_findings[{idx}] cites unknown "
                f"chunk_ids: {hallucinated}; real={sorted(real)}"
            )


def _assert_summary_text(
    view: Dict[str, Any],
    expectation: SnapshotExpectation,
    snapshot_id: str,
) -> None:
    if expectation.summary_text_must_be_string and not isinstance(view["summary_text"], str):
        pytest.fail(
            f"[{snapshot_id}] summary_text must be string, "
            f"got {type(view['summary_text']).__name__}"
        )
    text = view["summary_text"]
    if len(text) > expectation.summary_text_max_chars:
        pytest.fail(
            f"[{snapshot_id}] summary_text exceeds max chars: "
            f"{len(text)} > {expectation.summary_text_max_chars}"
        )
    if expectation.summary_text_must_equal is not None:
        assert text == expectation.summary_text_must_equal, (
            f"[{snapshot_id}] summary_text must equal "
            f"{expectation.summary_text_must_equal!r}, got {text!r}"
        )
    if expectation.summary_text_should_mention_diff and text:
        assert expectation.summary_text_should_mention_diff in text, (
            f"[{snapshot_id}] summary_text should mention "
            f"{expectation.summary_text_should_mention_diff!r}; got {text!r}"
        )


def _assert_warnings(
    view: Dict[str, Any],
    expectation: SnapshotExpectation,
    snapshot_id: str,
) -> None:
    warnings = list(view["warnings"])
    if expectation.warnings_min_count:
        assert len(warnings) >= expectation.warnings_min_count, (
            f"[{snapshot_id}] warnings count too low: "
            f"{len(warnings)} < {expectation.warnings_min_count}"
        )
    for needle in expectation.warnings_should_mention:
        assert any(needle in w for w in warnings), (
            f"[{snapshot_id}] warnings should mention {needle!r}; "
            f"got {warnings}"
        )
    for needle in expectation.warnings_must_contain:
        assert any(needle in w for w in warnings), (
            f"[{snapshot_id}] warnings must contain {needle!r}; got {warnings}"
        )


def _assert_notes(
    view: Dict[str, Any],
    expectation: SnapshotExpectation,
    snapshot_id: str,
) -> None:
    if expectation.notes_must_contain is None:
        return
    notes = str(view.get("notes") or "")
    assert expectation.notes_must_contain in notes, (
        f"[{snapshot_id}] notes must contain "
        f"{expectation.notes_must_contain!r}; got {notes!r}"
    )


def _assert_degraded(
    view: Dict[str, Any],
    expectation: SnapshotExpectation,
    snapshot_id: str,
) -> None:
    is_degraded = bool(view.get("is_degraded"))
    if expectation.is_degraded_required:
        assert is_degraded, (
            f"[{snapshot_id}] expected degraded (is_degraded=True), got non-degraded"
        )
    elif (
        not expectation.is_degraded_required
        and not expectation.is_degraded_allowed
        and is_degraded
    ):
        # By default snapshots must produce a non-degraded result unless
        # explicitly allowed (so accidental LLM-down doesn't silently pass).
        warnings = view.get("warnings") or []
        pytest.fail(
            f"[{snapshot_id}] snapshot produced degraded result but "
            f"is_degraded_allowed=False; warnings={warnings}"
        )
    if (
        expectation.degraded_reason_if_present_should_match
        and is_degraded
        and view.get("notes")
    ):
        # The reason code lives in notes as `reason=<code>`.
        notes = str(view["notes"])
        assert (
            expectation.degraded_reason_if_present_should_match in notes
        ), (
            f"[{snapshot_id}] degraded reason mismatch: notes must contain "
            f"{expectation.degraded_reason_if_present_should_match!r}; "
            f"got {notes!r}"
        )


# ---------------------------------------------------------------------------
# Snapshot loader sanity
# ---------------------------------------------------------------------------


def test_snapshots_directory_is_non_empty() -> None:
    """There must be at least 5 snapshot files on disk (T35 hard requirement)."""
    paths = list_snapshot_paths()
    assert len(paths) >= 5, (
        f"expected ≥5 snapshots under {SNAPSHOTS_DIR}, found {len(paths)}: "
        f"{[p.name for p in paths]}"
    )


def test_load_all_succeeds() -> None:
    """load_all() must parse every file without errors."""
    records = load_all()
    assert len(records) >= 5
    for rec in records:
        assert rec.snapshot_id
        assert rec.prompt_template_version == DEFAULT_PROMPT_VERSION, (
            f"snapshot {rec.snapshot_id!r} declares "
            f"prompt_template_version={rec.prompt_template_version!r}; "
            f"current code defaults to {DEFAULT_PROMPT_VERSION!r}"
        )


def test_load_snapshot_raises_on_missing_field(tmp_path) -> None:
    """Malformed JSON should raise SnapshotLoadError, not silently coerce."""
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"snapshot_id": "x"}), encoding="utf-8")
    with pytest.raises(SnapshotLoadError):
        load_snapshot(bad)


# ---------------------------------------------------------------------------
# Per-snapshot regression assertions
# ---------------------------------------------------------------------------


def _run_and_assert_one(snapshot: SnapshotRecord) -> None:
    """Run one snapshot through the summarizer and enforce its contract."""
    result = _run_snapshot(snapshot)
    view = _summarizer_view(result)
    expectation = snapshot.expectation
    sid = snapshot.snapshot_id

    _assert_field_names(result, expectation.schema_required_fields, sid)
    _assert_disclaimer_and_watermark(view, expectation, sid)
    _assert_summary_text(view, expectation, sid)
    _assert_referenced_chunk_ids(
        view, expectation, snapshot.real_chunk_ids(), sid
    )
    _assert_high_level_findings(view, expectation, snapshot.real_chunk_ids(), sid)
    _assert_warnings(view, expectation, sid)
    _assert_notes(view, expectation, sid)
    _assert_degraded(view, expectation, sid)


# Build per-snapshot test functions so pytest's test IDs are descriptive
# (``test_snapshot_v1_basic_summary`` etc.) — this makes CI output
# self-documenting and easier to triage when one snapshot fails.


def _build_per_snapshot_test(snapshot: SnapshotRecord):
    def _test_one() -> None:
        _run_and_assert_one(snapshot)

    _test_one.__name__ = f"test_snapshot_{snapshot.snapshot_id}"
    _test_one.__doc__ = (
        f"Regression test for snapshot {snapshot.snapshot_id!r}: "
        f"{snapshot.description}"
    )
    return _test_one


# Discover all snapshots at import time and inject one test per snapshot.
_LOADED_SNAPSHOTS = load_all()
for _rec in _LOADED_SNAPSHOTS:
    _test_fn = _build_per_snapshot_test(_rec)
    globals()[_test_fn.__name__] = _test_fn


# ---------------------------------------------------------------------------
# Bulk invariants — exercise things that are easy to forget per-snapshot
# ---------------------------------------------------------------------------


def test_all_snapshots_share_prompt_template_version_with_code_default() -> None:
    """A snapshot pinned to v0.9.0 cannot suddenly pass against v1.0.0 code."""
    records = load_all()
    for rec in records:
        assert rec.prompt_template_version == DEFAULT_PROMPT_VERSION, (
            f"snapshot {rec.snapshot_id} pinned to "
            f"{rec.prompt_template_version!r} but current code defaults to "
            f"{DEFAULT_PROMPT_VERSION!r}; either bump the snapshot or roll "
            f"back the prompt template"
        )


def test_all_snapshots_have_real_chunk_ids_set_nonempty() -> None:
    """Sanity: every snapshot should carry ≥1 real chunk_id."""
    records = load_all()
    for rec in records:
        assert rec.real_chunk_ids(), (
            f"snapshot {rec.snapshot_id!r} has no real chunk_ids in its "
            f"reports; the regression test cannot enforce the hallucination "
            f"guard without a non-empty real set"
        )


def test_snapshot_expectation_supports_all_documented_fields() -> None:
    """SnapshotExpectation.from_dict should not silently drop unknown keys.

    Drift here would mean a snapshot author added a new field the loader
    ignores — the regression test would silently weaken.
    """
    sample = {
        "schema_required_fields": ["summary_text"],
        "referenced_chunk_ids_subset": ["c1"],
        "referenced_chunk_ids_min_count": 1,
        "referenced_chunk_ids_must_be_subset_of_real_chunks": True,
        "high_level_findings_min_count": 1,
        "summary_text_max_chars": 800,
        "summary_text_must_be_string": True,
        "watermark_must_equal": "ai_summary=true",
        "disclaimer_must_contain": "不构成诊断建议",
        "warnings_min_count": 1,
        "warnings_should_mention": ["参考范围"],
        "notes_must_contain": "基因",
        "summary_text_must_equal": "",
        "summary_text_should_mention_diff": "增大",
        "summary_text_should_not_hard_code_current_ref": True,
        "referenced_chunk_ids_must_equal": ["c1"],
        "high_level_findings_must_equal": 1,
        "is_degraded_allowed": False,
        "is_degraded_required": False,
        "degraded_reason_if_present_should_match": "validation_failed",
        "supporting_chunk_ids_must_exist_in_reports": True,
        "real_chunk_ids": ["c1"],
        "invalid_chunk_ids_detected": ["c2"],
        "warnings_must_contain": ["未在原报告"],
    }
    exp = SnapshotExpectation.from_dict(sample)
    # Round-trip every field through the dataclass.
    for key, val in sample.items():
        attr = key
        if not hasattr(exp, attr):
            pytest.fail(f"SnapshotExpectation is missing field {attr!r}")
        got = getattr(exp, attr)
        if isinstance(val, list):
            assert list(got) == val, f"{attr} mismatch: {got!r} vs {val!r}"
        else:
            assert got == val, f"{attr} mismatch: {got!r} vs {val!r}"


def test_snapshot_loader_unaffected_by_extra_unknown_keys() -> None:
    """Snapshot authors should be able to add custom keys without breaking CI."""
    import tempfile

    payload = {
        "snapshot_id": "v1_custom_keys",
        "description": "extra-keys snapshot",
        "prompt_template_version": "v1.0.0",
        "output_schema_version": "v1.0.0",
        "expected_token_usage": 64,
        "query": "test",
        "patient_id": "P-X",
        "reports": [],
        "expected": {"watermark_must_equal": "ai_summary=true"},
        # Custom (non-loader-recognized) keys:
        "reviewer_note": "smoke check",
        "ticket_id": "OPS-999",
    }
    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    ) as fh:
        json.dump(payload, fh, ensure_ascii=False)
        path = Path(fh.name)
    try:
        rec = load_snapshot(path)
        assert rec.snapshot_id == "v1_custom_keys"
        assert rec.expectation.watermark_must_equal == "ai_summary=true"
    finally:
        path.unlink(missing_ok=True)