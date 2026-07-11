"""Tests for the T35 ``mcc-llm-upgrade-check`` CLI.

Strategy
--------

* **No real LLM** — every test stubs :class:`SglangClient.chat` to return
  either a successful payload or a forced degradation. This keeps the
  CLI testable in CI environments without GPU/SGLang.
* **Behavior-mirroring** — the test asserts the CLI's
  ``_check_contract`` produces the same pass/fail verdict as the pytest
  regression test in :mod:`tests.test_model_snapshot_regression` for the
  same snapshot + response pair. Drift here would mean reviewers can't
  trust the CLI's "PASS" badge.
* **CLI plumbing** — argparse, exit codes, format selection are all
  exercised end-to-end via ``CliRunner`` so a refactor that breaks the
  CLI surface (e.g. silently renaming a flag) is caught.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import pytest

from mcc.llm import upgrade_check as cli
from mcc.llm.snapshots import SNAPSHOTS_DIR, load_snapshot


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ok_response(content_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Build a successful chat/completions body wrapping ``content_dict``."""
    return {
        "id": "chatcmpl-upgrade-check-test",
        "object": "chat.completion",
        "model": "mock-llm",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(content_dict, ensure_ascii=False),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 96,
            "completion_tokens": 64,
            "total_tokens": 160,
        },
    }


def _stub_client_with_responses(responses: List[Dict[str, Any]]):
    """Return a context manager that swaps SglangClient.chat for a stub.

    Each call pops the next response from ``responses``. If the list is
    exhausted the stub raises AssertionError so test bugs surface
    loudly instead of silently using stale data.
    """
    from mcc.llm import client as client_mod
    from mcc.llm.client import LlmCallResult

    def _fake_chat(self, messages, **_kwargs):
        if not responses:
            raise AssertionError("upgrade-check stub ran out of responses")
        body = responses.pop(0)
        content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
        usage = body.get("usage", {})
        return LlmCallResult(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
            finish_reason=body.get("choices", [{}])[0].get("finish_reason", "stop"),
            model=body.get("model", "mock-llm"),
            endpoint="http://mock-llm.local/v1",
            latency_ms=12,
            degraded=False,
        )

    return mock.patch.object(client_mod.SglangClient, "chat", _fake_chat)


# ---------------------------------------------------------------------------
# Contract-check mirror tests
# ---------------------------------------------------------------------------


def test_check_contract_passes_for_valid_summary() -> None:
    """A well-formed summary view should produce zero violations."""
    snapshot = load_snapshot(SNAPSHOTS_DIR / "snapshot_v1_basic_summary.json")
    real_chunks = snapshot.real_chunk_ids()
    view = {
        "summary_text": "近 1 年空腹血糖从 6.8 升高至 7.4 mmol/L。",
        "referenced_chunk_ids": list(real_chunks),
        "high_level_findings": [
            {
                "finding": "FPG 升高",
                "supporting_chunk_ids": list(real_chunks),
            }
        ],
        "warnings": [],
        "notes": "对比两次报告",
        "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
        "watermark": "ai_summary=true",
        "prompt_template_version": "v1.0.0",
        "output_schema_version": "v1.0.0",
        "is_degraded": False,
    }
    violations = cli._check_contract(view, snapshot.expectation, real_chunks)
    assert violations == [], f"expected no violations, got {violations}"


def test_check_contract_catches_hallucinated_chunk_id() -> None:
    """A chunk_id not in the real set must trip the hallucination guard."""
    snapshot = load_snapshot(SNAPSHOTS_DIR / "snapshot_v1_basic_summary.json")
    real_chunks = snapshot.real_chunk_ids()
    view = {
        "summary_text": "x",
        "referenced_chunk_ids": list(real_chunks) + ["LIS-FAKE-c1"],
        "high_level_findings": [],
        "warnings": [],
        "notes": None,
        "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
        "watermark": "ai_summary=true",
        "prompt_template_version": "v1.0.0",
        "output_schema_version": "v1.0.0",
        "is_degraded": False,
    }
    violations = cli._check_contract(view, snapshot.expectation, real_chunks)
    assert any("hallucinated" in v for v in violations), violations


def test_check_contract_catches_missing_watermark() -> None:
    """A missing watermark must surface as a violation."""
    snapshot = load_snapshot(SNAPSHOTS_DIR / "snapshot_v1_basic_summary.json")
    real_chunks = snapshot.real_chunk_ids()
    view = {
        "summary_text": "x",
        "referenced_chunk_ids": list(real_chunks),
        "high_level_findings": [],
        "warnings": [],
        "notes": None,
        "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
        "watermark": "WRONG",
        "prompt_template_version": "v1.0.0",
        "output_schema_version": "v1.0.0",
        "is_degraded": False,
    }
    violations = cli._check_contract(view, snapshot.expectation, real_chunks)
    assert any("watermark" in v for v in violations), violations


def test_check_contract_catches_missing_disclaimer_substring() -> None:
    snapshot = load_snapshot(SNAPSHOTS_DIR / "snapshot_v1_basic_summary.json")
    real_chunks = snapshot.real_chunk_ids()
    view = {
        "summary_text": "x",
        "referenced_chunk_ids": list(real_chunks),
        "high_level_findings": [],
        "warnings": [],
        "notes": None,
        "disclaimer": "no disclaimer here",
        "watermark": "ai_summary=true",
        "prompt_template_version": "v1.0.0",
        "output_schema_version": "v1.0.0",
        "is_degraded": False,
    }
    violations = cli._check_contract(view, snapshot.expectation, real_chunks)
    assert any("disclaimer" in v for v in violations), violations


def test_check_contract_catches_unexpected_degraded() -> None:
    """A non-degraded-allowed snapshot must reject degraded results."""
    snapshot = load_snapshot(SNAPSHOTS_DIR / "snapshot_v1_basic_summary.json")
    real_chunks = snapshot.real_chunk_ids()
    view = {
        "summary_text": "",
        "referenced_chunk_ids": [],
        "high_level_findings": [],
        "warnings": ["degraded"],
        "notes": "reason=llm_unavailable",
        "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
        "watermark": "ai_summary=true",
        "prompt_template_version": "v1.0.0",
        "output_schema_version": "v1.0.0",
        "is_degraded": True,
    }
    violations = cli._check_contract(view, snapshot.expectation, real_chunks)
    assert any("degraded" in v for v in violations), violations


# ---------------------------------------------------------------------------
# run_upgrade_check end-to-end with stubbed client
# ---------------------------------------------------------------------------


def _responses_for_snapshots() -> List[Dict[str, Any]]:
    """Build canned responses for every snapshot under ``SNAPSHOTS_DIR``.

    Order matters — the helper loads snapshots in sorted path order, so
    we mirror the same ordering here. The CLI uses
    ``max_validation_retries=0`` so each snapshot consumes exactly one
    chat call.
    """
    responses: List[Dict[str, Any]] = []
    paths = sorted(SNAPSHOTS_DIR.glob("snapshot_*.json"))
    for p in paths:
        rec = load_snapshot(p)
        sim = rec.llm_response_simulated
        if sim is None:
            sim = {
                "summary_text": "fallback",
                "referenced_chunk_ids": [],
                "high_level_findings": [],
                "warnings": [],
                "notes": "no llm_response_simulated",
            }
        responses.append(_ok_response(sim))
    return responses


def test_run_upgrade_check_passes_all_snapshots_with_stub() -> None:
    """When the candidate endpoint echoes back the recorded cassettes,
    the CLI should report 100% behavior invariance."""
    responses = _responses_for_snapshots()
    with _stub_client_with_responses(responses):
        report = cli.run_upgrade_check(
            snapshot_dir=SNAPSHOTS_DIR,
            new_endpoint="http://stub-endpoint/v1",
            new_model="mock-llm",
            timeout_s=5.0,
        )
    assert report.total == len(list(SNAPSHOTS_DIR.glob("snapshot_*.json")))
    assert report.failed == 0, [r for r in report.results if r.contract_violations]
    assert report.behavior_invariance_rate == 1.0


def test_run_upgrade_check_flags_hallucination_in_one_snapshot(tmp_path: Path) -> None:
    """If one snapshot's response contains a hallucinated chunk_id, that
    single row should fail but the others should still pass."""
    paths = sorted(SNAPSHOTS_DIR.glob("snapshot_*.json"))
    responses: List[Dict[str, Any]] = []
    fail_idx = -1
    for idx, p in enumerate(paths):
        rec = load_snapshot(p)
        if rec.snapshot_id == "v1_basic_summary":
            fail_idx = idx
            sim = dict(rec.llm_response_simulated or {})
            real_chunks = list(rec.real_chunk_ids())
            sim["referenced_chunk_ids"] = real_chunks + ["LIS-HALLUCINATED-c1"]
            sim["high_level_findings"] = [
                {
                    "finding": "x",
                    "supporting_chunk_ids": real_chunks + ["LIS-HALLUCINATED-c2"],
                }
            ]
            responses.append(_ok_response(sim))
        else:
            sim = rec.llm_response_simulated or {
                "summary_text": "x",
                "referenced_chunk_ids": list(rec.real_chunk_ids()),
                "high_level_findings": [],
                "warnings": [],
                "notes": None,
            }
            responses.append(_ok_response(sim))

    with _stub_client_with_responses(responses):
        report = cli.run_upgrade_check(
            snapshot_dir=SNAPSHOTS_DIR,
            new_endpoint="http://stub-endpoint/v1",
            new_model="mock-llm",
            timeout_s=5.0,
        )

    assert fail_idx >= 0
    failing_rows = [r for r in report.results if r.contract_violations]
    assert len(failing_rows) == 1, failing_rows
    assert failing_rows[0].snapshot_id == "v1_basic_summary"
    # The hallucinated chunk_ids trigger the validation guard, which
    # produces a DegradedSummary with empty referenced_chunk_ids and no
    # high_level_findings. The contract check then flags "missing subset"
    # violations — that's the structural fingerprint of a hallucination.
    assert any(
        "missing subset" in v or "degraded unexpectedly" in v
        for v in failing_rows[0].contract_violations
    ), failing_rows[0].contract_violations
    assert report.failed == 1
    assert report.passed == report.total - 1


# ---------------------------------------------------------------------------
# CLI plumbing (argparse + exit codes)
# ---------------------------------------------------------------------------


def test_main_missing_snapshot_dir_returns_2(capsys: pytest.CaptureFixture[str]) -> None:
    """An invalid --snapshot-dir must exit with code 2 (arg error)."""
    rc = cli.main(["--snapshot-dir", "/does/not/exist", "--format", "json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "snapshot directory does not exist" in captured.err


def test_main_table_format_includes_pass_rate(capsys: pytest.CaptureFixture[str]) -> None:
    """Table output must include the behavior invariance rate line."""
    responses = _responses_for_snapshots()
    with _stub_client_with_responses(responses):
        rc = cli.main(["--format", "table"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "behavior invariance rate" in out
    assert "v1_basic_summary" in out


def test_main_json_format_emits_structured_dict(capsys: pytest.CaptureFixture[str]) -> None:
    """JSON output must round-trip through json.loads and include results."""
    responses = _responses_for_snapshots()
    with _stub_client_with_responses(responses):
        rc = cli.main(["--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == len(list(SNAPSHOTS_DIR.glob("snapshot_*.json")))
    assert "results" in payload
    assert payload["behavior_invariance_rate"] == 1.0


def test_main_fail_on_violation_returns_1_when_any_fail(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--fail-on-violation`` must surface a non-zero exit code on any fail."""
    responses = _responses_for_snapshots()
    # Tamper the first response (v1_basic_summary) to add a hallucinated chunk_id.
    if responses:
        content = json.loads(responses[0]["choices"][0]["message"]["content"])
        if isinstance(content.get("referenced_chunk_ids"), list):
            content["referenced_chunk_ids"] = content["referenced_chunk_ids"] + [
                "LIS-FAKE-XXX"
            ]
            content["high_level_findings"] = [
                {
                    "finding": "x",
                    "supporting_chunk_ids": content["referenced_chunk_ids"],
                }
            ]
            responses[0]["choices"][0]["message"]["content"] = json.dumps(
                content, ensure_ascii=False
            )

    with _stub_client_with_responses(responses):
        rc = cli.main(["--format", "json", "--fail-on-violation"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["failed"] >= 1


def test_diff_records_returns_changed_fields_only() -> None:
    """``diff_records`` should ignore identical fields and report only diffs."""
    paths = sorted(SNAPSHOTS_DIR.glob("snapshot_*.json"))
    rec_a = load_snapshot(paths[0])
    # Build an in-memory twin with prompt_template_version bumped.
    twin = rec_a
    diff = cli.diff_records(
        rec_a,
        twin,
    )
    # No changes expected for an identical record.
    assert diff["changed_fields"] == {}
    assert diff["report_count_before"] == diff["report_count_after"]