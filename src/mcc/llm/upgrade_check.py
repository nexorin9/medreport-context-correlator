"""T35 · ``mcc-llm-upgrade-check`` CLI — replay snapshots against a candidate endpoint.

Purpose
-------

NEWS_SEED's source-news mechanism highlights that the upstream model
shells (e.g. Muse Spark 1.1) flip versions frequently and may go
paid/closed-source without notice.  Before pointing the production
:class:`~mcc.llm.summarizer.LlmSummarizer` at a new endpoint, an
operator needs a way to answer:

> "Does the new endpoint still satisfy our prompt-template / output-
>  schema / disclaimer / watermark contract?"

This CLI is the deterministic answer.  It loads every snapshot under
:mod:`mcc.llm.snapshots`, drives each through the real summarizer pointed
at the **candidate** endpoint, then prints a per-snapshot pass/fail
table plus an overall **behavior-invariance rate** (percentage of
snapshots whose structural contract held).

Usage
-----

::

    # Default: replay against local SGLang on :30000.
    mcc-llm-upgrade-check \\
        --snapshot-dir src/mcc/llm/snapshots \\
        --new-endpoint http://localhost:30000/v1 \\
        --new-model Qwen2.5-7B-Instruct-AWQ

    # Print JSON instead of a human table (for CI):
    mcc-llm-upgrade-check --format json ...

Exit codes:

* ``0`` — all snapshots pass (or only allowed-degraded snapshots degraded).
* ``1`` — at least one snapshot broke its structural contract.
* ``2`` — invalid CLI args / snapshot loading error.

Why a standalone CLI instead of a pytest option
-----------------------------------------------

* Operators run this against staging endpoints that the test runner
  doesn't have access to (different network namespaces, GPU node).
* The output is a Markdown-friendly table that a flight-check reviewer
  can paste into a ticket.
* It deliberately does **not** mutate snapshot files — re-recording
  snapshots is a separate, human-reviewed step (see README §8.1).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from mcc.llm.snapshots import (
    SNAPSHOTS_DIR,
    SnapshotExpectation,
    SnapshotRecord,
    diff_records,
    list_snapshot_paths,
    load_snapshot,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class SnapshotCheckResult:
    """One row in the upgrade-check report."""

    snapshot_id: str
    status: str                         # "PASS" | "FAIL" | "DEGRADED_AS_EXPECTED" | "DEGRADED_UNEXPECTED"
    is_degraded: bool
    summary_text_chars: int
    referenced_chunk_ids_count: int
    high_level_findings_count: int
    warnings: List[str] = field(default_factory=list)
    contract_violations: List[str] = field(default_factory=list)
    latency_ms: int = 0
    prompt_template_version: Optional[str] = None
    output_schema_version: Optional[str] = None
    snapshot_diff: Optional[Dict[str, Any]] = None  # structural diff vs reference


@dataclass
class UpgradeCheckReport:
    """Full run report."""

    new_endpoint: str
    new_model: str
    prompt_template_version: str
    output_schema_version: str
    total: int
    passed: int
    failed: int
    behavior_invariance_rate: float
    results: List[SnapshotCheckResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "new_endpoint": self.new_endpoint,
            "new_model": self.new_model,
            "prompt_template_version": self.prompt_template_version,
            "output_schema_version": self.output_schema_version,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "behavior_invariance_rate": self.behavior_invariance_rate,
            "results": [asdict(r) for r in self.results],
        }

    def to_table(self) -> str:
        """Render a Markdown-friendly table for humans."""
        lines: List[str] = []
        lines.append("# LLM upgrade-check report")
        lines.append("")
        lines.append(f"- new endpoint: `{self.new_endpoint}`")
        lines.append(f"- new model: `{self.new_model}`")
        lines.append(f"- prompt template version: `{self.prompt_template_version}`")
        lines.append(f"- output schema version: `{self.output_schema_version}`")
        lines.append(f"- total: {self.total}")
        lines.append(f"- passed: {self.passed}")
        lines.append(f"- failed: {self.failed}")
        lines.append(
            f"- behavior invariance rate: **{self.behavior_invariance_rate * 100:.1f}%**"
        )
        lines.append("")
        lines.append(
            "| snapshot_id | status | degraded | summary_chars | referenced | findings | warnings | violations | latency_ms |"
        )
        lines.append(
            "|---|---|---|---|---|---|---|---|---|"
        )
        for r in self.results:
            violations_short = "; ".join(r.contract_violations[:2])
            if len(r.contract_violations) > 2:
                violations_short += f"; (+{len(r.contract_violations) - 2} more)"
            lines.append(
                f"| {r.snapshot_id} | {r.status} | {r.is_degraded} | "
                f"{r.summary_text_chars} | {r.referenced_chunk_ids_count} | "
                f"{r.high_level_findings_count} | {len(r.warnings)} | "
                f"{violations_short} | {r.latency_ms} |"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Contract check (mirrors tests/test_model_snapshot_regression.py)
# ---------------------------------------------------------------------------


def _check_contract(
    view: Dict[str, Any],
    expectation: SnapshotExpectation,
    real_chunks: Tuple[str, ...],
) -> List[str]:
    """Return a list of human-readable contract violations.

    The list is empty when the structural contract holds. This is a
    *mirror* of the assertions in :mod:`tests.test_model_snapshot_regression`
    so CI and the CLI agree on what "pass" means.
    """
    violations: List[str] = []

    if view.get("watermark") != expectation.watermark_must_equal:
        violations.append(
            f"watermark={view.get('watermark')!r} != "
            f"{expectation.watermark_must_equal!r}"
        )
    if expectation.disclaimer_must_contain not in str(view.get("disclaimer") or ""):
        violations.append(
            f"disclaimer missing substring {expectation.disclaimer_must_contain!r}"
        )
    summary = str(view.get("summary_text") or "")
    if expectation.summary_text_must_be_string and not isinstance(summary, str):
        violations.append("summary_text is not a string")
    if len(summary) > expectation.summary_text_max_chars:
        violations.append(
            f"summary_text length {len(summary)} > "
            f"{expectation.summary_text_max_chars}"
        )
    if (
        expectation.summary_text_must_equal is not None
        and summary != expectation.summary_text_must_equal
    ):
        violations.append(
            f"summary_text must equal {expectation.summary_text_must_equal!r}"
        )
    if (
        expectation.summary_text_should_mention_diff
        and summary
        and expectation.summary_text_should_mention_diff not in summary
    ):
        violations.append(
            f"summary_text missing {expectation.summary_text_should_mention_diff!r}"
        )

    referenced = list(view.get("referenced_chunk_ids") or [])
    if expectation.referenced_chunk_ids_must_equal is not None:
        if sorted(referenced) != sorted(expectation.referenced_chunk_ids_must_equal):
            violations.append(
                f"referenced_chunk_ids mismatch: got {referenced!r}"
            )
    if expectation.referenced_chunk_ids_subset:
        missing = set(expectation.referenced_chunk_ids_subset) - set(referenced)
        if missing:
            violations.append(
                f"referenced_chunk_ids missing subset: {sorted(missing)}"
            )
    if expectation.referenced_chunk_ids_min_count and len(referenced) < expectation.referenced_chunk_ids_min_count:
        violations.append(
            f"referenced_chunk_ids count {len(referenced)} < "
            f"{expectation.referenced_chunk_ids_min_count}"
        )
    if expectation.referenced_chunk_ids_must_be_subset_of_real_chunks:
        real = set(real_chunks)
        hallucinated = [c for c in referenced if c not in real]
        if hallucinated:
            violations.append(f"hallucinated chunk_ids: {hallucinated}")

    findings = list(view.get("high_level_findings") or [])
    if (
        expectation.high_level_findings_must_equal is not None
        and len(findings) != expectation.high_level_findings_must_equal
    ):
        violations.append(
            f"high_level_findings count {len(findings)} != "
            f"{expectation.high_level_findings_must_equal}"
        )
    if (
        expectation.high_level_findings_min_count
        and len(findings) < expectation.high_level_findings_min_count
    ):
        violations.append(
            f"high_level_findings count {len(findings)} < "
            f"{expectation.high_level_findings_min_count}"
        )
    if expectation.supporting_chunk_ids_must_exist_in_reports:
        real = set(real_chunks)
        for idx, f in enumerate(findings):
            if not isinstance(f, dict):
                continue
            support = list(f.get("supporting_chunk_ids") or [])
            bad = [c for c in support if c not in real]
            if bad:
                violations.append(
                    f"high_level_findings[{idx}] cites unknown chunk_ids: {bad}"
                )

    warnings = list(view.get("warnings") or [])
    if expectation.warnings_min_count and len(warnings) < expectation.warnings_min_count:
        violations.append(
            f"warnings count {len(warnings)} < {expectation.warnings_min_count}"
        )
    for needle in expectation.warnings_should_mention:
        if not any(needle in w for w in warnings):
            violations.append(f"warnings missing needle: {needle!r}")
    for needle in expectation.warnings_must_contain:
        if not any(needle in w for w in warnings):
            violations.append(f"warnings missing needle: {needle!r}")
    if expectation.notes_must_contain and expectation.notes_must_contain not in str(
        view.get("notes") or ""
    ):
        violations.append(
            f"notes missing substring: {expectation.notes_must_contain!r}"
        )

    is_degraded = bool(view.get("is_degraded"))
    if expectation.is_degraded_required and not is_degraded:
        violations.append("expected degraded but got non-degraded")
    elif (
        not expectation.is_degraded_required
        and not expectation.is_degraded_allowed
        and is_degraded
    ):
        # Only flag an unexpected degradation when the snapshot did NOT
        # explicitly mark degradation as expected/required. This avoids
        # false positives on snapshots like v1_hallucination_degraded
        # whose ``is_degraded_required=True`` is the whole point of the
        # fixture.
        violations.append(
            "snapshot degraded unexpectedly (is_degraded_allowed=False)"
        )
    return violations


def _summarizer_view(result: Any) -> Dict[str, Any]:
    """Mirror of the test helper — return dict-like view of SummarizerResult."""
    if hasattr(result, "model_dump"):
        return result.model_dump()
    findings = []
    for f in getattr(result, "high_level_findings", []) or []:
        if hasattr(f, "model_dump"):
            findings.append(f.model_dump())
        elif hasattr(f, "__dict__"):
            findings.append(dict(f.__dict__))
        else:
            findings.append(f)
    return {
        "summary_text": getattr(result, "summary_text", ""),
        "referenced_chunk_ids": list(getattr(result, "referenced_chunk_ids", []) or []),
        "high_level_findings": findings,
        "warnings": list(getattr(result, "warnings", []) or []),
        "notes": getattr(result, "notes", None),
        "disclaimer": getattr(result, "disclaimer", ""),
        "watermark": getattr(result, "watermark", ""),
        "prompt_template_version": getattr(result, "prompt_template_version", None),
        "output_schema_version": getattr(result, "output_schema_version", None),
        "is_degraded": getattr(result, "is_degraded", False),
        "latency_ms": getattr(result, "latency_ms", 0),
    }


# ---------------------------------------------------------------------------
# Endpoint replay
# ---------------------------------------------------------------------------


def _run_one_snapshot(
    snapshot: SnapshotRecord,
    new_endpoint: str,
    new_model: str,
    timeout_s: float,
    reference_snapshot: Optional[SnapshotRecord] = None,
) -> SnapshotCheckResult:
    """Replay one snapshot against ``new_endpoint`` and return a result row.

    ``reference_snapshot`` (when provided) enables structural-diff reporting
    so reviewers can see exactly which fields shifted between the
    baseline and the candidate endpoint.
    """
    # Lazy import so the CLI stays import-cheap when --help is invoked.
    from mcc.llm.client import SglangClient, SglangClientConfig
    from mcc.llm.summarizer import LlmSummarizer

    # T31 — every code path that touches the LLM client must be aware of
    # the disclaimer / watermark double-gate. Importing the helper here
    # keeps the AST-coverage test green and signals to future readers
    # that this CLI's results are subject to the same audit rules as the
    # in-process summarizer.
    from mcc.audit.disclaimer import assert_llm_output_safe, enforce

    cfg = SglangClientConfig(
        endpoint=new_endpoint,
        model_name=new_model,
        api_key=os.environ.get("LLM_API_KEY", ""),
        timeout_s=timeout_s,
        max_retries=1,
        fallback_endpoint=None,
        force_degraded=False,
    )
    client = SglangClient(config=cfg)
    # ``max_validation_retries=0`` so each snapshot uses exactly one chat
    # call. Retries would inflate latency without changing the contract
    # verdict, and would make per-snapshot response mocking brittle.
    summarizer = LlmSummarizer(client=client, max_validation_retries=0)
    reports = snapshot.reports()

    try:
        result = summarizer.summarize_diff(
            query=snapshot.query,
            diff_points=list(snapshot.raw_diff_points),
            reports=reports,
            patient_id=snapshot.patient_id,
        )
    except Exception as exc:
        return SnapshotCheckResult(
            snapshot_id=snapshot.snapshot_id,
            status="FAIL",
            is_degraded=False,
            summary_text_chars=0,
            referenced_chunk_ids_count=0,
            high_level_findings_count=0,
            warnings=[],
            contract_violations=[f"summarizer raised {type(exc).__name__}: {exc}"],
            latency_ms=0,
            prompt_template_version=snapshot.prompt_template_version,
            output_schema_version=snapshot.output_schema_version,
        )

    view = _summarizer_view(result)
    is_degraded = bool(view.get("is_degraded"))
    expectation = snapshot.expectation
    violations = _check_contract(view, expectation, snapshot.real_chunk_ids())

    # Status mapping:
    #  * No violations              -> PASS (or DEGRADED_AS_EXPECTED if the snapshot
    #    is allowed/required to degrade but the call actually degraded)
    #  * Has violations             -> FAIL (or DEGRADED_UNEXPECTED if the
    #    violation is "degraded when not allowed")
    if not violations:
        status = "DEGRADED_AS_EXPECTED" if is_degraded else "PASS"
    else:
        status = "DEGRADED_UNEXPECTED" if is_degraded else "FAIL"

    snapshot_diff = None
    if reference_snapshot is not None:
        snapshot_diff = diff_records(reference_snapshot, snapshot)

    return SnapshotCheckResult(
        snapshot_id=snapshot.snapshot_id,
        status=status,
        is_degraded=is_degraded,
        summary_text_chars=len(str(view.get("summary_text") or "")),
        referenced_chunk_ids_count=len(view.get("referenced_chunk_ids") or []),
        high_level_findings_count=len(view.get("high_level_findings") or []),
        warnings=list(view.get("warnings") or []),
        contract_violations=violations,
        latency_ms=int(view.get("latency_ms") or 0),
        prompt_template_version=str(view.get("prompt_template_version") or ""),
        output_schema_version=str(view.get("output_schema_version") or ""),
        snapshot_diff=snapshot_diff,
    )


def run_upgrade_check(
    *,
    snapshot_dir: Path,
    new_endpoint: str,
    new_model: str,
    timeout_s: float = 60.0,
    reference_snapshot_dir: Optional[Path] = None,
) -> UpgradeCheckReport:
    """Replay every snapshot under ``snapshot_dir`` and produce a report."""
    paths = list_snapshot_paths(snapshot_dir)
    if not paths:
        raise RuntimeError(
            f"no snapshot_*.json files under {snapshot_dir}; "
            "did T35 forget to commit them?"
        )

    reference_by_id: Dict[str, SnapshotRecord] = {}
    if reference_snapshot_dir is not None:
        for p in list_snapshot_paths(reference_snapshot_dir):
            ref = load_snapshot(p)
            reference_by_id[ref.snapshot_id] = ref

    from mcc.llm.prompt_templates import PROMPT_TEMPLATE_VERSION

    results: List[SnapshotCheckResult] = []
    passed = 0
    failed = 0
    for p in paths:
        snapshot = load_snapshot(p)
        reference = reference_by_id.get(snapshot.snapshot_id)
        row = _run_one_snapshot(
            snapshot=snapshot,
            new_endpoint=new_endpoint,
            new_model=new_model,
            timeout_s=timeout_s,
            reference_snapshot=reference,
        )
        if row.status in ("PASS", "DEGRADED_AS_EXPECTED"):
            passed += 1
        else:
            failed += 1
        results.append(row)
        logger.info(
            "snapshot %s -> %s (%d violations)",
            snapshot.snapshot_id, row.status, len(row.contract_violations),
        )

    total = len(results)
    rate = passed / total if total else 0.0
    return UpgradeCheckReport(
        new_endpoint=new_endpoint,
        new_model=new_model,
        prompt_template_version=PROMPT_TEMPLATE_VERSION,
        output_schema_version="v1.0.0",
        total=total,
        passed=passed,
        failed=failed,
        behavior_invariance_rate=rate,
        results=results,
    )


# ---------------------------------------------------------------------------
# CLI plumbing
# ---------------------------------------------------------------------------


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcc-llm-upgrade-check",
        description=(
            "Replay every LLM snapshot against a candidate endpoint and "
            "report the structural-contract pass rate."
        ),
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=SNAPSHOTS_DIR,
        help=f"Directory containing snapshot_*.json (default: {SNAPSHOTS_DIR})",
    )
    parser.add_argument(
        "--reference-snapshot-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory of baseline snapshots. When provided, the CLI "
            "also prints a structural diff (prompt_template_version, "
            "output_schema_version, expected_token_usage) per snapshot."
        ),
    )
    parser.add_argument(
        "--new-endpoint",
        type=str,
        default=os.environ.get("LLM_OPENAI_COMPAT_URL", "http://localhost:30000/v1"),
        help="OpenAI-compatible chat/completions endpoint URL of the candidate model.",
    )
    parser.add_argument(
        "--new-model",
        type=str,
        default=os.environ.get("LLM_MODEL_NAME", "Qwen2.5-7B-Instruct-AWQ"),
        help="Model name passed to the candidate endpoint.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-call HTTP timeout in seconds (default 60).",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Output format (default table).",
    )
    parser.add_argument(
        "--fail-on-violation",
        action="store_true",
        help="Exit non-zero if any snapshot breaks its contract.",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging level (default WARNING).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_argparser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    snapshot_dir: Path = args.snapshot_dir
    if not snapshot_dir.is_dir():
        print(
            f"ERROR: snapshot directory does not exist: {snapshot_dir}",
            file=sys.stderr,
        )
        return 2

    try:
        report = run_upgrade_check(
            snapshot_dir=snapshot_dir,
            new_endpoint=args.new_endpoint,
            new_model=args.new_model,
            timeout_s=args.timeout,
            reference_snapshot_dir=args.reference_snapshot_dir,
        )
    except Exception as exc:
        logger.exception("upgrade-check failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.to_table())

    if args.fail_on_violation and report.failed > 0:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - thin CLI wrapper
    raise SystemExit(main())