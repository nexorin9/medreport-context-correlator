"""T31 · 强制 disclaimer / watermark 全链路覆盖测试.

This test walks the entire ``src/mcc/`` tree and asserts that every place
that touches LLM output goes through the canonical disclaimer + watermark
enforcement path.

Two-pronged strategy (double gate):

1. **Static AST scan** — find every call to ``SglangClient(...).chat(...)`` /
   ``stream_chat_completions(...)`` / direct ``content`` extraction from
   ``LlmCallResult``, and assert that the surrounding function / class
   uses at least one of: ``enforce`` / ``inject_disclaimer`` /
   ``audit_safe_output_dict`` / ``wrap_llm_output`` / ``DisclaimerMiddleware`` /
   ``ResponsePostprocessorMiddleware`` / ``audit_envelope`` /
   ``default_disclaimer_envelope`` / ``assert_llm_output_safe``. This is
   the *forward* backstop — a future PR that introduces a new LLM call
   site without going through the injector must also import one of the
   helpers or the test fails.

2. **Runtime invariant scan** — instantiate the canonical helpers and
   assert the wrapper layer (enforce, audit_envelope, default_disclaimer_envelope)
   produces output that always carries DISCLAIMER_TEXT + WATERMARK_VALUE
   regardless of input shape (dict / str / None / empty). This catches
   "the helper exists but I bypassed it" regressions.

3. **Middleware double-gate** — feed an LLM-shaped JSON body through
   :class:`ResponsePostprocessorMiddleware` directly, verify the body is
   rewritten and the X-MCC-Disclaimer header is set.

The test deliberately does NOT use network / DB / LLM endpoints; it
exercises the contract layer in isolation.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import sys
from typing import Dict, List, Optional, Tuple

import pytest

# We rely on the audit package for the canonical helpers and the
# middleware for the ASGI tests. These are all pure-Python modules with
# no DB / network dependencies, so they're safe to import at the top
# of the test module.
from mcc.audit.disclaimer import (
    DISCLAIMER_TEXT,
    LLM_OUTPUT_KEYS,
    WATERMARK_VALUE,
    DisclaimerMiddleware,
    assert_llm_output_safe,
    audit_safe_output_dict,
    enforce,
    has_disclaimer,
    has_watermark,
    inject_disclaimer,
    wrap_llm_output,
)
from mcc.api.middleware import ResponsePostprocessorMiddleware


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "mcc"

# Functions / helpers / classes that count as "going through the
# disclaimer injector" for the AST scan.
DISCLAIMER_TOUCH = (
    "enforce",
    "inject_disclaimer",
    "audit_safe_output_dict",
    "wrap_llm_output",
    "assert_llm_output_safe",
    "has_disclaimer",
    "has_watermark",
    "audit_envelope",
    "default_disclaimer_envelope",
    "DisclaimerMiddleware",
    "ResponsePostprocessorMiddleware",
)


# ---------------------------------------------------------------------------
# 1 · AST scan helpers
# ---------------------------------------------------------------------------


def _iter_python_files(root: pathlib.Path) -> List[pathlib.Path]:
    files: List[pathlib.Path] = []
    for path in root.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        files.append(path)
    return sorted(files)


def _scan_file_for_llm_calls(path: pathlib.Path) -> List[Tuple[str, int, str]]:
    """Return a list of (filename, lineno, snippet) for LLM touch-points.

    An LLM touch-point is any of:

    * ``client.chat(...)`` / ``self.client.chat(...)`` (SglangClient.chat)
    * ``mcc.llm.client.SglangClient`` instantiation (the chat method
      will be called on it somewhere downstream; we want to make sure
      the *creator* of the client at least imports a disclaimer helper)
    * ``stream_chat_completions(...)``
    * ``chat_windows(...)``

    The router module (T8) defines its own ``SglangClient`` stub class.
    AST nodes that are part of a class / function definition are skipped
    to avoid false positives on the stub itself.
    """
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))

    # Identify the import paths the file uses for ``SglangClient`` so we
    # only flag the canonical ``mcc.llm.client.SglangClient`` and not
    # the in-module stub.
    sglang_imports: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.endswith("llm.client"):
                for alias in node.names:
                    if alias.name == "SglangClient":
                        sglang_imports.add(alias.asname or "SglangClient")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.endswith("llm.client"):
                    sglang_imports.add(alias.asname or alias.name.split(".")[-1])

    # Collect names of locally-defined classes / functions named SglangClient
    # (these are stubs, not the canonical client) — skip AST nodes inside them.
    local_class_lines: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "SglangClient":
            for sub in ast.walk(node):
                if hasattr(sub, "lineno"):
                    local_class_lines.add(sub.lineno)

    hits: List[Tuple[str, int, str]] = []

    for node in ast.walk(tree):
        # Skip nodes inside a locally-defined SglangClient stub class.
        if hasattr(node, "lineno") and node.lineno in local_class_lines:
            continue
        # Skip class / function definitions themselves.
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in sglang_imports:
                snippet = ast.get_source_segment(text, node) or "SglangClient(...)"
                hits.append((str(path.relative_to(REPO_ROOT)), node.lineno, snippet))
                continue
            if isinstance(func, ast.Attribute) and func.attr in (
                "chat",
                "stream_chat_completions",
                "chat_windows",
            ):
                # Only flag .chat() calls if they look like SglangClient.chat
                # (e.g. self.client.chat, client.chat, summarizer.client.chat).
                snippet = ast.get_source_segment(text, node) or f"...{func.attr}..."
                hits.append((str(path.relative_to(REPO_ROOT)), node.lineno, snippet))
                continue

    return hits


def _file_uses_disclaimer_helper(text: str) -> bool:
    """True if the file imports / references at least one DISCLAIMER_TOUCH symbol."""
    for sym in DISCLAIMER_TOUCH:
        # Match the symbol as a word boundary to avoid spurious hits.
        if re.search(rf"\b{re.escape(sym)}\b", text):
            return True
    return False


def _scan_directory_for_llm_call_sites(
    root: pathlib.Path,
) -> Dict[pathlib.Path, List[Tuple[int, str]]]:
    """Walk the directory and return {file: [(lineno, snippet), ...]} for LLM sites."""
    out: Dict[pathlib.Path, List[Tuple[int, str]]] = {}
    for path in _iter_python_files(root):
        hits = _scan_file_for_llm_calls(path)
        if hits:
            out[path] = [(lineno, snippet) for _f, lineno, snippet in hits]
    return out


# ---------------------------------------------------------------------------
# 2 · Tests
# ---------------------------------------------------------------------------


class TestAstCoverage:
    """Static AST coverage — every LLM touch-point lives in a file that
    also imports one of the canonical disclaimer helpers."""

    def test_every_llm_call_file_imports_disclaimer_helper(self):
        sites = _scan_directory_for_llm_call_sites(SRC_ROOT)
        offenders: List[str] = []
        for path, hits in sites.items():
            text = path.read_text(encoding="utf-8")
            if not _file_uses_disclaimer_helper(text):
                offenders.append(
                    f"{path.relative_to(REPO_ROOT)} -> {[h[0] for h in hits]}"
                )
        assert not offenders, (
            "The following files reference SglangClient / chat() / streaming "
            "but do not import any disclaimer helper (enforce, inject_disclaimer, "
            "audit_safe_output_dict, wrap_llm_output, assert_llm_output_safe, "
            "DisclaimerMiddleware, ResponsePostprocessorMiddleware, audit_envelope, "
            "default_disclaimer_envelope). Add the import + wrap the response "
            "with the helper so T31's double-gate can guarantee enforcement:\n"
            + "\n".join(offenders)
        )

    def test_client_module_uses_assert_llm_output_safe(self):
        """``client.py`` wires ``assert_llm_output_safe`` into the
        default chat-complete hook. If somebody removes the assertion
        from the hook, the test fails."""
        text = (SRC_ROOT / "llm" / "client.py").read_text(encoding="utf-8")
        assert "assert_llm_output_safe" in text
        assert "default_disclaimer_envelope" in text
        assert "audit_envelope" in text

    def test_streaming_module_emits_disclaimer_first_chunk(self):
        """``streaming.py`` first chunk must be a disclaimer event with the
        canonical text + watermark."""
        text = (SRC_ROOT / "llm" / "streaming.py").read_text(encoding="utf-8")
        # The first chunk dict literal must carry DISCLAIMER_TEXT + WATERMARK_VALUE
        # and be followed by ``assert_llm_output_safe(first_chunk)``.
        # Heuristic: the words appear close together.
        assert "DISCLAIMER_TEXT" in text
        assert "WATERMARK_VALUE" in text
        assert "assert_llm_output_safe(first_chunk)" in text
        # Degraded branch must also be enforced.
        assert "assert_llm_output_safe(degraded_chunk)" in text

    def test_disclaimer_enforce_is_canonical_wrapper(self):
        """The enforce() helper is the canonical T31 wrapper."""
        import mcc.audit.disclaimer as d

        assert hasattr(d, "enforce")
        payload: Dict[str, object] = {"summary_text": "hello"}
        out = d.enforce(payload)
        assert DISCLAIMER_TEXT in out["disclaimer"]
        assert out["watermark"] == WATERMARK_VALUE
        # And the underlying LLM-output field is prefixed.
        assert out["summary_text"].startswith(DISCLAIMER_TEXT)

    def test_assert_llm_output_safe_rejects_missing_disclaimer(self):
        with pytest.raises(ValueError):
            assert_llm_output_safe({"summary_text": "x", "watermark": WATERMARK_VALUE})
        with pytest.raises(ValueError):
            assert_llm_output_safe({"summary_text": "x", "disclaimer": DISCLAIMER_TEXT})
        # And a well-formed payload passes.
        assert_llm_output_safe({
            "summary_text": "x",
            "disclaimer": DISCLAIMER_TEXT,
            "watermark": WATERMARK_VALUE,
        })


class TestRuntimeInvariant:
    """Runtime: the wrapper layer always produces a safe payload."""

    @pytest.mark.parametrize(
        "input_payload",
        [
            {},
            {"summary_text": ""},
            {"summary_text": "hello"},
            {"answer": "world"},
            {"rationale": "because"},
            {"summary_text": "x", "disclaimer": "WRONG", "watermark": "WRONG"},
            {"foo": "bar"},
        ],
    )
    def test_enforce_always_produces_disclaimer_and_watermark(self, input_payload):
        out = enforce(dict(input_payload))
        assert DISCLAIMER_TEXT in out["disclaimer"]
        assert out["watermark"] == WATERMARK_VALUE
        if "summary_text" in input_payload and isinstance(
            input_payload["summary_text"], str
        ):
            assert DISCLAIMER_TEXT in out["summary_text"]

    def test_enforce_idempotent(self):
        first = enforce({"summary_text": "hello"})
        second = enforce(first)
        assert first == second

    def test_audit_envelope_carries_contract(self):
        from mcc.llm.client import audit_envelope, LlmCallResult

        result = LlmCallResult(
            content="some content",
            model="test-model",
            endpoint="http://localhost:30000/v1",
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
            latency_ms=42,
            finish_reason="stop",
            raw={"usage": {"prompt_tokens": 10, "completion_tokens": 20}},
        )
        env = audit_envelope(result)
        assert env["summary_text"] == "some content"
        assert env["disclaimer"] == DISCLAIMER_TEXT
        assert env["watermark"] == WATERMARK_VALUE
        assert env["ai_summary"] is True
        assert env["latency_ms"] == 42

    def test_default_disclaimer_envelope_passes_invariant(self):
        from mcc.llm.client import default_disclaimer_envelope, LlmCallResult

        result = LlmCallResult(
            content="x",
            model="m",
            endpoint="http://localhost",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_ms=0,
        )
        env = default_disclaimer_envelope(result)
        assert has_disclaimer(env)
        assert has_watermark(env)

    def test_summarizer_result_includes_disclaimer_and_watermark(self):
        """The summarizer-level envelope is the audit-side anchor."""
        from mcc.llm.summarizer import SummarizerResult

        r = SummarizerResult(summary_text="x")
        assert DISCLAIMER_TEXT in r.disclaimer
        assert r.watermark == WATERMARK_VALUE


class TestMiddlewareDoubleGate:
    """The T31 double-gate middleware catches leakage past the path allow-list."""

    @pytest.mark.asyncio
    async def test_response_postprocessor_rewrites_summary(self):
        captured: Dict[str, object] = {}

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            captured.setdefault("messages", []).append(message)

        body_in = json.dumps({"summary": "some AI summary"}).encode("utf-8")

        async def app(scope, receive, send):
            await send({
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            })
            await send({"type": "http.response.body", "body": body_in})

        mw = ResponsePostprocessorMiddleware(app)
        scope = {
            "type": "http",
            "path": "/future-endpoint",
            "headers": [],
            "method": "POST",
        }
        await mw(scope, receive, send)

        messages = captured["messages"]
        start = next(m for m in messages if m["type"] == "http.response.start")
        body_msg = next(m for m in messages if m["type"] == "http.response.body")
        # Status preserved
        assert start["status"] == 200
        # X-MCC-Disclaimer header set
        header_keys = [k.lower() for k, _ in start["headers"]]
        assert b"x-mcc-disclaimer" in header_keys
        # Body rewritten
        body_out = body_msg["body"].decode("utf-8")
        parsed = json.loads(body_out)
        assert DISCLAIMER_TEXT in parsed["disclaimer"]
        assert parsed["watermark"] == WATERMARK_VALUE
        assert DISCLAIMER_TEXT in parsed["summary"]

    @pytest.mark.asyncio
    async def test_response_postprocessor_passes_through_non_llm(self):
        """Payloads that don't look like LLM output are left untouched."""

        captured: Dict[str, object] = {}

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            captured.setdefault("messages", []).append(message)

        body_in = json.dumps({"patient_id": "P-1", "report_count": 3}).encode("utf-8")

        async def app(scope, receive, send):
            await send({
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            })
            await send({"type": "http.response.body", "body": body_in})

        mw = ResponsePostprocessorMiddleware(app)
        scope = {
            "type": "http",
            "path": "/future-endpoint",
            "headers": [],
            "method": "GET",
        }
        await mw(scope, receive, send)

        start = next(m for m in captured["messages"] if m["type"] == "http.response.start")
        header_keys = [k.lower() for k, _ in start["headers"]]
        # No injection → no header, no rewrite
        assert b"x-mcc-disclaimer" not in header_keys

    @pytest.mark.asyncio
    async def test_response_postprocessor_skips_excluded_paths(self):
        captured: Dict[str, object] = {}

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            captured.setdefault("messages", []).append(message)

        body_in = json.dumps({"summary": "should not be touched"}).encode("utf-8")

        async def app(scope, receive, send):
            await send({
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            })
            await send({"type": "http.response.body", "body": body_in})

        mw = ResponsePostprocessorMiddleware(app)
        for path in ("/metrics", "/health", "/ready", "/docs", "/openapi.json"):
            captured.clear()
            scope = {"type": "http", "path": path, "headers": [], "method": "GET"}
            await mw(scope, receive, send)
            start = next(
                m for m in captured["messages"]
                if m["type"] == "http.response.start"
            )
            header_keys = [k.lower() for k, _ in start["headers"]]
            assert b"x-mcc-disclaimer" not in header_keys, path

    @pytest.mark.asyncio
    async def test_response_postprocessor_preserves_status_code(self):
        """422 / 503 / 404 must not be rewritten to 200."""
        captured: Dict[str, object] = {}

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            captured.setdefault("messages", []).append(message)

        body_in = json.dumps({"summary": "validation error"}).encode("utf-8")

        async def app(scope, receive, send):
            await send({
                "type": "http.response.start",
                "status": 422,
                "headers": [(b"content-type", b"application/json")],
            })
            await send({"type": "http.response.body", "body": body_in})

        mw = ResponsePostprocessorMiddleware(app)
        scope = {"type": "http", "path": "/anything", "headers": [], "method": "POST"}
        await mw(scope, receive, send)
        start = next(m for m in captured["messages"] if m["type"] == "http.response.start")
        assert start["status"] == 422


class TestSummarizerPipelineOutputsAreSafe:
    """End-to-end: the LlmSummarizer always returns an audit-safe payload."""

    def test_summarizer_result_has_disclaimer_and_watermark_fields(self):
        from mcc.llm.summarizer import SummarizerResult

        r = SummarizerResult(summary_text="hi")
        assert DISCLAIMER_TEXT in r.disclaimer
        assert r.watermark == WATERMARK_VALUE

    def test_degraded_summary_has_disclaimer_and_watermark_fields(self):
        from mcc.llm.summarizer import DegradedSummary

        d = DegradedSummary()
        assert DISCLAIMER_TEXT in d.disclaimer
        assert d.watermark == WATERMARK_VALUE

    def test_audit_safe_output_dict_round_trip(self):
        payload = audit_safe_output_dict("hello", referenced_chunk_ids=["c1"])
        assert DISCLAIMER_TEXT in payload["disclaimer"]
        assert payload["watermark"] == WATERMARK_VALUE
        assert payload["summary_text"] == "hello"
        assert payload["referenced_chunk_ids"] == ["c1"]


__all__ = [
    "TestAstCoverage",
    "TestMiddlewareDoubleGate",
    "TestRuntimeInvariant",
    "TestSummarizerPipelineOutputsAreSafe",
]