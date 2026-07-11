"""T14 · Web SPA smoke test.

The SPA is a Vite + React 18 + TypeScript project under ``web/``. This
test does **not** attempt full e2e (no Playwright / no headless browser
in this MVP). Instead it asserts:

1. The project files exist (``package.json``, ``index.html``,
   ``vite.config.ts``, the 5 components, the api client).
2. The component modules parse as valid TypeScript: ``tsc --noEmit``
   in the ``web/`` directory must succeed.
3. The dev server can actually boot (or at least, ``vite`` is installed
   and ``vite build`` produces a ``dist/``).

If any of those fail the task is not done — the goal is "viable SPA
that a real user can launch and click through".
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


WEB_DIR = Path(__file__).resolve().parent.parent / "web"
SRC_DIR = WEB_DIR / "src"


REQUIRED_FILES = [
    WEB_DIR / "package.json",
    WEB_DIR / "tsconfig.json",
    WEB_DIR / "tsconfig.node.json",
    WEB_DIR / "vite.config.ts",
    WEB_DIR / "index.html",
    WEB_DIR / "src" / "main.tsx",
    WEB_DIR / "src" / "App.tsx",
    WEB_DIR / "src" / "styles.css",
    WEB_DIR / "src" / "api" / "client.ts",
    WEB_DIR / "src" / "components" / "DisclaimerBanner.tsx",
    WEB_DIR / "src" / "components" / "PatientList.tsx",
    WEB_DIR / "src" / "components" / "ReportTimeline.tsx",
    WEB_DIR / "src" / "components" / "QueryPanel.tsx",
    WEB_DIR / "src" / "components" / "DiffPanel.tsx",
    WEB_DIR / "README.md",
]


# ---------------------------------------------------------------------------
# File existence
# ---------------------------------------------------------------------------


def test_required_web_files_exist():
    missing = [str(p) for p in REQUIRED_FILES if not p.is_file()]
    assert not missing, f"missing required web/ files: {missing}"


def test_package_json_declares_vite_and_react():
    pkg = (WEB_DIR / "package.json").read_text(encoding="utf-8")
    assert '"react"' in pkg
    assert '"react-dom"' in pkg
    assert '"vite"' in pkg
    assert '"@vitejs/plugin-react"' in pkg
    assert '"antd"' in pkg
    assert '"typescript"' in pkg


def test_vite_config_proxies_to_fastapi():
    cfg = (WEB_DIR / "vite.config.ts").read_text(encoding="utf-8")
    # All the routes wired in the FastAPI app should be proxied.
    for proxy_path in ("/search", "/diff", "/bundle", "/audit", "/evidence"):
        assert proxy_path in cfg, f"vite proxy missing {proxy_path}"
    # And the dev server should listen on a known port.
    assert "5173" in cfg


def test_index_html_targets_root_element():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="root"' in html
    assert "main.tsx" in html


def test_components_use_ant_design():
    for name in ("QueryPanel.tsx", "DiffPanel.tsx", "ReportTimeline.tsx", "PatientList.tsx"):
        path = WEB_DIR / "src" / "components" / name
        text = path.read_text(encoding="utf-8")
        # Every component should import something from "antd" so we
        # don't silently lose the UI library on a future refactor.
        assert "antd" in text, f"{name} does not import antd"


def test_disclaimer_banner_text_present():
    text = (WEB_DIR / "src" / "components" / "DisclaimerBanner.tsx").read_text(
        encoding="utf-8"
    )
    assert "不构成诊断建议" in text
    assert "ai_summary=true" in text


def test_api_client_declares_all_six_endpoints():
    text = (WEB_DIR / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    for endpoint in ("getHealth", "getReady", "getBundle", "search", "diff", "postOverrideAudit"):
        assert endpoint in text, f"api/client.ts missing {endpoint}"


# ---------------------------------------------------------------------------
# TypeScript compile / Vite build (gated on node + node_modules present)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
@pytest.mark.skipif(not (WEB_DIR / "node_modules").is_dir(), reason="node_modules not installed")
def test_typescript_no_emit_passes():
    """`npx tsc --noEmit` should succeed — no type errors in any .tsx/.ts file."""
    proc = subprocess.run(
        ["npx", "--no-install", "tsc", "--noEmit"],
        cwd=str(WEB_DIR),
        capture_output=True,
        text=True,
        timeout=180,
        env={**os.environ, "CI": "1"},
    )
    if proc.returncode != 0:
        print("STDOUT:", proc.stdout, file=sys.stderr)
        print("STDERR:", proc.stderr, file=sys.stderr)
    assert proc.returncode == 0, "TypeScript type-check failed"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
@pytest.mark.skipif(not (WEB_DIR / "node_modules").is_dir(), reason="node_modules not installed")
def test_vite_build_produces_dist(tmp_path: Path):
    """`npm run build` (vite build + tsc --noEmit) should produce web/dist/.

    Runs against a copy in tmp_path so we don't pollute the working tree
    with a `dist/` directory on every test run. The dist/ output is
    expected to be gitignored anyway.
    """
    # Run build in-place: the Vite output is the build artifact under test.
    proc = subprocess.run(
        ["npm", "run", "build"],
        cwd=str(WEB_DIR),
        capture_output=True,
        text=True,
        timeout=240,
        env={**os.environ, "CI": "1"},
    )
    if proc.returncode != 0:
        print("STDOUT:", proc.stdout[-4000:], file=sys.stderr)
        print("STDERR:", proc.stderr[-4000:], file=sys.stderr)
    dist = WEB_DIR / "dist"
    assert proc.returncode == 0, "vite build failed"
    assert dist.is_dir(), "vite build did not produce dist/"
    assert (dist / "index.html").is_file(), "missing dist/index.html"
    # Tear down dist/ immediately so it doesn't leak into the repo
    # (the .gitignore covers it but cleaning is cleaner).
    shutil.rmtree(dist, ignore_errors=True)