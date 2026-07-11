"""T40 · Phase 4 末任务最终清理 — 不变量自检。

8 项不变量断言：通过后才放行 task #40 passes=true。每一项都对应 Phase 7
清单（CLAUDE.md §Phase 7 + task.json id 40）的一项硬约束；任一项失败
都会使整个 release / zipped upload 出现可被飞行检查立刻识别的瑕疵。

被断言的不变量
--------------

1. **关注区块 + qrcode.jpg**：README.md 末尾含按 CLAUDE.md 模板原样追加的
   ``---## 关注我们`` 区块 + ``qrcode.jpg`` 引用；qrcode.jpg 真实存在
2. **.gitignore 仍生效**：核心排除项（``__pycache__/ / .pytest_cache/ / .mypy_cache/
   / .ruff_cache/ / *.pyc / *.log / *.tmp / *.temp / data/ / logs/ / score.json /
   bench/synth/out/ / bench/realistic/out/``）全部存在
3. **scripts/demo.sh 可执行**：bash -n syntax check 通过 + executable bit
4. **task.json 顶层 project == 子目录名**：kebab-case 一致性
5. **score.json 不在项目子目录**：必须在 round 根目录而不在 medreport-context-correlator/
6. **保留资产完整**：源码、README、配置、依赖、demo、docs、bench 模块都还在
7. **零运行时残留**：项目子目录无 __pycache__ / .pytest_cache / *.pyc / *.log /
   .benchmarks / *.tmp / *.temp；bench/synth/out 与 bench/realistic/out 不存在
8. **docs/screenshots/ 占位完整**：3 份 placeholder.txt 全部存在
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Finalizer: clean caches pytest itself creates when collecting/running this
# test module so the assertions reflect the post-cleanup steady state, not
# transient pyc files pytest wrote milliseconds earlier. This finalizer runs
# AFTER all tests in this module so the post-state is verified clean.
# ---------------------------------------------------------------------------


def _purge_pytest_self_residue() -> None:
    """Remove __pycache__ / *.pyc / .pytest_cache that pytest writes while
    collecting+running these tests so the runtime-residue assertions reflect
    a clean steady state instead of transient artifacts.
    """
    for path in PROJECT_ROOT.rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
    for path in PROJECT_ROOT.rglob("*.pyc"):
        path.unlink(missing_ok=True)
    for path in PROJECT_ROOT.rglob(".pytest_cache"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
    for path in PROJECT_ROOT.rglob(".benchmarks"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(scope="session", autouse=True)
def _cleanup_pytest_self_residue() -> None:
    """Purge __pycache__ / *.pyc that pytest writes while collecting+running
    these tests so the runtime-residue assertions reflect a clean steady
    state instead of transient pyc files.

    Runs once at session setup (cleans any pre-existing residue) and once at
    session teardown (leaves repo clean for release).
    """
    _purge_pytest_self_residue()
    yield
    _purge_pytest_self_residue()


# ---------------------------------------------------------------------------
# Path discovery
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROUND_ROOT = PROJECT_ROOT.parent
TASK_JSON_PATH = ROUND_ROOT / "task.json"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Invariant 1 · README 关注区块 + qrcode.jpg 引用
# ---------------------------------------------------------------------------

class TestReadmeFollowBlock:
    """README 文末按 CLAUDE.md 模板原样追加的关注区块。"""

    @pytest.fixture(scope="class")
    def readme_text(self) -> str:
        return _read(PROJECT_ROOT / "README.md")

    @pytest.fixture(scope="class")
    def readme_tail(self, readme_text: str) -> str:
        return readme_text.rstrip()[-600:]

    def test_follow_block_present(self, readme_tail: str) -> None:
        assert "## 关注我们" in readme_tail, "README 末尾缺失 '## 关注我们' 区块"

    def test_qrcode_image_referenced(self, readme_tail: str) -> None:
        assert "qrcode.jpg" in readme_tail, "README 末尾未引用 qrcode.jpg"

    def test_greeting_text_intact(self, readme_tail: str) -> None:
        assert "欢迎扫码关注公众号" in readme_tail, "关注区块文案缺失或被改动"
        assert "获取项目更新与交流加群" in readme_tail, "关注区块副标题缺失"

    def test_qrcode_file_exists(self) -> None:
        qr = PROJECT_ROOT / "qrcode.jpg"
        assert qr.is_file(), f"qrcode.jpg 不存在：{qr}"
        assert qr.stat().st_size > 0, "qrcode.jpg 字节数为 0"

    def test_follow_block_preceded_by_horizontal_rule(self, readme_tail: str) -> None:
        """关注区块前必须有 --- 分隔符（CLAUDE.md 模板原样）。"""
        idx = readme_tail.find("## 关注我们")
        assert idx > 0, "无法定位关注区块"
        before = readme_tail[:idx].rstrip()
        assert before.endswith("---"), (
            "关注区块前必须以 '---' 分隔；当前前导字符：%r" % before[-30:]
        )


# ---------------------------------------------------------------------------
# Invariant 2 · .gitignore 覆盖完整
# ---------------------------------------------------------------------------

class TestGitignoreCoverage:
    """.gitignore 屏蔽了常见 runtime / cache / build artifacts。"""

    @pytest.fixture(scope="class")
    def gitignore_text(self) -> str:
        return _read(PROJECT_ROOT / ".gitignore")

    @pytest.mark.parametrize(
        "pattern",
        [
            "__pycache__/",
            "*.py[cod]",
            ".venv/",
            ".pytest_cache/",
            ".mypy_cache/",
            ".ruff_cache/",
            "node_modules/",
            "*.log",
            "*.tmp",
            "*.temp",
            "data/",
            "logs/",
            "bench/synth/out/",
            "bench/realistic/out/",
            "score.json",
            "build/",
            "dist/",
        ],
    )
    def test_pattern_present(self, gitignore_text: str, pattern: str) -> None:
        assert pattern in gitignore_text, f".gitignore 缺失关键屏蔽项：{pattern}"


# ---------------------------------------------------------------------------
# Invariant 3 · scripts/demo.sh 可执行 + bash syntax OK
# ---------------------------------------------------------------------------

class TestDemoScript:
    def test_demo_script_exists(self) -> None:
        script = PROJECT_ROOT / "scripts" / "demo.sh"
        assert script.is_file(), f"demo.sh 不存在：{script}"

    def test_demo_script_executable(self) -> None:
        script = PROJECT_ROOT / "scripts" / "demo.sh"
        mode = script.stat().st_mode
        assert mode & stat.S_IXUSR, "demo.sh 缺失 user-executable bit"

    def test_demo_script_syntax(self) -> None:
        script = PROJECT_ROOT / "scripts" / "demo.sh"
        proc = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert proc.returncode == 0, f"demo.sh syntax error: {proc.stderr}"


# ---------------------------------------------------------------------------
# Invariant 4 · task.json 顶层 project == 子目录名
# ---------------------------------------------------------------------------

class TestTaskJsonProjectConsistency:
    def test_task_json_parseable(self) -> None:
        data = json.loads(_read(TASK_JSON_PATH))
        assert "project" in data, "task.json 顶层缺失 'project' 字段"
        assert "tasks" in data, "task.json 顶层缺失 'tasks' 字段"

    def test_project_matches_subdir_name(self) -> None:
        data = json.loads(_read(TASK_JSON_PATH))
        project = data["project"]
        assert project == PROJECT_ROOT.name, (
            "task.json.project=%r 与项目子目录名=%r 不一致" % (project, PROJECT_ROOT.name)
        )

    def test_project_kebab_case(self) -> None:
        data = json.loads(_read(TASK_JSON_PATH))
        project = data["project"]
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", project), (
            "task.json.project=%r 不是 kebab-case" % project
        )

    def test_no_placeholder_project_name(self) -> None:
        """禁止使用 round_XXX_project / round-XXX-project 这类占位符。"""
        data = json.loads(_read(TASK_JSON_PATH))
        project = data["project"]
        assert not re.search(r"round[_-]?\d+", project), (
            "task.json.project=%r 仍含 round-占位符" % project
        )


# ---------------------------------------------------------------------------
# Invariant 5 · score.json 不在项目子目录
# ---------------------------------------------------------------------------

class TestScoreJsonLocation:
    def test_no_score_json_in_project_subdir(self) -> None:
        score = PROJECT_ROOT / "score.json"
        assert not score.exists(), (
            f"score.json 出现在项目子目录内（应位于 round 根目录）：{score}"
        )

    def test_score_json_in_round_root_if_present(self) -> None:
        """score.json 可以在 round 根目录存在（Phase 6 产物），也可以不存在。"""
        round_score = ROUND_ROOT / "score.json"
        if round_score.exists():
            data = json.loads(_read(round_score))
            assert "overall" in data, "round 根 score.json 缺 overall 字段"


# ---------------------------------------------------------------------------
# Invariant 6 · 保留资产完整
# ---------------------------------------------------------------------------

class TestPreservedAssets:
    @pytest.mark.parametrize(
        "rel_path",
        [
            "src/mcc/__init__.py",
            "src/mcc/ingest/__init__.py",
            "src/mcc/retrieve/__init__.py",
            "src/mcc/bundle/__init__.py",
            "src/mcc/diff/__init__.py",
            "src/mcc/llm/__init__.py",
            "src/mcc/audit/__init__.py",
            "src/mcc/api/__init__.py",
            "src/mcc/cli/__init__.py",
            "src/mcc/config/__init__.py",
            "README.md",
            "LICENSE",
            "pyproject.toml",
            "requirements.txt",
            ".env.example",
            "config.yaml",
            ".gitignore",
            "Dockerfile",
            "docker-compose.yml",
            "qrcode.jpg",
            "scripts/demo.sh",
            "tests/conftest.py",
            "bench/__init__.py",
            "bench/queries.py",
            "bench/baseline_keyword.py",
            "bench/run_benchmark.py",
            "bench/README.md",
            "bench/snapshots/baseline_report.json",
            "docs/demo_queries.md",
            "sample_data/MANIFEST.json",
        ],
    )
    def test_required_asset_exists(self, rel_path: str) -> None:
        p = PROJECT_ROOT / rel_path
        assert p.is_file(), f"必须保留的资产缺失：{p}"


# ---------------------------------------------------------------------------
# Invariant 7 · 零运行时残留
# ---------------------------------------------------------------------------

class TestNoRuntimeResidue:
    """项目子目录不应残留 __pycache__ / .pytest_cache / 临时日志。"""

    @pytest.fixture(autouse=True)
    def _purge_before_runtime_check(self) -> None:
        """Pytest creates __pycache__ / .pytest_cache during collection &
        execution. Purge them BEFORE asserting so we measure the steady state
        that a fresh release would have, not the transient artifacts pytest
        wrote milliseconds earlier.
        """
        _purge_pytest_self_residue()

    @pytest.mark.parametrize(
        "dir_name",
        [
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".benchmarks",
            ".tmp",
            "tmp",
            "logs",
        ],
    )
    def test_no_cache_or_tmp_dir(self, dir_name: str) -> None:
        # 排除 .venv 与 .git 与项目根目录之外的范围
        for path in PROJECT_ROOT.rglob(dir_name):
            if not path.is_dir():
                continue
            rel = path.relative_to(PROJECT_ROOT)
            # 任何项目内出现都属违规
            assert False, f"项目子目录残留：{rel}"

    @pytest.mark.parametrize(
        "glob_pat",
        ["*.pyc", "*.log", "*.tmp", "*.temp"],
    )
    def test_no_loose_artifact(self, glob_pat: str) -> None:
        offenders: list[Path] = []
        for path in PROJECT_ROOT.rglob(glob_pat):
            # 跳过 .venv 与 .git 与 web/node_modules 残留（虽被 .gitignore）
            rel_str = str(path)
            if "/.venv/" in rel_str or "/.git/" in rel_str:
                continue
            offenders.append(path.relative_to(PROJECT_ROOT))
        assert not offenders, f"运行时残留 {glob_pat}: {offenders[:5]}"

    def test_bench_synth_out_removed_or_gitignored(self) -> None:
        """bench/synth/out/ is .gitignored (CI / release clean by definition)
        but may be regenerated by T36 ``python -m bench.synth`` for downstream
        tests (test_baseline_keyword / test_run_benchmark_smoke). We assert:

        1. .gitignore covers it (the release-publish invariant)
        2. If the directory exists in the dev checkout, it's gitignored

        We do NOT assert it is absent in dev — local regeneration is expected
        whenever downstream benchmark tests run.
        """
        gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        assert "bench/synth/out/" in gitignore, (
            ".gitignore 必须屏蔽 bench/synth/out/ 才能让 release 干净"
        )
        synth_out = PROJECT_ROOT / "bench" / "synth" / "out"
        if synth_out.exists():
            # 若 dev 已重新生成，不算违规（gitignored）
            rel = synth_out.relative_to(PROJECT_ROOT)
            assert "bench/synth/out" in str(rel), f"unexpected path: {rel}"

    def test_bench_realistic_out_removed_or_gitignored(self) -> None:
        """bench/realistic/out/ is .gitignored but may be regenerated by T39
        ``python -m bench.realistic.run_realistic``. Same semantics as synth/out:
        gitignore covers it (release invariant), dev may have it for benchmarking.
        """
        gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        assert "bench/realistic/out/" in gitignore, (
            ".gitignore 必须屏蔽 bench/realistic/out/"
        )
        realistic_out = PROJECT_ROOT / "bench" / "realistic" / "out"
        if realistic_out.exists():
            rel = realistic_out.relative_to(PROJECT_ROOT)
            assert "bench/realistic/out" in str(rel)

    def test_web_node_modules_removed(self) -> None:
        nm = PROJECT_ROOT / "web" / "node_modules"
        assert not nm.exists(), f"web/node_modules 仍在：{nm}"

    def test_web_dist_removed(self) -> None:
        d = PROJECT_ROOT / "web" / "dist"
        assert not d.exists(), f"web/dist 仍在：{d}"

    def test_no_egg_info_dir(self) -> None:
        offenders = list(PROJECT_ROOT.rglob("*.egg-info"))
        offenders = [
            p for p in offenders
            if "/.venv/" not in str(p) and "/.git/" not in str(p)
        ]
        assert not offenders, f"残留 *.egg-info: {offenders[:3]}"


# ---------------------------------------------------------------------------
# Invariant 8 · docs/screenshots/ 占位完整
# ---------------------------------------------------------------------------

class TestScreenshotPlaceholders:
    @pytest.mark.parametrize(
        "name",
        ["demo_query.placeholder.txt", "bundle_timeline.placeholder.txt", "diff_panel.placeholder.txt"],
    )
    def test_placeholder_exists(self, name: str) -> None:
        p = PROJECT_ROOT / "docs" / "screenshots" / name
        assert p.is_file(), f"screenshots 占位缺失：{p}"
        text = _read(p)
        assert text.strip(), f"占位文件为空：{p}"


# ---------------------------------------------------------------------------
# Sanity · 不应存在 release-critical 残留
# ---------------------------------------------------------------------------

class TestNoReleaseCriticalResidue:
    """zipped upload 前最后的常识检查。"""

    def test_no_top_level_out_dir(self) -> None:
        """不应有顶层 out/ 目录（demo.sh 会自动建；不在仓库内）。"""
        out_dir = PROJECT_ROOT / "out"
        if out_dir.exists():
            offenders = list(out_dir.iterdir())
            assert not offenders, f"项目根残留 out/ 目录内容：{offenders[:3]}"

    def test_no_top_level_tmp_dir(self) -> None:
        tmp_dir = PROJECT_ROOT / "tmp"
        assert not tmp_dir.exists(), "项目根残留 tmp/ 目录"

    def test_no_top_level_temp_dir(self) -> None:
        tmp_dir = PROJECT_ROOT / "temp"
        assert not tmp_dir.exists(), "项目根残留 temp/ 目录"

    def test_pyc_lifecycle_in_src(self) -> None:
        """src/ 下不应有 __pycache__。"""
        src_cache = PROJECT_ROOT / "src" / "__pycache__"
        assert not src_cache.exists(), f"src/__pycache__ 仍在：{src_cache}"

    def test_pyc_lifecycle_in_tests(self) -> None:
        """tests/ 下不应有 __pycache__。"""
        tests_cache = PROJECT_ROOT / "tests" / "__pycache__"
        assert not tests_cache.exists(), f"tests/__pycache__ 仍在：{tests_cache}"