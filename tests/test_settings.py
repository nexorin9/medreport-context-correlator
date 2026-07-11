"""Tests for :mod:`mcc.config.settings` and the ``mcc-config-print`` CLI.

Coverage map (mirrors the T15 acceptance criteria):

* Defaults-only path — every group in the schema is reachable, and
  ``get_settings()`` returns sane values without any YAML or env input.
* Multi-layer YAML merge — instance YAML overrides defaults, deep
  merge (not shallow) survives nested dict updates.
* Env-var override — legacy aliases and ``MCC_*`` prefixes both win
  over YAML.
* Validation — bad modes are rejected with ``ValueError``.
* Masking — sensitive fields (key/token/password/secret) are replaced
  with ``***`` in the dump but visible to the CLI when ``--no-mask``
  is passed.
* ``mcc-config-print`` CLI — table output, JSON output, --key
  filtering, and the red warning banner in ``--no-mask`` mode.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mcc.config import __main__ as config_main
from mcc.config.settings import (
    Settings,
    get_settings,
    is_sensitive_field,
    reset_settings_for_tests,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_settings_between_tests(monkeypatch):
    """Reset the singleton + clear relevant env so each test starts clean.

    Per-test isolation matters: ``Settings`` is cached in a module
    global so previous tests can contaminate the next one if we don't
    reset.
    """
    reset_settings_for_tests()
    # Clear every variable that could influence the resolver.
    for var in (
        "MCC_CONFIG_YAML",
        "LLM_TIMEOUT_SECONDS",
        "LLM_API_KEY",
        "LLM_OPENAI_COMPAT_URL",
        "LLM_CPU_FALLBACK_URL",
        "PROMPT_TEMPLATE_VERSION",
        "OUTPUT_SCHEMA_VERSION",
        "PG_DSN",
        "AUDIT_LOG_DIR",
        "SQLITE_DSN",
        "EMBEDDING_MODEL_NAME",
        "MCC_DEGRADED",
        "MCC_LOG_LEVEL",
        "MCC_ENABLE_STREAMING",
        "FHIR_AUTH_TOKEN",
        "MCC_DB__MODE",
        "MCC_LLM__PROMPT_TEMPLATE_VERSION",
    ):
        monkeypatch.delenv(var, raising=False)
    yield
    reset_settings_for_tests()


@pytest.fixture()
def yaml_path(tmp_path: Path) -> Path:
    """Write a config.yaml in tmp_path and set MCC_CONFIG_YAML to point at it."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "app:\n"
        "  log_level: WARNING\n"
        "  log_format: console\n"
        "db:\n"
        "  mode: postgres\n"
        "  pg_dsn_env: PG_DSN\n"
        "vector_store:\n"
        "  backend: pgvector\n"
        "  embedding_dim: 1024\n"
        "llm:\n"
        "  prompt_template_version: v9.9.9\n"
        "bundle:\n"
        "  default_context_window: 65536\n",
        encoding="utf-8",
    )
    return config_path


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


class TestDefaults:
    def test_get_settings_returns_instance(self):
        s = get_settings()
        assert isinstance(s, Settings)

    def test_default_app_metadata(self):
        s = get_settings()
        assert s.app.name == "medreport-context-correlator"
        assert s.app.log_level == "INFO"
        assert s.app.log_format == "json"

    def test_default_db_is_sqlite(self):
        s = get_settings()
        assert s.db.mode == "sqlite"
        dsn = s.active_db_dsn()
        assert dsn.startswith("sqlite:///")

    def test_default_vector_store_is_sqlite_vec(self):
        s = get_settings()
        assert s.vector_store.backend == "sqlite_vec"
        assert s.vector_store.embedding_dim == 512

    def test_default_llm_endpoints(self):
        s = get_settings()
        assert s.llm.primary.model_name.startswith("Qwen")
        assert s.llm.fallback.endpoint.endswith(":30001/v1")
        assert s.llm.prompt_template_version == "v1.0.0"

    def test_default_bundle_window(self):
        s = get_settings()
        assert s.bundle.default_context_window == 131072
        assert s.bundle.tokenizer == "cl100k_base"

    def test_default_audit_and_disclaimer(self):
        s = get_settings()
        assert s.audit.hash_algorithm == "sm3"
        assert s.audit.chain_file == "audit_chain.jsonl"
        assert s.disclaimer.enforce_on_llm_output is True
        assert "不构成诊断建议" in s.disclaimer.text_zh

    def test_default_active_db_dsn_postgres_returns_env_name(self, monkeypatch):
        """When db.mode=postgres with no PG_DSN we expose the env name rather than a fake DSN."""
        monkeypatch.setenv("MCC_DB__MODE", "postgres")
        reset_settings_for_tests()
        s = get_settings()
        dsn = s.active_db_dsn()
        assert dsn.startswith("postgres://<resolved-via-")
        assert "PG_DSN" in dsn


# ---------------------------------------------------------------------------
# Multi-layer YAML merging
# ---------------------------------------------------------------------------


class TestYamlLayering:
    def test_yaml_overrides_defaults(self, monkeypatch, yaml_path: Path):
        monkeypatch.setenv("MCC_CONFIG_YAML", str(yaml_path))
        reset_settings_for_tests()
        s = get_settings()
        # Deep-merged from YAML
        assert s.app.log_level == "WARNING"
        assert s.app.log_format == "console"
        assert s.db.mode == "postgres"
        assert s.vector_store.embedding_dim == 1024
        assert s.vector_store.backend == "pgvector"
        # Untouched fields stay at defaults
        assert s.app.name == "medreport-context-correlator"
        assert s.vector_store.embedding_model == "BAAI/bge-small-zh-v1.5"

    def test_deep_merge_does_not_clobber_siblings(self, monkeypatch, yaml_path: Path):
        """Setting ``db.mode`` in YAML must not erase ``db.sqlite_path``."""
        monkeypatch.setenv("MCC_CONFIG_YAML", str(yaml_path))
        reset_settings_for_tests()
        s = get_settings()
        assert s.db.mode == "postgres"
        assert s.db.sqlite_path == "./data/mcc.sqlite3"  # default kept

    def test_missing_yaml_falls_back_to_defaults(self, monkeypatch):
        # Ensure MCC_CONFIG_YAML does NOT point at anything.
        monkeypatch.delenv("MCC_CONFIG_YAML", raising=False)
        reset_settings_for_tests()
        s = get_settings()
        assert s.app.name == "medreport-context-correlator"
        assert s.db.mode == "sqlite"

    def test_empty_yaml_falls_back_to_defaults(self, monkeypatch, tmp_path: Path):
        empty = tmp_path / "empty.yaml"
        empty.write_text("# nothing here\n", encoding="utf-8")
        monkeypatch.setenv("MCC_CONFIG_YAML", str(empty))
        reset_settings_for_tests()
        s = get_settings()
        assert s.app.name == "medreport-context-correlator"

    def test_corrupt_yaml_falls_back_to_defaults(self, monkeypatch, tmp_path: Path):
        bad = tmp_path / "broken.yaml"
        bad.write_text("foo: [unbalanced", encoding="utf-8")
        monkeypatch.setenv("MCC_CONFIG_YAML", str(bad))
        reset_settings_for_tests()
        s = get_settings()
        # Defaults still applied because the bad file yields {}.
        assert s.app.name == "medreport-context-correlator"


# ---------------------------------------------------------------------------
# Env-var override
# ---------------------------------------------------------------------------


class TestEnvOverrides:
    def test_mcc_prefix_override_wins_over_yaml(self, monkeypatch, yaml_path: Path):
        monkeypatch.setenv("MCC_CONFIG_YAML", str(yaml_path))
        monkeypatch.setenv("MCC_APP__LOG_LEVEL", "ERROR")
        reset_settings_for_tests()
        s = get_settings()
        # Env wins
        assert s.app.log_level == "ERROR"
        # YAML still in effect for other keys
        assert s.db.mode == "postgres"

    def test_legacy_alias_prompt_template_version(self, monkeypatch):
        monkeypatch.setenv("PROMPT_TEMPLATE_VERSION", "v7.0.0")
        reset_settings_for_tests()
        s = get_settings()
        assert s.llm.prompt_template_version == "v7.0.0"

    def test_legacy_alias_bool_coercion(self, monkeypatch):
        monkeypatch.setenv("MCC_DEGRADED", "1")
        reset_settings_for_tests()
        s = get_settings()
        assert s.legacy.feature_flags.degraded is True

    def test_legacy_alias_int_coercion(self, monkeypatch):
        monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "7")
        reset_settings_for_tests()
        s = get_settings()
        # Field mapped to llm.primary.timeout_s via legacy aliases.
        assert s.llm.primary.timeout_s == 7

    def test_legacy_alias_pg_dsn_value(self, monkeypatch):
        monkeypatch.setenv("PG_DSN", "postgresql://x:y@host:5432/db")
        reset_settings_for_tests()
        s = get_settings()
        assert s.db.pg_dsn_value == "postgresql://x:y@host:5432/db"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_invalid_db_mode_rejected(self):
        with pytest.raises(ValueError, match="db.mode"):
            Settings.model_validate({"db": {"mode": "mongodb"}})

    def test_invalid_vector_store_backend_rejected(self):
        with pytest.raises(ValueError, match="vector_store.backend"):
            Settings.model_validate({"vector_store": {"backend": "redis"}})

    def test_invalid_log_level_rejected(self):
        with pytest.raises(ValueError, match="app.log_level"):
            Settings.model_validate({"app": {"log_level": "VERBOSE"}})

    def test_unknown_keys_are_ignored(self):
        # Extra keys should not raise — pydantic-settings is configured
        # with extra="ignore" for forward compatibility.
        s = Settings.model_validate({"totally_unrelated": {"x": 1}})
        assert isinstance(s, Settings)


# ---------------------------------------------------------------------------
# Sensitive-field masking
# ---------------------------------------------------------------------------


class TestMasking:
    def test_is_sensitive_field(self):
        assert is_sensitive_field("llm.api_key")
        assert is_sensitive_field("db.PASSWORD")
        assert is_sensitive_field("audit.oauth_token")
        assert is_sensitive_field("flag.with.SECRET_name")
        assert not is_sensitive_field("llm.endpoint")
        assert not is_sensitive_field("db.mode")

    def test_masked_dump_redacts_strings_only(self):
        s = Settings.model_validate({
            "llm": {
                "primary": {"endpoint": "http://example/", "model_name": "demo"},
                "api_key": "sk-supersecret",
            },
            "audit": {"storage_dir": "/tmp/safe"},
        })
        masked = s.masked_dump()
        assert masked["llm"]["api_key"] == "***"
        assert masked["llm"]["primary"]["endpoint"] == "http://example/"
        assert masked["audit"]["storage_dir"] == "/tmp/safe"

    def test_masking_does_not_recursively_eat_nested_safe_strings(self):
        s = Settings.model_validate({
            "disclaimer": {"text_zh": "包含 key 字面量但被识别为 safe"},
        })
        masked = s.masked_dump()
        # text_zh is not a sensitive field path; the value must pass through.
        assert masked["disclaimer"]["text_zh"] == "包含 key 字面量但被识别为 safe"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestConfigCli:
    @pytest.fixture()
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_table_default(self, runner):
        result = runner.invoke(config_main.app, [])
        assert result.exit_code == 0, result.output
        assert "app.name" in result.output
        assert "db.mode" in result.output

    def test_json_output_is_valid_json(self, runner):
        result = runner.invoke(config_main.app, ["--json"])
        assert result.exit_code == 0, result.output
        parsed = json.loads(result.output)
        assert "app" in parsed
        assert "llm" in parsed

    def test_key_filter(self, runner, yaml_path):
        os.environ["MCC_CONFIG_YAML"] = str(yaml_path)
        reset_settings_for_tests()
        result = runner.invoke(config_main.app, ["--key", "llm", "--json"])
        assert result.exit_code == 0, result.output
        parsed = json.loads(result.output)
        assert all(p.startswith("llm.") for p in parsed.keys())
        # And nothing about db.* leaked through.
        assert not any(p.startswith("db.") for p in parsed.keys())
        os.environ.pop("MCC_CONFIG_YAML", None)

    def test_no_mask_redacts_api_key_printed_verbatim_with_warning(
        self, runner, monkeypatch
    ):
        monkeypatch.setenv("LLM_API_KEY", "sk-leakable")
        reset_settings_for_tests()
        result = runner.invoke(config_main.app, ["--no-mask", "--key", "llm"])
        assert result.exit_code == 0, result.output
        assert "sk-leakable" in result.output
        # The red warning banner must be present to alert the operator.
        assert "WARNING" in result.output

    def test_default_masks_api_key(self, runner, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "sk-should-not-leak")
        reset_settings_for_tests()
        result = runner.invoke(config_main.app, ["--key", "llm"])
        assert result.exit_code == 0, result.output
        assert "sk-should-not-leak" not in result.output
        assert "***" in result.output

    def test_key_with_no_match_emits_warning(self, runner):
        result = runner.invoke(config_main.app, ["--key", "nonsense-group"])
        assert result.exit_code == 0, result.output
        assert "warning" in result.output.lower()

    def test_refresh_drops_cache(self, runner, monkeypatch, yaml_path):
        # First call without YAML.
        reset_settings_for_tests()
        runner.invoke(config_main.app, ["--json"])
        # Now point env at YAML, refresh, expect change.
        monkeypatch.setenv("MCC_CONFIG_YAML", str(yaml_path))
        result = runner.invoke(config_main.app, ["--refresh", "--json"])
        assert result.exit_code == 0, result.output
        parsed = json.loads(result.output)
        # JSON keeps nested structure intact so operators can pipe to jq.
        assert parsed["db"]["mode"] == "postgres"
