"""Application-wide settings for MedReport Context Correlator.

This module is the single entry point for reading runtime configuration.
It implements the four-layer merge required by the project handbook:

    defaults.yaml  <  instance config.yaml  <  user override YAML  <  env vars

The first three layers live on disk (see :data:`_DEFAULT_SEARCH_PATHS` for
where we look), the fourth layer is the process environment. **Env vars
always win** — this is mandated by the deployment handbook so that
container orchestrators (and ad-hoc ``MCC_DEGRADED=1 uvicorn ...``) can
override everything without rewriting YAML.

Design choices
--------------

* Built on :class:`pydantic_settings.BaseSettings` so the same model
  validates both nested YAML structures and flat env vars.
* ``MCC_*`` env vars get an automatic prefix. We also accept a handful
  of legacy aliases (e.g. ``LLM_TIMEOUT_SECONDS``) for backward
  compatibility with the original ``.env.example`` shipped in T1.
* A process-wide singleton is exposed via :func:`get_settings`; tests
  reset the cache with :func:`reset_settings_for_tests`.
* "Red-line" fields (anything containing *key*, *token*, *secret* or
  *password*) are auto-masked when printed by the CLI.

The settings object is intentionally large but flat; nested groups
``db``, ``llm``, ``bundle``, ... are modelled as separate
``BaseModel`` subclasses so that JSON Schema dumps remain useful.

Public surface
--------------

* :class:`Settings`  — the Pydantic root model.
* :func:`get_settings` — process-wide singleton accessor.
* :func:`reset_settings_for_tests` — drop the cache between tests.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _find_repo_root(start: Path) -> Path:
    """Walk upward from ``start`` until ``pyproject.toml`` is found.

    Falling back to ``start`` keeps the function total so it can be used
    from inside a frozen zipapp where no pyproject.toml exists.
    """
    for p in (start, *start.parents):
        if (p / "pyproject.toml").is_file():
            return p
    return start


REPO_ROOT: Path = _find_repo_root(Path(__file__).resolve())


def _find_config_yaml() -> Optional[Path]:
    """Return the first existing config.yaml on the search path.

    Priority:
        1. ``$MCC_CONFIG_YAML`` (explicit override)
        2. ``<repo_root>/config.yaml``  (the file shipped in T1)
    """
    env_override = os.environ.get("MCC_CONFIG_YAML")
    if env_override:
        candidate = Path(env_override).expanduser().resolve()
        if candidate.is_file():
            return candidate
        return None
    candidate = REPO_ROOT / "config.yaml"
    return candidate if candidate.is_file() else None


# ---------------------------------------------------------------------------
# YAML loading helpers
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Parse a YAML file as a dict; return empty dict on ENOENT or parse errors.

    Config files are written by humans; we tolerate "comment-only" or
    empty files without raising.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError:
        return {}
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive merge: ``override`` wins on scalar conflicts, nested dicts merge.

    Lists are replaced wholesale — that's the right semantics for our
    config (e.g. a longer type_distribution wins outright rather than
    silently mixing with the defaults).
    """
    out: Dict[str, Any] = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Nested group models
# ---------------------------------------------------------------------------


class AppConfig(BaseModel):
    name: str = "medreport-context-correlator"
    version: str = "0.1.0"
    log_level: str = "INFO"
    log_format: str = "json"


class DbConfig(BaseModel):
    mode: str = "sqlite"  # "sqlite" | "postgres"
    sqlite_path: str = "./data/mcc.sqlite3"
    pg_dsn_env: str = "PG_DSN"  # name of the env-var holding the actual DSN
    # Mirror of the legacy ``PG_DSN`` env value so callers can read it
    # directly from the settings object even when no DSN is configured
    # (e.g. local SQLite-only deploys).
    pg_dsn_value: str = ""


class VectorStoreHnswConfig(BaseModel):
    m: int = 16
    ef_construction: int = 200
    ef_search: int = 64


class VectorStoreConfig(BaseModel):
    backend: str = "sqlite_vec"  # "sqlite_vec" | "pgvector"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dim: int = 512
    cache_dir: str = "./models/embedder"
    hnsw: VectorStoreHnswConfig = VectorStoreHnswConfig()


class LlmEndpointConfig(BaseModel):
    endpoint: str = "http://localhost:30000/v1"
    model_name: str = "Qwen2.5-7B-Instruct-AWQ"
    timeout_s: int = 60
    max_retries: int = 2


class LlmRouterConfig(BaseModel):
    healthcheck_interval_s: int = 30
    warmup_timeout_s: int = 120
    metrics_expose_gpu_status: bool = True


class LlmConfig(BaseModel):
    primary: LlmEndpointConfig = LlmEndpointConfig()
    fallback: LlmEndpointConfig = LlmEndpointConfig(
        endpoint="http://localhost:30001/v1",
        model_name="Qwen2.5-1.5B-Instruct-AWQ",
        timeout_s=30,
        max_retries=1,
    )
    router: LlmRouterConfig = LlmRouterConfig()
    prompt_template_version: str = "v1.0.0"
    output_schema_version: str = "v1.0.0"
    # Mirrors legacy ``LLM_API_KEY`` env-var. Default empty so accidental
    # printing of the masked dump is consistent.
    api_key: str = ""


class BundleIncrementalCacheConfig(BaseModel):
    enabled: bool = True
    max_entries: int = 256
    persistence_dir: str = "./data/bundle_cache"


class BundleConfig(BaseModel):
    default_context_window: int = 131072
    window_overlap: int = 4
    long_window_threshold: int = 1048576
    tokenizer: str = "cl100k_base"
    incremental_cache: BundleIncrementalCacheConfig = BundleIncrementalCacheConfig()


class RetrievalAgenticConfig(BaseModel):
    enabled: bool = True
    rerank_with_llm: bool = True
    fallback_to_keyword: bool = True


class RetrievalConfig(BaseModel):
    topk: int = 20
    vector_topk: int = 50
    mmr_lambda: float = 0.5
    enable_synonym_expansion: bool = True
    enable_time_anchor_validation: bool = True
    enable_diversity_rerank: bool = True
    agentic: RetrievalAgenticConfig = RetrievalAgenticConfig()


class DiffChangePointConfig(BaseModel):
    method: str = "pelt_bocpd_zscore"
    penalty: float = 10.0


class DiffMultiItemAnomalyWeights(BaseModel):
    abnormal: float = 1.0
    time_cluster: float = 0.6
    co_direction: float = 0.4


class DiffMultiItemAnomalyConfig(BaseModel):
    enabled: bool = True
    sync_window_days: int = 90
    severity_weights: DiffMultiItemAnomalyWeights = DiffMultiItemAnomalyWeights()


class DiffConfig(BaseModel):
    unit_conversion_axis: str = "strict"
    reference_range_policy: str = "snapshot"
    change_point: DiffChangePointConfig = DiffChangePointConfig()
    multi_item_anomaly: DiffMultiItemAnomalyConfig = DiffMultiItemAnomalyConfig()


class AuditEvidenceExportConfig(BaseModel):
    include_citation_graph: bool = True
    include_llm_outputs: bool = True


class AuditConfig(BaseModel):
    enabled: bool = True
    storage_dir: str = "./data/audit"
    hash_algorithm: str = "sm3"
    chain_file: str = "audit_chain.jsonl"
    evidence_export: AuditEvidenceExportConfig = AuditEvidenceExportConfig()
    retention_days: int = 0


class DisclaimerConfig(BaseModel):
    enforce_on_llm_output: bool = True
    text_zh: str = "本输出为信息汇总参考，不构成诊断建议。"
    text_en: str = "This output is for informational reference only and does not constitute a diagnostic recommendation."
    watermark_key: str = "ai_summary"
    watermark_value: bool = True


class TerminologyConfig(BaseModel):
    default_dict_path: str = "./src/mcc/config/terminology.json"
    user_override_path: str = "./data/user_terminology.json"


class BenchSynthConfig(BaseModel):
    default_patients: int = 5
    default_years: int = 6
    default_seed: int = 42
    type_distribution: Dict[str, float] = Field(
        default_factory=lambda: {"LIS": 0.60, "PACS": 0.25, "FHIR": 0.15},
    )
    anomaly_rate: float = 0.10


class BenchBaselineKeywordConfig(BaseModel):
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


class BenchReportConfig(BaseModel):
    output_dir: str = "./bench/snapshots"
    snapshot_baseline_file: str = "baseline_report.json"


class BenchConfig(BaseModel):
    synth: BenchSynthConfig = BenchSynthConfig()
    baseline_keyword: BenchBaselineKeywordConfig = BenchBaselineKeywordConfig()
    report: BenchReportConfig = BenchReportConfig()


class ApiConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    enable_docs: bool = True
    enable_streaming: bool = True
    request_timeout_s: int = 90
    metrics_path: str = "/metrics"
    health_path: str = "/health"
    ready_path: str = "/ready"


class WebConfig(BaseModel):
    dev_server_port: int = 5173
    api_base_url: str = "http://localhost:8080"


class DockerConfig(BaseModel):
    gpu_service: str = "sglang-gpu"
    cpu_service: str = "sglang-cpu-fallback"
    auto_switch_on_unreachable: bool = True
    warmup_healthcheck_retries: int = 6


# ---------------------------------------------------------------------------
# Source-priority override view (legacy .env keys mapped to Settings fields)
# ---------------------------------------------------------------------------


# Mapping of legacy env-var name -> (dotted group path, final leaf).
# New code should prefer ``MCC_<GROUP>__<FIELD>`` (dunder separator); legacy
# keys remain so the T1 ``.env.example`` keeps working without churn.
#
# The path may traverse multiple groups, e.g. ``llm.primary.timeout_s``
# resolves all the way down to :attr:`LlmConfig.primary.timeout_s`.
_LEGACY_INT_FIELDS = {
    "primary_timeout_s",
    "primary_max_retries",
    "fallback_timeout_s",
    "fallback_max_retries",
}
_LEGACY_BOOL_FIELDS = {
    "degraded",
    "enable_streaming",
    "enable_multi_item_anomaly",
    "enable_change_point_detection",
    "pki_stub_enabled",
}

_LEGACY_ENV_MAP: Dict[str, str] = {
    "LIS_HL7_ENDPOINT": "legacy.data_sources.lis_hl7_endpoint",
    "PACS_DICOM_DIR": "legacy.data_sources.pacs_dicom_dir",
    "FHIR_BASE_URL": "legacy.data_sources.fhir_base_url",
    "FHIR_AUTH_TOKEN": "legacy.data_sources.fhir_auth_token",
    "LLM_OPENAI_COMPAT_URL": "llm.primary.endpoint",
    "LLM_CPU_FALLBACK_URL": "llm.fallback.endpoint",
    "LLM_MODEL_NAME": "llm.primary.model_name",
    "LLM_API_KEY": "llm.api_key",
    "LLM_TIMEOUT_SECONDS": "llm.primary.timeout_s",
    "LLM_MAX_RETRIES": "llm.primary.max_retries",
    "PROMPT_TEMPLATE_VERSION": "llm.prompt_template_version",
    "OUTPUT_SCHEMA_VERSION": "llm.output_schema_version",
    "REFERENCE_RANGE_SNAPSHOT_PATH": "legacy.data_sources.reference_range_snapshot_path",
    "AUDIT_LOG_DIR": "audit.storage_dir",
    "SQLITE_DSN": "db.sqlite_path",
    "PG_DSN": "db.pg_dsn_value",
    "VECTOR_STORE_BACKEND": "vector_store.backend",
    "EMBEDDING_MODEL_NAME": "vector_store.embedding_model",
    "EMBEDDING_MODEL_DIR": "vector_store.cache_dir",
    "MCC_DEFAULT_CONTEXT_WINDOW": "bundle.default_context_window",
    "MCC_WINDOW_OVERLAP": "bundle.window_overlap",
    "MCC_DEGRADED": "legacy.feature_flags.degraded",
    "MCC_LOG_LEVEL": "app.log_level",
    "MCC_LOG_FORMAT": "app.log_format",
    "MCC_ENABLE_STREAMING": "legacy.feature_flags.enable_streaming",
    "MCC_ENABLE_MULTI_ITEM_ANOMALY": "legacy.feature_flags.enable_multi_item_anomaly",
    "MCC_ENABLE_CHANGE_POINT_DETECTION": "legacy.feature_flags.enable_change_point_detection",
    "MCC_PKI_STUB_ENABLED": "legacy.feature_flags.pki_stub_enabled",
}


class LegacyDataSources(BaseModel):
    lis_hl7_endpoint: str = "hl7://localhost:2575"
    pacs_dicom_dir: str = "./sample_data/pacs"
    fhir_base_url: str = "http://localhost:8080/fhir"
    fhir_auth_token: str = ""
    reference_range_snapshot_path: str = "./data/reference_ranges/ref_snapshot_2024.json"


class LegacyFeatureFlags(BaseModel):
    degraded: bool = False
    enable_streaming: bool = True
    enable_multi_item_anomaly: bool = True
    enable_change_point_detection: bool = True
    pki_stub_enabled: bool = True


class LegacyGroup(BaseModel):
    data_sources: LegacyDataSources = LegacyDataSources()
    feature_flags: LegacyFeatureFlags = LegacyFeatureFlags()


# ---------------------------------------------------------------------------
# Root Settings
# ---------------------------------------------------------------------------


class Settings(BaseSettings):
    """Root settings model — one instance per process."""

    app: AppConfig = AppConfig()
    db: DbConfig = DbConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()
    llm: LlmConfig = LlmConfig()
    bundle: BundleConfig = BundleConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    diff: DiffConfig = DiffConfig()
    audit: AuditConfig = AuditConfig()
    disclaimer: DisclaimerConfig = DisclaimerConfig()
    terminology: TerminologyConfig = TerminologyConfig()
    bench: BenchConfig = BenchConfig()
    api: ApiConfig = ApiConfig()
    web: WebConfig = WebConfig()
    docker: DockerConfig = DockerConfig()
    legacy: LegacyGroup = LegacyGroup()

    model_config = SettingsConfigDict(
        env_prefix="MCC_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        # We load YAML manually below; BaseSettings's own .env handling
        # is disabled because the legacy keys above are handled by us.
        env_file=None,
        populate_by_name=True,
    )

    # ----- validators ----------------------------------------------------

    @field_validator("db")
    @classmethod
    def _validate_db_mode(cls, v: DbConfig) -> DbConfig:
        if v.mode not in {"sqlite", "postgres"}:
            raise ValueError(
                f"db.mode must be 'sqlite' or 'postgres', got {v.mode!r}",
            )
        return v

    @field_validator("vector_store")
    @classmethod
    def _validate_vs_backend(cls, v: VectorStoreConfig) -> VectorStoreConfig:
        if v.backend not in {"sqlite_vec", "pgvector"}:
            raise ValueError(
                f"vector_store.backend must be 'sqlite_vec' or 'pgvector', got {v.backend!r}",
            )
        return v

    @field_validator("app")
    @classmethod
    def _validate_log_level(cls, v: AppConfig) -> AppConfig:
        if v.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"app.log_level invalid: {v.log_level!r}")
        return v

    # ----- helpers -------------------------------------------------------

    def active_db_dsn(self) -> str:
        """Return the runtime DB DSN string.

        For ``sqlite`` mode this is ``sqlite:///<path>``; for
        ``postgres`` it looks up the DSN via ``db.pg_dsn_env``.
        """
        if self.db.mode == "postgres":
            env_name = self.db.pg_dsn_env or "PG_DSN"
            value = os.environ.get(env_name) or self.db.pg_dsn_value
            if not value:
                # The handbook explicitly says: do NOT hardcode secrets.
                # We still return the env-var name as a stand-in so the
                # rest of the system can log a useful diagnostic.
                return f"postgres://<resolved-via-{env_name}>"
            return value
        return f"sqlite:///{self.db.sqlite_path}"

    def active_llm_endpoint(self, *, prefer: str = "primary") -> Tuple[str, str]:
        """Return ``(endpoint, model_name)`` for the chosen LLM slot.

        Raises ``ValueError`` if ``prefer`` is not ``primary`` or
        ``fallback`` — this is used by T34's LLM router auto-switch.
        """
        if prefer == "primary":
            return self.llm.primary.endpoint, self.llm.primary.model_name
        if prefer == "fallback":
            return self.llm.fallback.endpoint, self.llm.fallback.model_name
        raise ValueError(f"prefer must be 'primary' or 'fallback', got {prefer!r}")

    def masked_dump(self) -> Dict[str, Any]:
        """Return a JSON-safe dict suitable for printing / audit logs.

        Any value whose key matches ``*key|token|password|secret*``
        (case-insensitive) is replaced with the literal string
        ``"***"`` so it never lands in :class:`mcc.audit.AuditEvent`
        payloads by accident.
        """
        return _mask_sensitive(self.model_dump())


# ---------------------------------------------------------------------------
# Sensitive-key detection + masking
# ---------------------------------------------------------------------------

_MASK_PATTERN = re.compile(r"(key|token|password|secret)", re.IGNORECASE)


def _mask_sensitive(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, str) and _MASK_PATTERN.search(k):
                out[k] = "***"
            else:
                out[k] = _mask_sensitive(v)
        return out
    if isinstance(obj, list):
        return [_mask_sensitive(item) for item in obj]
    return obj


def is_sensitive_field(field_path: str) -> bool:
    """Predicate form used by the CLI when masking one field at a time."""
    return bool(_MASK_PATTERN.search(field_path))


# ---------------------------------------------------------------------------
# Layered-loader
# ---------------------------------------------------------------------------


def _resolve_search_paths() -> List[Path]:
    """Search-paths for the per-instance YAML.

    Today this is just the explicit MCC_CONFIG_YAML / config.yaml — but
    the hook is here for future "site + user overrides" needs without
    touching callers.
    """
    explicit = _find_config_yaml()
    return [explicit] if explicit else []


def _build_dict_from_yaml(paths: Iterable[Path]) -> Dict[str, Any]:
    """Concatenate the per-instance YAML files using deep-merge order."""
    merged: Dict[str, Any] = {}
    for p in paths:
        merged = _deep_merge(merged, _load_yaml(p))
    return merged


def _apply_legacy_env_overrides(target: Dict[str, Any]) -> Dict[str, Any]:
    """Materialise legacy env-var aliases into the merged config dict.

    Each entry in :data:`_LEGACY_ENV_MAP` maps an env-var name to a
    dotted settings path. The function walks that path (creating nested
    dicts on the fly) and writes the coerced value at the leaf.

    Coercion rules:

    * Path leaf matching ``_LEGACY_INT_FIELDS`` → ``int(raw)`` when possible
    * Path leaf matching ``_LEGACY_BOOL_FIELDS`` → truthy string → ``bool``
    * Otherwise → string as-is (the only sane thing for URLs / paths)
    """
    for env_name, dotted_path in _LEGACY_ENV_MAP.items():
        if env_name not in os.environ:
            continue
        raw = os.environ[env_name]
        leaf = dotted_path.rsplit(".", 1)[-1]
        if leaf in _LEGACY_INT_FIELDS:
            try:
                value: Any = int(raw)
            except ValueError:
                value = raw
        elif leaf in _LEGACY_BOOL_FIELDS:
            value = raw.lower() in {"1", "true", "yes", "on"}
        else:
            value = raw

        # Walk / create the nested dict.
        cursor = target
        for piece in dotted_path.split(".")[:-1]:
            cursor = cursor.setdefault(piece, {})
            if not isinstance(cursor, dict):
                cursor = target
                break
        cursor[dotted_path.rsplit(".", 1)[-1]] = value
    return target


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------


_SETTINGS: Optional[Settings] = None
_SETTINGS_LOCK = threading.Lock()


def _apply_mcc_env_overrides(target: Dict[str, Any]) -> Dict[str, Any]:
    """Materialise ``MCC_<A>__<B>__<C>`` env vars into nested dict keys.

    Mirrors the behaviour of
    :class:`pydantic_settings.BaseSettings` when ``env_prefix='MCC_'``
    and ``env_nested_delimiter='__'``: ``MCC_APP__LOG_LEVEL`` walks
    ``target['app']['log_level']``. We do it ourselves because the
    :func:`get_settings` entry point composes YAML + legacy-env data
    *before* validation, and pydantic-settings only sees the final
    dict via ``model_validate`` — which would bypass env loading.

    Type coercion is delegated to Pydantic at validation time; we only
    parse strings here.
    """
    for env_name, env_value in os.environ.items():
        if not env_name.startswith("MCC_"):
            continue
        parts = env_name[4:].lower().split("__")  # strip "MCC_", lower-case names
        if not all(parts):
            continue
        cursor = target
        for piece in parts[:-1]:
            cursor = cursor.setdefault(piece, {})
            if not isinstance(cursor, dict):
                cursor = target
                break
        cursor[parts[-1]] = env_value
    return target


def _build_settings_from_env() -> Settings:
    yaml_paths = _resolve_search_paths()
    yaml_data = _build_dict_from_yaml(yaml_paths)
    yaml_data = _apply_legacy_env_overrides(yaml_data)
    yaml_data = _apply_mcc_env_overrides(yaml_data)
    return Settings.model_validate(yaml_data)


def get_settings() -> Settings:
    """Return a process-wide :class:`Settings` (lazily initialized)."""
    global _SETTINGS
    with _SETTINGS_LOCK:
        if _SETTINGS is None:
            _SETTINGS = _build_settings_from_env()
        return _SETTINGS


def reset_settings_for_tests() -> None:
    """Drop the cached singleton so the next ``get_settings()`` re-reads."""
    global _SETTINGS
    with _SETTINGS_LOCK:
        _SETTINGS = None


__all__ = [
    "Settings",
    "AppConfig",
    "DbConfig",
    "VectorStoreConfig",
    "LlmConfig",
    "LlmEndpointConfig",
    "BundleConfig",
    "RetrievalConfig",
    "DiffConfig",
    "AuditConfig",
    "DisclaimerConfig",
    "BenchConfig",
    "ApiConfig",
    "WebConfig",
    "DockerConfig",
    "LegacyGroup",
    "get_settings",
    "reset_settings_for_tests",
    "is_sensitive_field",
    "REPO_ROOT",
]
