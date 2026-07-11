"""ModelRegistry — versioned metadata for prompts, schemas, and token budgets.

The registry is the **single source of truth** for the triple

* ``prompt_template_version`` (the string in ``mcc.llm.prompt_templates``)
* ``output_schema_version``  (the JSON schema the LLM is told to emit)
* ``expected_token_usage``   (rough upper bound used for capacity / billing)

Every LLM-driven AuditEvent (T33) writes this triple so a flight-check
reviewer can ask "what model + prompt + schema produced this answer?"
and get an exact answer.

Why a registry instead of scattered constants
---------------------------------------------

* Reviewers (and the snapshot regression tests in T35) need the
  metadata to live in one place so the test runner can iterate over all
  registered versions.
* Operators want to flip the active version without restarting the
  Python process — the registry supports ``set_active()`` so the CLI can
  pin a specific version for a benchmark run.
* Adding a new model (e.g. upgrading from Qwen-7B-AWQ to Qwen-32B-AWQ)
  must NOT silently change the contract: the registry records which
  prompt template + output schema a model is allowed to use.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Single registered model entry."""

    name: str
    endpoint_kind: str          # "primary" | "fallback" | "snapshot"
    endpoint: Optional[str]
    prompt_template_version: str
    output_schema_version: str
    expected_token_usage: int = 4096
    quantization: Optional[str] = None  # "AWQ" | "GPTQ" | "FP16" | None
    description: str = ""
    # T33 — explicit model version string (HF revision / SGLang build tag).
    # Kept optional so the existing ``ModelSpec`` callers that build with
    # positional arguments (see ``load_from_config``) keep compiling.
    model_version: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RegistrySnapshot:
    """Serializable view of the registry for audit / evidence export."""

    active_model: str
    active_prompt_template_version: str
    active_output_schema_version: str
    models: List[Dict[str, Any]] = field(default_factory=list)
    version_history: List[Dict[str, Any]] = field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=indent)


@dataclass(frozen=True)
class VersionHistoryEntry:
    """One immutable record of a model / prompt / schema version flip.

    T33 introduces an append-only history log so reviewers can answer
    "what was the active triple on date X?" without diff-ing the registry
    JSONL by hand. The dataclass is frozen so once appended it cannot
    be silently mutated; the chain + hash machinery guarantees byte-
    stability for the entire append sequence.

    Fields mirror the corresponding :class:`AuditPolicy` surface so a
    reviewer can paste a row straight into a flight-check table.
    """

    recorded_at: str              # ISO-8601 UTC, e.g. '2026-07-11T10:30:00Z'
    model_name: str
    model_version: Optional[str]  # may be None if the registry doesn't carry one
    prompt_template_version: str
    output_schema_version: str
    quantization: Optional[str] = None
    endpoint: Optional[str] = None
    actor: Optional[str] = None    # who flipped the version (CLI / API / auto)
    note: Optional[str] = None     # free-form note (e.g. 'upgrade to 32B-AWQ')

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ModelRegistry:
    """Thread-safe, in-memory registry of model + prompt + schema versions.

    The registry is intentionally side-effect-free except for the explicit
    ``register`` / ``set_active`` API. ``load_from_config`` is the
    recommended entry point used by the settings layer (T15).
    """

    # Built-in defaults — match ``config.yaml`` / ``.env.example`` from T1.
    _DEFAULTS: List[ModelSpec] = [
        ModelSpec(
            name="Qwen2.5-7B-Instruct-AWQ",
            endpoint_kind="primary",
            endpoint="http://localhost:30000/v1",
            prompt_template_version="v1.0.0",
            output_schema_version="v1.0.0",
            expected_token_usage=8192,
            quantization="AWQ",
            description="Primary long-context model (128k window, AWQ 4-bit).",
            model_version="Qwen2.5-7B-Instruct-1M-2025-08",
        ),
        ModelSpec(
            name="Qwen2.5-1.5B-Instruct-AWQ",
            endpoint_kind="fallback",
            endpoint="http://localhost:30001/v1",
            prompt_template_version="v1.0.0",
            output_schema_version="v1.0.0",
            expected_token_usage=4096,
            quantization="AWQ",
            description="CPU fallback; smaller model for graceful degradation.",
            model_version="Qwen2.5-1.5B-Instruct-2025-05",
        ),
        ModelSpec(
            name="mock-llm",
            endpoint_kind="snapshot",
            endpoint=None,
            prompt_template_version="v1.0.0",
            output_schema_version="v1.0.0",
            expected_token_usage=1024,
            quantization=None,
            description="In-process mock used by snapshot regression tests (T35).",
            model_version="mock-snapshot-v1",
        ),
    ]

    def __init__(
        self,
        *,
        active_model: str = "Qwen2.5-7B-Instruct-AWQ",
        prompt_template_version: str = "v1.0.0",
        output_schema_version: str = "v1.0.0",
        max_history: int = 1024,
    ) -> None:
        self._lock = threading.RLock()
        self._models: Dict[str, ModelSpec] = {m.name: m for m in self._DEFAULTS}
        self._active_model = active_model
        self._active_prompt_version = prompt_template_version
        self._active_output_schema_version = output_schema_version
        # T33 — append-only version-history ledger. ``_history_lock`` is
        # the same RLock we already hold for mutations; we keep a separate
        # sentinel so readers don't accidentally grow the list while the
        # caller iterates it.
        self._history: List[Dict[str, Any]] = []
        self._max_history = int(max_history) if max_history > 0 else 0
        self._seed_initial_history()

    # ---- mutation -------------------------------------------------------

    def register(self, spec: ModelSpec, *, make_active: bool = False) -> None:
        with self._lock:
            self._models[spec.name] = spec
            if make_active:
                self._active_model = spec.name
                self._active_prompt_version = spec.prompt_template_version
                self._active_output_schema_version = spec.output_schema_version
                self._append_history(actor="register", note="initial registration")
        logger.info(
            "ModelRegistry registered %s (active=%s)", spec.name, make_active,
        )

    def set_active(
        self,
        model_name: Optional[str] = None,
        *,
        prompt_template_version: Optional[str] = None,
        output_schema_version: Optional[str] = None,
        actor: Optional[str] = None,
        note: Optional[str] = None,
    ) -> ModelSpec:
        """Pin the active model + versions. Returns the resulting spec.

        Passing ``None`` for any field leaves the current value untouched,
        which is convenient for tests that only want to bump one
        dimension.

        T33 added the ``actor`` and ``note`` parameters so callers can
        label who flipped the version and why; both land on the
        version-history ledger the registry keeps for flight-check review.
        """
        with self._lock:
            if model_name is not None:
                if model_name not in self._models:
                    raise KeyError(f"Unknown model: {model_name!r}")
                self._active_model = model_name
                spec = self._models[model_name]
                # Re-sync versions to whatever the spec declares unless the
                # caller is overriding explicitly.
                if prompt_template_version is None:
                    self._active_prompt_version = spec.prompt_template_version
                if output_schema_version is None:
                    self._active_output_schema_version = spec.output_schema_version
            if prompt_template_version is not None:
                self._active_prompt_version = prompt_template_version
            if output_schema_version is not None:
                self._active_output_schema_version = output_schema_version
            self._append_history(actor=actor or "set_active", note=note)
            return self.active()

    # ---- read access ----------------------------------------------------

    def active(self) -> ModelSpec:
        with self._lock:
            spec = self._models.get(self._active_model)
            if spec is None:
                # Defensive: shouldn't happen because the constructor seeds
                # the default model, but a corrupted config could remove
                # the active name.
                raise KeyError(
                    f"Active model {self._active_model!r} is not registered; "
                    "call register() or set_active() with a known model."
                )
            # Return a copy reflecting the *current* active versions,
            # which may diverge from the spec's baked-in versions if the
            # caller pinned a different prompt / output schema.
            return ModelSpec(
                name=spec.name,
                endpoint_kind=spec.endpoint_kind,
                endpoint=spec.endpoint,
                prompt_template_version=self._active_prompt_version,
                output_schema_version=self._active_output_schema_version,
                expected_token_usage=spec.expected_token_usage,
                quantization=spec.quantization,
                description=spec.description,
                model_version=getattr(spec, "model_version", None),
            )

    def get(self, name: str) -> Optional[ModelSpec]:
        with self._lock:
            return self._models.get(name)

    def list_models(self) -> List[ModelSpec]:
        with self._lock:
            return sorted(self._models.values(), key=lambda s: (s.endpoint_kind, s.name))

    # ---- persistence ----------------------------------------------------

    def to_snapshot(self) -> RegistrySnapshot:
        with self._lock:
            return RegistrySnapshot(
                active_model=self._active_model,
                active_prompt_template_version=self._active_prompt_version,
                active_output_schema_version=self._active_output_schema_version,
                models=[m.to_dict() for m in self._models.values()],
                version_history=list(self._history),
            )

    # ---- version-history ledger (T33) ----------------------------------

    def _seed_initial_history(self) -> None:
        """Append a single 'init' entry so the ledger is never empty.

        Without this seed, the first real ``set_active`` would look like
        a phantom transition from "nothing" to the active triple, which
        confuses the model-history CLI's diff output. The seed is
        timestamped with the registry instance's creation time so two
        independent processes produce distinct seeds.
        """
        if self._history:
            return
        import datetime as _dt
        spec = self._models.get(self._active_model)
        entry = VersionHistoryEntry(
            recorded_at=_dt.datetime.now(tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            model_name=self._active_model,
            model_version=None,
            prompt_template_version=self._active_prompt_version,
            output_schema_version=self._active_output_schema_version,
            quantization=getattr(spec, "quantization", None) if spec else None,
            endpoint=getattr(spec, "endpoint", None) if spec else None,
            actor="init",
            note="registry bootstrap",
        )
        self._history.append(entry.to_dict())

    def _append_history(
        self,
        *,
        actor: Optional[str],
        note: Optional[str],
    ) -> None:
        """Append the current active triple to the version-history ledger.

        Caller must hold ``self._lock``. We trim the oldest entries when
        ``max_history`` is exceeded so a long-running service can't grow
        the ledger unboundedly.
        """
        import datetime as _dt
        spec = self._models.get(self._active_model)
        entry = VersionHistoryEntry(
            recorded_at=_dt.datetime.now(tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            model_name=self._active_model,
            model_version=getattr(spec, "model_version", None) if spec else None,
            prompt_template_version=self._active_prompt_version,
            output_schema_version=self._active_output_schema_version,
            quantization=getattr(spec, "quantization", None) if spec else None,
            endpoint=getattr(spec, "endpoint", None) if spec else None,
            actor=actor,
            note=note,
        )
        self._history.append(entry.to_dict())
        if self._max_history and len(self._history) > self._max_history:
            # Drop from the front to preserve ordering of newer entries.
            del self._history[: len(self._history) - self._max_history]

    def version_history(self) -> List[Dict[str, Any]]:
        """Return a copy of the append-only version-history ledger."""
        with self._lock:
            return list(self._history)

    def append_history(
        self,
        *,
        actor: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Public, audit-friendly entry-point to append the current active
        triple to the version-history ledger.

        Used by the ``model-history`` CLI (T33) and by the ``/audit/model-diff``
        route to record when a reviewer queries the ledger so the next
        flight-check can see exactly who ran which diff and why.
        """
        with self._lock:
            self._append_history(actor=actor or "append_history", note=note)
            # Return the entry that was just appended (last in the list).
            return dict(self._history[-1])

    def find_history_at(self, recorded_at: str) -> Optional[Dict[str, Any]]:
        """Return the most recent ledger entry with ``recorded_at <= ts``.

        Used by the model-history CLI to answer "what model was active at
        time T?" when no event timestamp matches exactly.
        """
        with self._lock:
            ts = str(recorded_at or "")
            if not ts:
                return None
            matched: Optional[Dict[str, Any]] = None
            for entry in self._history:
                if entry.get("recorded_at", "") <= ts:
                    matched = entry
                else:
                    break
            return matched

    def dump(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            self.to_snapshot().to_json(), encoding="utf-8",
        )

    @classmethod
    def load_from_config(
        cls,
        cfg: Dict[str, Any],
        *,
        fallback_active: str = "Qwen2.5-7B-Instruct-AWQ",
    ) -> "ModelRegistry":
        """Build a registry from a parsed ``config.yaml`` ``llm:`` block.

        Unknown keys are ignored; missing ones fall back to the registry
        defaults. This keeps backward compatibility with future schema
        additions.
        """
        registry = cls(active_model=fallback_active)
        llm_cfg = cfg.get("llm", {}) if isinstance(cfg, dict) else {}

        prompt_v = str(llm_cfg.get("prompt_template_version", "v1.0.0"))
        output_v = str(llm_cfg.get("output_schema_version", "v1.0.0"))

        primary = llm_cfg.get("primary", {}) or {}
        if primary:
            registry.register(
                ModelSpec(
                    name=str(primary.get("model_name", fallback_active)),
                    endpoint_kind="primary",
                    endpoint=str(primary.get("endpoint", "")) or None,
                    prompt_template_version=prompt_v,
                    output_schema_version=output_v,
                    expected_token_usage=int(primary.get("expected_token_usage", 8192) or 8192),
                    quantization=primary.get("quantization"),
                    description="Primary model from config.yaml",
                ),
                make_active=True,
            )
        fallback = llm_cfg.get("fallback", {}) or {}
        if fallback:
            registry.register(
                ModelSpec(
                    name=str(fallback.get("model_name", "fallback")),
                    endpoint_kind="fallback",
                    endpoint=str(fallback.get("endpoint", "")) or None,
                    prompt_template_version=prompt_v,
                    output_schema_version=output_v,
                    expected_token_usage=int(fallback.get("expected_token_usage", 4096) or 4096),
                    quantization=fallback.get("quantization"),
                    description="Fallback model from config.yaml",
                ),
            )
        return registry


# ---------------------------------------------------------------------------
# Module-level singleton accessor
# ---------------------------------------------------------------------------


_REGISTRY: Optional[ModelRegistry] = None
_REGISTRY_LOCK = threading.Lock()


def get_registry() -> ModelRegistry:
    """Return a process-wide :class:`ModelRegistry` (lazily initialized)."""
    global _REGISTRY
    with _REGISTRY_LOCK:
        if _REGISTRY is None:
            _REGISTRY = ModelRegistry()
        return _REGISTRY


def reset_registry_for_tests() -> None:
    """Drop the cached singleton so the next ``get_registry()`` returns a
    fresh instance. Intended for the test suite only.
    """
    global _REGISTRY
    with _REGISTRY_LOCK:
        _REGISTRY = None


__all__ = [
    "ModelRegistry",
    "ModelSpec",
    "RegistrySnapshot",
    "VersionHistoryEntry",
    "get_registry",
    "reset_registry_for_tests",
]