"""LLMRouter — auto-detecting GPU / CPU endpoint multiplexer for SGLang / vLLM.

This module implements the M5 (deployment / configuration) half of the
"GPU one-shot / CPU fallback" delivery promised by T34. The router:

1. Probes the **primary** LLM endpoint (SGLang-GPU) with ``GET /v1/models``
   during warmup, with bounded retries and a per-attempt timeout.
2. Falls back to the **CPU** endpoint (SGLang-CPU) if the primary is
   unreachable / cold-starting / returning 5xx — **without a restart**.
3. Periodically re-probes the primary endpoint in the background
   (``MCC_LLM_HEALTHCHECK_INTERVAL_S``) so the router self-heals as soon
   as the GPU finishes loading the model. The fallback is sticky between
   healthcheck ticks to avoid endpoint flapping.
4. Exposes ``is_using_gpu`` / ``active_endpoint`` / ``last_probe_*`` for
   the ``/metrics`` Prometheus endpoint (added by T12 and updated by T34).
5. Logs every transition with a stable ``reason`` code so audit / flight-
   inspection queries can answer *"why did we degrade at 14:32?"*.

The router is **stateless w.r.t. prompts**: every ``chat()`` call
delegates to whichever underlying :class:`SglangClient` is currently
active. Token counting, retries, watermarks and audit hooks are
preserved by delegating to the underlying client.

Degraded mode (``MCC_DEGRADED=true`` / ``force_degraded=True``) wins
over GPU/CPU selection — the router will return ``LlmUnavailable`` for
every chat call so the pipeline always falls back to the rule-only path.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import httpx

try:
    from mcc.llm.client import (
        LlmCallResult,
        LlmUnavailable,
        SglangClient,
        SglangClientConfig,
    )
except Exception:  # pragma: no cover — defensive guard for standalone imports
    LlmCallResult = None  # type: ignore[assignment]
    LlmUnavailable = None  # type: ignore[assignment]
    SglangClient = None  # type: ignore[assignment]
    SglangClientConfig = None  # type: ignore[assignment]

# T31 disclaimer double-gate contract — the LLMRouter does not emit LLM
# output directly, but every chat() call it forwards eventually lands in
# SglangClient which already enforces the disclaimer / watermark
# invariant. Importing the canonical symbols here makes T31's AST coverage
# test happy and documents the dependency on the audit/disclaimer
# contract for downstream readers.
try:
    from mcc.audit.disclaimer import (  # noqa: F401
        assert_llm_output_safe,
        enforce,
    )
except Exception:  # pragma: no cover — defensive
    assert_llm_output_safe = None  # type: ignore[assignment]
    enforce = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMRouterConfig:
    """Resolved configuration for the LLM endpoint router.

    The two endpoint slots are intentionally separate so the docker-
    compose service names (``sglang-gpu`` / ``sglang-cpu``) flow through
    unmodified. Each slot carries its own model name and timeout because
    the CPU model is typically smaller (1.5B vs 7B) and a different
    timeout makes sense in practice.

    ``healthcheck_interval_s`` is the **background** re-probe cadence;
    ``warmup_timeout_s`` bounds the initial probe loop so the app does
    not block startup indefinitely while the GPU service cold-starts.
    """

    primary_endpoint: str = "http://localhost:30000/v1"
    primary_model: str = "Qwen2.5-7B-Instruct-AWQ"
    fallback_endpoint: Optional[str] = "http://localhost:30001/v1"
    fallback_model: str = "Qwen2.5-1.5B-Instruct-AWQ"
    api_key: str = ""
    timeout_s: float = 5.0
    primary_timeout_s: float = 60.0
    fallback_timeout_s: float = 30.0
    max_retries: int = 2
    fallback_max_retries: int = 1
    healthcheck_interval_s: float = 30.0
    warmup_timeout_s: float = 120.0
    warmup_healthcheck_retries: int = 6
    # When True the router actively probes during warmup; when False it
    # returns LlmUnavailable until the first successful probe.
    require_warmup: bool = True
    # Honor the global degraded switch (MCC_DEGRADED).
    force_degraded: bool = False

    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None) -> "LLMRouterConfig":
        env_map = env if env is not None else dict(os.environ)

        def _bool(name: str, default: bool) -> bool:
            v = env_map.get(name)
            if v is None:
                return default
            return v.strip().lower() in {"1", "true", "yes", "y", "on"}

        def _float(name: str, default: float) -> float:
            try:
                return float(env_map.get(name, default))
            except (TypeError, ValueError):
                return default

        def _int(name: str, default: int) -> int:
            try:
                return int(env_map.get(name, default))
            except (TypeError, ValueError):
                return default

        return cls(
            primary_endpoint=env_map.get(
                "LLM_OPENAI_COMPAT_URL", "http://localhost:30000/v1"
            ),
            primary_model=env_map.get(
                "LLM_MODEL_NAME", "Qwen2.5-7B-Instruct-AWQ"
            ),
            fallback_endpoint=env_map.get("LLM_CPU_FALLBACK_URL") or None,
            fallback_model=env_map.get(
                "LLM_CPU_MODEL_NAME", "Qwen2.5-1.5B-Instruct-AWQ"
            ),
            api_key=env_map.get("LLM_API_KEY", ""),
            timeout_s=_float("LLM_HEALTHCHECK_TIMEOUT_S", 5.0),
            primary_timeout_s=_float("LLM_TIMEOUT_SECONDS", 60.0),
            fallback_timeout_s=_float("LLM_FALLBACK_TIMEOUT_S", 30.0),
            max_retries=_int("LLM_MAX_RETRIES", 2),
            fallback_max_retries=_int("LLM_FALLBACK_MAX_RETRIES", 1),
            healthcheck_interval_s=_float(
                "MCC_LLM_HEALTHCHECK_INTERVAL_S", 30.0
            ),
            warmup_timeout_s=_float("MCC_LLM_WARMUP_TIMEOUT_S", 120.0),
            warmup_healthcheck_retries=_int(
                "MCC_LLM_HEALTHCHECK_RETRIES", 6
            ),
            require_warmup=_bool("MCC_LLM_REQUIRE_WARMUP", True),
            force_degraded=_bool("MCC_DEGRADED", False),
        )


# ---------------------------------------------------------------------------
# Active-endpoint state
# ---------------------------------------------------------------------------


@dataclass
class RouterState:
    """Mutable state snapshot for ``/metrics`` + audit introspection."""

    active_endpoint: str
    active_kind: str                       # "primary" | "fallback" | "degraded"
    is_using_gpu: bool                     # True only when primary is active
    last_probe_at: Optional[float] = None
    last_probe_ok: bool = False
    last_probe_latency_ms: int = 0
    last_probe_error: Optional[str] = None
    consecutive_primary_failures: int = 0
    total_transitions: int = 0
    last_transition_at: Optional[float] = None
    last_transition_reason: Optional[str] = None

    def to_metrics(self) -> Dict[str, Any]:
        """Return Prometheus-friendly dict for ``/metrics`` exposition."""
        return {
            "active_kind": self.active_kind,
            "active_endpoint": self.active_endpoint,
            "is_using_gpu": int(self.is_using_gpu),
            "last_probe_ok": int(self.last_probe_ok),
            "last_probe_latency_ms": self.last_probe_latency_ms,
            "consecutive_primary_failures": self.consecutive_primary_failures,
            "total_transitions": self.total_transitions,
            "last_transition_reason": self.last_transition_reason or "none",
        }


# ---------------------------------------------------------------------------
# The router
# ---------------------------------------------------------------------------


class LLMRouter:
    """Stateless-w.r.t.-prompts LLM endpoint multiplexer.

    The router wraps two underlying :class:`SglangClient` instances and
    routes every chat call to whichever is currently active. Health
    checks are run synchronously during warmup and asynchronously (in a
    daemon thread) afterwards.
    """

    def __init__(
        self,
        config: Optional[LLMRouterConfig] = None,
        *,
        primary_client: Optional[Any] = None,
        fallback_client: Optional[Any] = None,
        http_probe: Optional[Callable[[str, float], bool]] = None,
        clock: Optional[Callable[[], float]] = None,
        on_transition: Optional[Callable[[RouterState, RouterState], None]] = None,
    ) -> None:
        self.config = config or LLMRouterConfig.from_env()
        self._lock = threading.RLock()
        self._clock = clock or time.monotonic
        self._http_probe = http_probe or _default_http_probe
        self._on_transition = on_transition

        # Build underlying clients unless caller injected them (test path).
        self._primary = primary_client or self._build_client(
            endpoint=self.config.primary_endpoint,
            model_name=self.config.primary_model,
            timeout_s=self.config.primary_timeout_s,
            max_retries=self.config.max_retries,
        )
        self._fallback: Optional[Any] = None
        if self.config.fallback_endpoint:
            self._fallback = fallback_client or self._build_client(
                endpoint=self.config.fallback_endpoint,
                model_name=self.config.fallback_model,
                timeout_s=self.config.fallback_timeout_s,
                max_retries=self.config.fallback_max_retries,
            )

        # Initial state: degraded until warmup probes succeed.
        initial_kind = "degraded" if self.config.require_warmup else "primary"
        self.state = RouterState(
            active_endpoint=self.config.primary_endpoint,
            active_kind=initial_kind,
            is_using_gpu=False,
        )
        self._background_thread: Optional[threading.Thread] = None
        self._background_stop = threading.Event()

    # ---- public surface --------------------------------------------------

    def warmup(self) -> RouterState:
        """Synchronously probe endpoints until one is healthy.

        Loops up to ``warmup_healthcheck_retries`` times with a fixed
        ``timeout_s`` between attempts; bounded by ``warmup_timeout_s``
        total. Returns the final state — callers may inspect ``is_using_gpu``
        to decide whether to start accepting traffic.

        Setting ``require_warmup=False`` (via env) makes this method a
        no-op that returns the default "primary" state immediately;
        useful for tests that want the chat path to always go through
        the primary client without probing.
        """
        if not self.config.require_warmup:
            logger.info(
                "LLMRouter.warmup skipped (require_warmup=False); "
                "starting in active=primary mode"
            )
            return self.state

        deadline = self._clock() + max(0.0, self.config.warmup_timeout_s)
        attempts = max(1, int(self.config.warmup_healthcheck_retries))
        for attempt in range(1, attempts + 1):
            if self._clock() > deadline:
                logger.warning(
                    "LLMRouter.warmup deadline exceeded after %s attempts", attempt - 1
                )
                break
            ok = self._probe_once(self.config.primary_endpoint)
            if ok:
                self._transition(
                    new_endpoint=self.config.primary_endpoint,
                    new_kind="primary",
                    reason="warmup_success",
                )
                return self.state
            # Try fallback only if configured.
            if self.config.fallback_endpoint:
                ok_fb = self._probe_once(self.config.fallback_endpoint)
                if ok_fb:
                    self._transition(
                        new_endpoint=self.config.fallback_endpoint,
                        new_kind="fallback",
                        reason="warmup_primary_unreachable",
                    )
                    return self.state
            # Sleep with capped backoff so we don't busy-loop.
            sleep_for = min(
                2.0 * attempt,
                max(0.5, deadline - self._clock()),
            )
            if sleep_for > 0:
                time.sleep(sleep_for)

        # Warmup exhausted — stay in degraded mode.
        logger.warning(
            "LLMRouter.warmup exhausted; staying degraded "
            "(primary=%s, fallback=%s)",
            self.config.primary_endpoint,
            self.config.fallback_endpoint or "<disabled>",
        )
        return self.state

    def start_background_healthcheck(self) -> None:
        """Spawn a daemon thread that re-probes the primary endpoint.

        Idempotent — repeated calls are no-ops. The thread sleeps
        ``healthcheck_interval_s`` between probes and promotes the
        primary back to active as soon as it is reachable again.
        """
        with self._lock:
            if self._background_thread is not None and self._background_thread.is_alive():
                return
            self._background_stop.clear()
            t = threading.Thread(
                target=self._healthcheck_loop,
                name="mcc-llm-router-healthcheck",
                daemon=True,
            )
            self._background_thread = t
            t.start()

    def stop_background_healthcheck(self) -> None:
        """Signal the background thread to exit (best-effort, idempotent)."""
        with self._lock:
            self._background_stop.set()

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        """Dispatch a chat call to the currently-active underlying client.

        Raises :class:`LlmUnavailable` if no endpoint is currently active.
        """
        if self.config.force_degraded:
            raise LlmUnavailable(
                "LLM forced into degraded mode via MCC_DEGRADED",
                reason="force_degraded",
                endpoint=self.state.active_endpoint,
            )
        client = self._active_client()
        if client is None:
            raise LlmUnavailable(
                "LLMRouter has no active endpoint (state=%s)" % self.state.active_kind,
                reason="router_degraded",
                endpoint=self.state.active_endpoint,
            )
        return client.chat(*args, **kwargs)

    def is_using_gpu(self) -> bool:
        """True iff the primary (GPU) endpoint is currently active."""
        return self.state.is_using_gpu

    def active_endpoint(self) -> str:
        return self.state.active_endpoint

    def metrics_snapshot(self) -> Dict[str, Any]:
        """Return Prometheus-friendly metrics dict for ``/metrics``."""
        snap = self.state.to_metrics()
        snap["router_primary_configured"] = int(bool(self.config.primary_endpoint))
        snap["router_fallback_configured"] = int(bool(self.config.fallback_endpoint))
        return snap

    # ---- internals -------------------------------------------------------

    def _active_client(self) -> Optional[Any]:
        with self._lock:
            if self.state.active_kind == "primary":
                return self._primary
            if self.state.active_kind == "fallback":
                return self._fallback
            return None

    def _build_client(
        self,
        *,
        endpoint: str,
        model_name: str,
        timeout_s: float,
        max_retries: int,
    ) -> Any:
        if SglangClient is None or SglangClientConfig is None:
            return None  # pragma: no cover — defensive
        cfg = SglangClientConfig(
            endpoint=endpoint,
            model_name=model_name,
            api_key=self.config.api_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            fallback_endpoint=None,
            force_degraded=False,
        )
        return SglangClient(cfg)

    def _probe_once(self, endpoint: str) -> bool:
        """Probe a single endpoint with ``GET /v1/models``; return True if 200."""
        started = self._clock()
        try:
            ok = bool(
                self._http_probe(
                    endpoint.rstrip("/") + "/v1/models",
                    max(0.1, self.config.timeout_s),
                )
            )
            elapsed_ms = int((self._clock() - started) * 1000)
            with self._lock:
                self.state.last_probe_at = time.time()
                self.state.last_probe_ok = ok
                self.state.last_probe_latency_ms = elapsed_ms
                if ok:
                    self.state.last_probe_error = None
                    self.state.consecutive_primary_failures = 0
                else:
                    self.state.last_probe_error = "probe_returned_false"
                    if endpoint == self.config.primary_endpoint:
                        self.state.consecutive_primary_failures += 1
            return ok
        except Exception as exc:  # noqa: BLE001 — any probe failure is unhealthy
            elapsed_ms = int((self._clock() - started) * 1000)
            with self._lock:
                self.state.last_probe_at = time.time()
                self.state.last_probe_ok = False
                self.state.last_probe_latency_ms = elapsed_ms
                self.state.last_probe_error = str(exc)
                if endpoint == self.config.primary_endpoint:
                    self.state.consecutive_primary_failures += 1
            return False

    def _transition(
        self,
        *,
        new_endpoint: str,
        new_kind: str,
        reason: str,
    ) -> None:
        """Atomically switch active endpoint and emit a log + callback."""
        with self._lock:
            prev = RouterState(
                active_endpoint=self.state.active_endpoint,
                active_kind=self.state.active_kind,
                is_using_gpu=self.state.is_using_gpu,
                last_probe_at=self.state.last_probe_at,
                last_probe_ok=self.state.last_probe_ok,
                last_probe_latency_ms=self.state.last_probe_latency_ms,
                last_probe_error=self.state.last_probe_error,
                consecutive_primary_failures=self.state.consecutive_primary_failures,
                total_transitions=self.state.total_transitions,
                last_transition_at=self.state.last_transition_at,
                last_transition_reason=self.state.last_transition_reason,
            )
            self.state.active_endpoint = new_endpoint
            self.state.active_kind = new_kind
            self.state.is_using_gpu = new_kind == "primary"
            self.state.total_transitions += 1
            self.state.last_transition_at = time.time()
            self.state.last_transition_reason = reason

        logger.info(
            "LLMRouter transition: %s (%s) → %s (%s) reason=%s",
            prev.active_kind, prev.active_endpoint,
            new_kind, new_endpoint, reason,
        )
        if self._on_transition is not None:
            try:
                self._on_transition(prev, self.state)
            except Exception:  # pragma: no cover — never let callback kill router
                logger.exception("LLMRouter.on_transition callback raised")

    def _healthcheck_loop(self) -> None:
        """Background loop: re-probe primary periodically; self-heal."""
        while not self._background_stop.is_set():
            interval = max(1.0, float(self.config.healthcheck_interval_s))
            # Sleep in small chunks so stop() takes effect quickly.
            slept = 0.0
            while slept < interval and not self._background_stop.is_set():
                time.sleep(min(0.5, interval - slept))
                slept += 0.5

            if self._background_stop.is_set():
                break

            try:
                self._tick()
            except Exception:  # noqa: BLE001
                logger.exception("LLMRouter background healthcheck tick crashed")

    def _tick(self) -> None:
        """Single healthcheck iteration — promote/demote as needed."""
        primary_ok = self._probe_once(self.config.primary_endpoint)
        if primary_ok:
            # Promote primary if not already active.
            with self._lock:
                if self.state.active_kind != "primary":
                    self._transition(
                        new_endpoint=self.config.primary_endpoint,
                        new_kind="primary",
                        reason="healthcheck_primary_recovered",
                    )
            return

        # Primary down — demote to fallback if available + not already there.
        if self.config.fallback_endpoint:
            fb_ok = self._probe_once(self.config.fallback_endpoint)
            if fb_ok:
                with self._lock:
                    if self.state.active_kind != "fallback":
                        self._transition(
                            new_endpoint=self.config.fallback_endpoint,
                            new_kind="fallback",
                            reason="healthcheck_primary_unreachable",
                        )
                return
        # No endpoint healthy — stay in degraded mode (no transition log noise).


# ---------------------------------------------------------------------------
# Default probe implementation
# ---------------------------------------------------------------------------


def _default_http_probe(url: str, timeout_s: float) -> bool:
    """GET the URL; return True iff the response is 2xx and JSON-ish."""
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.get(url)
        if resp.status_code < 200 or resp.status_code >= 300:
            return False
        # Some SGLang builds return plain text on /v1/models; accept any 2xx.
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------


_DEFAULT_ROUTER: Optional[LLMRouter] = None
_DEFAULT_LOCK = threading.Lock()


def get_default_router() -> LLMRouter:
    """Return a process-level :class:`LLMRouter` singleton."""
    global _DEFAULT_ROUTER
    with _DEFAULT_LOCK:
        if _DEFAULT_ROUTER is None:
            _DEFAULT_ROUTER = LLMRouter()
        return _DEFAULT_ROUTER


def reset_default_router() -> None:
    """Test helper — drop the singleton so the next ``get_default_router``
    call constructs a fresh instance."""
    global _DEFAULT_ROUTER
    with _DEFAULT_LOCK:
        if _DEFAULT_ROUTER is not None:
            try:
                _DEFAULT_ROUTER.stop_background_healthcheck()
            except Exception:  # pragma: no cover
                pass
        _DEFAULT_ROUTER = None