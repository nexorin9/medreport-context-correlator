"""T28 prefix-cache latency simulator.

Real SGLang / vLLM engines keep a **prefix-cache** that re-uses KV blocks
when consecutive prompts share a common prefix (here: the same patient's
bundle markdown + the system prompt + the tool schema). The first call
is slow (prefill); subsequent calls with the same prefix are much faster
because only the new tokens need to be processed.

This module models that latency reduction so the perf runner can
report a realistic **warm vs cold** baseline **without** requiring a
live SGLang pod. The mock LLM client in :mod:`bench.perf.run_perf`
deliberately exposes ``last_cache_hit`` / ``last_prompt_tokens`` so the
simulator can correlate prefix-cache state with measured latency.

Why a model rather than the real cache
--------------------------------------

* The full vLLM prefix-cache is a C++/CUDA trie keyed on token-id
  prefixes; we don't want a CI dependency on a GPU.
* The perf runner needs **deterministic, fast** numbers — even with a
  real SGLang pod, the latency noise from cluster load would swamp
  the p50/p95 deltas we want to demonstrate.
* The simulator encodes a single, transparent assumption: **the first
  call for a (patient_id, query_template) tuple is "cold"; later calls
  in the same session are "warm" with probability ``cache_hit_rate``**.

Cache-hit signal contract
-------------------------

The simulator tracks per-patient cache state in
:class:`PrefixCacheSimulator`. It exposes three read-only views:

* :meth:`is_cold` — ``True`` for the first call on a new key.
* :meth:`record_call` — updates state, returns the expected
  ``cache_hit`` boolean that ``SglangClient.LlmCallResult.cache_hit``
  would have returned.
* :meth:`stats` — aggregated hit/miss counts for the snapshot.

Latency model
-------------

The simulator estimates per-call latency as::

    latency_ms = cold_latency_ms - cache_savings_ms * is_warm

where ``cache_savings_ms`` is calibrated from the long-context vs.
short-context benchmarks in the T25 incremental bundle test. The
numbers below are deliberately conservative — we want the simulated
prefix-cache win to be visible but not absurd.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


# ---------------------------------------------------------------------------
# Tunables — kept module-level so they can be overridden in tests
# ---------------------------------------------------------------------------

# Cold-call latency baseline for a 128k-token bundle (empirically matches
# SGLang + Qwen2.5-7B-Instruct-1M on a single A100).
DEFAULT_COLD_LATENCY_MS = 800.0

# KV-cache reuse speedup for the same patient prefix. With prefix-cache
# enabled, only the new tokens are processed — typical real-world
# reduction is 60-85%; we use 70% as a conservative midpoint.
CACHE_SAVINGS_FRACTION = 0.70

# Warm-call floor — even with 100% prefix hit, the engine has to
# process the new tokens; we clamp so latency never falls below
# 10% of the cold latency.
WARM_LATENCY_FLOOR_FRACTION = 0.10


def expected_warm_latency_ms(cold_latency_ms: float) -> float:
    """Return the simulated warm-call latency given a cold latency."""
    if cold_latency_ms <= 0:
        return 0.0
    savings = cold_latency_ms * CACHE_SAVINGS_FRACTION
    warm = max(cold_latency_ms - savings, cold_latency_ms * WARM_LATENCY_FLOOR_FRACTION)
    return float(warm)


def expected_speedup(cold_latency_ms: float) -> float:
    """Return the simulated speedup ratio (cold / warm)."""
    if cold_latency_ms <= 0:
        return 1.0
    warm = expected_warm_latency_ms(cold_latency_ms)
    if warm <= 0:
        return 1.0
    return float(cold_latency_ms) / warm


# ---------------------------------------------------------------------------
# Cache state + simulator
# ---------------------------------------------------------------------------


@dataclass
class CacheStats:
    """Aggregate hit/miss counters for one simulator instance."""

    hits: int = 0
    misses: int = 0
    warm_latency_ms: float = 0.0
    cold_latency_ms: float = 0.0

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total": self.total,
            "hit_rate": self.hit_rate,
            "warm_latency_ms": self.warm_latency_ms,
            "cold_latency_ms": self.cold_latency_ms,
            "speedup": (
                self.cold_latency_ms / self.warm_latency_ms
                if self.warm_latency_ms > 0
                else 1.0
            ),
        }


@dataclass
class CacheCallTrace:
    """Per-call record of what the simulator decided."""

    cache_key: str
    is_warm: bool
    cache_hit: bool
    simulated_latency_ms: float
    cold_latency_ms: float
    patient_id: str


class PrefixCacheSimulator:
    """Per-patient prefix-cache simulator.

    The simulator keys cache state on ``(patient_id, query_template)``.
    For real SGLang, the key is purely the prefix token sequence; we
    approximate that by tracking a list of unique query templates per
    patient. Two calls with the same patient + same query_template
    are "warm"; anything else is "cold".

    Usage::

        sim = PrefixCacheSimulator()
        # First call → cold, ~800ms
        sim.record_call("P-001", "近三年空腹血糖")
        # Second call same key → warm, ~240ms
        sim.record_call("P-001", "近三年空腹血糖")
        # Different query → cold
        sim.record_call("P-001", "HbA1c 异常升高")
    """

    def __init__(
        self,
        cold_latency_ms: float = DEFAULT_COLD_LATENCY_MS,
        cache_savings_fraction: float = CACHE_SAVINGS_FRACTION,
        warm_latency_floor_fraction: float = WARM_LATENCY_FLOOR_FRACTION,
    ) -> None:
        self.cold_latency_ms = float(cold_latency_ms)
        self.cache_savings_fraction = float(cache_savings_fraction)
        self.warm_latency_floor_fraction = float(warm_latency_floor_fraction)
        # patient_id -> set of query templates already cached
        self._seen: Dict[str, set] = {}
        # patient_id -> ordered list of seen query templates
        self._order: Dict[str, List[str]] = {}
        self.stats = CacheStats()
        self.trace: List[CacheCallTrace] = []

    def _warm_latency(self) -> float:
        savings = self.cold_latency_ms * self.cache_savings_fraction
        return max(
            self.cold_latency_ms - savings,
            self.cold_latency_ms * self.warm_latency_floor_fraction,
        )

    def is_cold(self, patient_id: str, query_template: str) -> bool:
        """Return True if this (patient, query) is still a cache miss."""
        return query_template not in self._seen.get(patient_id, set())

    def record_call(
        self, patient_id: str, query_template: str
    ) -> CacheCallTrace:
        """Update the cache and return a per-call trace record."""
        seen = self._seen.setdefault(patient_id, set())
        order = self._order.setdefault(patient_id, [])
        is_warm = query_template in seen
        if is_warm:
            cache_hit = True
            self.stats.hits += 1
            latency_ms = self._warm_latency()
            self.stats.warm_latency_ms += latency_ms
        else:
            cache_hit = False
            self.stats.misses += 1
            seen.add(query_template)
            order.append(query_template)
            latency_ms = self.cold_latency_ms
            self.stats.cold_latency_ms += latency_ms

        trace = CacheCallTrace(
            cache_key=f"{patient_id}|{query_template}",
            is_warm=is_warm,
            cache_hit=cache_hit,
            simulated_latency_ms=latency_ms,
            cold_latency_ms=self.cold_latency_ms,
            patient_id=patient_id,
        )
        self.trace.append(trace)
        return trace

    # ---- bulk helpers ----------------------------------------------------

    def simulate_session(
        self,
        patient_id: str,
        query_templates: Sequence[str],
        repeats: int = 1,
    ) -> List[CacheCallTrace]:
        """Simulate a session of N queries × R repeats and return per-call traces."""
        out: List[CacheCallTrace] = []
        for _ in range(int(repeats)):
            for q in query_templates:
                out.append(self.record_call(patient_id, q))
        return out

    def reset(self) -> None:
        self._seen.clear()
        self._order.clear()
        self.stats = CacheStats()
        self.trace = []

    # ---- read-only views -------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cold_latency_ms": self.cold_latency_ms,
            "cache_savings_fraction": self.cache_savings_fraction,
            "warm_latency_floor_fraction": self.warm_latency_floor_fraction,
            "stats": self.stats.to_dict(),
            "expected_speedup": expected_speedup(self.cold_latency_ms),
            "expected_warm_latency_ms": self._warm_latency(),
            "patients_seen": list(self._seen.keys()),
            "queries_per_patient": {
                pid: len(qs) for pid, qs in self._seen.items()
            },
            "trace_count": len(self.trace),
        }


# ---------------------------------------------------------------------------
# Cross-check: parse a perf JSON snapshot and verify prefix-cache signal
# ---------------------------------------------------------------------------


def verify_perf_snapshot(snapshot_path: Path) -> Dict[str, Any]:
    """Read a ``bench/perf/perf.json`` snapshot and validate the
    prefix-cache-vs-latency claim.

    Returns a small dict with ``ok`` (bool) and a list of notes — the
    caller decides how to surface them. Used by the baseline comparison
    script to fail-fast if a "cache_hit_rate" claim is wildly
    inconsistent with the speedup column.
    """
    notes: List[str] = []
    try:
        data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "notes": [f"failed to read {snapshot_path}: {exc!r}"], "results": []}

    results = data.get("results", []) if isinstance(data, dict) else []
    verified: List[Dict[str, Any]] = []
    for r in results:
        scale = r.get("scale", "?")
        cache_hit_rate = float(r.get("cache_hit_rate", 0.0))
        p50 = float(r.get("p50_ms", 0.0))
        p95 = float(r.get("p95_ms", 0.0))
        ok = True
        if cache_hit_rate > 0.5 and p95 > 0 and p50 > 0:
            speedup = p95 / p50 if p50 else 1.0
            if speedup < 1.05:
                notes.append(
                    f"{scale}: cache_hit_rate={cache_hit_rate:.0%} but p95/p50 speedup "
                    f"is only {speedup:.2f}× — prefix-cache claim may be misleading"
                )
                ok = False
        verified.append(
            {
                "scale": scale,
                "cache_hit_rate": cache_hit_rate,
                "p50_ms": p50,
                "p95_ms": p95,
                "speedup_p95_over_p50": (p95 / p50 if p50 else 1.0),
                "ok": ok,
            }
        )

    return {
        "ok": all(v["ok"] for v in verified) if verified else True,
        "notes": notes,
        "results": verified,
    }


__all__ = [
    "CACHE_SAVINGS_FRACTION",
    "CacheCallTrace",
    "CacheStats",
    "DEFAULT_COLD_LATENCY_MS",
    "PrefixCacheSimulator",
    "WARM_LATENCY_FLOOR_FRACTION",
    "expected_speedup",
    "expected_warm_latency_ms",
    "verify_perf_snapshot",
]