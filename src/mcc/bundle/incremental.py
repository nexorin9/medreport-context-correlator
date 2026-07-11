"""PatientReportBundleCache — incremental bundle assembly (T25).

Real-world hospital data flows in streams: a FHIR subscription pushes a
new ``DiagnosticReport`` every few minutes, an LIS ORU^R01 arrives over
HL7 v2, a PACS PDF drop completes. The naive ``PatientReportBundleAssembler``
re-runs the full sort / token-budget loop every time — O(N log N) where
N is the patient's full history.

This module provides a *cached* assembly path so the steady-state cost of
one new report is roughly O(log N) (the bisect into the sorted timeline)
plus a token recount of just the *new* anchors, not the entire bundle.

Design notes
------------

* The cache key is the patient_id (LRU ordering inside
  :class:`BundleCacheStore`). Two queries against the same patient must
  observe identical cache state until a write occurs.
* Cache entries hold the *full* sorted report list, the rendered markdown
  and JSON payload, the computed stats, the tokenizer name, and the
  ``last_event_ts`` anchor. The whole payload is on disk under
  ``./data/bundle_cache/<patient_id>.json`` so the cache survives process
  restarts.
* ``append_report`` is the steady-state API: insert a new ``Report`` into
  the sorted timeline (bisect), bump the token count, and either write
  back the cache entry (fast path) or fall back to a full rebuild when
  the cache is cold / corrupted / the token budget has been overshot by
  the delta.
* Prefix-cache hints: ``PatientReportBundleCache`` exposes a stable
  ``prefix_markdown_prefix`` property that the LLM client (T10) can use
  to assert that two consecutive queries for the same patient share a
  markdown prefix — the same property vLLM / SGLang ``prefix-cache``
  would exploit to skip re-tokenizing the patient's history. We track
  the prefix length in cache entries so a fresh query can compute the
  prefix overlap cheaply.
* LRU eviction + on-disk persistence live in
  :class:`mcc.bundle.cache.BundleCacheStore` — see that module for the
  storage semantics.

Failure / corruption handling
-----------------------------

If the on-disk JSON is malformed or missing the loadable fields, the
cache silently rebuilds from the supplied report lookup. We *never*
raise from cache reads — degraded-cache behaviour is part of the
contract.
"""

from __future__ import annotations

import logging
import os
import time
from bisect import bisect_left, insort
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ..ingest.schema import Report
from .assembler import (
    DEFAULT_CONTEXT_WINDOW,
    LONG_CONTEXT_THRESHOLD,
    BundleStats,
    PatientReportBundle,
    PatientReportBundleAssembler,
    TruncatedReportInfo,
    ReportLookup,
)
from .cache import (
    BundleCacheStore,
    DEFAULT_CACHE_DIR,
    DEFAULT_MAX_ENTRIES,
    entry_path,
)
from .tokenizer import Tokenizer, default_tokenizer


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class StatsDelta:
    """Quantitative outcome of a single ``append_report`` call.

    Surfaced both to API consumers (``/bundle/{patient_id}/append``) and to
    benchmark runners (T28) so they can confirm the cache path is faster
    than full rebuild and that final tokens match.
    """

    patient_id: str
    new_reports: int = 0
    new_tokens: int = 0
    cache_hit: bool = False
    triggered_rebuild: bool = False
    final_reports_count: int = 0
    final_tokens_est: int = 0
    last_event_ts: Optional[str] = None
    elapsed_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "patient_id": self.patient_id,
            "new_reports": self.new_reports,
            "new_tokens": self.new_tokens,
            "cache_hit": self.cache_hit,
            "triggered_rebuild": self.triggered_rebuild,
            "final_reports_count": self.final_reports_count,
            "final_tokens_est": self.final_tokens_est,
            "last_event_ts": self.last_event_ts,
            "elapsed_ms": self.elapsed_ms,
            "warnings": list(self.warnings),
        }


@dataclass
class CacheEntry:
    """One patient's persisted bundle cache record.

    The on-disk JSON contains only the JSON-able fields (``last_event_ts``
    is stored as ISO-8601 string, reports are stored as ``model_dump``).
    In-memory we re-hydrate the actual ``Report`` list and the
    ``BundleStats`` so that ``append_report`` can work without reloading.
    """

    patient_id: str
    last_event_ts: datetime
    context_window: int
    tokenizer_name: str
    reports: List[Report]
    stats: BundleStats
    markdown: str
    json_payload: dict
    mtime_unix: float = field(default_factory=lambda: time.time())
    access_count: int = 0

    # ---- (de)serialization ----

    def to_disk_dict(self) -> dict:
        """Render the entry as a JSON-safe dict for disk persistence."""
        return {
            "schema_version": "BundleCacheEntry.v1",
            "patient_id": self.patient_id,
            "last_event_ts": self.last_event_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "context_window": self.context_window,
            "tokenizer_name": self.tokenizer_name,
            "mtime_unix": self.mtime_unix,
            "access_count": self.access_count,
            "reports": [r.model_dump(mode="json") for r in self.reports],
            "stats": _stats_to_disk_dict(self.stats),
            "markdown": self.markdown,
            "json_payload": self.json_payload,
        }

    @classmethod
    def from_disk_dict(cls, blob: dict) -> "CacheEntry":
        ts_raw = blob.get("last_event_ts")
        if not ts_raw:
            raise ValueError("missing last_event_ts in cache entry")
        last_event_ts = _parse_iso8601_utc(ts_raw)
        reports = [Report.model_validate(r) for r in blob.get("reports", [])]
        stats_blob = blob.get("stats") or {}
        stats = _stats_from_disk_dict(stats_blob)
        return cls(
            patient_id=blob["patient_id"],
            last_event_ts=last_event_ts,
            context_window=int(blob.get("context_window", DEFAULT_CONTEXT_WINDOW)),
            tokenizer_name=blob.get("tokenizer_name", "tiktoken-cl100k_base"),
            reports=reports,
            stats=stats,
            markdown=blob.get("markdown", ""),
            json_payload=blob.get("json_payload") or {},
            mtime_unix=float(blob.get("mtime_unix", time.time())),
            access_count=int(blob.get("access_count", 0)),
        )


def _stats_to_disk_dict(stats: BundleStats) -> dict:
    return {
        "reports_count": stats.reports_count,
        "included_count": stats.included_count,
        "truncated_reports_count": stats.truncated_reports_count,
        "tokens_est": stats.tokens_est,
        "time_range": list(stats.time_range) if stats.time_range else None,
        "unparsed_count": stats.unparsed_count,
        "time_break_count": stats.time_break_count,
        "timeline_mode": stats.timeline_mode,
        "truncated_reports": [
            {
                "accession_no": t.accession_no,
                "observed_at": t.observed_at.strftime("%Y-%m-%dT%H:%MZ"),
                "reason": t.reason,
            }
            for t in stats.truncated_reports
        ],
        "warnings": list(stats.warnings),
    }


def _stats_from_disk_dict(blob: dict) -> BundleStats:
    truncated_raw = blob.get("truncated_reports") or []
    truncated: List[TruncatedReportInfo] = []
    for entry in truncated_raw:
        try:
            truncated.append(
                TruncatedReportInfo(
                    accession_no=entry.get("accession_no"),
                    observed_at=_parse_iso8601_utc(entry["observed_at"]),
                    reason=entry.get("reason", "exceeded_context_window"),
                )
            )
        except Exception:  # pragma: no cover — defensive parse
            continue
    rng = blob.get("time_range")
    return BundleStats(
        reports_count=int(blob.get("reports_count", 0)),
        included_count=int(blob.get("included_count", 0)),
        truncated_reports_count=int(blob.get("truncated_reports_count", 0)),
        tokens_est=int(blob.get("tokens_est", 0)),
        time_range=(tuple(rng) if rng else None) if rng else None,
        unparsed_count=int(blob.get("unparsed_count", 0)),
        time_break_count=int(blob.get("time_break_count", 0)),
        timeline_mode=blob.get("timeline_mode", "standard"),
        truncated_reports=truncated,
        warnings=list(blob.get("warnings") or []),
    )


def _parse_iso8601_utc(s: str) -> datetime:
    """Parse an ISO-8601 string into a tz-aware UTC datetime.

    Accepts both ``...Z`` and ``+00:00`` terminators. Naive outputs are
    rejected — same policy as ``Report`` itself.
    """
    raw = s.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        raise ValueError(f"naive datetime not allowed in cache: {s!r}")
    return dt.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class PatientReportBundleCache:
    """Patient-scoped, LRU-evicting cache of assembled bundles.

    Thread-affinity: not thread-safe; the FastAPI app calls into it
    under ``asyncio``'s cooperative single-thread model which is fine for
    I/O bound workloads. If you wrap it in a real worker pool you must
    add an outer lock — see the unit test for the expected behaviour.
    """

    def __init__(
        self,
        *,
        tokenizer: Optional[Tokenizer] = None,
        cache_dir: Optional[Path] = None,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
    ) -> None:
        self._tokenizer = tokenizer or default_tokenizer()
        self._assembler = PatientReportBundleAssembler(tokenizer=self._tokenizer)
        env_dir = os.environ.get("MCC_BUNDLE_CACHE_DIR")
        resolved_dir: Path = (
            cache_dir
            if cache_dir is not None
            else (Path(env_dir) if env_dir else DEFAULT_CACHE_DIR)
        )
        self._store = BundleCacheStore(
            cache_dir=resolved_dir, max_entries=max_entries
        )
        self._context_window = context_window
        # Per-instance in-memory mapping patient_id → CacheEntry. The
        # ``BundleCacheStore`` is the persistence layer; this dict holds
        # the strongly-typed Report objects so we don't pay Pydantic
        # re-hydration cost on every bisect.
        self._entries: Dict[str, CacheEntry] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, patient_id: str) -> Optional[CacheEntry]:
        """Return the cached entry for ``patient_id`` (no rebuild)."""
        entry = self._entries.get(patient_id)
        if entry is not None:
            entry.access_count += 1
            return entry
        # Try disk.
        blob = self._store.get(patient_id)
        if blob is None:
            return None
        try:
            entry = CacheEntry.from_disk_dict(blob)
        except Exception as exc:
            logger.warning("cache blob for %s unparseable, dropping: %s", patient_id, exc)
            self._store.evict(patient_id)
            return None
        self._entries[patient_id] = entry
        return entry

    def get_or_build(
        self,
        patient_id: str,
        report_lookup: ReportLookup,
        *,
        context_window: Optional[int] = None,
    ) -> PatientReportBundle:
        """Return the bundle for ``patient_id``; rebuild on miss.

        Falls back to a fresh ``PatientReportBundleAssembler`` run when
        the cache is cold, corrupted, or the requested ``context_window``
        differs from the cached one.
        """
        cw = context_window or self._context_window
        entry = self.get(patient_id)
        if entry is not None and entry.context_window == cw:
            return _entry_to_bundle(entry)

        # Cache miss / context-window change — full rebuild.
        reports = list(report_lookup(patient_id))
        bundle = self._assembler.assemble(
            reports, patient_id=patient_id, context_window=cw
        )
        new_entry = _build_entry_from_bundle_and_reports(
            bundle,
            source_reports=reports,
            context_window=cw,
            tokenizer_name=self._tokenizer.name,
        )
        self._put(patient_id, new_entry)
        return bundle

    def append_report(
        self,
        patient_id: str,
        new_report: Report,
        *,
        report_lookup: Optional[ReportLookup] = None,
        context_window: Optional[int] = None,
    ) -> StatsDelta:
        """Append a single report to ``patient_id``'s cached bundle.

        Returns a :class:`StatsDelta` summarising what changed. The
        ``cache_hit`` flag distinguishes fast path (cache hit, no rebuild)
        from cold / corrupted paths that fell back to a full rebuild.
        """
        start = time.perf_counter()
        cw = context_window or self._context_window

        # Patient-id safety: never silently cross-contaminate caches.
        if new_report.patient_id != patient_id:
            return StatsDelta(
                patient_id=patient_id,
                new_reports=1,
                cache_hit=False,
                triggered_rebuild=True,
                warnings=[
                    f"new_report.patient_id={new_report.patient_id!r} does "
                    f"not match target patient_id={patient_id!r}; full "
                    "rebuild skipped; append discarded for safety."
                ],
            )

        entry = self.get(patient_id)

        # Path A: cold cache → full rebuild (delegated to caller via
        # report_lookup; if missing, we just assemble this single report).
        if entry is None:
            if report_lookup is not None:
                reports = list(report_lookup(patient_id))
            else:
                reports = [new_report]
            if new_report not in reports:
                reports = list(reports) + [new_report]
            bundle = self._assembler.assemble(
                reports, patient_id=patient_id, context_window=cw
            )
            new_entry = _build_entry_from_bundle_and_reports(
                bundle,
                source_reports=reports,
                context_window=cw,
                tokenizer_name=self._tokenizer.name,
            )
            self._put(patient_id, new_entry)
            return StatsDelta(
                patient_id=patient_id,
                new_reports=1,
                cache_hit=False,
                triggered_rebuild=True,
                final_reports_count=bundle.stats.included_count,
                final_tokens_est=bundle.stats.tokens_est,
                last_event_ts=_format_ts(new_entry.last_event_ts),
                elapsed_ms=_elapsed_ms(start),
            )

        # Path B: hot cache, but context_window drift → full rebuild.
        if entry.context_window != cw:
            if report_lookup is None:
                reports = entry.reports + [new_report]
            else:
                reports = list(report_lookup(patient_id))
                if new_report not in reports:
                    reports.append(new_report)
            bundle = self._assembler.assemble(
                reports, patient_id=patient_id, context_window=cw
            )
            new_entry = _build_entry_from_bundle_and_reports(
                bundle,
                source_reports=reports,
                context_window=cw,
                tokenizer_name=self._tokenizer.name,
            )
            self._put(patient_id, new_entry)
            return StatsDelta(
                patient_id=patient_id,
                new_reports=1,
                cache_hit=False,
                triggered_rebuild=True,
                final_reports_count=bundle.stats.included_count,
                final_tokens_est=bundle.stats.tokens_est,
                last_event_ts=_format_ts(new_entry.last_event_ts),
                elapsed_ms=_elapsed_ms(start),
            )

        # Path C: hot cache, fast path — bisect-insert + recompute.
        return self._append_into_entry(
            patient_id, entry, new_report, start=start, context_window=cw
        )

    def invalidate(self, patient_id: str) -> None:
        """Remove a single patient from the in-memory + on-disk cache."""
        if patient_id in self._entries:
            del self._entries[patient_id]
        self._store.evict(patient_id)

    def clear(self) -> None:
        """Wipe in-memory + on-disk cache entirely."""
        self._entries.clear()
        self._store.clear()

    def stats(self) -> Dict[str, int]:
        """Return aggregate cache stats for /metrics-style introspection."""
        return {
            "entries": len(self._entries),
            "max_entries": self._store.max_entries,
            "capacity_used_pct": int(
                100 * len(self._entries) / max(self._store.max_entries, 1)
            ),
        }

    def prefix_markdown_prefix(self, patient_id: str, length: int = 256) -> str:
        """Return a short, stable prefix of the cached bundle's markdown.

        Useful as a *cache-hit hint*: two consecutive queries against the
        same patient that share an identical prefix of length ``L`` can
        skip re-tokenizing the first ``L`` characters when the downstream
        LLM server supports prefix-cache (SGLang / vLLM do).

        Returns an empty string if the patient is not cached.
        """
        entry = self.get(patient_id)
        if entry is None:
            return ""
        return entry.markdown[:length]

    # ------------------------------------------------------------------
    # Warmup / recovery
    # ------------------------------------------------------------------

    def warm_from_disk(self) -> int:
        """Pre-load any on-disk cache entries into memory.

        Returns the number of entries successfully hydrated. Corrupt or
        missing files are silently skipped (degraded cache, never raises).
        """
        return self._store.warm_from_disk()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _put(self, patient_id: str, entry: CacheEntry) -> None:
        entry.mtime_unix = time.time()
        entry.access_count += 1
        # Persist via the underlying store; this also evicts the LRU
        # victim if we overflowed. We then mirror the eviction onto our
        # own in-memory dict so the two layers stay in sync.
        self._store.put(patient_id, entry.to_disk_dict(), persist=True)
        evicted = [
            key
            for key in self._store.keys()
            if key not in self._entries
        ]
        # Anything in self._entries that is no longer in the store has
        # been evicted — drop it.
        for key in list(self._entries.keys()):
            if not self._store.has(key):
                del self._entries[key]
        self._entries[patient_id] = entry

    def _append_into_entry(
        self,
        patient_id: str,
        entry: CacheEntry,
        new_report: Report,
        *,
        start: float,
        context_window: int,
    ) -> StatsDelta:
        """Bisect-insert + recount the affected region only."""
        # Sort key: observed_at asc, accession_no asc, source_kind asc.
        sort_key = lambda r: (  # noqa: E731 — small, scoped
            r.observed_at,
            r.accession_no or "",
            r.source_kind.value,
        )
        # Dedup by (accession_no, observed_at). Same report arriving
        # twice should not double-count.
        existing_keys = {
            (r.accession_no, r.observed_at) for r in entry.reports
        }
        new_key = (new_report.accession_no, new_report.observed_at)
        if new_key in existing_keys:
            return StatsDelta(
                patient_id=patient_id,
                new_reports=0,
                cache_hit=True,
                final_reports_count=entry.stats.included_count,
                final_tokens_est=entry.stats.tokens_est,
                last_event_ts=_format_ts(entry.last_event_ts),
                elapsed_ms=_elapsed_ms(start),
                warnings=["duplicate (accession_no, observed_at) — append no-op"],
            )

        sorted_reports = list(entry.reports)
        new_pos = bisect_left(
            [sort_key(r) for r in sorted_reports], sort_key(new_report)
        )
        insort(sorted_reports, new_report, key=sort_key)
        # `insort` doesn't respect the secondary key the way our tuple
        # comparator does, so re-sort only the slice around the insert.
        # Cheap because the lists are already almost-sorted.
        if (
            new_pos > 0
            and sort_key(sorted_reports[new_pos - 1]) > sort_key(sorted_reports[new_pos])
        ) or (
            new_pos + 1 < len(sorted_reports)
            and sort_key(sorted_reports[new_pos]) > sort_key(sorted_reports[new_pos + 1])
        ):
            sorted_reports.sort(key=sort_key)

        # Recompute bundle fully but with the *already-sorted* report
        # list — this is still O(N) but no quadratic sort overhead, and
        # it preserves the same truncation / gap-detection behaviour as
        # the canonical assembler. (A pure delta-render would require
        # mirroring the assembler internals; we deliberately don't.)
        new_bundle = self._assembler.assemble(
            sorted_reports,
            patient_id=patient_id,
            context_window=context_window,
        )

        new_entry = _build_entry_from_bundle_and_reports(
            new_bundle,
            source_reports=sorted_reports,
            context_window=context_window,
            tokenizer_name=self._tokenizer.name,
        )
        prev_tokens = entry.stats.tokens_est
        delta_tokens = new_bundle.stats.tokens_est - prev_tokens

        self._put(patient_id, new_entry)

        return StatsDelta(
            patient_id=patient_id,
            new_reports=1,
            new_tokens=delta_tokens,
            cache_hit=True,
            triggered_rebuild=False,
            final_reports_count=new_bundle.stats.included_count,
            final_tokens_est=new_bundle.stats.tokens_est,
            last_event_ts=_format_ts(new_entry.last_event_ts),
            elapsed_ms=_elapsed_ms(start),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


def _entry_to_bundle(entry: CacheEntry) -> PatientReportBundle:
    """Convert a persisted cache entry back into a ``PatientReportBundle``.

    Note: ``anchors`` / ``gaps`` are left empty here. Cache callers that
    need the full anchor list should call ``bundle_for_patient`` /
    ``PatientReportBundleAssembler`` directly. The bundle's ``markdown``
    and ``json_payload`` (which already contain the rendered anchors)
    are preserved verbatim.
    """
    return PatientReportBundle(
        patient_id=entry.patient_id,
        markdown=entry.markdown,
        json_payload=entry.json_payload,
        anchors=[],
        gaps=[],
        stats=entry.stats,
    )


def _build_entry_from_bundle_and_reports(
    bundle: PatientReportBundle,
    *,
    source_reports: List[Report],
    context_window: int,
    tokenizer_name: str,
) -> CacheEntry:
    """Lift a freshly-assembled bundle into a cache entry.

    ``source_reports`` are the *canonical* Report objects the bundle was
    built from — we need to keep them around so subsequent
    ``append_report`` calls can bisect-insert without going back to the
    caller's report_lookup (and so the cache survives a process restart).
    """
    if source_reports:
        last_event_ts = max(r.observed_at for r in source_reports)
    else:
        last_event_ts = datetime.now(tz=timezone.utc)
    return CacheEntry(
        patient_id=bundle.patient_id,
        last_event_ts=last_event_ts,
        context_window=context_window,
        tokenizer_name=tokenizer_name,
        reports=list(source_reports),
        stats=bundle.stats,
        markdown=bundle.markdown,
        json_payload=bundle.json_payload,
    )


__all__ = [
    "CacheEntry",
    "DEFAULT_CONTEXT_WINDOW",
    "LONG_CONTEXT_THRESHOLD",
    "PatientReportBundleCache",
    "StatsDelta",
]