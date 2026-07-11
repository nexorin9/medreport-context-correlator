"""Ingest-stage audit hook (T17).

For every batch run through :func:`mcc.ingest.ingest_batch`, the audit
hook writes a single :class:`AuditEvent` (``subtype='ingest'``) to a
cache file under ``src/mcc/audit/cache/ingest_<batch_id>.jsonl``. The
T11 SM3 chain appends the same event to the persistent log chain.

Why split into a cache file?

* **Decoupling** — the ``ingest`` subsystem should remain importable
  without forcing the heavy :mod:`mcc.audit.sm3_chain` (which pulls in
  ``gmssl``) on the hot path. The cache file is just ``jsonl``.
* **Idempotency** — re-running the same batch (e.g. after a Kafka
  re-delivery) with the same ``batch_id`` is a no-op; the hook checks
  the cache for an existing event and returns it instead of writing
  again.
* **Flight-check retrievability** — a reviewer should be able to
  ``grep`` an audit cache by patient and see the exact ingest counts
  without re-running the pipeline.

Design constraints
------------------

* Returns ``None`` on hard failure (file system error, schema error)
  rather than raising — the ingest pipeline must never crash because
  audit couldn't write, but it logs the failure to ``stderr`` so the
  operator notices.
* The cached :class:`AuditEvent` always carries a populated
  ``payload`` with ``source_kind_histogram`` and ``observed_at_min/max``
  for the batch — that's the contract T30 and T32 search views rely on.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..audit.audit_event import (
    AuditAgent,
    AuditEvent,
    AuditSource,
    make_ingest_event,
)
from ..ingest.schema import IngestResult, Report, SourceKind, UnparsedItem

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cache directory & defaults
# ---------------------------------------------------------------------------


# Mirror the SM3 chain's default location pattern so reviewers find both
# kinds of audit artifacts under the same ``AUDIT_LOG_DIR``.
_DEFAULT_CACHE_DIRNAME = "audit/cache"


def _default_cache_dir() -> Path:
    env = os.environ.get("AUDIT_LOG_DIR")
    base = Path(env) if env else Path("./data") / "audit"
    return base / "cache"


# ---------------------------------------------------------------------------
# Pure helpers — also useful for the T17 e2e fixture loader
# ---------------------------------------------------------------------------


def compute_source_kind_histogram(reports: Iterable[Report]) -> Dict[str, int]:
    """Return ``{SourceKind.value: count}`` for the parsed reports."""
    out: Dict[str, int] = {}
    for r in reports:
        key = r.source_kind.value
        out[key] = out.get(key, 0) + 1
    return out


def compute_observed_at_range(
    reports: Iterable[Report],
) -> Tuple[Optional[datetime], Optional[datetime]]:
    """Return ``(min, max)`` of ``Report.observed_at`` in UTC.

    Empty input → ``(None, None)``. Datetimes are normalized to tz-aware
    UTC before comparison.
    """
    min_dt: Optional[datetime] = None
    max_dt: Optional[datetime] = None
    for r in reports:
        dt = r.observed_at
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        if min_dt is None or dt < min_dt:
            min_dt = dt
        if max_dt is None or dt > max_dt:
            max_dt = dt
    return min_dt, max_dt


def build_ingest_event(
    *,
    batch_id: str,
    result: IngestResult,
    system_id: str = "mcc.ingest.audit_hook",
    observed_at_min: Optional[datetime] = None,
    observed_at_max: Optional[datetime] = None,
    source: Optional[AuditSource] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> AuditEvent:
    """Build a fully-populated :class:`AuditEvent` for the batch.

    ``observed_at_min/max`` are auto-computed from ``result.reports``
    when not provided.
    """
    histogram = compute_source_kind_histogram(result.reports)
    if observed_at_min is None and observed_at_max is None:
        observed_at_min, observed_at_max = compute_observed_at_range(result.reports)

    outcome_kwargs: Dict[str, Any] = {}
    if result.unparsed_items:
        # Surface unparsed-item presence as a minor failure so flight-check
        # search can filter on outcome='minor' if they want only clean batches.
        from ..audit.audit_event import AuditOutcome
        outcome_kwargs["outcome"] = AuditOutcome.MINOR_FAILURE

    event = make_ingest_event(
        event_id=f"ingest-{batch_id}",
        batch_id=batch_id,
        agent=AuditAgent(system_id=system_id),
        source=source,
        report_count=len(result.reports),
        unparsed_count=len(result.unparsed_items),
        warning_count=len(result.warnings),
        observed_at_min=(observed_at_min.isoformat() if observed_at_min else None),
        observed_at_max=(observed_at_max.isoformat() if observed_at_max else None),
        source_kind_histogram=histogram,
        extra=extra,
        **outcome_kwargs,
    )
    return event


# ---------------------------------------------------------------------------
# File-backed cache
# ---------------------------------------------------------------------------


class IngestAuditCache:
    """Append-only cache of ingest AuditEvents under ``cache/`` directory.

    Each batch writes one event to its own jsonl file:
    ``<cache_dir>/ingest_<batch_id>.jsonl`` (single line). The hook is
    idempotent on the batch_id: re-running with the same batch_id is a
    no-op (the existing event is returned).
    """

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else _default_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # In-memory index: batch_id -> event_id (to make idempotency fast).
        self._seen: Dict[str, str] = {}

    # -- helpers ---------------------------------------------------------

    def _path_for(self, batch_id: str) -> Path:
        # Sanitize: batch_id may contain forward slashes in production;
        # we accept any printable batch_id but normalize path separators.
        safe = batch_id.replace(os.sep, "_")
        return self.cache_dir / f"ingest_{safe}.jsonl"

    def has_event(self, batch_id: str) -> bool:
        """Return True if an event for ``batch_id`` is already cached."""
        with self._lock:
            if batch_id in self._seen:
                return True
            path = self._path_for(batch_id)
            return path.exists()

    def read_event(self, batch_id: str) -> Optional[AuditEvent]:
        """Read the cached event (or None)."""
        path = self._path_for(batch_id)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as f:
            line = f.readline().strip()
        if not line:
            return None
        return AuditEvent.model_validate_json(line)

    # -- mutation --------------------------------------------------------

    def record(self, event: AuditEvent) -> AuditEvent:
        """Write ``event`` to disk; idempotent on ``event.batch_id``.

        Returns the canonical stored event (existing one if already cached).
        """
        if event.batch_id is None:
            raise ValueError("AuditEvent.batch_id must be set before recording.")
        batch_id = event.batch_id
        with self._lock:
            path = self._path_for(batch_id)
            if path.exists():
                existing = self.read_event(batch_id)
                logger.info(
                    "IngestAuditCache.record: idempotent skip batch_id=%s", batch_id,
                )
                return existing or event
            path.write_text(event.model_dump_json() + "\n", encoding="utf-8")
            self._seen[batch_id] = event.event_id
        return event

    # -- management ------------------------------------------------------

    def list_batch_ids(self) -> List[str]:
        return sorted(p.stem.replace("ingest_", "", 1) for p in self.cache_dir.glob("ingest_*.jsonl"))

    def clear(self) -> None:
        """Wipe every cached event. Tests only."""
        with self._lock:
            for p in self.cache_dir.glob("ingest_*.jsonl"):
                p.unlink()
            self._seen.clear()


# ---------------------------------------------------------------------------
# Top-level hook function used by the ingest pipeline
# ---------------------------------------------------------------------------


# Default cache instance (mirrors ``sm3_chain.get_default_chain``).
_CACHE_LOCK = threading.Lock()
_CACHE_SINGLETON: Optional[IngestAuditCache] = None


def get_default_cache() -> IngestAuditCache:
    """Return the process-wide :class:`IngestAuditCache` (lazy)."""
    global _CACHE_SINGLETON
    with _CACHE_LOCK:
        if _CACHE_SINGLETON is None:
            _CACHE_SINGLETON = IngestAuditCache()
        return _CACHE_SINGLETON


def reset_default_cache_for_tests() -> None:
    """Drop the cached singleton. Tests only."""
    global _CACHE_SINGLETON
    with _CACHE_LOCK:
        _CACHE_SINGLETON = None


def new_batch_id(prefix: str = "b") -> str:
    """Return a ULID-ish batch id with the given prefix."""
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def record_ingest(
    result: IngestResult,
    *,
    batch_id: Optional[str] = None,
    cache: Optional[IngestAuditCache] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> AuditEvent:
    """High-level hook: build + cache an ingest AuditEvent.

    ``batch_id`` defaults to a uuid4 hex; pass an explicit one for
    deterministic / replay tests. Always returns the event (new or
    idempotent) so callers can chain ``-> sm3_chain.append(...)``.
    """
    bid = batch_id or new_batch_id()
    cache = cache or get_default_cache()
    event = build_ingest_event(batch_id=bid, result=result, extra=extra)
    try:
        return cache.record(event)
    except OSError:
        logger.exception("record_ingest: cache write failed for batch_id=%s", bid)
        return event


__all__ = [
    "IngestAuditCache",
    "build_ingest_event",
    "compute_observed_at_range",
    "compute_source_kind_histogram",
    "get_default_cache",
    "new_batch_id",
    "record_ingest",
    "reset_default_cache_for_tests",
]
