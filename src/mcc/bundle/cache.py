"""Bundle cache persistence + LRU eviction helpers (T25).

This module isolates the *storage* layer of the bundle cache from the
*assembly* layer (see :mod:`mcc.bundle.incremental`). The split lets us:

* unit-test LRU / persistence semantics without spinning up the
  PatientReportBundleAssembler;
* swap the on-disk backend (JSON today; SQLite tomorrow) without
  touching the assembler-facing API.

Layout on disk::

    <cache_dir>/
        <sanitized_patient_id>.json
        <sanitized_patient_id>.json
        ...

Each ``<sanitized_patient_id>.json`` file is the JSON form of one
:class:`CacheEntry` (see :mod:`mcc.bundle.incremental`). Filenames are
sanitised aggressively because ``patient_id`` is operator-supplied
and we never want path traversal to escape the cache directory.

Failure modes
-------------

* Corrupt JSON → silently dropped (degraded cache; the next access
  rebuilds from the source ``ReportLookup``).
* Permission denied on the cache directory → :class:`BundleCacheStore`
  records the failure in ``last_error`` but never raises; cache reads
  simply act as cold misses.
* Disk full → ``persist`` swallows the OSError and logs a warning.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional

from ..ingest.schema import Report
from .tokenizer import Tokenizer


logger = logging.getLogger(__name__)


DEFAULT_CACHE_DIR = Path("./data/bundle_cache")
"""Default cache directory. Override via env ``MCC_BUNDLE_CACHE_DIR``."""

DEFAULT_MAX_ENTRIES = 256
"""LRU cap. Each entry holds one patient's full bundle."""


# ---------------------------------------------------------------------------
# Disk path helpers
# ---------------------------------------------------------------------------


def sanitize_patient_id(pid: str) -> str:
    """Restrict ``pid`` to a filesystem-safe slug.

    Strips any non-alphanumeric / non-``-`` / non-``_`` / non-``.`` chars
    and clamps the length to 128. Returns ``"unknown"`` for empty input.
    """
    if not pid:
        return "unknown"
    cleaned = "".join(
        c if (c.isalnum() or c in "-_.") else "_" for c in pid
    )
    return cleaned[:128] or "unknown"


def entry_path(cache_dir: Path, patient_id: str) -> Path:
    """Resolve the on-disk JSON path for ``patient_id``.

    Path containment check: the returned path is anchored under
    ``cache_dir`` to defeat accidental directory traversal via crafted
    patient_ids.
    """
    safe = sanitize_patient_id(patient_id)
    target = (cache_dir / f"{safe}.json").resolve()
    base = cache_dir.resolve()
    # Python's Path.resolve() collapses ".." segments — we double-check
    # by comparing string prefixes to be defensive against symlinks
    # that resolve() might still escape via on platforms we don't run.
    try:
        target.relative_to(base)
    except ValueError:  # pragma: no cover — defence in depth
        raise ValueError(
            f"refusing to write cache entry outside {base}: {target}"
        )
    return target


# ---------------------------------------------------------------------------
# LRU store
# ---------------------------------------------------------------------------


@dataclass
class LRUCacheStats:
    """Aggregate stats — surfaced for /metrics-style introspection."""

    entries: int
    max_entries: int
    last_error: Optional[str] = None

    @property
    def capacity_used_pct(self) -> int:
        return int(100 * self.entries / max(self.max_entries, 1))


class BundleCacheStore:
    """LRU-evicting, on-disk persistent cache of arbitrary ``(patient_id, blob)`` pairs.

    The store knows nothing about ``Report`` / ``PatientReportBundle`` —
    it just persists ``blob`` (a JSON-serialisable dict) keyed by
    ``patient_id``. The :mod:`mcc.bundle.incremental` module is
    responsible for translating between bundles and blobs.
    """

    def __init__(
        self,
        *,
        cache_dir: Optional[Path] = None,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> None:
        env_dir = os.environ.get("MCC_BUNDLE_CACHE_DIR")
        self._cache_dir: Path = (
            cache_dir
            if cache_dir is not None
            else (Path(env_dir) if env_dir else DEFAULT_CACHE_DIR)
        )
        self._max_entries = max_entries
        self._index: Dict[str, dict] = {}
        self._order: Deque[str] = deque()
        self._last_error: Optional[str] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    @property
    def max_entries(self) -> int:
        return self._max_entries

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def has(self, patient_id: str) -> bool:
        return patient_id in self._index

    def get(self, patient_id: str) -> Optional[dict]:
        """Return the cached blob for ``patient_id`` (no rebuild)."""
        blob = self._index.get(patient_id)
        if blob is None:
            return None
        self._touch(patient_id)
        return blob

    def put(self, patient_id: str, blob: dict, *, persist: bool = True) -> None:
        """Insert / update a cache entry; optionally flush to disk."""
        if patient_id in self._index:
            self._order = deque(x for x in self._order if x != patient_id)
        elif len(self._index) >= self._max_entries:
            try:
                oldest = self._order[0]
            except IndexError:
                oldest = None
            if oldest is not None and oldest != patient_id:
                self.evict(oldest)
        self._index[patient_id] = blob
        self._order.append(patient_id)
        if persist:
            self._write_to_disk(patient_id, blob)

    def evict(self, patient_id: str) -> None:
        """Remove a single patient from in-memory + on-disk cache."""
        if patient_id in self._index:
            del self._index[patient_id]
        self._order = deque(x for x in self._order if x != patient_id)
        path = entry_path(self._cache_dir, patient_id)
        if path.exists():
            try:
                path.unlink()
            except OSError as exc:  # pragma: no cover
                self._last_error = f"unlink failed: {exc}"

    def clear(self) -> None:
        """Wipe in-memory + on-disk cache entirely."""
        for pid in list(self._index.keys()):
            self.evict(pid)
        if self._cache_dir.exists():
            for child in self._cache_dir.glob("*.json"):
                try:
                    child.unlink()
                except OSError:  # pragma: no cover
                    pass

    def stats(self) -> LRUCacheStats:
        return LRUCacheStats(
            entries=len(self._index),
            max_entries=self._max_entries,
            last_error=self._last_error,
        )

    def keys(self) -> Iterable[str]:
        """Return an iterator over the in-memory patient_id keys (oldest→newest)."""
        return iter(self._order)

    # ------------------------------------------------------------------
    # Disk I/O
    # ------------------------------------------------------------------

    def _write_to_disk(self, patient_id: str, blob: dict) -> None:
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            path = entry_path(self._cache_dir, patient_id)
            path.write_text(
                json.dumps(blob, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as exc:  # pragma: no cover
            self._last_error = f"write failed for {patient_id}: {exc}"
            logger.warning("bundle cache persist failed for %s: %s", patient_id, exc)

    def warm_from_disk(self, *, loader=None) -> int:
        """Pre-load any on-disk cache entries into memory.

        Parameters
        ----------
        loader : callable, optional
            ``loader(blob_dict) -> blob_dict`` — used by callers to
            upgrade old cache schemas. The default is identity.

        Returns
        -------
        int
            Number of entries successfully hydrated. Corrupt or missing
            files are silently skipped (degraded cache, never raises).
        """
        loader = loader or (lambda x: x)
        if not self._cache_dir.exists():
            return 0
        loaded = 0
        for path in sorted(self._cache_dir.glob("*.json")):
            try:
                blob = json.loads(path.read_text(encoding="utf-8"))
                patient_id = blob.get("patient_id")
                if not patient_id:
                    continue
                blob = loader(blob)
                if len(self._index) >= self._max_entries:
                    break
                self.put(patient_id, blob, persist=False)
                loaded += 1
            except Exception as exc:  # pragma: no cover
                self._last_error = f"warm_from_disk skip {path}: {exc}"
                logger.warning("skipping corrupt bundle cache %s: %s", path, exc)
        return loaded

    # ------------------------------------------------------------------
    # LRU touch
    # ------------------------------------------------------------------

    def _touch(self, patient_id: str) -> None:
        self._order = deque(x for x in self._order if x != patient_id)
        self._order.append(patient_id)


__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_MAX_ENTRIES",
    "BundleCacheStore",
    "LRUCacheStats",
    "entry_path",
    "sanitize_patient_id",
]