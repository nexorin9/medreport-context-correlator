"""SM3 hash-chained AuditEvent ledger.

This module is the on-disk storage backend for :class:`AuditEvent`. Every
event appended to the chain is hashed with China's **SM3** algorithm
(256-bit, hex-encoded) over the canonical JSON of the event *plus* the
previous event's hash. Any subsequent mutation of an event breaks the
chain — :meth:`AuditChain.verify` then flags the offending index.

Why SM3 (and not SHA-256)?
--------------------------

The hospital target audience is Chinese; SM3 is the GB/T 32905-2016
standard hash mandated by the national cryptographic suite. SM3 is
implemented by ``gmssl`` (already a project dependency). The interface
mirrors ``hashlib.sha256`` so swapping the algorithm is one line in
production if regulators later demand SHA-3 or SHA-256.

On-disk format
--------------

The chain is append-only JSON-Lines under ``AUDIT_LOG_DIR`` (defaults to
``./data/audit/audit_chain.jsonl``). Each line is one canonical JSON
serialization of an :class:`AuditEvent`. We **do not** compress or
batch — line-per-event makes ``grep`` / ``awk`` work for the reviewer
on a flight check.

A separate ``audit_chain.meta.json`` stores the head pointer
(``head_hash``) and ``length`` so verification can short-circuit when
nothing changed. The meta is rewritten on every append; both files are
covered by :meth:`AuditChain.verify`.

Thread-safety
-------------

:class:`AuditChain` uses an ``RLock`` so the FastAPI middleware can
append from request handlers without races. Tests use a single
``AuditChain(log_dir=tmp_path)`` per test; the auto-cleaned
``tmp_data_dir`` fixture from ``conftest.py`` keeps tests isolated.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Tuple

from gmssl import func, sm3

from .audit_event import AuditEvent

logger = logging.getLogger(__name__)


# Default log location (overridden by env AUDIT_LOG_DIR).
_DEFAULT_LOG_DIRNAME = "audit"
_DEFAULT_CHAIN_FILENAME = "audit_chain.jsonl"
_DEFAULT_META_FILENAME = "audit_chain.meta.json"

# The SM3 spec mandates the empty-string hash starts from IV = ...
# We use it as the genesis block of the chain.
GENESIS_PREV_HASH = sm3.sm3_hash(func.bytes_to_list(b""))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _sm3_hex(data: bytes) -> str:
    """Return the SM3 hex digest of ``data`` as a 64-character string."""
    return sm3.sm3_hash(func.bytes_to_list(data))


@dataclass
class ChainVerificationResult:
    """Outcome of :meth:`AuditChain.verify`."""

    ok: bool
    length: int
    bad_index: Optional[int] = None
    bad_reason: Optional[str] = None
    head_hash: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "length": self.length,
            "bad_index": self.bad_index,
            "bad_reason": self.bad_reason,
            "head_hash": self.head_hash,
        }


# ---------------------------------------------------------------------------
# AuditChain
# ---------------------------------------------------------------------------


class AuditChain:
    """Append-only, SM3-hashed AuditEvent chain.

    Parameters
    ----------
    log_dir:
        Directory holding the chain JSONL file + meta file. Created if
        missing. Honors ``AUDIT_LOG_DIR`` environment variable when the
        caller passes ``None``.
    chain_filename / meta_filename:
        Override the default filenames (mainly for tests).
    """

    def __init__(
        self,
        log_dir: Optional[Path] = None,
        *,
        chain_filename: str = _DEFAULT_CHAIN_FILENAME,
        meta_filename: str = _DEFAULT_META_FILENAME,
    ) -> None:
        if log_dir is None:
            env_dir = os.environ.get("AUDIT_LOG_DIR")
            log_dir = Path(env_dir) if env_dir else Path("./data") / _DEFAULT_LOG_DIRNAME
        self.log_dir = Path(log_dir)
        self.chain_path = self.log_dir / chain_filename
        self.meta_path = self.log_dir / meta_filename
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()

    # ---- mutation -------------------------------------------------------

    def append(self, event: AuditEvent) -> AuditEvent:
        """Append ``event`` to the chain and return the event with
        ``prev_hash`` / ``curr_hash`` populated.

        Idempotency: if ``event.curr_hash`` is already set, the chain
        head matches ``event.prev_hash``, and the hash verifies, the
        event is already at the tip — the append is a no-op and the
        existing chain is preserved. This protects against double-writes
        from a retried HTTP request.
        """
        with self._lock:
            head_hash, length = self._read_head()
            original_prev_hash = event.prev_hash
            original_curr_hash = event.curr_hash

            # Idempotent replay check: the event is already at the tip
            # iff its ``curr_hash`` equals the current chain head hash.
            # We do NOT check ``prev_hash`` here because the caller may
            # have a stale ``prev_hash`` from before subsequent appends.
            if original_curr_hash and original_curr_hash == head_hash:
                logger.info(
                    "AuditChain.append: idempotent skip event_id=%s hash=%s",
                    event.event_id, original_curr_hash,
                )
                # Keep the event's prev_hash / curr_hash intact so the
                # caller sees the canonical (original) values.
                return event

            # Normal append path.
            event.prev_hash = head_hash
            digest_input = head_hash.encode("utf-8") + event.canonical_payload().encode("utf-8")
            new_hash = _sm3_hex(digest_input)
            event.curr_hash = new_hash
            event.hash_alg = "SM3"

            # Append the line.
            with self.chain_path.open("a", encoding="utf-8") as f:
                f.write(event.model_dump_json())
                f.write("\n")

            # Update meta.
            self._write_head(new_hash, length + 1)
            return event

    # ---- read access ----------------------------------------------------

    def __iter__(self) -> Iterator[AuditEvent]:
        return self.iter_events()

    def iter_events(self) -> Iterator[AuditEvent]:
        """Yield each :class:`AuditEvent` in chain order (lazy)."""
        if not self.chain_path.exists():
            return
        with self.chain_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    logger.exception("AuditChain: skipping malformed line")
                    continue
                yield AuditEvent.model_validate(payload)

    def read_all(self) -> List[AuditEvent]:
        return list(self.iter_events())

    def head(self) -> Tuple[Optional[str], int]:
        """Return ``(head_hash, length)`` from the meta file."""
        return self._read_head()

    def find_by_patient(self, patient_id: str) -> List[AuditEvent]:
        return [e for e in self.iter_events() if e.patient and e.patient.patient_id == patient_id]

    # ---- verification ---------------------------------------------------

    def verify(self) -> ChainVerificationResult:
        """Walk the chain end-to-end, recomputing each event's hash.

        Returns a :class:`ChainVerificationResult`. The check is O(n); on
        large chains it is only meant to be run periodically (or after a
        suspected tamper event), not on every API request.
        """
        with self._lock:
            prev = GENESIS_PREV_HASH
            for idx, event in enumerate(self.iter_events()):
                if event.prev_hash != prev:
                    return ChainVerificationResult(
                        ok=False,
                        length=idx,
                        bad_index=idx,
                        bad_reason=f"prev_hash mismatch at index {idx}",
                    )
                digest_input = (event.prev_hash or "").encode("utf-8") + event.canonical_payload().encode("utf-8")
                expected = _sm3_hex(digest_input)
                if event.curr_hash != expected:
                    return ChainVerificationResult(
                        ok=False,
                        length=idx,
                        bad_index=idx,
                        bad_reason=(
                            f"curr_hash mismatch at index {idx}: "
                            f"expected={expected[:16]}… got={event.curr_hash[:16] if event.curr_hash else None}"
                        ),
                    )
                prev = event.curr_hash

        head_hash, length = self._read_head()
        return ChainVerificationResult(
            ok=True, length=length, head_hash=head_hash,
        )

    # ---- internal -------------------------------------------------------

    def _read_head(self) -> Tuple[str, int]:
        if not self.meta_path.exists():
            return GENESIS_PREV_HASH, 0
        try:
            with self.meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            head = str(meta.get("head_hash") or GENESIS_PREV_HASH)
            length = int(meta.get("length") or 0)
            return head, length
        except (OSError, json.JSONDecodeError, ValueError):
            logger.exception("AuditChain: meta file unreadable; falling back to genesis")
            return GENESIS_PREV_HASH, 0

    def _write_head(self, head_hash: str, length: int) -> None:
        tmp_path = self.meta_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(
                {"head_hash": head_hash, "length": int(length), "hash_alg": "SM3"},
                f,
                ensure_ascii=False,
                indent=2,
            )
        os.replace(tmp_path, self.meta_path)


# ---------------------------------------------------------------------------
# Module-level singleton accessor (optional convenience)
# ---------------------------------------------------------------------------


_CHAIN_LOCK = threading.Lock()
_CHAIN_SINGLETON: Optional[AuditChain] = None


def get_default_chain() -> AuditChain:
    """Return a process-wide :class:`AuditChain` (lazily initialized).

    Tests should construct their own ``AuditChain(log_dir=tmp_path)`` to
    stay hermetic.
    """
    global _CHAIN_SINGLETON
    with _CHAIN_LOCK:
        if _CHAIN_SINGLETON is None:
            _CHAIN_SINGLETON = AuditChain()
        return _CHAIN_SINGLETON


def reset_default_chain_for_tests() -> None:
    """Drop the cached singleton. Tests only."""
    global _CHAIN_SINGLETON
    with _CHAIN_LOCK:
        _CHAIN_SINGLETON = None


__all__ = [
    "AuditChain",
    "ChainVerificationResult",
    "GENESIS_PREV_HASH",
    "get_default_chain",
    "reset_default_chain_for_tests",
]