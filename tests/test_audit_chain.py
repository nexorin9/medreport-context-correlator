"""Tests for the SM3 hash-chained AuditChain (T11).

Coverage matrix:

1. **Empty chain** — verify() returns ok=True, length=0, head_hash=genesis.
2. **Append 5 events** — each event is hashed; verify() succeeds.
3. **Tamper detection** — flipping a byte in event[2]'s payload breaks
   verify() at index 2 with a non-ok result.
4. **Chain head pointer** — head() returns the right (hash, length) tuple.
5. **Idempotent append** — appending the same event twice does not
   extend the chain (curr_hash matches and the second call is a no-op).
6. **Genesis link** — the first event's prev_hash equals GENESIS_PREV_HASH.
7. **Filter by patient** — find_by_patient only returns events with a
   matching patient reference.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mcc.audit.audit_event import (
    AuditEvent,
    AuditOutcome,
    AuditSubtype,
    PurposeOfUse,
)
from mcc.audit.sm3_chain import (
    AuditChain,
    GENESIS_PREV_HASH,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def audit_chain(tmp_data_dir: Path) -> AuditChain:
    """Return an isolated AuditChain rooted in the temp data dir."""
    return AuditChain(log_dir=tmp_data_dir / "audit")


def _mk_event(
    *,
    patient_id: str = "P-0001",
    session_id: str | None = "sess-1",
    subtype: AuditSubtype = AuditSubtype.QUERY,
    action: str = "test.action",
    payload: dict | None = None,
) -> AuditEvent:
    return AuditEvent(
        event_id=str(uuid.uuid4()),
        session_id=session_id,
        subtype=subtype,
        action=action,
        outcome=AuditOutcome.SUCCESS,
        purpose_of_use=PurposeOfUse.HEALTHCARE_OPERATIONS,
        recorded_at=datetime.now(tz=timezone.utc),
        patient={"patient_id": patient_id},
        payload=payload or {"k": "v"},
    )


# ---------------------------------------------------------------------------
# Empty chain
# ---------------------------------------------------------------------------


def test_empty_chain_is_ok(audit_chain: AuditChain) -> None:
    result = audit_chain.verify()
    assert result.ok is True
    assert result.length == 0
    assert result.bad_index is None
    assert result.head_hash == GENESIS_PREV_HASH


def test_empty_chain_head_is_genesis(audit_chain: AuditChain) -> None:
    head_hash, length = audit_chain.head()
    assert length == 0
    assert head_hash == GENESIS_PREV_HASH


# ---------------------------------------------------------------------------
# Append + verify
# ---------------------------------------------------------------------------


def test_append_populates_hash_fields(audit_chain: AuditChain) -> None:
    event = _mk_event()
    out = audit_chain.append(event)
    assert out.prev_hash == GENESIS_PREV_HASH
    assert out.curr_hash is not None
    assert len(out.curr_hash) == 64  # SM3 hex = 64 chars
    assert out.hash_alg == "SM3"


def test_append_five_events_verify_ok(audit_chain: AuditChain) -> None:
    events = [_mk_event(action=f"step.{i}") for i in range(5)]
    for e in events:
        audit_chain.append(e)
    result = audit_chain.verify()
    assert result.ok is True
    assert result.length == 5
    head_hash, length = audit_chain.head()
    assert length == 5
    assert head_hash == result.head_hash


def test_chain_links_consecutive_hashes(audit_chain: AuditChain) -> None:
    e1 = audit_chain.append(_mk_event())
    e2 = audit_chain.append(_mk_event())
    assert e2.prev_hash == e1.curr_hash


def test_idempotent_append_does_not_extend_chain(audit_chain: AuditChain) -> None:
    event = audit_chain.append(_mk_event())
    first_head, first_len = audit_chain.head()
    # Re-append the same event (curr_hash already populated).
    same = audit_chain.append(event)
    second_head, second_len = audit_chain.head()
    assert first_len == second_len == 1
    assert first_head == second_head
    assert same.curr_hash == event.curr_hash


# ---------------------------------------------------------------------------
# Tamper detection
# ---------------------------------------------------------------------------


def _read_chain_lines(chain_path: Path) -> list[str]:
    return chain_path.read_text(encoding="utf-8").splitlines()


def _write_chain_lines(chain_path: Path, lines: list[str]) -> None:
    chain_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_verify_detects_payload_tamper(audit_chain: AuditChain) -> None:
    for i in range(4):
        audit_chain.append(_mk_event(action=f"step.{i}"))
    # Mutate the second event's payload in place.
    lines = _read_chain_lines(audit_chain.chain_path)
    assert len(lines) == 4
    payload = json.loads(lines[1])
    payload["payload"]["injected"] = "tampered"
    lines[1] = json.dumps(payload, ensure_ascii=False)
    _write_chain_lines(audit_chain.chain_path, lines)

    result = audit_chain.verify()
    assert result.ok is False
    assert result.bad_index == 1
    assert result.bad_reason is not None
    assert "hash mismatch" in result.bad_reason.lower() or "curr_hash mismatch" in result.bad_reason.lower()


def test_verify_detects_prev_hash_tamper(audit_chain: AuditChain) -> None:
    for i in range(3):
        audit_chain.append(_mk_event(action=f"step.{i}"))
    lines = _read_chain_lines(audit_chain.chain_path)
    payload = json.loads(lines[2])
    payload["prev_hash"] = "0" * 64
    lines[2] = json.dumps(payload, ensure_ascii=False)
    _write_chain_lines(audit_chain.chain_path, lines)

    result = audit_chain.verify()
    assert result.ok is False
    assert result.bad_index == 2
    assert "prev_hash" in (result.bad_reason or "")


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def test_find_by_patient_filters_correctly(audit_chain: AuditChain) -> None:
    audit_chain.append(_mk_event(patient_id="P-A"))
    audit_chain.append(_mk_event(patient_id="P-B"))
    audit_chain.append(_mk_event(patient_id="P-A"))
    a_events = audit_chain.find_by_patient("P-A")
    b_events = audit_chain.find_by_patient("P-B")
    assert len(a_events) == 2
    assert len(b_events) == 1
    assert all(e.patient.patient_id == "P-A" for e in a_events)


def test_iter_events_yields_in_order(audit_chain: AuditChain) -> None:
    ids = []
    for i in range(3):
        ev = audit_chain.append(_mk_event(action=f"step.{i}"))
        ids.append(ev.event_id)
    emitted = [e.event_id for e in audit_chain.iter_events()]
    assert emitted == ids


# ---------------------------------------------------------------------------
# Persistence across instances
# ---------------------------------------------------------------------------


def test_chain_persists_across_instances(tmp_data_dir: Path) -> None:
    chain1 = AuditChain(log_dir=tmp_data_dir / "audit")
    chain1.append(_mk_event())
    chain1.append(_mk_event())

    # New instance reading from the same directory sees both events.
    chain2 = AuditChain(log_dir=tmp_data_dir / "audit")
    head_hash, length = chain2.head()
    assert length == 2
    assert chain2.read_all()[1].prev_hash == chain1.read_all()[0].curr_hash
    result = chain2.verify()
    assert result.ok is True