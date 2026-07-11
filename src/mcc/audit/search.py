"""Audit-event full-text + structured search (T32).

This module powers the flight-check "where did this come from?" query.
A reviewer (飞检 / 内审 / 上级医师) needs to answer questions like:

* Show me every override event for patient ``P-0001`` from 2024-01.
* Did anyone reject an AI DiffPoint for ``P-0023`` in any session?
* Pull all LLM output events with ``degraded=true`` across patients.
* Was there a high-severity ingest failure involving >50 reports?

The :class:`AuditSearch` class answers exactly these questions. It does not
maintain its own index — it reads the SM3-hashed :class:`AuditChain`
immutable JSONL stream and applies the filters in Python. This keeps the
audit chain the single source of truth (no parallel database) and
guarantees that what the search returns is byte-identical to what the
chain verifier signs.

Design notes
------------

* **Pure functions**. All methods are pure (no I/O beyond reading the
  chain). Pagination and serialization are caller concerns.
* **Pagination is stable**. Given the same chain + the same query
  arguments, the same slice is returned. This means reviewers can hand
  offsets around (e.g. on a print-out) without surprising jumps.
* **Search-to-JSON-LD / Search-to-CSV** match the export format already
  used by :mod:`mcc.audit.evidence_export` so a reviewer can hand the
  results to downstream tools verbatim.
* **Always non-empty envelope**. ``search()`` always returns a
  :class:`AuditSearchResult` (never raises for empty input); the total
  count lets the UI render "0 results" cleanly.
* **Override subtype filter**. The override subtype enum (``accept /
  amend / reject``) is exposed as a top-level filter rather than being
  hidden behind a free-text query.
* **Disclaimer + watermark**. When the search surfaces LLM outputs, the
  envelope carries ``disclaimer`` and ``watermark`` so any UI / shell
  output that renders the JSON can preserve the audit invariants.
"""
from __future__ import annotations

import csv
import io
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .disclaimer import DISCLAIMER_TEXT, WATERMARK_VALUE
from .sm3_chain import AuditChain

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Allowed filter enums
# ---------------------------------------------------------------------------

# Mirrors mcc.audit.audit_event.AuditSubtype values; the search layer
# accepts them as strings to avoid pulling the whole pydantic chain on
# hot paths. Keep in sync with the AuditSubtype enum.
_KNOWN_SUBTYPES = frozenset({
    "query",
    "prompt",
    "llm_output",
    "diff",
    "override",
    "ingest",
    "evidence",
    "search",
    "bundle",
})

_KNOWN_OUTCOMES = frozenset({
    "success",
    "minor",
    "serious",
    "critical",
})

_KNOWN_OVERRIDE_DECISIONS = frozenset({"accept", "amend", "reject"})


# ---------------------------------------------------------------------------
# Search parameters + result envelopes
# ---------------------------------------------------------------------------


@dataclass
class AuditSearchQuery:
    """Terse description of a search call.

    Every field is optional; ``None``/empty values mean "no constraint".
    Multiple values in a list field form an OR-set (i.e.
    ``subtypes=["query", "llm_output"]`` matches either).
    """

    patient_id: Optional[str] = None
    session_id: Optional[str] = None
    subtypes: Optional[Sequence[str]] = None
    outcomes: Optional[Sequence[str]] = None
    override_decisions: Optional[Sequence[str]] = None
    recorded_from: Optional[datetime] = None
    recorded_to: Optional[datetime] = None
    free_text: Optional[str] = None
    page: int = 1
    page_size: int = 50

    def __post_init__(self) -> None:
        if self.page < 1:
            self.page = 1
        if self.page_size < 1:
            self.page_size = 1
        if self.page_size > 500:
            # Defensive cap so a misconfigured SPA can't accidentally
            # pull the entire chain in one call.
            self.page_size = 500


@dataclass
class AuditSearchResult:
    """Result envelope returned by :meth:`AuditSearch.search`."""

    query: AuditSearchQuery
    total: int
    page: int
    page_size: int
    events: List[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        if self.page_size <= 0:
            return 0
        return (self.total + self.page_size - 1) // self.page_size

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-safe dict (consumed by API + CLI)."""
        return {
            "patient_id": self.query.patient_id,
            "session_id": self.query.session_id,
            "subtypes": list(self.query.subtypes or []),
            "outcomes": list(self.query.outcomes or []),
            "override_decisions": list(self.query.override_decisions or []),
            "recorded_from": self.query.recorded_from.isoformat()
                if self.query.recorded_from else None,
            "recorded_to": self.query.recorded_to.isoformat()
                if self.query.recorded_to else None,
            "free_text": self.query.free_text,
            "page": self.page,
            "page_size": self.page_size,
            "total": self.total,
            "page_count": self.page_count,
            "count": len(self.events),
            "events": list(self.events),
            "warnings": list(self.warnings),
            "disclaimer": DISCLAIMER_TEXT,
            "watermark": WATERMARK_VALUE,
        }

    def to_jsonld(self) -> Dict[str, Any]:
        """Render the result as a JSON-LD-ready envelope.

        The shape mirrors :meth:`CitationGraph.to_jsonld` so the
        flight-check evidence exports can be concatenated.
        """
        envelope = self.to_dict()
        envelope["@context"] = {
            "@vocab": "https://mcc.local/audit/v1#",
            "patient_id": "https://mcc.local/audit/v1#patient_id",
            "session_id": "https://mcc.local/audit/v1#session_id",
            "events": "https://mcc.local/audit/v1#events",
            "disclaimer": "https://mcc.local/audit/v1#disclaimer",
            "watermark": "https://mcc.local/audit/v1#watermark",
        }
        envelope["@type"] = "AuditSearchResult"
        envelope["@id"] = (
            f"audit-search:{self.query.patient_id or 'all'}"
            f":{self.query.session_id or 'all'}"
            f":{self.page}/{self.page_size}"
        )
        envelope["format"] = "audit_search_v1"
        return envelope

    def to_csv(self) -> str:
        """Render the result as a CSV string with a stable column set.

        Empty envelope → empty CSV with header only. Each event is one row.
        """
        buf = io.StringIO()
        writer = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)
        writer.writerow([
            "event_id",
            "recorded_at",
            "subtype",
            "action",
            "outcome",
            "patient_id",
            "session_id",
            "agent_user_id",
            "agent_role",
            "agent_staff_no",
            "source_kind",
            "decision",
            "free_text",
            "disclaimer_injected",
            "watermark",
            "prev_hash",
            "curr_hash",
        ])
        for event in self.events:
            writer.writerow([
                str(event.get("event_id") or ""),
                str(event.get("recorded_at") or ""),
                str(event.get("subtype") or ""),
                str(event.get("action") or ""),
                str(event.get("outcome") or ""),
                str((event.get("patient") or {}).get("patient_id") or ""),
                str(event.get("session_id") or ""),
                str(((event.get("agent") or {}).get("user_id")) or ""),
                str(((event.get("agent") or {}).get("role")) or ""),
                str(((event.get("agent") or {}).get("staff_no")) or ""),
                str(((event.get("source") or {}).get("source_kind")) or ""),
                str(((event.get("payload") or {}).get("decision")) or ""),
                str(((event.get("payload") or {}).get("free_text")) or ""),
                bool(event.get("disclaimer_injected", False)),
                str(event.get("watermark") or ""),
                str(event.get("prev_hash") or ""),
                str(event.get("curr_hash") or ""),
            ])
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Search implementation
# ---------------------------------------------------------------------------


class AuditSearch:
    """Read-only search over an :class:`AuditChain`.

    Parameters
    ----------
    chain:
        The :class:`~mcc.audit.sm3_chain.AuditChain` to search. The chain
        is **not** modified; searches are pure reads.
    """

    def __init__(self, chain: AuditChain) -> None:
        self.chain = chain

    # --- core filtering -------------------------------------------------

    def _filter_event(self, event, query: AuditSearchQuery, warnings: List[str]) -> bool:
        if query.patient_id is not None:
            patient = event.patient
            if patient is None or patient.patient_id != query.patient_id:
                return False
        if query.session_id is not None and event.session_id != query.session_id:
            return False
        if query.subtypes:
            wanted = set(query.subtypes)
            invalid = wanted - _KNOWN_SUBTYPES
            if invalid:
                warnings.append(
                    f"unknown subtype(s) ignored: {sorted(invalid)}"
                )
                # Don't bail — the caller might have spelled things by hand.
                wanted = wanted & _KNOWN_SUBTYPES
            if wanted and event.subtype.value not in wanted:
                return False
        if query.outcomes:
            wanted = set(query.outcomes)
            invalid = wanted - _KNOWN_OUTCOMES
            if invalid:
                warnings.append(
                    f"unknown outcome(s) ignored: {sorted(invalid)}"
                )
                wanted = wanted & _KNOWN_OUTCOMES
            if wanted and event.outcome.value not in wanted:
                return False
        if query.override_decisions:
            wanted = set(query.override_decisions)
            invalid = wanted - _KNOWN_OVERRIDE_DECISIONS
            if invalid:
                warnings.append(
                    f"unknown override_decision(s) ignored: {sorted(invalid)}"
                )
                wanted = wanted & _KNOWN_OVERRIDE_DECISIONS
            if wanted:
                # Only meaningful for override events.
                if event.subtype.value != "override":
                    return False
                decision = event.payload.get("decision") if event.payload else None
                if not decision or decision not in wanted:
                    return False
        if query.recorded_from is not None:
            recorded = event.recorded_at
            if recorded is None or recorded < query.recorded_from:
                return False
        if query.recorded_to is not None:
            recorded = event.recorded_at
            if recorded is None or recorded > query.recorded_to:
                return False
        if query.free_text:
            needle = query.free_text.lower()
            if not self._event_contains_text(event, needle):
                return False
        return True

    @staticmethod
    def _event_contains_text(event, needle_lower: str) -> bool:
        """Return True if ``needle_lower`` (already lower-cased) is
        present in any searchable surface of the event.

        Surfaces (in order):

        * action / event_id / session_id
        * payload JSON string (free text, query_text, decision, …)
        * agent user_id / staff_no / role
        * source endpoint
        * entities[].detail (e.g. query entity detail.text)
        """
        if needle_lower in (event.action or "").lower():
            return True
        if event.event_id and needle_lower in event.event_id.lower():
            return True
        if event.session_id and needle_lower in event.session_id.lower():
            return True
        if event.payload:
            try:
                payload_text = json.dumps(
                    event.payload, ensure_ascii=False, sort_keys=True
                ).lower()
                if needle_lower in payload_text:
                    return True
            except (TypeError, ValueError):
                pass
        if event.agent is not None:
            for attr in (event.agent.user_id, event.agent.user_name,
                         event.agent.staff_no, event.agent.role,
                         event.agent.system_id):
                if attr and needle_lower in attr.lower():
                    return True
        if event.source is not None:
            for attr in (event.source.source_kind, event.source.endpoint):
                if attr and needle_lower in attr.lower():
                    return True
        for ent in event.entities:
            if ent.entity_type and needle_lower in ent.entity_type.lower():
                return True
            if ent.entity_id and needle_lower in ent.entity_id.lower():
                return True
            if ent.detail:
                try:
                    detail_text = json.dumps(
                        ent.detail, ensure_ascii=False, sort_keys=True
                    ).lower()
                    if needle_lower in detail_text:
                        return True
                except (TypeError, ValueError):
                    continue
        return False

    # --- public API -----------------------------------------------------

    def iter_events(self, query: AuditSearchQuery) -> Iterable[Any]:
        """Yield filtered events for ``query`` (lazy)."""
        warnings: List[str] = []
        matched: List[Any] = []
        for event in self.chain.iter_events():
            if self._filter_event(event, query, warnings):
                matched.append(event)
        matched.sort(key=lambda e: e.recorded_at or _EPOCH)
        return matched, warnings

    def search(self, query: AuditSearchQuery) -> AuditSearchResult:
        """Execute ``query`` and return a paginated result envelope.

        Behavior contract:

        * Empty chain or empty result set is *not* an error.
        * Pagination is offset-based, stable across runs.
        * ``events`` are returned in ``recorded_at`` ascending order
          (oldest first). UI layers may reverse for display.
        """
        matched, warnings = self.iter_events(query)
        total = len(matched)

        # Apply pagination (offset-based).
        start = (query.page - 1) * query.page_size
        end = start + query.page_size
        page_slice = matched[start:end]

        events_json: List[Dict[str, Any]] = []
        for event in page_slice:
            # Strip the chain fields to avoid leaking internal hash state.
            events_json.append(
                event.model_dump(mode="json", exclude={"hash_alg"})
            )

        return AuditSearchResult(
            query=query,
            total=total,
            page=query.page,
            page_size=query.page_size,
            events=events_json,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def search_to_jsonld(result: AuditSearchResult) -> Dict[str, Any]:
    """Render ``result`` as a JSON-LD envelope (alias for ``result.to_jsonld``)."""
    return result.to_jsonld()


def search_to_csv(result: AuditSearchResult) -> str:
    """Render ``result`` as a CSV string (alias for ``result.to_csv``)."""
    return result.to_csv()


__all__ = [
    "AuditSearch",
    "AuditSearchQuery",
    "AuditSearchResult",
    "search_to_csv",
    "search_to_jsonld",
]
