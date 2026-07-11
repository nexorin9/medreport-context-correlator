"""Audit-event search by model / prompt / schema version (T33).

Provides two helpers that power the ``/audit/model-diff`` API route and the
``mcc model-history`` CLI:

* :func:`find_events_by_version` — find every LLM-driven AuditEvent whose
  :class:`AuditPolicy` matches the given version triple.
* :func:`diff_sessions_by_version` — diff two clinical sessions by their
  LLM-event version triples and emit a structured report.

These functions read the SM3-hashed :class:`AuditChain` (single source of
truth) and never mutate it, so the diff output is byte-identical to what
the chain verifier would sign.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .audit_event import AuditEvent, AuditSubtype
from .sm3_chain import AuditChain


@dataclass
class VersionQuery:
    """Version-triple filter for ``find_events_by_version``.

    All fields are optional; ``None`` means "any value". The match is
    exact (no substring / regex) on purpose — flight-check reviewers
    want to answer "did we ever run prompt-template v1.0.0?" with a
    crisp yes/no, not a fuzzy ranking.
    """

    model_name: Optional[str] = None
    model_version: Optional[str] = None
    prompt_template_version: Optional[str] = None
    output_schema_version: Optional[str] = None
    patient_id: Optional[str] = None
    session_id: Optional[str] = None
    subtypes: Optional[Sequence[str]] = None
    page: int = 1
    page_size: int = 100

    def __post_init__(self) -> None:
        if self.page < 1:
            self.page = 1
        if self.page_size < 1:
            self.page_size = 1
        if self.page_size > 1000:
            self.page_size = 1000


@dataclass
class VersionSearchResult:
    """Envelope returned by :func:`find_events_by_version`."""

    query: VersionQuery
    total: int
    page: int
    page_size: int
    events: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        if self.page_size <= 0:
            return 0
        return (self.total + self.page_size - 1) // self.page_size

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": {
                "model_name": self.query.model_name,
                "model_version": self.query.model_version,
                "prompt_template_version": self.query.prompt_template_version,
                "output_schema_version": self.query.output_schema_version,
                "patient_id": self.query.patient_id,
                "session_id": self.query.session_id,
                "subtypes": list(self.query.subtypes or []),
            },
            "page": self.page,
            "page_size": self.page_size,
            "total": self.total,
            "page_count": self.page_count,
            "count": len(self.events),
            "events": list(self.events),
            "warnings": list(self.warnings),
            "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
            "watermark": "ai_summary=true",
        }


def _event_matches_version(event: AuditEvent, q: VersionQuery) -> bool:
    """Return True if ``event`` matches the version triple in ``q``."""
    if q.subtypes:
        wanted = set(q.subtypes)
        if event.subtype.value not in wanted:
            return False
    if q.patient_id is not None:
        if event.patient is None or event.patient.patient_id != q.patient_id:
            return False
    if q.session_id is not None and event.session_id != q.session_id:
        return False
    if q.model_name is None and q.model_version is None \
            and q.prompt_template_version is None \
            and q.output_schema_version is None:
        # No version filter — caller is just narrowing by patient / session.
        return True
    policy = event.policy
    if policy is None:
        return False
    if q.model_name is not None and policy.model_name != q.model_name:
        return False
    if q.model_version is not None and policy.model_version != q.model_version:
        return False
    if q.prompt_template_version is not None \
            and policy.prompt_template_version != q.prompt_template_version:
        return False
    if q.output_schema_version is not None \
            and policy.output_schema_version != q.output_schema_version:
        return False
    return True


def find_events_by_version(
    chain: AuditChain, q: VersionQuery,
) -> VersionSearchResult:
    """Return every AuditEvent whose ``policy`` matches ``q``.

    The result is paginated (``page`` / ``page_size``) and ordered by
    ``recorded_at`` ascending. The function never raises on empty
    input; an empty chain returns ``total=0`` and ``events=[]``.
    """
    matched: List[AuditEvent] = []
    warnings: List[str] = []
    for event in chain.iter_events():
        if _event_matches_version(event, q):
            matched.append(event)

    matched.sort(key=lambda e: e.recorded_at or _EPOCH)
    total = len(matched)

    start = (q.page - 1) * q.page_size
    end = start + q.page_size
    page_slice = matched[start:end]

    events_json: List[Dict[str, Any]] = []
    for event in page_slice:
        events_json.append(
            event.model_dump(mode="json", exclude={"hash_alg"})
        )

    return VersionSearchResult(
        query=q,
        total=total,
        page=q.page,
        page_size=q.page_size,
        events=events_json,
        warnings=warnings,
    )


def diff_sessions_by_version(
    chain: AuditChain,
    *,
    left_session: str,
    right_session: str,
) -> Dict[str, Any]:
    """Compare two sessions' LLM-event version triples.

    Returns a structured JSON-serializable dict with three sections:

    * ``policy`` — ``left`` / ``right`` summaries of model name + version
      triple on the LLM events of each session.
    * ``chunk_ids`` — set-difference over referenced chunk IDs.
    * ``llm_outputs`` — side-by-side ``summary_text`` previews (truncated).

    The function never raises; an unknown session produces empty summaries
    and a warning so the API layer can surface it cleanly.
    """
    left_events = [e for e in chain.iter_events() if e.session_id == left_session]
    right_events = [e for e in chain.iter_events() if e.session_id == right_session]
    warnings: List[str] = []
    if not left_events:
        warnings.append(f"left session {left_session!r} not found in audit chain")
    if not right_events:
        warnings.append(f"right session {right_session!r} not found in audit chain")

    left_llm = [e for e in left_events if e.subtype == AuditSubtype.LLM_OUTPUT]
    right_llm = [e for e in right_events if e.subtype == AuditSubtype.LLM_OUTPUT]

    def _policy_summary(events: List[AuditEvent]) -> Dict[str, Any]:
        if not events:
            return {"count": 0}
        first, last = events[0], events[-1]
        fpol = first.policy
        lpol = last.policy
        return {
            "count": len(events),
            "first_event_id": first.event_id,
            "last_event_id": last.event_id,
            "model_name": getattr(fpol, "model_name", None) if fpol else None,
            "model_version": getattr(fpol, "model_version", None) if fpol else None,
            "prompt_template_version": getattr(fpol, "prompt_template_version", None) if fpol else None,
            "output_schema_version": getattr(fpol, "output_schema_version", None) if fpol else None,
            "quantization": getattr(fpol, "quantization", None) if fpol else None,
            "endpoint": getattr(fpol, "endpoint", None) if fpol else None,
            "first_to_last_prompt_changed": (
                getattr(lpol, "prompt_template_version", None) if lpol else None
            ) != (getattr(fpol, "prompt_template_version", None) if fpol else None),
            "first_to_last_model_changed": (
                getattr(lpol, "model_name", None) if lpol else None
            ) != (getattr(fpol, "model_name", None) if fpol else None),
        }

    def _payload_digest(events: List[AuditEvent]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for e in events:
            payload = e.payload or {}
            summary = str(payload.get("summary_text", ""))[:200]
            out.append({
                "event_id": e.event_id,
                "recorded_at": e.recorded_at.isoformat() if e.recorded_at else None,
                "referenced_chunk_ids": list(payload.get("referenced_chunk_ids", [])),
                "summary_text_preview": summary,
                "degraded": bool(payload.get("degraded", False)),
            })
        return out

    def _chunk_id_set(events: List[AuditEvent]) -> List[str]:
        seen: List[str] = []
        for e in events:
            for cid in (e.payload or {}).get("referenced_chunk_ids", []) or []:
                if cid not in seen:
                    seen.append(cid)
        return seen

    left_chunks = _chunk_id_set(left_llm)
    right_chunks = _chunk_id_set(right_llm)

    return {
        "left_session": left_session,
        "right_session": right_session,
        "policy": {
            "left": _policy_summary(left_llm),
            "right": _policy_summary(right_llm),
        },
        "chunk_ids": {
            "left_only": sorted(set(left_chunks) - set(right_chunks)),
            "right_only": sorted(set(right_chunks) - set(left_chunks)),
            "both": sorted(set(left_chunks) & set(right_chunks)),
        },
        "llm_outputs": {
            "left": _payload_digest(left_llm),
            "right": _payload_digest(right_llm),
        },
        "warnings": warnings,
        "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
        "watermark": "ai_summary=true",
    }


_EPOCH = __import__("datetime").datetime(1970, 1, 1, tzinfo=__import__("datetime").timezone.utc)


__all__ = [
    "VersionQuery",
    "VersionSearchResult",
    "diff_sessions_by_version",
    "find_events_by_version",
]