"""FHIR-style AuditEvent Pydantic models for the MedReport Context Correlator.

The audit subsystem (M4) writes one AuditEvent per meaningful action:

* ``subtype == "query"``       — clinician / system query entered.
* ``subtype == "prompt"``      — rendered prompt sent to the LLM.
* ``subtype == "llm_output"``  — LLM response (raw + parsed).
* ``subtype == "diff"``        — DiffPoint list produced by rule channel.
* ``subtype == "override"``    — clinician overrides / dismisses / accepts.
* ``subtype == "ingest"``      — batch ingest event (filled by ingest audit hook).
* ``subtype == "evidence"``    — evidence package exported for flight check.

The shape is intentionally **FHIR-flavored** (agent / source / entity /
outcome / policy / purposeOfUse) so that a downstream FHIR server can
import the JSON-LD evidence package without remapping. It is **not** a
strict FHIR AuditEvent (we don't pull in fhir.resources at runtime for
the hot path); it borrows the field names and cardinality so a reviewer
who knows FHIR feels at home.

Tamper-evidence
---------------

Every :class:`AuditEvent` is appended to a SM3 hash chain via
:mod:`mcc.audit.sm3_chain`. The chain stores ``prev_hash`` and the SM3
of ``prev_hash + canonical_json(event.payload)`` as ``curr_hash``; if
any historical event is mutated, the chain verification (T11 test_audit_chain)
fails. This is the flight-check friendly equivalent of a
``blockchain-lite`` ledger.

Watermark & disclaimer
----------------------

``disclaimer_injected`` is set on every event whose payload contains an
LLM-generated field. The audit middleware (:mod:`mcc.audit.disclaimer`)
writes this flag so the AST coverage tests in T31 can assert the flag is
never silently bypassed.

Override events
---------------

``subtype='override'`` carries the clinician's adoption / amendment /
rejection of an AI-produced DiffPoint. The :func:`make_override_event`
helper enforces that ``free_text`` is non-empty (clinical rationale is
required at the schema level, not just by convention) and stores the
PKI dual-sign stub fields so they show up in flight-check exports.

Note on versioning
------------------

Model / prompt / schema version fields are populated by the LLM client
(:mod:`mcc.llm.client`) from :mod:`mcc.config.model_registry`. T33 adds
explicit assertions that these fields are always non-null on
``subtype="llm_output"``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# Enumerations (FHIR-style codes)
# ---------------------------------------------------------------------------


class AuditSubtype(str, Enum):
    """Top-level AuditEvent categorization."""

    QUERY = "query"
    PROMPT = "prompt"
    LLM_OUTPUT = "llm_output"
    DIFF = "diff"
    OVERRIDE = "override"
    INGEST = "ingest"
    EVIDENCE = "evidence"
    SEARCH = "search"
    BUNDLE = "bundle"


class OverrideDecision(str, Enum):
    """Clinician decisions recorded on ``subtype='override'`` events.

    * ``accept`` — adopt the diff point as written.
    * ``amend``  — adopt with additional context / correction.
    * ``reject`` — dismiss the diff point (high-sensitivity;
      typically requires PKI dual-sign stub).
    """

    ACCEPT = "accept"
    AMEND = "amend"
    REJECT = "reject"


class AuditOutcome(str, Enum):
    """FHIR AuditEvent.outcome — 0 success / 4 minor / 8 serious / 12 failure."""

    SUCCESS = "success"      # 0
    MINOR_FAILURE = "minor"  # 4
    SERIOUS_FAILURE = "serious"  # 8
    CRITICAL_FAILURE = "critical"  # 12


class PurposeOfUse(str, Enum):
    """FHIR AuditEvent.purposeOfUse — common values for hospital review."""

    TREATMENT = "treatment"
    PAYMENT = "payment"
    HEALTHCARE_OPERATIONS = "healthcare-operations"
    RESEARCH = "research"
    QUALITY_ASSURANCE = "quality-assurance"
    FLIGHT_CHECK = "flight-check"


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class AuditAgent(BaseModel):
    """Who/what triggered the action."""

    model_config = ConfigDict(extra="forbid")

    user_id: Optional[str] = Field(default=None, description="Clinician user id.")
    user_name: Optional[str] = Field(default=None, description="Human-readable clinician name.")
    staff_no: Optional[str] = Field(default=None, description="Hospital staff number.")
    role: Optional[str] = Field(default=None, description="Role (e.g. '医师', '信息科').")
    system_id: str = Field(default="mcc", description="Logical system / agent id.")
    client_ip: Optional[str] = Field(default=None, description="Source IP if HTTP.")


class AuditPatient(BaseModel):
    """Subject patient reference."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(..., min_length=1, description="MPI / local patient id.")
    encounter_id: Optional[str] = Field(default=None, description="Encounter id if known.")


class AuditSource(BaseModel):
    """Originating subsystem (LIS, PACS, ESB, ...)."""

    model_config = ConfigDict(extra="forbid")

    source_kind: str = Field(..., description="LIS_HL7 / PACS_PDF / FHIR_DIAGNOSTIC_REPORT / ...")
    endpoint: Optional[str] = Field(default=None, description="URL or HL7 MLLP address.")


class AuditEntity(BaseModel):
    """A thing referenced by the event (a report, a DiffPoint, a chunk)."""

    model_config = ConfigDict(extra="forbid")

    entity_type: str = Field(..., description="report / diff_point / chunk / accession / session / batch.")
    entity_id: str = Field(..., description="Stable id of the entity.")
    detail: Optional[Dict[str, Any]] = Field(default=None, description="Extra structured detail.")


class AuditPolicy(BaseModel):
    """Policy in force at the time of the event (model + prompt + schema)."""

    model_config = ConfigDict(extra="forbid")

    model_name: Optional[str] = Field(default=None, description="Active model name.")
    model_version: Optional[str] = Field(default=None, description="Model version string.")
    prompt_template_version: Optional[str] = Field(default=None, description="Prompt template version.")
    output_schema_version: Optional[str] = Field(default=None, description="Output schema version.")
    quantization: Optional[str] = Field(default=None, description="AWQ / GPTQ / FP16 / None.")
    endpoint: Optional[str] = Field(default=None, description="LLM endpoint URL.")
    expected_token_usage: Optional[int] = Field(default=None, ge=0)


class AuditEvent(BaseModel):
    """A single tamper-evident audit event.

    The ``payload`` field is opaque / JSON-shaped; it carries everything
    downstream readers need to interpret the event without re-reading
    the source code. ``prev_hash`` and ``curr_hash`` are populated by
    :class:`mcc.audit.sm3_chain.AuditChain` and should not be set by
    callers.
    """

    model_config = ConfigDict(extra="forbid")

    # Identity
    event_id: str = Field(..., min_length=1, description="UUID / ULID for the event.")
    session_id: Optional[str] = Field(default=None, description="Clinical session id.")
    batch_id: Optional[str] = Field(default=None, description="Batch ingest id (subtype='ingest').")

    # Classification
    subtype: AuditSubtype = Field(..., description="Event subtype code.")
    action: str = Field(..., min_length=1, description="Free-form action label.")
    outcome: AuditOutcome = Field(default=AuditOutcome.SUCCESS)
    purpose_of_use: PurposeOfUse = Field(default=PurposeOfUse.HEALTHCARE_OPERATIONS)

    # Timestamp
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))

    # FHIR-shaped references
    agent: AuditAgent = Field(default_factory=AuditAgent)
    patient: Optional[AuditPatient] = Field(default=None)
    source: Optional[AuditSource] = Field(default=None)
    entities: List[AuditEntity] = Field(default_factory=list)
    policy: Optional[AuditPolicy] = Field(default=None)

    # Free-form payload (opaque JSON object)
    payload: Dict[str, Any] = Field(default_factory=dict)

    # Hash chain fields (populated by AuditChain.append)
    prev_hash: Optional[str] = Field(
        default=None, description="SM3 hex of the previous event's curr_hash.",
    )
    curr_hash: Optional[str] = Field(
        default=None, description="SM3 hex of (prev_hash + canonical_payload).",
    )
    hash_alg: str = Field(default="SM3", description="Hash algorithm used.")

    # Disclaimer / watermark (populated by disclaimer middleware)
    disclaimer_injected: bool = Field(
        default=False,
        description="True when payload contains LLM output that was disclaimer-tagged.",
    )
    watermark: Optional[str] = Field(
        default=None, description="Stable watermark (e.g. 'ai_summary=true').",
    )

    @model_validator(mode="after")
    def _validate_references(self) -> "AuditEvent":
        # Patients are required for clinical events; ingest may be batch-level.
        needs_patient = self.subtype in {
            AuditSubtype.QUERY,
            AuditSubtype.PROMPT,
            AuditSubtype.LLM_OUTPUT,
            AuditSubtype.DIFF,
            AuditSubtype.OVERRIDE,
            AuditSubtype.SEARCH,
            AuditSubtype.BUNDLE,
        }
        if needs_patient and self.patient is None:
            raise ValueError(
                f"patient is required for subtype={self.subtype.value!r}"
            )
        return self

    # ---- serialization helpers -----------------------------------------

    def canonical_payload(self) -> str:
        """Return the canonical JSON used for SM3 hashing.

        Excludes the hash-chain fields themselves (prev_hash / curr_hash)
        so that re-hashing a mutated chain still produces a deterministic
        result. The rest of the model is serialized with sorted keys.
        """
        body = self.model_dump(mode="json", exclude={"prev_hash", "curr_hash", "hash_alg"})
        return json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def to_json(self) -> str:
        return self.model_dump_json()


# ---------------------------------------------------------------------------
# Convenience constructors
# ---------------------------------------------------------------------------


def make_query_event(
    *,
    event_id: str,
    patient_id: str,
    query_text: str,
    user_id: Optional[str] = None,
    staff_no: Optional[str] = None,
    session_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> AuditEvent:
    """Construct a query event from a clinical query."""
    return AuditEvent(
        event_id=event_id,
        session_id=session_id,
        subtype=AuditSubtype.QUERY,
        action="clinician.query",
        patient=AuditPatient(patient_id=patient_id),
        agent=AuditAgent(user_id=user_id, staff_no=staff_no, role="clinician"),
        entities=[
            AuditEntity(entity_type="query", entity_id=event_id, detail={"text": query_text}),
        ],
        payload={"query_text": query_text, **(extra or {})},
    )


def make_ingest_event(
    *,
    event_id: str,
    batch_id: str,
    patient_id: Optional[str] = None,
    agent: Optional[AuditAgent] = None,
    source: Optional[AuditSource] = None,
    report_count: int = 0,
    unparsed_count: int = 0,
    warning_count: int = 0,
    observed_at_min: Optional[str] = None,
    observed_at_max: Optional[str] = None,
    source_kind_histogram: Optional[Dict[str, int]] = None,
    session_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    outcome: AuditOutcome = AuditOutcome.SUCCESS,
) -> AuditEvent:
    """Construct an :class:`AuditSubtype.INGEST` event from a single batch run.

    Patient is optional because a batch may span multiple patients;
    callers should pass ``agent`` (e.g. ``AuditAgent(system_id='esb.listener')``).
    ``observed_at_min`` / ``observed_at_max`` are ISO-8601 strings for the
    clinical time range covered by the batch (used by flight-check search).
    """
    payload: Dict[str, Any] = {
        "batch_id": batch_id,
        "report_count": int(report_count),
        "unparsed_count": int(unparsed_count),
        "warning_count": int(warning_count),
    }
    if observed_at_min:
        payload["observed_at_min"] = observed_at_min
    if observed_at_max:
        payload["observed_at_max"] = observed_at_max
    if source_kind_histogram:
        payload["source_kind_histogram"] = dict(source_kind_histogram)
    if extra:
        payload.update(extra)

    entities: List[AuditEntity] = [
        AuditEntity(entity_type="batch", entity_id=batch_id),
    ]

    # If a patient scope was provided, attach it to satisfy model validation
    # (INGEST subtype is excluded from the patient-required check, so this
    # is purely for downstream reader convenience).
    patient_obj: Optional[AuditPatient] = None
    if patient_id:
        patient_obj = AuditPatient(patient_id=patient_id)

    return AuditEvent(
        event_id=event_id,
        session_id=session_id,
        batch_id=batch_id,
        subtype=AuditSubtype.INGEST,
        action="ingest.batch",
        patient=patient_obj,
        agent=agent or AuditAgent(system_id="mcc.ingest.audit_hook"),
        source=source,
        entities=entities,
        payload=payload,
        outcome=outcome,
    )


def make_llm_output_event(
    *,
    event_id: str,
    patient_id: str,
    summary_text: str,
    referenced_chunk_ids: List[str],
    prompt_template_version: str,
    output_schema_version: str,
    model_name: str,
    model_version: Optional[str] = None,
    endpoint: Optional[str] = None,
    quantization: Optional[str] = None,
    expected_token_usage: Optional[int] = None,
    latency_ms: int = 0,
    degraded: bool = False,
    session_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> AuditEvent:
    """Construct an llm_output event with disclaimer + watermark populated.

    T33 added ``model_version`` / ``quantization`` / ``expected_token_usage``
    to the constructor so the full model-policy triple (model_name +
    model_version + prompt_template_version + output_schema_version) lands
    on every LLM-driven AuditEvent. This is the flight-check payload the
    reviewer needs to answer "which exact model + prompt + schema produced
    this answer?" — see :mod:`mcc.config.model_registry`.
    """
    payload: Dict[str, Any] = {
        "summary_text": summary_text,
        "referenced_chunk_ids": list(referenced_chunk_ids),
        "latency_ms": int(latency_ms),
        "degraded": bool(degraded),
        **(extra or {}),
    }
    return AuditEvent(
        event_id=event_id,
        session_id=session_id,
        subtype=AuditSubtype.LLM_OUTPUT,
        action="llm.summary",
        patient=AuditPatient(patient_id=patient_id),
        policy=AuditPolicy(
            model_name=model_name,
            model_version=model_version,
            prompt_template_version=prompt_template_version,
            output_schema_version=output_schema_version,
            quantization=quantization,
            endpoint=endpoint,
            expected_token_usage=expected_token_usage,
        ),
        entities=[
            AuditEntity(
                entity_type="chunk",
                entity_id=cid,
                detail=None,
            )
            for cid in referenced_chunk_ids
        ],
        payload=payload,
        disclaimer_injected=True,
        watermark="ai_summary=true",
        outcome=AuditOutcome.MINOR_FAILURE if degraded else AuditOutcome.SUCCESS,
    )


def make_override_event(
    *,
    event_id: str,
    patient_id: str,
    decision: "OverrideDecision | str",
    diff_point_id: Optional[str] = None,
    free_text: Optional[str] = None,
    username: Optional[str] = None,
    staff_no: Optional[str] = None,
    role: Optional[str] = None,
    dual_sign_required: bool = False,
    dual_sign_stub: Optional[Dict[str, Any]] = None,
    session_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> AuditEvent:
    """Construct an :class:`AuditSubtype.OVERRIDE` event from a clinician's
    adoption / amendment / rejection of an AI-generated DiffPoint.

    Parameters
    ----------
    decision:
        One of ``"accept"`` / ``"amend"`` / ``"reject"`` (or
        :class:`OverrideDecision`). ``"reject"`` on a high-sensitivity
        DiffPoint typically triggers the PKI dual-sign stub (see T30).
    diff_point_id:
        Stable id of the DiffPoint the override is acting on (usually
        ``f"{item_name}|{curr_value}"``). May be ``None`` when the override
        applies to the whole summary / session.
    free_text:
        The clinician's mandatory free-text rationale. We refuse to write
        an override event without it (the API enforces this and the
        ``evidence_export`` cross-checks it during flight-check).
    username / staff_no / role:
        Identity fields. ``staff_no`` ("工号") is the strongest cross-check
        against the hospital HR roster; the field is **not** mandatory at
        the schema level so external collaborators / non-staff reviewers
        can still record a decision.
    dual_sign_required / dual_sign_stub:
        PKI dual-sign fields. Real PKI integration is out of scope for
        T30; :mod:`mcc.api.auth` returns a deterministic stub describing
        what would have been signed. The stub lands in ``payload`` so it
        shows up in flight-check exports, while ``dual_sign_required`` is
        mirrored at the top level for fast filtering.
    extra:
        Free-form extras stashed in ``payload`` (e.g. ``{"llm_called":
        True, "selected_chunks": [...]}``).
    """
    if isinstance(decision, OverrideDecision):
        decision_value = decision.value
    else:
        # Validate the raw string against the enum so malformed callers
        # get a clear 422 instead of a chain entry with garbage.
        decision_value = OverrideDecision(decision).value

    if not free_text or not free_text.strip():
        raise ValueError("free_text is required for override events (clinical rationale)")

    agent = AuditAgent(
        user_id=username,
        user_name=username,
        staff_no=staff_no,
        role=role or "clinician",
    )

    payload: Dict[str, Any] = {
        "decision": decision_value,
        "diff_point_id": diff_point_id,
        "free_text": free_text.strip(),
        "free_text_len": len(free_text.strip()),
        "username": username,
        "staff_no": staff_no,
        "dual_sign_required": bool(dual_sign_required),
        **(extra or {}),
    }
    if dual_sign_stub:
        payload["dual_sign_stub"] = dict(dual_sign_stub)

    entities: List[AuditEntity] = []
    if diff_point_id:
        entities.append(
            AuditEntity(
                entity_type="diff_point",
                entity_id=diff_point_id,
                detail={"decision": decision_value},
            )
        )

    # Reject on a high-sensitivity diff point is tagged as a serious outcome
    # so 飞检 reviewers can filter on ``outcome=serious`` to find it.
    if decision_value == OverrideDecision.REJECT.value:
        outcome = AuditOutcome.SERIOUS_FAILURE if dual_sign_required else AuditOutcome.MINOR_FAILURE
    else:
        outcome = AuditOutcome.SUCCESS

    return AuditEvent(
        event_id=event_id,
        session_id=session_id,
        subtype=AuditSubtype.OVERRIDE,
        action=f"clinician.override.{decision_value}",
        patient=AuditPatient(patient_id=patient_id),
        agent=agent,
        entities=entities,
        payload=payload,
        outcome=outcome,
        purpose_of_use=PurposeOfUse.QUALITY_ASSURANCE,
    )


__all__ = [
    "AuditAgent",
    "AuditEntity",
    "AuditEvent",
    "AuditOutcome",
    "AuditPatient",
    "AuditPolicy",
    "AuditSource",
    "AuditSubtype",
    "OverrideDecision",
    "PurposeOfUse",
    "make_ingest_event",
    "make_llm_output_event",
    "make_override_event",
    "make_query_event",
]
