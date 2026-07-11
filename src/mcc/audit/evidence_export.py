"""Flight-check evidence package exporter.

A hospital 飞检 / internal audit wants to be able to ask: "for patient
``P-001`` on session ``sess-42`` show me every audit event, every
DiffPoint produced, every LLM output, and prove the chain has not
been tampered with." This module bundles exactly that into a single
ZIP archive suitable for archival or off-line review.

Package contents
----------------

A typical evidence ZIP contains:

* ``manifest.json``               — high-level summary of the package.
* ``audit_chain.jsonl``           — every event for the session,
                                   re-verified through SM3.
* ``audit_chain.meta.json``       — head pointer / length.
* ``chain_verification.json``     — result of :meth:`AuditChain.verify`.
* ``diff_points.json``            — DiffPoints emitted by the rule
                                   channel (if available).
* ``llm_outputs.json``            — every ``subtype="llm_output"``
                                   event payload.
* ``model_registry.json``         — the active model / prompt /
                                   schema versions.
* ``readme.txt``                  — plain-text explanation for the
                                   reviewer.

All components are optional; missing files are noted in ``manifest.json``
under ``warnings`` so the package is still valid. The CLI exposes the
same exporter with sane defaults so a clinician can run it without
knowing the internal layout.
"""

from __future__ import annotations

import json
import logging
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .audit_event import AuditEvent, AuditSubtype
from .disclaimer import DISCLAIMER_TEXT, WATERMARK_VALUE
from .sm3_chain import AuditChain, ChainVerificationResult
from ..diff.citation_graph import CitationGraph, build_citation_graph

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class EvidencePackage:
    """In-memory representation of a flight-check evidence bundle.

    The exporter serializes this struct into a deterministic ZIP layout
    so a downstream tool can rely on the file names without parsing
    ``manifest.json``.
    """

    patient_id: str
    session_id: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))

    audit_events: List[AuditEvent] = field(default_factory=list)
    diff_points: List[Dict[str, Any]] = field(default_factory=list)
    llm_outputs: List[Dict[str, Any]] = field(default_factory=list)
    override_events: List[Dict[str, Any]] = field(default_factory=list)
    model_registry: Optional[Dict[str, Any]] = None

    chain_verification: Optional[ChainVerificationResult] = None
    warnings: List[str] = field(default_factory=list)

    # Citation graph (T22) — optional. ``None`` when no graph is supplied
    # (e.g. callsites that only audit). When present, it's serialised as
    # ``citation_graph.json`` (JSON-LD shape) inside the ZIP.
    citation_graph: Optional[CitationGraph] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "patient_id": self.patient_id,
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "audit_event_count": len(self.audit_events),
            "diff_point_count": len(self.diff_points),
            "llm_output_count": len(self.llm_outputs),
            "override_event_count": len(self.override_events),
            "chain_verification": (
                self.chain_verification.to_dict() if self.chain_verification else None
            ),
            "warnings": list(self.warnings),
            "disclaimer": DISCLAIMER_TEXT,
            "watermark": WATERMARK_VALUE,
        }
        if self.citation_graph is not None:
            out["citation_graph"] = {
                "node_count": self.citation_graph.node_count,
                "edge_count": self.citation_graph.edge_count,
                "node_kind_counts": self.citation_graph._node_kind_counts(),  # noqa: SLF001 - intentional
            }
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def filter_events_for_session(
    events: Iterable[AuditEvent],
    *,
    patient_id: str,
    session_id: Optional[str] = None,
) -> List[AuditEvent]:
    """Return events that belong to a patient (and optionally a session)."""
    out: List[AuditEvent] = []
    for e in events:
        if e.patient is None or e.patient.patient_id != patient_id:
            continue
        if session_id is not None and e.session_id != session_id:
            continue
        out.append(e)
    return out


def collect_llm_outputs(events: Iterable[AuditEvent]) -> List[Dict[str, Any]]:
    """Return the payloads of all ``subtype='llm_output'`` events."""
    return [e.payload for e in events if e.subtype == AuditSubtype.LLM_OUTPUT]


def collect_override_events(events: Iterable[AuditEvent]) -> List[Dict[str, Any]]:
    """Return full serialised bodies of every ``subtype='override'`` event.

    The output mirrors :func:`collect_llm_outputs` so the evidence
    package can dump both LLM summaries and clinician overrides as
    single files (``llm_outputs.json`` / ``overrides.json``) for the
    flight-check reviewer. The payload is the canonical ``dict`` form
    of the original :class:`AuditEvent` minus the hash-chain fields.
    """
    out: List[Dict[str, Any]] = []
    for event in events:
        if event.subtype != AuditSubtype.OVERRIDE:
            continue
        body = event.model_dump(mode="json", exclude={"prev_hash", "curr_hash", "hash_alg"})
        out.append(body)
    return out


def build_readme(package: EvidencePackage) -> str:
    """Build the plain-text reviewer README."""
    lines = [
        "MedReport Context Correlator — Flight-Check Evidence Package",
        "=" * 64,
        "",
        f"Patient ID : {package.patient_id}",
        f"Session ID : {package.session_id or '(all sessions)'}",
        f"Created at : {package.created_at.isoformat()}",
        "",
        f"Audit events   : {len(package.audit_events)}",
        f"Diff points    : {len(package.diff_points)}",
        f"LLM outputs    : {len(package.llm_outputs)}",
        f"Overrides      : {len(package.override_events)}",
    ]
    if package.citation_graph is not None:
        lines.append(f"Citation graph : {package.citation_graph.node_count} nodes / {package.citation_graph.edge_count} edges")
    lines.append("")
    lines.append("Verification:")
    if package.chain_verification is None:
        lines.append("  (verification not run — chain may be partial)")
    else:
        cv = package.chain_verification
        lines.append(f"  ok           = {cv.ok}")
        lines.append(f"  length       = {cv.length}")
        lines.append(f"  head_hash    = {cv.head_hash or '(none)'}")
        if cv.bad_index is not None:
            lines.append(f"  bad_index    = {cv.bad_index}")
            lines.append(f"  bad_reason   = {cv.bad_reason}")
    if package.warnings:
        lines.append("")
        lines.append("Warnings:")
        for w in package.warnings:
            lines.append(f"  - {w}")
    lines.extend([
        "",
        "Disclaimer:",
        f"  {DISCLAIMER_TEXT}",
        f"  watermark = {WATERMARK_VALUE}",
        "",
        "Files in this archive:",
        "  manifest.json              — high-level summary",
        "  audit_chain.jsonl          — append-only event log (SM3-hashed)",
        "  audit_chain.meta.json      — head pointer + length",
        "  chain_verification.json    — verify() result",
        "  diff_points.json           — DiffPoints produced by rule channel",
        "  llm_outputs.json           — LLM payloads only",
        "  overrides.json             — clinician overrides (accept / amend / reject) + PKI dual-sign stub",
        "  model_registry.json        — active model + prompt + schema versions",
        "  citation_graph.json        — DiffPoint↔Report↔Chunk citation graph (JSON-LD shape)",
        "  readme.txt                 — this file",
        "",
    ])
    return "\n".join(lines)


def build_manifest(package: EvidencePackage) -> Dict[str, Any]:
    """Build the JSON manifest summarizing the package."""
    return package.to_dict()


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------


class EvidenceExporter:
    """Build an :class:`EvidencePackage` and write it to a ZIP file."""

    def __init__(self, chain: Optional[AuditChain] = None) -> None:
        self.chain = chain or AuditChain()

    def build_package(
        self,
        *,
        patient_id: str,
        session_id: Optional[str] = None,
        diff_points: Optional[Sequence[Mapping[str, Any]]] = None,
        model_registry: Optional[Mapping[str, Any]] = None,
        chain_subset: Optional[Iterable[AuditEvent]] = None,
        citation_graph: Optional[CitationGraph] = None,
        reports: Optional[Sequence[Any]] = None,
    ) -> EvidencePackage:
        """Construct an :class:`EvidencePackage` for ``patient_id``.

        Parameters
        ----------
        citation_graph:
            Pre-built :class:`~mcc.diff.citation_graph.CitationGraph`.
            When supplied, it is serialised as ``citation_graph.json``
            inside the ZIP (JSON-LD shape).
        reports:
            Optional list of Report-shaped objects used to (re)build the
            citation graph on the fly when ``citation_graph`` is not
            supplied but ``diff_points`` is. The graph is then constructed
            with :func:`build_citation_graph`.
        """
        if chain_subset is not None:
            events = list(chain_subset)
        else:
            events = filter_events_for_session(
                self.chain.iter_events(),
                patient_id=patient_id,
                session_id=session_id,
            )
        # If we pulled events from the chain, run a verify on the
        # entire chain and surface the result in the package.
        verify_result = self.chain.verify() if events else None

        warnings: List[str] = []
        if not events:
            warnings.append(
                f"no audit events found for patient_id={patient_id!r}"
                + (f" session_id={session_id!r}" if session_id else "")
            )
        if verify_result is not None and not verify_result.ok:
            warnings.append(
                f"audit chain verification FAILED at index {verify_result.bad_index}: "
                f"{verify_result.bad_reason}"
            )

        # Citation graph resolution: explicit > on-demand > None.
        graph_obj: Optional[CitationGraph] = citation_graph
        if graph_obj is None and reports and diff_points:
            try:
                graph_obj = build_citation_graph(list(diff_points), list(reports))
            except Exception as exc:  # pragma: no cover - defensive
                warnings.append(f"citation graph build failed: {exc}")

        return EvidencePackage(
            patient_id=patient_id,
            session_id=session_id,
            audit_events=events,
            diff_points=[dict(p) for p in (diff_points or [])],
            llm_outputs=collect_llm_outputs(events),
            override_events=collect_override_events(events),
            model_registry=dict(model_registry) if model_registry else None,
            chain_verification=verify_result,
            warnings=warnings,
            citation_graph=graph_obj,
        )

    def export_zip(
        self,
        package: EvidencePackage,
        out_path: Path,
        *,
        include_chain_copy: bool = True,
    ) -> Path:
        """Write ``package`` to ``out_path`` as a ZIP archive. Returns the
        absolute path of the file written.
        """
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        manifest = build_manifest(package)
        verification = (
            package.chain_verification.to_dict()
            if package.chain_verification is not None
            else {"ok": None, "length": len(package.audit_events), "head_hash": None}
        )

        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            zf.writestr(
                "diff_points.json",
                json.dumps(
                    {"patient_id": package.patient_id, "items": package.diff_points},
                    ensure_ascii=False,
                    indent=2,
                ),
            )
            zf.writestr(
                "llm_outputs.json",
                json.dumps(
                    {"patient_id": package.patient_id, "items": package.llm_outputs},
                    ensure_ascii=False,
                    indent=2,
                ),
            )
            zf.writestr(
                "overrides.json",
                json.dumps(
                    {
                        "patient_id": package.patient_id,
                        "count": len(package.override_events),
                        "items": package.override_events,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )
            if package.model_registry is not None:
                zf.writestr(
                    "model_registry.json",
                    json.dumps(package.model_registry, ensure_ascii=False, indent=2),
                )
            else:
                zf.writestr(
                    "model_registry.json",
                    json.dumps({"note": "no model_registry supplied"}, ensure_ascii=False, indent=2),
                )
            # Citation graph (T22) — JSON-LD shape; written iff supplied.
            if package.citation_graph is not None:
                try:
                    jsonld = package.citation_graph.to_jsonld()
                    graph_payload = {
                        "patient_id": package.patient_id,
                        "session_id": package.session_id,
                        "format": "citation_graph_jsonld_v1",
                        "disclaimer": DISCLAIMER_TEXT,
                        "watermark": WATERMARK_VALUE,
                        "graph": jsonld,
                    }
                    zf.writestr(
                        "citation_graph.json",
                        json.dumps(graph_payload, ensure_ascii=False, indent=2),
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    package.warnings.append(f"citation graph export failed: {exc}")
                    zf.writestr(
                        "citation_graph.json",
                        json.dumps({"note": f"export failed: {exc}"}, ensure_ascii=False, indent=2),
                    )
            else:
                zf.writestr(
                    "citation_graph.json",
                    json.dumps(
                        {"note": "no citation graph supplied", "disclaimer": DISCLAIMER_TEXT, "watermark": WATERMARK_VALUE},
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
            zf.writestr(
                "chain_verification.json",
                json.dumps(verification, ensure_ascii=False, indent=2),
            )
            zf.writestr("readme.txt", build_readme(package))

            if include_chain_copy:
                # The events list is canonical (verifiable); the on-disk
                # chain may have more events for other patients, so we
                # include only the relevant subset here.
                if package.audit_events:
                    lines = [e.model_dump_json() for e in package.audit_events]
                    zf.writestr(
                        "audit_chain.jsonl",
                        "\n".join(lines) + "\n",
                    )
                else:
                    zf.writestr("audit_chain.jsonl", "")
                head_hash, length = self.chain.head()
                zf.writestr(
                    "audit_chain.meta.json",
                    json.dumps(
                        {"head_hash": head_hash, "length": length, "hash_alg": "SM3"},
                        ensure_ascii=False,
                        indent=2,
                    ),
                )

        logger.info(
            "EvidenceExporter wrote %s (events=%d warnings=%d)",
            out_path,
            len(package.audit_events),
            len(package.warnings),
        )
        return out_path


# ---------------------------------------------------------------------------
# Module-level helper
# ---------------------------------------------------------------------------


def export_evidence(
    patient_id: str,
    out_path: Path,
    *,
    session_id: Optional[str] = None,
    chain: Optional[AuditChain] = None,
    diff_points: Optional[Sequence[Mapping[str, Any]]] = None,
    model_registry: Optional[Mapping[str, Any]] = None,
    citation_graph: Optional[CitationGraph] = None,
    reports: Optional[Sequence[Any]] = None,
) -> Path:
    """One-shot helper: build + write a package. Returns the output path."""
    exporter = EvidenceExporter(chain=chain)
    package = exporter.build_package(
        patient_id=patient_id,
        session_id=session_id,
        diff_points=diff_points,
        model_registry=model_registry,
        citation_graph=citation_graph,
        reports=reports,
    )
    return exporter.export_zip(package, out_path)


__all__ = [
    "EvidenceExporter",
    "EvidencePackage",
    "build_manifest",
    "build_readme",
    "collect_llm_outputs",
    "export_evidence",
    "filter_events_for_session",
]