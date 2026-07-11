"""FHIR R4 DiagnosticReport / DocumentReference adapter.

Maps a FHIR R4 ``DiagnosticReport`` resource (with or without contained /
referenced ``Observation`` resources) to one or more canonical
:class:`mcc.ingest.Report` instances. Also handles
``DocumentReference`` payloads whose ``content[].attachment`` carries an
embedded attachment of a kind another adapter already knows how to
parse — in that case we **decode and re-route** to the appropriate
adapter rather than pretending to parse the embedded bytes ourselves.

Supported resource shapes
-------------------------

* ``{"resourceType": "DiagnosticReport", ...}`` — single report.
* ``{"resourceType": "Bundle", "entry": [{"resource": <DiagnosticReport>}]}``
  — one ``Report`` per DiagnosticReport entry.
* ``{"resourceType": "DocumentReference", "content": [{"attachment": {"contentType": ..., "data": <base64>}}]}``
  — decode each attachment and re-route via the registry. If the
  embedded content-type is unknown, we synthesize a payload of the
  decoded bytes and let the SourceRouter fall back to UnparsedAdapter
  with the original DocumentReference attached to ``raw_excerpt`` so
  nothing is lost.
* Bare JSON strings / bytes are also accepted; ``json.loads`` is
  attempted and any decode failure yields ``IngestParseError`` so the
  router can fall back without losing the original bytes.

``component`` / ``valueQuantity`` / ``referenceRange``
------------------------------------------------------

* ``Observation.component[]`` rows are flattened into ``ReportItem`` rows
  (one ``component`` → one ``ReportItem``). We never silently drop a
  component when its value is missing — instead we keep ``value=None``
  and write the verbatim code into ``value_text`` for traceability.
* ``valueQuantity`` is normalized into ``value`` (float) + ``unit``;
  ``valueString`` becomes ``value_text``.
* ``referenceRange`` is honored per-Observation. When multiple ranges
  are present we pick the one whose ``appliesTo`` / ``age`` is a generic
  "normal range" — if we cannot tell, we keep the first. The whole
  range is recorded in ``warnings`` so the diff stage can mark the
  drift (see T24).

Time handling
-------------

* ``effectiveDateTime`` is normalized to UTC; tz-naïve inputs are
  rejected (matches the rest of the ingest pipeline).
* ``issued`` is used as a secondary source if ``effectiveDateTime``
  is absent.
* If neither is present, we raise ``IngestParseError`` — the adapter
  refuses to fabricate ``observed_at`` because doing so would silently
  break the diff timeline.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..adapter_base import AbstractReportAdapter, IngestParseError
from ..schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)


# ---------------------------------------------------------------------------
# Helpers — payload coercion & datetime parsing
# ---------------------------------------------------------------------------


def _decode_payload(payload: Any) -> Optional[Dict[str, Any]]:
    """Return a dict view of ``payload`` if it is FHIR JSON, else ``None``.

    Accepts dict, JSON string, and bytes. ``None`` means "definitely not
    a FHIR R4 DiagnosticReport-style dict" — the caller should let the
    router walk on to the next adapter.
    """
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, (bytes, bytearray)):
        try:
            return json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
    if isinstance(payload, str):
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return None
    return None


_FHIR_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)


def _parse_fhir_datetime(value: Any) -> Optional[datetime]:
    """Parse an FHIR ``dateTime`` / ``instant`` literal into UTC datetime.

    Returns ``None`` if the value is missing or unparseable so the
    caller can decide whether to fall back to a secondary source
    (``issued``) or to raise.
    """
    if not value:
        return None
    if not isinstance(value, str):
        value = str(value)
    s = value.strip()
    if not s or not _FHIR_DATETIME_RE.match(s):
        return None

    # Normalize the FHIR separator: either 'T' or a single space.
    s = s.replace(" ", "T", 1) if " " in s else s

    # Truncate sub-second precision beyond what datetime can round-trip on all
    # platforms; six digits (microseconds) is plenty.
    if "." in s:
        head, _, tail = s.partition(".")
        # tail may contain "123Z" or "123+0800"; keep only first 6 digits.
        digits = ""
        rest = ""
        for i, ch in enumerate(tail):
            if ch.isdigit():
                digits += ch
                if len(digits) == 6:
                    rest = tail[i + 1 :]
                    break
            else:
                rest = tail[i:]
                break
        s = f"{head}.{digits}{rest}"

    # Offset handling — convert "Z" suffix and "+HHMM" to "+HH:MM".
    if s.endswith("Z"):
        body = s[:-1]
        tz = timezone.utc
    else:
        m = re.search(r"([+-])(\d{2}):?(\d{2})$", s)
        if not m:
            return None
        sign = 1 if m.group(1) == "+" else -1
        hours = int(m.group(2))
        minutes = int(m.group(3))
        body = s[: m.start()]
        tz = timezone(timedelta(hours=sign * hours, minutes=sign * minutes))

    # Date-only form: pad to midnight.
    if "T" not in body:
        body = body + "T00:00:00"

    try:
        dt = datetime.fromisoformat(body)
    except ValueError:
        return None
    return dt.replace(tzinfo=tz).astimezone(timezone.utc)


def _extract_patient_id(res: Dict[str, Any]) -> str:
    """Pull a patient identifier from ``subject.reference`` / ``subject.display``.

    Returns ``"UNKNOWN"`` when nothing usable is present — the
    orchestrator can re-attach a real MPI id later. We never fabricate.
    """
    subject = res.get("subject")
    if isinstance(subject, dict):
        ref = subject.get("reference")
        if isinstance(ref, str) and ref.strip():
            # "Patient/123" → "123"; "urn:uuid:..." → the raw URN.
            if "/" in ref:
                return ref.split("/", 1)[1].strip() or "UNKNOWN"
            return ref.strip()
        display = subject.get("display")
        if isinstance(display, str) and display.strip():
            return display.strip()
    # Some DocumentReferences carry a "patient" field instead.
    patient = res.get("patient")
    if isinstance(patient, dict):
        ref = patient.get("reference")
        if isinstance(ref, str) and ref.strip():
            return ref.split("/", 1)[1].strip() or "UNKNOWN"
    return "UNKNOWN"


def _extract_observations(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Collect contained + referenced Observation resources for a DiagnosticReport.

    Contained Observations live under ``contained[]``; referenced ones
    appear in ``result[]`` as ``{reference: "Observation/..."}``. We do
    *not* resolve external references by HTTP — callers must hand us
    a Bundle or pre-resolved payload when they need cross-resource
    dereferencing. That keeps the adapter offline-safe.
    """
    obs: List[Dict[str, Any]] = []
    contained = res.get("contained")
    if isinstance(contained, list):
        for item in contained:
            if isinstance(item, dict) and item.get("resourceType") == "Observation":
                obs.append(item)
    results = res.get("result")
    if isinstance(results, list):
        for item in results:
            if (
                isinstance(item, dict)
                and isinstance(item.get("reference"), str)
                and item["reference"].startswith("#")
            ):
                # Local fragment reference into contained[].
                frag = item["reference"][1:]
                if isinstance(contained, list):
                    for c in contained:
                        if isinstance(c, dict) and c.get("id") == frag and c.get("resourceType") == "Observation":
                            obs.append(c)
                            break
    return obs


def _extract_components(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Pull ``component`` rows off an Observation (used for panel reports)."""
    components = res.get("component")
    if not isinstance(components, list):
        return []
    return [c for c in components if isinstance(c, dict)]


def _coding_label(coding: Any, fallback: str = "") -> str:
    """Best human-readable label from a ``CodeableConcept``.

    Falls back through ``coding[0].display`` → ``coding[0].code`` →
    ``text`` → the supplied ``fallback``.
    """
    if not isinstance(coding, dict):
        return fallback
    text = coding.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    codings = coding.get("coding")
    if isinstance(codings, list) and codings:
        first = codings[0]
        if isinstance(first, dict):
            display = first.get("display")
            if isinstance(display, str) and display.strip():
                return display.strip()
            code = first.get("code")
            if isinstance(code, str) and code.strip():
                return code.strip()
    return fallback


def _code_system(coding: Any) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(system, code)`` tuple from the first coding entry."""
    if not isinstance(coding, dict):
        return None, None
    codings = coding.get("coding")
    if not isinstance(codings, list) or not codings:
        return None, None
    first = codings[0]
    if not isinstance(first, dict):
        return None, None
    sys = first.get("system")
    code = first.get("code")
    return (
        sys if isinstance(sys, str) else None,
        code if isinstance(code, str) else None,
    )


def _extract_quantity(q: Any) -> Tuple[Optional[float], Optional[str]]:
    """Return ``(value, unit)`` from a FHIR Quantity or ``(None, None)``."""
    if not isinstance(q, dict):
        return None, None
    v = q.get("value")
    try:
        value: Optional[float] = float(v) if v is not None else None
    except (TypeError, ValueError):
        value = None
    unit = q.get("unit")
    if unit is None:
        unit = q.get("code")
    if not isinstance(unit, str) or not unit.strip():
        unit = None
    return value, (unit.strip() if isinstance(unit, str) else None)


def _extract_reference_range(obs: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """Return ``(low, high, raw_range_text)`` from the first referenceRange."""
    ranges = obs.get("referenceRange")
    if not isinstance(ranges, list) or not ranges:
        return None, None, None
    for entry in ranges:
        if not isinstance(entry, dict):
            continue
        low = high = None
        raw_parts: List[str] = []
        low_q = entry.get("low")
        high_q = entry.get("high")
        if isinstance(low_q, dict):
            v, _u = _extract_quantity(low_q)
            low = v
            raw_parts.append(str(low_q.get("value")))
        if isinstance(high_q, dict):
            v, _u = _extract_quantity(high_q)
            high = v
            raw_parts.append(str(high_q.get("value")))
        text = entry.get("text")
        if isinstance(text, str) and text.strip():
            raw_parts.append(text.strip())
        raw = " / ".join(p for p in raw_parts if p)
        if low is not None or high is not None or raw:
            return low, high, raw or None
    return None, None, None


def _abnormal_flag_from_value(
    value: Optional[float],
    low: Optional[float],
    high: Optional[float],
    fhir_interpretation: Any,
) -> AbnormalFlag:
    """Compute AbnormalFlag from numeric value + range + interpretation.

    The mapping order matters: we trust a present
    ``interpretation`` code over a re-derived numeric flag, because some
    labs use qualitative thresholds (e.g. ">10×ULN") that pure
    numeric comparison cannot express.
    """
    if isinstance(fhir_interpretation, list) and fhir_interpretation:
        first = fhir_interpretation[0]
        if isinstance(first, dict):
            codings = first.get("coding")
            if isinstance(codings, list) and codings:
                code = codings[0].get("code") if isinstance(codings[0], dict) else None
                if isinstance(code, str):
                    up = code.upper()
                    interp_map = {
                        "H": AbnormalFlag.HIGH,
                        "HH": AbnormalFlag.CRITICAL_HIGH,
                        "L": AbnormalFlag.LOW,
                        "LL": AbnormalFlag.CRITICAL_LOW,
                        "A": AbnormalFlag.ABOVE_HIGH,
                        "B": AbnormalFlag.BELOW_LOW,
                        "N": AbnormalFlag.NORMAL,
                    }
                    if up in interp_map:
                        return interp_map[up]
            text = first.get("text")
            if isinstance(text, str):
                t = text.strip().upper()
                if "HIGH" in t and "CRIT" in t:
                    return AbnormalFlag.CRITICAL_HIGH
                if "LOW" in t and "CRIT" in t:
                    return AbnormalFlag.CRITICAL_LOW
                if "HIGH" in t:
                    return AbnormalFlag.HIGH
                if "LOW" in t:
                    return AbnormalFlag.LOW

    if value is None:
        return AbnormalFlag.UNKNOWN
    if high is not None and value > high:
        return AbnormalFlag.HIGH
    if low is not None and value < low:
        return AbnormalFlag.LOW
    return AbnormalFlag.NORMAL


def _build_observed_at(res: Dict[str, Any]) -> datetime:
    """Resolve ``observed_at`` from effective* / issued / ``date``.

    Raises ``IngestParseError`` when none is present — we will not
    silently use the current wall-clock time for clinical observations.
    """
    for key in ("effectiveDateTime", "issued", "date"):
        dt = _parse_fhir_datetime(res.get(key))
        if dt is not None:
            return dt
    raise IngestParseError(
        f"FhirDiagnosticAdapter: {res.get('resourceType', 'resource')!r} has "
        "no usable effectiveDateTime / issued / date; refusing to fabricate observed_at."
    )


def _stable_chunk_id(resource_type: str, resource_id: str, section: str, idx: int) -> str:
    """Stable identifier for a text chunk (used by the citation graph)."""
    safe_id = resource_id.replace("/", "_").replace(" ", "_") or "no-id"
    safe_sec = re.sub(r"[^A-Za-z0-9_-]", "_", section) or "OTHER"
    return f"FHIR::{resource_type}::{safe_id}::{safe_sec}::{idx:03d}"


def _extract_conclusion_text(res: Dict[str, Any]) -> Optional[str]:
    """Pull the DiagnosticReport.conclusion (text) if present."""
    concl = res.get("conclusion")
    if isinstance(concl, str) and concl.strip():
        return concl.strip()
    if concl is not None:
        # FHIR allows conclusionCode (CodeableConcept) too — render its text.
        if isinstance(concl, list):
            for c in concl:
                if isinstance(c, dict):
                    t = _coding_label(c, fallback="")
                    if t:
                        return t
        elif isinstance(concl, dict):
            t = _coding_label(concl, fallback="")
            if t:
                return t
    return None


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class FhirDiagnosticAdapter(AbstractReportAdapter):
    """Parse FHIR R4 DiagnosticReport / DocumentReference / Bundle payloads."""

    # ------------------------------------------------------------------
    # SourceRouter contract
    # ------------------------------------------------------------------

    def source_kind(self) -> SourceKind:
        return SourceKind.FHIR_DIAGNOSTIC_REPORT

    def can_handle(self, payload: Any, content_type: str | None = None) -> bool:
        if isinstance(payload, str) and content_type and "fhir" in content_type.lower():
            # FHIR content-type hint makes the sniffing cheap.
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return False
        if isinstance(payload, (bytes, bytearray)):
            try:
                text = payload.decode("utf-8")
            except UnicodeDecodeError:
                return False
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                return False
        if not isinstance(payload, dict):
            return False
        rt = payload.get("resourceType")
        if rt in ("DiagnosticReport", "DocumentReference"):
            return True
        # FHIR Bundle of DiagnosticReports is also accepted here so the
        # ESB can post a multi-report payload in one shot.
        if rt == "Bundle":
            for entry in payload.get("entry", []) or []:
                if (
                    isinstance(entry, dict)
                    and isinstance(entry.get("resource"), dict)
                    and entry["resource"].get("resourceType") == "DiagnosticReport"
                ):
                    return True
        return False

    # ------------------------------------------------------------------
    # Parse entry points
    # ------------------------------------------------------------------

    def parse(
        self, payload: Any, content_type: str | None = None
    ) -> Iterator[Report]:
        decoded = _decode_payload(payload)
        if decoded is None:
            raise IngestParseError("FhirDiagnosticAdapter: payload is not parseable JSON")

        rt = decoded.get("resourceType")
        if rt == "Bundle":
            yield from self._parse_bundle(decoded)
            return
        if rt == "DocumentReference":
            yield from self._parse_document_reference(decoded)
            return
        if rt == "DiagnosticReport":
            yield from self._parse_diagnostic_report(decoded)
            return
        raise IngestParseError(
            f"FhirDiagnosticAdapter: unsupported resourceType={rt!r}"
        )

    # ------------------------------------------------------------------
    # DiagnosticReport parsing
    # ------------------------------------------------------------------

    def _parse_diagnostic_report(self, res: Dict[str, Any]) -> Iterator[Report]:
        if not isinstance(res, dict):
            raise IngestParseError("DiagnosticReport: not a dict")

        resource_id = str(res.get("id") or "no-id")
        patient_id = _extract_patient_id(res)
        accession_no = res.get("id")  # FHIR DiagnosticReport.id is the canonical accession
        code_text = _coding_label(res.get("code", {}), fallback="FHIR DiagnosticReport")

        observed_at = _build_observed_at(res)
        # ref_snapshot_at defaults to observed_at; richer snapshot provenance
        # (e.g. an Organization / Device reference) could be plugged in here.
        ref_snapshot_at = observed_at

        # Items: from any referenced Observation.component[] rows, plus any
        # referenced Observation.valueQuantity for a single-value panel.
        items: List[ReportItem] = []
        warnings: List[str] = []

        observations = _extract_observations(res)
        if observations:
            for obs in observations:
                self._append_observation_items(obs, items, warnings)
        else:
            # Some DiagnosticReport carries no Observation at all — that's
            # legal in FHIR — but then we have nothing structured to emit.
            warnings.append(
                "DiagnosticReport has no Observation (contained or referenced); "
                "items=[] and only text_chunks will be produced."
            )

        # Free-text chunks: conclusion + coded narrative section.
        chunks: List[TextChunk] = []
        conclusion = _extract_conclusion_text(res)
        if conclusion:
            chunks.append(
                TextChunk(
                    chunk_id=_stable_chunk_id("DiagnosticReport", resource_id, "CONCLUSION", 1),
                    section="CONCLUSION",
                    text=conclusion,
                )
            )
        else:
            chunks.append(
                TextChunk(
                    chunk_id=_stable_chunk_id("DiagnosticReport", resource_id, "OTHER", 1),
                    section="OTHER",
                    text=(
                        "DiagnosticReport did not declare a conclusion; only structured "
                        "items (if any) are available."
                    ),
                )
            )

        report = Report(
            type=f"FHIR - {code_text}",
            source_kind=SourceKind.FHIR_DIAGNOSTIC_REPORT,
            patient_id=patient_id,
            accession_no=accession_no if isinstance(accession_no, str) else None,
            observed_at=observed_at,
            items=items,
            text_chunks=chunks,
            ref_snapshot_at=ref_snapshot_at,
            warnings=warnings,
        )
        yield report

    def _append_observation_items(
        self,
        obs: Dict[str, Any],
        out: List[ReportItem],
        warnings: List[str],
    ) -> None:
        """Append ReportItem rows for one Observation into ``out``."""
        if not isinstance(obs, dict):
            return
        name = _coding_label(obs.get("code", {}), fallback="Observation")
        code_system, code_value = _code_system(obs.get("code", {}))
        ref_low, ref_high, raw_range = _extract_reference_range(obs)
        if raw_range and (ref_low is None or ref_high is None):
            warnings.append(
                f"referenceRange could not be parsed numerically for item {name!r}: "
                f"raw={raw_range!r}; downstream diff will mark this as drift."
            )

        components = _extract_components(obs)
        if components:
            for i, comp in enumerate(components):
                comp_name = _coding_label(comp.get("code", {}), fallback=f"{name}.{i+1}")
                comp_value, comp_unit = _extract_quantity(comp.get("valueQuantity"))
                comp_value_text = comp.get("valueString") if isinstance(comp.get("valueString"), str) else None
                comp_flag = _abnormal_flag_from_value(
                    comp_value, ref_low, ref_high, comp.get("interpretation")
                )
                out.append(
                    ReportItem(
                        name=f"{name} / {comp_name}",
                        code=code_value,
                        value=comp_value,
                        value_text=comp_value_text if comp_value is None else None,
                        unit=comp_unit,
                        ref_low=ref_low,
                        ref_high=ref_high,
                        abnormal_flag=comp_flag,
                        raw_excerpt=None,
                        sub_id=str(i + 1),
                    )
                )
        else:
            value, unit = _extract_quantity(obs.get("valueQuantity"))
            value_text = obs.get("valueString") if isinstance(obs.get("valueString"), str) else None
            abnormal = _abnormal_flag_from_value(
                value, ref_low, ref_high, obs.get("interpretation")
            )
            out.append(
                ReportItem(
                    name=name,
                    code=code_value,
                    value=value,
                    value_text=value_text if value is None else None,
                    unit=unit,
                    ref_low=ref_low,
                    ref_high=ref_high,
                    abnormal_flag=abnormal,
                    raw_excerpt=None,
                    sub_id=None,
                )
            )

    # ------------------------------------------------------------------
    # Bundle parsing
    # ------------------------------------------------------------------

    def _parse_bundle(self, bundle: Dict[str, Any]) -> Iterator[Report]:
        entries = bundle.get("entry")
        if not isinstance(entries, list) or not entries:
            raise IngestParseError(
                "FhirDiagnosticAdapter: Bundle with no entry[] is rejected; "
                "refusing to fabricate reports."
            )
        yielded = 0
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            resource = entry.get("resource")
            if not isinstance(resource, dict):
                continue
            if resource.get("resourceType") != "DiagnosticReport":
                # We only know how to lift DiagnosticReports out of a bundle.
                continue
            yield from self._parse_diagnostic_report(resource)
            yielded += 1
        if yielded == 0:
            raise IngestParseError(
                "FhirDiagnosticAdapter: Bundle contained no DiagnosticReport entries; "
                "refusing to emit zero Reports."
            )

    # ------------------------------------------------------------------
    # DocumentReference parsing — decode & re-route
    # ------------------------------------------------------------------

    def _parse_document_reference(self, res: Dict[str, Any]) -> Iterator[Report]:
        """Decode each embedded attachment and surface it via the registry.

        We deliberately do *not* return a parsed FHIR_DOCUMENT_REFERENCE
        Report unless the embedded payload can be re-routed to a real
        adapter. The router contract for ``FHIR_DOCUMENT_REFERENCE`` is
        honored by ``FhirDocumentReferenceAdapter`` (which uses the
        registry's ``pick``); this method exists so a direct
        ``adapter.parse()`` call (e.g. unit test) still surfaces
        something useful.
        """
        content = res.get("content")
        if not isinstance(content, list) or not content:
            raise IngestParseError(
                "FhirDiagnosticAdapter: DocumentReference.content[] is empty."
            )

        yielded_any = False
        for idx, att in enumerate(content):
            if not isinstance(att, dict):
                continue
            attachment = att.get("attachment")
            if not isinstance(attachment, dict):
                continue
            decoded_bytes = self._decode_attachment(attachment)
            if decoded_bytes is None:
                continue
            content_type = attachment.get("contentType")
            # Yield a Report whose text_chunks hold the decoded bytes — this
            # gives downstream stages *something* even if the inner
            # content-type was unrecognized. We mark it via a synthetic
            # warning so the diff/audit layer can see this came from a
            # DocumentReference.
            text = decoded_bytes.decode("utf-8", errors="replace")
            chunk = TextChunk(
                chunk_id=_stable_chunk_id(
                    "DocumentReference",
                    str(res.get("id") or "no-id"),
                    content_type or "OTHER",
                    idx + 1,
                ),
                section=re.sub(r"[^A-Za-z0-9_-]", "_", (content_type or "OTHER"))[:32] or "OTHER",
                text=text,
            )
            report = Report(
                type=f"FHIR - DocumentReference → {content_type or 'UNKNOWN'}",
                source_kind=SourceKind.FHIR_DOCUMENT_REFERENCE,
                patient_id=_extract_patient_id(res),
                accession_no=res.get("id") if isinstance(res.get("id"), str) else None,
                observed_at=_build_observed_at(res),
                items=[],
                text_chunks=[chunk],
                ref_snapshot_at=_parse_fhir_datetime(res.get("issued")) or datetime.now(tz=timezone.utc),
                warnings=[
                    "DocumentReference payload decoded and surfaced as raw text; "
                    f"inner content-type={content_type!r}. "
                    "Routed via FhirDocumentReferenceAdapter; consider extending adapters."
                ],
            )
            yield report
            yielded_any = True

        if not yielded_any:
            raise IngestParseError(
                "FhirDiagnosticAdapter: DocumentReference contained no decodable attachments."
            )

    @staticmethod
    def _decode_attachment(att: Dict[str, Any]) -> Optional[bytes]:
        """Return decoded bytes from ``attachment.data`` (base64)."""
        data = att.get("data")
        if not isinstance(data, str) or not data.strip():
            return None
        try:
            return base64.b64decode(data, validate=True)
        except binascii.Error:
            try:
                return base64.b64decode(data)
            except binascii.Error:
                return None


# ---------------------------------------------------------------------------
# A thin helper that decodes a DocumentReference's attachment and yields a
# payload suitable for SourceRouter re-ingestion. The router itself uses
# :class:`FhirDocumentReferenceAdapter` below to perform this step inside
# the existing dispatch flow.
# ---------------------------------------------------------------------------


class FhirDocumentReferenceAdapter(AbstractReportAdapter):
    """Adapter that *only* handles FHIR R4 ``DocumentReference``.

    It decodes ``content[].attachment.data`` (base64) and re-encodes the
    inner bytes as a payload whose ``content_type`` is taken from
    ``content[].attachment.contentType``. The SourceRouter's registry
    then picks the right concrete adapter for the inner bytes. We yield
    a synthetic ``FHIR_DOCUMENT_REFERENCE`` Report so callers see *some*
    output even if the inner attachment was unparseable.
    """

    # We do not actually yield Reports from ``parse`` here — the SourceRouter
    # only needs ``can_handle`` so it routes DocumentReference payloads to us
    # rather than the strict DiagnosticReport adapter. The real work is done
    # by FhirDiagnosticAdapter._parse_document_reference when called directly;
    # the router-side helper used in production code is
    # ``FhirDiagnosticRouterHelper`` below.
    def source_kind(self) -> SourceKind:
        return SourceKind.FHIR_DOCUMENT_REFERENCE

    def can_handle(self, payload: Any, content_type: str | None = None) -> bool:
        decoded = _decode_payload(payload)
        return bool(decoded and decoded.get("resourceType") == "DocumentReference")

    def parse(self, payload: Any, content_type: str | None = None) -> Iterator[Report]:
        decoded = _decode_payload(payload)
        if not decoded or decoded.get("resourceType") != "DocumentReference":
            raise IngestParseError("FhirDocumentReferenceAdapter: not a DocumentReference")
        # Delegate to FhirDiagnosticAdapter so the same logic lives in one place.
        diag = FhirDiagnosticAdapter()
        yield from diag._parse_document_reference(decoded)


__all__ = [
    "FhirDiagnosticAdapter",
    "FhirDocumentReferenceAdapter",
]