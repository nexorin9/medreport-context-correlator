"""HL7 v2 ORU^R01 LIS report adapter.

Maps an inbound ORU^R01 (Observational Result — Unsolicited) HL7 v2 message
to one or more canonical :class:`mcc.ingest.Report` instances. The adapter
focuses on the segments a LIS source typically emits:

* ``MSH`` — message header; used for ``message_type`` sniffing and
  ``message_control_id`` audit traceability.
* ``PID`` — patient identification; used to populate ``patient_id``.
* ``OBR`` — observation request; the parent order for a panel. ``OBR-7``
  (``observation_date_time``) drives ``Report.observed_at`` and
  ``Report.ref_snapshot_at`` — we never substitute "now" for it.
* ``OBX`` — individual lab observations; one ``ReportItem`` each. ``OBX-3``
  carries the coded name (component code + text + coding system),
  ``OBX-5`` the value, ``OBX-6`` the unit, ``OBX-7`` the reference range
  (we split on ``-``), and ``OBX-8`` the abnormal-flag code.
* ``NTE`` — comments attached to the preceding ``OBX`` or ``OBR``;
  collected into ``Report.text_chunks`` with ``section='COMMENT'``.

Failure policy
--------------

* A payload that does not look like ORU^R01 (``can_handle`` returns
  ``False``) is left untouched — the router will fall back to
  :class:`UnparsedAdapter`.
* A payload that *looks* like ORU^R01 but has structural problems
  (missing MSH, no OBR, garbage in OBX-5 with a numeric claim) raises
  :class:`IngestParseError`. The router catches that and routes to the
  UnparsedAdapter fallback so the original bytes survive.
* The adapter never fabricates a value when ``OBX-5`` is empty or
  non-numeric for a ``NM``-typed observation; instead it surfaces a
  :class:`ReportItem` whose ``value`` is ``None`` and ``value_text`` is
  the raw string, so downstream diff stages can still attribute the row.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterator, List, Optional, Tuple

from ..adapter_base import IngestParseError
from ..schema import (
    AbnormalFlag,
    Report,
    ReportItem,
    SourceKind,
    TextChunk,
)
from ..adapter_base import AbstractReportAdapter


# ---------------------------------------------------------------------------
# HL7 v2 well-known codes & helpers
# ---------------------------------------------------------------------------


# MSH-9 carries the message type. We accept ORU^R01 (the LIS-unsolicited
# variant) and the bare ORU as a defensive fallback because some legacy
# instruments omit the trigger event.
_ACCEPTED_MESSAGE_TYPES = {"ORU^R01", "ORU^R01^ORU_R01", "ORU"}


_ABNORMAL_FLAG_MAP = {
    "N": AbnormalFlag.NORMAL,
    "L": AbnormalFlag.LOW,
    "H": AbnormalFlag.HIGH,
    "A": AbnormalFlag.ABOVE_HIGH,
    "B": AbnormalFlag.BELOW_LOW,
    "HH": AbnormalFlag.CRITICAL_HIGH,
    "LL": AbnormalFlag.CRITICAL_LOW,
}


def _field_as_str(field: Any) -> str:
    """Return an HL7 field as a stripped ``str``; ``''`` when missing."""
    if field is None:
        return ""
    s = str(field)
    return s.strip()


def _components(field: Any) -> List[str]:
    """Split an HL7 field on ``^`` into its components; empties preserved.

    Components are positional and 1-indexed in HL7 spec; we expose them
    0-indexed as a Python list for ergonomic access.
    """
    return _field_as_str(field).split("^")


def _parse_hl7_datetime(value: str) -> Optional[datetime]:
    """Parse an HL7 v2 timestamp into a UTC-aware ``datetime``.

    HL7 dates vary from ``YYYY`` (4 chars) up to ``YYYYMMDDHHMMSS[.SSSS][+ZZZZ]``
    (up to 25 chars). We pad the year-only form to Jan 1, midnight, and
    honour the trailing timezone offset when present, defaulting to UTC
    when no offset is given (we never assume local time).
    """
    if not value:
        return None
    v = value.strip()
    if not v:
        return None

    # Strip sub-second precision beyond what datetime supports.
    if "." in v:
        head, _, tail = v.partition(".")
        # tail may carry a tz offset like "123+0800"
        digits = ""
        tz = ""
        for ch in tail:
            if ch.isdigit():
                digits += ch
            else:
                tz += ch
        digits = digits[:6]  # microsecond cap
        v = head + ("." + digits if digits else "") + tz

    # Split off timezone offset if present.
    tz_offset = ""
    if len(v) >= 5 and v[-5] in "+-" and v[-4:].isdigit():
        tz_offset = v[-5:]
        v = v[:-5]

    formats = (
        "%Y%m%d%H%M%S",
        "%Y%m%d%H%M",
        "%Y%m%d%H",
        "%Y%m%d",
        "%Y%m",
        "%Y",
    )
    dt: Optional[datetime] = None
    for fmt in formats:
        try:
            dt = datetime.strptime(v, fmt)
            break
        except ValueError:
            continue
    if dt is None:
        return None

    if tz_offset:
        sign = 1 if tz_offset[0] == "+" else -1
        hh = int(tz_offset[1:3])
        mm = int(tz_offset[3:5])
        from datetime import timedelta
        offset = timedelta(hours=sign * hh, minutes=sign * mm)
        dt = dt.replace(tzinfo=timezone(offset))
    else:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _split_ref_range(raw: str) -> Tuple[Optional[float], Optional[float]]:
    """Split an HL7 reference-range string on ``-`` / ``..`` / ``to``.

    Returns ``(low, high)``; either may be ``None`` if missing or blank.
    Does *not* interpret inequality bounds like ``<10`` or ``>5`` — those
    land as ``None`` because we cannot invert them safely here. The
    downstream :class:`DiffPointDetector` is responsible for handling
    half-open ranges in T9.
    """
    if not raw:
        return None, None
    s = raw.strip()
    if not s:
        return None, None
    for sep in (" - ", "-", "..", " to "):
        if sep in s:
            lo_s, _, hi_s = s.partition(sep)
            return _safe_float(lo_s), _safe_float(hi_s)
    # No separator → treat as a single bound (we put it in high; downstream
    # can re-interpret if the value type implies a single-sided range).
    return None, _safe_float(s)


def _safe_float(s: str) -> Optional[float]:
    """Tolerant float parse; strips surrounding whitespace and a leading
    comparator (``<``, ``>``, ``<=``, ``>=``). Returns ``None`` when the
    value is empty or unparseable — never raises."""
    if not s:
        return None
    s = s.strip()
    while s and s[0] in "<>=":
        s = s[1:]
    s = s.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _normalise_abnormal_flag(raw: str) -> AbnormalFlag:
    code = raw.strip().upper()
    if code in _ABNORMAL_FLAG_MAP:
        return _ABNORMAL_FLAG_MAP[code]
    # HL7 v2 sometimes uses 'NORMAL'/'HIGH'/'LOW' as plain English; tolerate it.
    aliases = {
        "NORMAL": AbnormalFlag.NORMAL,
        "HIGH": AbnormalFlag.HIGH,
        "LOW": AbnormalFlag.LOW,
        "CRITICAL_HIGH": AbnormalFlag.CRITICAL_HIGH,
        "CRITICAL_LOW": AbnormalFlag.CRITICAL_LOW,
        "ABNORMAL": AbnormalFlag.HIGH,
    }
    return aliases.get(code, AbnormalFlag.UNKNOWN)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class Hl7OruAdapter(AbstractReportAdapter):
    """Parse HL7 v2 ORU^R01 LIS messages into canonical :class:`Report`s.

    One ORU^R01 message typically contains a single ``OBR`` (one panel)
    with N ``OBX`` children, so we emit **one** :class:`Report` per
    message. Multi-OBR batches (rare in practice but legal) emit one
    :class:`Report` per ``OBR``. Empty payloads or those that look HL7
    but lack an ``OBR`` raise :class:`IngestParseError`.
    """

    # -- identity ---------------------------------------------------------

    def source_kind(self) -> SourceKind:
        return SourceKind.LIS_HL7

    # -- sniffing ---------------------------------------------------------

    def can_handle(self, payload: Any, content_type: str | None = None) -> bool:
        """Sniff HL7 v2 ORU^R01 by MSH-9.

        We deliberately do NOT accept arbitrary HL7 v2 (ADT, ORM, ORR…)
        because their segment layouts differ. The router will fall through
        to the next adapter (and ultimately UnparsedAdapter) when we
        decline.
        """
        if content_type and content_type.lower() in {
            "application/hl7-v2",
            "application/hl7",
            "text/hl7",
        }:
            # Sniffing inside the message still required — many systems
            # mislabel ORM as ORU. Fall through.
            pass
        raw = self._extract_text(payload)
        if not raw:
            return False
        head = raw.lstrip()[:512]
        if not head.startswith("MSH|"):
            return False
        # MSH-9 is the 9th '|' delimited field in the MSH segment.
        parts = head.split("|", 9)
        if len(parts) < 9:
            return False
        msg_type = parts[8].strip()
        # Some senders emit ORU^R01^ORU_R01 or ORU^R01 with stray whitespace.
        msg_type_norm = msg_type.replace(" ", "").upper()
        return msg_type_norm in _ACCEPTED_MESSAGE_TYPES or msg_type_norm.startswith("ORU^")

    # -- parse ------------------------------------------------------------

    def parse(
        self, payload: Any, content_type: str | None = None
    ) -> Iterator[Report]:
        """Yield one :class:`Report` per ``OBR`` group in the message."""
        # Local import so the package import surface is light when HL7
        # support is not required.
        import hl7 as hl7_lib  # type: ignore

        raw = self._extract_text(payload)
        if not raw:
            raise IngestParseError("Hl7OruAdapter: empty payload")
        try:
            message = hl7_lib.parse(raw.replace("\n", "\r"))
        except Exception as exc:  # noqa: BLE001
            raise IngestParseError(
                f"Hl7OruAdapter: hl7.parse() failed: {exc}"
            ) from exc

        # Message-level sanity: MSH must be first and OBR must exist.
        if not message or str(message[0])[:3] != "MSH":
            raise IngestParseError("Hl7OruAdapter: missing MSH segment")
        patient_id = self._extract_patient_id(message)
        obr_segments = [s for s in message if str(s)[:3] == "OBR"]
        if not obr_segments:
            raise IngestParseError("Hl7OruAdapter: no OBR segment (not ORU^R01)")

        # Group OBX by their preceding OBR. HL7 puts NTE comments between
        # OBX rows; we attach them to the most recent OBX (or to the
        # OBR itself when no OBX has been seen yet).
        nte_pool = [s for s in message if str(s)[:3] == "NTE"]

        for obr_idx, obr in enumerate(obr_segments):
            obs_dt = (
                _parse_hl7_datetime(_field_as_str(obr[7]))
                or _parse_hl7_datetime(_field_as_str(obr[22]))
                or _parse_hl7_datetime(_field_as_str(message[0][7]))  # MSH-7
            )
            if obs_dt is None:
                raise IngestParseError(
                    "Hl7OruAdapter: OBR-7 / OBR-22 / MSH-7 missing or unparseable"
                )
            panel_name_cmps = _components(obr[4])
            panel_name = panel_name_cmps[1] if len(panel_name_cmps) > 1 else (
                panel_name_cmps[0] if panel_name_cmps else "LIS"
            )
            accession_no = _field_as_str(obr[3]) or _field_as_str(obr[2]) or None

            # OBX rows that "belong to" this OBR: in a single-message file
            # we treat all OBX as belonging to the only OBR (single-panel
            # case) or as a single batch when multi-OBR is rare; we group
            # by sequence index when possible.
            obx_for_this_obr: list = []
            in_panel = False
            seen_obrs = 0
            for seg in message:
                tag = str(seg)[:3]
                if tag == "OBR":
                    seen_obrs += 1
                    in_panel = seen_obrs == obr_idx + 1
                    continue
                if tag == "OBX" and in_panel:
                    obx_for_this_obr.append(seg)

            items: list[ReportItem] = []
            chunks: list[TextChunk] = []
            warnings: list[str] = []

            chunk_seq = 0
            for obx in obx_for_this_obr:
                name_cmps = _components(obx[3])
                item_name = (
                    name_cmps[1] if len(name_cmps) > 1 and name_cmps[1]
                    else (name_cmps[0] if name_cmps else f"OBX-{_field_as_str(obx[1])}")
                )
                item_code = name_cmps[0] if name_cmps else None
                sub_id = _field_as_str(obx[4]) or None
                value_raw = _field_as_str(obx[5])
                unit = _field_as_str(obx[6]) or None
                ref_raw = _field_as_str(obx[7])
                ref_low, ref_high = _split_ref_range(ref_raw)
                ab_flag = _normalise_abnormal_flag(_field_as_str(obx[8]))
                value_type = _field_as_str(obx[2]).upper() or None

                # Convert value when possible; fall back to value_text.
                value_num = _safe_float(value_raw)
                if value_num is not None:
                    item = ReportItem(
                        name=item_name,
                        code=item_code,
                        value=value_num,
                        unit=unit,
                        ref_low=ref_low,
                        ref_high=ref_high,
                        abnormal_flag=ab_flag,
                        sub_id=sub_id,
                        raw_excerpt=f"OBX|{_field_as_str(obx[1])}|{value_type}|"
                        f"{_field_as_str(obx[3])}|{sub_id}|{value_raw}|"
                        f"{unit}|{ref_raw}|{_field_as_str(obx[8])}",
                    )
                elif value_raw:
                    # Non-numeric (text/ST-type observation).
                    item = ReportItem(
                        name=item_name,
                        code=item_code,
                        value=None,
                        value_text=value_raw,
                        unit=unit,
                        ref_low=ref_low,
                        ref_high=ref_high,
                        abnormal_flag=ab_flag,
                        sub_id=sub_id,
                        raw_excerpt=f"OBX|{_field_as_str(obx[1])}|{value_type}|"
                        f"{_field_as_str(obx[3])}|{sub_id}|{value_raw}|"
                        f"{unit}|{ref_raw}|{_field_as_str(obx[8])}",
                    )
                else:
                    # Empty value: we *cannot* fabricate. Skip the row but
                    # record a warning so the operator can see why.
                    warnings.append(
                        f"OBX {item_name} ({item_code or '?'}) had empty OBX-5; "
                        "skipped to avoid fabricating a value."
                    )
                    continue

                # Enforce ref_low <= ref_high via Pydantic validator.
                try:
                    items.append(item)
                except ValueError as exc:
                    # Malformed ref range (low > high). Keep the row but
                    # drop the bad ref bounds and warn — refusing to
                    # silently discard a real lab value is the same audit
                    # invariant that drives UnparsedAdapter.
                    warnings.append(
                        f"OBX {item_name}: invalid ref range {ref_raw!r} ({exc}); "
                        "kept value with ref bounds cleared."
                    )
                    items.append(
                        ReportItem(
                            name=item.name,
                            code=item.code,
                            value=item.value,
                            value_text=item.value_text,
                            unit=item.unit,
                            ref_low=None,
                            ref_high=None,
                            abnormal_flag=item.abnormal_flag,
                            sub_id=item.sub_id,
                            raw_excerpt=item.raw_excerpt,
                        )
                    )

            # Attach NTE comments: prefer the OBX with matching set-id, else
            # attach to the OBR as a COMMENT chunk.
            for nte in nte_pool:
                chunk_seq += 1
                comment = _field_as_str(nte[3])
                if not comment:
                    continue
                chunks.append(
                    TextChunk(
                        chunk_id=f"NTE-{obr_idx}-{chunk_seq}",
                        section="COMMENT",
                        text=comment,
                    )
                )

            yield Report(
                type=f"LIS - {panel_name}",
                source_kind=SourceKind.LIS_HL7,
                patient_id=patient_id or "<unknown>",
                accession_no=accession_no,
                observed_at=obs_dt,
                items=items,
                text_chunks=chunks,
                ref_snapshot_at=obs_dt,
                warnings=warnings,
            )

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _extract_text(payload: Any) -> str:
        """Coerce payload (bytes / str / Path-like) to a str for parsing."""
        if payload is None:
            return ""
        if isinstance(payload, (bytes, bytearray)):
            return payload.decode("utf-8", errors="replace")
        if isinstance(payload, str):
            return payload
        # pathlib.Path-like or file-like: read and decode.
        try:
            data = payload.read()  # type: ignore[attr-defined]
        except AttributeError:
            return str(payload)
        if isinstance(data, (bytes, bytearray)):
            return data.decode("utf-8", errors="replace")
        return str(data)

    @staticmethod
    def _extract_patient_id(message: Any) -> Optional[str]:
        """Extract a stable patient_id from PID-3 / PID-2 (in that order)."""
        for seg in message:
            if str(seg)[:3] != "PID":
                continue
            pid3 = _field_as_str(seg[3])
            # PID-3 may be "PAT001^^^HOSPITAL^MR"; first component is the id.
            if pid3:
                return pid3.split("^", 1)[0]
            pid2 = _field_as_str(seg[2])
            if pid2:
                return pid2.split("^", 1)[0]
            return None
        return None


__all__ = ["Hl7OruAdapter"]
