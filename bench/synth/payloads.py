"""Payload builders for :class:`bench.synth.generator.SynthReportGenerator`.

Each builder returns a dict with the same overall shape::

    {
        "items":         [{name, code, value, unit, ref_low, ref_high, ...}, ...],
        "text_chunks":   [{chunk_id, section, text}, ...],
        "ref_snapshot_at": datetime,
        "raw_text" | "raw_bytes" | "raw_dict": <on-disk payload>,
        "summary":       {<builder-specific stats>},
    }

Builders reuse a shared mutable ``item_history`` dict keyed by item code
across reports for the same patient, so the generator's change-point and
diff computations see a coherent per-patient time series.
"""

from __future__ import annotations

import io
import json
import random
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence


class SourceKind(str, Enum):
    """Subset of :class:`mcc.ingest.schema.SourceKind` we generate here."""

    LIS_HL7 = "LIS_HL7"
    PACS_PDF = "PACS_PDF"
    FHIR_DIAGNOSTIC_REPORT = "FHIR_DIAGNOSTIC_REPORT"


# ---------------------------------------------------------------------------
# Helpers shared by all builders
# ---------------------------------------------------------------------------


def _format_hl7_ts(obs_at: datetime) -> str:
    """Format ``obs_at`` as YYYYMMDDHHMMSS in UTC (HL7 v2 convention)."""
    obs_at = obs_at.astimezone(timezone.utc)
    return obs_at.strftime("%Y%m%d%H%M%S")


def _format_fhir_ts(obs_at: datetime) -> str:
    """Format ``obs_at`` as ISO-8601 UTC with seconds precision."""
    obs_at = obs_at.astimezone(timezone.utc)
    return obs_at.strftime("%Y-%m-%dT%H:%M:%SZ")


def _gauss_clamp(rng: random.Random, mean: float, std: float, lo: float, hi: float) -> float:
    """Sample from a truncated Gaussian within ``[lo, hi]``."""
    for _ in range(8):
        v = rng.gauss(mean, std)
        if lo <= v <= hi:
            return round(v, 3)
    # Fall back to clipped mean if we can't get in-range after retries.
    return round(max(lo, min(hi, mean)), 3)


def _abnormal_value(rng: random.Random, item: Mapping[str, Any], abnormal_dir: str) -> float:
    """Generate an *abnormal* value either above ``ref_high`` or below ``ref_low``."""
    ref_low = float(item.get("ref_low") or 0.0)
    ref_high = float(item.get("ref_high") or 1.0)
    span = max(ref_high - ref_low, 0.1)
    if abnormal_dir == "high":
        return round(ref_high + abs(rng.gauss(span * 0.3, span * 0.15)), 3)
    return round(max(0.0, ref_low - abs(rng.gauss(span * 0.3, span * 0.15))), 3)


# ---------------------------------------------------------------------------
# HL7 ORU^R01 builder
# ---------------------------------------------------------------------------


@dataclass
class _Hl7Segment:
    name: str
    fields: List[str]

    def render(self) -> str:
        return self.name + "|" + "|".join(self.fields)


class Hl7PayloadBuilder:
    """Build a minimal HL7 v2 ORU^R01 message plus a parallel items list."""

    def build(
        self,
        rng: random.Random,
        *,
        patient_id: str,
        accession_no: str,
        observed_at: datetime,
        items_pool: Sequence[Mapping[str, Any]],
        item_history: Dict[str, List[Dict[str, Any]]],
        anomaly_rate: float,
        inject_missing_value_rate: float,
        inject_unit_change_rate: float,
        inject_ref_drift_rate: float,
    ) -> Dict[str, Any]:
        ref_snapshot_at = observed_at
        # 2..6 OBX rows per ORU; pick a non-empty subset of items_pool.
        n_items = rng.randint(2, min(6, len(items_pool)))
        sampled = rng.sample(list(items_pool), k=n_items)

        segments: List[_Hl7Segment] = []
        # MSH segment — fields are MSH-2 .. MSH-9 (MSH-1 is the field separator
        # which the wire encoding inserts automatically). MSH-8 (security)
        # must be present even when empty so the existing Hl7OruAdapter's
        # `parts[8]` sniff reaches the message type.
        msh_fields = [
            "^~\\&",
            "MCC_SYNTH_LIS",
            "MCC_SYNTH",
            "MCC_SYNTH_HOSP",
            "MCC_SYNTH_HOSP",
            _format_hl7_ts(observed_at),
            "",  # MSH-8 security (placeholder)
            "ORU^R01",
        ]
        segments.append(_Hl7Segment("MSH", msh_fields))

        # PID segment — minimal
        segments.append(
            _Hl7Segment(
                "PID",
                [
                    "1",
                    "",
                    patient_id,
                    "",
                    "",
                    "",
                ],
            )
        )

        # PV1 segment
        segments.append(
            _Hl7Segment(
                "PV1",
                ["1", "O", "OUTPATIENT", "", "", "", "", "", "", "", "", "", ""],
            )
        )

        # OBR segment (one report = one OBR; multiple OBX children).
        # Must have at least 23 fields so the Hl7OruAdapter's fallback chain
        # OBR-7 → OBR-22 → MSH-7 never IndexErrors.
        obr_fields: List[str] = [""] * 23
        obr_fields[0] = "1"
        obr_fields[1] = accession_no
        obr_fields[2] = accession_no
        obr_fields[3] = "LIS^Routine Panel"
        obr_fields[4] = ""
        obr_fields[5] = ""  # OBR-5 — collection start (unused here)
        obr_fields[6] = _format_hl7_ts(observed_at)  # OBR-7 observation_date_time
        obr_fields[7] = ""
        obr_fields[8] = ""
        obr_fields[9] = ""
        obr_fields[10] = ""
        obr_fields[11] = ""
        obr_fields[12] = ""
        obr_fields[13] = ""
        obr_fields[14] = _format_hl7_ts(observed_at)  # OBR-15 specimen received
        obr_fields[15] = "F"  # OBR-16 ordering provider (placeholder)
        # OBR-17..21 left empty
        obr_fields[21] = _format_hl7_ts(observed_at)  # OBR-22 results_rpt/status_chng_dt
        obr_fields[22] = "F"  # OBR-25 result status — but hl7 adapter uses [22]
        segments.append(_Hl7Segment("OBR", obr_fields))

        items_out: List[Dict[str, Any]] = []
        abnormal_dir_choices = ["high", "low"]

        for idx, item in enumerate(sampled, start=1):
            # Decide if this item is abnormal this round.
            is_abnormal = rng.random() < anomaly_rate
            abnormal_dir = rng.choice(abnormal_dir_choices) if is_abnormal else None

            unit = str(item["unit"])
            ref_low = float(item["ref_low"])
            ref_high = float(item["ref_high"])

            # Occasional unit change: switch to a common alternate unit where
            # possible (glucose mg/dL ↔ mmol/L, cholesterol, etc.).
            if rng.random() < inject_unit_change_rate:
                alt = _alternate_unit(item.get("code", ""))
                if alt is not None and alt != unit:
                    unit = alt

            # Occasional ref-range drift: bump ref_high or ref_low by 5–15%.
            if rng.random() < inject_ref_drift_rate:
                if rng.random() < 0.5 and ref_low > 0:
                    ref_low = round(ref_low * rng.uniform(0.85, 0.95), 2)
                else:
                    ref_high = round(ref_high * rng.uniform(1.05, 1.15), 2)

            # Compute the numeric value.
            if is_abnormal:
                value = _abnormal_value(rng, {**item, "unit": unit}, abnormal_dir or "high")
            else:
                value = _gauss_clamp(
                    rng,
                    float(item["mean"]),
                    float(item["std"]),
                    ref_low,
                    ref_high,
                )

            # Optional missing-value injection: blank OBX-5 (skip from items list).
            value_for_item: Optional[float] = value
            if rng.random() < inject_missing_value_rate:
                value_for_item = None
                obx5 = '""'
            else:
                obx5 = f"{value:.3f}".rstrip("0").rstrip(".")

            # OBX-8 abnormal flag — derived from value vs (possibly drifted) refs.
            if value_for_item is None:
                obx8 = "UNKNOWN"
            elif value_for_item < ref_low:
                obx8 = "L"
            elif value_for_item > ref_high:
                obx8 = "H"
            else:
                obx8 = "N"

            obx3 = f"{item['code']}^{item['name']}^L"
            obx6 = unit
            if ref_low == ref_high:
                obx7 = ""
            else:
                obx7 = f"{ref_low}-{ref_high}"
            segments.append(
                _Hl7Segment(
                    "OBX",
                    [
                        str(idx),
                        "NM",
                        obx3,
                        obx5,
                        obx6,
                        obx7,
                        obx8,
                        "",
                        "F",
                    ],
                )
            )

            if value_for_item is None:
                # We deliberately *omit* the item from the items list to
                # exercise the missing-side diff path.
                pass
            else:
                items_out.append(
                    {
                        "name": str(item["name"]),
                        "code": str(item["code"]),
                        "value": float(value_for_item),
                        "unit": unit,
                        "ref_low": float(ref_low),
                        "ref_high": float(ref_high),
                        "abnormal_flag": obx8,
                    }
                )

        raw_text = "\r".join(seg.render() + "\r" for seg in segments)

        # Append to item_history for change-point detection.
        for it in items_out:
            code = it["code"]
            item_history.setdefault(code, []).append(
                {
                    **it,
                    "observed_at": observed_at,
                    "ref_snapshot_at": ref_snapshot_at,
                    "__accession_no": accession_no,
                }
            )

        return {
            "items": items_out,
            "text_chunks": [],
            "ref_snapshot_at": ref_snapshot_at,
            "raw_text": raw_text,
            "summary": {
                "n_obx": len(items_out),
                "n_segments": len(segments),
            },
        }


def _alternate_unit(code: str) -> Optional[str]:
    """Return an alternate unit for common analytes, else None."""
    return {
        "GLU": "mg/dL",
        "TC": "mg/dL",
        "TG": "mg/dL",
        "Cr": "mg/dL",
    }.get(code)


# ---------------------------------------------------------------------------
# PACS PDF builder (reportlab)
# ---------------------------------------------------------------------------


class PacsPdfPayloadBuilder:
    """Build a single-page PACS PDF with IMPRESSION/FINDING/CONCLUSION sections.

    We use reportlab so the file is a *real* PDF on disk; downstream
    :class:`mcc.ingest.adapters.pacs_pdf.PacsPdfAdapter` can ingest it
    end-to-end (verified in T4).

    Determinism
    -----------
    reportlab embeds a ``CreationDate`` / ``ModDate`` in every PDF based on
    ``time.time()`` and ``time.gmtime()``; without patching these the same
    seed produces different bytes across runs. We patch them inside a
    context manager so the rest of the process is unaffected.
    """

    @staticmethod
    def _build_pdf_with_fixed_time(
        *,
        fixed_timestamp: float,
        build_fn: Callable[[], bytes],
    ) -> bytes:
        import time as _time
        import contextlib

        @contextlib.contextmanager
        def _patch():
            original_time = _time.time
            original_gmtime = _time.gmtime

            def _fixed_time() -> float:
                return fixed_timestamp

            def _fixed_gmtime(secs: Optional[float] = None) -> _time.struct_time:
                if secs is None:
                    secs = fixed_timestamp
                return original_gmtime(secs)

            _time.time = _fixed_time
            _time.gmtime = _fixed_gmtime
            try:
                yield
            finally:
                _time.time = original_time
                _time.gmtime = original_gmtime

        with _patch():
            return build_fn()

    def build(
        self,
        rng: random.Random,
        *,
        patient_id: str,
        accession_no: str,
        observed_at: datetime,
        findings_pool: Sequence[str],
        impressions_normal: Sequence[str],
        impressions_abnormal: Sequence[str],
        anomaly_rate: float,
    ) -> Dict[str, Any]:
        # Lazy import: reportlab is heavy; avoid cost when only JSON builders run.
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import (
            Paragraph,
            SimpleDocTemplate,
            Spacer,
        )

        # Pin the wall clock to observed_at so reportlab's CreationDate / ModDate
        # is identical across runs with the same observed_at.
        observed_utc = observed_at.astimezone(timezone.utc)
        fixed_ts = observed_utc.timestamp()

        # RNG sampling done *outside* the time-patched closure so we keep
        # the deterministic samples for the text_chunks payload returned
        # to the caller.
        n_findings = rng.randint(1, 3)
        findings = rng.sample(list(findings_pool), k=n_findings)
        is_abnormal = rng.random() < anomaly_rate
        impression = (
            rng.choice(list(impressions_abnormal))
            if is_abnormal
            else rng.choice(list(impressions_normal))
        )

        def _build() -> bytes:
            buf = io.BytesIO()
            doc = SimpleDocTemplate(
                buf,
                pagesize=letter,
                invariant=0,
                # Explicitly set info dict to deterministic values; reportlab
                # otherwise uses time.gmtime() which we have patched above.
                title=f"MCC Synthetic PACS Report — {accession_no}",
                author="MCC Synthetic Data Generator",
                subject="Synthetic medical imaging report for benchmarks.",
                creator="bench.synth.generator",
                producer="MCC Synth",
                creationDate=observed_utc,
                modDate=observed_utc,
            )
            styles = getSampleStyleSheet()

            flow = []
            flow.append(Paragraph(f"Patient: {patient_id}", styles["Normal"]))
            flow.append(Paragraph(f"Accession No: {accession_no}", styles["Normal"]))
            flow.append(
                Paragraph(
                    f"Study Date: {observed_at.strftime('%Y-%m-%d %H:%M UTC')}",
                    styles["Normal"],
                )
            )
            flow.append(Paragraph("Modality: CT", styles["Normal"]))
            flow.append(Spacer(1, 12))

            flow.append(Paragraph("CLINICAL HISTORY", styles["Heading2"]))
            flow.append(
                Paragraph(
                    "Routine follow-up. Symptoms: " + rng.choice(
                        ["无明显不适", "轻度乏力", "偶有胸闷", "体重无明显变化"]
                    )
                    + "。",
                    styles["Normal"],
                )
            )
            flow.append(Spacer(1, 12))

            flow.append(Paragraph("TECHNIQUE", styles["Heading2"]))
            flow.append(
                Paragraph(
                    "Axial images were acquired with intravenous contrast. "
                    "Slice thickness 5 mm; reconstruction interval 5 mm.",
                    styles["Normal"],
                )
            )
            flow.append(Spacer(1, 12))

            flow.append(Paragraph("FINDINGS", styles["Heading2"]))
            for f in findings:
                flow.append(Paragraph(f, styles["Normal"]))
                flow.append(Spacer(1, 6))
            flow.append(Spacer(1, 12))

            flow.append(Paragraph("IMPRESSION", styles["Heading2"]))
            flow.append(Paragraph(impression, styles["Normal"]))
            flow.append(Spacer(1, 12))

            flow.append(Paragraph("CONCLUSION", styles["Heading2"]))
            flow.append(
                Paragraph(
                    "Recommend clinical correlation. " + impression,
                    styles["Normal"],
                )
            )

            doc.build(flow)
            return buf.getvalue()

        raw_bytes = self._build_pdf_with_fixed_time(
            fixed_timestamp=fixed_ts, build_fn=_build
        )

        text_chunks = [
            {
                "chunk_id": f"PACS-PDF-{idx + 1:03d}",
                "section": section,
                "text": text,
            }
            for idx, (section, text) in enumerate(
                [
                    ("CLINICAL_HISTORY", findings[0] if findings else ""),  # placeholder
                    ("FINDING", "; ".join(findings)),
                    ("IMPRESSION", impression),
                    ("CONCLUSION", impression),
                ]
            )
        ]
        # Re-key chunk_id with deterministic seq counter (cleaner).
        text_chunks = [
            {
                "chunk_id": f"PACS-PDF-p1-{idx + 1:03d}",
                "section": sec,
                "text": txt,
            }
            for idx, (sec, txt) in enumerate(
                [
                    ("CLINICAL_HISTORY", findings[0] if findings else ""),
                    ("FINDING", "; ".join(findings)),
                    ("IMPRESSION", impression),
                    ("CONCLUSION", impression),
                ]
            )
        ]

        return {
            "items": [],
            "text_chunks": text_chunks,
            "ref_snapshot_at": observed_at,
            "raw_bytes": raw_bytes,
            "summary": {
                "n_findings": n_findings,
                "is_abnormal": is_abnormal,
                "size_bytes": len(raw_bytes),
            },
        }


# ---------------------------------------------------------------------------
# FHIR R4 DiagnosticReport builder
# ---------------------------------------------------------------------------


class FhirPayloadBuilder:
    """Build a FHIR R4 DiagnosticReport Bundle with Observations."""

    def build(
        self,
        rng: random.Random,
        *,
        patient_id: str,
        accession_no: str,
        observed_at: datetime,
        items_pool: Sequence[Mapping[str, Any]],
        item_history: Dict[str, List[Dict[str, Any]]],
        anomaly_rate: float,
        inject_missing_value_rate: float,
        inject_unit_change_rate: float,
        inject_ref_drift_rate: float,
    ) -> Dict[str, Any]:
        ref_snapshot_at = observed_at
        n_items = rng.randint(2, min(5, len(items_pool)))
        sampled = rng.sample(list(items_pool), k=n_items)

        observations = []
        items_out: List[Dict[str, Any]] = []

        for idx, item in enumerate(sampled, start=1):
            is_abnormal = rng.random() < anomaly_rate
            abnormal_dir = rng.choice(["high", "low"]) if is_abnormal else None

            unit = str(item["unit"])
            ref_low = float(item["ref_low"])
            ref_high = float(item["ref_high"])

            if rng.random() < inject_unit_change_rate:
                alt = _alternate_unit(item.get("code", ""))
                if alt is not None and alt != unit:
                    unit = alt
            if rng.random() < inject_ref_drift_rate:
                if rng.random() < 0.5 and ref_low > 0:
                    ref_low = round(ref_low * rng.uniform(0.85, 0.95), 2)
                else:
                    ref_high = round(ref_high * rng.uniform(1.05, 1.15), 2)

            if is_abnormal:
                value = _abnormal_value(rng, {**item, "unit": unit}, abnormal_dir or "high")
            else:
                value = _gauss_clamp(
                    rng, float(item["mean"]), float(item["std"]), ref_low, ref_high
                )

            value_for_obs: Optional[float] = value
            if rng.random() < inject_missing_value_rate:
                value_for_obs = None

            obs_id = f"obs-{accession_no}-{idx:02d}"
            obs: Dict[str, Any] = {
                "resourceType": "Observation",
                "id": obs_id,
                "status": "final",
                "category": [
                    {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                "code": "laboratory",
                                "display": "Laboratory",
                            }
                        ]
                    }
                ],
                "code": {
                    "coding": [
                        {
                            "system": "http://loinc.org",
                            "code": str(item["code"]),
                            "display": str(item["name"]),
                        }
                    ],
                    "text": str(item["name"]),
                },
                "subject": {"reference": f"Patient/{patient_id}"},
                "effectiveDateTime": _format_fhir_ts(observed_at),
            }

            if value_for_obs is not None:
                obs["valueQuantity"] = {
                    "value": float(value_for_obs),
                    "unit": unit,
                    "system": "http://unitsofmeasure.org",
                    "code": unit,
                }
                if value_for_obs < ref_low:
                    interp_code = "L"
                elif value_for_obs > ref_high:
                    interp_code = "H"
                else:
                    interp_code = "N"
                obs["interpretation"] = [
                    {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                                "code": interp_code,
                            }
                        ]
                    }
                ]
            else:
                obs["dataAbsentReason"] = {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/data-absent-reason",
                            "code": "unknown",
                            "display": "Unknown",
                        }
                    ]
                }
                interp_code = "UNKNOWN"

            obs["referenceRange"] = [
                {
                    "low": {"value": ref_low, "unit": unit},
                    "high": {"value": ref_high, "unit": unit},
                }
            ]

            observations.append(obs)
            if value_for_obs is not None:
                items_out.append(
                    {
                        "name": str(item["name"]),
                        "code": str(item["code"]),
                        "value": float(value_for_obs),
                        "unit": unit,
                        "ref_low": float(ref_low),
                        "ref_high": float(ref_high),
                        "abnormal_flag": interp_code,
                    }
                )

        # DiagnosticReport resource — references Observations by id.
        diagnostic_report_id = accession_no
        diagnostic_report = {
            "resourceType": "DiagnosticReport",
            "id": diagnostic_report_id,
            "status": "final",
            "category": [
                {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                            "code": "LAB",
                            "display": "Laboratory",
                        }
                    ]
                }
            ],
            "code": {
                "coding": [
                    {
                        "system": "http://loinc.org",
                        "code": "11502-2",
                        "display": "Laboratory report",
                    }
                ],
                "text": "Laboratory Report",
            },
            "subject": {"reference": f"Patient/{patient_id}"},
            "effectiveDateTime": _format_fhir_ts(observed_at),
            "issued": _format_fhir_ts(observed_at),
            "performer": [{"display": "MCC Synth Lab"}],
            "result": [{"reference": f"Observation/{o['id']}"} for o in observations],
        }

        bundle = {
            "resourceType": "Bundle",
            "id": f"bundle-{accession_no}",
            "type": "collection",
            "timestamp": _format_fhir_ts(observed_at),
            "entry": [
                {"resource": diagnostic_report},
            ]
            + [{"resource": o} for o in observations],
        }

        # Append to per-patient history for change-point detection.
        for it in items_out:
            code = it["code"]
            item_history.setdefault(code, []).append(
                {
                    **it,
                    "observed_at": observed_at,
                    "ref_snapshot_at": ref_snapshot_at,
                    "__accession_no": accession_no,
                }
            )

        return {
            "items": items_out,
            "text_chunks": [],
            "ref_snapshot_at": ref_snapshot_at,
            "raw_dict": bundle,
            "summary": {
                "n_observations": len(observations),
                "n_entries": len(bundle["entry"]),
            },
        }


# ---------------------------------------------------------------------------
# Public singleton dispatch
# ---------------------------------------------------------------------------


HL7_BUILDER: Hl7PayloadBuilder = Hl7PayloadBuilder()
PDF_BUILDER: PacsPdfPayloadBuilder = PacsPdfPayloadBuilder()
FHIR_BUILDER: FhirPayloadBuilder = FhirPayloadBuilder()


__all__ = [
    "FHIR_BUILDER",
    "FhirPayloadBuilder",
    "HL7_BUILDER",
    "Hl7PayloadBuilder",
    "PDF_BUILDER",
    "PacsPdfPayloadBuilder",
    "SourceKind",
]