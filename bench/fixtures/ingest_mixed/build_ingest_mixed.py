"""Generator for ``bench/fixtures/ingest_mixed/`` (T17).

Produces **≥20** mixed-source reports that exercise every adapter wired into
``build_default_router``:

* 10 HL7 v2 ORU^R01 LIS messages  (LIS_HL7)
* 5  PACS PDF reports              (PACS_PDF)
* 3  FHIR R4 DiagnosticReport     (FHIR_DIAGNOSTIC_REPORT)
* 2  intentionally corrupted payloads (UNPARSED fallback)

Deterministic (fixed ``SEED``) so that test runs are reproducible. Writes
both the individual files and a top-level ``MANIFEST.json`` so the
e2e test fixture loader can assert no file is missing.

Not pytest-discovered (no ``test_`` prefix) — invoked by humans or the
e2e fixture loader when ``FORCE_REBUILD=1`` is set.
"""

from __future__ import annotations

import json
import random
from base64 import b64encode
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

OUT_DIR = Path(__file__).resolve().parent
SEED = 20240715

UTC = timezone.utc
PATIENT_ID = "P-MIXED-EXAMPLE"


# ---------------------------------------------------------------------------
# Report builders
# ---------------------------------------------------------------------------


def _aware(year: int, month: int, day: int, hour: int = 9, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _make_hl7_oru(idx: int, observed_at: datetime) -> str:
    """Generate one valid HL7 v2 ORU^R01 message."""
    acc = f"LIS-MIX-{idx:03d}"
    msg_id = f"MSG{idx:07d}"
    return (
        "MSH|^~\\&|LIS|HOSP_A|HIS|HOSP_A|"
        f"{observed_at.strftime('%Y%m%d%H%M%S')}"
        f"||ORU^R01|{msg_id}|P|2.5\r"
        f"PID|1||{PATIENT_ID}^^^HOSP_A^MR||MIXED^PATIENT\r"
        f"OBR|1||{acc}|GLU^GLUCOSE^L|||"
        f"{observed_at.strftime('%Y%m%d%H%M%S')}"
        "|||||||||DR.SMITH\r"
        f"OBX|1|NM|GLU^Glucose^L||5.{idx % 9}|mmol/L|3.9-6.1|N|||F\r"
        f"OBX|2|NM|HGB^Hemoglobin^L||1{20 + (idx % 30)}|g/L|120-160|N|||F\r"
        f"OBX|3|NM|WBC^White Blood Cells^L||{5 + (idx % 6)}.4|10*9/L|4.0-10.0|N|||F\r"
        f"NTE|1|L|Mixed-e2e sample {idx} for ingest e2e test.\r"
    )


def _make_pacs_pdf(idx: int, observed_at: datetime) -> bytes:
    """Generate a tiny PACS PDF (single page, IMPRESSION+FINDING sections)."""
    chunks: List[bytes] = [
        b"%PDF-1.4\n",
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n",
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n",
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]"
        b"/Contents 4 0 R/Resources<</Font<</F1<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>>>>>endobj\n",
        b"4 0 obj<</Length 220>>stream\n",
        b"BT /F1 12 Tf 50 800 Td (PACS Report - MIXED E2E) Tj ET\n",
        b"BT /F1 10 Tf 50 770 Td (Accession: PAC-MIX-"
        + f"{idx:03d}".encode()
        + b") Tj ET\n",
        b"BT /F1 10 Tf 50 740 Td (Patient: "
        + PATIENT_ID.encode()
        + b") Tj ET\n",
        b"BT /F1 10 Tf 50 710 Td (Observed: "
        + observed_at.isoformat().encode()
        + b") Tj ET\n",
        b"BT /F1 11 Tf 50 660 Td (FINDING) Tj ET\n",
        b"BT /F1 10 Tf 50 640 Td (Mixed-e2e PACS sample "
        + str(idx).encode()
        + b" finding text.) Tj ET\n",
        b"BT /F1 11 Tf 50 580 Td (IMPRESSION) Tj ET\n",
        b"BT /F1 10 Tf 50 560 Td (Mixed-e2e PACS sample "
        + str(idx).encode()
        + b" impression text.) Tj ET\n",
        b"endstream endobj\n",
        b"xref\n0 5\n",
        b"0000000000 65535 f \n",
        b"0000000009 00000 n \n",
        b"0000000054 00000 n \n",
        b"0000000099 00000 n \n",
        b"0000000252 00000 n \n",
        b"trailer<</Size 5/Root 1 0 R>>\n",
        b"startxref\n520\n%%EOF",
    ]
    return b"".join(chunks)


def _make_fhir_diagnostic(idx: int, observed_at: datetime) -> Dict[str, object]:
    """Generate one FHIR R4 DiagnosticReport JSON."""
    return {
        "resourceType": "DiagnosticReport",
        "id": f"fhir-mixed-{idx:03d}",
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
                    "code": "57021-8",
                    "display": "Comprehensive metabolic panel",
                }
            ],
            "text": "Mixed-E2E CMP",
        },
        "subject": {"reference": f"Patient/{PATIENT_ID}"},
        "effectiveDateTime": observed_at.isoformat(),
        "issued": (observed_at + timedelta(minutes=30)).isoformat(),
        "contained": [
            {
                "resourceType": "Observation",
                "id": f"obs-mix-{idx}-glu",
                "status": "final",
                "code": {
                    "coding": [
                        {
                            "system": "http://loinc.org",
                            "code": "2339-0",
                            "display": "Glucose [Mass/volume] in Blood",
                        }
                    ],
                    "text": "Glucose",
                },
                "valueQuantity": {
                    "value": 5.0 + (idx % 5) * 0.3,
                    "unit": "mmol/L",
                    "system": "http://unitsofmeasure.org",
                    "code": "mmol/L",
                },
                "referenceRange": [
                    {"low": {"value": 3.9, "unit": "mmol/L"}, "high": {"value": 6.1, "unit": "mmol/L"}},
                ],
            },
            {
                "resourceType": "Observation",
                "id": f"obs-mix-{idx}-na",
                "status": "final",
                "code": {
                    "coding": [
                        {
                            "system": "http://loinc.org",
                            "code": "2951-2",
                            "display": "Sodium [Moles/volume] in Serum or Plasma",
                        }
                    ],
                    "text": "Sodium",
                },
                "valueQuantity": {
                    "value": 135 + (idx % 6),
                    "unit": "mmol/L",
                    "system": "http://unitsofmeasure.org",
                    "code": "mmol/L",
                },
                "referenceRange": [
                    {"low": {"value": 135.0, "unit": "mmol/L"}, "high": {"value": 145.0, "unit": "mmol/L"}},
                ],
            },
        ],
    }


def _make_corrupted_pdf_bytes() -> bytes:
    """Intentionally corrupted PDF — neither valid nor decodable."""
    return b"%PDF-1.4 corrupted actually-not-a-pdf\xc3\x28\x00BINARY\xffJUNK"


def _make_garbage_binary() -> bytes:
    """Random-ish bytes with no structure ⇒ straight to UnparsedAdapter."""
    rng = random.Random(SEED)
    return bytes(rng.randint(0, 255) for _ in range(256))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def build_all() -> Dict[str, object]:
    """Materialize the fixture set on disk and return the manifest dict.

    Idempotent: re-running overwrites the same files.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    base = _aware(2023, 1, 5, 9, 0)
    manifest: Dict[str, object] = {
        "schema_version": 1,
        "seed": SEED,
        "patient_id": PATIENT_ID,
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "files": [],  # filled below
        "expectations": {
            "parsed_by_source_kind": {
                "LIS_HL7": 10,
                "PACS_PDF": 5,
                "FHIR_DIAGNOSTIC_REPORT": 3,
            },
            "unparsed_count": 2,
            "warnings_min": 2,
        },
    }

    files: List[Dict[str, object]] = []

    # 10 HL7 ORU
    for i in range(1, 11):
        ts = base + timedelta(days=i * 7 + rng.randint(0, 3))
        path = OUT_DIR / f"hl7_oru_mix_{i:03d}.hl7"
        path.write_text(_make_hl7_oru(i, ts), encoding="utf-8")
        files.append(
            {
                "path": path.name,
                "source_kind": "LIS_HL7",
                "observed_at": ts.isoformat(),
                "corrupt": False,
                "size_bytes": path.stat().st_size,
            }
        )

    # 5 PACS PDF
    for i in range(1, 6):
        ts = base + timedelta(days=i * 30 + rng.randint(0, 5))
        path = OUT_DIR / f"pacs_pdf_mix_{i:03d}.pdf"
        path.write_bytes(_make_pacs_pdf(i, ts))
        files.append(
            {
                "path": path.name,
                "source_kind": "PACS_PDF",
                "observed_at": ts.isoformat(),
                "corrupt": False,
                "size_bytes": path.stat().st_size,
            }
        )

    # 3 FHIR R4 DiagnosticReport
    for i in range(1, 4):
        ts = base + timedelta(days=i * 60 + rng.randint(0, 4))
        path = OUT_DIR / f"fhir_dr_mix_{i:03d}.json"
        path.write_text(
            json.dumps(_make_fhir_diagnostic(i, ts), ensure_ascii=False),
            encoding="utf-8",
        )
        files.append(
            {
                "path": path.name,
                "source_kind": "FHIR_DIAGNOSTIC_REPORT",
                "observed_at": ts.isoformat(),
                "corrupt": False,
                "size_bytes": path.stat().st_size,
            }
        )

    # 2 intentionally corrupted payloads
    bad_pdf_path = OUT_DIR / "corrupt_pdf_mix.bin"
    bad_pdf_path.write_bytes(_make_corrupted_pdf_bytes())
    files.append(
        {
            "path": bad_pdf_path.name,
            "source_kind": "UNPARSED",
            "observed_at": (base + timedelta(days=200)).isoformat(),
            "corrupt": True,
            "expected_reason_excerpt": "%PDF-1.4 corrupted",
            "size_bytes": bad_pdf_path.stat().st_size,
        }
    )
    bad_bin_path = OUT_DIR / "corrupt_binary_mix.bin"
    bad_bin_path.write_bytes(_make_garbage_binary())
    files.append(
        {
            "path": bad_bin_path.name,
            "source_kind": "UNPARSED",
            "observed_at": (base + timedelta(days=210)).isoformat(),
            "corrupt": True,
            "expected_reason_excerpt": None,
            "size_bytes": bad_bin_path.stat().st_size,
        }
    )

    manifest["files"] = files
    manifest["total_files"] = len(files)

    (OUT_DIR / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    manifest = build_all()
    print(f"Wrote {manifest['total_files']} fixture files to {OUT_DIR}/")
    print(f"  expectations: {manifest['expectations']}")
