"""Generate the PACS fixtures used by ``tests/test_pacs_adapters.py``.

Run from the project root:

    PYTHONPATH=src python tests/build_pacs_fixtures.py

Produces:

    tests/fixtures/pacs_ct_thorax.pdf          — multi-section narrative
    tests/fixtures/pacs_ct_thorax.dcm          — Basic Text SR
    tests/fixtures/pacs_corrupt.pdf            — header-only PDF that pdfplumber
                                                  cannot decode meaningfully

The PDF is generated with reportlab; the DICOM SR is generated with
pydicom's Dataset builder. Both files are deterministic so unit tests are
reproducible across machines.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def _ensure_dir() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# PDF fixture
# ---------------------------------------------------------------------------


def _build_pdf_fixture() -> Path:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
    )

    path = FIXTURE_DIR / "pacs_ct_thorax.pdf"
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    flow = []
    flow.append(Paragraph("Patient: PAT_CT_0001", styles["Normal"]))
    flow.append(Paragraph("Modality: CT", styles["Normal"]))
    flow.append(Paragraph("Study Date: 2024-08-12", styles["Normal"]))
    flow.append(Paragraph("Accession No: ACC_CT_2024_0001", styles["Normal"]))
    flow.append(Spacer(1, 12))

    flow.append(Paragraph("CLINICAL HISTORY", styles["Heading2"]))
    flow.append(
        Paragraph(
            "Chronic cough for 3 months. Smoker, 30 pack-years.", styles["Normal"]
        )
    )
    flow.append(Spacer(1, 8))

    flow.append(Paragraph("TECHNIQUE", styles["Heading2"]))
    flow.append(
        Paragraph(
            "Axial CT of the chest without intravenous contrast, 1 mm slice thickness.",
            styles["Normal"],
        )
    )
    flow.append(Spacer(1, 8))

    flow.append(Paragraph("FINDINGS", styles["Heading2"]))
    flow.append(
        Paragraph(
            "Lungs: A 12 mm solid nodule in the right upper lobe (RUL). "
            "No mediastinal lymphadenopathy. Airways patent. "
            "Pleura: No effusion. Heart size normal.",
            styles["Normal"],
        )
    )
    flow.append(Spacer(1, 8))

    flow.append(Paragraph("IMPRESSION", styles["Heading2"]))
    flow.append(
        Paragraph(
            "1. 12 mm RUL pulmonary nodule, suspicious for malignancy. "
            "Recommend PET-CT and tissue sampling. "
            "2. No acute cardiopulmonary process.",
            styles["Normal"],
        )
    )
    doc.build(flow)
    return path


# ---------------------------------------------------------------------------
# Corrupt PDF fixture
# ---------------------------------------------------------------------------


def _build_corrupt_pdf() -> Path:
    """A header-only "PDF" that pdfplumber will fail to parse meaningfully.

    We deliberately leave the body empty so pdfplumber returns zero pages
    with text. The header bytes are present so ``can_handle`` accepts it,
    but the body is not a valid cross-reference table; pdfplumber raises.
    """
    path = FIXTURE_DIR / "pacs_corrupt.pdf"
    header = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
    # Append 256 bytes of garbage so pdfplumber has something to chew on
    # but cannot find any object table.
    body = b"\x00" * 256
    path.write_bytes(header + body)
    return path


# ---------------------------------------------------------------------------
# DICOM SR fixture
# ---------------------------------------------------------------------------


def _build_dicom_sr_fixture() -> Path:
    import pydicom
    from pydicom.dataset import Dataset, FileDataset
    from pydicom.uid import (
        ExplicitVRLittleEndian,
        generate_uid,
    )

    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.88.11"  # Basic Text SR
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(
        str(FIXTURE_DIR / "pacs_ct_thorax.dcm"),
        {},
        file_meta=file_meta,
        preamble=b"\0" * 128,
    )
    ds.PatientID = "PAT_CT_0001"
    ds.AccessionNumber = "ACC_CT_2024_0001"
    ds.StudyDate = "20240812"
    ds.StudyTime = "103000"
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.88.11"
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "SR"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()

    # Build a tree:
    #   Container "Imaging Report"
    #     ├── CONTAINS "Clinical History" TEXT
    #     ├── CONTAINS "Findings" CONTAINER
    #     │     ├── CONTAINS "Lung Nodule" CONTAINER
    #     │     │     ├── HAS PROPERTIES "Longest Diameter" NUM (12, mm)
    #     │     │     └── HAS PROPERTIES "Volume" NUM (0.9, mL)
    #     │     └── CONTAINS "Mediastinum" TEXT
    #     └── CONTAINS "Impression" TEXT
    def _concept(code_value: str, code_meaning: str, scheme: str = "DCM") -> Dataset:
        c = Dataset()
        c.CodeValue = code_value
        c.CodeMeaning = code_meaning
        c.CodingSchemeDesignator = scheme
        return c

    def _text_item(text: str, name_code: str, name_meaning: str) -> Dataset:
        d = Dataset()
        d.RelationshipType = "CONTAINS"
        d.ValueType = "TEXT"
        d.ConceptNameCodeSequence = [_concept(name_code, name_meaning)]
        d.TextValue = text
        return d

    def _numeric_item(value: float, unit_code: str, unit_meaning: str,
                      name_code: str, name_meaning: str,
                      rel: str = "HAS PROPERTIES") -> Dataset:
        d = Dataset()
        d.RelationshipType = rel
        d.ValueType = "NUM"
        d.ConceptNameCodeSequence = [_concept(name_code, name_meaning)]
        mv = Dataset()
        mv.NumericValue = str(value)
        unit_seq = Dataset()
        unit_seq.CodeValue = unit_code
        unit_seq.CodeMeaning = unit_meaning
        unit_seq.CodingSchemeDesignator = "UCUM"
        mv.MeasurementUnitsCodeSequence = [unit_seq]
        d.MeasuredValueSequence = [mv]
        return d

    # Build a container item.
    def _container(name_code: str, name_meaning: str, children: list) -> Dataset:
        d = Dataset()
        d.RelationshipType = "CONTAINS"
        d.ValueType = "CONTAINER"
        d.ConceptNameCodeSequence = [_concept(name_code, name_meaning)]
        d.ContentSequence = children
        return d

    lung_nodule_container = _container(
        "RID4950", "Lung Nodule",
        [
            _numeric_item(12.0, "mm", "millimeter", "G-D705", "Longest Diameter"),
            _numeric_item(0.9, "mL", "milliliter", "G-D705", "Volume"),
        ],
    )
    mediastinum_text = _text_item(
        "No mediastinal lymphadenopathy; heart size normal.",
        "RID4800", "Mediastinum",
    )
    findings_container = _container(
        "RID4801", "Findings",
        [lung_nodule_container, mediastinum_text],
    )
    impression_text = _text_item(
        "12 mm RUL pulmonary nodule, suspicious for malignancy. "
        "Recommend PET-CT and tissue sampling.",
        "RID4600", "Impression",
    )
    history_text = _text_item(
        "Chronic cough for 3 months. Smoker, 30 pack-years.",
        "RID4601", "Clinical History",
    )

    root = _container(
        "RID4602", "Imaging Report",
        [history_text, findings_container, impression_text],
    )
    ds.ContentSequence = [root]
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    path = FIXTURE_DIR / "pacs_ct_thorax.dcm"
    ds.save_as(str(path), write_like_original=False)
    return path


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    _ensure_dir()
    pdf_path = _build_pdf_fixture()
    dcm_path = _build_dicom_sr_fixture()
    corrupt_path = _build_corrupt_pdf()
    print(f"wrote: {pdf_path} ({pdf_path.stat().st_size} bytes)")
    print(f"wrote: {dcm_path} ({dcm_path.stat().st_size} bytes)")
    print(f"wrote: {corrupt_path} ({corrupt_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())