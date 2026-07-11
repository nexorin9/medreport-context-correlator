"""Adapter package — concrete ``AbstractReportAdapter`` subclasses.

One module per upstream source kind (HL7 v2, PACS PDF/RTF/DICOM-SR, FHIR R4).
Each module owns its own constants, fixtures, and unit tests under
``tests/``. The router auto-discovers adapters via ``can_handle``; nothing
in this package needs explicit registration beyond importing the class
into the ingest pipeline (see ``build_default_router`` in
``src/mcc/ingest/__init__.py``).
"""

from __future__ import annotations

from .fhir_diagnostic import FhirDiagnosticAdapter, FhirDocumentReferenceAdapter
from .hl7_oru import Hl7OruAdapter
from .pacs_dicom_sr import PacsDicomSRAdapter
from .pacs_pdf import PacsPdfAdapter
from .pacs_rtf import PacsRtfAdapter

__all__ = [
    "FhirDiagnosticAdapter",
    "FhirDocumentReferenceAdapter",
    "Hl7OruAdapter",
    "PacsDicomSRAdapter",
    "PacsPdfAdapter",
    "PacsRtfAdapter",
]
