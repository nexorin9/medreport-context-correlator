"""MedReport Context Correlator (MCC).

Long-context semantic retrieval and cross-year comparison engine for
patient LIS / PACS / RIS / EMR reports. Designed for hospital deployments
where medical reports arrive from heterogeneous sources and clinicians need
defensible, auditable, evidence-linked answers to natural-language queries
that span years of a patient's history.

Design pillars (enforced throughout the codebase):

* Strict source separation — adapters per source kind (HL7 / PACS PDF /
  PACS DICOM SR / FHIR R4 / RIS text / UNPARSED fallback). Unparseable
  payloads are kept verbatim in ``unparsed_items``; we never invent values.
* Reference-range honesty — every Report carries its own ``ref_snapshot_at``
  so historical abnormal flags reflect the dictionary that was in force
  at observation time, not today's.
* Audit-first — every query, every LLM call, every clinician override is
  appended to a SM3 hash-chained ``AuditEvent`` log; the evidence package
  is exportable for inspection / 飞检.
* Degraded mode — when the LLM endpoint is unreachable, the rule channel
  (DiffPointDetector + keyword recall) still produces a useful answer
  flagged ``degraded=true`` so the clinician knows provenance.
* Disclaimer / watermark — every LLM-generated summary carries
  ``ai_summary=true`` plus a non-diagnostic disclaimer that cannot be
  silently bypassed by future code paths.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]