"""Lightweight unit-conversion table for the most common LIS / PACS item axes.

This module is intentionally small and explicit — we refuse to invent
conversion factors for axes we don't recognize. When a ``prev``/``curr``
pair surfaces with mismatched units and no axis mapping, the diff detector
flags ``status=UNEQUAL_UNITS`` instead of silently fabricating a delta.

Conventions
-----------

* Every entry is keyed by the *substance* (e.g. ``"glucose"``) NOT by the
  human-readable item name. The substance is selected at detection time
  from a small mapping (``SUBSTANCE_HINTS``).
* ``factor`` is the multiplicative conversion from ``base_unit`` to the
  alternate unit. So 1 mmol/L glucose = 18.0182 mg/dL → factor ``mg/dL``.
* Conversion is **multiplicative only**; we do NOT model temperature
  offsets here (those would need a non-linear affine transform).

Coverage today: glucose, total protein, cholesterol, creatinine,
triglycerides, urea, uric acid, bilirubin, hemoglobin. Extend this table
in-place as more items surface; do NOT grow it by reading free text from
upstream reports — that's audit-hostile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class UnitAxis:
    """A bidirectional unit-conversion axis between two unit strings."""

    substance: str
    base_unit: str           # canonical unit the delta is computed on
    other_unit: str          # alternate unit the system may receive
    factor: float            # 1 * base_unit = factor * other_unit
    item_name_hint: str      # human-readable hint (Chinese), e.g. '葡萄糖'
    item_name_en: str        # English hint, e.g. 'Glucose'


# ---------------------------------------------------------------------------
# Substance hints — used by DiffPointDetector to pick the axis for an
# item whose name matches one of the hints (case-insensitive substring).
# ---------------------------------------------------------------------------


SUBSTANCE_HINTS: dict[str, str] = {
    # Chinese
    "葡萄糖": "glucose",
    "空腹血糖": "glucose",
    "糖化血红蛋白": "hba1c_percent",
    "胆固醇": "cholesterol",
    "总胆固醇": "cholesterol",
    "甘油三酯": "triglycerides",
    "肌酐": "creatinine",
    "尿素": "urea",
    "尿酸": "uric_acid",
    "总蛋白": "total_protein",
    "白蛋白": "albumin",
    "总胆红素": "bilirubin",
    # English
    "glucose": "glucose",
    "fpg": "glucose",
    "hba1c": "hba1c_percent",
    "cholesterol": "cholesterol",
    "triglyceride": "triglycerides",
    "creatinine": "creatinine",
    "urea": "urea",
    "uric acid": "uric_acid",
    "total protein": "total_protein",
    "albumin": "albumin",
    "bilirubin": "bilirubin",
    "hemoglobin": "hemoglobin",
}


# ---------------------------------------------------------------------------
# Conversion axes (closed table; extend in-place when adding substances)
# ---------------------------------------------------------------------------


# 1 mmol/L of glucose ≈ 18.0182 mg/dL  →  1 mmol/L * 18.0182 = mg/dL
GLUCOSE = UnitAxis(
    substance="glucose",
    base_unit="mmol/L",
    other_unit="mg/dL",
    factor=18.0182,
    item_name_hint="葡萄糖",
    item_name_en="Glucose",
)

CHOLESTEROL = UnitAxis(
    substance="cholesterol",
    base_unit="mmol/L",
    other_unit="mg/dL",
    factor=38.67,
    item_name_hint="胆固醇",
    item_name_en="Cholesterol",
)

TRIGLYCERIDES = UnitAxis(
    substance="triglycerides",
    base_unit="mmol/L",
    other_unit="mg/dL",
    factor=88.57,
    item_name_hint="甘油三酯",
    item_name_en="Triglycerides",
)

CREATININE = UnitAxis(
    substance="creatinine",
    base_unit="μmol/L",
    other_unit="mg/dL",
    factor=88.4,
    item_name_hint="肌酐",
    item_name_en="Creatinine",
)

UREA = UnitAxis(
    substance="urea",
    base_unit="mmol/L",
    other_unit="mg/dL",
    factor=2.8,
    item_name_hint="尿素",
    item_name_en="Urea",
)

URIC_ACID = UnitAxis(
    substance="uric_acid",
    base_unit="μmol/L",
    other_unit="mg/dL",
    factor=59.48,
    item_name_hint="尿酸",
    item_name_en="Uric acid",
)

TOTAL_PROTEIN = UnitAxis(
    substance="total_protein",
    base_unit="g/L",
    other_unit="g/dL",
    factor=0.1,
    item_name_hint="总蛋白",
    item_name_en="Total protein",
)

ALBUMIN = UnitAxis(
    substance="albumin",
    base_unit="g/L",
    other_unit="g/dL",
    factor=0.1,
    item_name_hint="白蛋白",
    item_name_en="Albumin",
)

BILIRUBIN = UnitAxis(
    substance="bilirubin",
    base_unit="μmol/L",
    other_unit="mg/dL",
    factor=17.1,
    item_name_hint="总胆红素",
    item_name_en="Total bilirubin",
)


AXES: dict[str, UnitAxis] = {
    axis.substance: axis
    for axis in (
        GLUCOSE,
        CHOLESTEROL,
        TRIGLYCERIDES,
        CREATININE,
        UREA,
        URIC_ACID,
        TOTAL_PROTEIN,
        ALBUMIN,
        BILIRUBIN,
    )
}


# Axes whose base unit is already a percentage; cross-system different unit
# not modeled here (would need a different shape).
HBA1C_PERCENT = UnitAxis(
    substance="hba1c_percent",
    base_unit="%",
    other_unit="%",
    factor=1.0,
    item_name_hint="糖化血红蛋白",
    item_name_en="HbA1c",
)
AXES[HBA1C_PERCENT.substance] = HBA1C_PERCENT


# Hemoglobin (g/L ↔ g/dL, mirrors total-protein convention).
HEMOGLOBIN = UnitAxis(
    substance="hemoglobin",
    base_unit="g/L",
    other_unit="g/dL",
    factor=0.1,
    item_name_hint="血红蛋白",
    item_name_en="Hemoglobin",
)
AXES[HEMOGLOBIN.substance] = HEMOGLOBIN


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def identify_substance(item_name: str, item_code: Optional[str] = None) -> Optional[str]:
    """Return the substance key (e.g. ``"glucose"``) or ``None`` if unknown.

    Matching order:
      1. explicit code prefix (e.g. ``"GLU"`` → glucose) — kept as a small
         offline map; we DO NOT do LOINC lookups here.
      2. case-insensitive substring against ``SUBSTANCE_HINTS``.

    Unknown substances are signalled with ``None`` so the caller can flag
    ``UNEQUAL_UNITS`` rather than fabricate.
    """
    if not item_name and not item_code:
        return None
    if item_code:
        code_upper = item_code.upper()
        if code_upper in {"GLU", "FPG", "BG"}:
            return "glucose"
        if code_upper in {"TC", "CHO"}:
            return "cholesterol"
        if code_upper in {"TG"}:
            return "triglycerides"
        if code_upper in {"CR", "CREA"}:
            return "creatinine"
        if code_upper in {"BUN", "UREA"}:
            return "urea"
        if code_upper in {"UA"}:
            return "uric_acid"
        if code_upper in {"TP"}:
            return "total_protein"
        if code_upper in {"ALB"}:
            return "albumin"
        if code_upper in {"TBIL"}:
            return "bilirubin"
        if code_upper in {"HBA1C", "A1C"}:
            return "hba1c_percent"
        if code_upper in {"HGB", "HB"}:
            return "hemoglobin"
    if item_name:
        name_lower = item_name.lower()
        for hint, substance in SUBSTANCE_HINTS.items():
            if hint.lower() in name_lower:
                return substance
    return None


def axis_for(substance: str) -> Optional[UnitAxis]:
    """Return the :class:`UnitAxis` for a given substance or ``None``."""
    return AXES.get(substance)


def convert_to_base(value: float, unit: str, axis: UnitAxis) -> tuple[float, str]:
    """Convert ``value`` expressed in ``unit`` to ``axis.base_unit``.

    ``axis.factor`` is defined as ``other_unit / base_unit`` — i.e.
    ``1 base_unit == factor other_unit``. Therefore converting a value
    *from* ``other_unit`` *to* ``base_unit`` is a division by ``factor``,
    not a multiplication.

    Returns ``(converted_value, base_unit)``. When ``unit`` already matches
    ``axis.base_unit``, the value is returned unchanged. When ``unit``
    matches ``axis.other_unit``, the value is divided by ``axis.factor``.
    Otherwise the value is returned unchanged and the caller (the diff
    detector) is expected to flag ``UNEQUAL_UNITS``.
    """
    if unit is None:
        return value, axis.base_unit
    if unit == axis.base_unit:
        return value, axis.base_unit
    if unit == axis.other_unit:
        return value / axis.factor, axis.base_unit
    return value, axis.base_unit  # caller will see mismatch and flag


__all__ = [
    "AXES",
    "SUBSTANCE_HINTS",
    "UnitAxis",
    "axis_for",
    "convert_to_base",
    "identify_substance",
]
