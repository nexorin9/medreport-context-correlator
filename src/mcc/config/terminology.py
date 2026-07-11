"""Default medical terminology dictionary for M2 query parsing (T18) and
synonym expansion (T19).

Scope
-----
* **Items / indicators**: LIS common lab items (中/英/缩写) + PACS common
  imaging descriptors (肺结节、磨玻璃影、肝功能指标 etc.).  Each entry
  has a canonical ``primary`` name and a list of synonyms ``syns``
  (case-insensitive matching; substring matching on the query side).
* **Units**: a flat set of canonical unit strings (used by T9 unit
  converter for fallback lookup).
* **Ref-range drift policy (T24)**: ``DEFAULT_DRIFT_POLICY_DICT`` and
  ``load_drift_policy`` so the RefRangeDriftDetector's severity knobs
  can be tuned from a project-root ``ref_range_drift_policy.yaml``.

Design constraints
------------------

* No runtime network — fully self-contained (defaults live in
  ``DEFAULT_TERMINOLOGY``; do not JSON-load on every call).
* Pure-data, no LLM calls.
* Stable serialization to JSON (used by T19 ``SynonymExpander`` and the
  default dict file under ``./src/mcc/config/terminology.json``).

This module is intentionally separate from ``mcc.config.settings`` —
that one carries deployment knobs; this one carries domain knowledge.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Domain data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TermEntry:
    """One canonical medical indicator and its synonyms."""

    primary: str
    syns: Tuple[str, ...] = field(default_factory=tuple)
    category: str = "lab"  # "lab" | "imaging" | "vital" | "other"
    unit_hint: Optional[str] = None

    def all_names(self) -> Tuple[str, ...]:
        return (self.primary, *self.syns)


# Default ≥60-entry terminology (中/英/缩写 + PACS descriptors).
# Each row is (primary, syns, category, unit_hint).
# Synonyms are matched lower-case; primary name is case-preserved for output.
_DEFAULT_TERMINOLOGY_RAW: Tuple[Tuple[str, Tuple[str, ...], str, Optional[str]], ...] = (
    # --- LIS 常见检验 ---
    ("空腹血糖", ("FPG", "Fasting Glucose", "Glucose, fasting", "GLU", "葡萄糖(空腹)", "空腹葡萄糖", "FBG"), "lab", "mmol/L"),
    ("糖化血红蛋白", ("HbA1c", "A1C", "GHb", "Glycated Hemoglobin", "糖化", "糖化血红蛋白A1c"), "lab", "%"),
    ("总胆固醇", ("TC", "Total Cholesterol", "Cholesterol, Total", "胆固醇"), "lab", "mmol/L"),
    ("甘油三酯", ("TG", "Triglycerides", "TRIG", "甘油三油酸酯"), "lab", "mmol/L"),
    ("高密度脂蛋白", ("HDL", "HDL-C", "HDL Cholesterol", "高密度脂蛋白胆固醇"), "lab", "mmol/L"),
    ("低密度脂蛋白", ("LDL", "LDL-C", "LDL Cholesterol", "低密度脂蛋白胆固醇"), "lab", "mmol/L"),
    ("肌酐", ("Cr", "Creatinine", "CREA", "Serum Creatinine", "血肌酐"), "lab", "μmol/L"),
    ("尿素氮", ("BUN", "Urea Nitrogen", "Blood Urea Nitrogen", "尿素"), "lab", "mmol/L"),
    ("尿酸", ("UA", "Uric Acid", "URIC", "血尿酸"), "lab", "μmol/L"),
    ("丙氨酸氨基转移酶", ("ALT", "GPT", "Alanine Aminotransferase", "谷丙转氨酶"), "lab", "U/L"),
    ("天门冬氨酸氨基转移酶", ("AST", "GOT", "Aspartate Aminotransferase", "谷草转氨酶"), "lab", "U/L"),
    ("总胆红素", ("TBil", "Total Bilirubin", "T-BIL", "TB", "总胆"), "lab", "μmol/L"),
    ("直接胆红素", ("DBil", "Direct Bilirubin", "D-BIL", "结合胆红素"), "lab", "μmol/L"),
    ("白蛋白", ("ALB", "Albumin", "Alb", "血清白蛋白"), "lab", "g/L"),
    ("总蛋白", ("TP", "Total Protein", "TPROT"), "lab", "g/L"),
    ("血红蛋白", ("Hb", "HGB", "Hemoglobin", "血色素"), "lab", "g/L"),
    ("白细胞", ("WBC", "White Blood Cell", "Leukocyte", "白细胞计数"), "lab", "10^9/L"),
    ("红细胞", ("RBC", "Red Blood Cell", "Erythrocyte", "红细胞计数"), "lab", "10^12/L"),
    ("血小板", ("PLT", "Platelet", "Plt", "血小板计数"), "lab", "10^9/L"),
    ("C反应蛋白", ("CRP", "C-Reactive Protein", "C-反应蛋白"), "lab", "mg/L"),
    ("促甲状腺激素", ("TSH", "Thyroid Stimulating Hormone", "甲状腺刺激激素"), "lab", "mIU/L"),
    ("游离三碘甲状腺原氨酸", ("FT3", "Free T3", "游离T3"), "lab", "pmol/L"),
    ("游离甲状腺素", ("FT4", "Free T4", "游离T4"), "lab", "pmol/L"),
    ("空腹胰岛素", ("FINS", "Fasting Insulin", "Insulin, fasting"), "lab", "μIU/mL"),
    ("血钾", ("K", "Potassium", "K+", "血清钾"), "lab", "mmol/L"),
    ("血钠", ("Na", "Sodium", "Na+", "血清钠"), "lab", "mmol/L"),
    ("血糖", ("GLU", "Glu", "Blood Glucose", "葡萄糖", "Blood Sugar"), "lab", "mmol/L"),
    # --- 影像描述词 ---
    ("肺结节", ("Lung Nodule", "Pulmonary Nodule", "lung nodule", "肺内结节", "肺部结节"), "imaging", "mm"),
    ("磨玻璃影", ("GGO", "Ground Glass Opacity", "ground-glass opacity", "ground glass", "磨玻璃密度影"), "imaging", None),
    ("结节大小", ("Nodule Size", "Longest Diameter", "结直径", "结节直径"), "imaging", "mm"),
    ("结节体积", ("Nodule Volume", "Tumor Volume", "肺结节体积"), "imaging", "mL"),
    ("肝脏大小", ("Liver Size", "Hepatic Size", "肝大小"), "imaging", "mm"),
    ("肝内占位", ("Hepatic Lesion", "Liver Lesion", "肝占位"), "imaging", None),
    ("门静脉宽度", ("Portal Vein Width", "PV Width", "门静脉内径"), "imaging", "mm"),
    ("脾脏大小", ("Spleen Size", "Splenic Size", "脾大小"), "imaging", "mm"),
    ("胸腔积液", ("Pleural Effusion", "胸水", "胸膜腔积液"), "imaging", None),
    ("心影大小", ("Cardiac Silhouette", "Heart Size", "心影"), "imaging", None),
    # --- 生命体征 ---
    ("体重", ("Weight", "Body Weight", "BW"), "vital", "kg"),
    ("身高", ("Height", "Body Height"), "vital", "cm"),
    ("BMI", ("Body Mass Index", "体质指数"), "vital", "kg/m²"),
    ("血压", ("BP", "Blood Pressure"), "vital", "mmHg"),
    ("收缩压", ("SBP", "Systolic BP", "Systolic Blood Pressure"), "vital", "mmHg"),
    ("舒张压", ("DBP", "Diastolic BP", "Diastolic Blood Pressure"), "vital", "mmHg"),
    ("心率", ("HR", "Heart Rate", "Pulse", "脉搏"), "vital", "bpm"),
    ("体温", ("BT", "Body Temperature", "T", "Temperature"), "vital", "℃"),
    ("呼吸频率", ("RR", "Respiratory Rate", "Respiration"), "vital", "次/分"),
    ("血氧饱和度", ("SpO2", "SaO2", "Oxygen Saturation", "氧饱和度"), "vital", "%"),
    # --- 中医 / 其他术语（保留扩展位） ---
    ("症状", ("Symptom", "Symptoms", "主诉"), "other", None),
    ("诊断", ("Diagnosis", "Dx", "Diagnoses"), "other", None),
    # --- 糖代谢扩展（≥60 spec 兜底） ---
    ("糖耐量试验", ("OGTT", "Oral Glucose Tolerance Test", "口服葡萄糖耐量试验", "葡萄糖耐量"), "lab", "mmol/L"),
    ("糖化白蛋白", ("GA", "Glycated Albumin"), "lab", "%"),
    ("C肽", ("C-Peptide", "Connecting Peptide", "C肽水平"), "lab", "ng/mL"),
    ("胰岛素抵抗指数", ("HOMA-IR", "Homeostatic Model Assessment", "胰岛素抵抗"), "lab", None),
    # --- 炎症 / 凝血扩展 ---
    ("降钙素原", ("PCT", "Procalcitonin"), "lab", "ng/mL"),
    ("血沉", ("ESR", "Erythrocyte Sedimentation Rate", "红细胞沉降率"), "lab", "mm/h"),
    ("D-二聚体", ("D-Dimer", "D-D", "D二聚体"), "lab", "mg/L"),
    ("国际标准化比值", ("INR", "International Normalized Ratio"), "lab", None),
    ("活化部分凝血活酶时间", ("APTT", "Activated Partial Thromboplastin Time"), "lab", "s"),
    ("凝血酶原时间", ("PT", "Prothrombin Time"), "lab", "s"),
    ("纤维蛋白原", ("FIB", "Fibrinogen"), "lab", "g/L"),
    # --- 心脏 / 影像扩展 ---
    ("心脏射血分数", ("LVEF", "Ejection Fraction", "EF", "射血分数", "左室射血分数"), "imaging", "%"),
    ("左室舒张末径", ("LVIDd", "LVEDD", "Left Ventricular End-Diastolic Diameter"), "imaging", "mm"),
    ("室间隔厚度", ("IVST", "Interventricular Septum Thickness", "IVS"), "imaging", "mm"),
    ("冠状动脉狭窄", ("Coronary Stenosis", "冠脉狭窄", "CAD"), "imaging", "%"),
    ("颈动脉斑块", ("Carotid Plaque", "颈动脉粥样硬化", "颈动脉内膜增厚"), "imaging", None),
)


def _build_default_terms() -> Tuple[TermEntry, ...]:
    out: List[TermEntry] = []
    for primary, syns, category, unit_hint in _DEFAULT_TERMINOLOGY_RAW:
        out.append(TermEntry(primary=primary, syns=syns, category=category, unit_hint=unit_hint))
    return tuple(out)


DEFAULT_TERMINOLOGY: Tuple[TermEntry, ...] = _build_default_terms()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def all_terms() -> Tuple[TermEntry, ...]:
    """Return the default terminology (immutable tuple)."""
    return DEFAULT_TERMINOLOGY


def canonical_names() -> Tuple[str, ...]:
    """All primary canonical names (used for terminology export)."""
    return tuple(t.primary for t in DEFAULT_TERMINOLOGY)


def lookup_by_name(name: str) -> Optional[TermEntry]:
    """Find an entry by canonical name (case-sensitive)."""
    if not name:
        return None
    for t in DEFAULT_TERMINOLOGY:
        if t.primary == name:
            return t
    return None


def build_synonym_map() -> Dict[str, str]:
    """Build a flat ``{lower-case-alias: canonical-primary}`` map.

    Used by T19 ``SynonymExpander``.  Multiple aliases collapse to the
    same canonical key; collision resolution prefers the longest input
    alias so that "FPG" doesn't shadow "Fasting Glucose" (lexicographic
    tie-break by longer key).

    The canonical primary name itself is included as a self-mapping so
    downstream code can blindly call ``expander.expand(primary_name)``
    without special-casing.
    """
    mapping: Dict[str, str] = {}
    for term in DEFAULT_TERMINOLOGY:
        # canonical name self-map (case-insensitive)
        mapping.setdefault(term.primary.lower(), term.primary)
        for syn in term.syns:
            key = syn.lower()
            if key in mapping:
                # Tie-break: longer key wins (more specific)
                if len(key) > len(mapping[key]):
                    mapping[key] = term.primary
            else:
                mapping[key] = term.primary
    return mapping


def default_units() -> FrozenSet[str]:
    """Canonical unit strings derived from terminology entries."""
    out = set()
    for term in DEFAULT_TERMINOLOGY:
        if term.unit_hint:
            out.add(term.unit_hint)
    return frozenset(out)


# ---------------------------------------------------------------------------
# JSON file loader (default path used by T19 settings)
# ---------------------------------------------------------------------------


def load_json_dict(path: str) -> List[dict]:
    """Load terminology overrides from JSON; return raw list[dict].

    Empty / missing file → empty list. The format expected is:

    .. code-block:: json

       [
         {"primary": "...", "syns": ["..."], "category": "lab", "unit_hint": "..."}
       ]

    Used by T19 SynonymExpander to layer user overrides on top of the
    built-in defaults.
    """
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    cleaned: List[dict] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        primary = row.get("primary")
        if not isinstance(primary, str) or not primary.strip():
            continue
        cleaned.append(
            {
                "primary": primary.strip(),
                "syns": tuple(s for s in (row.get("syns") or []) if isinstance(s, str)),
                "category": str(row.get("category") or "other"),
                "unit_hint": row.get("unit_hint"),
            }
        )
    return cleaned


# ---------------------------------------------------------------------------
# T24: reference-range drift policy loader
# ---------------------------------------------------------------------------


DEFAULT_DRIFT_POLICY_DICT: Dict[str, float] = {
    # Numeric severities consumed by ``mcc.diff.ref_range_drift.DriftPolicy``.
    # Keys here MUST match ``DriftPolicy`` field names exactly.
    "low_shift_severity": 4.0,
    "high_shift_severity": 4.0,
    "unit_shift_severity": 5.0,
    "dict_version_severity": 1.5,
    "bounds_grew_severity": 3.0,
    "bounds_shrunk_severity": 5.0,
    "severity_ceiling": 10.0,
    "magnitude_epsilon": 1e-6,
    "min_clip": 0.0,
}


def _coerce_policy_value(key: str, raw) -> float:
    """Coerce a YAML/JSON value into a float for ``DriftPolicy``.

    Booleans are coerced to 0.0/1.0; strings that parse as floats are
    accepted; everything else raises ``ValueError`` so a typo in the
    YAML does not silently disable the drift detector.
    """
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw)
        except ValueError as exc:
            raise ValueError(
                f"ref_range_drift_policy.{key} must be numeric, got {raw!r}"
            ) from exc
    raise ValueError(
        f"ref_range_drift_policy.{key} must be numeric, got {type(raw).__name__}"
    )


def load_drift_policy(path: Optional[str] = None) -> Dict[str, float]:
    """Load drift severity knobs from a YAML/JSON file.

    The file may be YAML or JSON; format is detected by extension
    (``.yaml`` / ``.yml`` → YAML via ``yaml.safe_load``; otherwise JSON).
    Missing or unreadable file → returns a copy of
    ``DEFAULT_DRIFT_POLICY_DICT``. Unknown keys are preserved (forward
    compatibility for future DriftPolicy fields) but only known keys are
    coerced — unknown keys keep their raw value (the drift policy dataclass
    will simply ignore them).

    Parameters
    ----------
    path:
        Absolute path to a YAML/JSON file. ``None`` or empty → defaults.

    Returns
    -------
    A ``dict`` suitable for ``DriftPolicy(**dict)``.
    """
    if not path or not os.path.exists(path):
        return dict(DEFAULT_DRIFT_POLICY_DICT)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return dict(DEFAULT_DRIFT_POLICY_DICT)

    if path.lower().endswith((".yaml", ".yml")):
        try:
            import yaml  # type: ignore
        except ImportError:
            # YAML not installed; fall back to defaults.
            return dict(DEFAULT_DRIFT_POLICY_DICT)
        try:
            data = yaml.safe_load(text) or {}
        except Exception:
            return dict(DEFAULT_DRIFT_POLICY_DICT)
    else:
        try:
            data = json.loads(text) or {}
        except json.JSONDecodeError:
            return dict(DEFAULT_DRIFT_POLICY_DICT)

    if not isinstance(data, dict):
        return dict(DEFAULT_DRIFT_POLICY_DICT)

    merged: Dict[str, float] = dict(DEFAULT_DRIFT_POLICY_DICT)
    for key, raw in data.items():
        if not isinstance(key, str):
            continue
        if key in DEFAULT_DRIFT_POLICY_DICT:
            try:
                merged[key] = _coerce_policy_value(key, raw)
            except ValueError:
                # Bad value → keep default for that key, do not crash.
                continue
        else:
            # Unknown key: keep raw value for forward compat (DriftPolicy
            # will silently drop it via dataclass init).
            try:
                merged[key] = float(raw)
            except (TypeError, ValueError):
                continue
    return merged


def build_drift_policy(path: Optional[str] = None):
    """Convenience helper: build a :class:`DriftPolicy` from YAML.

    Imports :class:`mcc.diff.ref_range_drift.DriftPolicy` lazily to avoid
    a circular import (``diff`` imports ``config`` symbols through the
    settings module; this helper is the only consumer that needs both).
    """
    from mcc.diff.ref_range_drift import DriftPolicy  # local import

    return DriftPolicy(**load_drift_policy(path))


__all__ = [
    "DEFAULT_DRIFT_POLICY_DICT",
    "DEFAULT_TERMINOLOGY",
    "TermEntry",
    "all_terms",
    "build_drift_policy",
    "build_synonym_map",
    "canonical_names",
    "default_units",
    "load_drift_policy",
    "load_json_dict",
    "lookup_by_name",
]