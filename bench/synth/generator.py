"""Synthetic report generator for MCC benchmarks (T36).

Produces three report formats in roughly the configured distribution
(default LIS 60% / PACS 25% / FHIR 15%) over a configurable number of
synthetic patients and years, with deterministic seeding.

Ground-truth annotation
-----------------------

For each consecutive pair of reports for the same patient the generator
records the ``expected_diff_points`` that :class:`mcc.diff.diff_point_detector.DiffPointDetector`
*should* detect (abnormal-flag transitions, ref-range drift, unit
conversions, missing values, …). For each patient's per-item time series
the generator also records ``expected_change_points`` (statistical trend
inflection events) so T21's :class:`mcc.diff.change_point_detector.ChangePointDetector`
can be regression-tested.

These annotations are written **per-file** as ``<report>.expected.json``
sidecars and **per-patient** as ``<patient>/ground_truth.json`` aggregates
so downstream :class:`mcc.diff.coverage.DiffCoverageScorer` can pick
whichever shape is convenient.

Determinism
-----------

A single :class:`random.Random` instance is used per ``generate()`` call
so identical ``(seed, n_patients, n_years, type_dist, anomaly_rate)``
produce byte-identical outputs across machines.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from bench.synth.payloads import (
    FHIR_BUILDER,
    HL7_BUILDER,
    PDF_BUILDER,
    SourceKind,
)


# ---------------------------------------------------------------------------
# Public data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpectedDiffPoint:
    """One ground-truth annotation that the diff engine should emit.

    Mirrors the shape of :class:`mcc.diff.models.DiffPoint` so the scorer
    (T26) can pair predicted and expected records by ``(item_name,
    prev_accession_no, curr_accession_no)``.
    """

    item_name: str
    prev_value: Optional[float]
    curr_value: Optional[float]
    prev_unit: Optional[str]
    curr_unit: Optional[str]
    delta: Optional[float]
    value_axis: Optional[str]
    abnormal_flag_change: str  # e.g. "N->H", "N->L", "" (no flag change)
    prev_ref_low: Optional[float]
    prev_ref_high: Optional[float]
    curr_ref_low: Optional[float]
    curr_ref_high: Optional[float]
    prev_accession_no: str
    curr_accession_no: str
    expected_status: str  # OK / MISSING / UNEQUAL_UNITS / UNEQUAL_REFS / DEGRADED
    is_abnormal_now: bool
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


@dataclass(frozen=True)
class ExpectedChangePoint:
    """One expected statistical change-point in a per-patient per-item series."""

    item_name: str
    at_time: datetime
    magnitude: float
    method: str  # "pelt" / "zscore" / "bocpd"
    evidence_accession_no: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_name": self.item_name,
            "at_time": self.at_time.isoformat(),
            "magnitude": self.magnitude,
            "method": self.method,
            "evidence_accession_no": self.evidence_accession_no,
        }


@dataclass(frozen=True)
class SynthReport:
    """One generated report — wraps file payload + ground-truth metadata.

    ``relative_path`` is the file path **inside** the dataset root
    (e.g. ``patient_P0001/report_0003.hl7``).
    """

    patient_id: str
    accession_no: str
    source_kind: SourceKind
    observed_at: datetime
    relative_path: Path
    expected_diff_points: List[ExpectedDiffPoint] = field(default_factory=list)
    expected_change_points: List[ExpectedChangePoint] = field(default_factory=list)
    payload_summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationConfig:
    """Configuration for :class:`SynthReportGenerator`."""

    n_patients: int = 5
    n_years: int = 6
    # Default distribution sums to 1.0; values are weights, not probabilities.
    type_dist: Dict[str, float] = field(
        default_factory=lambda: {"lis": 0.60, "pacs": 0.25, "fhir": 0.15}
    )
    anomaly_rate: float = 0.30  # probability that *any* item in a report is abnormal
    seed: int = 20240715
    # Average interval between reports for one patient, in days.
    # Default 60 days gives ~6 reports per year → ~36 reports per patient for n_years=6.
    avg_interval_days: int = 60
    reports_per_patient_jitter: float = 0.25  # ±25% multiplicative variation
    # Whether to inject occasional unit/ref-range changes (drives T9/T24 tests).
    inject_unit_change_rate: float = 0.05
    inject_ref_drift_rate: float = 0.05
    inject_missing_value_rate: float = 0.03
    # When True, write a sidecar ``<report>.expected.json`` for each report.
    write_per_report_sidecars: bool = True


@dataclass
class SynthDataset:
    """Top-level result of :meth:`SynthReportGenerator.generate`."""

    out_dir: Path
    config: GenerationConfig
    reports: List[SynthReport] = field(default_factory=list)
    patients: List[str] = field(default_factory=list)
    manifest_path: Optional[Path] = None

    @property
    def report_count(self) -> int:
        return len(self.reports)

    @property
    def total_expected_diff_points(self) -> int:
        return sum(len(r.expected_diff_points) for r in self.reports)

    @property
    def total_expected_change_points(self) -> int:
        return sum(len(r.expected_change_points) for r in self.reports)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


# A small panel of common LIS items with realistic ranges. The generator
# picks from this list per report to keep things varied.
_LIS_ITEMS: List[Dict[str, Any]] = [
    {
        "code": "GLU",
        "name": "空腹血糖",
        "unit": "mmol/L",
        "ref_low": 3.9,
        "ref_high": 6.1,
        "mean": 5.6,
        "std": 0.8,
    },
    {
        "code": "HbA1c",
        "name": "糖化血红蛋白",
        "unit": "%",
        "ref_low": 4.0,
        "ref_high": 6.0,
        "mean": 5.8,
        "std": 0.6,
    },
    {
        "code": "ALT",
        "name": "丙氨酸氨基转移酶",
        "unit": "U/L",
        "ref_low": 7.0,
        "ref_high": 40.0,
        "mean": 22.0,
        "std": 8.0,
    },
    {
        "code": "AST",
        "name": "天门冬氨酸氨基转移酶",
        "unit": "U/L",
        "ref_low": 13.0,
        "ref_high": 35.0,
        "mean": 20.0,
        "std": 6.0,
    },
    {
        "code": "Cr",
        "name": "肌酐",
        "unit": "umol/L",
        "ref_low": 53.0,
        "ref_high": 115.0,
        "mean": 80.0,
        "std": 12.0,
    },
    {
        "code": "BUN",
        "name": "尿素氮",
        "unit": "mmol/L",
        "ref_low": 2.5,
        "ref_high": 7.1,
        "mean": 4.8,
        "std": 1.0,
    },
    {
        "code": "TC",
        "name": "总胆固醇",
        "unit": "mmol/L",
        "ref_low": 2.8,
        "ref_high": 5.7,
        "mean": 4.6,
        "std": 0.7,
    },
    {
        "code": "TG",
        "name": "甘油三酯",
        "unit": "mmol/L",
        "ref_low": 0.4,
        "ref_high": 1.7,
        "mean": 1.3,
        "std": 0.5,
    },
    {
        "code": "HGB",
        "name": "血红蛋白",
        "unit": "g/L",
        "ref_low": 130.0,
        "ref_high": 175.0,
        "mean": 145.0,
        "std": 12.0,
    },
    {
        "code": "WBC",
        "name": "白细胞计数",
        "unit": "10^9/L",
        "ref_low": 4.0,
        "ref_high": 10.0,
        "mean": 6.5,
        "std": 1.4,
    },
    {
        "code": "PLT",
        "name": "血小板计数",
        "unit": "10^9/L",
        "ref_low": 125.0,
        "ref_high": 350.0,
        "mean": 220.0,
        "std": 50.0,
    },
]


_PACS_FINDINGS: List[str] = [
    "右肺上叶可见一磨玻璃结节，直径约 8 mm，边界清晰。",
    "肝实质内未见明显占位性病变。",
    "胆囊大小正常，壁不厚，腔内未见结石影。",
    "双肾形态、大小正常，肾盂、肾盏无扩张。",
    "纵隔窗示双侧肺门对称，纵隔内未见肿大淋巴结。",
    "左侧胸腔可见少量游离气体影，考虑术后改变。",
    "骨窗示胸椎椎体信号均匀，未见异常信号影。",
    "腹膜后未见肿大淋巴结。",
    "甲状腺左叶可见一低回声结节，大小约 6×7 mm。",
    "肝内胆管未见扩张，胆总管内径正常。",
]


_PACS_IMPRESSIONS_NORMAL: List[str] = [
    "未见明显急性异常。",
    "影像学表现符合正常范围，建议随访。",
    "未见明显占位性病变，建议结合临床。",
]


_PACS_IMPRESSIONS_ABNORMAL: List[str] = [
    "右肺上叶磨玻璃结节 (8 mm)，建议 3 个月后低剂量 CT 随访。",
    "肝功能影像学未见急性异常，但建议结合肝功能实验室检查。",
    "甲状腺左叶低回声结节 (TI-RADS 3 类)，建议半年后复查。",
    "腹膜后小淋巴结 (短径 7 mm)，考虑反应性增生可能。",
]


# Public — exposed so downstream tests can introspect them.
PUBLIC_LIS_ITEMS = _LIS_ITEMS


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class SynthReportGenerator:
    """Deterministic synthetic-report generator used by M6 benchmarks.

    Parameters
    ----------
    config:
        A :class:`GenerationConfig`. The generator does not mutate it.
    """

    def __init__(self, config: GenerationConfig) -> None:
        self.config = config
        # Validate type_dist.
        if not config.type_dist:
            raise ValueError("type_dist must be a non-empty mapping")
        total = sum(config.type_dist.values())
        if total <= 0:
            raise ValueError("type_dist weights must sum to a positive number")
        if any(v < 0 for v in config.type_dist.values()):
            raise ValueError("type_dist weights must be non-negative")
        self._normalized_type_dist: Dict[str, float] = {
            k: v / total for k, v in config.type_dist.items()
        }
        # RNG lives on the instance; do not share state across calls.
        self._rng = random.Random(config.seed)

    # -- public API --------------------------------------------------------

    def generate(self, out_dir: Path) -> SynthDataset:
        """Generate every patient's reports under ``out_dir``.

        Returns
        -------
        :class:`SynthDataset`
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        dataset = SynthDataset(out_dir=out_dir, config=self.config)

        for i in range(self.config.n_patients):
            patient_id = f"P{i + 1:04d}"
            dataset.patients.append(patient_id)
            self._generate_patient(patient_id, out_dir, dataset)

        dataset.manifest_path = self._write_top_level_manifest(dataset)
        return dataset

    # -- per-patient -------------------------------------------------------

    def _generate_patient(
        self,
        patient_id: str,
        out_dir: Path,
        dataset: SynthDataset,
    ) -> None:
        patient_dir = out_dir / f"patient_{patient_id}"
        patient_dir.mkdir(exist_ok=True)

        n_reports = self._sample_report_count()
        # Spread the start time evenly over the past n_years.
        now = datetime.now(tz=timezone.utc).replace(microsecond=0)
        # Anchor at the start of the year (so dates are reproducible).
        anchor = now.replace(month=1, day=1, hour=9, minute=0, second=0) - timedelta(
            days=self.config.n_years * 365
        )

        # Per-patient item time series for change-point detection.
        item_history: Dict[str, List[Dict[str, Any]]] = {}

        prev_report_meta: Optional[Dict[str, Any]] = None
        prev_obs_at: Optional[datetime] = None

        for r_idx in range(n_reports):
            obs_at = self._sample_observed_at(anchor, prev_obs_at, n_reports, r_idx)
            source_kind = self._pick_source_kind()
            accession_no = f"{source_kind.value}-{patient_id}-{r_idx + 1:04d}"

            # Generate the payload — lab values for LIS, narrative for PACS,
            # structured observations for FHIR.
            payload_data = self._build_payload(
                patient_id, accession_no, obs_at, source_kind, item_history
            )

            # Pick out the file extension that matches the source kind.
            ext = self._extension_for(source_kind)
            rel_path = Path(f"patient_{patient_id}") / f"report_{r_idx + 1:04d}{ext}"
            abs_path = out_dir / rel_path
            self._write_payload(abs_path, payload_data, source_kind)

            # Compute expected_diff_points vs prev report for same patient.
            expected_diff = self._compute_expected_diff_points(
                source_kind=source_kind,
                accession_no=accession_no,
                curr_items=payload_data["items"],
                curr_meta={
                    "accession_no": accession_no,
                    "observed_at": obs_at,
                    "items": payload_data["items"],
                    "ref_snapshot_at": payload_data["ref_snapshot_at"],
                },
                prev_meta=prev_report_meta,
            )

            # Compute expected_change_points for time-series items.
            expected_change = self._compute_expected_change_points(
                item_history=item_history,
                accession_no=accession_no,
            )

            synth = SynthReport(
                patient_id=patient_id,
                accession_no=accession_no,
                source_kind=source_kind,
                observed_at=obs_at,
                relative_path=rel_path,
                expected_diff_points=expected_diff,
                expected_change_points=expected_change,
                payload_summary=payload_data.get("summary", {}),
            )
            dataset.reports.append(synth)

            if self.config.write_per_report_sidecars:
                self._write_sidecar(out_dir, synth)

            prev_report_meta = {
                "accession_no": accession_no,
                "observed_at": obs_at,
                "items": payload_data["items"],
                "ref_snapshot_at": payload_data["ref_snapshot_at"],
                "source_kind": source_kind,
            }
            prev_obs_at = obs_at

        # Per-patient ground truth aggregate.
        self._write_patient_ground_truth(patient_dir, patient_id, dataset)

    # -- payload construction ---------------------------------------------

    def _build_payload(
        self,
        patient_id: str,
        accession_no: str,
        obs_at: datetime,
        source_kind: SourceKind,
        item_history: Dict[str, List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """Build the in-memory payload data for a single report.

        Returns a dict with at least ``items`` (list of dicts), ``text_chunks``
        (list of dicts), and ``ref_snapshot_at`` (datetime). The payload
        builder selected by ``source_kind`` returns the wire-format bytes.
        """
        if source_kind is SourceKind.LIS_HL7:
            return HL7_BUILDER.build(
                self._rng,
                patient_id=patient_id,
                accession_no=accession_no,
                observed_at=obs_at,
                items_pool=_LIS_ITEMS,
                item_history=item_history,
                anomaly_rate=self.config.anomaly_rate,
                inject_missing_value_rate=self.config.inject_missing_value_rate,
                inject_unit_change_rate=self.config.inject_unit_change_rate,
                inject_ref_drift_rate=self.config.inject_ref_drift_rate,
            )
        if source_kind is SourceKind.PACS_PDF:
            return PDF_BUILDER.build(
                self._rng,
                patient_id=patient_id,
                accession_no=accession_no,
                observed_at=obs_at,
                findings_pool=_PACS_FINDINGS,
                impressions_normal=_PACS_IMPRESSIONS_NORMAL,
                impressions_abnormal=_PACS_IMPRESSIONS_ABNORMAL,
                anomaly_rate=self.config.anomaly_rate,
            )
        if source_kind is SourceKind.FHIR_DIAGNOSTIC_REPORT:
            return FHIR_BUILDER.build(
                self._rng,
                patient_id=patient_id,
                accession_no=accession_no,
                observed_at=obs_at,
                items_pool=_LIS_ITEMS,
                item_history=item_history,
                anomaly_rate=self.config.anomaly_rate,
                inject_missing_value_rate=self.config.inject_missing_value_rate,
                inject_unit_change_rate=self.config.inject_unit_change_rate,
                inject_ref_drift_rate=self.config.inject_ref_drift_rate,
            )
        raise ValueError(f"Unsupported source_kind for synth: {source_kind}")

    # -- sampling helpers --------------------------------------------------

    def _sample_report_count(self) -> int:
        n_years = max(1, self.config.n_years)
        baseline = max(1, round(365 / max(1, self.config.avg_interval_days)))
        expected = baseline * n_years
        jitter = self._rng.uniform(
            1 - self.config.reports_per_patient_jitter,
            1 + self.config.reports_per_patient_jitter,
        )
        return max(1, int(round(expected * jitter)))

    def _sample_observed_at(
        self,
        anchor: datetime,
        prev_obs_at: Optional[datetime],
        total: int,
        idx: int,
    ) -> datetime:
        if total <= 0:
            return anchor
        # Even spread, then jittered by ±20% of avg_interval_days.
        frac = (idx + 0.5) / total
        spread_days = frac * self.config.n_years * 365
        jitter_days = self._rng.uniform(
            -self.config.avg_interval_days * 0.20,
            self.config.avg_interval_days * 0.20,
        )
        base = anchor + timedelta(days=spread_days + jitter_days)
        # Force 09:00:00 UTC for reproducibility.
        return base.replace(hour=9, minute=0, second=0, microsecond=0)

    def _pick_source_kind(self) -> SourceKind:
        keys = list(self._normalized_type_dist.keys())
        weights = [self._normalized_type_dist[k] for k in keys]
        choice = self._rng.choices(keys, weights=weights, k=1)[0]
        if choice == "lis":
            return SourceKind.LIS_HL7
        if choice == "pacs":
            return SourceKind.PACS_PDF
        if choice == "fhir":
            return SourceKind.FHIR_DIAGNOSTIC_REPORT
        raise ValueError(f"Unknown type_dist key {choice!r}; expected lis/pacs/fhir")

    @staticmethod
    def _extension_for(sk: SourceKind) -> str:
        return {
            SourceKind.LIS_HL7: ".hl7",
            SourceKind.PACS_PDF: ".pdf",
            SourceKind.FHIR_DIAGNOSTIC_REPORT: ".fhir.json",
        }[sk]

    # -- expected diff computation ----------------------------------------

    @staticmethod
    def _abnormal_flag_for(value: Optional[float], lo: Optional[float], hi: Optional[float]) -> str:
        if value is None:
            return "UNKNOWN"
        if lo is not None and value < lo:
            return "L"
        if hi is not None and value > hi:
            return "H"
        return "N"

    @staticmethod
    def _values_changed_status(
        prev_items: Sequence[Dict[str, Any]],
        curr_items: Sequence[Dict[str, Any]],
    ) -> List[ExpectedDiffPoint]:
        """Pair items by ``code`` across consecutive reports and emit diff points.

        This is the ground-truth mirror of
        :class:`mcc.diff.diff_point_detector.DiffPointDetector`'s behavior.
        """
        prev_by_code = {it["code"]: it for it in prev_items if it.get("code")}
        curr_by_code = {it["code"]: it for it in curr_items if it.get("code")}

        points: List[ExpectedDiffPoint] = []
        all_codes = sorted(set(prev_by_code) | set(curr_by_code))
        for code in all_codes:
            prev_it = prev_by_code.get(code)
            curr_it = curr_by_code.get(code)
            if prev_it is None or curr_it is None:
                # Missing-side: emits a MISSING diff point if the other side exists.
                only_it = curr_it or prev_it
                if only_it is None:
                    continue
                points.append(
                    ExpectedDiffPoint(
                        item_name=only_it.get("name") or code,
                        prev_value=prev_it["value"] if prev_it else None,
                        curr_value=curr_it["value"] if curr_it else None,
                        prev_unit=prev_it.get("unit") if prev_it else None,
                        curr_unit=curr_it.get("unit") if curr_it else None,
                        delta=None,
                        value_axis=only_it.get("unit"),
                        abnormal_flag_change="",
                        prev_ref_low=prev_it.get("ref_low") if prev_it else None,
                        prev_ref_high=prev_it.get("ref_high") if prev_it else None,
                        curr_ref_low=curr_it.get("ref_low") if curr_it else None,
                        curr_ref_high=curr_it.get("ref_high") if curr_it else None,
                        prev_accession_no=prev_it.get("__accession_no", "") if prev_it else "",
                        curr_accession_no=curr_it.get("__accession_no", "") if curr_it else "",
                        expected_status="MISSING",
                        is_abnormal_now=False,
                        notes="value missing on one side",
                    )
                )
                continue
            pv = prev_it.get("value")
            cv = curr_it.get("value")
            pu = prev_it.get("unit")
            cu = curr_it.get("unit")
            # If units differ, status is UNEQUAL_UNITS and delta is None.
            if pu and cu and pu != cu:
                points.append(
                    ExpectedDiffPoint(
                        item_name=curr_it.get("name") or code,
                        prev_value=pv,
                        curr_value=cv,
                        prev_unit=pu,
                        curr_unit=cu,
                        delta=None,
                        value_axis=None,
                        abnormal_flag_change="",
                        prev_ref_low=prev_it.get("ref_low"),
                        prev_ref_high=prev_it.get("ref_high"),
                        curr_ref_low=curr_it.get("ref_low"),
                        curr_ref_high=curr_it.get("ref_high"),
                        prev_accession_no=prev_it.get("__accession_no", ""),
                        curr_accession_no=curr_it.get("__accession_no", ""),
                        expected_status="UNEQUAL_UNITS",
                        is_abnormal_now=False,
                        notes="unit changed between reports",
                    )
                )
                continue
            # Ref-range drift.
            if (prev_it.get("ref_low") != curr_it.get("ref_low")) or (
                prev_it.get("ref_high") != curr_it.get("ref_high")
            ):
                points.append(
                    ExpectedDiffPoint(
                        item_name=curr_it.get("name") or code,
                        prev_value=pv,
                        curr_value=cv,
                        prev_unit=pu,
                        curr_unit=cu,
                        delta=(cv - pv) if (pv is not None and cv is not None) else None,
                        value_axis=cu,
                        abnormal_flag_change=(
                            SynthReportGenerator._flag_change(prev_it, curr_it)
                        ),
                        prev_ref_low=prev_it.get("ref_low"),
                        prev_ref_high=prev_it.get("ref_high"),
                        curr_ref_low=curr_it.get("ref_low"),
                        curr_ref_high=curr_it.get("ref_high"),
                        prev_accession_no=prev_it.get("__accession_no", ""),
                        curr_accession_no=curr_it.get("__accession_no", ""),
                        expected_status="UNEQUAL_REFS",
                        is_abnormal_now=(
                            SynthReportGenerator._abnormal_flag_for(
                                cv, curr_it.get("ref_low"), curr_it.get("ref_high")
                            )
                            != "N"
                        ),
                        notes="ref range drifted between reports",
                    )
                )
                continue
            delta = (cv - pv) if (pv is not None and cv is not None) else None
            flag_change = SynthReportGenerator._flag_change(prev_it, curr_it)
            is_abn_now = (
                SynthReportGenerator._abnormal_flag_for(
                    cv, curr_it.get("ref_low"), curr_it.get("ref_high")
                )
                != "N"
            )
            points.append(
                ExpectedDiffPoint(
                    item_name=curr_it.get("name") or code,
                    prev_value=pv,
                    curr_value=cv,
                    prev_unit=pu,
                    curr_unit=cu,
                    delta=delta,
                    value_axis=cu,
                    abnormal_flag_change=flag_change,
                    prev_ref_low=prev_it.get("ref_low"),
                    prev_ref_high=prev_it.get("ref_high"),
                    curr_ref_low=curr_it.get("ref_low"),
                    curr_ref_high=curr_it.get("ref_high"),
                    prev_accession_no=prev_it.get("__accession_no", ""),
                    curr_accession_no=curr_it.get("__accession_no", ""),
                    expected_status="OK",
                    is_abnormal_now=is_abn_now,
                    notes="",
                )
            )
        return points

    @staticmethod
    def _flag_change(prev_it: Dict[str, Any], curr_it: Dict[str, Any]) -> str:
        pv = prev_it.get("value")
        cv = curr_it.get("value")
        lo = curr_it.get("ref_low")
        hi = curr_it.get("ref_high")
        prev_flag = SynthReportGenerator._abnormal_flag_for(
            pv, prev_it.get("ref_low"), prev_it.get("ref_high")
        )
        curr_flag = SynthReportGenerator._abnormal_flag_for(cv, lo, hi)
        if prev_flag == curr_flag:
            return ""
        return f"{prev_flag}->{curr_flag}"

    def _compute_expected_diff_points(
        self,
        *,
        source_kind: SourceKind,
        accession_no: str,
        curr_items: Sequence[Dict[str, Any]],
        curr_meta: Dict[str, Any],
        prev_meta: Optional[Dict[str, Any]],
    ) -> List[ExpectedDiffPoint]:
        # Stamp the current report's accession_no onto each item for
        # evidence-preservation downstream.
        for it in curr_items:
            it.setdefault("__accession_no", accession_no)

        if prev_meta is None:
            # First report of the patient — no comparison baseline, but we
            # still emit OK-status diff points so the scorer counts "this is
            # the only report so far".
            points: List[ExpectedDiffPoint] = []
            for it in curr_items:
                points.append(
                    ExpectedDiffPoint(
                        item_name=it.get("name") or it.get("code", ""),
                        prev_value=None,
                        curr_value=it.get("value"),
                        prev_unit=None,
                        curr_unit=it.get("unit"),
                        delta=None,
                        value_axis=it.get("unit"),
                        abnormal_flag_change="",
                        prev_ref_low=None,
                        prev_ref_high=None,
                        curr_ref_low=it.get("ref_low"),
                        curr_ref_high=it.get("ref_high"),
                        prev_accession_no="",
                        curr_accession_no=accession_no,
                        expected_status="MISSING",
                        is_abnormal_now=(
                            self._abnormal_flag_for(
                                it.get("value"), it.get("ref_low"), it.get("ref_high")
                            )
                            != "N"
                        ),
                        notes="first report of patient — no baseline",
                    )
                )
            return points

        prev_items = prev_meta["items"]
        # Carry over prev accession_no when stamping.
        for it in prev_items:
            it.setdefault("__accession_no", prev_meta["accession_no"])
        return self._values_changed_status(prev_items, curr_items)

    def _compute_expected_change_points(
        self,
        *,
        item_history: Mapping[str, List[Dict[str, Any]]],
        accession_no: str,
    ) -> List[ExpectedChangePoint]:
        """Sliding-window Z-score change-point detection on numeric items.

        A point is considered a change-point when its magnitude (|x - mean|)
        exceeds 2 * std of the trailing 5 prior values, mirroring the
        sliding-window fallback used by T21's ChangePointDetector.
        """
        out: List[ExpectedChangePoint] = []
        for code, history in item_history.items():
            if len(history) < 6:
                continue
            current = history[-1]
            prior = history[-6:-1]
            values = [h["value"] for h in prior if h.get("value") is not None]
            if len(values) < 4:
                continue
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / len(values)
            std = variance ** 0.5
            if std <= 0:
                continue
            cv = current.get("value")
            if cv is None:
                continue
            magnitude = abs(cv - mean) / std
            if magnitude >= 2.0:
                out.append(
                    ExpectedChangePoint(
                        item_name=current.get("name") or code,
                        at_time=current["observed_at"],
                        magnitude=float(magnitude),
                        method="zscore",
                        evidence_accession_no=accession_no,
                    )
                )
        return out

    # -- writers -----------------------------------------------------------

    def _write_payload(
        self,
        path: Path,
        payload_data: Dict[str, Any],
        source_kind: SourceKind,
    ) -> None:
        if source_kind is SourceKind.LIS_HL7:
            path.write_text(payload_data["raw_text"], encoding="utf-8")
        elif source_kind is SourceKind.PACS_PDF:
            path.write_bytes(payload_data["raw_bytes"])
        elif source_kind is SourceKind.FHIR_DIAGNOSTIC_REPORT:
            path.write_text(
                json.dumps(payload_data["raw_dict"], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            raise ValueError(f"Cannot write payload for source_kind={source_kind}")

    def _write_sidecar(self, out_dir: Path, synth: SynthReport) -> Path:
        side_path = out_dir / synth.relative_path.with_suffix(
            synth.relative_path.suffix + ".expected.json"
        )
        payload = {
            "schema_version": 1,
            "patient_id": synth.patient_id,
            "accession_no": synth.accession_no,
            "source_kind": synth.source_kind.value,
            "observed_at": synth.observed_at.isoformat(),
            "expected_diff_points": [p.to_dict() for p in synth.expected_diff_points],
            "expected_change_points": [p.to_dict() for p in synth.expected_change_points],
            "payload_summary": synth.payload_summary,
        }
        side_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return side_path

    def _write_patient_ground_truth(
        self,
        patient_dir: Path,
        patient_id: str,
        dataset: SynthDataset,
    ) -> Path:
        gt = {
            "schema_version": 1,
            "patient_id": patient_id,
            "config": asdict(self.config),
            "reports": [
                {
                    "accession_no": r.accession_no,
                    "source_kind": r.source_kind.value,
                    "observed_at": r.observed_at.isoformat(),
                    "relative_path": str(r.relative_path),
                    "expected_diff_points": [p.to_dict() for p in r.expected_diff_points],
                    "expected_change_points": [p.to_dict() for p in r.expected_change_points],
                }
                for r in dataset.reports
                if r.patient_id == patient_id
            ],
        }
        out_path = patient_dir / "ground_truth.json"
        out_path.write_text(
            json.dumps(gt, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out_path

    def _write_top_level_manifest(self, dataset: SynthDataset) -> Path:
        # Deterministic timestamp — derived from the seed so identical seeds
        # produce byte-identical manifests. Format mirrors ISO-8601 UTC.
        seed = self.config.seed
        # Use the seed as seconds-since-epoch offset from 2024-01-01 UTC so
        # the timestamp is stable but still recognizable as a date.
        epoch = datetime(2024, 1, 1, tzinfo=timezone.utc)
        deterministic_ts = epoch + timedelta(seconds=int(seed) % (365 * 24 * 3600))
        manifest = {
            "schema_version": 1,
            "generated_at": deterministic_ts.isoformat(),
            "config": asdict(self.config),
            "summary": {
                "n_patients": len(dataset.patients),
                "report_count": dataset.report_count,
                "total_expected_diff_points": dataset.total_expected_diff_points,
                "total_expected_change_points": dataset.total_expected_change_points,
                "source_kind_distribution": self._source_kind_distribution(dataset),
            },
            "patients": [
                {
                    "patient_id": pid,
                    "report_count": sum(
                        1 for r in dataset.reports if r.patient_id == pid
                    ),
                    "relative_dir": f"patient_{pid}/",
                }
                for pid in dataset.patients
            ],
            "reports": [
                {
                    "patient_id": r.patient_id,
                    "accession_no": r.accession_no,
                    "source_kind": r.source_kind.value,
                    "observed_at": r.observed_at.isoformat(),
                    "relative_path": str(r.relative_path),
                    "expected_diff_point_count": len(r.expected_diff_points),
                    "expected_change_point_count": len(r.expected_change_points),
                }
                for r in dataset.reports
            ],
        }
        out_path = dataset.out_dir / "MANIFEST.json"
        out_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out_path

    @staticmethod
    def _source_kind_distribution(dataset: SynthDataset) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for r in dataset.reports:
            counts[r.source_kind.value] = counts.get(r.source_kind.value, 0) + 1
        return counts


__all__ = [
    "ExpectedChangePoint",
    "ExpectedDiffPoint",
    "GenerationConfig",
    "SynthDataset",
    "SynthReport",
    "SynthReportGenerator",
    "PUBLIC_LIS_ITEMS",
]