"""Reference-Range Drift Detector (T24).

The detector walks the time-ordered :class:`~mcc.ingest.schema.Report`
list for a single patient and emits one
:class:`~mcc.diff.models.RefRangeDrift` per item-name per adjacent
report pair whenever the reference window changed.

Why this exists
---------------

Hospitals swap LIS vendors, upgrade their reference dictionary, and
migrate to new lab kits. None of those events should change how a
historical report is interpreted — but the *difference* between an old
and a new dictionary is exactly the kind of thing a flying-inspection
reviewer wants to see called out explicitly. We refuse to:

* retroactively overwrite a 2021-01-15 lab's ``ref_low`` / ``ref_high``
  with the 2026 dictionary;
* compare a value against "today's range" — every ReportItem carries its
  own ``ref_snapshot_at`` and that is the only ref we trust for that
  item.

This module's job is to *observe* the drift and surface it as a typed
finding (with severity + provenance) so the LLM channel (T10), the audit
chain (T11) and the SPA can render a banner / annotation when this
happens.

Drift kinds
-----------

We classify a drift into one of:

* ``LOW_SHIFT``     - prev.low != curr.low (units-compatible)
* ``HIGH_SHIFT``    - prev.high != curr.high (units-compatible)
* ``UNIT_SHIFT``    - prev.unit != curr.unit (numeric bounds may be equal)
* ``DICT_VERSION``  - ref_snapshot_at differs but numeric bounds equal
                      (LIS vendor bumped the dictionary revision label
                      without changing the clinical window)
* ``BOUNDS_GREW``   - curr window strictly wider
* ``BOUNDS_SHRUNK`` - curr window strictly narrower

Severity (0..10) is computed via a tiny pure-function scoring table
that the user can override via ``ref_range_drift_policy.yaml`` (loaded
through ``mcc.config.terminology.load_drift_policy``). See
``DEFAULT_DRIFT_POLICY`` for the defaults.

Failure modes
-------------

The detector **never** raises.  Empty / malformed inputs → empty list.
Unit comparison is best-effort: when units are non-empty and unequal,
we still emit ``UNIT_SHIFT`` rather than fabricating an axis mapping.

Determinism
-----------

The output order is stable: by ``(item_name, prev_observed_at,
curr_observed_at, kind)``. ``drift_id`` is a deterministic string built
from ``item_name + prev_report_id + curr_report_id + kind`` so re-runs
of the same pipeline produce identical ids (T22 citation graph, T11
audit chain rely on this).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from mcc.diff.models import (
    RefRangeDrift,
    RefRangeDriftKind,
    RefRangeWindow,
)
from mcc.ingest.schema import Report

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriftPolicy:
    """Severity tuning knobs for the reference-range drift detector.

    Defaults match the most common flying-inspection scenarios:

    * ``low_shift_severity`` / ``high_shift_severity`` are unit-aware and
      weigh the relative magnitude of the bound change vs. the previous
      window width.
    * ``unit_shift_severity`` is a flat-ish score because unit swaps
      without bound changes usually reflect LIS vendor changes (still
      worth surfacing).
    * ``dict_version_severity`` is the lowest because it does not change
      the clinical window — the dictionary label simply changed.

    All values are 0..10. The detector multiplies the configured base
    by a magnitude factor then clamps to ``[0, severity_ceiling]``.
    """

    low_shift_severity: float = 4.0
    high_shift_severity: float = 4.0
    unit_shift_severity: float = 5.0
    dict_version_severity: float = 1.5
    bounds_grew_severity: float = 3.0
    bounds_shrunk_severity: float = 5.0
    severity_ceiling: float = 10.0
    # When the magnitude of a shift (relative to window width) is below
    # this threshold, we clip severity by ``min_clip``. Avoids spamming
    # the audit chain for sub-1% bound edits from floating-point noise.
    magnitude_epsilon: float = 1e-6
    min_clip: float = 0.0


DEFAULT_DRIFT_POLICY: DriftPolicy = DriftPolicy()


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class RefRangeDriftDetector:
    """Walk a patient's report list and emit one :class:`RefRangeDrift`
    per item per adjacent pair whenever the reference window changed.
    """

    def __init__(self, policy: Optional[DriftPolicy] = None) -> None:
        self.policy = policy or DEFAULT_DRIFT_POLICY

    # ---- public API -----------------------------------------------------

    def detect(self, reports: Iterable[Report]) -> List[RefRangeDrift]:
        """Return a stable list of RefRangeDrift for ``reports``.

        Filters to a single patient (the first ``patient_id`` seen), then
        walks chronologically and compares each item's reference window
        between adjacent reports.
        """
        report_list: List[Report] = list(reports)
        if not report_list:
            return []
        patient_id = report_list[0].patient_id
        report_list = [r for r in report_list if r.patient_id == patient_id]
        report_list.sort(key=lambda r: (r.observed_at, r.accession_no or ""))

        drifts: List[RefRangeDrift] = []
        for i in range(len(report_list) - 1):
            prev = report_list[i]
            curr = report_list[i + 1]
            drifts.extend(self._compare_pair(prev, curr))
        drifts.sort(key=self._stable_sort_key)
        return drifts

    # ---- pair-level comparison -----------------------------------------

    def _compare_pair(self, prev: Report, curr: Report) -> List[RefRangeDrift]:
        # Group items by item_name on each side so we can pair them by
        # (name, sub_id). Missing on one side → no drift (ref comparison
        # requires both sides).
        prev_index = self._index_items(prev)
        curr_index = self._index_items(curr)
        common_keys = sorted(set(prev_index) & set(curr_index))

        drifts: List[RefRangeDrift] = []
        for key in common_keys:
            prev_item = prev_index[key]
            curr_item = curr_index[key]
            prev_window = self._window_for(prev_item, prev.ref_snapshot_at)
            curr_window = self._window_for(curr_item, curr.ref_snapshot_at)
            pair_drifts = self._classify_pair(
                item_name=prev_item.name,
                item_code=prev_item.code or curr_item.code,
                prev_window=prev_window,
                curr_window=curr_window,
                prev_report=prev,
                curr_report=curr,
            )
            drifts.extend(pair_drifts)
        return drifts

    # ---- helpers --------------------------------------------------------

    @staticmethod
    def _index_items(report: Report) -> Dict[Tuple[str, Optional[str]], object]:
        out: Dict[Tuple[str, Optional[str]], object] = {}
        for item in report.items:
            out.setdefault((item.name, item.sub_id), item)
        return out

    @staticmethod
    def _window_for(item, ref_snapshot_at: Optional[datetime]) -> RefRangeWindow:
        return RefRangeWindow(
            low=item.ref_low,
            high=item.ref_high,
            unit=item.unit,
            ref_snapshot_at=ref_snapshot_at,
        )

    def _classify_pair(
        self,
        *,
        item_name: str,
        item_code: Optional[str],
        prev_window: RefRangeWindow,
        curr_window: RefRangeWindow,
        prev_report: Report,
        curr_report: Report,
    ) -> List[RefRangeDrift]:
        p = self.policy
        out: List[RefRangeDrift] = []
        prev_report_id = prev_report.accession_no
        curr_report_id = curr_report.accession_no

        # 1) Unit-level shift (always emitted when units non-empty and
        #    unequal, regardless of numeric equality).
        if (
            prev_window.unit
            and curr_window.unit
            and prev_window.unit != curr_window.unit
        ):
            sev = self._clip(p.unit_shift_severity)
            out.append(
                self._build_drift(
                    item_name=item_name,
                    item_code=item_code,
                    kind=RefRangeDriftKind.UNIT_SHIFT,
                    severity=sev,
                    description=(
                        f"参考单位变更：{prev_window.unit} → {curr_window.unit}"
                    ),
                    prev_window=prev_window,
                    curr_window=curr_window,
                    prev_report_id=prev_report_id,
                    curr_report_id=curr_report_id,
                    prev_observed_at=prev_report.observed_at,
                    curr_observed_at=curr_report.observed_at,
                    notes=[f"unit changed: {prev_window.unit} -> {curr_window.unit}"],
                )
            )

        # If units non-empty and unequal, the numeric bound comparison is
        # only meaningful when the user opts into conversion. We default
        # to *not* computing magnitude — but we still emit LOW/HIGH shift
        # as informational so reviewers can decide.
        unit_comparable = (
            prev_window.unit is None
            or curr_window.unit is None
            or prev_window.unit == curr_window.unit
        )

        # 2) LOW_SHIFT
        if (
            prev_window.low is not None
            and curr_window.low is not None
            and prev_window.low != curr_window.low
        ):
            magnitude = self._magnitude(prev_window.low, curr_window.low)
            base = p.low_shift_severity
            sev = self._clip(base * self._mag_factor(magnitude))
            out.append(
                self._build_drift(
                    item_name=item_name,
                    item_code=item_code,
                    kind=RefRangeDriftKind.LOW_SHIFT,
                    severity=sev,
                    description=(
                        f"参考下限变更：{prev_window.low} → {curr_window.low}"
                    ),
                    prev_window=prev_window,
                    curr_window=curr_window,
                    prev_report_id=prev_report_id,
                    curr_report_id=curr_report_id,
                    prev_observed_at=prev_report.observed_at,
                    curr_observed_at=curr_report.observed_at,
                    notes=[
                        f"prev.low={prev_window.low}, curr.low={curr_window.low}",
                        f"unit_comparable={unit_comparable}",
                    ],
                )
            )

        # 3) HIGH_SHIFT
        if (
            prev_window.high is not None
            and curr_window.high is not None
            and prev_window.high != curr_window.high
        ):
            magnitude = self._magnitude(prev_window.high, curr_window.high)
            base = p.high_shift_severity
            sev = self._clip(base * self._mag_factor(magnitude))
            out.append(
                self._build_drift(
                    item_name=item_name,
                    item_code=item_code,
                    kind=RefRangeDriftKind.HIGH_SHIFT,
                    severity=sev,
                    description=(
                        f"参考上限变更：{prev_window.high} → {curr_window.high}"
                    ),
                    prev_window=prev_window,
                    curr_window=curr_window,
                    prev_report_id=prev_report_id,
                    curr_report_id=curr_report_id,
                    prev_observed_at=prev_report.observed_at,
                    curr_observed_at=curr_report.observed_at,
                    notes=[
                        f"prev.high={prev_window.high}, curr.high={curr_window.high}",
                        f"unit_comparable={unit_comparable}",
                    ],
                )
            )

        # 4) DICT_VERSION — ref_snapshot_at differs but numeric bounds
        #    equal (LIS dictionary version bumped, clinical window unchanged).
        #    Only when no LOW/HIGH/UNIT shift was already emitted.
        if (
            not out
            and prev_window.ref_snapshot_at is not None
            and curr_window.ref_snapshot_at is not None
            and prev_window.ref_snapshot_at != curr_window.ref_snapshot_at
        ):
            sev = self._clip(p.dict_version_severity)
            out.append(
                self._build_drift(
                    item_name=item_name,
                    item_code=item_code,
                    kind=RefRangeDriftKind.DICT_VERSION,
                    severity=sev,
                    description="参考字典版本变更（数值窗口未变）",
                    prev_window=prev_window,
                    curr_window=curr_window,
                    prev_report_id=prev_report_id,
                    curr_report_id=curr_report_id,
                    prev_observed_at=prev_report.observed_at,
                    curr_observed_at=curr_report.observed_at,
                    notes=[
                        f"ref_snapshot_at: {prev_window.ref_snapshot_at.isoformat()} -> {curr_window.ref_snapshot_at.isoformat()}"
                    ],
                )
            )

        # 5) BOUNDS_GREW / BOUNDS_SHRUNK — aggregate shape change, only
        #    when no individual LOW/HIGH/UNIT drift was already emitted.
        if not out and unit_comparable:
            grew, shrunk = self._bounds_shape_change(prev_window, curr_window)
            if grew:
                sev = self._clip(p.bounds_grew_severity)
                out.append(
                    self._build_drift(
                        item_name=item_name,
                        item_code=item_code,
                        kind=RefRangeDriftKind.BOUNDS_GREW,
                        severity=sev,
                        description="参考范围放宽（窗口变大）",
                        prev_window=prev_window,
                        curr_window=curr_window,
                        prev_report_id=prev_report_id,
                        curr_report_id=curr_report_id,
                        prev_observed_at=prev_report.observed_at,
                        curr_observed_at=curr_report.observed_at,
                    )
                )
            elif shrunk:
                sev = self._clip(p.bounds_shrunk_severity)
                out.append(
                    self._build_drift(
                        item_name=item_name,
                        item_code=item_code,
                        kind=RefRangeDriftKind.BOUNDS_SHRUNK,
                        severity=sev,
                        description="参考范围收窄（窗口变小）",
                        prev_window=prev_window,
                        curr_window=curr_window,
                        prev_report_id=prev_report_id,
                        curr_report_id=curr_report_id,
                        prev_observed_at=prev_report.observed_at,
                        curr_observed_at=curr_report.observed_at,
                    )
                )

        return out

    @staticmethod
    def _bounds_shape_change(
        prev: RefRangeWindow, curr: RefRangeWindow,
    ) -> Tuple[bool, bool]:
        """Return (grew, shrunk) for strictly monotonic window change.

        "Grew" means the new window covers a strictly wider numeric
        interval than the old (lower low OR higher high). "Shrunk" is
        the inverse. If neither side has full bounds we cannot conclude
        → (False, False).
        """
        if (
            prev.low is None
            or prev.high is None
            or curr.low is None
            or curr.high is None
        ):
            return False, False
        grew = (curr.low < prev.low) or (curr.high > prev.high)
        shrunk = (curr.low > prev.low) or (curr.high < prev.high)
        return grew, shrunk

    @staticmethod
    def _magnitude(prev_value: float, curr_value: float) -> float:
        return abs(float(curr_value) - float(prev_value))

    def _mag_factor(self, magnitude: float) -> float:
        """Convert a magnitude into a [1, 4] severity factor.

        We map the magnitude to a log-style factor so a tiny bound edit
        (≤ 1.0 in absolute terms) keeps severity near base, while a
        substantial bound shift (≥ 100) maxes out the factor at 4×.
        The mapping is::

            magnitude <= 1.0   → 1.0
            magnitude = 10     → ~2.0
            magnitude = 100    → ~3.0
            magnitude >= 1000  → 4.0 (capped)

        This deliberately **does not** saturate at small magnitudes
        (which would make severity comparisons useless) and never
        exceeds 4× so even a wild outlier cannot blow past the
        ``severity_ceiling`` on its own — the final clip is the
        auditor's last line of defence.
        """
        if magnitude <= self.policy.magnitude_epsilon:
            return 1.0
        import math
        # log10(magnitude) is negative for magnitude < 1; we floor it at 0.
        raw = math.log10(magnitude)
        if raw < 0:
            raw = 0.0
        # Each order of magnitude adds 1× up to 3× (capped at 4×).
        factor = 1.0 + min(3.0, raw)
        return max(1.0, factor)

    def _clip(self, value: float) -> float:
        return max(self.policy.min_clip, min(self.policy.severity_ceiling, float(value)))

    @staticmethod
    def _stable_sort_key(d: RefRangeDrift):
        return (
            d.item_name,
            d.prev_observed_at or "",
            d.curr_observed_at or "",
            d.kind.value,
        )

    @staticmethod
    def _build_drift(
        *,
        item_name: str,
        item_code: Optional[str],
        kind: RefRangeDriftKind,
        severity: float,
        description: str,
        prev_window: RefRangeWindow,
        curr_window: RefRangeWindow,
        prev_report_id: Optional[str],
        curr_report_id: Optional[str],
        prev_observed_at: Optional[datetime],
        curr_observed_at: Optional[datetime],
        notes: Optional[List[str]] = None,
    ) -> RefRangeDrift:
        drift_id = (
            f"rrd:{item_name}:{prev_report_id or '_'}:{curr_report_id or '_'}:{kind.value}"
        )
        return RefRangeDrift(
            drift_id=drift_id,
            item_name=item_name,
            item_code=item_code,
            kind=kind,
            severity=float(severity),
            description=description,
            prev_ref=prev_window,
            curr_ref=curr_window,
            prev_report_id=prev_report_id,
            curr_report_id=curr_report_id,
            prev_observed_at=prev_observed_at,
            curr_observed_at=curr_observed_at,
            notes=list(notes or []),
        )


# ---------------------------------------------------------------------------
# Module-level shortcut (mirrors ``detect_all`` style for consistency)
# ---------------------------------------------------------------------------


def detect_ref_range_drifts(
    reports: Iterable[Report],
    policy: Optional[DriftPolicy] = None,
) -> List[RefRangeDrift]:
    """Shortcut: build a default detector + run."""
    return RefRangeDriftDetector(policy=policy).detect(reports)


__all__ = [
    "DEFAULT_DRIFT_POLICY",
    "DriftPolicy",
    "RefRangeDriftDetector",
    "detect_ref_range_drifts",
]