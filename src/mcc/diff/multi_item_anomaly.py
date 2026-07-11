"""Multi-Item Sync Anomaly Detector (T20).

Detects patterns where two or more independent lab / vitals items move in
the same direction within a sliding time window - a 'synchronous anomaly'
signature that single-item DiffPoints (T9) cannot surface.

This module sits *above* the rule channel: it consumes
:class:`~mcc.diff.models.DiffPoint` records produced by
:func:`~mcc.diff.diff_engine.detect_all` and emits a list of
:class:`~mcc.diff.models.MultiItemAnomaly`. The pipeline (T10) and the
``/diff`` endpoint (T12) treat the MultiItemAnomaly list as high-level
prompt context for the LLM channel; it never replaces single-point diffs.

Approach
--------

1.  Walk the (already time-ordered) DiffPoint stream.
2.  For each DiffPoint derive:
        * direction  - UP / DOWN / FLAT classified from ``delta``
        * abnormal   - True iff ``is_abnormal_now`` or
          ``abnormal_flag_change`` or a non-N flag is in effect
3.  Drop MISSING / UNKNOWN-only DPs; they cannot inform sync.
4.  Bucket every DP into a fixed-size time window of
    ``cfg.sync_window_days`` (default 90), anchored to its
    ``curr_observed_at``. (This is a sliding window with step=size, the
    conventional clinical interpretation of a '3-month view'.)
5.  For each window collect: last seen (DP, direction, abnormal) per item.
6.  Aggregate per item-pair across windows:
        *   ``co_window_count``        - windows in which both items
                                        co-occurred AND both abnormal
        *   ``same_direction_windows`` - subset of (6) where direction
                                        matches (UP vs UP, DOWN vs DOWN)
        *   ``same_direction_ratio``   - same_direction_windows /
                                        co_window_count
7.  Emit a :class:`MultiItemAnomaly` when:
        *   ``co_window_count >= min_co_windows``
        *   ``same_direction_ratio >= cfg.same_dir_threshold``

Severity
--------

A 0-1 composite (then scaled to 0..severity_max)::

    same_dir_ratio        weight = cfg.weight_same_dir
  + abnormal_density      weight = cfg.weight_abnormal_density
  + time_density_factor   weight = cfg.weight_time_density

``time_density_factor`` favours tight clustering (penalises wide spans
where many calendar days elapse between observations).

Determinism & stability
-----------------------

* Window assignment is anchored to UNIX epoch so re-runs of the same
  diff stream produce the same window indices (T26 benchmark & T36
  synth data rely on this).
* ``anomaly_id`` is a deterministic string built from sorted item
  names + the window boundaries; identical inputs always produce the
  same id (required for citation graph T22 / audit re-id T11).
* The detector is a pure function - no I/O, no LLM call, no clock.

Failure modes
-------------

The detector *never* raises on data problems. Bad rows are simply
ignored (logged at DEBUG). The empty-list return is the canonical
'no sync anomalies found' signal the pipeline uses.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from mcc.diff.models import DiffPoint, MultiItemAnomaly

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


_DIRECTIONS = ("UP", "DOWN", "FLAT")


@dataclass(frozen=True)
class MultiItemAnomalyConfig:
    """Tuning knobs for :class:`MultiItemAnomalyDetector`.

    Defaults are calibrated for cross-year clinical narratives:

    * 90-day windows (one quarter view),
    * ``min_items=2`` (pairwise baseline; triples emerge from co-occurrence
      of overlapping pairs),
    * ``min_co_windows=2`` (filter single-coincidence noise),
    * ``same_dir_threshold=0.6`` (rule channel still needs LLM context).
    """

    sync_window_days: int = 90
    min_items: int = 2
    min_co_windows: int = 2
    same_dir_threshold: float = 0.6
    flat_delta_epsilon: float = 1e-6
    severity_max: float = 10.0
    weight_same_dir: float = 0.5
    weight_abnormal_density: float = 0.3
    weight_time_density: float = 0.2

    def clamp(self) -> "MultiItemAnomalyConfig":
        """Return a copy with values clamped to safe ranges."""
        return MultiItemAnomalyConfig(
            sync_window_days=max(1, int(self.sync_window_days)),
            min_items=max(2, int(self.min_items)),
            min_co_windows=max(1, int(self.min_co_windows)),
            same_dir_threshold=min(1.0, max(0.0, float(self.same_dir_threshold))),
            flat_delta_epsilon=max(0.0, float(self.flat_delta_epsilon)),
            severity_max=max(0.0, float(self.severity_max)),
            weight_same_dir=max(0.0, float(self.weight_same_dir)),
            weight_abnormal_density=max(0.0, float(self.weight_abnormal_density)),
            weight_time_density=max(0.0, float(self.weight_time_density)),
        )


# ---------------------------------------------------------------------------
# Helpers (pure)
# ---------------------------------------------------------------------------


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _safe_dt(value: Optional[datetime]) -> Optional[datetime]:
    """Return a tz-aware UTC datetime; None if value missing/naive."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _direction(delta: Optional[float], epsilon: float) -> Optional[str]:
    """Classify delta into UP / DOWN / FLAT / None.

    * delta > +epsilon -> UP
    * delta < -epsilon -> DOWN
    * else FLAT
    * None when delta is missing
    """
    if delta is None:
        return None
    if delta > epsilon:
        return "UP"
    if delta < -epsilon:
        return "DOWN"
    return "FLAT"


def _is_abnormal(dp: DiffPoint) -> bool:
    """An observation is anomalous if any clinical signal flags it."""
    if dp.is_abnormal_now or dp.abnormal_flag_change:
        return True
    flag = dp.curr_abnormal_flag
    if flag is None:
        return False
    return flag not in ("N", "UNKNOWN")


def _window_index(dt: datetime, window_days: int) -> int:
    """Stable integer window index for ``dt`` (UTC, anchored to UNIX epoch)."""
    dt_utc = _safe_dt(dt) or dt.replace(tzinfo=timezone.utc)
    delta_seconds = int((dt_utc - _EPOCH).total_seconds())
    return delta_seconds // (window_days * 86400)


def _window_bounds(idx: int, window_days: int) -> Tuple[datetime, datetime]:
    """Return [start, end) of the window at index ``idx`` (UTC)."""
    start = _EPOCH + timedelta(days=idx * window_days)
    end = start + timedelta(days=window_days)
    return start, end


def _window_bounds_for_indices(
    indices: Sequence[int], window_days: int
) -> Tuple[Optional[datetime], datetime]:
    """Return [min(start), max(end)] for a set of window indices."""
    if not indices:
        return None, _window_bounds(0, window_days)[1]
    start_idx = min(indices)
    end_idx = max(indices)
    return (
        _window_bounds(start_idx, window_days)[0],
        _window_bounds(end_idx, window_days)[1],
    )


def _item_pair_key(a: str, b: str) -> Tuple[str, str]:
    """Sort-canonical pair key; ensures (A,B) == (B,A)."""
    return tuple(sorted((a, b)))


def _dp_fingerprint(dp: DiffPoint) -> str:
    """Stable fingerprint string used for ``evidence_diff_point_ids``."""
    prev = dp.evidence.prev_report_id or "?"
    curr = dp.evidence.curr_report_id or "?"
    return f"dp:{dp.item_name}:{prev}:{curr}"


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class MultiItemAnomalyDetector:
    """Rule-based multi-item sync anomaly detector.

    Construction is cheap; the detector holds no per-call state and is
    safe to share across FastAPI workers / threads. Use
    :func:`detect_multi_item_anomalies` for a one-shot convenience.
    """

    def __init__(self, config: Optional[MultiItemAnomalyConfig] = None) -> None:
        self.config: MultiItemAnomalyConfig = (config or MultiItemAnomalyConfig()).clamp()

    # ---- main entry point ------------------------------------------------

    def detect(
        self,
        diff_points: Sequence[DiffPoint],
    ) -> List[MultiItemAnomaly]:
        """Return ``List[MultiItemAnomaly]`` sorted by severity desc, id asc.

        Empty list is the canonical 'no sync anomalies found' signal.
        """
        cfg = self.config
        window_days = cfg.sync_window_days

        # ---- 1. bucket DPs into (window_idx, item) -------------------------
        # We keep the *latest* observation per (window, item) so two adjacent
        # DPs for the same item in the same window don't double-count.
        per_window: Dict[int, Dict[str, Tuple[DiffPoint, str, bool]]] = {}
        skipped_missing = 0
        skipped_unknown = 0
        for dp in diff_points:
            # Defensive: drop MISSING and degraged UNKNOWN rows.
            if dp.status and dp.status.value in ("MISSING", "DEGRADED"):
                if dp.status.value == "MISSING":
                    skipped_missing += 1
                else:
                    skipped_unknown += 1
                continue
            anchor = _safe_dt(dp.curr_observed_at) or _safe_dt(dp.prev_observed_at)
            if anchor is None:
                skipped_missing += 1
                continue
            direction = _direction(dp.delta, cfg.flat_delta_epsilon)
            if direction is None:
                continue
            abnormal = _is_abnormal(dp)
            idx = _window_index(anchor, window_days)
            slot = per_window.setdefault(idx, {})
            slot[dp.item_name] = (dp, direction, abnormal)

        if skipped_missing or skipped_unknown:
            logger.debug(
                "multi-item detector: skipped %d missing / %d degraded DPs",
                skipped_missing, skipped_unknown,
            )

        # ---- 2. aggregate per item-pair -----------------------------------
        anomalies: List[MultiItemAnomaly] = []
        # Cache per-item stats so we compute abnormal_density consistently.
        per_item_total: Dict[str, int] = {}
        per_item_abnormal: Dict[str, int] = {}

        for slot in per_window.values():
            for name, (_dp, _dir, abnormal) in slot.items():
                per_item_total[name] = per_item_total.get(name, 0) + 1
                if abnormal:
                    per_item_abnormal[name] = per_item_abnormal.get(name, 0) + 1

        # Per-pair rolling state. Keyed by ``_item_pair_key(name_a, name_b)``.
        pair_state: Dict[Tuple[str, str], Dict[str, object]] = {}

        for idx, slot in per_window.items():
            # Keep only abnormal observations in this window; FLAT abnormal
            # is treated as a directional signal too (anchor row, no
            # movement yet but already pathological).
            abnormal_entries = sorted(
                ((name, dp, d, abn) for (name, (dp, d, abn)) in slot.items() if abn),
                key=lambda x: x[0],
            )
            n = len(abnormal_entries)
            for i in range(n):
                name_a, dp_a, dir_a, _ = abnormal_entries[i]
                for j in range(i + 1, n):
                    name_b, dp_b, dir_b, _ = abnormal_entries[j]
                    pair = _item_pair_key(name_a, name_b)
                    st = pair_state.get(pair)
                    if st is None:
                        st = {
                            "co_windows": set(),
                            "same_dir_windows": set(),
                            "diffpoints": [],
                            "dirs": [],
                        }
                        pair_state[pair] = st
                    st["co_windows"].add(idx)  # type: ignore[union-attr]
                    dirs_list = st["dirs"]  # type: ignore[index]
                    if dir_a == dir_b:
                        st["same_dir_windows"].add(idx)  # type: ignore[union-attr]
                        st["diffpoints"].append(dp_a)  # type: ignore[attr-defined]
                        st["diffpoints"].append(dp_b)  # type: ignore[attr-defined]
                    dirs_list.append((idx, dir_a, dir_b))  # type: ignore[attr-defined]

        # ---- 3. emit qualifying anomalies --------------------------------
        for pair, st in pair_state.items():
            co_windows: Set[int] = st["co_windows"]  # type: ignore[assignment]
            same_dir_windows: Set[int] = st["same_dir_windows"]  # type: ignore[assignment]
            co_count = len(co_windows)
            if co_count < cfg.min_co_windows:
                continue
            same_dir_count = len(same_dir_windows)
            same_dir_ratio = (
                same_dir_count / co_count if co_count > 0 else 0.0
            )
            if same_dir_ratio + 1e-9 < cfg.same_dir_threshold:
                continue

            item_a, item_b = pair
            # dominant direction (UP/DOWN/FLAT) across co-occurred windows
            dir_counts: Dict[str, int] = {"UP": 0, "DOWN": 0, "FLAT": 0}
            for entry in st["dirs"]:  # type: ignore[union-attr]
                _idx, dir_a, dir_b = entry  # type: ignore[misc]
                # both are equal when counted (we only appended on match)
                dir_counts[dir_a] = dir_counts.get(dir_a, 0) + 1
            top = max(dir_counts.values()) if dir_counts else 0
            ties = [d for d, c in dir_counts.items() if c == top and c > 0]
            dominant_dir = ties[0] if len(ties) == 1 else "MIXED"

            abnormal_density = self._compute_abnormal_density(
                item_a, item_b, per_item_abnormal, per_item_total,
            )
            sorted_co = sorted(co_windows)
            time_density = self._compute_time_density(sorted_co, window_days)

            severity_raw = (
                cfg.weight_same_dir * same_dir_ratio
                + cfg.weight_abnormal_density * abnormal_density
                + cfg.weight_time_density * time_density
            )
            weights_sum = (
                cfg.weight_same_dir
                + cfg.weight_abnormal_density
                + cfg.weight_time_density
            )
            severity_normalized = severity_raw / weights_sum if weights_sum > 0 else 0.0
            severity = max(
                0.0,
                min(cfg.severity_max, severity_normalized * cfg.severity_max),
            )

            start_dt, end_dt = _window_bounds_for_indices(sorted_co, window_days)
            anomaly_id = self._make_anomaly_id(
                item_a, item_b, sorted_co, dominant_dir, window_days,
            )

            evidence_ids: List[str] = []
            seen_fp: Set[str] = set()
            for dp in st["diffpoints"]:  # type: ignore[union-attr]
                fp = _dp_fingerprint(dp)
                if fp in seen_fp:
                    continue
                seen_fp.add(fp)
                evidence_ids.append(fp)

            notes: List[str] = []
            if severity >= cfg.severity_max - 1e-9:
                notes.append(f"severity clipped at upper bound ({cfg.severity_max})")
            if dominant_dir == "MIXED":
                notes.append("dominant direction is MIXED (UP and DOWN equally weighted)")

            anomalies.append(
                MultiItemAnomaly(
                    anomaly_id=anomaly_id,
                    primary_items=[item_a, item_b],
                    sync_window_start=start_dt,
                    sync_window_end=end_dt,
                    sync_window_days=window_days,
                    direction=dominant_dir,
                    observation_count=sum(
                        per_item_abnormal.get(name, 0) for name in pair
                    ),
                    co_window_count=co_count,
                    same_direction_ratio=round(float(same_dir_ratio), 6),
                    abnormal_density=round(float(abnormal_density), 6),
                    severity=round(float(severity), 4),
                    evidence_diff_point_ids=evidence_ids,
                    notes=notes,
                )
            )

        anomalies.sort(key=lambda a: (-a.severity, a.anomaly_id))
        return anomalies

    # ---- helpers --------------------------------------------------------

    @staticmethod
    def _compute_abnormal_density(
        item_a: str,
        item_b: str,
        abnormal_per_item: Dict[str, int],
        total_per_item: Dict[str, int],
    ) -> float:
        """Fraction of observations across both items that were abnormal."""
        a_total = total_per_item.get(item_a, 0)
        b_total = total_per_item.get(item_b, 0)
        a_abn = abnormal_per_item.get(item_a, 0)
        b_abn = abnormal_per_item.get(item_b, 0)
        denom = (a_total + b_total) or 1
        return (a_abn + b_abn) / denom

    @staticmethod
    def _compute_time_density(indices: Sequence[int], window_days: int) -> float:
        """Return 0..1 clustering factor (1 = tightest cluster)."""
        if not indices:
            return 0.0
        span_windows = (max(indices) - min(indices) + 1)
        span_days = max(span_windows * window_days, 1)
        return min(1.0, (len(indices) * window_days) / span_days)

    @staticmethod
    def _make_anomaly_id(
        item_a: str,
        item_b: str,
        co_indices: Sequence[int],
        dominant_dir: str,
        window_days: int,
    ) -> str:
        sorted_items = sorted((item_a, item_b))
        start_dt, end_dt = _window_bounds_for_indices(co_indices, window_days)
        if start_dt is None:
            start_dt = _EPOCH
        return (
            f"mia:{','.join(sorted_items)}:"
            f"{start_dt.strftime('%Y%m%dT%H%M%SZ')}:"
            f"{end_dt.strftime('%Y%m%dT%H%M%SZ')}:{dominant_dir}"
        )


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------


def detect_multi_item_anomalies(
    diff_points: Sequence[DiffPoint],
    *,
    config: Optional[MultiItemAnomalyConfig] = None,
) -> List[MultiItemAnomaly]:
    """One-shot convenience wrapper around :class:`MultiItemAnomalyDetector`."""
    return MultiItemAnomalyDetector(config=config).detect(diff_points)


__all__ = [
    "MultiItemAnomalyConfig",
    "MultiItemAnomalyDetector",
    "detect_multi_item_anomalies",
]
