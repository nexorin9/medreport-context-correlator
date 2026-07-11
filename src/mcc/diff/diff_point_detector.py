"""Rule-based DiffPointDetector (T9).

Given two ``ReportItem`` instances (numeric lab values, ideally), produce a
single :class:`~mcc.diff.models.DiffPoint` describing what changed, what the
magnitude of the change was, what each side's abnormal flag was, and where
the evidence came from.

Scope
-----

This detector is *deliberately* a pure function over two items + their
parent reports. The M2 engine (T9 / T26) is responsible for choosing which
two items to pair up (by ``(item_name, sub_id)`` key, time-ordered).

Failure modes (NOT exceptions)
------------------------------

The detector *never* raises on data problems — it returns a ``DiffPoint``
with a non-OK ``status`` so the pipeline above can decide whether to drop
the point, flag it for human review, or use it as prompt context for the
LLM summarizer (T10). Allowed statuses:

* ``MISSING``      – one or both items lacked a numeric value
* ``UNEQUAL_UNITS`` – unit mismatch with no known axis mapping
* ``UNEQUAL_REFS``  – reference ranges diverge (also emitted together with
                       OK when the delta is still useful; flag preserved)
* ``DEGRADED``      – comparison ran with soft caveats (unknown flag, etc.)

The detector does NOT mutate its inputs. It does NOT consult the network,
the LLM, the audit chain, or the filesystem. It is the deterministic floor
beneath the LLM summarizer (T10) and the citation graph (T22).
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

from mcc.diff.models import (
    DeltaStatus,
    DiffEvidence,
    DiffPoint,
    RefRangeWindow,
)
from mcc.diff.unit_convert import (
    axis_for,
    convert_to_base,
    identify_substance,
)
from mcc.ingest.schema import (
    AbnormalFlag,
    Report,
    ReportItem,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ref_window_for(item: ReportItem, ref_snapshot_at) -> RefRangeWindow:
    """Build a :class:`RefRangeWindow` from a ``ReportItem``."""
    return RefRangeWindow(
        low=item.ref_low,
        high=item.ref_high,
        unit=item.unit,
        ref_snapshot_at=ref_snapshot_at,
    )


def _is_outside(value: Optional[float], window: RefRangeWindow) -> Optional[bool]:
    """Return True / False / None for whether ``value`` is out of range.

    Returns ``None`` when the comparison is not possible (missing bound,
    missing value) — used so we never fabricate the answer.
    """
    if value is None:
        return None
    low = window.low
    high = window.high
    if low is None and high is None:
        return None
    if low is not None and value < low:
        return True
    if high is not None and value > high:
        return True
    return False


def _flag_string(flag) -> Optional[str]:
    """Render an abnormal flag enum as a stable string (``None`` for unknown)."""
    if flag is None:
        return None
    if isinstance(flag, AbnormalFlag):
        return flag.value
    return str(flag)


def _select_pair(
    prev_items: Iterable[ReportItem],
    curr_items: Iterable[ReportItem],
    item_name: str,
) -> Tuple[Optional[ReportItem], Optional[ReportItem]]:
    """Pick the (prev, curr) ReportItem to diff for a given item_name.

    Selection rules (kept simple for v1):
      * exact name match (case-sensitive Chinese preserves meaning);
      * when sub_id is provided on the curr side, prefer the same sub_id
        on the prev side; otherwise pick the first match.

    Either side may be ``None`` — that's the standard MISSING signal.
    """
    prev_match = next((it for it in prev_items if it.name == item_name), None)
    curr_match = next((it for it in curr_items if it.name == item_name), None)
    if curr_match is not None and curr_match.sub_id is not None:
        alt_prev = next(
            (
                it
                for it in prev_items
                if it.name == item_name and it.sub_id == curr_match.sub_id
            ),
            prev_match,
        )
        prev_match = alt_prev
    return prev_match, curr_match


# ---------------------------------------------------------------------------
# DiffPointDetector
# ---------------------------------------------------------------------------


class DiffPointDetector:
    """Produce a single ``DiffPoint`` from two reports + an item name.

    The class is stateless; it exists primarily as a discoverability hook —
    callers may also use the module-level :func:`detect` shortcut.
    """

    def detect(
        self,
        *,
        prev_report: Report,
        curr_report: Report,
        item_name: str,
    ) -> DiffPoint:
        """Build a :class:`DiffPoint` for ``item_name`` between two reports."""
        return detect(
            prev_report=prev_report,
            curr_report=curr_report,
            item_name=item_name,
        )


# ---------------------------------------------------------------------------
# Module-level functional API (the actual work)
# ---------------------------------------------------------------------------


def detect(
    *,
    prev_report: Report,
    curr_report: Report,
    item_name: str,
) -> DiffPoint:
    """Build a :class:`DiffPoint` for ``item_name`` between two reports."""
    prev_item, curr_item = _select_pair(
        prev_report.items, curr_report.items, item_name,
    )
    if prev_item is None or curr_item is None:
        # MISSING side: still emit a DiffPoint with status=MISSING so the
        # caller can render "value unavailable in report X" honestly.
        # We preserve whatever value WAS observed on the present side so
        # reviewers can see "value existed on 2024-01-01 only" etc.
        prev_value = prev_item.value if prev_item is not None else None
        curr_value = curr_item.value if curr_item is not None else None
        prev_value_text = prev_item.value_text if prev_item is not None else None
        curr_value_text = curr_item.value_text if curr_item is not None else None
        prev_unit = prev_item.unit if prev_item is not None else None
        curr_unit = curr_item.unit if curr_item is not None else None
        prev_ref = (
            _ref_window_for(prev_item, prev_report.ref_snapshot_at)
            if prev_item is not None else RefRangeWindow()
        )
        curr_ref = (
            _ref_window_for(curr_item, curr_report.ref_snapshot_at)
            if curr_item is not None else RefRangeWindow()
        )
        prev_flag = _flag_string(prev_item.abnormal_flag) if prev_item is not None else None
        curr_flag = _flag_string(curr_item.abnormal_flag) if curr_item is not None else None
        # Compose item_code defensively (current side first, fall back to prev).
        if curr_item is not None and prev_item is not None:
            item_code = curr_item.code or prev_item.code
        elif curr_item is not None:
            item_code = curr_item.code
        elif prev_item is not None:
            item_code = prev_item.code
        else:
            item_code = None
        return DiffPoint(
            item_name=item_name,
            item_code=item_code,
            prev_value=prev_value,
            curr_value=curr_value,
            prev_value_text=prev_value_text,
            curr_value_text=curr_value_text,
            prev_unit=prev_unit,
            curr_unit=curr_unit,
            prev_ref=prev_ref,
            curr_ref=curr_ref,
            delta=None,
            abs_delta=None,
            prev_abnormal_flag=prev_flag,
            curr_abnormal_flag=curr_flag,
            abnormal_flag_change=bool(
                prev_flag is not None and curr_flag is not None and prev_flag != curr_flag
            ),
            is_abnormal_now=(
                curr_flag is not None
                and curr_flag != AbnormalFlag.NORMAL.value
                and curr_flag != AbnormalFlag.UNKNOWN.value
            ),
            status=DeltaStatus.MISSING,
            notes=["prev or curr item missing; no delta computed"],
            evidence=DiffEvidence(
                prev_report_id=prev_report.accession_no,
                curr_report_id=curr_report.accession_no,
                prev_item_sub_id=prev_item.sub_id if prev_item else None,
                curr_item_sub_id=curr_item.sub_id if curr_item else None,
            ),
            prev_observed_at=prev_report.observed_at,
            curr_observed_at=curr_report.observed_at,
        )

    return _compare_pair(prev_report, prev_item, curr_report, curr_item)


def _compare_pair(
    prev_report: Report,
    prev_item: ReportItem,
    curr_report: Report,
    curr_item: ReportItem,
) -> DiffPoint:
    """Two-sided comparison for both items are present."""
    notes: List[str] = []

    # Status starts as OK and may be downgraded based on observations below.
    status = DeltaStatus.OK

    # --- numeric value extraction --------------------------------------
    prev_val: Optional[float] = prev_item.value
    curr_val: Optional[float] = curr_item.value

    # --- unit reconciliation ------------------------------------------
    substance = identify_substance(curr_item.name, curr_item.code)
    axis = axis_for(substance) if substance else None

    prev_unit = prev_item.unit
    curr_unit = curr_item.unit
    value_axis = curr_unit or prev_unit

    if (
        prev_unit is not None
        and curr_unit is not None
        and prev_unit != curr_unit
    ):
        if axis is None:
            status = DeltaStatus.UNEQUAL_UNITS
            notes.append(
                f"unit mismatch ({prev_unit} vs {curr_unit}) and no axis mapping"
            )
        elif prev_val is not None and curr_val is not None:
            # Convert BOTH sides to the base axis so delta is meaningful.
            try:
                p_converted, _ = convert_to_base(prev_val, prev_unit, axis)
                c_converted, _ = convert_to_base(curr_val, curr_unit, axis)
                prev_val = p_converted
                curr_val = c_converted
                value_axis = axis.base_unit
                notes.append(
                    f"converted ({prev_unit}, {curr_unit}) → base {axis.base_unit}"
                )
            except Exception as exc:  # numerical conversion failure
                status = DeltaStatus.UNEQUAL_UNITS
                notes.append(f"unit conversion failed: {exc!r}")
        else:
            notes.append(
                "unit mismatch detected but at least one side missing value; "
                "no conversion applied"
            )

    # --- reference-range window emission & inequality detection --------
    prev_ref = _ref_window_for(prev_item, prev_report.ref_snapshot_at)
    curr_ref = _ref_window_for(curr_item, curr_report.ref_snapshot_at)

    refs_unequal = (
        prev_ref.low != curr_ref.low
        or prev_ref.high != curr_ref.high
        or prev_ref.unit != curr_ref.unit
    )
    if refs_unequal:
        if status == DeltaStatus.OK:
            # Don't downgrade — still compute the delta, but emit a note.
            notes.append("ref_range differs between prev and curr reports")
        else:
            notes.append("ref_range also differs between prev and curr reports")

    # --- delta calculation ---------------------------------------------
    delta: Optional[float] = None
    abs_delta: Optional[float] = None
    if (
        status != DeltaStatus.UNEQUAL_UNITS
        and prev_val is not None
        and curr_val is not None
    ):
        delta = round(float(curr_val) - float(prev_val), 6)
        abs_delta = round(abs(delta), 6)

    # --- abnormal flag handling ----------------------------------------
    prev_flag = _flag_string(prev_item.abnormal_flag)
    curr_flag = _flag_string(curr_item.abnormal_flag)
    abnormal_flag_change = bool(
        prev_flag is not None
        and curr_flag is not None
        and prev_flag != curr_flag
    )

    # is_abnormal_now: trust the upstream abnormal_flag when present,
    # otherwise derive from the curr ref window.
    is_abnormal_now = False
    if curr_flag is not None and curr_flag != AbnormalFlag.NORMAL.value and curr_flag != "N":
        # Unknown == "we couldn't determine", so we don't claim abnormal.
        if curr_flag != AbnormalFlag.UNKNOWN.value:
            is_abnormal_now = True
    else:
        # Derive from the curr reference window.
        out = _is_outside(curr_val, curr_ref)
        if out is True:
            is_abnormal_now = True
        elif out is None and curr_flag == AbnormalFlag.UNKNOWN.value:
            # Degenerate: no value, no usable flag, no usable ref window.
            status = (
                DeltaStatus.DEGRADED if status == DeltaStatus.OK else status
            )
            notes.append("could not determine is_abnormal_now")

    # Special case: prev or curr was UNKNOWN-only and we have nothing useful.
    if (
        status == DeltaStatus.OK
        and curr_flag == AbnormalFlag.UNKNOWN.value
        and (curr_val is None or curr_ref.is_absent)
        and (prev_val is None or prev_ref.is_absent)
    ):
        status = DeltaStatus.DEGRADED
        notes.append("both sides UNKNOWN / no values / no refs; degraded to surface warning")

    # --- item_code propagation -----------------------------------------
    item_code = curr_item.code or prev_item.code

    return DiffPoint(
        item_name=curr_item.name,
        item_code=item_code,
        prev_value=prev_val,
        curr_value=curr_val,
        prev_value_text=prev_item.value_text if prev_val is None else None,
        curr_value_text=curr_item.value_text if curr_val is None else None,
        prev_unit=prev_item.unit,
        curr_unit=curr_item.unit,
        value_axis=value_axis,
        prev_ref=prev_ref,
        curr_ref=curr_ref,
        delta=delta,
        abs_delta=abs_delta,
        prev_abnormal_flag=prev_flag,
        curr_abnormal_flag=curr_flag,
        abnormal_flag_change=abnormal_flag_change,
        is_abnormal_now=is_abnormal_now,
        status=status,
        notes=notes,
        evidence=DiffEvidence(
            prev_report_id=prev_report.accession_no,
            curr_report_id=curr_report.accession_no,
            prev_item_sub_id=prev_item.sub_id,
            curr_item_sub_id=curr_item.sub_id,
        ),
        prev_observed_at=prev_report.observed_at,
        curr_observed_at=curr_report.observed_at,
    )


__all__ = [
    "DiffPointDetector",
    "detect",
]
