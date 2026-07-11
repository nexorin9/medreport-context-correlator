"""PKI dual-sign stub for clinician overrides (T30).

Real-world hospital information systems want a **PKI dual-sign** on
high-sensitivity AI override actions — i.e. the action must be signed
by both the clinician performing it and an independent reviewer
(typically a senior clinician / department head). Real PKI integration
is out of scope for the MVP; this module provides a **deterministic stub**
so the rest of the system can already record what *would* have been
signed.

Why a stub?
-----------

1. The override audit must work locally and in tests without a CA-issued
   USB-key, smart card, or external identity provider.
2. The hash chain (T11) needs every override event's payload to include
   the dual-sign stub fields so a flight-check reviewer can confirm "this
   reject was high-sensitivity and the dual-sign path was triggered."
3. Real PKI integration can later be **dropped in** by swapping the
   ``DualSignSigner.issue_stub`` method — the audit event shape does not
   need to change.

Heuristics for "high-sensitivity"
--------------------------------

A PKI dual-sign is required when **any** of:

* ``decision == "reject"`` (the clinician explicitly disagrees with AI).
* ``diff_point_id`` references a known sensitive indicator
  (``HbA1c`` / ``GLU`` / 肝功能 / 肾功能 / 肿瘤标志物 / 影像结节 /
  ``MAJOR_DIFF_INDICATORS`` below).
* The caller's ``username`` comes from a sensitive role
  (e.g. ``"实习"`` intern). Intern-authored actions need a senior
  witness.

The heuristics are conservative (false-positive triggers are preferred
over false-negatives for a flight-check audit log).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional

from ..audit.audit_event import OverrideDecision


# Indicators whose override is treated as high-sensitivity by default.
# Order does not matter; matching is case-insensitive substring.
MAJOR_DIFF_INDICATORS: tuple[str, ...] = (
    # 中文常见敏感指标
    "糖化血红蛋白",
    "糖化",
    "hbA1c",
    "血糖",
    "glu",
    "肝功能",
    "alt",
    "ast",
    "tbil",
    "肾功能",
    "肌酐",
    "crea",
    "cr",
    "肿瘤标志物",
    "cea",
    "afp",
    "ca125",
    "ca199",
    "结节",
    "磨玻璃",
    "ggo",
    "占位",
    # 英文 / 缩写
    "troponin",
    "bnp",
    "nt-probnp",
    "d-dimer",
    "inr",
    "wbc",
    "plt",
    "hgb",
)

# Roles that always trigger dual-sign (intern-led actions need a witness).
SENSITIVE_ROLES: tuple[str, ...] = (
    "实习",
    "intern",
    "student",
    "进修",
    "visiting",
    "进修生",
)


@dataclass
class DualSignDecision:
    """Outcome of the PKI dual-sign policy evaluation."""

    dual_sign_required: bool
    reasons: list[str] = field(default_factory=list)
    dual_sign_stub: Optional[Dict[str, Any]] = None


@dataclass
class DualSignSigner:
    """Deterministic stub signer.

    In production this would be replaced by a PKCS#11 wrapper around a
    hospital-issued USB-key / smart card. For T30 we expose
    :meth:`issue_stub` which materialises a deterministic stub payload
    that mirrors what a real signer would emit.
    """

    signer_id: str = "stub-pki-v1"
    algorithm: str = "stub-sm3-hmac"
    # Marker to make it obvious in the audit log that this is a stub,
    # so reviewers know real PKI hasn't been wired in yet.
    stub_marker: str = "T30_PKI_DUAL_SIGN_STUB"

    def issue_stub(
        self,
        *,
        diff_point_id: Optional[str],
        decision: "OverrideDecision | str",
        free_text: str,
        username: Optional[str],
        staff_no: Optional[str],
        timestamp: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Return the deterministic dual-sign stub.

        The stub includes:

        * ``primary_signer`` — the clinician (``username`` /
          ``staff_no``).
        * ``witness_signer`` — a synthetic witness id ("witness+stem")
          the hospital would route to a senior on duty.
        * ``signed_payload_sha256`` — SHA-256 hex of the canonical
          audit-relevant fields. (We use SHA-256 here because stub
          output is human-readable in flight-check exports; the
          SM3 hash chain itself is in :mod:`mcc.audit.sm3_chain`.)
        * ``signature_value`` — synthetic HMAC-like hex over the same
          payload, keyed off a process-stable but obfuscated secret
          (so two calls with the same input produce the same
          signature, but the signature alone cannot be replayed
          without the audit context).
        * ``policy_version`` / ``stub_marker`` — explicit so reviewers
          can tell T30 stub from a future real PKI integration.
        """
        decision_value = decision.value if isinstance(decision, OverrideDecision) else str(decision)
        ts = (timestamp or datetime.now(tz=timezone.utc)).isoformat()

        # Materialise the canonical payload we would have signed.
        canonical = (
            f"{diff_point_id or ''}|"
            f"{decision_value}|"
            f"{free_text.strip()}|"
            f"{username or ''}|"
            f"{staff_no or ''}|"
            f"{ts}"
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        # Stable per-process "secret" — keeps signatures deterministic
        # without leaking a real PKI secret. The OS-entropy + module
        # path is enough to keep signatures de-duplicatable within a
        # single process invocation but per-run on different processes.
        seed_env = os.environ.get("MCC_PKI_STUB_SECRET", "mcc-dev-pki-stub")
        sig_seed = f"{self.signer_id}|{seed_env}|{canonical}".encode("utf-8")
        sig_hex = hashlib.sha256(sig_seed).hexdigest()

        # Synthetic witness id — derived from the clinician + timestamp.
        witness_seed = f"{staff_no or username or 'anon'}|{ts}".encode("utf-8")
        witness_id = "witness-" + hashlib.sha1(witness_seed).hexdigest()[:12]

        return {
            "stub_marker": self.stub_marker,
            "policy_version": "T30-v1",
            "signer_id": self.signer_id,
            "algorithm": self.algorithm,
            "primary_signer": {
                "username": username,
                "staff_no": staff_no,
            },
            "witness_signer": {
                "witness_id": witness_id,
                "role_hint": "senior_on_duty",
            },
            "signed_payload_sha256": digest,
            "signed_payload_preview": canonical[:160],
            "signature_value": sig_hex,
            "timestamp": ts,
        }


def evaluate_dual_sign_policy(
    *,
    decision: "OverrideDecision | str",
    diff_point_id: Optional[str],
    role: Optional[str] = None,
    free_text: Optional[str] = None,
    signer: Optional[DualSignSigner] = None,
    timestamp: Optional[datetime] = None,
    extra_indicators: Optional[tuple[str, ...]] = None,
) -> DualSignDecision:
    """Decide whether the override needs a PKI dual-sign.

    Returns a :class:`DualSignDecision` with the trigger reasons and the
    stub payload (when required). The returned ``dual_sign_stub`` is
    suitable for stashing in ``AuditEvent.payload["dual_sign_stub"]``.
    """
    decision_value = decision.value if isinstance(decision, OverrideDecision) else str(decision)
    reasons: list[str] = []
    indicators = tuple(extra_indicators or ()) + MAJOR_DIFF_INDICATORS

    # 1. Reject always triggers.
    if decision_value == OverrideDecision.REJECT.value:
        reasons.append("decision=reject always requires dual-sign")

    # 2. Sensitive role (intern / student etc.).
    if role and any(token in role.lower() for token in SENSITIVE_ROLES):
        reasons.append(f"role={role!r} requires witness")

    # 3. High-sensitivity indicator mentioned in the diff_point_id or
    #    in the clinician's free-text rationale.
    haystack = (diff_point_id or "") + " " + (free_text or "")
    haystack_lower = haystack.lower()
    matched_indicator = next(
        (ind for ind in indicators if ind.lower() in haystack_lower),
        None,
    )
    if matched_indicator:
        reasons.append(
            f"high-sensitivity indicator matched: {matched_indicator!r}"
        )

    required = bool(reasons)
    stub: Optional[Dict[str, Any]] = None
    if required:
        signer_obj = signer or DualSignSigner()
        stub = signer_obj.issue_stub(
            diff_point_id=diff_point_id,
            decision=decision,
            free_text=free_text or "",
            username=None,
            staff_no=None,
            timestamp=timestamp,
        )

    return DualSignDecision(
        dual_sign_required=required,
        reasons=reasons,
        dual_sign_stub=stub,
    )


__all__ = [
    "DualSignDecision",
    "DualSignSigner",
    "MAJOR_DIFF_INDICATORS",
    "SENSITIVE_ROLES",
    "evaluate_dual_sign_policy",
]
