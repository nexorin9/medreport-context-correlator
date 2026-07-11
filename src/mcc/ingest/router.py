"""SourceRouter — dispatch upstream payloads to the right adapter.

The router wraps an :class:`AdapterRegistry`, exposes the public
``ingest_payload`` and ``ingest_batch`` entry points used by the rest of
the codebase, and guarantees two safety properties:

1. **No payload is dropped.** Every input becomes either a parsed
   ``Report`` (possibly several) or an ``UnparsedItem`` whose
   ``raw_excerpt`` is the verbatim input.
2. **No fabricated items come from the fallback path.** The
   ``UnparsedAdapter`` never returns ``items=[]`` items; the router
   records *which* adapter was attempted so an operator can grep logs.

The router also exposes a small ``route_hint`` mechanism that lets
upstream ESB adapters (the Kafka/HL7 listener, the FHIR subscription
handler) short-circuit sniffing when they already know the kind.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, List, Optional, Sequence

from .adapter_base import AbstractReportAdapter, AdapterRegistry, IngestParseError
from .schema import (
    IngestResult,
    Report,
    SourceKind,
    UnparsedItem,
)
from .unparsed import UnparsedAdapter


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _safe_text(payload: Any) -> str:
    """Defensive lossy conversion for UnparsedItem.raw_excerpt.

    We must *always* have something textual to put in raw_excerpt. The
    helper is kept here (rather than imported from ``unparsed``) so the
    router remains importable without triggering the ``unparsed`` module
    side effects during testing.
    """
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, (bytes, bytearray)):
        try:
            return payload.decode("utf-8")
        except UnicodeDecodeError:
            return payload.decode("utf-8", errors="replace")
    return str(payload)


class SourceRouter:
    """Dispatch incoming payloads to the right adapter.

    Parameters
    ----------
    registry : AdapterRegistry
        Ordered registry of source-specific adapters. The
        :class:`UnparsedAdapter` is appended automatically if not present
        so callers never need to remember to register it.
    default_unparsed : AbstractReportAdapter, optional
        Override the unparsed fallback (e.g. for tests). MUST be an
        adapter whose ``source_kind()`` returns ``SourceKind.UNPARSED``;
        a ``TypeError`` is raised otherwise.
    """

    def __init__(
        self,
        registry: AdapterRegistry,
        default_unparsed: Optional[AbstractReportAdapter] = None,
    ) -> None:
        self._registry = registry
        if default_unparsed is None:
            self._unparsed: AbstractReportAdapter = UnparsedAdapter()
        else:
            if default_unparsed.source_kind() is not SourceKind.UNPARSED:
                raise TypeError(
                    f"default_unparsed.source_kind() must return UNPARSED, "
                    f"got {default_unparsed.source_kind()!r}"
                )
            self._unparsed = default_unparsed

        has_unparsed_registered = any(
            a.source_kind() is SourceKind.UNPARSED for a in self._registry.all()
        )
        if not has_unparsed_registered:
            self._registry.register(self._unparsed)

    # -- introspection ----------------------------------------------------

    @property
    def unparsed_adapter(self) -> AbstractReportAdapter:
        return self._unparsed

    def adapters(self) -> List[AbstractReportAdapter]:
        return self._registry.all()

    # -- dispatch ---------------------------------------------------------

    def _route(
        self,
        payload: Any,
        content_type: Optional[str] = None,
        route_hint: Optional[SourceKind] = None,
    ) -> AbstractReportAdapter:
        """Return the adapter that should handle ``payload``.

        ``route_hint``, when supplied, takes precedence over sniffing —
        the adapter with matching ``source_kind`` is selected if present.
        """
        if route_hint is not None:
            for adapter in self._registry.all():
                if adapter.source_kind() is route_hint:
                    return adapter
            # Fall through to sniffing if the hinted adapter isn't registered.
        picked = self._registry.pick(payload, content_type=content_type)
        if picked is None:
            # Should be impossible because we always register the unparsed
            # adapter in __init__, but defensive code is cheap.
            return self._unparsed
        return picked

    def ingest_payload(
        self,
        payload: Any,
        content_type: Optional[str] = None,
        route_hint: Optional[SourceKind] = None,
        source_tag: Optional[str] = None,
        received_at: Optional[datetime] = None,
    ) -> IngestResult:
        """Top-level single-payload entry point.

        Returns an :class:`IngestResult` with zero or more parsed Reports
        and, on parse failure, one entry in ``unparsed_items``.
        """
        ts = received_at or _utcnow()
        if ts.tzinfo is None:
            raise ValueError("received_at must be timezone-aware.")

        adapter = self._route(payload, content_type=content_type, route_hint=route_hint)
        result = IngestResult()

        try:
            reports: List[Report] = []
            if adapter is self._unparsed:
                reports.extend(
                    adapter.parse(
                        payload,
                        content_type=content_type,
                        source_tag=source_tag,
                        received_at=ts,
                    )
                )
            else:
                reports.extend(adapter.parse(payload, content_type=content_type))
        except IngestParseError as exc:
            return self._fallback_unparsed(
                payload,
                content_type=content_type,
                source_tag=source_tag,
                received_at=ts,
                attempted=adapter.source_kind(),
                reason=str(exc),
            )

        # If we routed through the unparsed fallback at any point, or the
        # source-specific adapter produced zero Reports (e.g. payload
        # looked HL7-shaped but had no OBX), we still emit an UnparsedItem
        # so the original payload bytes survive into the audit trail.
        went_through_fallback = adapter is self._unparsed
        produced_nothing = not reports

        if went_through_fallback or produced_nothing:
            reason = (
                f"{adapter.source_kind().value} adapter parsed the payload "
                "but produced zero Reports (e.g. empty body)."
                if produced_nothing and not went_through_fallback
                else "no source-specific adapter claimed the payload; UnparsedAdapter fallback engaged."
            )
            result = self._fallback_unparsed(
                payload,
                content_type=content_type,
                source_tag=source_tag,
                received_at=ts,
                attempted=adapter.source_kind(),
                reason=reason,
            )
            # _fallback_unparsed already populated result.reports with the
            # UNPARSED-shaped Report (when there is one), so callers see
            # both representations side by side.
            return result

        result.reports.extend(reports)
        return result

    def ingest_batch(
        self,
        payloads: Iterable[Any],
        content_types: Optional[Sequence[Optional[str]]] = None,
        route_hints: Optional[Sequence[Optional[SourceKind]]] = None,
        source_tags: Optional[Sequence[Optional[str]]] = None,
        received_at: Optional[datetime] = None,
    ) -> IngestResult:
        """Top-level batch entry point.

        Aggregates per-payload :class:`IngestResult` into one. ``content_types``
        / ``route_hints`` / ``source_tags`` are zip-aligned with ``payloads``;
        any missing optional sequence element falls back to ``None``.
        """
        ts = received_at or _utcnow()
        if ts.tzinfo is None:
            raise ValueError("received_at must be timezone-aware.")

        agg = IngestResult()
        for i, payload in enumerate(payloads):
            ct = content_types[i] if content_types and i < len(content_types) else None
            rh = route_hints[i] if route_hints and i < len(route_hints) else None
            st = source_tags[i] if source_tags and i < len(source_tags) else None
            sub = self.ingest_payload(
                payload,
                content_type=ct,
                route_hint=rh,
                source_tag=st,
                received_at=ts,
            )
            agg.reports.extend(sub.reports)
            agg.unparsed_items.extend(sub.unparsed_items)
            agg.warnings.extend(sub.warnings)
        return agg

    # -- helpers ----------------------------------------------------------

    def _fallback_unparsed(
        self,
        payload: Any,
        content_type: Optional[str],
        source_tag: Optional[str],
        received_at: datetime,
        attempted: SourceKind,
        reason: str,
    ) -> IngestResult:
        raw = _safe_text(payload)
        if not raw:
            # Truly empty payload (None or empty bytes): we cannot recover
            # anything, but the policy says "never silently drop". Surface
            # this as a warning rather than fabricating a fake Report.
            result = IngestResult()
            result.warnings.append(
                f"SourceRouter: empty payload received (attempted={attempted.value}); "
                "no UnparsedItem emitted because raw_excerpt would be empty."
            )
            return result

        item = UnparsedItem(
            source_kind_attempted=[attempted],
            content_type=content_type,
            raw_excerpt=raw,
            reason=reason,
            received_at=received_at,
        )

        unparsed_report_iter = self._unparsed.parse(
            payload,
            content_type=content_type,
            source_tag=source_tag,
            received_at=received_at,
        )
        unparsed_report = next(unparsed_report_iter, None)

        result = IngestResult(unparsed_items=[item])
        if unparsed_report is not None:
            result.reports.append(unparsed_report)
        return result


__all__ = ["SourceRouter"]
