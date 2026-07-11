"""Adapter base classes for the MCC ingest pipeline.

Each upstream payload kind (HL7 v2 ORU^R01, PACS PDF, PACS DICOM SR, FHIR R4
DiagnosticReport, etc.) gets its own ``AbstractReportAdapter`` subclass.
The base class enforces a small but strict interface so ``SourceRouter``
can dispatch on capability rather than concrete type.

Why an ABC and not duck typing?
-------------------------------

* The router must reason about *which* source it routed to — ``source_kind``
  is recorded on every emitted ``Report`` for audit and downstream grouping.
* Adapter authors can implement a single ``can_handle`` and let the router
  pick them up; no central registration table to maintain.
* Tests can substitute lightweight stub adapters (see ``tests/test_ingest_router.py``)
  without poking at module-level globals.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable, Iterator, List

from .schema import Report, SourceKind


class IngestParseError(Exception):
    """Raised by an adapter when the upstream payload cannot be parsed.

    The router catches this, runs the UnparsedAdapter fallback, and records
    the exception's message in ``IngestResult.unparsed_items[i].reason``.
    Adapters MUST NOT silently swallow parse failures.
    """


class AbstractReportAdapter(ABC):
    """Abstract base class for all source-kind-specific report adapters.

    Adapters are stateless objects that turn upstream payloads into
    ``Report`` instances. They expose:

    * ``can_handle(payload, content_type=None) -> bool`` —
      cheap lookahead the router calls to decide which adapter to dispatch
      to. MUST be side-effect-free and deterministic.
    * ``parse(payload, content_type=None) -> Iterator[Report]`` —
      parse a single payload, yielding zero or more ``Report`` instances.
      Implementations should yield before raising so partial-batch progress
      is preserved; only raise ``IngestParseError`` for unrecoverable
      structural corruption.
    * ``source_kind() -> SourceKind`` —
      which ``SourceKind`` value the produced ``Report``s carry.

    Why ``Iterator[Report]`` instead of ``List[Report]``?

    Some upstream payloads (a FHIR Bundle with 200 DiagnosticReports, for
    example) produce many reports at once. An iterator lets the consumer
    stream them into the downstream pipeline without ever materializing the
    full list in memory.
    """

    @abstractmethod
    def source_kind(self) -> SourceKind:
        """Return the ``SourceKind`` this adapter's Reports carry."""
        raise NotImplementedError

    @abstractmethod
    def can_handle(self, payload: Any, content_type: str | None = None) -> bool:
        """Cheap, side-effect-free check whether this adapter can parse ``payload``.

        Implementations MUST NOT mutate ``payload``. ``content_type`` is the
        upstream content-type header if available (e.g. ``"application/pdf"``,
        ``"application/hl7-v2+er"``); adapters may use it to short-circuit
        sniffing.
        """
        raise NotImplementedError

    @abstractmethod
    def parse(self, payload: Any, content_type: str | None = None) -> Iterator[Report]:
        """Parse ``payload`` and yield zero or more ``Report`` instances.

        On structural corruption, raise ``IngestParseError``. The router
        will translate that into an ``UnparsedItem`` with the original
        bytes preserved.
        """
        raise NotImplementedError

    # -- conveniences used by SourceRouter ---------------------------------

    def parse_safely(self, payload: Any, content_type: str | None = None) -> List[Report]:
        """Materialize ``parse()`` into a list while converting exceptions
        into empty results. Use this only in tests / non-streaming contexts
        — production paths should iterate ``parse()`` directly so we don't
        duplicate memory cost.
        """
        return list(self.parse(payload, content_type=content_type))

    def parse_or_raise(self, payload: Any, content_type: str | None = None) -> List[Report]:
        """Wrap ``parse()`` so a single ``IngestParseError`` is surfaced.

        Useful for adapters (unit tests, audit replay tooling) that want
        to know *which* error occurred instead of just falling back.
        """
        out = list(self.parse(payload, content_type=content_type))
        if not out and not self.can_handle(payload, content_type=content_type):
            raise IngestParseError(
                f"{type(self).__name__}: can_handle() returned False for payload "
                f"of type {type(payload).__name__}"
            )
        return out


class AdapterRegistry:
    """Ordered collection of adapters the SourceRouter iterates over.

    Order matters: the router returns the *first* adapter whose
    ``can_handle`` is True. Authors who want a sniffier adapter to take
    priority should register it first.
    """

    def __init__(self, adapters: Iterable[AbstractReportAdapter] | None = None) -> None:
        self._adapters: list[AbstractReportAdapter] = []
        if adapters:
            for a in adapters:
                self.register(a)

    def register(self, adapter: AbstractReportAdapter) -> None:
        if not isinstance(adapter, AbstractReportAdapter):
            raise TypeError(
                f"register() expected AbstractReportAdapter subclass, got "
                f"{type(adapter).__name__}"
            )
        self._adapters.append(adapter)

    def all(self) -> List[AbstractReportAdapter]:
        return list(self._adapters)

    def pick(self, payload: Any, content_type: str | None = None) -> AbstractReportAdapter | None:
        for adapter in self._adapters:
            try:
                if adapter.can_handle(payload, content_type=content_type):
                    return adapter
            except Exception:
                # A flaky can_handle must not block the rest of the chain.
                continue
        return None


__all__ = [
    "AbstractReportAdapter",
    "AdapterRegistry",
    "IngestParseError",
]
