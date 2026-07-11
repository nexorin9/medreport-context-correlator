"""Synthetic report generator for MCC benchmarks (T36).

Modules
-------

* :mod:`bench.synth.generator`  — :class:`SynthReportGenerator` and data classes.
* :mod:`bench.synth.payloads`   — payload builders (HL7 ORU / PACS PDF / FHIR JSON).
* :mod:`bench.synth.__main__`   — CLI entry (``python -m bench.synth``).

The generator produces three report formats in roughly the distribution
configured by ``type_dist`` (default: LIS 60% / PACS 25% / FHIR 15%) and
embeds *ground-truth* metadata (``expected_diff_points`` and
``expected_change_points``) so downstream :class:`mcc.diff.coverage.DiffCoverageScorer`
can score DiffPointDetector's output deterministically.
"""

from bench.synth.generator import (
    ExpectedChangePoint,
    ExpectedDiffPoint,
    SynthDataset,
    SynthReport,
    SynthReportGenerator,
    GenerationConfig,
)

__all__: list[str] = [
    "ExpectedChangePoint",
    "ExpectedDiffPoint",
    "GenerationConfig",
    "SynthDataset",
    "SynthReport",
    "SynthReportGenerator",
]