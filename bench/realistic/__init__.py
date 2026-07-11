"""Realistic-scale PatientReportBundle benchmark package (T39).

Modules
-------

* :mod:`bench.realistic.run_realistic` — main runner: builds 1 patient × N
  years × ~M reports/yr, runs ``PatientReportBundleAssembler.assemble``,
  warm re-runs (prefix-cache analogue), and incremental append latencies.

CLI::

    PYTHONPATH=src python -m bench.realistic.run_realistic \\
        --reports 500 --years 10 --seed 20260711 --warm-reruns 3

Outputs:
    ``bench/realistic/out/realistic_report.json``
    ``bench/realistic/out/realistic_report.md``
"""

from bench.realistic.run_realistic import (
    RealisticBucket,
    RealisticReport,
    run,
)

__all__: list[str] = [
    "RealisticBucket",
    "RealisticReport",
    "run",
]
