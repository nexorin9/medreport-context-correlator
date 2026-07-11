"""Top-level ``mcc`` Typer CLI app.

Subcommand wiring:

* T6 — ``bundle``
* T8 — ``search-report``
* T11 — ``export-evidence``
* T13 — ``diff-report``
* T22 — ``citation``
* T32 — ``audit-search``
"""

from __future__ import annotations

import typer

from .audit_search import app as audit_search_app
from .bundle import app as bundle_app
from .bundle_append import app as bundle_append_app
from .citation import app as citation_app
from .diff_report import app as diff_report_app
from .export_evidence import app as export_evidence_app
from .model_history import app as model_history_app
from .query_inspect import app as query_inspect_app
from .search_report import app as search_report_app


# The top-level app is kept small so future subcommands can be added
# cleanly without breaking nested-command resolution.
app = typer.Typer(
    name="mcc",
    help="MedReport Context Correlator — long-context timeline bundle CLI.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

app.add_typer(bundle_app, name="bundle")
app.add_typer(bundle_append_app, name="bundle-append")
app.add_typer(search_report_app, name="search-report")
app.add_typer(diff_report_app, name="diff-report")
app.add_typer(export_evidence_app, name="export-evidence")
app.add_typer(query_inspect_app, name="query-inspect")
app.add_typer(citation_app, name="citation")
app.add_typer(audit_search_app, name="audit-search")
# T33 — model / prompt / schema version diff CLI
app.add_typer(model_history_app, name="model-history")


__all__ = ["app"]


if __name__ == "__main__":  # pragma: no cover - manual invocation
    app()