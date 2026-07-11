"""``mcc search-report`` Typer CLI — natural-language query over a patient's reports.

Reads ingested ``Report`` payloads (JSON files or a directory of JSON files),
indexes them into a temporary SQLite vector store, runs the agentic
retrieval pipeline, and writes the resulting ``SearchResult`` JSON to disk.

By default the CLI uses the hash embedder + sqlite-vec store so it runs
without any model downloads. Pass ``--degraded`` to skip the LLM
re-ranker entirely (faster, deterministic, no network).

This subcommand is intentionally *file-in / file-out* — no DB, no
network calls beyond the (optional) LLM endpoint. That makes it
scriptable in CI and easy to reproduce for audit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer

from ..ingest.schema import Report
from ..retrieve import (
    AgenticRetriever,
    HashEmbedder,
    SqliteVecStore,
    build_default_retriever,
    embed_index,
)


app = typer.Typer(
    name="search-report",
    help="Run an agentic retrieval query against a patient's reports.",
    no_args_is_help=True,
    add_completion=False,
)


def _load_reports(path: Path) -> List[Report]:
    """Load reports from a JSON file or directory of JSON files."""
    if path.is_dir():
        out: List[Report] = []
        for p in sorted(path.glob("*.json")):
            out.extend(_load_reports(p))
        return out

    if not path.is_file():
        raise typer.BadParameter(f"input path not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise typer.BadParameter(
            f"expected JSON list or object at {path}; got {type(data).__name__}"
        )
    out: List[Report] = []
    for entry in data:
        if not isinstance(entry, dict):
            raise typer.BadParameter("each report payload must be a JSON object")
        out.append(Report.model_validate(entry))
    return out


@app.command()
def search_report(
    patient_id: str = typer.Option(
        ..., "--patient-id", "-p", help="Patient id; must match the ingested reports."
    ),
    query: str = typer.Option(
        ..., "--query", "-q", help="Natural-language query (e.g. '近三年空腹血糖变化')."
    ),
    input: Path = typer.Option(
        ...,
        "--input",
        "-i",
        exists=True,
        readable=True,
        help="Input JSON file or directory containing Report payloads.",
    ),
    out: Path = typer.Option(
        Path("./out"),
        "--out",
        "-o",
        help="Output file path; the SearchResult JSON is written here.",
    ),
    topk: int = typer.Option(
        20, "--topk", "-k", min=1, max=200, help="Maximum number of reports to return."
    ),
    degraded: bool = typer.Option(
        False,
        "--degraded/--no-degraded",
        help="Skip the LLM re-ranker (faster, deterministic, keyword + time only).",
    ),
    vector_store_path: Optional[Path] = typer.Option(
        None,
        "--vector-store",
        help="Optional path to a SQLite vector-store file; "
        "if omitted a fresh file is created next to the output and deleted on exit.",
    ),
) -> None:
    """Run an agentic retrieval query."""
    reports = _load_reports(input)
    if not reports:
        typer.echo(f"warning: no reports loaded from {input}", err=True)

    # Build a fresh SqliteVecStore so the CLI is self-contained.
    if vector_store_path is None:
        vector_store_path = out.parent / f".{out.stem}.vec.sqlite3"
    vector_store_path.parent.mkdir(parents=True, exist_ok=True)
    store = SqliteVecStore(dsn=f"sqlite:///{vector_store_path}")
    embedder = HashEmbedder()

    # Index all reports; ingest covers hash embedding + sqlite vec upsert.
    if reports:
        embed_index(embedder, store, reports)

    # Construct the retriever. When --degraded is set, don't pass an LLM client.
    if degraded:
        retriever = AgenticRetriever(
            embedder=embedder,
            vector_store=store,
            reports=reports,
            llm_client=None,
            topk=topk,
        )
    else:
        # build_default_retriever picks SglangClient which auto-degrades
        # when LLM_OPENAI_COMPAT_URL is unset.
        retriever = build_default_retriever(reports=reports, topk=topk)
        # Override embedder + vector_store with our explicit local ones.
        retriever.embedder = embedder
        retriever.vector_store = store

    result = retriever.search(query, patient_id, topk=topk)

    # Write the JSON output.
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Summary on stderr.
    typer.echo(
        f"wrote {out} (top_k={len(result.top_k_reports)}, degraded={result.degraded}, "
        f"llm_called={result.llm_called}, hallucination_discarded={result.hallucination_discarded})",
        err=True,
    )
    if result.degraded_reason:
        typer.echo(f"degraded_reason: {result.degraded_reason}", err=True)
    for w in result.warnings:
        typer.echo(f"warning: {w}", err=True)


__all__ = ["app"]


if __name__ == "__main__":  # pragma: no cover
    app()