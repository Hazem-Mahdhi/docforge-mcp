"""Command-line tools for local DocForge ingestion and document generation."""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from src.agent.graph import DocumentOrchestrator
from src.agent.state import DocumentWorkflowState
from src.config import Settings, get_settings
from src.domains.technical_proposal.schema import create_sample_proposal_template
from src.ingestion.indexer import MultimodalIndexer
from src.ingestion.retriever import MultimodalRetriever

app = typer.Typer(
    name="docforge",
    help="Index documents, search corpus pages, and generate cited DOCX drafts.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def ingest(
    pdf_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="PDF file to index.",
        ),
    ],
    collection: Annotated[
        str | None,
        typer.Option(
            "--collection",
            help="Qdrant collection name; defaults to the configured collection.",
        ),
    ] = None,
) -> None:
    """Render and index PDF pages in Qdrant."""
    settings = _settings_with_collection(collection)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        progress.add_task(f"Indexing {pdf_path.name}...", total=None)
        indexer = MultimodalIndexer(settings=settings)
        try:
            indexed_pages = indexer.index_pdf(pdf_path)
        finally:
            indexer.client.close()
    console.print(
        f"Indexed [bold]{indexed_pages}[/bold] pages from [cyan]{pdf_path}[/cyan] "
        f"into [green]{settings.qdrant_collection_name}[/green]."
    )


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Text query to search for.")],
    top_k: Annotated[
        int,
        typer.Option("--top-k", min=1, help="Maximum number of pages to return."),
    ] = 3,
) -> None:
    """Search the configured Qdrant collection with ColQwen2."""
    retriever = MultimodalRetriever(settings=get_settings())
    try:
        results = retriever.search(query=query, top_k=top_k)
    finally:
        retriever.client.close()

    table = Table(title="Corpus search results")
    table.add_column("Rank", justify="right", style="cyan")
    table.add_column("Score (MaxSim)", justify="right", style="green")
    table.add_column("Source")
    table.add_column("Page", justify="right")
    table.add_column("Extracted text", overflow="fold")
    for rank, result in enumerate(results, start=1):
        table.add_row(
            str(rank),
            f"{result.similarity_score:.4f}",
            result.metadata.source_filename,
            str(result.metadata.page_number),
            result.metadata.fallback_text or "",
        )
    console.print(table)


@app.command()
def generate(
    template: Annotated[
        str,
        typer.Option("--template", help="DOCX template filename."),
    ],
    output: Annotated[
        str,
        typer.Option("--output", help="Output filename for the generated DOCX."),
    ],
    input_values: Annotated[
        list[str],
        typer.Option(
            "--input",
            help="Human-provided field as key=value. Repeat for multiple fields.",
        ),
    ],
) -> None:
    """Generate an evidence-grounded document using a DOCX template."""
    user_inputs = _parse_user_inputs(input_values)
    state: DocumentWorkflowState = {
        "template_name": template,
        "output_filename": output,
        "user_inputs": user_inputs,
        "target_sections": [],
        "retrieved_evidence": {},
        "generated_sections": {},
        "audit_feedback": [],
        "retry_count": 0,
        "final_export_path": None,
    }

    orchestrator = DocumentOrchestrator(settings=get_settings())
    try:
        result = orchestrator.invoke(state)
    finally:
        orchestrator.retriever.client.close()
        orchestrator.openai_client.close()
    _print_generation_summary(result)


@app.command("setup-demo")
def setup_demo() -> None:
    """Create the sample technical proposal template."""
    template_path = create_sample_proposal_template(get_settings().templates_dir)
    console.print(f"Created demo template: [green]{template_path}[/green]")


def _settings_with_collection(collection: str | None) -> Settings:
    settings = get_settings()
    if collection is None:
        return settings
    if not collection.strip():
        raise typer.BadParameter("--collection must not be empty.")
    return settings.model_copy(update={"qdrant_collection_name": collection.strip()})


def _parse_user_inputs(input_values: list[str]) -> dict[str, str]:
    user_inputs: dict[str, str] = {}
    for input_value in input_values:
        key, separator, value = input_value.partition("=")
        if not separator or not key.strip():
            raise typer.BadParameter(
                f"Invalid --input {input_value!r}; expected key=value."
            )
        key = key.strip()
        if key in user_inputs:
            raise typer.BadParameter(f"Duplicate --input key {key!r}.")
        user_inputs[key] = value
    return user_inputs


def _print_generation_summary(result: DocumentWorkflowState) -> None:
    table = Table(title="Drafted sections")
    table.add_column("Section")
    table.add_column("Confidence (mean cited MaxSim)", justify="right")
    table.add_column("Cited pages", overflow="fold")

    for section_name, generated_section in result["generated_sections"].items():
        citations = generated_section.source_citations
        confidence = (
            sum(citation.score for citation in citations) / len(citations)
            if citations
            else None
        )
        cited_pages = ", ".join(
            f"{citation.source_filename}, p.{citation.page_number}"
            for citation in citations
        )
        table.add_row(
            section_name,
            f"{confidence:.3f}" if confidence is not None else "N/A",
            cited_pages or "None",
        )

    console.print(table)
    export_path = result["final_export_path"]
    if export_path is None:
        raise RuntimeError("The workflow completed without producing an export path.")
    console.print(f"Draft exported to [green]{export_path}[/green]")


if __name__ == "__main__":
    app()
