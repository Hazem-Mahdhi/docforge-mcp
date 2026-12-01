import base64
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from pypdf import PdfReader

from src.config import Settings, get_settings
from src.ingestion.retriever import MultimodalRetriever
from src.mcp_server.docx_engine import DocxTemplateEngine

mcp = FastMCP(
    "DocForge MCP",
    instructions=(
        "Local document search, page inspection, and deterministic Word "
        "template rendering tools."
    ),
)


@lru_cache
def _get_retriever() -> MultimodalRetriever:
    return MultimodalRetriever(settings=get_settings())


@lru_cache
def _get_template_engine() -> DocxTemplateEngine:
    return DocxTemplateEngine(settings=get_settings())


@mcp.tool()
def search_corpus(
    query: str,
    top_k: int = 3,
    collection_name: str | None = None,
) -> list[dict[str, Any]]:
    """Search the indexed document corpus and return ranked page metadata."""
    retrieval_results = _get_retriever().search(
        query=query,
        top_k=top_k,
        collection_name=collection_name,
    )
    return [
        {
            "source_filename": result.metadata.source_filename,
            "page_number": result.metadata.page_number,
            "score": result.similarity_score,
            "image_path": str(result.metadata.image_path),
            "fallback_text": result.metadata.fallback_text,
        }
        for result in retrieval_results
    ]


@mcp.tool()
def inspect_page_visual(source_filename: str, page_number: int) -> dict[str, Any]:
    """Return a rendered page image and its extracted PDF text."""
    settings = get_settings()
    image_path = _get_page_image_path(settings, source_filename, page_number)
    if not image_path.is_file():
        raise FileNotFoundError(f"Rendered page image does not exist: {image_path}")

    source_path = _get_source_pdf_path(settings, source_filename)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source PDF does not exist: {source_path}")

    reader = PdfReader(source_path)
    if page_number > len(reader.pages):
        raise ValueError(
            f"Page {page_number} is outside the source PDF range "
            f"(1-{len(reader.pages)})."
        )

    fallback_text = reader.pages[page_number - 1].extract_text() or ""
    image_bytes = image_path.read_bytes()
    return {
        "source_filename": source_filename,
        "page_number": page_number,
        "image_path": str(image_path),
        "content_type": "image/png",
        "image_base64": base64.b64encode(image_bytes).decode("ascii"),
        "fallback_text": fallback_text,
    }


@mcp.tool()
def list_docx_templates() -> list[dict[str, Any]]:
    """List Word templates and their required Jinja2 variables."""
    return [
        {
            "template_name": template_name,
            "required_variables": sorted(required_variables),
        }
        for template_name, required_variables in _get_template_engine()
        .list_templates()
        .items()
    ]


@mcp.tool()
def render_docx_template(
    template_name: str,
    context: dict[str, Any],
    output_filename: str,
    highlight_ai_fields: bool = True,
) -> str:
    """Render a validated context into a Word document and return its path."""
    output_path = _get_template_engine().render_template(
        template_name=template_name,
        context=context,
        output_filename=output_filename,
        highlight_ai_fields=highlight_ai_fields,
    )
    return str(output_path)


@mcp.resource(
    "templates://catalog",
    name="Word template catalog",
    description="Available DOCX templates and their required Jinja2 variables.",
    mime_type="application/json",
)
def template_catalog() -> str:
    """Expose the current template names and required variables as JSON."""
    return json.dumps(list_docx_templates(), ensure_ascii=False, indent=2)


def _get_page_image_path(
    settings: Settings,
    source_filename: str,
    page_number: int,
) -> Path:
    source_path = Path(source_filename)
    if (
        not source_filename
        or source_path.name != source_filename
        or "\\" in source_filename
        or source_path.suffix.lower() != ".pdf"
    ):
        raise ValueError("source_filename must be a PDF filename without a path.")
    if page_number < 1:
        raise ValueError("page_number must be greater than zero.")

    processed_pages = (settings.data_dir / "processed_pages").resolve()
    image_path = (
        processed_pages / source_path.stem / f"page_{page_number:04d}.png"
    ).resolve()
    if not image_path.is_relative_to(processed_pages):
        raise ValueError("Requested page path must stay within processed pages.")
    return image_path


def _get_source_pdf_path(settings: Settings, source_filename: str) -> Path:
    corpus_dir = settings.corpus_dir.resolve()
    source_path = (corpus_dir / source_filename).resolve()
    if not source_path.is_relative_to(corpus_dir):
        raise ValueError("Source PDF path must stay within the corpus directory.")
    return source_path


def main() -> None:
    """Run the MCP server over standard input/output."""
    mcp.run()


if __name__ == "__main__":
    main()
