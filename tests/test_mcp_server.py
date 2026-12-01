from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import pytest
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from mcp.shared.memory import create_connected_server_and_client_session
from PIL import Image
from pypdf import PdfWriter

import src.mcp_server.server as server_module
from src.config import Settings
from src.ingestion.models import DocumentPageMetadata, RetrievalResult
from src.mcp_server.docx_engine import (
    DocxTemplateEngine,
    MissingTemplateVariablesError,
)


class FakeRetriever:
    def __init__(self) -> None:
        self.search_arguments: dict[str, Any] | None = None

    def search(
        self,
        query: str,
        top_k: int = 3,
        collection_name: str | None = None,
    ) -> list[RetrievalResult]:
        self.search_arguments = {
            "query": query,
            "top_k": top_k,
            "collection_name": collection_name,
        }
        return [
            RetrievalResult(
                metadata=DocumentPageMetadata(
                    image_path=Path("data/processed_pages/project-brief/page_0001.png"),
                    source_filename="project-brief.pdf",
                    page_number=1,
                    fallback_text="Project delivery overview",
                ),
                similarity_score=0.94,
            )
        ]


def _create_template(template_path: Path) -> None:
    template_path.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    document.add_paragraph("Project: {{ project_title }}")
    document.add_paragraph("Executive summary: {{ executive_summary }}")
    document.save(template_path)


def _create_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        corpus_dir=tmp_path / "data" / "corpus",
        templates_dir=tmp_path / "data" / "templates",
        exports_dir=tmp_path / "data" / "exports",
    )


def _create_source_pdf(settings: Settings) -> None:
    source_path = settings.corpus_dir / "project-brief.pdf"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    with source_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    image_path = (
        settings.data_dir / "processed_pages" / source_path.stem / "page_0001.png"
    )
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), "white").save(image_path)


def test_docx_template_engine_discovers_required_variables(tmp_path: Path) -> None:
    settings = _create_settings(tmp_path)
    _create_template(settings.templates_dir / "project-brief.docx")
    engine = DocxTemplateEngine(settings)

    assert engine.get_required_variables("project-brief.docx") == {
        "project_title",
        "executive_summary",
    }
    assert engine.list_templates() == {
        "project-brief.docx": {"project_title", "executive_summary"}
    }


def test_docx_template_engine_raises_for_missing_variables(
    tmp_path: Path,
) -> None:
    settings = _create_settings(tmp_path)
    _create_template(settings.templates_dir / "project-brief.docx")
    engine = DocxTemplateEngine(settings)

    with pytest.raises(MissingTemplateVariablesError) as error:
        engine.render_template(
            template_name="project-brief.docx",
            context={"project_title": "Atlas"},
            output_filename="atlas-brief",
        )

    assert error.value.missing_variables == frozenset({"executive_summary"})


def test_docx_template_engine_renders_and_highlights_ai_content(
    tmp_path: Path,
) -> None:
    settings = _create_settings(tmp_path)
    _create_template(settings.templates_dir / "project-brief.docx")
    engine = DocxTemplateEngine(settings)

    output_path = engine.render_template(
        template_name="project-brief.docx",
        context={
            "project_title": "Atlas",
            "executive_summary": "AI-generated summary.",
            "__ai_generated_fields__": ["executive_summary"],
        },
        output_filename="atlas-brief",
    )

    rendered = Document(output_path)
    assert [paragraph.text for paragraph in rendered.paragraphs] == [
        "Project: Atlas",
        "Executive summary: AI-generated summary.",
    ]
    assert rendered.paragraphs[0].runs[-1].font.highlight_color is None
    assert rendered.paragraphs[1].runs[-1].font.highlight_color == WD_COLOR_INDEX.YELLOW


def _extract_tool_value(result: Any) -> Any:
    if result.isError:
        message = "\n".join(
            item.text for item in result.content if hasattr(item, "text")
        )
        raise AssertionError(f"MCP tool call failed: {message}")
    if result.structuredContent is not None:
        if set(result.structuredContent) == {"result"}:
            return result.structuredContent["result"]
        return result.structuredContent
    if len(result.content) == 1 and hasattr(result.content[0], "text"):
        return json.loads(result.content[0].text)
    raise AssertionError("MCP tool response did not contain structured JSON.")


async def _call_registered_tools(
    template_context: dict[str, Any],
) -> tuple[set[str], Any, Any, Any, Any]:
    async with create_connected_server_and_client_session(
        server_module.mcp,
        raise_exceptions=True,
    ) as session:
        await session.initialize()
        tools = await session.list_tools()
        tool_names = {tool.name for tool in tools.tools}

        template_result = await session.call_tool("list_docx_templates")
        rendered_result = await session.call_tool(
            "render_docx_template",
            {
                "template_name": "project-brief.docx",
                "context": template_context,
                "output_filename": "mcp-atlas-brief",
            },
        )
        search_result = await session.call_tool(
            "search_corpus",
            {
                "query": "project delivery",
                "top_k": 2,
                "collection_name": "test-projects",
            },
        )
        inspect_result = await session.call_tool(
            "inspect_page_visual",
            {"source_filename": "project-brief.pdf", "page_number": 1},
        )
        return (
            tool_names,
            _extract_tool_value(template_result),
            _extract_tool_value(rendered_result),
            _extract_tool_value(search_result),
            _extract_tool_value(inspect_result),
        )


def test_mcp_client_invokes_document_tools_and_mocked_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _create_settings(tmp_path)
    _create_template(settings.templates_dir / "project-brief.docx")
    _create_source_pdf(settings)
    fake_retriever = FakeRetriever()
    monkeypatch.setattr(server_module, "get_settings", lambda: settings)
    monkeypatch.setattr(server_module, "_get_retriever", lambda: fake_retriever)
    monkeypatch.setattr(
        server_module,
        "_get_template_engine",
        lambda: DocxTemplateEngine(settings),
    )
    context = {
        "project_title": "Atlas",
        "executive_summary": "AI-generated summary.",
        "__ai_generated_fields__": ["executive_summary"],
    }

    (
        tool_names,
        templates,
        output_filename,
        search_hits,
        page_inspection,
    ) = asyncio.run(_call_registered_tools(context))

    assert {
        "list_docx_templates",
        "render_docx_template",
        "search_corpus",
        "inspect_page_visual",
    }.issubset(tool_names)
    assert templates == [
        {
            "template_name": "project-brief.docx",
            "required_variables": ["executive_summary", "project_title"],
        }
    ]
    assert output_filename == str(settings.exports_dir / "mcp-atlas-brief.docx")
    assert search_hits == [
        {
            "source_filename": "project-brief.pdf",
            "page_number": 1,
            "score": 0.94,
            "image_path": "data/processed_pages/project-brief/page_0001.png",
            "fallback_text": "Project delivery overview",
        }
    ]
    assert fake_retriever.search_arguments == {
        "query": "project delivery",
        "top_k": 2,
        "collection_name": "test-projects",
    }
    assert page_inspection["source_filename"] == "project-brief.pdf"
    assert page_inspection["page_number"] == 1
    assert page_inspection["content_type"] == "image/png"
    assert (
        base64.b64decode(page_inspection["image_base64"])
        == (
            settings.data_dir / "processed_pages" / "project-brief" / "page_0001.png"
        ).read_bytes()
    )

    rendered = Document(settings.exports_dir / "mcp-atlas-brief.docx")
    assert rendered.paragraphs[0].text == "Project: Atlas"
    assert rendered.paragraphs[1].text == "Executive summary: AI-generated summary."
    assert rendered.paragraphs[1].runs[-1].font.highlight_color == WD_COLOR_INDEX.YELLOW
