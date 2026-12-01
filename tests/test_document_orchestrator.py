from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from pydantic import BaseModel

from src.agent.graph import (
    DocumentAuditError,
    DocumentOrchestrator,
    StructuredSectionDraft,
)
from src.agent.state import DocumentWorkflowState
from src.config import Settings
from src.ingestion.models import DocumentPageMetadata, RetrievalResult
from src.mcp_server.docx_engine import DocxTemplateEngine


class FakeRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(
        self,
        query: str,
        top_k: int = 3,
        collection_name: str | None = None,
    ) -> list[RetrievalResult]:
        self.queries.append(query)
        return [
            RetrievalResult(
                metadata=DocumentPageMetadata(
                    image_path=Path("data/processed_pages/source/page_0002.png"),
                    source_filename="source.pdf",
                    page_number=2,
                    fallback_text="Latency improved by 20 percent.",
                ),
                similarity_score=0.93,
            )
        ]


class FakeCompletions:
    def __init__(self, drafts: list[StructuredSectionDraft]) -> None:
        self.drafts = drafts
        self.call_count = 0
        self.response_formats: list[type[BaseModel]] = []

    def parse(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        response_format: type[BaseModel],
    ) -> SimpleNamespace:
        self.response_formats.append(response_format)
        draft = self.drafts[self.call_count]
        self.call_count += 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(parsed=draft),
                )
            ]
        )


class FakeOpenAI:
    def __init__(self, drafts: list[StructuredSectionDraft]) -> None:
        self.completions = FakeCompletions(drafts)
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(completions=self.completions),
        )


def _create_orchestrator(
    tmp_path: Path,
    drafts: list[StructuredSectionDraft],
    max_retries: int = 2,
) -> tuple[DocumentOrchestrator, FakeRetriever, FakeOpenAI]:
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir(parents=True)
    template_path = templates_dir / "brief.docx"
    template = Document()
    template.add_heading("{{ project_title }}", level=1)
    template.add_paragraph("{{ executive_summary }}")
    template.save(template_path)

    settings = Settings(
        templates_dir=templates_dir,
        exports_dir=tmp_path / "exports",
    )
    retriever = FakeRetriever()
    openai_client = FakeOpenAI(drafts)
    orchestrator = DocumentOrchestrator(
        settings=settings,
        retriever=retriever,
        template_engine=DocxTemplateEngine(settings),
        openai_client=openai_client,  # type: ignore[arg-type]
        max_retries=max_retries,
    )
    return orchestrator, retriever, openai_client


def _workflow_state() -> DocumentWorkflowState:
    return {
        "template_name": "brief.docx",
        "output_filename": "project-brief",
        "user_inputs": {"project_title": "Atlas"},
        "target_sections": [],
        "retrieved_evidence": {},
        "generated_sections": {},
        "audit_feedback": [],
        "retry_count": 0,
        "final_export_path": None,
    }


def _cited_draft() -> StructuredSectionDraft:
    return StructuredSectionDraft(
        text="Latency improved by 20 percent.",
        citations=[
            {
                "source_filename": "source.pdf",
                "page_number": 2,
            }
        ],
    )


def test_orchestrator_plans_retrieves_retries_and_renders(
    tmp_path: Path,
) -> None:
    orchestrator, retriever, openai_client = _create_orchestrator(
        tmp_path,
        drafts=[
            StructuredSectionDraft(text="Latency improved."),
            _cited_draft(),
        ],
    )

    result = orchestrator.invoke(_workflow_state())

    assert result["target_sections"] == ["executive_summary"]
    assert result["retry_count"] == 1
    assert result["audit_feedback"] == []
    assert result["final_export_path"] == str(
        tmp_path / "exports" / "project-brief.docx"
    )
    assert len(result["retrieved_evidence"]["executive_summary"]) == 1
    citation = result["generated_sections"]["executive_summary"].source_citations[0]
    assert citation.source_filename == "source.pdf"
    assert citation.page_number == 2
    assert "[source.pdf, p.2]" in result["generated_sections"]["executive_summary"].text
    assert len(retriever.queries) == 1
    assert openai_client.completions.call_count == 2
    assert all(
        response_format is StructuredSectionDraft
        for response_format in openai_client.completions.response_formats
    )

    rendered = Document(result["final_export_path"])
    assert rendered.paragraphs[0].text == "Atlas"
    assert "[source.pdf, p.2]" in rendered.paragraphs[1].text
    assert rendered.paragraphs[1].runs[-1].font.highlight_color == WD_COLOR_INDEX.YELLOW


def test_orchestrator_raises_after_maximum_audit_retries(
    tmp_path: Path,
) -> None:
    orchestrator, _, openai_client = _create_orchestrator(
        tmp_path,
        drafts=[
            StructuredSectionDraft(text="Uncited first attempt."),
            StructuredSectionDraft(text="Uncited second attempt."),
        ],
        max_retries=1,
    )

    with pytest.raises(DocumentAuditError) as error:
        orchestrator.invoke(_workflow_state())

    assert error.value.retry_count == 1
    assert "no valid source citations" in str(error.value)
    assert openai_client.completions.call_count == 2


def test_orchestrator_retries_empty_section_text(
    tmp_path: Path,
) -> None:
    orchestrator, _, openai_client = _create_orchestrator(
        tmp_path,
        drafts=[
            StructuredSectionDraft(
                text="   ",
                citations=[
                    {
                        "source_filename": "source.pdf",
                        "page_number": 2,
                    }
                ],
            ),
            _cited_draft(),
        ],
    )

    result = orchestrator.invoke(_workflow_state())

    assert result["retry_count"] == 1
    assert result["final_export_path"] is not None
    assert openai_client.completions.call_count == 2


def test_orchestrator_retries_unretrieved_inline_citations(
    tmp_path: Path,
) -> None:
    orchestrator, _, openai_client = _create_orchestrator(
        tmp_path,
        drafts=[
            StructuredSectionDraft(
                text="Claim from [fabricated.pdf, p.9].",
                citations=[
                    {
                        "source_filename": "source.pdf",
                        "page_number": 2,
                    }
                ],
            ),
            _cited_draft(),
        ],
    )

    result = orchestrator.invoke(_workflow_state())

    assert result["retry_count"] == 1
    assert (
        "fabricated.pdf" not in result["generated_sections"]["executive_summary"].text
    )
    assert openai_client.completions.call_count == 2


def test_orchestrator_rejects_invalid_retry_configuration(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="max_retries"):
        DocumentOrchestrator(
            settings=Settings(
                templates_dir=tmp_path,
                exports_dir=tmp_path / "exports",
            ),
            retriever=FakeRetriever(),  # type: ignore[arg-type]
            template_engine=DocxTemplateEngine(),
            openai_client=FakeOpenAI([]),  # type: ignore[arg-type]
            max_retries=-1,
        )
