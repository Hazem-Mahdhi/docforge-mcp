from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace

import pytest
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from src.agent.graph import DocumentOrchestrator, StructuredSectionDraft
from src.agent.state import DocumentWorkflowState
from src.config import Settings
from src.domains.technical_proposal.schema import create_sample_proposal_template
from src.ingestion.indexer import MultimodalIndexer
from src.ingestion.models import DocumentPageMetadata, RetrievalResult
from src.ingestion.retriever import MultimodalRetriever
from src.mcp_server.docx_engine import DocxTemplateEngine


class MockRetriever:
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
                    image_path=Path("data/processed_pages/report/page_0003.png"),
                    source_filename="report.pdf",
                    page_number=3,
                    fallback_text="The measured retrieval latency was 42 ms.",
                ),
                similarity_score=0.91,
            )
        ]


class MockCompletions:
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
                SimpleNamespace(message=SimpleNamespace(parsed=draft)),
            ]
        )


class MockOpenAI:
    def __init__(self, drafts: list[StructuredSectionDraft]) -> None:
        self.completions = MockCompletions(drafts)
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(completions=self.completions),
        )


def _create_orchestrator(
    tmp_path: Path,
    drafts: list[StructuredSectionDraft],
) -> tuple[DocumentOrchestrator, MockRetriever, MockOpenAI]:
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir(parents=True)
    template = Document()
    template.add_heading("{{ project_title }}", level=1)
    template.add_paragraph("{{ executive_summary }}")
    template.save(templates_dir / "workflow.docx")

    settings = Settings(
        templates_dir=templates_dir,
        exports_dir=tmp_path / "exports",
    )
    retriever = MockRetriever()
    openai_client = MockOpenAI(drafts)
    orchestrator = DocumentOrchestrator(
        settings=settings,
        retriever=retriever,  # type: ignore[arg-type]
        template_engine=DocxTemplateEngine(settings),
        openai_client=openai_client,  # type: ignore[arg-type]
    )
    return orchestrator, retriever, openai_client


def _initial_state() -> DocumentWorkflowState:
    return {
        "template_name": "workflow.docx",
        "output_filename": "workflow-output",
        "user_inputs": {"project_title": "Atlas"},
        "target_sections": [],
        "retrieved_evidence": {},
        "generated_sections": {},
        "audit_feedback": [],
        "retry_count": 0,
        "final_export_path": None,
    }


def _valid_draft() -> StructuredSectionDraft:
    return StructuredSectionDraft(
        text="The measured retrieval latency was 42 ms.",
        citations=[
            {
                "source_filename": "report.pdf",
                "page_number": 3,
            }
        ],
    )


def test_stategraph_retries_uncited_draft_then_renders_highlighted_docx(
    tmp_path: Path,
) -> None:
    orchestrator, retriever, openai_client = _create_orchestrator(
        tmp_path,
        [
            StructuredSectionDraft(text="Latency was low."),
            _valid_draft(),
        ],
    )

    updates = list(
        orchestrator.graph.stream(
            _initial_state(),
            stream_mode="updates",
        )
    )
    transition_order = [next(iter(update)) for update in updates]

    assert transition_order == [
        "plan_sections",
        "retrieve_evidence",
        "draft_sections",
        "audit_and_render",
        "draft_sections",
        "audit_and_render",
    ]
    assert len(retriever.queries) == 1
    assert openai_client.completions.call_count == 2
    assert all(
        response_format is StructuredSectionDraft
        for response_format in openai_client.completions.response_formats
    )

    final_update = updates[-1]["audit_and_render"]
    output_path = Path(final_update["final_export_path"])
    assert output_path.is_file()
    document = Document(output_path)
    assert document.paragraphs[0].text == "Atlas"
    assert "[report.pdf, p.3]" in document.paragraphs[1].text
    assert document.paragraphs[1].runs[-1].font.highlight_color == WD_COLOR_INDEX.YELLOW


def test_stategraph_renders_without_retry_when_citations_are_valid(
    tmp_path: Path,
) -> None:
    orchestrator, retriever, openai_client = _create_orchestrator(
        tmp_path,
        [_valid_draft()],
    )

    result = orchestrator.invoke(_initial_state())

    assert result["retry_count"] == 0
    assert result["audit_feedback"] == []
    assert result["final_export_path"] is not None
    assert Path(result["final_export_path"]).is_file()
    assert len(retriever.queries) == 1
    assert openai_client.completions.call_count == 1


def _sample_report_is_indexed(settings: Settings, source_filename: str) -> bool:
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )
    try:
        if not client.collection_exists(settings.qdrant_collection_name):
            return False
        records, _ = client.scroll(
            collection_name=settings.qdrant_collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source_filename",
                        match=models.MatchValue(value=source_filename),
                    )
                ]
            ),
            limit=1,
            with_payload=["source_filename", "image_path"],
            with_vectors=False,
        )
        return bool(records)
    finally:
        client.close()


@pytest.mark.integration
def test_full_technical_proposal_workflow_against_indexed_colpali_paper() -> None:
    settings = Settings()
    sample_report = settings.corpus_dir / "sample_report.pdf"
    if not sample_report.is_file():
        pytest.skip(f"Integration PDF is missing: {sample_report}")

    template_path = create_sample_proposal_template(settings.templates_dir)
    if not _sample_report_is_indexed(settings, sample_report.name):
        indexer = MultimodalIndexer(settings=settings, batch_size=1, dpi=150)
        try:
            indexed_page_count = indexer.index_pdf(sample_report)
            assert indexed_page_count > 0
        finally:
            indexer.client.close()
            del indexer
            gc.collect()

    orchestrator = DocumentOrchestrator(
        settings=settings,
        retriever=MultimodalRetriever(settings=settings),
        template_engine=DocxTemplateEngine(settings),
        max_retries=2,
    )
    initial_state: DocumentWorkflowState = {
        "template_name": template_path.name,
        "output_filename": "acme_proposal",
        "user_inputs": {
            "client_name": "Acme Corp",
            "project_title": "Enterprise Multimodal RAG Deployment",
        },
        "target_sections": [],
        "retrieved_evidence": {},
        "generated_sections": {},
        "audit_feedback": [],
        "retry_count": 0,
        "final_export_path": None,
    }

    result = orchestrator.invoke(initial_state)
    output_path = settings.exports_dir / "acme_proposal.docx"

    assert result["final_export_path"] == str(output_path)
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
