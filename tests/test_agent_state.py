from pathlib import Path

import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from src.agent.state import (
    DocumentWorkflowState,
    GeneratedSection,
    PageCitation,
)


def test_document_workflow_state_is_accepted_by_langgraph() -> None:
    def finish(state: DocumentWorkflowState) -> dict[str, int]:
        return {"retry_count": state["retry_count"]}

    graph_builder = StateGraph(DocumentWorkflowState)
    graph_builder.add_node("finish", finish)
    graph_builder.add_edge(START, "finish")
    graph_builder.add_edge("finish", END)
    graph = graph_builder.compile()

    result = graph.invoke(
        {
            "template_name": "technical_proposal.docx",
            "output_filename": "proposal",
            "user_inputs": {"client_name": "Example Client", "budget": 1000},
            "target_sections": ["executive_summary"],
            "retrieved_evidence": {},
            "generated_sections": {},
            "audit_feedback": [],
            "retry_count": 2,
            "final_export_path": None,
        }
    )

    assert result["retry_count"] == 2
    assert result["user_inputs"]["budget"] == 1000


def test_generated_section_preserves_validated_source_citations() -> None:
    citation = PageCitation(
        source_filename="source.pdf",
        page_number=2,
        image_path=Path("data/processed_pages/source/page_0002.png"),
        score=0.91,
        excerpt="Validated source excerpt.",
    )

    section = GeneratedSection(
        text="Generated technical summary.",
        source_citations=[citation],
    )

    assert section.source_citations == [citation]


@pytest.mark.parametrize(
    "citation_data",
    [
        {
            "source_filename": "source.pdf",
            "page_number": 0,
            "image_path": Path("page.png"),
            "score": 0.8,
        },
        {
            "source_filename": "source.pdf",
            "page_number": 1,
            "image_path": Path("page.png"),
            "score": float("inf"),
        },
        {
            "source_filename": "source.pdf",
            "page_number": 1,
            "image_path": Path("page.png"),
            "score": 0.8,
            "unrecognized": "value",
        },
    ],
)
def test_page_citation_rejects_invalid_data(
    citation_data: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        PageCitation.model_validate(citation_data)
