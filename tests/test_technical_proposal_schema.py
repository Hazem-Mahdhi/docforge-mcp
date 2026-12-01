from pathlib import Path

import pytest
from docx import Document
from pydantic import ValidationError

from src.config import Settings
from src.domains.technical_proposal.schema import (
    ProposalCitation,
    TechnicalProposalData,
    create_sample_proposal_template,
)
from src.mcp_server.docx_engine import DocxTemplateEngine


def _sample_proposal() -> TechnicalProposalData:
    return TechnicalProposalData(
        project_title="Atlas Modernization",
        client_name="Example Client",
        executive_summary="A phased modernization plan.",
        technical_architecture="A secure modular service architecture.",
        benchmark_highlights=[
            "Reduced processing latency by 30%.",
            "Improved throughput under peak load.",
        ],
        citations_appendix=[
            ProposalCitation(
                source_filename="benchmark.pdf",
                page_number=4,
                description="Load test results.",
            )
        ],
    )


def test_technical_proposal_schema_validates_content() -> None:
    proposal = _sample_proposal()

    assert proposal.project_title == "Atlas Modernization"
    assert len(proposal.benchmark_highlights) == 2
    assert proposal.citations_appendix[0].page_number == 4


def test_technical_proposal_schema_rejects_extra_and_empty_values() -> None:
    with pytest.raises(ValidationError):
        TechnicalProposalData.model_validate(
            {
                **_sample_proposal().model_dump(),
                "unrecognized_field": "not allowed",
            }
        )

    with pytest.raises(ValidationError):
        TechnicalProposalData(
            project_title="",
            client_name="Example Client",
            executive_summary="Summary",
            technical_architecture="Architecture",
            benchmark_highlights=["Valid highlight"],
        )


def test_sample_proposal_template_has_all_schema_variables(
    tmp_path: Path,
) -> None:
    template_path = create_sample_proposal_template(tmp_path / "templates")
    required_variables = DocxTemplateEngine(
        Settings(templates_dir=tmp_path / "templates")
    ).get_required_variables(template_path.name)

    assert required_variables == {
        "project_title",
        "client_name",
        "executive_summary",
        "technical_architecture",
        "benchmark_highlights",
        "citations_appendix",
    }


def test_sample_proposal_template_renders_list_fields(
    tmp_path: Path,
) -> None:
    templates_dir = tmp_path / "templates"
    exports_dir = tmp_path / "exports"
    template_path = create_sample_proposal_template(templates_dir)
    engine = DocxTemplateEngine(
        Settings(templates_dir=templates_dir, exports_dir=exports_dir)
    )

    output_path = engine.render_template(
        template_name=template_path.name,
        context=_sample_proposal().model_dump(mode="json"),
        output_filename="atlas-proposal",
        highlight_ai_fields=False,
    )
    rendered = Document(output_path)
    rendered_text = "\n".join(paragraph.text for paragraph in rendered.paragraphs)

    assert "Atlas Modernization" in rendered_text
    assert "Reduced processing latency by 30%." in rendered_text
    assert "Improved throughput under peak load." in rendered_text
    assert "benchmark.pdf, page 4: Load test results." in rendered_text
