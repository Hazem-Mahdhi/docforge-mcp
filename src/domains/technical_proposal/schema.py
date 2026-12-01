from pathlib import Path

from docx import Document
from pydantic import BaseModel, ConfigDict, Field


class ProposalCitation(BaseModel):
    """Citation entry included in a technical proposal appendix."""

    model_config = ConfigDict(extra="forbid", strict=True)

    source_filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    description: str = Field(min_length=1)


class TechnicalProposalData(BaseModel):
    """Validated content for rendering a technical proposal document."""

    model_config = ConfigDict(extra="forbid", strict=True)

    project_title: str = Field(min_length=1)
    client_name: str = Field(min_length=1)
    executive_summary: str = Field(min_length=1)
    technical_architecture: str = Field(min_length=1)
    benchmark_highlights: list[str] = Field(min_length=1)
    citations_appendix: list[ProposalCitation] = Field(default_factory=list)


def create_sample_proposal_template(
    templates_dir: Path | None = None,
) -> Path:
    """Create the Jinja2 DOCX template used to render technical proposals."""
    template_directory = templates_dir or Path("data/templates")
    template_directory.mkdir(parents=True, exist_ok=True)
    template_path = template_directory / "technical_proposal.docx"

    document = Document()
    document.add_heading("{{ project_title }}", level=0)
    document.add_paragraph("Prepared for {{ client_name }}")

    document.add_heading("Executive Summary", level=1)
    document.add_paragraph("{{ executive_summary }}")

    document.add_heading("Technical Architecture", level=1)
    document.add_paragraph("{{ technical_architecture }}")

    document.add_heading("Benchmark Highlights", level=1)
    document.add_paragraph("{%p for highlight in benchmark_highlights %}")
    document.add_paragraph("{{ highlight }}")
    document.add_paragraph("{%p endfor %}")

    document.add_heading("Citations Appendix", level=1)
    document.add_paragraph("{%p for citation in citations_appendix %}")
    document.add_paragraph(
        "{{ citation.source_filename }}, page {{ citation.page_number }}: "
        "{{ citation.description }}"
    )
    document.add_paragraph("{%p endfor %}")

    document.save(template_path)
    return template_path
