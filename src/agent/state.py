from pathlib import Path
from typing import TypedDict

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class PageCitation(BaseModel):
    """Source page citation retained alongside evidence and generated content."""

    model_config = ConfigDict(extra="forbid", strict=True)

    source_filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    image_path: Path
    score: float = Field(allow_inf_nan=False)
    excerpt: str | None = None


class GeneratedSection(BaseModel):
    """Generated section text and the source pages supporting it."""

    model_config = ConfigDict(extra="forbid", strict=True)

    text: str = Field(min_length=1)
    source_citations: list[PageCitation] = Field(default_factory=list)


class DocumentWorkflowState(TypedDict):
    """Typed state shared by nodes in the 90/10 document workflow graph."""

    template_name: str
    output_filename: str
    user_inputs: dict[str, JsonValue]
    target_sections: list[str]
    retrieved_evidence: dict[str, list[PageCitation]]
    generated_sections: dict[str, GeneratedSection]
    audit_feedback: list[str]
    retry_count: int
    final_export_path: str | None
