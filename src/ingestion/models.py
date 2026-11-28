from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class DocumentPageMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    image_path: Path
    source_filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    section_title: str | None = None
    fallback_text: str | None = None


class IndexedPage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    metadata: DocumentPageMetadata
    embedding: list[Annotated[list[float], Field(min_length=1)]] = Field(min_length=1)


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    metadata: DocumentPageMetadata
    similarity_score: float = Field(allow_inf_nan=False)
