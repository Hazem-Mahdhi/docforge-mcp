from __future__ import annotations

import gc
from pathlib import Path
from typing import TypeAlias

import pytest
import torch
from PIL import Image, ImageDraw, ImageFont
from qdrant_client import models
from qdrant_client.http.models import QueryResponse

from src.config import Settings
from src.ingestion.indexer import MultimodalIndexer
from src.ingestion.models import RetrievalResult
from src.ingestion.retriever import MultimodalRetriever

QueryArgument: TypeAlias = str | int | bool | list[list[float]]


class FakeInputs(dict[str, int]):
    def to(self, device: torch.device) -> FakeInputs:
        return self


class FakeEmbeddings:
    def __init__(self, vectors: list[list[list[float]]]) -> None:
        self.vectors = vectors

    def detach(self) -> FakeEmbeddings:
        return self

    def float(self) -> FakeEmbeddings:
        return self

    def cpu(self) -> FakeEmbeddings:
        return self

    def tolist(self) -> list[list[list[float]]]:
        return self.vectors


class FakeModel:
    def __call__(self, **inputs: int) -> FakeEmbeddings:
        return FakeEmbeddings([[[0.1, 0.2], [0.3, 0.4]]])


class FakeQueryProcessor:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def process_queries(self, texts: list[str]) -> FakeInputs:
        self.queries.extend(texts)
        return FakeInputs(count=len(texts))


class FakeClient:
    def __init__(self, points: list[models.ScoredPoint] | None = None) -> None:
        self.points = points or []
        self.query_arguments: dict[str, QueryArgument] | None = None

    def query_points(
        self,
        collection_name: str,
        query: list[list[float]],
        limit: int,
        with_payload: bool,
    ) -> QueryResponse:
        self.query_arguments = {
            "collection_name": collection_name,
            "query": query,
            "limit": limit,
            "with_payload": with_payload,
        }
        return QueryResponse(points=self.points)


def _create_retriever(points: list[models.ScoredPoint]) -> MultimodalRetriever:
    retriever = MultimodalRetriever.__new__(MultimodalRetriever)
    retriever.settings = Settings(qdrant_collection_name="configured-pages")
    retriever.device = torch.device("cpu")
    retriever.model = FakeModel()
    retriever.processor = FakeQueryProcessor()
    retriever.client = FakeClient(points)
    return retriever


def test_search_encodes_query_and_returns_ranked_metadata() -> None:
    points = [
        models.ScoredPoint(
            id="page-2",
            version=1,
            score=0.92,
            payload={
                "image_path": "data/processed_pages/report/page_0002.png",
                "source_filename": "report.pdf",
                "page_number": 2,
                "section_title": "Quarterly Results",
                "fallback_text": "Revenue table",
            },
        ),
        models.ScoredPoint(
            id="page-1",
            version=1,
            score=0.71,
            payload={
                "image_path": "data/processed_pages/report/page_0001.png",
                "source_filename": "report.pdf",
                "page_number": 1,
                "section_title": None,
                "fallback_text": "Introduction",
            },
        ),
    ]
    retriever = _create_retriever(points)

    results = retriever.search(
        query="quarterly revenue table",
        top_k=2,
        collection_name="override-pages",
    )

    assert [result.metadata.page_number for result in results] == [2, 1]
    assert [result.similarity_score for result in results] == [0.92, 0.71]
    assert results[0].metadata.image_path == Path(
        "data/processed_pages/report/page_0002.png"
    )
    assert retriever.processor.queries == ["quarterly revenue table"]
    assert retriever.client.query_arguments == {
        "collection_name": "override-pages",
        "query": [[0.1, 0.2], [0.3, 0.4]],
        "limit": 2,
        "with_payload": True,
    }


@pytest.mark.parametrize(
    ("query", "top_k"),
    [("", 3), ("   ", 3), ("valid query", 0), ("valid query", -1)],
)
def test_search_rejects_invalid_input(query: str, top_k: int) -> None:
    retriever = _create_retriever([])

    with pytest.raises(ValueError):
        retriever.search(query=query, top_k=top_k)


def test_search_rejects_empty_collection_override() -> None:
    retriever = _create_retriever([])

    with pytest.raises(ValueError, match="collection_name"):
        retriever.search(query="valid query", collection_name=" ")


@pytest.mark.integration
def test_index_and_retrieve_table_page(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "multimodal-rag-sample.pdf"
    font = ImageFont.load_default(size=48)
    cover = Image.new("RGB", (1200, 1600), "white")
    cover_draw = ImageDraw.Draw(cover)
    cover_draw.text((100, 200), "PROJECT OVERVIEW", fill="black", font=font)
    cover_draw.text(
        (100, 300),
        "This page contains introductory text only.",
        fill="black",
        font=font,
    )

    table_page = Image.new("RGB", (1200, 1600), "white")
    table_draw = ImageDraw.Draw(table_page)
    table_draw.text(
        (100, 120),
        "NORTHSTAR QUARTERLY REVENUE TABLE",
        fill="black",
        font=font,
    )
    table_draw.rectangle((100, 240, 1100, 720), outline="black", width=5)
    for x_position in (450, 775):
        table_draw.line((x_position, 240, x_position, 720), fill="black", width=4)
    for y_position in (360, 480, 600):
        table_draw.line((100, y_position, 1100, y_position), fill="black", width=4)
    table_draw.text((120, 270), "Quarter", fill="black", font=font)
    table_draw.text((470, 270), "Revenue", fill="black", font=font)
    table_draw.text((795, 270), "Growth", fill="black", font=font)
    table_draw.text((120, 390), "Q1", fill="black", font=font)
    table_draw.text((470, 390), "$1.2M", fill="black", font=font)
    table_draw.text((795, 390), "12%", fill="black", font=font)
    cover.save(
        pdf_path,
        format="PDF",
        save_all=True,
        append_images=[table_page],
        resolution=100,
    )
    cover.close()
    table_page.close()

    settings = Settings(
        data_dir=tmp_path,
        qdrant_collection_name="multimodal-rag-integration",
    )
    indexer = MultimodalIndexer(settings=settings, batch_size=2, dpi=150)
    assert indexer.index_pdf(pdf_path) == 2
    indexer.client.close()
    del indexer
    gc.collect()

    retriever = MultimodalRetriever(settings=settings)
    results = retriever.search(
        "the Northstar quarterly revenue table showing revenue and growth",
        top_k=2,
    )

    assert results
    assert results[0].metadata.page_number == 2
    assert results[0].metadata.source_filename == pdf_path.name
    assert results[0].metadata.image_path.is_file()
    assert isinstance(results[0], RetrievalResult)
