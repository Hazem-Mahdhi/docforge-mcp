from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from pypdf import PdfWriter
from qdrant_client import models

import src.ingestion.indexer as indexer_module
from src.config import Settings
from src.ingestion.indexer import MultimodalIndexer


class FakeInputs(dict[str, int]):
    def to(self, device: torch.device) -> FakeInputs:
        return self


class FakeEmbeddings:
    def __init__(self, count: int) -> None:
        self.count = count

    def detach(self) -> FakeEmbeddings:
        return self

    def float(self) -> FakeEmbeddings:
        return self

    def cpu(self) -> FakeEmbeddings:
        return self

    def tolist(self) -> list[list[list[float]]]:
        return [[[0.1, 0.2], [0.3, 0.4]] for _ in range(self.count)]


class FakeModel:
    def __call__(self, **inputs: int) -> FakeEmbeddings:
        return FakeEmbeddings(inputs["count"])


class FakeProcessor:
    def process_images(self, images: list[Image.Image]) -> FakeInputs:
        return FakeInputs(count=len(images))


class FakeClient:
    def __init__(self) -> None:
        self.upserts: list[list[models.PointStruct]] = []
        self.created_vectors_config: models.VectorParams | None = None

    def upsert(
        self,
        collection_name: str,
        points: Sequence[models.PointStruct],
        wait: bool,
    ) -> None:
        self.upserts.append(list(points))

    def collection_exists(self, collection_name: str) -> bool:
        return False

    def create_collection(
        self,
        collection_name: str,
        vectors_config: models.VectorParams,
    ) -> bool:
        self.created_vectors_config = vectors_config
        return True


def _create_indexer(data_dir: Path, batch_size: int = 1) -> MultimodalIndexer:
    indexer = MultimodalIndexer.__new__(MultimodalIndexer)
    indexer.settings = Settings(data_dir=data_dir, qdrant_collection_name="test-pages")
    indexer.batch_size = batch_size
    indexer.dpi = 300
    indexer.device = torch.device("cpu")
    indexer.processor = FakeProcessor()
    indexer.model = FakeModel()
    indexer.client = FakeClient()
    return indexer


def test_index_pdf_saves_pages_and_uses_deterministic_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "source.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.add_blank_page(width=100, height=100)
    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    def render_pages(
        *args: object,
        first_page: int,
        **kwargs: object,
    ) -> list[Image.Image]:
        return [Image.new("RGB", (8, 8), color=(first_page, 0, 0))]

    monkeypatch.setattr(indexer_module, "convert_from_path", render_pages)
    indexer = _create_indexer(tmp_path)

    assert indexer.index_pdf(pdf_path) == 2
    first_ids = [point.id for batch in indexer.client.upserts for point in batch]
    assert indexer.index_pdf(pdf_path) == 2
    second_ids = [point.id for batch in indexer.client.upserts[2:] for point in batch]

    assert first_ids == second_ids
    assert (tmp_path / "processed_pages" / "source" / "page_0001.png").is_file()
    first_point = indexer.client.upserts[0][0]
    assert first_point.payload is not None
    assert first_point.payload["source_filename"] == "source.pdf"
    assert first_point.payload["page_number"] == 1
    assert first_point.payload["fallback_text"] == ""


def test_ensure_collection_creates_maxsim_cosine_vectors(tmp_path: Path) -> None:
    indexer = _create_indexer(tmp_path)
    indexer.model = SimpleNamespace(dim=128)

    indexer._ensure_collection()

    vectors_config = indexer.client.created_vectors_config
    assert vectors_config is not None
    assert vectors_config.size == 128
    assert vectors_config.distance == models.Distance.COSINE
    assert vectors_config.multivector_config is not None
    assert (
        vectors_config.multivector_config.comparator
        == models.MultiVectorComparator.MAX_SIM
    )
