from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import torch
from colpali_engine.models import ColQwen2, ColQwen2Processor
from pdf2image import convert_from_path
from PIL import Image
from pypdf import PdfReader
from qdrant_client import QdrantClient, models
from qdrant_client.models import CollectionInfo, VectorParams

from src.config import Settings, get_settings
from src.ingestion.models import DocumentPageMetadata, IndexedPage


class MultimodalIndexer:
    """Convert PDF pages into ColQwen2 multi-vectors stored in Qdrant."""

    def __init__(
        self,
        settings: Settings | None = None,
        batch_size: int = 4,
        dpi: int = 300,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero.")
        if dpi < 1:
            raise ValueError("dpi must be greater than zero.")

        self.settings = settings or get_settings()
        self.batch_size = batch_size
        self.dpi = dpi
        self.device = torch.device(self.settings.compute_device)

        self.model = ColQwen2.from_pretrained(self.settings.colpali_model_name)
        self.model.to(self.device)
        self.model.eval()
        self.processor = ColQwen2Processor.from_pretrained(
            self.settings.colpali_model_name
        )
        self.client = QdrantClient(
            url=self.settings.qdrant_url,
            api_key=self.settings.qdrant_api_key,
        )
        self._ensure_collection()

    def index_pdf(self, pdf_path: Path) -> int:
        """Render and index every PDF page, returning the number of indexed pages."""
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a PDF file, received: {pdf_path}")

        reader = PdfReader(pdf_path)
        page_count = len(reader.pages)
        if page_count == 0:
            raise ValueError(f"PDF contains no pages: {pdf_path}")

        output_dir = self.settings.data_dir / "processed_pages" / pdf_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)

        indexed_count = 0
        for batch_start in range(0, page_count, self.batch_size):
            first_page = batch_start + 1
            last_page = min(batch_start + self.batch_size, page_count)
            images = convert_from_path(
                pdf_path,
                dpi=self.dpi,
                first_page=first_page,
                last_page=last_page,
                fmt="png",
            )
            if len(images) != last_page - batch_start:
                raise RuntimeError(
                    f"PDF renderer returned {len(images)} images for pages "
                    f"{first_page}-{last_page} of {pdf_path}."
                )

            page_records: list[DocumentPageMetadata] = []
            try:
                for page_offset, image in enumerate(images):
                    page_number = first_page + page_offset
                    image_path = output_dir / f"page_{page_number:04d}.png"
                    image.save(image_path, format="PNG")
                    page_records.append(
                        DocumentPageMetadata(
                            image_path=image_path,
                            source_filename=pdf_path.name,
                            page_number=page_number,
                            fallback_text=(
                                reader.pages[page_number - 1].extract_text() or ""
                            ),
                        )
                    )

                batch_embeddings = self._encode_images(images)
            finally:
                for image in images:
                    image.close()

            if len(batch_embeddings) != len(page_records):
                raise RuntimeError(
                    "ColQwen2 returned a different number of embeddings than "
                    "the number of rendered pages."
                )

            points: list[models.PointStruct] = []
            for metadata, embedding in zip(page_records, batch_embeddings):
                indexed_page = IndexedPage(metadata=metadata, embedding=embedding)
                points.append(
                    models.PointStruct(
                        id=str(
                            uuid5(
                                NAMESPACE_URL,
                                f"{metadata.source_filename}:{metadata.page_number}",
                            )
                        ),
                        vector=indexed_page.embedding,
                        payload=indexed_page.metadata.model_dump(mode="json"),
                    )
                )

            self.client.upsert(
                collection_name=self.settings.qdrant_collection_name,
                points=points,
                wait=True,
            )
            indexed_count += len(points)

        return indexed_count

    def _encode_images(self, images: list[Image.Image]) -> list[list[list[float]]]:
        inputs = self.processor.process_images(images)
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            embeddings = self.model(**inputs)
        return embeddings.detach().float().cpu().tolist()

    def _ensure_collection(self) -> None:
        collection_name = self.settings.qdrant_collection_name
        if self.client.collection_exists(collection_name):
            collection_info = self.client.get_collection(collection_name)
            if not self._has_expected_vector_config(collection_info):
                raise ValueError(
                    f"Qdrant collection {collection_name!r} exists but is not "
                    "configured for ColQwen2 MaxSim multi-vectors."
                )
            return

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=self.model.dim,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        )

    def _has_expected_vector_config(self, collection_info: CollectionInfo) -> bool:
        vectors = collection_info.config.params.vectors
        if not isinstance(vectors, VectorParams):
            return False
        multivector_config = vectors.multivector_config
        return (
            vectors.size == self.model.dim
            and vectors.distance == models.Distance.COSINE
            and multivector_config is not None
            and multivector_config.comparator == models.MultiVectorComparator.MAX_SIM
        )
