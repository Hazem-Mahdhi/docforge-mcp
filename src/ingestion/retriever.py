import torch
from colpali_engine.models import ColQwen2, ColQwen2Processor
from qdrant_client import QdrantClient

from src.config import Settings, get_settings
from src.ingestion.models import DocumentPageMetadata, RetrievalResult


class MultimodalRetriever:
    """Retrieve indexed document pages using ColQwen2 and Qdrant MaxSim."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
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

    def search(
        self,
        query: str,
        top_k: int = 3,
        collection_name: str | None = None,
    ) -> list[RetrievalResult]:
        """Return the highest-scoring pages for a text query."""
        if not query.strip():
            raise ValueError("query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if collection_name is not None and not collection_name.strip():
            raise ValueError("collection_name must not be empty.")

        query_inputs = self.processor.process_queries(texts=[query.strip()])
        query_inputs = query_inputs.to(self.device)
        with torch.inference_mode():
            query_embeddings = self.model(**query_inputs)
        query_vector = query_embeddings.detach().float().cpu().tolist()[0]

        response = self.client.query_points(
            collection_name=(collection_name or self.settings.qdrant_collection_name),
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievalResult] = []
        for point in response.points:
            if point.payload is None:
                raise ValueError(
                    f"Qdrant result {point.id!r} is missing page metadata."
                )
            metadata = DocumentPageMetadata.model_validate(
                point.payload,
                strict=False,
            )
            results.append(
                RetrievalResult(
                    metadata=metadata,
                    similarity_score=point.score,
                )
            )

        return results
