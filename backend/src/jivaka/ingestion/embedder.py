from abc import ABC, abstractmethod
from typing import Optional

from jivaka.config import get_settings
from jivaka.ingestion.extraction.llm_client import OllamaClient


class Embedder(ABC):
    """Turns text into vectors for the Chunk vector index. Shared by
    ingestion (embedding chunks) and retrieval (embedding the question) -
    both sides must use the same model or the similarities are meaningless."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per input text, in order."""

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class OllamaEmbedder(Embedder):
    def __init__(self, client: Optional[OllamaClient] = None, dimension: Optional[int] = None):
        settings = get_settings()
        self.client = client or OllamaClient(model=settings.ollama_embed_model)
        self.dimension = dimension or settings.embedding_dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.client.embed(texts)
        if len(vectors) != len(texts):
            raise ValueError(f"Ollama returned {len(vectors)} embeddings for {len(texts)} texts")
        for vector in vectors:
            # A wrong-sized vector would be rejected by (or silently mismatch)
            # the FalkorDB vector index - fail here with a fixable message.
            if len(vector) != self.dimension:
                raise ValueError(
                    f"Embedding model {self.client.model!r} returned {len(vector)}-dim vectors but "
                    f"EMBEDDING_DIMENSION is {self.dimension}; set EMBEDDING_DIMENSION to match "
                    "(and drop/recreate the Chunk vector index if it already exists)"
                )
        return vectors
