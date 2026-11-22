from typing import Literal, Optional

from pydantic import BaseModel, Field

RetrievalSignal = Literal["vector", "entity"]


class RetrievedDefinition(BaseModel):
    term: str
    definition_text: str
    source: Optional[str] = None
    source_id: Optional[str] = None


class RetrievedEntity(BaseModel):
    id: str
    name: str
    entity_type: Optional[str] = None
    definition: Optional[RetrievedDefinition] = None


class RetrievedRelation(BaseModel):
    source_name: str
    relation_type: str
    target_name: str


class RetrievedChunk(BaseModel):
    """One citable source. rank is 1-based and is what the chat layer will
    number citations by ([1], [2], ...)."""

    rank: int
    chunk_id: str
    doc_id: str
    document_name: str
    doc_type: Optional[str] = None
    page_number: Optional[int] = None
    order: Optional[int] = None
    text: str
    # 1 - cosine distance from the vector index; None when this chunk was
    # only found through entity matching.
    vector_similarity: Optional[float] = None
    # Distinct question terms that matched an entity this chunk mentions.
    entity_hits: int = 0
    signals: list[RetrievalSignal] = Field(default_factory=list)
    fused_score: float
    entities: list[RetrievedEntity] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    question: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    relations: list[RetrievedRelation] = Field(default_factory=list)
    # Non-fatal problems (e.g. embedding model unreachable, so only entity
    # matching ran) - surfaced so a weak answer can be explained in the UI.
    warnings: list[str] = Field(default_factory=list)
