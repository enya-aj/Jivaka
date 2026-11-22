import math
import os
import re
import uuid
import zlib
from pathlib import Path

import pytest

from jivaka.ingestion.embedder import Embedder
from jivaka.ingestion.embedding_backfill import backfill_chunk_embeddings
from jivaka.ingestion.extraction.base import EntityExtractor
from jivaka.ingestion.linking.stub_dictionary import StubDictionarySource
from jivaka.ingestion.models import Chunk, ChunkExtraction, Entity, EntityRelation
from jivaka.ingestion.pipeline import ingest_document
from jivaka.ingestion.summarizer import DocumentSummarizer
from jivaka.retrieval.retriever import Retriever


class FakeSummarizer(DocumentSummarizer):
    def summarize(self, name, excerpt, key_terms):
        return "Fake summary."

class HashingEmbedder(Embedder):
    """Deterministic bag-of-words vectors at the real index dimension, so the
    vector index, vecf32 storage and score semantics are exercised against
    FalkorDB without needing an embedding model."""

    dimension = 1024

    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in re.findall(r"\w+", text.lower()):
                vector[zlib.crc32(token.encode()) % self.dimension] += 1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


class FakeEntityExtractor(EntityExtractor):
    """Deterministic stand-in for the Ollama-backed extractor, so this test
    doesn't require a pulled model - only FalkorDB needs to be reachable."""

    def extract(self, chunk: Chunk) -> ChunkExtraction:
        text_lower = chunk.text.lower()
        entities: list[Entity] = []

        def add(name: str, entity_type: str) -> None:
            entities.append(
                Entity(
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.id,
                    name=name,
                    normalized_name=name,
                    entity_type=entity_type,
                    extraction_source="llm",
                )
            )

        if "fever" in text_lower:
            add("fever", "symptom")
        if "pneumonia" in text_lower:
            add("pneumonia", "diagnosis")
        if "amoxicillin" in text_lower:
            add("amoxicillin", "treatment")

        by_name = {e.normalized_name: e for e in entities}
        relations = []
        if "amoxicillin" in by_name and "pneumonia" in by_name:
            relations.append(
                EntityRelation(
                    source_entity_id=by_name["amoxicillin"].id,
                    target_entity_id=by_name["pneumonia"].id,
                    relation_type="treats",
                )
            )

        return ChunkExtraction(chunk_id=chunk.id, entities=entities, relations=relations)


@pytest.fixture
def graph():
    from falkordb import FalkorDB

    host = os.environ.get("FALKOR_HOST", "localhost")
    port = int(os.environ.get("FALKOR_PORT", "6379"))
    graph_name = f"jivaka_test_{uuid.uuid4().hex[:8]}"
    try:
        db = FalkorDB(host=host, port=port)
        g = db.select_graph(graph_name)
        g.query("RETURN 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"FalkorDB not reachable at {host}:{port} ({exc}). Run `docker compose up falkordb` first.")

    yield g

    try:
        g.delete()
    except Exception:  # noqa: BLE001
        pass


def test_ingest_patient_note_end_to_end(graph):
    path = FIXTURES_DIR / "sample_patient_note.txt"

    result = ingest_document(
        path=path,
        doc_type="patient_record",
        graph=graph,
        extractor=FakeEntityExtractor(),
        definition_source=StubDictionarySource(),
        summarizer=FakeSummarizer(),
        embedder=HashingEmbedder(),
    )

    assert result.chunk_count > 0
    assert result.chunks_embedded == result.chunk_count
    assert result.entity_count == 3  # fever, pneumonia, amoxicillin
    assert result.relation_count == 1  # amoxicillin treats pneumonia
    assert result.definitions_matched >= 1  # "fever" is in the stub dictionary
    assert result.ocr_pages_used == 0  # plain .txt input never needs OCR

    doc_rows = graph.query(
        "MATCH (d:Document {id: $id}) RETURN d", params={"id": result.document.id}
    ).result_set
    assert len(doc_rows) == 1

    chunk_count = graph.query(
        "MATCH (:Document {id: $id})-[:HAS_CHUNK]->(c:Chunk) RETURN count(c)",
        params={"id": result.document.id},
    ).result_set[0][0]
    assert chunk_count == result.chunk_count

    entity_count = graph.query(
        "MATCH (:Chunk {doc_id: $id})-[:MENTIONS]->(e:Entity) RETURN count(e)",
        params={"id": result.document.id},
    ).result_set[0][0]
    assert entity_count == result.entity_count

    definition_count = graph.query(
        "MATCH (:Entity {doc_id: $id})-[:DEFINED_AS]->(def:Definition) RETURN count(def)",
        params={"id": result.document.id},
    ).result_set[0][0]
    assert definition_count == result.definitions_matched


def _ingest_fixtures(graph, extra_paths=()):
    results = []
    sources = [
        (FIXTURES_DIR / "sample_patient_note.txt", "patient_record"),
        (FIXTURES_DIR / "sample_textbook_excerpt.txt", "textbook"),
        *((path, "textbook") for path in extra_paths),
    ]
    for path, doc_type in sources:
        results.append(
            ingest_document(
                path=path,
                doc_type=doc_type,
                graph=graph,
                extractor=FakeEntityExtractor(),
                definition_source=StubDictionarySource(),
                summarizer=FakeSummarizer(),
                embedder=HashingEmbedder(),
            )
        )
    return results


def test_retrieval_against_real_vector_index(graph, tmp_path):
    # The sample fixtures never put amoxicillin and pneumonia in the same
    # chunk, so FakeEntityExtractor yields no relation from them - this one
    # does, to exercise relation expansion.
    co_mention = tmp_path / "co_mention.txt"
    co_mention.write_text("Amoxicillin is first-line therapy for community-acquired pneumonia.")
    patient, textbook, _ = _ingest_fixtures(graph, extra_paths=[co_mention])
    retriever = Retriever(graph, embedder=HashingEmbedder())

    # Asking with a chunk's exact text must return that chunk first with
    # similarity ~1.0 - this pins down that queryNodes' score is a cosine
    # distance (converted to similarity), not a similarity.
    chunk_id, chunk_text = graph.query(
        "MATCH (c:Chunk {doc_id: $id}) RETURN c.id, c.text ORDER BY c.order LIMIT 1",
        params={"id": textbook.document.id},
    ).result_set[0]
    result = retriever.retrieve(chunk_text, k=3)
    assert result.warnings == []
    assert result.chunks[0].chunk_id == chunk_id
    assert result.chunks[0].vector_similarity == pytest.approx(1.0, abs=1e-3)
    similarities = [c.vector_similarity for c in result.chunks if c.vector_similarity is not None]
    assert similarities == sorted(similarities, reverse=True)

    # Entity matching + graph expansion: definitions and relations come back.
    result = retriever.retrieve("Is amoxicillin used for pneumonia?", k=5)
    entity_found = [c for c in result.chunks if "entity" in c.signals]
    assert entity_found
    names = {e.name for c in result.chunks for e in c.entities}
    assert {"amoxicillin", "pneumonia"} <= names
    assert any(r.relation_type == "treats" for r in result.relations)

    # Document scoping.
    scoped = retriever.retrieve("pneumonia", doc_ids=[patient.document.id], k=5)
    assert scoped.chunks
    assert {c.doc_id for c in scoped.chunks} == {patient.document.id}


def test_backfill_embeds_chunks_missing_embeddings(graph):
    patient, _ = _ingest_fixtures(graph)
    graph.query(
        "MATCH (c:Chunk {doc_id: $id}) SET c.embedding = NULL", params={"id": patient.document.id}
    )

    embedded, failed = backfill_chunk_embeddings(graph, embedder=HashingEmbedder())

    assert (embedded, failed) == (patient.chunk_count, 0)
    missing = graph.query("MATCH (c:Chunk) WHERE c.embedding IS NULL RETURN count(c)").result_set[0][0]
    assert missing == 0
