from typing import Optional

from falkordb import Graph

from jivaka.ingestion.models import Chunk, ChunkExtraction, Definition, Document, IngestionResult
from jivaka.ingestion.text_utils import normalize_term


class GraphWriter:
    """Persists a document's trinity subgraph into the shared FalkorDB graph.
    Every node is tagged with doc_id (except Definition, which is
    intentionally shared/deduplicated across documents via MERGE)."""

    def __init__(self, graph: Graph):
        self.graph = graph

    def write_document(self, document: Document) -> None:
        self.graph.query(
            """
            MERGE (d:Document {id: $id})
            SET d.filename = $filename,
                d.doc_type = $doc_type,
                d.source_hash = $source_hash,
                d.ocr_used = $ocr_used,
                d.ingested_at = $ingested_at,
                d.ingested_by = $ingested_by,
                d.ingested_by_name = $ingested_by_name,
                d.content_hash = $content_hash,
                d.ingestion_complete = false
            """,
            params={
                "id": document.id,
                "filename": document.filename,
                "doc_type": document.doc_type,
                "source_hash": document.source_hash,
                "ocr_used": document.ocr_used,
                "ingested_at": document.ingested_at.isoformat(),
                "ingested_by": document.ingested_by,
                "ingested_by_name": document.ingested_by_name,
                "content_hash": document.content_hash,
            },
        )

    def set_fingerprint(self, doc_id: str, content_hash: str, signature: list[int]) -> None:
        self.graph.query(
            "MATCH (d:Document {id: $id}) SET d.content_hash = $content_hash, d.content_signature = $signature",
            params={"id": doc_id, "content_hash": content_hash, "signature": signature},
        )

    def set_document_summary(self, doc_id: str, summary: str) -> None:
        self.graph.query(
            "MATCH (d:Document {id: $id}) SET d.summary = $summary",
            params={"id": doc_id, "summary": summary},
        )

    def set_chunk_embedding(self, chunk_id: str, embedding: list[float]) -> None:
        # vecf32 makes this a vector value the Chunk vector index (see
        # db/schema.py) picks up - a plain list property would be ignored.
        self.graph.query(
            "MATCH (c:Chunk {id: $id}) SET c.embedding = vecf32($embedding)",
            params={"id": chunk_id, "embedding": embedding},
        )

    def assign_pseudonym(self, doc_id: str) -> str:
        """Gives a patient document a stable pseudonym ("P-0001", "P-0002",
        ...) for chat to show instead of its filename. The counter lives in
        the graph, so numbers keep increasing across restarts."""
        result = self.graph.query(
            """
            MATCH (d:Document {id: $doc_id})
            WITH d
            MERGE (counter:Counter {name: 'patient_pseudonym'})
            ON CREATE SET counter.value = 0
            SET counter.value = CASE WHEN d.pseudonym IS NULL THEN counter.value + 1 ELSE counter.value END
            WITH d, counter
            SET d.pseudonym = coalesce(d.pseudonym, 'P-' + right('0000' + toString(counter.value), 4))
            RETURN d.pseudonym
            """,
            params={"doc_id": doc_id},
        )
        return result.result_set[0][0]

    def mark_document_complete(self, result: IngestionResult) -> None:
        """Flags the document as fully ingested and stores its run stats, so
        a later upload of the same file can be answered from the graph
        without re-running extraction."""
        self.graph.query(
            """
            MATCH (d:Document {id: $id})
            SET d.ingestion_complete = true,
                d.chunk_count = $chunk_count,
                d.entity_count = $entity_count,
                d.relation_count = $relation_count,
                d.definitions_matched = $definitions_matched,
                d.definitions_missing = $definitions_missing,
                d.ocr_pages_used = $ocr_pages_used,
                d.elapsed_seconds = $elapsed_seconds
            """,
            params={
                "id": result.document.id,
                "chunk_count": result.chunk_count,
                "entity_count": result.entity_count,
                "relation_count": result.relation_count,
                "definitions_matched": result.definitions_matched,
                "definitions_missing": result.definitions_missing,
                "ocr_pages_used": result.ocr_pages_used,
                "elapsed_seconds": result.elapsed_seconds,
            },
        )

    def delete_document(self, doc_id: str) -> None:
        """Removes a document and its own Chunk/Entity nodes. Definition
        nodes are shared across documents, so they're left in place."""
        for cypher in (
            "MATCH (e:Entity {doc_id: $doc_id}) DETACH DELETE e",
            "MATCH (c:Chunk {doc_id: $doc_id}) DETACH DELETE c",
            "MATCH (d:Document {id: $doc_id}) DETACH DELETE d",
        ):
            self.graph.query(cypher, params={"doc_id": doc_id})

    def delete_chunk(self, chunk_id: str) -> None:
        """Removes one chunk and the entities extracted from it (used when a
        resumed ingest redoes a chunk the interrupted run hadn't finished)."""
        self.graph.query(
            "MATCH (c:Chunk {id: $chunk_id}) OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity) DETACH DELETE e, c",
            params={"chunk_id": chunk_id},
        )

    def mark_chunk_extracted(self, chunk_id: str) -> None:
        """Records that a chunk's entities, relations and definitions are all
        written, so an interrupted ingest can resume after it."""
        self.graph.query("MATCH (c:Chunk {id: $chunk_id}) SET c.extracted = true", params={"chunk_id": chunk_id})

    def write_chunk(self, chunk: Chunk) -> None:
        self.graph.query(_CHUNK_CYPHER, params=_chunk_params(chunk))

    def write_entity(self, chunk_id: str, entity) -> None:
        self.graph.query(
            """
            MATCH (c:Chunk {id: $chunk_id})
            MERGE (e:Entity {id: $id})
            SET e.doc_id = $doc_id,
                e.name = $name,
                e.normalized_name = $normalized_name,
                e.entity_type = $entity_type,
                e.extraction_source = $extraction_source,
                e.confidence = $confidence
            MERGE (c)-[:MENTIONS]->(e)
            """,
            params={
                "chunk_id": chunk_id,
                "id": entity.id,
                "doc_id": entity.doc_id,
                "name": entity.name,
                "normalized_name": entity.normalized_name,
                "entity_type": entity.entity_type,
                "extraction_source": entity.extraction_source,
                "confidence": entity.confidence,
            },
        )

    def write_relation(self, source_entity_id: str, target_entity_id: str, relation_type: str) -> None:
        self.graph.query(
            """
            MATCH (a:Entity {id: $source_id}), (b:Entity {id: $target_id})
            MERGE (a)-[:RELATED_TO {relation_type: $relation_type}]->(b)
            """,
            params={
                "source_id": source_entity_id,
                "target_id": target_entity_id,
                "relation_type": relation_type,
            },
        )

    def write_definition(self, entity_id: str, definition: Definition) -> None:
        # Definitions are intentionally deduplicated/shared across documents:
        # MERGE on normalized term + source, not on definition.id.
        self.graph.query(
            """
            MATCH (e:Entity {id: $entity_id})
            MERGE (def:Definition {normalized_term: $normalized_term, source: $source})
            SET def.term = $term,
                def.definition_text = $definition_text,
                def.source_id = $source_id,
                def.semantic_type = $semantic_type
            MERGE (e)-[:DEFINED_AS]->(def)
            """,
            params={
                "entity_id": entity_id,
                "normalized_term": normalize_term(definition.term),
                "source": definition.source,
                "term": definition.term,
                "definition_text": definition.definition_text,
                "source_id": definition.source_id,
                "semantic_type": definition.semantic_type,
            },
        )

    def write_chunk_extraction(
        self, extraction: ChunkExtraction, definitions_by_entity_id: dict[str, Optional[Definition]]
    ) -> tuple[int, int, int, int]:
        """Writes all entities/relations/definitions for one chunk's
        extraction, one batched (UNWIND) query per kind rather than one query
        per item. Returns (entity_count, relation_count, definitions_matched,
        definitions_missing)."""
        if extraction.entities:
            self.graph.query(
                "MATCH (c:Chunk {id: $chunk_id}) WITH c " + _ENTITIES_CYPHER,
                params={"chunk_id": extraction.chunk_id, "entities": _entity_rows(extraction)},
            )
        return self._write_definitions_and_relations(extraction, definitions_by_entity_id)

    def write_extracted_chunk(
        self,
        chunk: Chunk,
        extraction: ChunkExtraction,
        definitions_by_entity_id: dict[str, Optional[Definition]],
    ) -> tuple[int, int, int, int]:
        """Writes a chunk together with its extraction and marks it finished,
        in at most four queries: chunk + entities, definitions, relations,
        then the `extracted` flag. The flag goes last, so a chunk cut off
        partway is redone by a resumed ingest. Returns the same counts as
        write_chunk_extraction."""
        params = _chunk_params(chunk)
        params["entities"] = _entity_rows(extraction)
        self.graph.query(_CHUNK_CYPHER + " WITH c " + _ENTITIES_CYPHER, params=params)
        counts = self._write_definitions_and_relations(extraction, definitions_by_entity_id)
        self.mark_chunk_extracted(chunk.id)
        return counts

    def _write_definitions_and_relations(
        self, extraction: ChunkExtraction, definitions_by_entity_id: dict[str, Optional[Definition]]
    ) -> tuple[int, int, int, int]:
        definition_rows = []
        for entity in extraction.entities:
            definition = definitions_by_entity_id.get(entity.id)
            if definition is not None:
                definition_rows.append(
                    {
                        "entity_id": entity.id,
                        "normalized_term": normalize_term(definition.term),
                        "source": definition.source,
                        "term": definition.term,
                        "definition_text": definition.definition_text,
                        "source_id": definition.source_id,
                        "semantic_type": definition.semantic_type,
                    }
                )
        if definition_rows:
            # Definitions are intentionally deduplicated/shared across
            # documents: MERGE on normalized term + source, not on an id.
            self.graph.query(
                """
                UNWIND $rows AS row
                MATCH (e:Entity {id: row.entity_id})
                MERGE (def:Definition {normalized_term: row.normalized_term, source: row.source})
                SET def.term = row.term,
                    def.definition_text = row.definition_text,
                    def.source_id = row.source_id,
                    def.semantic_type = row.semantic_type
                MERGE (e)-[:DEFINED_AS]->(def)
                """,
                params={"rows": definition_rows},
            )

        if extraction.relations:
            self.graph.query(
                """
                UNWIND $rows AS row
                MATCH (a:Entity {id: row.source_id}), (b:Entity {id: row.target_id})
                MERGE (a)-[:RELATED_TO {relation_type: row.relation_type}]->(b)
                """,
                params={
                    "rows": [
                        {
                            "source_id": r.source_entity_id,
                            "target_id": r.target_entity_id,
                            "relation_type": r.relation_type,
                        }
                        for r in extraction.relations
                    ]
                },
            )

        matched = len(definition_rows)
        return len(extraction.entities), len(extraction.relations), matched, len(extraction.entities) - matched


_CHUNK_CYPHER = """
MATCH (d:Document {id: $doc_id})
MERGE (c:Chunk {id: $id})
SET c.doc_id = $doc_id,
    c.text = $text,
    c.order = $order,
    c.source_type = $source_type,
    c.page_number = $page_number,
    c.deidentified = $deidentified,
    c.created_at = $created_at,
    c.extracted = false
MERGE (d)-[:HAS_CHUNK]->(c)
"""

_ENTITIES_CYPHER = """
UNWIND $entities AS ent
MERGE (e:Entity {id: ent.id})
SET e.doc_id = ent.doc_id,
    e.name = ent.name,
    e.normalized_name = ent.normalized_name,
    e.entity_type = ent.entity_type,
    e.extraction_source = ent.extraction_source,
    e.confidence = ent.confidence
MERGE (c)-[:MENTIONS]->(e)
"""


def _chunk_params(chunk: Chunk) -> dict:
    return {
        "id": chunk.id,
        "doc_id": chunk.doc_id,
        "text": chunk.text,
        "order": chunk.order,
        "source_type": chunk.source_type,
        "page_number": chunk.page_number,
        "deidentified": chunk.deidentified,
        "created_at": chunk.created_at.isoformat(),
    }


def _entity_rows(extraction: ChunkExtraction) -> list[dict]:
    return [
        {
            "id": e.id,
            "doc_id": e.doc_id,
            "name": e.name,
            "normalized_name": e.normalized_name,
            "entity_type": e.entity_type,
            "extraction_source": e.extraction_source,
            "confidence": e.confidence,
        }
        for e in extraction.entities
    ]
