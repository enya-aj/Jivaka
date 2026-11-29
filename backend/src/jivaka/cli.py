import enum
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.tree import Tree

from jivaka.db.falkor_client import get_graph
from jivaka.db.graph_reader import get_document_graph
from jivaka.ingestion.embedding_backfill import backfill_chunk_embeddings
from jivaka.ingestion.pipeline import ingest_document

app = typer.Typer(help="Jivaka ingestion CLI")
console = Console()


class DocTypeArg(str, enum.Enum):
    """Typer/Click can't build a choice option from `typing.Literal` (as used
    by jivaka.ingestion.models.DocType) - a plain str Enum is its documented
    way to get the same CLI validation."""

    patient_record = "patient_record"
    textbook = "textbook"
    patient_transcript = "patient_transcript"


@app.command()
def ingest(
    path: Path = typer.Argument(..., exists=True, readable=True, help="Document to ingest"),
    doc_type: DocTypeArg = typer.Option(..., "--doc-type", help="patient_record, textbook or patient_transcript"),
    print_graph: bool = typer.Option(False, "--print-graph", help="Print the resulting graph"),
) -> None:
    """Ingest one document into the trinity graph."""
    graph = get_graph()
    result = ingest_document(path=path, doc_type=doc_type.value, graph=graph)

    if result.duplicate:
        console.print(
            f"[yellow]{result.document.filename} was already ingested; reusing the existing document.[/yellow]"
        )
    title = "Existing" if result.duplicate else "Ingested"
    table = Table(title=f"{title} {result.document.filename}")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("doc_id", result.document.id)
    table.add_row("chunks", str(result.chunk_count))
    table.add_row("entities", str(result.entity_count))
    table.add_row("relations", str(result.relation_count))
    table.add_row("definitions matched", str(result.definitions_matched))
    table.add_row("definitions missing", str(result.definitions_missing))
    table.add_row("OCR pages used", str(result.ocr_pages_used))
    if result.reused_extractions:
        table.add_row("repeated chunks (extraction reused)", str(result.reused_extractions))
    if result.failed_chunks:
        table.add_row("chunks whose extraction failed", str(result.failed_chunks))
    table.add_row("chunks embedded", f"{result.chunks_embedded} / {result.chunk_count}")
    table.add_row("elapsed (s)", f"{result.elapsed_seconds:.2f}")
    console.print(table)

    if print_graph:
        _print_graph(result.document.id, graph)


@app.command(name="embed-backfill")
def embed_backfill(
    doc_id: Optional[str] = typer.Option(None, "--doc-id", help="Only this document's chunks"),
) -> None:
    """Embed chunks that have no embedding yet (e.g. ingested before
    retrieval existed), so they become reachable by vector search."""
    graph = get_graph()

    def on_batch(embedded: int, failed: int) -> None:
        console.print(f"embedded {embedded}, failed {failed}")

    embedded, failed = backfill_chunk_embeddings(graph, doc_id=doc_id, on_batch=on_batch)
    colour = "red" if failed else "green"
    console.print(f"[{colour}]Done: {embedded} chunks embedded, {failed} failed[/{colour}]")
    if failed:
        raise typer.Exit(code=1)


@app.command(name="graph-show")
def graph_show(doc_id: str = typer.Argument(..., help="Document id")) -> None:
    """Print a document's trinity subgraph."""
    graph = get_graph()
    _print_graph(doc_id, graph)


@app.command()
def ask(question: str = typer.Argument(..., help="Question to answer from the graph")) -> None:
    """Answer one question from the graph, the same way the chat page does."""
    from jivaka.chat.service import ChatService
    from jivaka.ingestion.embedder import OllamaEmbedder
    from jivaka.config import get_settings

    service = ChatService(get_graph(), top_k=get_settings().retrieval_top_k, embedder=OllamaEmbedder())
    sources: list[dict] = []
    for event in service.answer([{"role": "user", "content": question}]):
        if event.type == "sources":
            sources = event.data
        elif event.type == "token":
            console.print(event.data, end="", markup=False, highlight=False)
    console.print()

    if sources:
        table = Table(title="Sources")
        table.add_column("#")
        table.add_column("source")
        table.add_column("page")
        table.add_column("score")
        table.add_column("text")
        for source in sources:
            page = source["page_number"]
            table.add_row(
                str(source["number"]),
                source["source_label"],
                "" if page is None else str(page),
                f"{source['score']:.1f}",
                _truncate(source["text"]),
            )
        console.print(table)


@app.command(name="deid-backfill")
def deid_backfill() -> None:
    """De-identify patient records ingested before de-identification existed,
    in place, and give each one a pseudonym."""
    from jivaka.config import get_settings
    from jivaka.deid import build_deidentifier
    from jivaka.deid.backfill import deidentify_existing_patient_records

    settings = get_settings()
    deidentifier = build_deidentifier(settings.deid_use_ner, settings.deid_extra_id_patterns)
    results = deidentify_existing_patient_records(get_graph(), deidentifier)

    table = Table(title="Patient records")
    table.add_column("doc_id")
    table.add_column("pseudonym")
    table.add_column("chunks de-identified")
    table.add_column("entities removed")
    for r in results:
        table.add_row(r.doc_id, r.pseudonym, str(r.chunks_updated), str(r.entities_removed))
    console.print(table)


@app.command()
def summarize(doc_id: str = typer.Argument(..., help="Document id of a patient conversation transcript")) -> None:
    """Write (or rewrite) a transcript's SOAP summary with the local Ollama model."""
    from jivaka.transcripts.summary import summarize_document

    summary = summarize_document(get_graph(), doc_id)
    for field in ("subjective", "objective", "assessment", "plan", "plain_summary"):
        console.print(f"[bold]{field}[/bold]: {summary.get(field, '')}")


@app.command(name="fingerprint-backfill")
def fingerprint_backfill() -> None:
    """Fingerprint documents ingested before duplicate-content checks
    existed, from their uploaded files, so new uploads are compared with
    them too. Documents whose file is gone are listed and skipped."""
    from jivaka.config import get_settings
    from jivaka.db.schema import ensure_schema
    from jivaka.ingestion.fingerprint import fingerprint
    from jivaka.ingestion.graph_writer import GraphWriter
    from jivaka.ingestion.intake import load_document
    from jivaka.ingestion.pipeline import extract_text

    settings = get_settings()
    graph = get_graph()
    ensure_schema(graph)
    writer = GraphWriter(graph)
    rows = graph.query(
        "MATCH (d:Document) WHERE d.content_signature IS NULL RETURN d.id, d.filename"
    ).result_set
    table = Table(title="Fingerprints")
    table.add_column("document")
    table.add_column("result")
    for doc_id, filename in rows:
        path = Path(settings.upload_dir) / Path(filename or "").name
        if not filename or not path.exists():
            table.add_row(filename or doc_id, "[yellow]skipped: uploaded file not found[/yellow]")
            continue
        text, _ = extract_text(load_document(path), settings)
        fp = fingerprint(text)
        writer.set_fingerprint(doc_id, fp.content_hash, fp.signature)
        table.add_row(filename, "done")
    console.print(table)


def _print_graph(doc_id: str, graph) -> None:
    dump = get_document_graph(graph, doc_id)
    if dump is None:
        console.print(f"[red]No document found with id {doc_id}[/red]")
        raise typer.Exit(code=1)

    tree = Tree(f"Document {dump['document'].get('filename')} ({doc_id})")
    for entry in dump["chunks"]:
        chunk = entry["chunk"]
        chunk_branch = tree.add(f"Chunk #{chunk.get('order')}: {_truncate(chunk.get('text', ''))}")
        for e in entry["entities"]:
            entity = e["entity"]
            definition = e["definition"]
            label = f"[{entity.get('entity_type')}] {entity.get('name')}"
            if definition:
                label += f" -> {_truncate(definition.get('definition_text', ''), 80)}"
            else:
                label += " -> (no definition)"
            chunk_branch.add(label)

    console.print(tree)

    if dump["relations"]:
        rel_table = Table(title="Entity relations")
        rel_table.add_column("source")
        rel_table.add_column("relation")
        rel_table.add_column("target")
        for rel in dump["relations"]:
            rel_table.add_row(rel["source_name"], rel["relation_type"], rel["target_name"])
        console.print(rel_table)


def _truncate(text: str, length: int = 60) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= length else text[: length - 1] + "…"


if __name__ == "__main__":
    app()
