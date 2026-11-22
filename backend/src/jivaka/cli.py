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
from jivaka.retrieval.retriever import Retriever

app = typer.Typer(help="Jivaka ingestion CLI")
console = Console()


class DocTypeArg(str, enum.Enum):
    """Typer/Click can't build a choice option from `typing.Literal` (as used
    by jivaka.ingestion.models.DocType) - a plain str Enum is its documented
    way to get the same CLI validation."""

    patient_record = "patient_record"
    textbook = "textbook"


@app.command()
def ingest(
    path: Path = typer.Argument(..., exists=True, readable=True, help="Document to ingest"),
    doc_type: DocTypeArg = typer.Option(..., "--doc-type", help="patient_record or textbook"),
    print_graph: bool = typer.Option(False, "--print-graph", help="Print the resulting graph"),
) -> None:
    """Ingest one document into the trinity graph."""
    graph = get_graph()
    result = ingest_document(path=path, doc_type=doc_type.value, graph=graph)

    table = Table(title=f"Ingested {result.document.filename}")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("doc_id", result.document.id)
    table.add_row("chunks", str(result.chunk_count))
    table.add_row("entities", str(result.entity_count))
    table.add_row("relations", str(result.relation_count))
    table.add_row("definitions matched", str(result.definitions_matched))
    table.add_row("definitions missing", str(result.definitions_missing))
    table.add_row("OCR pages used", str(result.ocr_pages_used))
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


@app.command()
def retrieve(
    question: str = typer.Argument(..., help="Question to retrieve sources for"),
    k: Optional[int] = typer.Option(None, "--k", help="Number of chunks (default RETRIEVAL_TOP_K)"),
    doc_id: Optional[list[str]] = typer.Option(None, "--doc-id", help="Limit to these documents"),
) -> None:
    """Show the chunks, entities and definitions retrieval would hand the chat step."""
    result = Retriever(get_graph()).retrieve(question, doc_ids=doc_id or None, k=k)

    for warning in result.warnings:
        console.print(f"[yellow]warning:[/yellow] {warning}")
    if not result.chunks:
        console.print("[red]No matching chunks[/red]")
        raise typer.Exit(code=1)

    table = Table(title=f"Retrieved for: {question}")
    table.add_column("#")
    table.add_column("document")
    table.add_column("page")
    table.add_column("similarity")
    table.add_column("entity hits")
    table.add_column("text")
    for chunk in result.chunks:
        similarity = "" if chunk.vector_similarity is None else f"{chunk.vector_similarity:.3f}"
        table.add_row(
            str(chunk.rank),
            chunk.document_name,
            "" if chunk.page_number is None else str(chunk.page_number),
            similarity,
            str(chunk.entity_hits),
            _truncate(chunk.text, 80),
        )
    console.print(table)


@app.command(name="graph-show")
def graph_show(doc_id: str = typer.Argument(..., help="Document id")) -> None:
    """Print a document's trinity subgraph."""
    graph = get_graph()
    _print_graph(doc_id, graph)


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
