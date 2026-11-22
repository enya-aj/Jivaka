# Jivaka

Jivaka is a medical knowledge tool built around a three-tier "trinity" knowledge graph — **Chunks** (patient records / textbook passages) → **Entities** (symptoms, diagnoses, treatments) → **Definitions** (verified MeSH/UMLS-style dictionary entries) — stored in [FalkorDB](https://www.falkordb.com/).

This repository currently implements the **ingestion foundation** plus a small web page for driving it: turning one uploaded medical document (PDF, text, image, EPUB, or MOBI) into its portion of the trinity graph. Document intake, OCR fallback, chunking, entity extraction (via a local Ollama LLM), definition linking, and chunk embeddings are all implemented, along with a hybrid retrieval layer (vector search + entity matching + graph expansion) exposed via `POST /retrieve` and `jivaka retrieve`. Answer generation and the chat interface are next — see [docs/chat-plan.md](docs/chat-plan.md).

See [docs/user-manual.md](docs/user-manual.md) for detailed setup and usage instructions.

## Quick start

1. Copy the environment template and set your Ollama model:
   ```bash
   cp .env.example .env
   # edit .env and set OLLAMA_MODEL, e.g. OLLAMA_MODEL=llama3.1
   ```
2. Start the stack:
   ```bash
   docker compose up --build
   ```
   This starts FalkorDB (graph DB + browser UI on port 3000), Ollama (pulls `OLLAMA_MODEL` on first boot), and the Jivaka backend (API + web page on port 8000).
3. (Alternative to `docker compose` commands directly: `scripts/deploy.sh` builds and starts everything, `scripts/start.sh`/`scripts/stop.sh`/`scripts/restart.sh` manage an already-built stack — see [docs/user-manual.md](docs/user-manual.md#3-running-the-stack).)

   Open [http://localhost:8000](http://localhost:8000), upload a document, and watch it ingest — or use the CLI:
   ```bash
   docker compose exec backend jivaka ingest /app/data/uploads/your-file.pdf --doc-type textbook --print-graph
   ```
4. Inspect the resulting graph:
   ```bash
   docker compose exec backend jivaka graph-show <doc_id>
   ```
   or open the FalkorDB browser UI at [http://localhost:3000](http://localhost:3000) and run Cypher directly.
5. Check what retrieval finds for a question (no answer generation yet):
   ```bash
   docker compose exec backend jivaka retrieve "What is the first-line treatment for pneumonia?"
   ```
   Documents ingested before embeddings existed need `docker compose exec backend jivaka embed-backfill` once first.

## Architecture

- **backend/** — Python (FastAPI + Typer) ingestion service. See [backend/src/jivaka](backend/src/jivaka) for the pipeline: intake → OCR fallback → chunking → entity extraction → definition linking → graph write. Ingestion runs as a background job (`POST /ingest` returns a `job_id` to poll via `GET /jobs/{job_id}`) rather than blocking, since a document can take minutes. `backend/src/jivaka/web/index.html` is the upload/status/graph-view page served at `GET /`.
- **FalkorDB** — single shared graph; every node/edge carries a `doc_id` property, and `Definition` nodes are deduplicated/reused across documents.
- **Ollama** — serves the local LLM used for entity/relation extraction (no default model is baked in; set `OLLAMA_MODEL` in `.env`) and the embedding model used for retrieval (`OLLAMA_EMBED_MODEL`, default `bge-m3`). FalkorDB stores and searches the vectors but doesn't generate them.
- **Retrieval** — [backend/src/jivaka/retrieval](backend/src/jivaka/retrieval): embeds the question, runs FalkorDB vector search over `Chunk.embedding` alongside exact entity-name matching, fuses the two by rank, then expands each hit with its entities, their `Definition`s, and `RELATED_TO` edges.
- **corpus/** — standalone data-acquisition tool (separate from the backend service) that downloads the medical source documents/vocabularies used to build the graph, into a license-segregated local archive. See [corpus/README.md](corpus/README.md). Populated from research in the `zoac-zeus-jivaka` git submodule.

## Project working rules

- Any code change is documented in this README and [docs/user-manual.md](docs/user-manual.md) in the same change.
- New dependencies are added to `backend/pyproject.toml` (and lockfile) in the same change that introduces them.
- Changes to system-level dependencies (new services, env vars, volumes, ports) are reflected in `docker-compose.yml` and `backend/Dockerfile` in the same change.

## Status

Ingestion + a minimal ingestion web page + hybrid retrieval (phases 1–2 of [docs/chat-plan.md](docs/chat-plan.md)). Answer generation with citations, the chat UI, and full U-Retrieval are future work.
