# Jivaka User Manual

This covers the current scope of the repository: turning one medical document into its portion of the trinity knowledge graph in FalkorDB (de-identifying patient records first), a small web page for doing that by hand, and a chat page that answers questions from the graph with citations.

## 1. Prerequisites

- Docker and Docker Compose.
- An Ollama-compatible model name you're willing to pull (e.g. `llama3.1`). No model is picked for you.

## 2. Setup

```bash
cp .env.example .env
```

Edit `.env`:

| Variable | Purpose | Default |
|---|---|---|
| `COMPOSE_PROFILES` | `ollama-managed` starts the bundled `ollama`/`ollama-pull` services; clear it to reuse an Ollama already running on the host (see below) | `ollama-managed` |
| `FALKOR_PORT` / `FALKOR_UI_PORT` | Host ports published for FalkorDB's protocol / browser UI | `6379` / `3000` |
| `BACKEND_PORT` | Host port published for the Jivaka API | `8000` |
| `FALKOR_BIND_ADDRESS` | Host address FalkorDB's ports and the bundled Ollama listen on. Neither has a password, so keep it on localhost on any internet-facing host and use an SSH tunnel (`ssh -L 3000:localhost:3000 host`) for the browser UI | `127.0.0.1` |
| `FALKOR_HOST` | FalkorDB hostname, as seen by the backend container | `falkordb` |
| `FALKOR_GRAPH_NAME` | Name of the single shared graph all documents write into | `jivaka` |
| `OLLAMA_HOST` | Ollama base URL, as seen by the backend container | `http://ollama:11434` |
| `OLLAMA_MODEL` | **Required.** Model used for entity/relation extraction | *(none — must be set)* |
| `OLLAMA_REQUEST_TIMEOUT_SECONDS` | How long to wait for Ollama to send more of a chunk's extraction before giving up. Replies are streamed, so a long extraction that keeps producing output is not cut off | `300` |
| `INGEST_MAX_CONCURRENCY` | Most chunk extractions sent to Ollama at once, across all running ingests (see [Large documents](#large-documents)) | `2` |
| `INGEST_LLM_PROVIDER` | `ollama` or `openrouter`: which LLM extracts entities during ingestion (see [Ingesting with OpenRouter](#ingesting-with-openrouter-instead-of-ollama)) | `ollama` |
| `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` | OpenRouter key and model id, when `INGEST_LLM_PROVIDER=openrouter` | none |
| `OPENROUTER_MAX_CONCURRENCY` | Extractions sent to OpenRouter at once | `16` |
| `OPENROUTER_FOR_PATIENT_RECORDS` | Also send (de-identified) patient records to OpenRouter | `false` |
| `INGEST_EXTRACTION_RETRIES` | Extra attempts for a chunk whose extraction failed before it is stored with no entities | `1` |
| `TEXTBOOK_CHUNK_MAX_CHARS` / `PATIENT_RECORD_CHUNK_MAX_CHARS` | Chunk size in characters. Bigger chunks mean fewer LLM calls | `1500` / `1200` |
| `OLLAMA_EMBED_MODEL` | Embedding model for retrieval (chunks at ingest, questions at query time) | `bge-m3` |
| `EMBEDDING_DIMENSION` | Vector size of `OLLAMA_EMBED_MODEL`; fixed into FalkorDB's vector index on first use | `1024` |
| `INGEST_EMBED_CHUNKS` | Embed each chunk while ingesting. Set `false` to ingest faster and run `jivaka embed-backfill` later | `true` |
| `INGEST_SUMMARIES` | Have the local model write a 2-3 sentence summary of each document when its ingest finishes | `true` |
| `DEFINITION_SOURCE` | `stub` (curated offline dataset) or `umls` (not yet implemented) | `stub` |
| `UPLOAD_DIR` | Where uploaded files are written inside the backend container | `/app/data/uploads` |
| `OCR_TEXT_DENSITY_THRESHOLD` | Chars-per-pixel² below which a page is treated as scanned and routed to OCR | `0.005` (placeholder, untuned) |

### Large documents

Chunking never calls the LLM: text is split by paragraphs (and, for patient records, by section headers) up to the chunk size. The time goes into one Ollama extraction per chunk, so a large document's ingest time is roughly its chunk count times one extraction.

- Up to `INGEST_MAX_CONCURRENCY` extractions run at once, shared by all running ingests. While they run, finished chunks are written to the graph in order, a few batched queries per chunk, and each chunk is marked finished as it is written, so a re-upload after a restart carries on from there.
- They only run side by side if Ollama is allowed to serve several requests at once (`OLLAMA_NUM_PARALLEL` set on the Ollama server, which costs extra memory per slot). With Ollama serving one at a time, the second request waits in Ollama's queue; that still removes the pause between chunks, but doesn't double throughput. Set `INGEST_MAX_CONCURRENCY` to match `OLLAMA_NUM_PARALLEL`.
- Chunks whose text repeats an earlier chunk of the same file (boilerplate, repeated XML fields) reuse that chunk's extraction instead of calling Ollama again. The ingest result reports these as `reused_extractions`.
- A chunk whose extraction still fails after `INGEST_EXTRACTION_RETRIES` is stored with no entities and counted in `failed_chunks`, rather than stopping the whole ingest.
- Raising the chunk sizes cuts the number of LLM calls, at the cost of longer prompts per call. Changing them only affects new ingests.

### Ingesting with OpenRouter instead of Ollama

For very large documents (for example the NCIt thesaurus, about 67,000 chunks), a CPU-only Ollama is far too slow. Ingestion can send its extraction calls to a cloud model on [OpenRouter](https://openrouter.ai) instead. Add to `.env` (git-ignored, never commit the key):
```bash
INGEST_LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=google/gemini-2.5-flash-lite
```
then `docker compose up -d backend` to restart it with the new settings.

- The model must support JSON mode. Requests ask OpenRouter to route only to providers that honour it.
- `OPENROUTER_MAX_CONCURRENCY` (default `16`) extractions run at once instead of `INGEST_MAX_CONCURRENCY`. Rate-limit (429) and server errors are retried with backoff; lower it if the logs show many retries.
- `OPENROUTER_DENY_DATA_COLLECTION=true` (default) only uses providers that don't store or train on prompts.
- **Patient records still go to Ollama** unless `OPENROUTER_FOR_PATIENT_RECORDS=true`. They are de-identified before extraction, so the model only sees the de-identified text, but de-identification can miss identifiers, so sending them to a cloud API is an explicit opt-in.
- Chat keeps using Ollama, so `OLLAMA_MODEL` is still required.
- The ingest page shows which model each document type and chat use, in a bar under the title (also at `GET /models`), and tags each running ingest with its provider.
- Cost is per token: roughly one call of about 650 input and 300 output tokens per 1,500-character chunk. Check the model's price on OpenRouter before a big ingest.

### Reusing an existing Ollama instead of the bundled one

If the host already runs Ollama (natively or in another stack) with your model already pulled, don't run a second one:
```bash
COMPOSE_PROFILES=
OLLAMA_HOST=http://host.docker.internal:11434
OLLAMA_MODEL=<a model already pulled there>
```
Also pull the embedding model there (`ollama pull bge-m3`). If you forget, the backend pulls it on first use, which makes that first ingest/retrieval slow.
`host.docker.internal` resolves to the host from inside the backend container on both Docker Desktop and Linux (the compose file adds the needed `extra_hosts` entry for Linux).

### Avoiding port collisions

If `3000` or `8000` are already taken by something else on the host, set `FALKOR_UI_PORT` / `BACKEND_PORT` (and `FALKOR_PORT` if `6379` collides too) to free ports instead — everything else about the stack is unaffected.

## 3. Running the stack

```bash
docker compose up --build
```

or the equivalent wrapper script:

```bash
scripts/deploy.sh
```

This starts (with default `.env`):
1. **falkordb** — the graph database. Browser UI at `http://localhost:${FALKOR_UI_PORT}` (default [http://localhost:3000](http://localhost:3000)); protocol port `${FALKOR_PORT}` (default `6379`).
2. **ollama** — the local LLM server, port `11434`. Skipped if `COMPOSE_PROFILES` is cleared (reusing an existing Ollama instead).
3. **ollama-pull** — a one-shot job that pulls `OLLAMA_MODEL` and `OLLAMA_EMBED_MODEL` into the `ollama` service, then exits. Ignore its "exited with code 0" status; that's success. Also skipped when `COMPOSE_PROFILES` is cleared.
4. **backend** — the Jivaka API, port `${BACKEND_PORT}` (default `8000`).

Check everything is healthy:

```bash
docker compose ps
```

### Managing an already-built stack

Four scripts under `scripts/` wrap the equivalent `docker compose` commands (all resolve paths relative to the repo root, so they can be run from anywhere):

| Script | Equivalent | When to use |
|---|---|---|
| `scripts/deploy.sh` | `docker compose build && docker compose up -d` | First run, or after source/dependency changes |
| `scripts/start.sh` | `docker compose up -d` | Start using images already built - no rebuild |
| `scripts/stop.sh` | `docker compose down` | Stop and remove containers - volumes/data untouched |
| `scripts/restart.sh` | `docker compose restart` | Quick in-place restart, e.g. after an `.env` change |

None of these touch volumes or bind-mounted data (FalkorDB's graph, `data/uploads/`) - only `docker ... -v`/`--volumes` flags would, and none of these scripts pass them.

## 4. Ingesting a document

**Easiest: the web page.** Open `http://localhost:${BACKEND_PORT}` (default [http://localhost:8000](http://localhost:8000)) in a browser, upload a file and pick `patient_record` or `textbook`.

- The document opens in the panel on the left as soon as the file is read. While it ingests, a progress card shows a bar, the chunks being worked on with their stage (✓ done, ⏳ in progress, ○ waiting), and an estimate of the time left.
- **Pause** stops after the chunks already being extracted are written; **Resume** carries on. **Cancel** stops and removes what was written. The same buttons are on the document's row in Recent documents.
- When it finishes, the panel shows a short summary of the document written by the local model, the run's numbers, and the Tree/Graph views.
- Recent documents, on the right, lists past ingests; click one to open it in the left panel.

See §7 for the API behind it.

**Or the CLI**, from within the `data/uploads/` folder (bind-mounted into the backend container):

```bash
docker compose exec backend jivaka ingest /app/data/uploads/your-file.pdf --doc-type textbook --print-graph
```

- `--doc-type` is required: `patient_record` or `textbook`. There is no automatic classifier yet — you tell it which chunking strategy to use.
- Supported file types: `.pdf`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.tiff`, `.epub`, `.mobi`.
- `.pdf` pages with a real text layer are read directly; pages that look scanned (or any raw image) are routed through local, offline OCR (EasyOCR) automatically. No flag needed. `.epub`/`.mobi` are always clean text (one "page" per chapter) and never go through OCR.
- `--print-graph` prints the resulting Chunk → Entity → Definition structure as a tree, plus any extracted entity relations.

Output includes the `doc_id` (a UUID) — you'll need it for the next step. Note: the CLI's `jivaka ingest` runs synchronously and blocks until done (unlike the web page/API, which run it as a background job — see §7).

## 5. Inspecting the resulting graph

Three ways, in order of convenience:

**CLI:**
```bash
docker compose exec backend jivaka graph-show <doc_id>
```

**FalkorDB browser UI:** open [http://localhost:3000](http://localhost:3000), select the `jivaka` graph, and run Cypher directly, e.g.:
```cypher
MATCH (d:Document {id: "<doc_id>"})-[:HAS_CHUNK]->(c:Chunk)-[:MENTIONS]->(e:Entity)
OPTIONAL MATCH (e)-[:DEFINED_AS]->(def:Definition)
RETURN c, e, def
```

**HTTP API:**
```bash
curl http://localhost:8000/documents/<doc_id>/graph
```

## 6. Embeddings (vector search for chat)

Every chunk is embedded during ingestion with `OLLAMA_EMBED_MODEL` (bge-m3 by default, multilingual), shown as the "embedding for search" stage on the page. Chat embeds each question with the same model and merges the nearest chunks with its entity matches (see [Asking questions](#8-asking-questions-chat)). Embeddings always come from the local Ollama, even when extraction runs on OpenRouter. If an embedding call fails, the chunk is still ingested, just without a vector; the ingest result's `chunks_embedded` count is then lower than `chunk_count`.

**Documents ingested before embeddings existed** have no vectors, and vector search can't reach them. Embed them once:
```bash
docker compose exec backend jivaka embed-backfill            # every chunk missing an embedding
docker compose exec backend jivaka embed-backfill --doc-id <doc_id>
```
It's safe to re-run, since chunks that already have embeddings are skipped. It also fills in chunks that failed to embed during an ingest. On a large graph it takes a while (one Ollama call per chunk).

**Changing the embedding model:** the vector size is fixed into the index the first time it's created. After switching `OLLAMA_EMBED_MODEL`/`EMBEDDING_DIMENSION`, run these in the FalkorDB UI, then re-run `jivaka embed-backfill`:
```cypher
DROP VECTOR INDEX FOR (c:Chunk) ON (c.embedding)
```
```cypher
MATCH (c:Chunk) SET c.embedding = NULL
```

## 7. Using the HTTP API directly

`POST /ingest` no longer blocks until ingestion finishes (it used to) — since a document can take 30s–3min (LLM calls per chunk), it now saves the upload, starts ingestion as a background job, and returns immediately:

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@/path/to/local/file.pdf" \
  -F "doc_type=textbook"
# => {"job_id": "...", "status": "queued"}
```

Poll the job until it reaches a terminal state:

```bash
curl http://localhost:8000/jobs/<job_id>
# => {"id": "...", "status": "running", "progress": "chunk 41/300",
#     "total_chunks": 300, "chunks_done": 41, "eta_seconds": 870.2,
#     "chunk_window": [{"index": 39, "state": "done", "stage": null},
#                      {"index": 41, "state": "in_progress", "stage": "extracting entities"}, ...],
#     "pause_requested": false, "cancel_requested": false, "result": null, "error": null, ...}
```

`status` is one of `queued`, `running`, `paused`, `succeeded`, `failed`, `cancelled`. `chunk_window` lists the chunks in progress (several run at once) with their stage (`embedding for search`, `extracting entities`, `writing to graph`), plus a few finished chunks before and pending ones after; the page draws its checklist from it. `eta_seconds` is this run's average pace so far times the chunks left. On `failed`, `error` holds the exception message. Job state is in memory only, so it's lost on a backend restart.

**Pausing and resuming a job:**

```bash
curl -X POST http://localhost:8000/jobs/<job_id>/pause
curl -X POST http://localhost:8000/jobs/<job_id>/resume
```

After Pause, the chunks already being extracted finish and are written, then the job parks and `status` becomes `paused` (until then `pause_requested` is `true`, shown as "Pausing…"). Resume continues with the next chunk. A paused job can still be cancelled. A paused job lives in memory like a running one, so **restarting the backend ends it**: its document shows as *interrupted*, and uploading the same file again continues where it stopped.

**Cancelling a running job:**

```bash
curl -X POST http://localhost:8000/jobs/<job_id>/cancel
# => {"id": "...", "status": "running", "cancel_requested": true}
```

The ingest stops after the chunk it is on, and everything it wrote is removed (shared `Definition` nodes are never touched).

`GET /documents` lists ingested documents, newest first, with `display_name` (the name you uploaded; `filename` is the uuid-prefixed name on disk), `status` (`done`, or `incomplete` while ingesting or after an interruption) and `summary`, a 2-3 sentence description the local model writes when ingestion finishes. Documents ingested before summaries existed have none.

**Deleting a document:**

```bash
curl -X DELETE http://localhost:8000/documents/<doc_id>
# => {"deleted": true, "id": "..."}
```

Removes the document's `Chunk`/`Entity` nodes and all their relationships from the graph (again, never touching shared `Definition` nodes) and deletes the original uploaded file from `data/uploads/`. Not reversible.

A backend restart kills any running ingest; its document stays in the graph with `status: "incomplete"` (shown as *interrupted* on the page). Uploading the same file again with the same `doc_type` **continues where it stopped**: chunks whose extraction had finished are kept, and only the rest go to the LLM (the job's `result.resumed_chunks` says how many were reused). To discard an interrupted document instead, use its **Delete** button or:

```bash
curl -X DELETE http://localhost:8000/documents/<doc_id>
```

This only deletes interrupted documents (409 for finished ones, or while an ingest is still writing it; cancel that job instead).

There is no authentication on this API — it's for local verification only, not production/public exposure.

## 8. Asking questions (chat)

Open [http://localhost:8000/chat](http://localhost:8000/chat) (also linked from the ingestion page) and ask a question in Thai or English. Every question searches the whole graph - textbooks and de-identified patient records together - and the answer is written only from what that search finds:

1. The question is embedded with `OLLAMA_EMBED_MODEL` and the nearest chunks are found in the vector index. It is also split into candidate terms (1-4 word runs; Thai is word-segmented with PyThaiNLP) and matched against `Entity.normalized_name` and `Definition.normalized_term`. A Thai question also gets one short Ollama call that translates its medical terms to English, since most textbooks are English.
2. Chunks are ranked by how many matched entities they mention, plus half weight for entities one `RELATED_TO` hop away. That ranking and the vector ranking are merged (reciprocal rank fusion), so a chunk found either way can be used. The top `RETRIEVAL_TOP_K` (default 6) become numbered sources.
3. The same Ollama model as ingestion (`OLLAMA_MODEL`) writes the answer from those sources only, citing them as `[1]`, `[2]`, and streams it to the page. Click a citation or a source to see the passage, its entities and definitions.
4. If nothing matches, the page says so instead of letting the model answer from memory.

To ask about one patient, put their pseudonym in the question, e.g. "What was P-0001 given for pneumonia?". Follow-up questions in the same tab reuse the previous patient and terms. The conversation lives only in the browser tab; reloading or "New chat" clears it.

Chat and ingestion share one Ollama model, so while a document is ingesting, an answer waits for the model ("Writing answer…" stays up longer).

From the CLI, the same pipeline: `docker compose exec backend jivaka ask "How is pneumonia treated?"` prints the answer and its sources.

The HTTP API behind the page:

- `POST /chat` with `{"messages": [{"role": "user", "content": "..."}]}` (the whole conversation so far, ending with the new question) returns Server-Sent Events: `status` (`searching`, `writing`), `sources` (the numbered chunks), `token` (answer text, many), `done`, or `error`.
- `GET /chunks/{chunk_id}` returns one source chunk with its document label, entities and definitions.

## 9. Patient record de-identification

Patient records (`doc_type=patient_record`) are de-identified **before chunking**, so the graph never stores names or identifiers for them: chunk text, extracted entities and the chat all see only the de-identified text. The original upload stays in `data/uploads`.

- **Replaced:** names (after a title such as Mr./Dr./นาย/นางสาว/นพ., after a `Name:`/`ชื่อ:` label, or found by NER), hospital numbers after a label (`HN`, `AN`, `MRN`, `เลขประจำตัวผู้ป่วย`, ...), 13-digit Thai national IDs, phone numbers, emails, dates (numeric, English and Thai month names, Buddhist Era years) and addresses after an `Address:`/`ที่อยู่` label. NER (spaCy `en_core_web_sm` for English, PyThaiNLP ThaiNER for Thai) adds names and places that have no such cue.
- **Placeholders:** `[PERSON-1]`, `[PERSON-2]`, ... (the same person keeps the same number throughout the document, and a name seen once is removed wherever it appears again), `[DATE]`, `[PHONE]`, `[EMAIL]`, `[ID]`, `[ADDRESS]`, `[PLACE]`. Durations ("3 days", "3 วัน"), doses and vital signs are kept.
- **Pseudonyms:** each patient document gets `P-0001`, `P-0002`, ... (`Document.pseudonym`). Chat shows the pseudonym, never the filename.
- **Hospital ID formats:** if your hospital numbers look different, add regexes as a JSON list in `DEID_EXTRA_ID_PATTERNS`; every match becomes `[ID]`.
- **Documents ingested before this existed:** run `docker compose exec backend jivaka deid-backfill` once. It de-identifies their chunks in place, deletes entities whose names contained an identifier, and assigns pseudonyms. Until then, chat ignores those documents.

Automatic de-identification misses some identifiers (unusual names in free text, identifiers in formats it doesn't know), so it lowers the risk but does not replace access control. The ingestion page and `GET /documents/{id}/graph` still show filenames, which often contain patient names.

## 10. Graph model, in brief

One shared FalkorDB graph (`FALKOR_GRAPH_NAME`). Every `Chunk` and `Entity` node carries a `doc_id` property scoping it to its source document. `Definition` nodes are deduplicated across documents (merged on normalized term + source) — if two documents both mention "hypertension," they share one `Definition` node.

```
(:Document)-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(:Entity)-[:DEFINED_AS]->(:Definition)
                                                  (:Entity)-[:RELATED_TO {relation_type}]->(:Entity)
```

Patient `Document` nodes also carry a `pseudonym`, and their `Chunk` nodes `deidentified = true`. A single `(:Counter {name: 'patient_pseudonym'})` node holds the last pseudonym number handed out.

`Chunk.embedding` holds the chunk's vector (`vecf32`, indexed by a cosine vector index). FalkorDB's `db.idx.vector.queryNodes` returns cosine *distance* as its `score` (lower is closer), even though its docs call it similarity.

## 11. Known limitations (current scaffold)

- `DEFINITION_SOURCE=stub` only ships ~10 curated terms (`data/reference/definitions_stub.json`). Real MeSH/UMLS integration requires a UTS license and is not implemented (`DEFINITION_SOURCE=umls` raises `NotImplementedError`).
- Entity extraction quality depends entirely on the Ollama model you choose and its prompt-following ability — there's no dedicated clinical NER model in this version.
- Each document gets a 2-3 sentence LLM-written summary as the last ingestion step (one extra Ollama call, roughly 30-90s on CPU; best-effort - if it fails the ingest still succeeds, just without a summary). Documents ingested before this feature have none.
- One document ingests at a time per request, and each runs its own background job — there's no batch/queue-based ingestion of many documents at once, and job status is in-memory only (lost on a backend restart).
- `.mobi` parsing quality varies by file — the unpacking library's output isn't perfectly uniform across older MOBI vs. newer hybrid (KF8/AZW3) files; treat it as best-effort until tested against real files.
- Re-uploading the same file (same content hash and `doc_type`) doesn't create a second `Document`: the job succeeds with `"duplicate": true` and returns the existing document. A leftover from an earlier failed run of the same file is replaced. Duplicates already in the graph from before this check existed aren't cleaned up automatically.
- Vector search only covers chunks that have an embedding. Documents ingested before embeddings came back have none until `jivaka embed-backfill` is run; until then chat finds them by entity names only.
- Each patient document gets its own pseudonym: two documents about the same person are two pseudonyms.
- There is no login. Chat makes de-identified patient records readable to anyone who can reach the backend - see the security note in the README before exposing it.

## 12. Troubleshooting

- **`backend` container fails immediately on startup:** almost always a missing `OLLAMA_MODEL` in `.env` — the app fails fast rather than silently using an undefined model.
- **`jivaka ingest` hangs on first run:** the Ollama model may still be downloading (check `docker compose logs ollama-pull`), or EasyOCR is downloading its model weights on first OCR use (check `docker compose logs backend`).
- **Ingesting a patient record fails with `Corpus 'thainer-1.4' not found` or `Can't find model 'en_core_web_sm'`:** the NER models are installed when the backend image is built; rebuild it (`docker compose build backend`). Outside Docker, run `python -c "from pythainlp.corpus import download; download('thainer-1.4', url='https://raw.githubusercontent.com/PyThaiNLP/pythainlp-corpus/master/db.json')"`.
- **Chat says it found nothing:** the question's terms must match entity names in the graph. Try the term as the documents write it (e.g. "type 2 diabetes mellitus"), and check the documents were ingested after an Ollama model was available (0 entities per chunk means extraction failed).
- **FalkorDB browser UI shows an empty graph:** confirm you're viewing the graph named in `FALKOR_GRAPH_NAME` (default `jivaka`), not a different/default graph.
