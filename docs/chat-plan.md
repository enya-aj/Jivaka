# Chat UI over local LLM + RAG + FalkorDB — plan

Status as of 2026-10-04: **phases 1–2 done** (embeddings + retrieval). Phases 3–5 are planned.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Embedding model | `bge-m3` via Ollama (1024-dim) | Multilingual, so Thai questions also work. Runs locally on the same Ollama as extraction. |
| Where embeddings come from | Ollama, **not** FalkorDB | FalkorDB stores `vecf32` vectors and has an HNSW vector index (`db.idx.vector.queryNodes`), but it does not generate embeddings. FalkorDB's own GraphRAG SDK also calls an external embedding model. |
| Retrieval v1 | Hybrid: vector search + exact entity match, reciprocal rank fusion, graph expansion (entities → Definitions, `RELATED_TO`) | One vector query instead of the reference repo's one LLM call per document. Full U-Retrieval waits until there are enough documents for routing to matter. |
| Conversation storage v1 | Browser `localStorage` | Nothing patient-related is saved on the server yet. Designed to move to per-user server storage behind SSO (see below). |
| Chat transport | `POST /chat` returning Server-Sent Events | Streams tokens from Ollama `/api/chat`. Works with a stateless backend because the client sends the history. |

## Request flow

```
question ─► embed (bge-m3) ─► vector search on Chunk.embedding ─┐
        └─► 1–4-word terms ─► Entity.normalized_name match ─────┴─► RRF fuse, top-k
                                                                     │
          Definitions + RELATED_TO for those chunks' entities ◄──────┘
                                     │
          prompt: numbered sources [1]..[k] + definitions + relations + history
                                     │
          Ollama /api/chat (stream) ─► SSE: sources → token… → done | error
```

## Phases

1. **Embeddings (done).**
   - `OllamaClient.embed`, `ingestion/embedder.py`.
   - Each chunk is embedded during ingest (best-effort; the count is in `chunks_embedded`).
   - Cosine vector index on `Chunk.embedding` in `db/schema.py`.
   - `jivaka embed-backfill` fills in older or failed chunks.
2. **Retrieval (done).**
   - `retrieval/retriever.py`, `POST /retrieve`, `jivaka retrieve`.
   - Checked against a real FalkorDB (embedded build): the `queryNodes` score is cosine **distance**, which we convert to similarity.
3. **Chat API.**
   - `POST /chat {messages, doc_ids?}` returns SSE events `sources`, `token`, `done`, `error`.
   - Async httpx streaming; generation is cancelled when the client disconnects.
   - System prompt: answer only from the numbered sources, cite them as `[n]`, and say "not found in the indexed documents" instead of guessing.
   - New settings: `OLLAMA_CHAT_MODEL` (falls back to `OLLAMA_MODEL`) and a chat timeout.
4. **Chat UI** (`web/chat.html` at `/chat`, plain JS with no build step, like `index.html`).
   - **Left:** conversations and document scope.
   - **Centre:** streamed markdown, `[n]` citation chips, stop button, and "waiting for model" when Ollama is busy with ingestion.
   - **Right:** sources for the selected answer (chunk, document and page, entities, definitions).
   - A "not medical advice" banner.
5. **Later.**
   - Route by document summary (the U-Retrieval down-stroke).
   - A small evaluation set of question/expected-chunk pairs to tune `k` and fusion.
   - Server-side conversations (below).

## Built for multiple users later (OAuth / SSO)

v1 is single-user with `localStorage`. These choices keep the move to SSO additive rather than a rewrite.

**Frontend**
- All conversation access goes through a small `ConversationStore` interface (`list / get / save / delete`). v1 ships `LocalStorageStore`. Later, `ApiStore` calls `/conversations` with the same shapes.
- Records use the future server schema now: `{schema_version, id (uuid), owner, title, created_at, updated_at, doc_scope, messages: [{id, role, content, sources, created_at}]}`. `owner` is `null` in v1.
- Storage keys are namespaced per user: `jivaka:v1:conversations:<user_key>`. `user_key` is `local` now and the SSO subject (`sub`) later, so two people on a shared ward workstation never see each other's chats. On logout, the page clears that user's keys, since chats may contain patient data.
- Add a one-time "import local conversations to my account" step when server storage arrives.

**Backend**
- `/chat` is stateless: the client sends the history, so it works the same before and after server storage.
- Add a `get_current_user()` FastAPI dependency in phase 3. It returns an anonymous user for now, and every chat and retrieval route depends on it. Turning on SSO then only swaps that dependency.
- SSO: OIDC Authorization Code + PKCE against the hospital's identity provider (or Keycloak/Authentik if there isn't one). The backend validates JWTs against the provider's JWKS.
  - Quickest way to start: `oauth2-proxy` in front of the backend, passing the verified identity in headers that `get_current_user()` reads.
  - Later: validate tokens in the backend directly.
- **Authorization belongs in retrieval, not the UI.** When documents gain an owner or visibility (patient records especially), the server computes the allowed `doc_ids` for the current user and always passes them to `Retriever.retrieve(doc_ids=...)`. That filter already exists. A UI-only filter would let any user's questions pull other users' records into an answer.
- Audit log of who asked what and which patient-record chunks were returned. This becomes necessary once real patient data and multiple users are involved.
- Ingestion and deletion endpoints get role checks (e.g. only `admin` or `curator` can ingest or delete).

## Known risks

- **Shared CPU-bound Ollama:** chat requests queue behind ingestion. The UI must show waiting clearly. A smaller dedicated chat model or a second Ollama instance would fix it.
- **The embedding dimension is fixed into the index.** Changing model means dropping the index, clearing embeddings, and running the backfill (see the user manual §6).
- **Entity matching is exact and splits on spaces**, so Thai questions depend on vector search alone.
