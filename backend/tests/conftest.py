import os

# Ingestion config requires OLLAMA_MODEL to be set (fail-fast by design - see
# jivaka.config.Settings). Tests that never touch the LLM still import modules
# that reference config lazily, so set a harmless placeholder up front.
os.environ.setdefault("OLLAMA_MODEL", "test-model")

# Most tests exercise endpoints without signing in; tests of sign-in itself
# (test_auth.py) turn it back on.
os.environ.setdefault("AUTH_ENABLED", "false")
# Ingest tests must not call a real Ollama for chunk embeddings or document
# summaries, even where the environment turns them on (e.g. inside the
# backend container); tests of those pass a fake embedder/summarizer.
os.environ["INGEST_EMBED_CHUNKS"] = "false"
os.environ["INGEST_SUMMARIES"] = "false"
