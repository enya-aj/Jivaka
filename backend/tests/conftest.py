import os

# Ingestion config requires OLLAMA_MODEL to be set (fail-fast by design - see
# jivaka.config.Settings). Tests that never touch the LLM still import modules
# that reference config lazily, so set a harmless placeholder up front.
os.environ.setdefault("OLLAMA_MODEL", "test-model")

# Ingest tests must not call a real Ollama for chunk embeddings or document
# summaries; tests of those pass a fake embedder/summarizer explicitly.
os.environ.setdefault("INGEST_EMBED_CHUNKS", "false")
os.environ.setdefault("INGEST_SUMMARIES", "false")
