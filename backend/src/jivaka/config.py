from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    falkor_host: str = "localhost"
    falkor_port: int = 6379
    falkor_graph_name: str = "jivaka"

    ollama_host: str = "http://localhost:11434"
    # No default on purpose: extraction must fail fast if no model has been chosen,
    # rather than silently calling a nonexistent Ollama model.
    ollama_model: str

    definition_source: str = "stub"
    upload_dir: str = "./data/uploads"
    ocr_text_density_threshold: float = 0.005
    # CPU-bound generation on a contended/shared Ollama instance can take
    # several minutes per chunk; a too-short timeout here is swallowed by the
    # per-chunk error handling in llm_extractor.py and silently yields 0
    # entities for that chunk rather than a visible failure.
    ollama_request_timeout_seconds: float = 300.0

    # Embeddings for retrieval come from Ollama too (FalkorDB stores and
    # searches vectors but can't generate them). bge-m3 is multilingual, so
    # non-English (e.g. Thai) questions still land near the right chunks.
    ollama_embed_model: str = "bge-m3"
    # Must match ollama_embed_model's output size (bge-m3: 1024). It's baked
    # into the FalkorDB vector index when that's first created, so changing
    # the model later means dropping the index and re-running embed-backfill.
    embedding_dimension: int = 1024
    retrieval_top_k: int = 8


@lru_cache
def get_settings() -> Settings:
    """Lazily constructed so importing this module doesn't require OLLAMA_MODEL
    to be set (e.g. for unit tests that never touch the LLM)."""
    return Settings()
