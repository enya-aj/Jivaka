import json
from typing import Optional

import httpx

from jivaka.config import get_settings


class OllamaClient:
    """Thin wrapper around the Ollama HTTP API. Model name comes from
    OLLAMA_MODEL (no default - see config.py) so it's easy to swap models
    without touching code."""

    def __init__(self, host: Optional[str] = None, model: Optional[str] = None):
        settings = get_settings()
        self.host = host or settings.ollama_host
        self.model = model or settings.ollama_model
        self._client = httpx.Client(base_url=self.host, timeout=settings.ollama_request_timeout_seconds)

    def generate_json(self, prompt: str) -> dict:
        response = self._post_pulling_if_missing(
            "/api/generate",
            {
                "model": self.model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
            },
        )
        data = response.json()
        return json.loads(data["response"])

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per input text, in order. Ollama's /api/embed returns
        L2-normalized vectors, which is what the cosine vector index expects."""
        response = self._post_pulling_if_missing("/api/embed", {"model": self.model, "input": texts})
        return response.json()["embeddings"]

    def _post_pulling_if_missing(self, path: str, payload: dict) -> httpx.Response:
        # Ollama answers 404 when the model isn't pulled yet on this host.
        response = self._client.post(path, json=payload)
        if response.status_code == 404:
            self._pull_model()
            response = self._client.post(path, json=payload)
        response.raise_for_status()
        return response

    def _pull_model(self) -> None:
        response = self._client.post(
            "/api/pull",
            json={"name": self.model, "stream": False},
            timeout=None,
        )
        response.raise_for_status()
