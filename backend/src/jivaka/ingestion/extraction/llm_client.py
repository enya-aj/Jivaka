import json
import time
from typing import Iterator, Optional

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
        """Runs a JSON-format /api/generate and returns the parsed object.

        The reply is streamed, so the request timeout applies to the gap
        between pieces of output rather than to the whole generation: a long
        but steadily progressing extraction (or one that waited in Ollama's
        queue behind another request) is not cut off."""
        for attempt in range(2):
            with self._client.stream("POST", "/api/generate", json=self._generate_body(prompt)) as response:
                if response.status_code == 404 and attempt == 0:
                    response.read()
                    self._pull_model()
                    continue
                if response.is_error:
                    response.read()
                response.raise_for_status()
                pieces: list[str] = []
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(f"Ollama error: {data['error']}")
                    pieces.append(data.get("response", ""))
                    if data.get("done"):
                        break
                return json.loads("".join(pieces))
        raise RuntimeError("unreachable")

    def chat_stream(self, messages: list[dict]) -> Iterator[str]:
        """Streams an /api/chat answer, yielding text pieces as Ollama
        produces them. Uses the same model as extraction."""
        for attempt in range(2):
            with self._client.stream(
                "POST",
                "/api/chat",
                json={"model": self.model, "messages": messages, "stream": True},
            ) as response:
                if response.status_code == 404 and attempt == 0:
                    response.read()
                    self._pull_model()
                    continue
                if response.is_error:
                    response.read()
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(f"Ollama error: {data['error']}")
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if data.get("done"):
                        return
                return

    def _generate_body(self, prompt: str) -> dict:
        return {"model": self.model, "prompt": prompt, "format": "json", "stream": True}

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


class LLMUnavailableError(RuntimeError):
    """The model can't serve any chunk right now (bad key, no credits,
    model removed). Raised so the ingest stops instead of recording every
    remaining chunk as failed; the partial document stays resumable."""


class OpenRouterClient:
    """Calls an OpenRouter chat model (OpenAI-compatible API) for JSON
    extraction. Only generate_json is offered: chat stays on Ollama.

    Rate limits (429) and provider hiccups (5xx) are retried here with
    backoff, honouring Retry-After, since a large ingest makes tens of
    thousands of calls; other errors are raised for the extractor's own
    retry and failed-chunk handling."""

    _RETRYABLE = {408, 429, 500, 502, 503, 504}
    # Errors that will hit every chunk alike. 403 is left out: OpenRouter
    # uses it for moderation of a single prompt.
    _FATAL = {
        401: "the OpenRouter API key was rejected",
        402: "the OpenRouter account is out of credits",
        404: "OpenRouter has no provider for this model",
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        max_attempts: int = 6,
    ):
        settings = get_settings()
        self.api_key = api_key or settings.openrouter_api_key
        self.model = model or settings.openrouter_model
        if not self.api_key:
            raise ValueError("INGEST_LLM_PROVIDER=openrouter needs OPENROUTER_API_KEY")
        if not self.model:
            raise ValueError("INGEST_LLM_PROVIDER=openrouter needs OPENROUTER_MODEL")
        self.deny_data_collection = settings.openrouter_deny_data_collection
        self.max_attempts = max_attempts
        self._sleep = time.sleep
        self._client = httpx.Client(
            base_url=base_url or settings.openrouter_base_url,
            timeout=settings.openrouter_request_timeout_seconds,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "X-Title": "Jivaka",
            },
        )

    def generate_json(self, prompt: str) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": 0,
            # Only route to providers that actually honour response_format.
            "provider": {"require_parameters": True},
        }
        if self.deny_data_collection:
            body["provider"]["data_collection"] = "deny"

        for attempt in range(self.max_attempts):
            try:
                response = self._client.post("/chat/completions", json=body)
            except httpx.TransportError:
                if attempt == self.max_attempts - 1:
                    raise
                self._sleep(min(60, 2**attempt))
                continue
            if response.status_code in self._RETRYABLE and attempt < self.max_attempts - 1:
                self._sleep(_retry_after(response) or min(60, 2**attempt))
                continue
            if response.status_code in self._FATAL or (
                response.status_code == 400 and "no endpoints" in response.text.lower()
            ):
                reason = self._FATAL.get(response.status_code, "OpenRouter has no provider for this model")
                raise LLMUnavailableError(
                    f"Ingest stopped: {reason} ({self.model}, HTTP {response.status_code}: "
                    f"{response.text[:300]}). Fix it, then upload the file again to resume."
                )
            if response.is_error:
                raise RuntimeError(f"OpenRouter error {response.status_code}: {response.text[:500]}")
            data = response.json()
            if data.get("error"):
                raise RuntimeError(f"OpenRouter error: {data['error']}")
            content = data["choices"][0]["message"].get("content") or ""
            return _parse_json_reply(content)
        raise RuntimeError("unreachable")


def _retry_after(response: httpx.Response) -> Optional[float]:
    try:
        return min(120.0, float(response.headers["retry-after"]))
    except (KeyError, ValueError):
        return None


def _parse_json_reply(content: str) -> dict:
    """Parses a model's JSON reply, tolerating a ```json fence or text
    before or after the object, which some models add despite JSON mode."""
    text = content.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start == -1:
            raise
        # raw_decode stops at the end of the first complete object, so text
        # after it (even more braces) is ignored.
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        return obj


def _uses_openrouter(doc_type: Optional[str]) -> bool:
    """Whether ingestion sends this document type to OpenRouter, following
    INGEST_LLM_PROVIDER. Patient records and conversation transcripts stay
    on Ollama unless OPENROUTER_FOR_PATIENT_RECORDS is on."""
    from jivaka.ingestion.models import is_patient_doc

    settings = get_settings()
    return settings.ingest_llm_provider == "openrouter" and (
        not is_patient_doc(doc_type) or settings.openrouter_for_patient_records
    )


def build_extraction_client(doc_type: Optional[str] = None):
    """The client ingestion should use for this document type."""
    return OpenRouterClient() if _uses_openrouter(doc_type) else OllamaClient()


def describe_extraction_model(doc_type: Optional[str] = None) -> dict:
    """{"provider", "model"} that ingestion uses for this document type,
    from the settings alone (no client is built, so no key is needed)."""
    settings = get_settings()
    if _uses_openrouter(doc_type):
        return {"provider": "openrouter", "model": settings.openrouter_model}
    return {"provider": "ollama", "model": settings.ollama_model}
