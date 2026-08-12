"""Embedding provider interface and offline Gemini implementation."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

from .config import RagConfig


class EmbeddingError(RuntimeError):
    """Raised when a provider cannot return valid vectors."""


class EmbeddingProvider(ABC):
    """Provider-neutral interface used by ingestion and future retrieval."""

    model: str
    dimension: int

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Batch embeddings through the Google GenAI SDK.

    The SDK is only used by the offline ingestion command. Live request code
    must never call document embedding.
    """

    def __init__(self, config: RagConfig, client: Any | None = None):
        self.model = config.embedding_model
        self.dimension = config.embedding_dimension
        self.batch_size = config.embedding_batch_size
        self._client = client
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise EmbeddingError(
                    "Gemini embeddings require the google-genai package."
                ) from exc
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get(
                "GOOGLE_API_KEY"
            )
            if not api_key:
                raise EmbeddingError(
                    "Set GEMINI_API_KEY or GOOGLE_API_KEY before running ingestion."
                )
            self._client = genai.Client(api_key=api_key)

    @staticmethod
    def _vectors(response: Any) -> list[list[float]]:
        raw_embeddings = getattr(response, "embeddings", None)
        if raw_embeddings is None and isinstance(response, dict):
            raw_embeddings = response.get("embeddings")
        vectors: list[list[float]] = []
        for item in raw_embeddings or []:
            values = getattr(item, "values", None)
            if values is None and isinstance(item, dict):
                values = item.get("values")
            if values is None:
                raise EmbeddingError("Gemini returned an embedding without values.")
            vectors.append([float(value) for value in values])
        return vectors

    def _request_contents(self, texts: list[str]) -> list[Any]:
        """Keep Gemini Embedding 2 inputs as separate content items.

        The Google GenAI SDK normalizes ``list[str]`` into one user content
        with multiple text parts for Gemini Embedding 2.  That request returns
        one vector for the combined content instead of one vector per text.
        Explicit content dictionaries preserve the batch cardinality expected
        by the ingestion pipeline.
        """
        if "gemini-embedding-2" in self.model.lower():
            return [
                {"role": "user", "parts": [{"text": text}]}
                for text in texts
            ]
        return texts

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = self._client.models.embed_content(
                model=self.model,
                contents=self._request_contents(texts),
                config={
                    "task_type": task_type,
                    "output_dimensionality": self.dimension,
                },
            )
        except Exception as exc:
            raise EmbeddingError(
                f"Gemini embedding request failed for model {self.model}: {exc}"
            ) from exc
        vectors = self._vectors(response)
        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Gemini returned {len(vectors)} vectors for {len(texts)} texts."
            )
        for vector in vectors:
            if len(vector) != self.dimension:
                raise EmbeddingError(
                    f"Expected {self.dimension}-dimensional embeddings, "
                    f"received {len(vector)}."
                )
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed(batch, "RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embed([text], "RETRIEVAL_QUERY")
        return vectors[0]


def create_embedding_provider(
    config: RagConfig | None = None,
) -> EmbeddingProvider:
    config = config or RagConfig.from_env()
    provider = config.embedding_provider.strip().lower()
    if provider in {"gemini", "google", "google-genai"}:
        return GeminiEmbeddingProvider(config)
    raise ValueError(
        f"Unsupported RAG_EMBEDDING_PROVIDER={config.embedding_provider!r}. "
        "Phase 4 supports gemini."
    )
