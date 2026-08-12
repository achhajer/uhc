"""Phase 4 provider-interface and batching tests."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import RagConfig  # noqa: E402
from rag.embeddings import (  # noqa: E402
    EmbeddingError,
    GeminiEmbeddingProvider,
    create_embedding_provider,
)


class FakeModels:
    def __init__(self, dimension: int = 3):
        self.dimension = dimension
        self.calls: list[dict] = []

    def embed_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[float(index + offset) for offset in range(self.dimension)])
                for index, _ in enumerate(contents)
            ]
        )


class FakeClient:
    def __init__(self, dimension: int = 3):
        self.models = FakeModels(dimension)


class Embedding2FakeModels(FakeModels):
    """Model fake that reproduces Embedding 2's list[str] grouping behavior."""

    def embed_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if "gemini-embedding-2" in model and all(
            isinstance(content, str) for content in contents
        ):
            contents = contents[:1]
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[float(index + offset) for offset in range(self.dimension)])
                for index, _ in enumerate(contents)
            ]
        )


class Embedding2FakeClient:
    def __init__(self, dimension: int = 3):
        self.models = Embedding2FakeModels(dimension)


def test_gemini_provider_batches_documents_and_preserves_order():
    config = RagConfig(
        embedding_provider="gemini",
        embedding_model="fake-embedding",
        embedding_dimension=3,
        embedding_batch_size=2,
    )
    client = FakeClient()
    provider = GeminiEmbeddingProvider(config, client=client)
    vectors = provider.embed_documents(["one", "two", "three", "four", "five"])

    assert len(vectors) == 5
    assert len(client.models.calls) == 3
    assert [len(call["contents"]) for call in client.models.calls] == [2, 2, 1]
    assert all(call["config"]["task_type"] == "RETRIEVAL_DOCUMENT" for call in client.models.calls)
    assert provider.embed_query("one") == [0.0, 1.0, 2.0]
    assert client.models.calls[-1]["config"]["task_type"] == "RETRIEVAL_QUERY"


def test_provider_rejects_wrong_embedding_dimension():
    config = RagConfig(
        embedding_provider="gemini",
        embedding_model="fake-embedding",
        embedding_dimension=3,
        embedding_batch_size=2,
    )
    provider = GeminiEmbeddingProvider(config, client=FakeClient(dimension=2))
    try:
        provider.embed_documents(["one"])
    except EmbeddingError as exc:
        assert "Expected 3-dimensional" in str(exc)
    else:
        raise AssertionError("wrong embedding dimension was accepted")


def test_gemini_embedding_2_preserves_one_vector_per_text():
    config = RagConfig(
        embedding_provider="gemini",
        embedding_model="gemini-embedding-2",
        embedding_dimension=3,
        embedding_batch_size=2,
    )
    client = Embedding2FakeClient()
    provider = GeminiEmbeddingProvider(config, client=client)

    vectors = provider.embed_documents(["one", "two", "three"])

    assert len(vectors) == 3
    assert [len(call["contents"]) for call in client.models.calls] == [2, 1]
    assert all(
        isinstance(content, dict)
        and content["role"] == "user"
        and content["parts"][0]["text"]
        for call in client.models.calls
        for content in call["contents"]
    )


def test_factory_rejects_unsupported_provider():
    config = RagConfig(embedding_provider="unsupported")
    try:
        create_embedding_provider(config)
    except ValueError as exc:
        assert "Unsupported RAG_EMBEDDING_PROVIDER" in str(exc)
    else:
        raise AssertionError("unsupported provider was accepted")


def run_all() -> int:
    tests = [
        test_gemini_provider_batches_documents_and_preserves_order,
        test_provider_rejects_wrong_embedding_dimension,
        test_gemini_embedding_2_preserves_one_vector_per_text,
        test_factory_rejects_unsupported_provider,
    ]
    failures = 0
    for test in tests:
        try:
            test()
        except AssertionError as exc:
            failures += 1
            print(f"[FAIL] {test.__name__}: {exc}")
        else:
            print(f"[PASS] {test.__name__}")
    print(f"{len(tests) - failures} passed | {failures} failed | {len(tests)} total")
    return failures


if __name__ == "__main__":
    raise SystemExit(run_all())
