"""Plan-scoped RAG foundation, retrieval, routing, and evidence assembly."""

from .config import RagConfig
from .embeddings import EmbeddingProvider, create_embedding_provider
from .evidence import EvidencePacket, build_evidence
from .models import RagResult
from .retriever import retrieve_plan_context
from .router import RagRoute, classify_rag_need

__all__ = [
    "EmbeddingProvider",
    "EvidencePacket",
    "RagConfig",
    "RagResult",
    "RagRoute",
    "build_evidence",
    "classify_rag_need",
    "create_embedding_provider",
    "retrieve_plan_context",
]
