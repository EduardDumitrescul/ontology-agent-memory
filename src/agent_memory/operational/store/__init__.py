"""Operational memory store protocols, DTOs, embeddings, and Cosmos backends."""

from agent_memory.operational.store.cosmos_store import (
    DEFAULT_COSMOS_CONTAINER,
    DEFAULT_COSMOS_DATABASE,
    AzureCosmosStore,
    CosmosContainerProtocol,
)
from agent_memory.operational.store.embeddings import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_LEXICAL_WEIGHT,
    DEFAULT_VECTOR_WEIGHT,
    DeterministicHashEmbedder,
    cosine_similarity,
    hybrid_similarity_score,
    lexical_overlap_score,
)
from agent_memory.operational.store.local_store import LocalCosmosStore
from agent_memory.operational.store.protocols import (
    DEFAULT_AGENT_ID,
    DEFAULT_RUNBOOK_TOP_K,
    DEFAULT_TRAVERSAL_DEPTH,
    ConcurrencyConflictError,
    DependencyTraversal,
    EmbeddingProvider,
    EntityNotFoundError,
    IncidentContext,
    IncidentRecord,
    OntologyStore,
    OperationMetrics,
    RunbookMatch,
    RunbookSearchResult,
    TraversalDirection,
)
from agent_memory.operational.store.validation import CATALOG_PARTITION_KEY

__all__ = [
    "AzureCosmosStore",
    "CATALOG_PARTITION_KEY",
    "ConcurrencyConflictError",
    "CosmosContainerProtocol",
    "DEFAULT_AGENT_ID",
    "DEFAULT_COSMOS_CONTAINER",
    "DEFAULT_COSMOS_DATABASE",
    "DEFAULT_EMBEDDING_DIM",
    "DEFAULT_LEXICAL_WEIGHT",
    "DEFAULT_RUNBOOK_TOP_K",
    "DEFAULT_TRAVERSAL_DEPTH",
    "DEFAULT_VECTOR_WEIGHT",
    "DependencyTraversal",
    "DeterministicHashEmbedder",
    "EmbeddingProvider",
    "EntityNotFoundError",
    "IncidentContext",
    "IncidentRecord",
    "LocalCosmosStore",
    "OntologyStore",
    "OperationMetrics",
    "RunbookMatch",
    "RunbookSearchResult",
    "TraversalDirection",
    "cosine_similarity",
    "hybrid_similarity_score",
    "lexical_overlap_score",
]
