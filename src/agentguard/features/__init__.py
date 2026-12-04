"""Causal feature extraction for observable trace prefixes."""

from agentguard.features.builder import (
    FEATURE_NAMES,
    FeatureRow,
    PrefixLabel,
    PrefixStream,
    build_prefix_features,
    label_prefixes,
)
from agentguard.features.embeddings import (
    EMBEDDING_DIMENSION,
    MAX_TEXT_CHUNKS,
    MODEL_ID,
    MODEL_REVISION,
    EmbeddingCache,
    EmbeddingCacheInfo,
    MiniLMTextEncoder,
    TextEmbedding,
    TextEncoder,
    cosine_similarity,
)

__all__ = [
    "EMBEDDING_DIMENSION",
    "FEATURE_NAMES",
    "MAX_TEXT_CHUNKS",
    "MODEL_ID",
    "MODEL_REVISION",
    "EmbeddingCache",
    "EmbeddingCacheInfo",
    "FeatureRow",
    "MiniLMTextEncoder",
    "PrefixLabel",
    "PrefixStream",
    "TextEmbedding",
    "TextEncoder",
    "build_prefix_features",
    "cosine_similarity",
    "label_prefixes",
]
