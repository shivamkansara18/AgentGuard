"""Pinned MiniLM text embeddings and a bounded in-memory content cache."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from math import fsum, isfinite, sqrt
from threading import RLock
from typing import Protocol

from agentguard.runtime.redaction import redact_text

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIMENSION = 384
MAX_TEXT_CHUNKS = 4
MAX_INPUT_CHARS = 65_536


@dataclass(frozen=True, slots=True)
class TextEmbedding:
    vector: tuple[float, ...]
    truncated: bool

    def __post_init__(self) -> None:
        if len(self.vector) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"expected {EMBEDDING_DIMENSION}-dimensional embedding, "
                f"received {len(self.vector)}"
            )
        if not all(isfinite(value) for value in self.vector):
            raise ValueError("embedding values must be finite")


class TextEncoder(Protocol):
    @property
    def cache_namespace(self) -> str: ...

    def encode(self, text: str) -> TextEmbedding: ...

    def encode_many(self, texts: tuple[str, ...]) -> tuple[TextEmbedding, ...]: ...


@dataclass(frozen=True, slots=True)
class EmbeddingCacheInfo:
    hits: int
    misses: int
    evictions: int
    entries: int
    max_entries: int


class EmbeddingCache:
    """Cache sanitized embeddings by content and encoder namespace."""

    def __init__(self, encoder: TextEncoder, *, max_entries: int = 4096) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        if not encoder.cache_namespace.strip():
            raise ValueError("encoder cache_namespace must not be empty")
        self._encoder = encoder
        self._cache_namespace = encoder.cache_namespace
        self._max_entries = max_entries
        self._entries: OrderedDict[bytes, TextEmbedding] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._lock = RLock()

    def encode(self, text: str) -> TextEmbedding:
        """Redact, hash, and encode text, evicting least-recently-used entries."""
        return self.encode_many((text,))[0]

    def encode_many(self, texts: tuple[str, ...]) -> tuple[TextEmbedding, ...]:
        """Encode a batch while caching each sanitized string independently."""
        if not texts:
            return ()
        prepared: list[tuple[str, bool, bytes]] = []
        for text in texts:
            sanitized, input_truncated = _sanitize_text(text)
            if not sanitized.strip():
                raise ValueError("cannot embed empty text")
            key = sha256(
                self._cache_namespace.encode("utf-8")
                + b"\0"
                + sanitized.encode("utf-8")
            ).digest()
            prepared.append((sanitized, input_truncated, key))

        with self._lock:
            result_by_key: dict[bytes, TextEmbedding] = {}
            missing: dict[bytes, tuple[str, bool]] = {}
            for sanitized, input_truncated, key in prepared:
                cached = self._entries.get(key)
                if cached is not None:
                    self._hits += 1
                    self._entries.move_to_end(key)
                    result_by_key[key] = cached
                elif key in missing:
                    self._hits += 1
                else:
                    self._misses += 1
                    missing[key] = (sanitized, input_truncated)

            if missing:
                keys = tuple(missing)
                encoded_items = self._encoder.encode_many(
                    tuple(missing[key][0] for key in keys)
                )
                if len(encoded_items) != len(keys):
                    raise RuntimeError(
                        "encoder returned a different number of batch vectors"
                    )
                for key, encoded in zip(keys, encoded_items, strict=True):
                    _, input_truncated = missing[key]
                    embedding = TextEmbedding(
                        vector=_unit_vector(encoded.vector),
                        truncated=encoded.truncated or input_truncated,
                    )
                    self._entries[key] = embedding
                    result_by_key[key] = embedding
                    if len(self._entries) > self._max_entries:
                        self._entries.popitem(last=False)
                        self._evictions += 1

            return tuple(result_by_key[key] for _, _, key in prepared)

    @property
    def info(self) -> EmbeddingCacheInfo:
        with self._lock:
            return EmbeddingCacheInfo(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                entries=len(self._entries),
                max_entries=self._max_entries,
            )


class MiniLMTextEncoder:
    """Encode text with the pinned 384-dimensional MiniLM model."""

    def __init__(self, *, device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Install the optional encoder dependencies with "
                "`uv sync --extra embeddings --locked`."
            ) from error

        self._model = SentenceTransformer(
            MODEL_ID,
            revision=MODEL_REVISION,
            device=device,
            trust_remote_code=False,
        )
        self._tokenizer = self._model.tokenizer
        self._max_seq_length = self._model.max_seq_length
        if self._model.get_embedding_dimension() != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"{MODEL_ID}@{MODEL_REVISION} does not expose the expected "
                f"{EMBEDDING_DIMENSION}-dimensional output"
            )
        special_tokens = self._tokenizer.num_special_tokens_to_add(pair=False)
        self._chunk_token_limit = self._max_seq_length - special_tokens
        if self._chunk_token_limit < 1:
            raise RuntimeError("model sequence length leaves no room for text tokens")

    @property
    def cache_namespace(self) -> str:
        return f"{MODEL_ID}@{MODEL_REVISION}:{self._max_seq_length}:{MAX_TEXT_CHUNKS}"

    def encode(self, text: str) -> TextEmbedding:
        return self.encode_many((text,))[0]

    def encode_many(self, texts: tuple[str, ...]) -> tuple[TextEmbedding, ...]:
        """Chunk and encode multiple strings in one model batch."""
        if not texts:
            return ()
        prepared: list[tuple[list[str], bool]] = []
        all_chunks: list[str] = []
        for text in texts:
            sanitized, input_truncated = _sanitize_text(text)
            if not sanitized.strip():
                raise ValueError("cannot embed empty text")
            tokenized = self._tokenizer(
                sanitized,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
                verbose=False,
            )
            token_ids = tokenized["input_ids"]
            max_tokens = self._chunk_token_limit * MAX_TEXT_CHUNKS
            truncated = len(token_ids) > max_tokens
            token_ids = token_ids[:max_tokens]
            chunks = [
                self._tokenizer.decode(
                    token_ids[start : start + self._chunk_token_limit],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                for start in range(0, len(token_ids), self._chunk_token_limit)
            ]
            if not chunks:
                raise ValueError("text produced no tokens for embedding")
            prepared.append((chunks, truncated or input_truncated))
            all_chunks.extend(chunks)

        encoded_chunks = self._model.encode(
            all_chunks,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = tuple(tuple(float(value) for value in row) for row in encoded_chunks)
        if len(vectors) != len(all_chunks):
            raise RuntimeError("encoder returned a different number of chunk vectors")
        if any(len(vector) != EMBEDDING_DIMENSION for vector in vectors):
            raise RuntimeError(
                f"encoder returned a non-{EMBEDDING_DIMENSION}-dimensional chunk"
            )
        embeddings: list[TextEmbedding] = []
        vector_start = 0
        for chunks, truncated in prepared:
            vector_end = vector_start + len(chunks)
            chunk_vectors = vectors[vector_start:vector_end]
            mean_vector = tuple(
                fsum(vector[index] for vector in chunk_vectors) / len(chunk_vectors)
                for index in range(EMBEDDING_DIMENSION)
            )
            embeddings.append(
                TextEmbedding(
                    vector=_unit_vector(mean_vector),
                    truncated=truncated,
                )
            )
            vector_start = vector_end
        return tuple(embeddings)


def _unit_vector(vector: tuple[float, ...]) -> tuple[float, ...]:
    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"expected {EMBEDDING_DIMENSION}-dimensional embedding, "
            f"received {len(vector)}"
        )
    norm = sqrt(fsum(value * value for value in vector))
    if not isfinite(norm) or norm == 0:
        raise ValueError("embedding vector must have a finite, non-zero norm")
    return tuple(value / norm for value in vector)


def cosine_similarity(left: TextEmbedding, right: TextEmbedding) -> float:
    """Compute cosine similarity for validated embedding vectors."""
    numerator = fsum(a * b for a, b in zip(left.vector, right.vector, strict=True))
    left_norm = sqrt(fsum(value * value for value in left.vector))
    right_norm = sqrt(fsum(value * value for value in right.vector))
    if left_norm == 0 or right_norm == 0:
        raise ValueError("cannot compare a zero-norm embedding")
    return max(-1.0, min(1.0, numerator / (left_norm * right_norm)))


def _sanitize_text(text: str) -> tuple[str, bool]:
    if not text.strip():
        return "", False
    redacted = redact_text(text, max_length=max(1, len(text) + 64))
    truncated = len(redacted) > MAX_INPUT_CHARS
    return redacted[:MAX_INPUT_CHARS], truncated
