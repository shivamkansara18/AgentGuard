import unittest

from agentguard.features.embeddings import (
    EMBEDDING_DIMENSION,
    EmbeddingCache,
    TextEmbedding,
)


class FakeEncoder:
    cache_namespace = "test-encoder-v1"

    def __init__(self) -> None:
        self.inputs: list[str] = []
        self.zero_vector = False

    def encode(self, text: str) -> TextEmbedding:
        self.inputs.append(text)
        vector = (
            (0.0,) * EMBEDDING_DIMENSION
            if self.zero_vector
            else (1.0,) + (0.0,) * (EMBEDDING_DIMENSION - 1)
        )
        return TextEmbedding(vector=vector, truncated=False)

    def encode_many(self, texts: tuple[str, ...]) -> tuple[TextEmbedding, ...]:
        return tuple(self.encode(text) for text in texts)


class EmbeddingCacheTests(unittest.TestCase):
    def test_redacts_before_hashing_and_encoder_invocation(self) -> None:
        encoder = FakeEncoder()
        cache = EmbeddingCache(encoder)

        first = cache.encode("api_key=first-secret")
        second = cache.encode("api_key=second-secret")

        self.assertEqual(first, second)
        self.assertEqual(encoder.inputs, ["[REDACTED_SECRET]"])
        self.assertEqual(cache.info.hits, 1)
        self.assertEqual(cache.info.misses, 1)

    def test_cache_is_bounded_and_uses_lru_eviction(self) -> None:
        encoder = FakeEncoder()
        cache = EmbeddingCache(encoder, max_entries=2)

        cache.encode("alpha")
        cache.encode("beta")
        cache.encode("alpha")
        cache.encode("gamma")
        cache.encode("beta")

        self.assertEqual(cache.info.entries, 2)
        self.assertEqual(cache.info.max_entries, 2)
        self.assertEqual(cache.info.hits, 1)
        self.assertEqual(cache.info.misses, 4)
        self.assertEqual(cache.info.evictions, 2)

    def test_batch_deduplicates_content_before_encoding(self) -> None:
        encoder = FakeEncoder()
        cache = EmbeddingCache(encoder)

        embeddings = cache.encode_many(("repeat", "other", "repeat"))

        self.assertEqual(embeddings[0], embeddings[2])
        self.assertEqual(encoder.inputs, ["repeat", "other"])
        self.assertEqual(cache.info.misses, 2)
        self.assertEqual(cache.info.hits, 1)

    def test_character_limit_is_reported_as_truncation(self) -> None:
        encoder = FakeEncoder()
        cache = EmbeddingCache(encoder)

        embedding = cache.encode("x" * 65_537)

        self.assertTrue(embedding.truncated)
        self.assertEqual(len(encoder.inputs[0]), 65_536)

    def test_empty_text_and_zero_norm_embeddings_are_rejected(self) -> None:
        encoder = FakeEncoder()
        cache = EmbeddingCache(encoder)
        with self.assertRaisesRegex(ValueError, "empty"):
            cache.encode(" \n ")

        encoder.zero_vector = True
        with self.assertRaisesRegex(ValueError, "non-zero norm"):
            cache.encode("nonempty")

    def test_cache_requires_positive_capacity(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_entries"):
            EmbeddingCache(FakeEncoder(), max_entries=0)
