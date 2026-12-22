"""Deterministic local embedder and hybrid vector + lexical scoring helpers."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from itertools import pairwise

DEFAULT_EMBEDDING_DIM = 128
DEFAULT_VECTOR_WEIGHT = 0.70
DEFAULT_LEXICAL_WEIGHT = 0.30

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_BIGRAM_WEIGHT = 0.50


class DeterministicHashEmbedder:
    """Zero-dependency signed feature-hashing embedder for offline tests and dev.

    Uses blake2b instead of Python's salted hash() so vectors remain identical
    across interpreter restarts and platforms.
    """

    def __init__(self, dimensions: int = DEFAULT_EMBEDDING_DIM) -> None:
        if (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or dimensions <= 0
        ):
            raise ValueError("dimensions must be a positive integer")
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        """Return the fixed output vector dimensionality."""
        return self._dimensions

    def embed(self, text: str) -> tuple[float, ...]:
        """Embed text into an L2-normalized vector of length `dimensions`."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        tokens = _tokenize(text)
        if not tokens:
            return (0.0,) * self._dimensions

        weights = [0.0] * self._dimensions
        for token in tokens:
            _accumulate_feature(weights, f"u:{token}", 1.0)
        for left, right in pairwise(tokens):
            _accumulate_feature(weights, f"b:{left}_{right}", _BIGRAM_WEIGHT)

        normalized = _l2_normalize(weights)
        return normalized if normalized is not None else (0.0,) * self._dimensions


def cosine_similarity(
    vector_a: Sequence[float], vector_b: Sequence[float]
) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two equal-length vectors."""
    if not vector_a or not vector_b:
        raise ValueError("Vectors must be non-empty")
    if len(vector_a) != len(vector_b):
        raise ValueError(
            f"Vector dimensions must match ({len(vector_a)} != {len(vector_b)})"
        )
    if not (
        all(math.isfinite(x) for x in vector_a)
        and all(math.isfinite(x) for x in vector_b)
    ):
        raise ValueError("Vectors must contain only finite numbers")

    unit_a = _l2_normalize(vector_a)
    unit_b = _l2_normalize(vector_b)
    if unit_a is None or unit_b is None:
        return 0.0

    dot = sum(a * b for a, b in zip(unit_a, unit_b, strict=True))
    return max(-1.0, min(1.0, dot))


def lexical_overlap_score(query: str, document: str) -> float:
    """Return fraction in [0.0, 1.0] of unique query tokens present in document."""
    if not isinstance(query, str) or not isinstance(document, str):
        raise ValueError("query and document must be strings")
    query_tokens = set(_tokenize(query))
    if not query_tokens:
        return 0.0
    doc_tokens = set(_tokenize(document))
    return len(query_tokens & doc_tokens) / len(query_tokens)


def hybrid_similarity_score(
    query: str,
    document: str,
    query_vector: Sequence[float],
    document_vector: Sequence[float],
    *,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
) -> tuple[float, float, float]:
    """Blend clamped cosine similarity and lexical token overlap into [0.0, 1.0].

    Returns `(combined_score, vector_score, lexical_score)`.
    """
    if not (math.isfinite(vector_weight) and math.isfinite(lexical_weight)):
        raise ValueError("Similarity weights must be finite numbers")
    if vector_weight < 0 or lexical_weight < 0:
        raise ValueError("Similarity weights must be non-negative")
    scale = max(vector_weight, lexical_weight)
    if scale <= 0:
        raise ValueError("At least one similarity weight must be positive")

    # Pre-scale weights by their max so summing large finite values never overflows.
    scaled_vec_w = vector_weight / scale
    scaled_lex_w = lexical_weight / scale
    raw_cosine = cosine_similarity(query_vector, document_vector)
    vector_score = max(0.0, raw_cosine)
    lexical_score = lexical_overlap_score(query, document)
    combined = (scaled_vec_w * vector_score + scaled_lex_w * lexical_score) / (
        scaled_vec_w + scaled_lex_w
    )
    return max(0.0, min(1.0, combined)), vector_score, lexical_score


def _l2_normalize(vector: Sequence[float]) -> tuple[float, ...] | None:
    """Scale finite vector to unit L2 norm without overflowing `math.hypot`."""
    scale = max(abs(x) for x in vector)
    if scale == 0.0:
        return None
    scaled = [x / scale for x in vector]
    norm = math.hypot(*scaled)
    return tuple(x / norm for x in scaled)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


def _accumulate_feature(
    weights: list[float], feature: str, magnitude: float
) -> None:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest[:4], "little") % len(weights)
    sign = 1.0 if digest[4] & 1 else -1.0
    weights[bucket] += sign * magnitude
