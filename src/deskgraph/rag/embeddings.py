"""Embedding backends.

`experiments/embedding_comparison.py` measures the sentence-transformer models
against the retrieval probe set; the winner is the default in `Settings`. The
hashing embedder is not a model and is never used for a reported number: it
exists so that unit tests about chunking, filtering and citation shape can run
in milliseconds without downloading weights.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Deterministic bag-of-words hashing into a fixed space.

    Retrieval quality is poor by construction. That is acceptable, and the
    tests that use it assert on plumbing rather than on ranking.
    """

    def __init__(self, dim: int = 256) -> None:
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in text.lower().split():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest, "big") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class SentenceTransformerEmbedder:
    """A real sentence-transformers model, loaded once per process."""

    def __init__(self, model_name: str, *, normalize: bool = True) -> None:
        self.name = model_name
        self.normalize = normalize
        self._model = _load_model(model_name)
        getter = getattr(
            self._model, "get_embedding_dimension", None
        ) or self._model.get_sentence_embedding_dimension
        self.dim = int(getter())

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vecs = self._model.encode(
            list(texts), normalize_embeddings=self.normalize, show_progress_bar=False
        )
        return [list(map(float, v)) for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode(
            [text], normalize_embeddings=self.normalize, show_progress_bar=False
        )[0]
        return list(map(float, vec))


@lru_cache(maxsize=4)
def _load_model(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def get_embedder(name: str) -> Embedder:
    """Resolve a settings string to an embedder."""
    if name.startswith("hashing"):
        _, _, dim = name.partition("-")
        return HashingEmbedder(int(dim) if dim else 256)
    return SentenceTransformerEmbedder(name)
