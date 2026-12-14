"""Vector stores.

Chroma is the deployed store. The numpy store is an exact brute-force index
over the same interface; with a corpus of a few hundred chunks it is faster
than Chroma's client setup, which matters when the chunking sweep rebuilds the
index a few dozen times. Both are tested against the same assertions.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float


@runtime_checkable
class VectorStore(Protocol):
    def add(
        self,
        ids: Sequence[str],
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Sequence[dict[str, Any]],
    ) -> None: ...

    def query(
        self, embedding: Sequence[float], top_k: int, where: dict[str, Any] | None = None
    ) -> list[Hit]: ...

    def reset(self) -> None: ...

    def __len__(self) -> int: ...


@dataclass
class NumpyStore:
    """Exact cosine search over an in-memory matrix."""

    _ids: list[str] = field(default_factory=list)
    _texts: list[str] = field(default_factory=list)
    _vecs: list[list[float]] = field(default_factory=list)
    _meta: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        ids: Sequence[str],
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Sequence[dict[str, Any]],
    ) -> None:
        self._ids.extend(ids)
        self._texts.extend(texts)
        self._vecs.extend([list(map(float, e)) for e in embeddings])
        self._meta.extend([dict(m) for m in metadatas])

    def query(
        self, embedding: Sequence[float], top_k: int, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        q = list(map(float, embedding))
        qn = math.sqrt(sum(v * v for v in q)) or 1.0
        scored: list[Hit] = []
        for i, vec in enumerate(self._vecs):
            if where and any(self._meta[i].get(k) != v for k, v in where.items()):
                continue
            dot = sum(a * b for a, b in zip(q, vec, strict=False))
            vn = math.sqrt(sum(v * v for v in vec)) or 1.0
            scored.append(
                Hit(
                    chunk_id=self._ids[i],
                    text=self._texts[i],
                    metadata=dict(self._meta[i]),
                    score=dot / (qn * vn),
                )
            )
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def reset(self) -> None:
        self._ids.clear()
        self._texts.clear()
        self._vecs.clear()
        self._meta.clear()

    def __len__(self) -> int:
        return len(self._ids)


class ChromaStore:
    """A persistent Chroma collection."""

    def __init__(self, path: Path, collection: str) -> None:
        import chromadb

        self.path = path
        self.collection_name = collection
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        self._collection = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def add(
        self,
        ids: Sequence[str],
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Sequence[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        self._collection.upsert(
            ids=list(ids),
            documents=list(texts),
            # Chroma's annotations want numpy arrays; plain float lists are
            # accepted at runtime and are what the Embedder protocol returns.
            embeddings=cast(Any, [list(map(float, e)) for e in embeddings]),
            metadatas=cast(Any, [dict(m) for m in metadatas]),
        )

    def query(
        self, embedding: Sequence[float], top_k: int, where: dict[str, Any] | None = None
    ) -> list[Hit]:
        result = self._collection.query(
            query_embeddings=cast(Any, [list(map(float, embedding))]),
            n_results=top_k,
            where=cast(Any, where or None),
        )
        hits: list[Hit] = []
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists, strict=False):
            hits.append(
                Hit(
                    chunk_id=str(cid),
                    text=str(doc),
                    metadata=dict(meta or {}),
                    # Chroma returns cosine distance; the rest of the codebase
                    # talks in similarity, and a citation score that falls as
                    # relevance rises would be a trap for anyone reading a report.
                    score=1.0 - float(dist),
                )
            )
        return hits

    def reset(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def destroy(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)

    def __len__(self) -> int:
        return int(self._collection.count())


def get_store(kind: str, *, path: Path, collection: str) -> VectorStore:
    if kind == "numpy":
        return NumpyStore()
    if kind == "chroma":
        return ChromaStore(path=path, collection=collection)
    raise ValueError(f"unknown vector store {kind!r}")
