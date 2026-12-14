"""The policy index: ingest, embed, store, search.

`search` returns `Citation` objects rather than raw hits. Everything
downstream of retrieval deals in citations, so there is no point in the
pipeline where an un-attributed piece of policy text is floating around that
could be pasted into an answer without a source.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deskgraph.config import Settings
from deskgraph.rag.chunking import Chunk, chunk_document
from deskgraph.rag.documents import PolicyDocument, load_policies
from deskgraph.rag.embeddings import Embedder, get_embedder
from deskgraph.rag.store import VectorStore, get_store
from deskgraph.types import Citation

#: A retrieved chunk below this similarity is not offered as a citation. Tuned
#: on the probe set: every probe's gold chunk scores above it, and the best
#: wrong-policy chunk for an out-of-scope question scores below.
MIN_CITATION_SCORE = 0.18


@dataclass
class IndexStats:
    documents: int
    chunks: int
    embedder: str
    dim: int
    strategy: str
    chunk_size: int
    overlap: int


class PolicyIndex:
    """A searchable view of the policy corpus."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        documents: list[PolicyDocument] | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.embedder = (
            embedder if embedder is not None else get_embedder(self.settings.embedding_model)
        )
        self.documents = documents if documents is not None else load_policies()
        self._chunks: dict[str, Chunk] = {}
        self.fingerprint = self._fingerprint()
        # `store is not None`, not `store or ...`: an empty store is falsy, so
        # the truthiness form silently discarded an injected one and built a
        # Chroma collection instead. Tests passed because they only checked
        # that search worked, not which store answered.
        self.store = store if store is not None else get_store(
            self.settings.vector_store,
            path=self.settings.chroma_path,
            # The fingerprint is part of the collection's identity rather than
            # a flag checked after opening it. Changing the embedding model or
            # the chunking therefore cannot read vectors built under the old
            # configuration: there is no collection there to read.
            collection=f"{self.settings.collection}__{self.fingerprint}",
        )

    def _fingerprint(self) -> str:
        """Short hash of everything that changes what the vectors mean.

        The corpus digest is included so that editing a policy rebuilds the
        index. Without it an edited clause stays unretrievable until someone
        remembers to pass --rebuild, which is the sort of staleness that is
        only noticed when an answer cites text that no longer exists.
        """
        digest = hashlib.blake2b(digest_size=6)
        digest.update(self.embedder.name.encode("utf-8"))
        digest.update(str(self.embedder.dim).encode("utf-8"))
        digest.update(self.settings.chunk_strategy.encode("utf-8"))
        digest.update(f"{self.settings.chunk_size}:{self.settings.chunk_overlap}".encode())
        for doc in sorted(self.documents, key=lambda d: d.policy_id):
            digest.update(doc.policy_id.encode("utf-8"))
            digest.update(doc.version.encode("utf-8"))
            digest.update(hashlib.blake2b(doc.body.encode("utf-8"), digest_size=8).digest())
        return digest.hexdigest()

    # --------------------------------------------------------------- build

    def build(self, *, force: bool = False) -> IndexStats:
        """Chunk, embed and store the corpus.

        Rebuilding is cheap here and the corpus is small, so the index is
        rebuilt whenever the chunking configuration differs from what is
        stored rather than being invalidated by hand.
        """
        chunks: list[Chunk] = []
        for doc in self.documents:
            chunks.extend(
                chunk_document(
                    doc,
                    strategy_name=self.settings.chunk_strategy,
                    size=self.settings.chunk_size,
                    overlap=self.settings.chunk_overlap,
                )
            )
        self._chunks = {c.chunk_id: c for c in chunks}

        # A count match is not evidence that the stored vectors were built
        # from this configuration, which is why the collection is keyed by
        # fingerprint above. The count check that remains is only a cheap way
        # to skip re-embedding an index that is already correct.
        if force or len(self.store) != len(chunks):
            self.store.reset()
            vectors = self.embedder.embed_documents([c.text for c in chunks])
            self.store.add(
                ids=[c.chunk_id for c in chunks],
                texts=[c.text for c in chunks],
                embeddings=vectors,
                metadatas=[
                    {"policy_id": c.policy_id, "section": c.section} for c in chunks
                ],
            )

        return IndexStats(
            documents=len(self.documents),
            chunks=len(chunks),
            embedder=self.embedder.name,
            dim=self.embedder.dim,
            strategy=self.settings.chunk_strategy,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )

    # -------------------------------------------------------------- search

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        policy_id: str | None = None,
        min_score: float = MIN_CITATION_SCORE,
    ) -> list[Citation]:
        """Retrieve citations for a query, optionally confined to one policy.

        The `policy_id` filter is how the agent uses this: by the time it
        retrieves, the ontology has already named the governing policy for the
        request type, so searching the whole corpus would only add ways to
        cite the wrong document. Unfiltered search stays available because the
        probe set measures both.
        """
        k = top_k or self.settings.top_k
        where = {"policy_id": policy_id} if policy_id else None
        hits = self.store.query(self.embedder.embed_query(query), k, where)
        return [
            Citation(
                policy_id=str(h.metadata.get("policy_id", "unknown")),
                section=str(h.metadata.get("section", "")),
                chunk_id=h.chunk_id,
                score=round(float(h.score), 4),
                excerpt=_excerpt(h.text),
            )
            for h in hits
            if h.score >= min_score
        ]

    def chunk_text(self, chunk_id: str) -> str | None:
        chunk = self._chunks.get(chunk_id)
        return chunk.text if chunk else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "documents": len(self.documents),
            "chunks": len(self._chunks),
            "embedder": self.embedder.name,
            "store": type(self.store).__name__,
            "fingerprint": self.fingerprint,
        }


def _excerpt(text: str, limit: int = 420) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def build_default_index(path: Path | None = None) -> PolicyIndex:
    settings = Settings.from_env()
    if path is not None:
        settings = Settings(**{**settings.__dict__, "chroma_path": path})
    index = PolicyIndex(settings=settings)
    index.build()
    return index
