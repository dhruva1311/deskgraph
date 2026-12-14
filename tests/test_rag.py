from __future__ import annotations

from deskgraph.config import Settings
from deskgraph.rag.embeddings import HashingEmbedder
from deskgraph.rag.index import PolicyIndex
from deskgraph.rag.store import NumpyStore


def _index(**overrides) -> PolicyIndex:  # noqa: ANN003
    settings = Settings(**{**Settings().__dict__, **overrides})
    index = PolicyIndex(settings=settings, embedder=HashingEmbedder(), store=NumpyStore())
    index.build()
    return index


def test_an_injected_store_is_used(fast_index: PolicyIndex) -> None:
    """Regression: an empty store is falsy and `store or ...` discarded it."""
    assert isinstance(fast_index.store, NumpyStore)
    assert len(fast_index.store) > 0


def test_build_reports_what_it_built(fast_index: PolicyIndex) -> None:
    stats = fast_index.build()
    assert stats.documents == 6
    assert stats.chunks == len(fast_index.store)


def test_fingerprint_changes_with_the_embedding_configuration() -> None:
    a = _index(chunk_strategy="markdown_section", chunk_size=400)
    b = _index(chunk_strategy="markdown_section", chunk_size=1100)
    c = _index(chunk_strategy="fixed", chunk_size=400)
    assert a.fingerprint != b.fingerprint
    assert a.fingerprint != c.fingerprint


def test_fingerprint_is_stable_for_the_same_configuration() -> None:
    assert _index(chunk_size=400).fingerprint == _index(chunk_size=400).fingerprint


def test_search_returns_citations_not_raw_text(fast_index: PolicyIndex) -> None:
    hits = fast_index.search("battery replacement threshold", top_k=3)
    assert hits
    for citation in hits:
        assert citation.policy_id
        assert citation.chunk_id
        assert citation.excerpt
        assert 0.0 <= citation.score <= 1.0


def test_policy_filter_confines_results(fast_index: PolicyIndex) -> None:
    hits = fast_index.search(
        "approval threshold", top_k=5, policy_id="software-licensing-policy"
    )
    assert hits
    assert {h.policy_id for h in hits} == {"software-licensing-policy"}


def test_score_floor_drops_weak_matches(fast_index: PolicyIndex) -> None:
    assert fast_index.search("xylophone marsupial", top_k=5, min_score=0.99) == []


def test_excerpts_are_bounded(fast_index: PolicyIndex) -> None:
    for citation in fast_index.search("policy", top_k=5, min_score=0.0):
        assert len(citation.excerpt) <= 421
