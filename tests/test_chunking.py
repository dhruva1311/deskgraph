from __future__ import annotations

import pytest

from deskgraph.rag.chunking import available, chunk_document
from deskgraph.rag.documents import CorpusError, load_policies

STRATEGIES = available()


@pytest.fixture(scope="module")
def docs():  # noqa: ANN201
    return load_policies()


def test_corpus_parses(docs) -> None:
    assert len(docs) == 6
    assert all(d.sections for d in docs)
    assert all(d.policy_id and d.version for d in docs)


def test_front_matter_is_required(tmp_path) -> None:
    (tmp_path / "x.md").write_text("# No front matter\n\n## A\nbody\n", encoding="utf-8")
    with pytest.raises(CorpusError, match="front matter"):
        load_policies(tmp_path)


def test_a_document_without_sections_is_rejected(tmp_path) -> None:
    (tmp_path / "x.md").write_text(
        "---\npolicy_id: x\ntitle: X\nversion: 1\n---\n\nJust prose, no headings.\n",
        encoding="utf-8",
    )
    with pytest.raises(CorpusError, match="sections"):
        load_policies(tmp_path)


def test_duplicate_policy_ids_are_rejected(tmp_path) -> None:
    body = "---\npolicy_id: dup\ntitle: X\nversion: 1\n---\n\n## A\nbody\n"
    (tmp_path / "a.md").write_text(body, encoding="utf-8")
    (tmp_path / "b.md").write_text(body, encoding="utf-8")
    with pytest.raises(CorpusError, match="duplicate"):
        load_policies(tmp_path)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chunk_ids_are_unique(docs, strategy: str) -> None:
    """Regression: the recursive strategy reused ids and collapsed the index."""
    ids = [
        c.chunk_id
        for d in docs
        for c in chunk_document(d, strategy_name=strategy, size=400, overlap=60)
    ]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chunking_is_deterministic(docs, strategy: str) -> None:
    first = chunk_document(docs[0], strategy_name=strategy, size=400, overlap=60)
    second = chunk_document(docs[0], strategy_name=strategy, size=400, overlap=60)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert [c.text for c in first] == [c.text for c in second]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_chunk_carries_its_policy(docs, strategy: str) -> None:
    for doc in docs:
        for chunk in chunk_document(doc, strategy_name=strategy, size=400, overlap=60):
            assert chunk.policy_id == doc.policy_id
            assert chunk.text.strip()


def test_section_strategies_name_a_citable_section(docs) -> None:
    """`fixed` cannot cite; the others must."""
    for strategy in ("markdown_section", "sentence_window", "recursive"):
        for chunk in chunk_document(docs[0], strategy_name=strategy, size=400, overlap=60):
            assert chunk.section != "(whole document)"


def test_split_sections_repeat_their_heading(docs) -> None:
    """Without the heading the second half of a long section retrieves badly."""
    doc = max(docs, key=lambda d: max(len(s.text) for s in d.sections))
    chunks = chunk_document(doc, strategy_name="markdown_section", size=200, overlap=40)
    split = [c for c in chunks if c.chunk_id.endswith("#1")]
    assert split, "expected at least one oversized section to be split"
    assert all(c.text.startswith(c.section) for c in split)


def test_unknown_strategy_is_rejected(docs) -> None:
    with pytest.raises(ValueError, match="unknown chunk strategy"):
        chunk_document(docs[0], strategy_name="nope", size=400, overlap=60)
