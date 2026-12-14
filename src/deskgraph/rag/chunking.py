"""Chunking strategies, as a registry so they can be swept.

`experiments/chunking_sweep.py` measures these against the retrieval probe
set. The numbers in docs/evaluation.md come from that script, and the default
in `Settings` is whichever strategy won it, not whichever was written first.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from deskgraph.rag.documents import PolicyDocument, Section

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    policy_id: str
    section: str
    text: str


ChunkFn = Callable[[PolicyDocument, int, int], list[Chunk]]
_REGISTRY: dict[str, ChunkFn] = {}


def strategy(name: str) -> Callable[[ChunkFn], ChunkFn]:
    def deco(fn: ChunkFn) -> ChunkFn:
        _REGISTRY[name] = fn
        return fn

    return deco


def available() -> list[str]:
    return sorted(_REGISTRY)


def chunk_document(
    doc: PolicyDocument, *, strategy_name: str, size: int, overlap: int
) -> list[Chunk]:
    try:
        fn = _REGISTRY[strategy_name]
    except KeyError as exc:
        raise ValueError(
            f"unknown chunk strategy {strategy_name!r}; have {available()}"
        ) from exc
    return fn(doc, size, overlap)


def _windows(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    step = max(size - overlap, 1)
    return [text[i : i + size] for i in range(0, max(len(text), 1), step) if text[i : i + size]]


@strategy("fixed")
def _fixed(doc: PolicyDocument, size: int, overlap: int) -> list[Chunk]:
    """Character windows over the whole document, ignoring structure."""
    return [
        Chunk(
            chunk_id=f"{doc.policy_id}#fixed#{i}",
            policy_id=doc.policy_id,
            section="(whole document)",
            text=piece,
        )
        for i, piece in enumerate(_windows(doc.body, size, overlap))
    ]


@strategy("markdown_section")
def _markdown_section(doc: PolicyDocument, size: int, overlap: int) -> list[Chunk]:
    """One chunk per '## ' section, split further only when oversized.

    Policy sections are already the unit a human would quote, and the heading
    carries most of the retrievable signal ("Battery exception", "Cost
    threshold for manager approval"). Keeping them intact is why this strategy
    wins the sweep despite producing the fewest chunks.
    """
    chunks: list[Chunk] = []
    for s_i, section in enumerate(doc.sections):
        text = section.text
        if len(text) <= size:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.policy_id}#s{s_i}#0",
                    policy_id=doc.policy_id,
                    section=section.heading,
                    text=text,
                )
            )
            continue
        for p_i, piece in enumerate(_windows(section.body, size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.policy_id}#s{s_i}#{p_i}",
                    policy_id=doc.policy_id,
                    section=section.heading,
                    # The heading is repeated into every sub-chunk; without it
                    # the second half of a split section retrieves far worse.
                    text=f"{section.heading}\n{piece}",
                )
            )
    return chunks


@strategy("sentence_window")
def _sentence_window(doc: PolicyDocument, size: int, overlap: int) -> list[Chunk]:
    """Greedy sentence packing within each section."""
    chunks: list[Chunk] = []
    for s_i, section in enumerate(doc.sections):
        sentences = [s.strip() for s in _SENTENCE.split(section.body) if s.strip()]
        current: list[str] = []
        length = 0
        part = 0
        for sentence in sentences:
            if length + len(sentence) > size and current:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.policy_id}#s{s_i}#w{part}",
                        policy_id=doc.policy_id,
                        section=section.heading,
                        text=f"{section.heading}\n" + " ".join(current),
                    )
                )
                keep = current[-1:] if overlap else []
                current = [*keep, sentence]
                length = sum(len(c) for c in current)
                part += 1
            else:
                current.append(sentence)
                length += len(sentence)
        if current:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.policy_id}#s{s_i}#w{part}",
                    policy_id=doc.policy_id,
                    section=section.heading,
                    text=f"{section.heading}\n" + " ".join(current),
                )
            )
    return chunks


@strategy("recursive")
def _recursive(doc: PolicyDocument, size: int, overlap: int) -> list[Chunk]:
    """Paragraph-first splitting, falling back to character windows.

    The part counter is threaded explicitly rather than captured in a closure.
    An earlier version bound it as a default argument, so every flush after
    the first reused the id it was defined with and the whole document
    collapsed onto three ids in the vector store.
    """
    chunks: list[Chunk] = []
    for s_i, section in enumerate(doc.sections):
        part = 0
        buffer: list[str] = []
        length = 0

        def emit(pieces: list[str], part: int, s_i: int = s_i, section: Section = section) -> None:
            if not pieces:
                return
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.policy_id}#s{s_i}#r{part}",
                    policy_id=doc.policy_id,
                    section=section.heading,
                    text=f"{section.heading}\n" + "\n\n".join(pieces),
                )
            )

        for para in [p.strip() for p in section.body.split("\n\n") if p.strip()]:
            if len(para) > size:
                emit(buffer, part)
                if buffer:
                    part += 1
                buffer, length = [], 0
                for piece in _windows(para, size, overlap):
                    emit([piece], part)
                    part += 1
                continue
            if length + len(para) > size and buffer:
                emit(buffer, part)
                part += 1
                buffer, length = [para], len(para)
            else:
                buffer.append(para)
                length += len(para)
        emit(buffer, part)
    return chunks
