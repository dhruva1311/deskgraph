"""Shared measurement code for the retrieval experiments."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from deskgraph.rag.index import MIN_CITATION_SCORE
from deskgraph.rag.store import Hit

PROBE_PATH = Path(__file__).with_name("probes.yaml")


@dataclass(frozen=True)
class Probe:
    query: str
    policy: str
    section_contains: str


def load_probes() -> list[Probe]:
    with PROBE_PATH.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return [Probe(**row) for row in raw["probes"]]


def is_gold(hit: Hit, probe: Probe) -> bool:
    """Did this hit actually carry the governing clause?

    Matched against the chunk's section metadata *or* its text. The text
    fallback exists so the `fixed` strategy can be scored at all: it splits on
    character offsets and records no section, so a metadata-only test would
    report 0.000 for it and read as a catastrophic result rather than a
    missing field.

    Scoring it fairly is what makes the real finding visible. `fixed`
    retrieves the right passage about as often as the others and still cannot
    be used, because a citation needs a section to name and it has none. That
    is an argument about citability, not about recall, and it is worth being
    able to state separately.
    """
    if str(hit.metadata.get("policy_id")) != probe.policy:
        return False
    needle = probe.section_contains.lower()
    section = str(hit.metadata.get("section", "")).lower()
    return needle in section or needle in hit.text.lower()


@dataclass
class RetrievalScore:
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    mean_gold_score: float
    misses: list[str]


def score_probes(search, probes: list[Probe], k: int = 5) -> RetrievalScore:
    """`search` takes a query and k, and returns ranked hits."""
    hits_at = {1: 0, 3: 0, 5: 0}
    reciprocal: list[float] = []
    gold_scores: list[float] = []
    misses: list[str] = []

    for probe in probes:
        ranked = search(probe.query, k)
        rank = next(
            (i + 1 for i, hit in enumerate(ranked) if is_gold(hit, probe)),
            None,
        )
        if rank is None:
            reciprocal.append(0.0)
            misses.append(probe.query)
            continue
        gold_scores.append(float(ranked[rank - 1].score))
        reciprocal.append(1.0 / rank)
        for cutoff in hits_at:
            if rank <= cutoff:
                hits_at[cutoff] += 1

    n = len(probes) or 1
    return RetrievalScore(
        recall_at_1=hits_at[1] / n,
        recall_at_3=hits_at[3] / n,
        recall_at_5=hits_at[5] / n,
        mrr=statistics.fmean(reciprocal) if reciprocal else 0.0,
        mean_gold_score=statistics.fmean(gold_scores) if gold_scores else 0.0,
        misses=misses,
    )


def timed(fn):  # noqa: ANN001, ANN201
    started = time.perf_counter()
    value = fn()
    return value, (time.perf_counter() - started)


MIN_SCORE = MIN_CITATION_SCORE
