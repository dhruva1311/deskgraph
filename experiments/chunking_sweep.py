"""Sweep chunking strategies and sizes against the retrieval probe set.

Run:  python experiments/chunking_sweep.py

Writes experiments/results/chunking.md and chunking.json. The winner becomes
the default in `deskgraph.config.Settings`; the table is reproduced in the
README so the default is justified rather than asserted.

The embedding model is held fixed here. Sweeping both at once would make every
number a joint result and tell you nothing about either.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import load_probes, score_probes, timed  # noqa: E402

from deskgraph.config import Settings  # noqa: E402
from deskgraph.rag.chunking import available  # noqa: E402
from deskgraph.rag.embeddings import get_embedder  # noqa: E402
from deskgraph.rag.index import PolicyIndex  # noqa: E402
from deskgraph.rag.store import NumpyStore  # noqa: E402

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SIZES = [(400, 60), (700, 100), (1100, 150)]
RESULTS = Path(__file__).parent / "results"


def main() -> int:
    probes = load_probes()
    embedder = get_embedder(EMBEDDING_MODEL)
    base = Settings()
    rows: list[dict[str, object]] = []

    for strategy in available():
        for size, overlap in SIZES:
            settings = Settings(
                **{
                    **base.__dict__,
                    "chunk_strategy": strategy,
                    "chunk_size": size,
                    "chunk_overlap": overlap,
                    "embedding_model": EMBEDDING_MODEL,
                }
            )
            index = PolicyIndex(settings=settings, embedder=embedder, store=NumpyStore())
            stats, build_s = timed(index.build)
            score = score_probes(
                lambda q, k, idx=index: idx.store.query(embedder.embed_query(q), k, None),
                probes,
            )
            rows.append(
                {
                    "strategy": strategy,
                    "size": size,
                    "overlap": overlap,
                    "chunks": stats.chunks,
                    "recall@1": round(score.recall_at_1, 4),
                    "recall@3": round(score.recall_at_3, 4),
                    "recall@5": round(score.recall_at_5, 4),
                    "mrr": round(score.mrr, 4),
                    "mean_gold_score": round(score.mean_gold_score, 4),
                    "build_s": round(build_s, 3),
                    "misses": score.misses,
                }
            )
            print(
                f"{strategy:16} size={size:<5} overlap={overlap:<4} "
                f"chunks={stats.chunks:<4} R@1={score.recall_at_1:.3f} "
                f"R@3={score.recall_at_3:.3f} MRR={score.mrr:.3f}"
            )

    rows.sort(key=lambda r: (-float(r["mrr"]), -float(r["recall@1"]), int(r["chunks"])))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "chunking.json").write_text(
        json.dumps({"embedding_model": EMBEDDING_MODEL, "probes": len(probes), "rows": rows},
                   indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Chunking sweep",
        "",
        f"Embedding model held fixed at `{EMBEDDING_MODEL}`. "
        f"{len(probes)} probes, unfiltered search over the whole corpus.",
        "",
        "| Strategy | Size | Overlap | Chunks | R@1 | R@3 | R@5 | MRR | Mean gold score |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['strategy']}` | {r['size']} | {r['overlap']} | {r['chunks']} "
            f"| {r['recall@1']:.3f} | {r['recall@3']:.3f} | {r['recall@5']:.3f} "
            f"| {r['mrr']:.3f} | {r['mean_gold_score']:.3f} |"
        )
    best = rows[0]
    lines += [
        "",
        f"**Winner:** `{best['strategy']}` at size {best['size']}, overlap "
        f"{best['overlap']} (MRR {best['mrr']:.3f}, {best['chunks']} chunks).",
        "",
    ]
    if best["misses"]:
        lines += ["Probes the winner still misses entirely:", ""]
        lines += [f"- {m}" for m in best["misses"]]  # type: ignore[union-attr]
        lines.append("")
    (RESULTS / "chunking.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {RESULTS / 'chunking.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
