"""Compare embedding models on the retrieval probe set.

Run:  python experiments/embedding_comparison.py

Writes experiments/results/embeddings.md and embeddings.json.

Chunking is held fixed at the winner of the chunking sweep. The models differ
by an order of magnitude in size, so index build time and query latency are
reported next to accuracy: on a corpus this small the largest model is
affordable, and the table is there to show whether it is worth it rather than
to assume it is.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _common import load_probes, score_probes, timed  # noqa: E402

from deskgraph.config import Settings  # noqa: E402
from deskgraph.rag.embeddings import get_embedder  # noqa: E402
from deskgraph.rag.index import PolicyIndex  # noqa: E402
from deskgraph.rag.store import NumpyStore  # noqa: E402

MODELS = [
    "sentence-transformers/paraphrase-MiniLM-L3-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-mpnet-base-v2",
]
CHUNK_STRATEGY = "markdown_section"
CHUNK_SIZE, CHUNK_OVERLAP = 400, 60
RESULTS = Path(__file__).parent / "results"


def main() -> int:
    probes = load_probes()
    base = Settings()
    rows: list[dict[str, object]] = []

    for model_name in MODELS:
        try:
            embedder, load_s = timed(lambda name=model_name: get_embedder(name))
        except Exception as exc:  # noqa: BLE001 - a missing model should not end the sweep
            print(f"{model_name:48} SKIPPED ({type(exc).__name__}: {exc})")
            continue

        settings = Settings(
            **{
                **base.__dict__,
                "embedding_model": model_name,
                "chunk_strategy": CHUNK_STRATEGY,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
            }
        )
        index = PolicyIndex(settings=settings, embedder=embedder, store=NumpyStore())
        stats, build_s = timed(index.build)

        latencies: list[float] = []

        def search(  # noqa: ANN202
            query: str, k: int, emb=embedder, idx=index, lat=latencies
        ):
            started = time.perf_counter()
            vec = emb.embed_query(query)
            lat.append((time.perf_counter() - started) * 1000)
            return idx.store.query(vec, k, None)

        score = score_probes(search, probes)
        rows.append(
            {
                "model": model_name,
                "dim": embedder.dim,
                "chunks": stats.chunks,
                "recall@1": round(score.recall_at_1, 4),
                "recall@3": round(score.recall_at_3, 4),
                "recall@5": round(score.recall_at_5, 4),
                "mrr": round(score.mrr, 4),
                "mean_gold_score": round(score.mean_gold_score, 4),
                "load_s": round(load_s, 2),
                "build_s": round(build_s, 2),
                "query_ms_mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
                "misses": score.misses,
            }
        )
        print(
            f"{model_name:48} dim={embedder.dim:<5} R@1={score.recall_at_1:.3f} "
            f"R@3={score.recall_at_3:.3f} MRR={score.mrr:.3f} "
            f"query={statistics.fmean(latencies):.1f}ms"
        )

    if not rows:
        print("no models could be loaded", file=sys.stderr)
        return 1

    rows.sort(key=lambda r: (-float(r["mrr"]), -float(r["recall@1"])))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "embeddings.json").write_text(
        json.dumps(
            {
                "chunk_strategy": CHUNK_STRATEGY,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "probes": len(probes),
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Embedding model comparison",
        "",
        f"Chunking held fixed at `{CHUNK_STRATEGY}` size {CHUNK_SIZE} overlap "
        f"{CHUNK_OVERLAP}. {len(probes)} probes, unfiltered search over the whole corpus.",
        "",
        "| Model | Dim | R@1 | R@3 | R@5 | MRR | Mean gold score | Build (s) | Query (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['model']}` | {r['dim']} | {r['recall@1']:.3f} | {r['recall@3']:.3f} "
            f"| {r['recall@5']:.3f} | {r['mrr']:.3f} | {r['mean_gold_score']:.3f} "
            f"| {r['build_s']} | {r['query_ms_mean']} |"
        )
    best = rows[0]
    lines += [
        "",
        f"**Winner:** `{best['model']}` (MRR {best['mrr']:.3f}, "
        f"{best['dim']} dimensions, {best['query_ms_mean']} ms per query).",
        "",
    ]
    if best["misses"]:
        lines += ["Probes the winner still misses entirely:", ""]
        lines += [f"- {m}" for m in best["misses"]]  # type: ignore[union-attr]
        lines.append("")
    (RESULTS / "embeddings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {RESULTS / 'embeddings.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
