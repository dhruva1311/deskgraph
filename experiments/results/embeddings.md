# Embedding model comparison

Chunking held fixed at `markdown_section` size 400 overlap 60. 25 probes, unfiltered search over the whole corpus.

| Model | Dim | R@1 | R@3 | R@5 | MRR | Mean gold score | Build (s) | Query (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BAAI/bge-small-en-v1.5` | 384 | 0.880 | 1.000 | 1.000 | 0.933 | 0.789 | 5.19 | 89.0 |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 0.880 | 0.960 | 1.000 | 0.923 | 0.649 | 4.9 | 104.81 |
| `sentence-transformers/all-mpnet-base-v2` | 768 | 0.840 | 1.000 | 1.000 | 0.920 | 0.669 | 14.23 | 172.75 |
| `sentence-transformers/paraphrase-MiniLM-L3-v2` | 384 | 0.720 | 0.960 | 0.960 | 0.833 | 0.600 | 4.5 | 190.26 |

**Winner:** `BAAI/bge-small-en-v1.5` (MRR 0.933, 384 dimensions, 89.0 ms per query).
