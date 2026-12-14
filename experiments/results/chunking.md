# Chunking sweep

Embedding model held fixed at `sentence-transformers/all-MiniLM-L6-v2`. 25 probes, unfiltered search over the whole corpus.

| Strategy | Size | Overlap | Chunks | R@1 | R@3 | R@5 | MRR | Mean gold score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `markdown_section` | 400 | 60 | 36 | 0.880 | 0.960 | 1.000 | 0.923 | 0.649 |
| `recursive` | 400 | 60 | 36 | 0.880 | 0.960 | 1.000 | 0.923 | 0.649 |
| `markdown_section` | 700 | 100 | 31 | 0.840 | 0.960 | 1.000 | 0.903 | 0.646 |
| `markdown_section` | 1100 | 150 | 31 | 0.840 | 0.960 | 1.000 | 0.903 | 0.646 |
| `recursive` | 700 | 100 | 31 | 0.840 | 0.960 | 1.000 | 0.903 | 0.646 |
| `recursive` | 1100 | 150 | 31 | 0.840 | 0.960 | 1.000 | 0.903 | 0.646 |
| `sentence_window` | 700 | 100 | 31 | 0.840 | 0.960 | 1.000 | 0.903 | 0.646 |
| `sentence_window` | 1100 | 150 | 31 | 0.840 | 0.960 | 1.000 | 0.903 | 0.646 |
| `sentence_window` | 400 | 60 | 35 | 0.840 | 0.960 | 1.000 | 0.901 | 0.646 |
| `fixed` | 1100 | 150 | 13 | 0.840 | 0.920 | 1.000 | 0.900 | 0.549 |
| `fixed` | 700 | 100 | 20 | 0.760 | 0.960 | 1.000 | 0.863 | 0.559 |
| `fixed` | 400 | 60 | 33 | 0.720 | 0.920 | 1.000 | 0.811 | 0.590 |

**Winner:** `markdown_section` at size 400, overlap 60 (MRR 0.923, 36 chunks).
