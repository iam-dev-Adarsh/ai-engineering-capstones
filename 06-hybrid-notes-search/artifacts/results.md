# Hybrid notes search scorecard

Corpus: 10 project documents, 64 chunks at about 300 words each.

Embedding model: `sentence-transformers/all-MiniLM-L6-v2` at pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Evaluation: 20 questions, one evidence-backed answer group per question, query-level recall@5.

## Recall@5 before and after heading boost

| Retrieval method | Before | After | Change |
|---|---:|---:|---:|
| Keyword | 90.0% | 95.0% | +5.0 pp |
| Embedding | 95.0% | 100.0% | +5.0 pp |
| Hybrid | 100.0% | 100.0% | +0.0 pp |

The heading boost recovered q01 for BM25 and q04 for embeddings, raising both by 5 percentage points; hybrid already retrieved an accepted answer chunk for all 20 questions, while q13 remained a keyword miss.

## Baseline misses reviewed

- **Keyword:** q01, q13
- **Embedding:** q04
- **Hybrid:** no misses

## Method and limitations

Keyword search uses BM25Okapi on chunk bodies; embedding search uses cosine similarity from normalized all-MiniLM-L6-v2 vectors; hybrid search fuses both complete rankings with reciprocal rank fusion (k=60). Headings are retained as metadata and excluded from the baseline text scores. The post-fix run adds 0.10 to the normalized score when a meaningful query term overlaps the heading.

This is a small, hand-authored benchmark over the repository's own documentation. A question counts as a hit when any annotated equivalent answer chunk appears in its top five. This query-level recall is not a general retrieval benchmark.
