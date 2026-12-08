# Hybrid search over project notes

Search the repository's project documentation with BM25, a local embedding
model, or reciprocal-rank fusion (RRF). The benchmark uses 20 questions with
one evidence-backed answer group each, then measures recall@5 before and after
a heading-aware reranking fix.

## Results

The benchmark indexed 10 project documents into 67 chunks and scored 20
evidence-backed questions. After accounting for equivalent summaries in
multiple project documents, the heading boost raised BM25 recall@5 from 90% to
95% and embedding recall from 95% to 100%; hybrid stayed at 100%. It recovered
q01 for BM25 and q04 for embeddings by promoting chunks whose headings matched
the query, improving both by 5 percentage points; q13 remained a keyword miss.
The [scorecard](./artifacts/results.md) lists the comparisons and remaining miss.

## Corpus and evaluation

The corpus is the ten Markdown documents listed in `sources.json`: the root
project README and selected project READMEs/results from Capstones 1–5. The
documents are read in place; no duplicate corpus copies are created. Each
heading section is split into chunks of at most 300 words, retaining the
repository-relative filename and full heading path as metadata.

`queries.json` contains 20 natural-language questions, expected answers, and
one gold answer group per question. Some answers appear in both a README summary
and a detailed results file; those equivalent chunks are explicitly listed as
accepted evidence. A reference is checked against its source file, heading,
and evidence phrase before evaluation, and the query counts as a hit if any
accepted chunk appears in the top five. If a source file changes enough to
invalidate an annotation, the run fails clearly rather than silently scoring
the wrong chunk.

The baseline comparison uses:

- **Keyword:** `rank_bm25` BM25Okapi over chunk bodies.
- **Embedding:** cosine similarity between L2-normalized embeddings from
  `sentence-transformers/all-MiniLM-L6-v2`.
- **Hybrid:** reciprocal-rank fusion of the complete keyword and embedding
  rankings, with the RRF constant set to 60.

Headings and filenames are preserved but excluded from baseline ranking text.
The single measured fix adds a 0.10 bonus to a normalized method score when a
meaningful query term overlaps a chunk's heading. This tests whether heading
metadata recovers chunks whose body uses different terminology.

## Run it

Use Python 3.12 and PowerShell. From the repository root:

```powershell
Set-Location .\06-hybrid-notes-search
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

Run the 20-question benchmark and focused tests:

```powershell
.\.venv\Scripts\python.exe .\run_benchmark.py
.\.venv\Scripts\python.exe -m pytest -q
```

The first benchmark run downloads the pinned embedding model revision from
Hugging Face into the normal local model cache. Embedding and retrieval then run
locally on CPU; notes and queries are not sent to an inference API.

To search your own Markdown notes instead of the curated project corpus:

```powershell
.\.venv\Scripts\python.exe .\search_notes.py `
  "How did I validate the serving cache size?" `
  --notes-dir "C:\path\to\my-notes"
```

The command defaults to hybrid search with the measured heading boost. Use
`--mode keyword` or `--mode embedding` to compare a component, and
`--no-heading-boost` to inspect the baseline ordering. Each result prints its
source file, heading path, and text.

## Outputs

- `artifacts/results.md` — the before/after recall@5 scorecard and interpretation
- `artifacts/results.json` — settings, source hashes, aggregate metrics, and misses
- `artifacts/query_results.json` — top-five chunk IDs and metadata per question
  and method, before and after the fix

These are aggregate retrieval results over public project documentation; no
personal notes or embeddings are committed.

## Engineering challenges and fixes

- **Sections can exceed the chunk target:** Markdown is split per heading, then
  long sections are split into bounded 300-word pieces. Every piece retains its
  filename and heading hierarchy so provenance is not lost.
- **Baseline rankings ignore useful title context:** Chunk headings are stored
  separately from body text, making the initial BM25 and embedding scores
  comparable without an implicit title advantage. Reviewing baseline misses
  showed that the heading boost recovered q01 for BM25 and q04 for embeddings.
  Both improved by 5 percentage points; q13 remained a keyword miss, and hybrid
  was already at 100%.
- **Gold labels can silently go stale:** Each question points to a source,
  heading, and exact evidence phrase. Equivalent copies of an answer are
  annotated explicitly, and the runner requires every reference to resolve
  before scoring; changed documentation cannot silently invalidate the scorecard.
- **Local model reproducibility:** The embedding model and Hugging Face revision
  are pinned, while source-document SHA-256 hashes and chunk settings are
  recorded in the results.

## Attribution and AI assistance

The embedding model is
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
licensed under Apache-2.0. Project-document excerpts are used only in the local
benchmark.

AI tools assisted with implementation, debugging, test and report preparation,
and local evaluation. The project scope and acceptance criteria were
user-defined.
