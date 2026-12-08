# Knowledge base context

## Scope and trust

- Topic: reliable, safe tool-using LLM agents.
- `raw/` contains immutable, dated citation captures. Never edit or move them.
- Raw captures contain source metadata and paraphrased factual claims, not
  redistributable copies of full articles.
- A source URL is evidence only for the facts actually recorded from that
  source; distinguish source findings, recommendations, and our own inference.

## Page rules

- One idea per concept page; one publication per source page.
- Every `wiki/**/*.md` page starts with YAML frontmatter containing `type`,
  `created`, and `updated`. Dates use ISO `YYYY-MM-DD`.
- Link the first mention of any concept or source that has a wiki page.
- Every source page links to each concept it informs; each concept claim links
  back to its source page.
- Keep claims concise and atomic. Include the source's date, scope, and any
  conditions needed to interpret a number.
- Never replace a claim another source disputes. Append both claims with their
  source links and dates, give the shared metric a stable key, and describe the
  disagreement without selecting a winner unless evidence resolves it.
- Do not infer consensus from recency. Mark unresolved claims as disputed.
- Update `wiki/index.md` for every content page and append exactly one dated
  entry to `wiki/log.md` per source ingestion.
- Every wiki page, including the index and log, must have an inbound link from
  a non-index page. The overview links back to both structural pages.

## Agent answers

- Read `wiki/index.md` first, then follow its links. Do not search raw sources
  or use outside knowledge to answer the evaluation questions.
- Cite wiki paths for factual answers. Each citation must support the specific
  claim, not merely mention the topic.
- For benchmark metrics, name the benchmark/version, evaluated system,
  comparator, and task context; never present a paper-specific figure as a
  current or universal result.
- If an indexed page does not support an answer, say: “The knowledge base does
  not cover this.” Do not guess or fill gaps from memory.
- When sources conflict, report each sourced value and its date; do not collapse
  them into one answer.

## Ingest and validate

- Ingest one raw source at a time with the ingest-source skill and script.
- Check the source URL and recorded publication date before writing claims.
- Preserve existing concept-page evidence; append new claims instead of
  rewriting old claims or conclusions.
- Run `python scripts/check_wiki.py` after edits. Before declaring ingestion
  complete, run `python scripts/check_wiki.py --strict`.
- A valid finished vault has zero broken links, orphan pages, unindexed pages,
  malformed frontmatter, or changed raw-source hashes.
- Commit each successful source ingestion separately, staging only `wiki/`.
