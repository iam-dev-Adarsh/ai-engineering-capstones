---
name: ingest-source
description: Ingest one immutable source capture into the agent knowledge base, preserve claim provenance and disagreements, update backlinks, index and log, validate, and commit. Use when adding a source from raw/.
compatibility: Requires Python 3.12+, Git, and the repository's standard-library scripts.
---

# Ingest one source

Read `context.md` first. Work on exactly one `raw/<source-id>.json` per run.
Never edit the raw capture or ingest the same source ID twice.

1. Read the capture and verify its canonical URL, publication date, rights note,
   summary, claims, and concept slugs. If a source fact is ambiguous, preserve
   the qualifier rather than making it stronger.
2. Read `wiki/index.md` first, then read the linked concept pages you will touch.
   Keep each claim atomic and tied to the source date and conditions.
3. Use the ingestion script to create the source note, append its claims to
   concept evidence ledgers, add backlinks, update the index, append the audit
   log, and commit:

   ```powershell
   python scripts/ingest_source.py --source-id <source-id> --commit
   ```

4. Review the diff. Confirm that no existing claim was removed or rewritten,
   especially when a new claim has the same `metric_key` as an existing one.
   Both claims must remain visible with their source pages and dates.
5. If validation fails, do not commit. Fix the wiki, rerun
   `python scripts/check_wiki.py`, and commit only after it reports zero
   failures. Stage only `wiki/`; never stage the raw captures or other capstones.
6. Confirm the new source is indexed, its concept backlinks work, and the log
   contains exactly one entry for this source.
