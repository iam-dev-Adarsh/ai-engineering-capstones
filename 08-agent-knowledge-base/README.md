# Agent knowledge base

A versioned Markdown knowledge base about reliable, safe tool-using LLM agents.
It preserves source provenance, appends claims instead of replacing disputed
ones, checks links after edits, and evaluates cited answers from a read-only
agent.

## What's here

- `raw/` — immutable source captures: bibliographic metadata, license notes,
  source hashes, and paraphrased facts to verify. Full copyrighted articles are
  not copied into the repository.
- `wiki/` — source and concept pages, a browsable index, and an append-only
  ingestion log.
- `context.md` — compact rules for agent-written pages and answers.
- `.claude/skills/ingest-source/SKILL.md` — one-source-at-a-time ingestion
  procedure; `.claude/agents/wiki-reader.md` is read-only.
- `.claude/settings.json` — Claude Code `PostToolUse` hook that runs the local
  checker after edits and sends failures back to the agent.
- `scripts/` — standard-library link, provenance, and answer checks.

This capstone lives in the parent capstones Git repository. The ingestion
command commits only this project’s `wiki/` changes, leaving other capstones’
worktree changes untouched.

## Reproduce

Use Python 3.12 or later and Git. From the repository root:

```powershell
Set-Location .\08-agent-knowledge-base
python .\scripts\check_wiki.py --strict
python -m unittest discover -s tests -v
```

For Claude Code, open this folder as the project root so `.claude/settings.json`
and the local skill are loaded. The hook matches every `Edit` or `Write`; when
the checker fails, its diagnostics are returned to Claude after that edit.
Other coding agents can follow `AGENTS.md` and invoke the same scripts.

The source captures are fixed and hashed. Ingest a source by ID:

```powershell
python .\scripts\ingest_source.py --source-id react-paper --commit
```

Each successful run adds its source page, appends dated claims to the concept
pages, updates `wiki/index.md`, appends one line to `wiki/log.md`, checks the
vault, and creates a commit scoped to `wiki/`. Run once per source. The raw
capture hash prevents edits from being mistaken for a fresh ingestion.
To add a new capture later, place it in `raw/` and run
`python .\scripts\lock_raw_sources.py --write`; the lock script refuses to
change or remove any previously recorded raw source.

## Evaluation

`questions/agent_questions.json` contains 15 questions without gold labels;
`questions/questions.json` records expected pages and the three deliberately
uncovered questions. A read-only `wiki-reader` subagent reads the index first
and answers only from indexed wiki pages. `scripts/evaluate_answers.py` checks
that every citation exists and that all three uncovered questions explicitly
decline unsupported answers. Each citation is also reviewed against its page
in `questions/reviews_*.json`.

The before/after scorecard is written to `artifacts/results.md` and
`artifacts/results.json`. The benchmark requires 15 valid citation sets, at
least 10 of 12 answerable responses supported by their cited pages, all three
unanswerable questions correctly declined, and zero broken links, orphans, or
unindexed pages.

## Engineering challenges

- **A later source can contradict an earlier claim:** Each source claim is
  appended with its own source and publication date. Metric keys and scope make
  the two intentionally conflicting fixture values visible without selecting
  a winner.
- **Markdown links can silently rot:** A deterministic checker resolves local
  links, checks frontmatter, detects unindexed and orphan pages, and verifies
  raw-source hashes. The edit hook returns failures to the agent immediately.
- **A plausible answer may not have evidence:** The read-only agent is told to
  start at the index, cite only wiki pages, and decline uncovered questions.
  A script validates citation paths; a separate page-by-page review records
  whether the cited page actually supports each answer.
- **Repeated ingestion can overwrite knowledge:** Each source ID is ingested
  once, source pages are immutable after creation, and existing concept claims
  are append-only. Every run leaves a Git commit and audit-log entry.

## Attribution and AI assistance

Source captures link to their original publications and record available reuse
terms. They contain factual paraphrases and citation metadata, not copies of
full articles. This capstone's policy, skill, scripts, wiki pages, and
evaluation were prepared with AI assistance; source and evaluation scope are
documented in the files themselves.
