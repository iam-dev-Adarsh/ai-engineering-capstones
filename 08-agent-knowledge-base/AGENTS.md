# Agent instructions

Read `context.md` before changing the wiki. Never edit files in `raw/`.

For source ingestion, follow `.claude/skills/ingest-source/SKILL.md`. Ingest one
source per run; preserve each source's dated claim and backlink. Do not resolve
conflicts by choosing the newest claim.

The Claude Code `PostToolUse` hook runs `scripts/check_wiki.py` after each file
edit. If it reports a failure, fix the wiki and rerun the checker. For other
agents, run `python scripts/check_wiki.py` after every edit yourself.

Answer evaluation must begin with `wiki/index.md`, use only indexed pages, cite
the pages that support each claim, and state that the knowledge base does not
cover an answer when no page supports it.
