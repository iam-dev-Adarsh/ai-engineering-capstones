# Knowledge-base evaluation

## Scorecard

| Pass | Supported answerable | Valid citations | Correct uncovered-question refusals | Acceptance |
|---|---:|---:|---:|---|
| Before rule update | 12/12 | 13/13 | 3/3 | Pass |
| After rule update | 12/12 | 13/13 | 3/3 | Pass |

The acceptance rule is at least 10 of 12 answerable responses supported by their
cited page, every citation resolving to a real wiki page, and all three
uncovered questions explicitly declined. The evaluator found no invalid
citations in either pass.

## Source and vault checks

- 18 immutable source captures: 16 research/documentation sources and two
  clearly labeled synthetic conflict fixtures.
- Strict checker: 29 Markdown pages, all 28 non-index pages indexed (including
  the log and overview), 18/18 sources ingested, zero broken links, zero
  orphans, zero frontmatter errors, and zero raw-hash errors.
- The two fictional reports retain 72/100 (dated 2024-01-15) and 81/100
  (dated 2024-02-15) under the same metric key. Neither is represented as real
  evidence, and no winner is selected.

## Iteration and interpretation

The baseline had no answer misses, so there was no failure category to count or
truthfully label as the “most common cause.” After reviewing the risk of
overgeneralizing historical benchmark scores, the context and read-only agent
instructions were tightened: any benchmark figure must retain its version,
evaluated system, comparator, and task scope. The after pass stayed at 12/12
supported answers and 3/3 correct abstentions. This is a preventative
provenance improvement, not a measured accuracy gain.

## Evaluation limitation

The project includes a read-only
[`wiki-reader` subagent](../.claude/agents/wiki-reader.md) and instructions to
read the index first. This session's Explore-task launcher failed before
starting with `400: The requested model is not supported`. To avoid claiming a
subagent run that did not occur, the saved before/after answers were produced
directly from the indexed concept pages and reviewed against those pages. Run
the configured subagent in a supported Claude Code environment to repeat the
requested independent subagent pass.

Machine-readable counts are in [`results.json`](./results.json); per-question
answers, reviews, and evaluator output are saved beside this report.
