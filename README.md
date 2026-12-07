# ai-engineering-capstones

My AI engineering capstones, built one at a time.

One rule for everything in this repo: if I can't
explain how something works in my own words, I haven't finished it. So everything
here gets built from scratch, the code is mine, and at the end of every capstone I
grill myself on the interview questions until I can answer them cold.

The plan, in order. Each one leans on the one before it. Folders are named
after the engineering problem, numbered in build order:

1. `01-small-gpt-shakespeare` — a small GPT on Shakespeare, val loss under 2.0,
   one attention head matched against PyTorch to 1e-5
2. `02-lora-finetune` — the same model, fine-tuned with LoRA
3. `03-serving-benchmark` — that model in 3 precisions, latency and cost measured
4. `04-support-desk-pipeline` — messy customer messages into clean JSON, local model
5. `05-model-eval-report` — an evaluation report on two local models
6. `06-hybrid-notes-search` — search over my own notes, words and meaning together
7. `07-bounded-db-agent` — a database agent with traces and hard limits
8. `08-agent-knowledge-base` — a knowledge base my coding agent keeps up to date
9. `09-fallback-model-service` — a model service with a fallback

## Where this ends up

When the nine are done, the work gets curated once into two flagship repos:

- `hybrid-search-evals` — capstone 6 with the evaluation harness from 5:
  retrieval benchmarks, golden sets, recall / latency / cost tables.
- `bounded-agent-service` — capstones 7 and 8 behind the production service
  from 9: traces, step and token budgets, fallbacks, benchmark tables.

This repo stays as the foundations archive. The flagships carry the production
standard (CI, evals, budgets, containers); the labs carry the internals
(training runs, ablations, the from-scratch work). Recruiters meet the
flagships first — the labs are what prove they're mine.

Status right now: capstone 1 built end to end (val loss 1.587 vs the 2.0
target, attention head matching PyTorch at 1.79e-07). The ownership pass —
rewriting each step by hand and passing the interview grill — is in progress.
Everything else not started. I'll keep this line honest.

## How this repo runs

Standards borrowed from how a good remote team actually works:

- Every deliverable ships with proof: tests that pass in CI, or numbers from
  real runs. No claim in a README without a measurement behind it.
- Failures get documented, not hidden. When a bug gets caught, the writeup
  goes in the README next to the fix.
- Lint and tests run in CI on every push. Green before moving on.
- Small commits, honest messages, status lines that say where things really are.
- Anything I can't explain cold doesn't count as done. The interview grill is
  the acceptance review.

Each folder has its own README saying what the brief asked, what I built, and what
I actually learned along the way. Those READMEs are the real content of this repo.
