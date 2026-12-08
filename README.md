# ai-engineering-capstones

My AI engineering capstones, built one at a time.

These projects document applied AI engineering through implementation,
experimentation, and measured results. Each capstone includes its objective,
reproduction steps, and validation evidence. AI assistance is disclosed where
it was used.

The plan, in order. Each one leans on the one before it. Folders are named
after the engineering problem, numbered in build order:

1. `01-small-gpt-shakespeare` — a small GPT on Shakespeare, val loss under 2.0,
   one attention head matched against PyTorch to 1e-5
2. `02-lora-banking77` — Qwen2.5-0.5B LoRA classifier for 77 bank-message intents,
   compared with zero-shot and five-shot prompts
3. `03-serving-benchmark` — that model in 3 precisions, quality, latency, throughput,
   and cache behavior measured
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

This repo is the foundations archive. The future flagship repos will carry
production concerns such as CI, evaluation suites, budgets, and containers;
these capstones focus on the underlying experiments and engineering decisions.

## Project status

- **Capstone 1 — Small GPT:** validation loss 1.587 (target below 2.0); attention
  output matched PyTorch within 1.79e-07.
- **Capstone 2 — Banking77 LoRA:** 73% exact-match accuracy on 200 held-out
  messages, versus 37% for the five-shot prompt. The selected adapter package
  is 12.98 MiB and uses a mean 541.2 prompt tokens per request. Implementation
  used AI coding assistance; see the [project README and assistance details](./02-lora-banking77/README.md)
  and [measured results](./02-lora-banking77/artifacts/results.md).
- **Capstone 3 — Serving benchmark:** completed on CPU across F16, Q8_0, and
  Q4_K_M. At 8 concurrent requests, Q4_K_M reached 85.30 output tokens/s. A
  repeated 1,500-token prompt reduced median TTFT from 5,784.8 ms to 30.3 ms with
  caching enabled; the hand-calculated 384 MiB KV cache matched the server.
  See the [project README](./03-serving-benchmark/README.md) and
  [measured results](./03-serving-benchmark/artifacts/results.md).
- **Capstone 4 — Support desk pipeline:** Qwen2.5 3B reached 74% exact intent
  accuracy on 50 held-out messages with 100% Pydantic-schema parse rate. Three-shot
  examples scored 72% and 68% in the two orders; removing them saved 177 prompt
  tokens per request and improved mean accuracy by 4 percentage points. The local
  order tool returned the correct record for all 6 eligible questions. See the
  [project README](./04-support-desk-pipeline/README.md) and
  [measured results](./04-support-desk-pipeline/artifacts/results.md).
- **Capstone 5 — Model evaluation report:** `llama3.2:3b` scored 66% (132/200)
  and `qwen2.5:3b` scored 49% (98/200) on the same pinned GSM8K sample. The
  paired sign test supports llama3.2 under the pre-registered rule (p = 0.0003).
  See the [project README](./05-model-eval-report/README.md) and
  [measured results](./05-model-eval-report/artifacts/results.md).
- **Capstone 6 — Hybrid notes search:** heading-aware reranking raised BM25
  recall@5 from 90% to 95% and embedding recall from 95% to 100%; hybrid remained
  at 100%. Equivalent answer-bearing chunks are accepted where project docs
  repeat the same fact. See the [project README](./06-hybrid-notes-search/README.md) and
  [measured results](./06-hybrid-notes-search/artifacts/results.md).
- **Capstone 7 — Bounded database agent:** Qwen2.5 7B reached 65% exact-answer
  success after a prompt fix, up from 35% baseline across 100 runs per phase.
  pass^3 increased from 32.6% to 62.6%; no run exceeded 10 steps. The forced
  timeout retry inserted exactly one playlist. See the [project README](./07-bounded-db-agent/README.md)
  and [measured results](./07-bounded-db-agent/artifacts/results.md).
- **Capstone 8 — Agent knowledge base:** 18 source captures ingested with
  zero broken links or orphan pages. The citation evaluation supported 12/12
  answerable responses and correctly declined all 3 uncovered questions in
  both passes. The configured read-only subagent could not run in this
  environment, so answers were reviewed directly against wiki pages. See the
  [project README](./08-agent-knowledge-base/README.md) and
  [evaluation results](./08-agent-knowledge-base/artifacts/results.md).
- **Capstone 9 — Fallback model service:** 300/300 requests succeeded during
  the 60-second main-model outage; 16 used the fallback. Across 203 injection
  rows, the output filter blocked one canary response and none reached a user.
  See the
  [project README](./09-fallback-model-service/README.md) and
  [results status](./09-fallback-model-service/artifacts/results.md).

## How this repo runs

Standards borrowed from how a good remote team actually works:

- Every deliverable ships with proof: tests that pass in CI, or numbers from
  real runs. No claim in a README without a measurement behind it.
- Failures get documented, not hidden. When a bug gets caught, the writeup
  goes in the README next to the fix.
- Lint and tests run in CI on every push. Green before moving on.
- Small changes, clear commit messages, and status lines that reflect actual progress.
- A capstone is complete when its results are reproducible and its implementation
  can be explained.

Each project README documents its objective, implementation, validation, results,
and lessons learned.
