# ai-engineering-capstones

My AI engineering capstones, built one at a time.

One rule for everything in this repo: if I can't
explain how something works in my own words, I haven't finished it. So everything
here gets built from scratch, the code is mine, and at the end of every capstone I
grill myself on the interview questions until I can answer them cold.

The plan, in order. Each one leans on the one before it:

1. A small GPT on Shakespeare — char-level transformer, val loss under 2.0,
   one attention head matched against PyTorch to 1e-5
2. The same model, fine-tuned with LoRA
3. A serving benchmark — that model in 3 precisions
4. A support desk pipeline — messy customer messages into clean JSON, local model
5. An evaluation report on two local models
6. Search over my own notes — words and meaning together
7. A database agent with traces and hard limits
8. A knowledge base my coding agent keeps up to date
9. A model service with a fallback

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
