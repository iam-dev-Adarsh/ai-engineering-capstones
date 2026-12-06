# 01 — A small GPT on Shakespeare

## What the brief asked

Build a small GPT that trains on Tiny Shakespeare (char-level), gets val loss
under 2.0, and prove I actually understand attention by implementing a head
myself and matching PyTorch's output to 1e-5. Five steps: data + baseline,
attention, the transformer block, training to target, then the writeup.

## Where I am

Step 1 of 5. Not done yet, and I'll update this as I go.

## What I built (so far)

- `tokenizer.py` — character tokenizer. 65-char vocab built from the text
  itself, `encode`/`decode` round-trip checked lossless.
- `bigram.py` — the baseline model. One 65x65 embedding table: look up the
  previous character, get logits for the next one. Trained 5000 steps with
  batches, cross-entropy, and autoregressive sampling — the exact same
  training loop the GPT will use later.
- `data/tinyshakespeare.txt` — Karpathy's Tiny Shakespeare, ~1.1M characters.
- `outputs/bigram_results.txt` — losses and a sample, for the record.

Numbers so far (real, measured):

| model | train loss | val loss |
|---|---|---|
| bigram baseline | 2.476 | 2.507 |

Target for the finished GPT: val loss < 2.0. Not there yet.

## What I learned

The bigram sample is the most useful thing I built this week. Every character
sits in a plausible neighborhood — spaces roughly where spaces go — and nothing
means anything. That's what one character of context buys you, and it made the
need for attention concrete instead of decorative.

The bigram is also the floor. Interviewers ask "what's your baseline?" before
they ask anything else, and now I have a real number to beat instead of a vibe.

Also learned: the training loop (random batches, cross-entropy on next-char
prediction, sample to check the model) is not GPT-specific. I rehearsed it on a
model small enough to hold in my head, so when I write the transformer it's
already muscle memory.

## How to run

```
python tokenizer.py   # sanity check the vocab
python bigram.py      # train the baseline, writes outputs/bigram_results.txt
```

Needs Python 3.12 + PyTorch. Runs fine on CPU, faster on GPU.
