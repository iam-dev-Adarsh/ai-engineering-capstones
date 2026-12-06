# 01 — A small GPT on Shakespeare

## What the brief asked

A character-level GPT written line by line in PyTorch, trained on Tiny
Shakespeare, with three proof points: validation loss under 2.0 (the bigram
sits near 2.5), a hand-written attention head matching PyTorch's
scaled_dot_product_attention to 1e-5, and a fixed seed giving the same 500
characters every time. Five steps: data + bigram baseline, attention head,
the block and the stack, a position-embeddings ablation, and a generation
loop with temperature / top-k / top-p.

## What's here

- `tokenizer.py` — character tokenizer, 65-char vocab, round-trip checked.
- `bigram.py` — the baseline: one 65x65 table of next-character logits.
- `attention_head.py` — one causal attention head (queries, keys, values,
  sqrt scaling, mask) checked against `torch.nn.functional.scaled_dot_product_attention`.
- `model.py` — the GPT: token + learned position embeddings, 4 blocks
  (layer norm, multi-head attention, MLP, residuals), 841,216 parameters.
- `train.py` — training loop, 90/10 split, AdamW, warmup + cosine decay.
  `--no-pos` trains the ablation variant with position embeddings removed.
- `generate.py` — sampling with temperature, top-k and top-p from a fixed seed.
- `data/tinyshakespeare.txt` — Karpathy's Tiny Shakespeare, ~1.1M characters.
- `outputs/` — checkpoints, training logs, generated samples. Real runs, not examples.

## Results

Measured on a RTX 3050 Ti, 5000 steps, batch 64, block size 256:

| model | train loss | val loss | time |
|---|---|---|---|
| bigram baseline | 2.476 | 2.507 | seconds |
| GPT, learned position embeddings | 1.373 | **1.587** | 7.5 min |
| GPT, position embeddings removed | 1.469 | 1.687 | 7.5 min |

Proof points:

- attention head vs PyTorch sdpa: max abs diff **1.79e-07** (bar was 1e-5)
- same seed twice: byte-identical 500 characters, PASS
- target val loss was < 2.0: hit 1.587

## The step 04 finding

Removing position embeddings cost only 0.10 nats, less than most people
expect. The reason is worth knowing: attention without position embeddings
is not completely position-blind, because the causal mask itself leaks order
— a token at position 7 can see exactly 7 tokens and nothing else, so the
mask's shape tells it where it stands. Position embeddings still help (the
numbers say so), but the mask is doing quiet positional work on its own.

## How to run

```
python attention_head.py                                  # the 1e-5 check
python train.py                                           # train (writes outputs/gpt.pt)
python train.py --no-pos --out outputs/gpt_nopos.pt       # step 04 ablation
python generate.py                                        # 3 sampling settings + seed check
python -m pytest 01-small-gpt-shakespeare -q              # the proof points as tests (CI runs these)
```

Python 3.12 + PyTorch with CUDA. CPU works but slowly.

## A bug worth documenting

The causal-mask test caught something the sdpa comparison could not. In
PyTorch, `masked_fill` with a mask of MORE dimensions than the tensor returns
the mask's shape: a (B,T,T) attention matrix filled through a (1,1,T,T) mask
became (1,1,T,T), silently reshaping what came after. The sdpa check still
passed because broadcasting happened to line the two up element for element.
The test comparing "change the last token, earlier outputs must not move"
caught it in one run. Fix: slice the mask down to (T,T) so the tensor can
never grow a dimension. The test stays in the suite as the guard.

## Study plan for this capstone

This code is the reference build for a from-scratch character-level GPT. I
own it by re-deriving it, not by reading it: each step gets rewritten by hand
from a blank file, run, and then grilled in my own words. When I can explain
a line cold, it's mine; until then it's just files. Rewrite and grill notes
go here as they happen.
