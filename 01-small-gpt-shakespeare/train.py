"""
Steps 03 and 04. Train the GPT, then train it again without position
embeddings and compare the two validation losses.

Why AdamW and not plain SGD: AdamW keeps per-parameter learning rates, which
matters when some weights (rare character embeddings) get few updates and
others get thousands. The "W" is decoupled weight decay -- a small pull toward
zero that stops weights growing without bound.

Why split 90/10 and evaluate on held-out text: training loss only proves the
model memorised what it saw. Validation loss is the honest number -- the brief
wants it under 2.0 against the bigram's 2.5.

Why warmup then cosine decay: big steps early would wreck the random init;
small steps forever would never get there. 100 warmup steps, then decay.
"""

import argparse
import math
import time

import torch
from model import GPT
from tokenizer import CharTokenizer

DATA_PATH = "data/tinyshakespeare.txt"
BLOCK_SIZE = 256
BATCH_SIZE = 64
STEPS = 5000
EVAL_EVERY = 500
EVAL_ITERS = 50
device = "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(data):
    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([data[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data):
    model.eval()
    losses = torch.zeros(EVAL_ITERS)
    for i in range(EVAL_ITERS):
        x, y = get_batch(data)
        _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def lr_at(step: int) -> float:
    warmup, base, floor = 100, 1e-3, 1e-4
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / (STEPS - warmup)
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * t))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-pos", action="store_true",
                        help="step 04 ablation: leave out position embeddings")
    parser.add_argument("--out", default="outputs/gpt.pt")
    args = parser.parse_args()

    torch.manual_seed(1337)

    tok = CharTokenizer.from_file(DATA_PATH)
    with open(DATA_PATH, encoding="utf-8") as f:
        text = f.read()
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"vocab {tok.vocab_size} | train {len(train_data):,} | val {len(val_data):,} chars")
    print(f"device: {device} | pos embeddings: {not args.no_pos}")

    model = GPT(
        vocab_size=tok.vocab_size,
        block_size=BLOCK_SIZE,
        use_pos_emb=not args.no_pos,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)

    log = []
    t0 = time.time()
    for step in range(STEPS):
        lr = lr_at(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # keep one bad batch from nuking the weights
        optimizer.step()

        if step % EVAL_EVERY == 0 or step == STEPS - 1:
            tr = estimate_loss(model, train_data)
            va = estimate_loss(model, val_data)
            line = f"step {step:5d} | lr {lr:.2e} | train {tr:.4f} | val {va:.4f}"
            print(line)
            log.append(line)

    elapsed = time.time() - t0
    tr, va = estimate_loss(model, train_data), estimate_loss(model, val_data)
    tag = "no_pos_emb" if args.no_pos else "with_pos_emb"
    summary = f"{tag} | final train {tr:.4f} | final val {va:.4f} | {elapsed:.0f}s"
    print(summary)

    torch.save(
        {"model": model.state_dict(), "config": {
            "vocab_size": tok.vocab_size, "block_size": BLOCK_SIZE,
            "use_pos_emb": not args.no_pos}},
        args.out,
    )
    with open(f"outputs/train_log_{tag}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n" + summary + "\n")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
