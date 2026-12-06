"""
Bigram baseline: predict the next character from the previous one only.

Why this model exists: it is the floor. Our GPT later must beat this val loss
or it is a failed GPT. It is also the training loop rehearsal -- batching,
cross-entropy on next-char prediction, and autoregressive sampling -- done on a
model small enough to understand completely.

Why nn.Embedding(V, V): a bigram model is just a 65x65 table of counts (or
log-counts). Row x is "what tends to follow character x". An Embedding lookup
E[x] gives us that row as logits. Training adjusts the table by gradient
descent instead of counting, but it learns exactly the same object.

Why cross-entropy: the model outputs a score per possible next char, softmax
turns scores into a probability distribution, cross-entropy measures how much
probability mass it put on the actual next char. Lower loss = the model was
less surprised by the data.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

from tokenizer import CharTokenizer

# ---- data ----
DATA_PATH = "data/tinyshakespeare.txt"
with open(DATA_PATH, encoding="utf-8") as f:
    text = f.read()

tok = CharTokenizer.from_text(text)
data = torch.tensor(tok.encode(text), dtype=torch.long)

n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"vocab size: {tok.vocab_size} | train chars: {len(train_data)} | val chars: {len(val_data)}")

# ---- batching ----
# Each training example is (context char, target next char). We pick
# batch_size random starting points and take a short window from each one.
# Windows (not single pairs) cost the same and keep the interface identical to
# what the GPT will use later.
block_size = 8
batch_size = 32
device = "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(split: str):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix]).to(device)
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix]).to(device)
    return x, y


# ---- model ----
class Bigram(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx: (B, T) of char ids. Each id looks up its row of next-char logits.
        logits = self.table(idx)  # (B, T, V)
        if targets is None:
            return logits, None
        # flatten so cross-entropy sees (B*T, V) vs (B*T,)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0):
        # Autoregressive: predict one char, append it, predict again.
        # Why sample instead of argmax: argmax on a bigram table collapses into
        # a short loop of the most common characters. Sampling is how we see
        # what the model actually believes about the distribution.
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :] / temperature  # last position only
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


# ---- training ----
model = Bigram(tok.vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)  # small model, big lr is fine

steps = 5000
for step in range(steps):
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step % 500 == 0:
        print(f"step {step:5d} | train loss {loss.item():.4f}")


@torch.no_grad()
def estimate_loss(split: str, iters: int = 200) -> float:
    model.eval()
    out = torch.zeros(iters)
    for i in range(iters):
        xb, yb = get_batch(split)
        _, loss = model(xb, yb)
        out[i] = loss.item()
    model.train()
    return out.mean().item()


train_loss = estimate_loss("train")
val_loss = estimate_loss("val")
print(f"\nfinal | train loss {train_loss:.4f} | val loss {val_loss:.4f}")

# ---- sample ----
start = torch.zeros((1, 1), dtype=torch.long, device=device)  # id 0 = '\n'
sample = model.generate(start, max_new_tokens=500)[0].tolist()
out_text = tok.decode(sample)
print("\n--- sample ---\n" + out_text)

# keep the evidence around for the README
with open("outputs/bigram_results.txt", "w", encoding="utf-8") as f:
    f.write(f"steps: {steps}\nblock_size: {block_size}\nbatch_size: {batch_size}\n")
    f.write(f"train loss: {train_loss:.4f}\nval loss: {val_loss:.4f}\n")
    f.write("\n--- sample ---\n" + out_text + "\n")
print("\nsaved outputs/bigram_results.txt")
