"""
Step 03. The GPT itself: token + position embeddings, four transformer
blocks, a final layer norm, and a head that turns vectors into next-token
logits.

Why a block is norm -> attention -> norm -> MLP, each with a residual:
  - attention mixes information BETWEEN positions,
  - the MLP then reworks each position's vector on its own (4x wider inside),
  - the residual connections (x = x + f(x)) give gradients a wide highway to
    the start of the network, which is what makes deep stacks trainable at all,
  - LayerNorm keeps each token's vector at a sane scale so the next layer's
    dot products do not blow up. It normalises per token across features.

Why position embeddings at all: attention has no idea what order tokens came
in -- the score between "dog bites man" and "man bites dog" is identical
without extra info. We add a learned vector per position so order enters the
model. Step 04 removes these again to measure exactly what they are worth.

Shapes to keep in your head:
    (B, T) ids -> (B, T, n_embd) vectors -> blocks -> (B, T, vocab) logits
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Several heads in parallel, each free to look at different things.
    One head might track the previous line break, another the subject of the
    sentence. Concatenating their outputs and mixing with a projection lets
    the block use all of those views at once."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_size = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)  # all heads at once
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = dropout
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)  # each (B,T,C)
        # fold the head count into the batch: (B,T,C) -> (B,nh,T,hs)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)

        att = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)  # (B,nh,T,T)
        att = att.masked_fill(self.mask[0, 0, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = F.dropout(att, p=self.dropout, training=self.training)
        y = att @ v  # (B,nh,T,hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # stitch heads back
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # talk between positions
        x = x + self.mlp(self.ln2(x))   # think on each position
        return x


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embd: int = 128,
        n_head: int = 4,
        n_layer: int = 4,
        dropout: float = 0.1,
        use_pos_emb: bool = True,  # step 04 turns this off for the ablation
    ):
        super().__init__()
        self.block_size = block_size
        self.use_pos_emb = use_pos_emb
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert self.block_size >= T
        x = self.tok_emb(idx)  # (B,T,C)
        if self.use_pos_emb:
            pos = torch.arange(T, device=idx.device)
            x = x + self.pos_emb(pos)  # broadcast over batch
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)  # (B,T,vocab)

        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


if __name__ == "__main__":
    torch.manual_seed(1337)
    model = GPT(vocab_size=65, block_size=256)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,} (~{n_params/1e6:.2f}M)")

    # shape smoke test: 3 sequences of 8 tokens in, next-token loss out
    x = torch.randint(0, 65, (3, 8))
    y = torch.randint(0, 65, (3, 8))
    _, loss = model(x, y)
    print(f"shape check ok, loss on random targets: {loss.item():.3f} "
          f"(ln(65)={math.log(65):.3f}, so this is the untrained starting point)")
