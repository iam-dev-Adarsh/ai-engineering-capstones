"""
Step 02. One causal attention head, written by hand, checked against PyTorch.

Why attention exists at all: the bigram model could see exactly one character
back. Attention lets every position look at every earlier position at once, and
learn HOW FAR BACK to look instead of us deciding.

The "soft lookup" idea, concretely: every token emits three vectors.
  query  = "what am I looking for?"
  key    = "what do I contain?"
  value  = "what do I hand over if you look at me?"
Score two tokens by dotting one's query with the other's key. High dot product
= "relevant to me". Softmax turns scores into weights that sum to 1, and each
token comes away with a weighted mix of earlier values.

Why scale by sqrt(head_size): dot products of random vectors grow with vector
length, so raw scores get big, softmax saturates to one-hot, and gradients die.
Dividing by sqrt(d_k) keeps scores in a range where softmax stays soft and
learnable. This is the one-line fix from "Attention Is All You Need".

Why the mask: training predicts every next token at once. Without a mask,
position 5 could just copy position 6's value and "predict" it perfectly --
the model would learn to cheat, and at generation time there is no future to
copy. So the upper triangle of the score matrix is set to -inf before softmax:
those weights become exactly 0.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttentionHead(nn.Module):
    """One head. Just three linear maps and the lookup above."""

    def __init__(self, n_embd: int, head_size: int, block_size: int):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # the mask never learns anything, it is a fixed rule, so it is a buffer
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # every query scores every key: (B,T,hs) @ (B,hs,T) -> (B,T,T)
        att = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        # slice the mask down to (T,T) -- a (1,1,T,T) mask would broadcast
        # this 3-dim tensor up to 4 dims and scramble the shape
        att = att.masked_fill(self.mask[0, 0, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)  # rows sum to 1: how much each position
        #                             takes from each earlier position
        return att @ v  # (B,T,T) @ (B,T,hs) -> (B,T,hs): the mixed values


def check_against_pytorch() -> float:
    """
    Same weights, same input, two code paths:
    our head vs torch.nn.functional.scaled_dot_product_attention.
    If they disagree beyond 1e-5, one of us misunderstands attention.
    """
    torch.manual_seed(1337)
    B, T, C, HS = 2, 16, 32, 8
    x = torch.randn(B, T, C)

    head = CausalSelfAttentionHead(C, HS, T)
    ours = head(x)

    with torch.no_grad():
        q, k, v = head.query(x), head.key(x), head.value(x)
        # sdpa wants (B, heads, T, hs); one head means a dummy middle dim
        q, k, v = (t.unsqueeze(1) for t in (q, k, v))
        theirs = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        theirs = theirs.squeeze(1)

    max_diff = (ours - theirs).abs().max().item()
    print(f"max abs diff vs torch sdpa: {max_diff:.2e}")
    assert max_diff < 1e-5, f"FAILED: {max_diff} >= 1e-5"
    print("PASS: my head matches PyTorch to 1e-5")
    return max_diff


if __name__ == "__main__":
    check_against_pytorch()
