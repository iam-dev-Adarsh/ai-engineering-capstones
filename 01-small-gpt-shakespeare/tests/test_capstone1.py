"""
The proof points for this project, as tests anyone can run:

    python -m pytest 01-small-gpt-shakespeare -q

All CPU, all in seconds. No checkpoints or API keys needed.
"""

from pathlib import Path

import torch
from attention_head import CausalSelfAttentionHead, check_against_pytorch
from generate import generate
from model import GPT
from tokenizer import CharTokenizer


def test_attention_head_matches_pytorch():
    # the brief's main correctness claim: our head == torch's sdpa, to 1e-5
    max_diff = check_against_pytorch()
    assert max_diff < 1e-5


def test_tokenizer_round_trip():
    data = Path(__file__).parent.parent / "data" / "tinyshakespeare.txt"
    tok = CharTokenizer.from_file(data)
    assert tok.vocab_size == 65
    sample = "ROMEO:\nO, she doth teach the torches to burn bright!\n"
    assert tok.decode(tok.encode(sample)) == sample


def test_model_shapes_and_sane_start():
    torch.manual_seed(1337)
    model = GPT(vocab_size=65, block_size=32, n_embd=16, n_head=2, n_layer=1)
    x = torch.randint(0, 65, (3, 8))
    logits, loss = model(x, torch.randint(0, 65, (3, 8)))
    assert logits.shape == (3, 8, 65)
    # untrained model on random targets should hover near ln(65) ~ 4.17.
    # wide band on purpose: this catches broken wiring, not precision.
    assert 3.5 < loss.item() < 5.5


def test_causal_mask_blocks_the_future():
    torch.manual_seed(1337)
    head = CausalSelfAttentionHead(n_embd=16, head_size=8, block_size=16)
    x = torch.randn(1, 4, 16)
    y1 = head(x)
    x2 = x.clone()
    x2[0, 3] = torch.randn(16)  # change the LAST token only
    y2 = head(x2)
    # every earlier position must be untouched: they cannot see position 3
    assert torch.allclose(y1[0, :3], y2[0, :3], atol=1e-6)


def test_same_seed_same_text():
    torch.manual_seed(1337)
    model = GPT(vocab_size=65, block_size=32, n_embd=16, n_head=2, n_layer=1)
    start = torch.zeros((1, 1), dtype=torch.long)

    torch.manual_seed(42)
    a = generate(model, start, 20, temperature=0.8, top_k=10, top_p=0.9)
    torch.manual_seed(42)
    b = generate(model, start, 20, temperature=0.8, top_k=10, top_p=0.9)
    assert torch.equal(a, b)
