"""
Character tokenizer for Tiny Shakespeare.

Why char-level and not BPE: the vocab is tiny (~65), so nothing can be
out-of-vocabulary, and the model has to learn spelling from scratch instead of
hiding behind a pretrained tokenizer. The interface below (build vocab ->
encode -> decode) is the same shape a BPE tokenizer would have, so swapping
one in later is a drop-in change.

Why encode/decode must round-trip exactly: training batches are built by
slicing encoded ids. If decode(encode(x)) != x, the eval loss is measuring
garbage.
"""

from pathlib import Path


class CharTokenizer:
    def __init__(self, chars: list[str]):
        # sorted() so the vocab order is deterministic across runs -- ids are
        # arbitrary but they must not drift, or checkpoints become garbage.
        self.chars = sorted(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(list(set(text)))

    @classmethod
    def from_file(cls, path: str | Path) -> "CharTokenizer":
        text = Path(path).read_text(encoding="utf-8")
        return cls.from_text(text)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


if __name__ == "__main__":
    tok = CharTokenizer.from_file("data/tinyshakespeare.txt")
    print(f"vocab size: {tok.vocab_size}")
    print(f"vocab: {''.join(tok.chars)!r}")

    # sanity check: round-trip must be lossless
    sample = "ROMEO:\nO, she doth teach the torches to burn bright!\n"
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample, "round-trip failed"
    print(f"round-trip ok, first 20 ids: {ids[:20]}")
