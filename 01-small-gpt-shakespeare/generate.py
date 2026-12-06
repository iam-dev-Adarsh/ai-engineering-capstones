"""
Step 05. Generation: turn logits into text on purpose, not by accident.

Why temperature: logits are unnormalised scores. Dividing by t before softmax
changes how bold the model is. t < 1 sharpens (the top token wins more), t > 1
flattens (weird tokens get a chance), t -> 0 becomes argmax. The model is the
same; only how much we trust its second-best guesses changes.

Why top-k: keep only the k highest-probability tokens and renormalise. The
long tail of nonsense tokens (the model will assign SOME probability to "zzq")
never gets sampled at all.

Why top-p (nucleus): a fixed k is wrong at both ends -- 20 candidates is too
many when the model is certain ("The capital of Australia is" -> "Can") and too
few when it is not (an open sentence). top-p keeps the smallest set of tokens
whose cumulative probability reaches p, so the cut adapts to how sure the
model is.

Why a fixed seed matters: sampling uses randomness on purpose, but the SAME
seed must give the same text. That reproducibility is what makes any result
checkable -- brief requirement, and every eval you ever run depends on it.
"""

import torch
import torch.nn.functional as F

from model import GPT
from tokenizer import CharTokenizer

DATA_PATH = "data/tinyshakespeare.txt"
SEED = 1337
N_CHARS = 500
device = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")  # cut everything below k-th

        if top_p is not None:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            cut = cum > top_p
            cut[..., 1:] = cut[..., :-1].clone()  # always keep the top token
            cut[..., 0] = False
            sorted_logits[cut] = -float("inf")
            logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx


def sample(model, tok, setting: dict) -> str:
    torch.manual_seed(SEED)  # same seed, same text -- every time
    start = torch.zeros((1, 1), dtype=torch.long, device=device)  # '\n'
    out = generate(model, start, N_CHARS, **setting)
    return tok.decode(out[0].tolist())


def main():
    tok = CharTokenizer.from_file(DATA_PATH)
    ckpt = torch.load("outputs/gpt.pt", map_location=device)
    cfg = ckpt["config"]
    model = GPT(vocab_size=cfg["vocab_size"], block_size=cfg["block_size"],
                use_pos_emb=cfg["use_pos_emb"]).to(device)
    model.load_state_dict(ckpt["model"])

    settings = [
        {"temperature": 0.8},
        {"temperature": 1.0, "top_k": 20},
        {"temperature": 0.9, "top_p": 0.9},
    ]
    texts = []
    report = []
    for s in settings:
        text = sample(model, tok, s)
        texts.append(text)
        report.append(f"=== settings: {s} ===\n{text}\n")

    # reproducibility check: first setting again, byte for byte
    again = sample(model, tok, settings[0])
    assert again == texts[0], "SAME SEED GAVE DIFFERENT TEXT -- broken"
    print("reproducibility check: same seed -> identical 500 chars. PASS")

    for chunk in report:
        print(chunk[:300] + " [...]")

    with open("outputs/samples.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report))
        f.write("=== reproducibility check: same seed twice -> identical output. PASS ===\n")
    print("saved outputs/samples.txt")


if __name__ == "__main__":
    main()
