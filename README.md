# AI Engineering Capstones

Nine end-to-end AI systems, built end to end and verified in public code with pytest + CI. Each capstone is a small project folder with its own README, code, and captured results.

## What this proves

- **Shipped model services.** A FastAPI model gateway over two Ollama backends with complexity-based routing, token-bucket rate limiting, SHA-256 prompt cache, canary output filter, and JSONL alerting.
  - Run: `09-fallback-model-service/README.md`
  - Headline result: 300/300 successful Dolly completions across a 60-second primary outage, with 16 fallbacks and 0 errors.

- **Fine-tuning and quantized serving.** LoRA fine-tuning (PEFT / TRL) plus quantized llama.cpp serving (GGUF, F16, Q8_0, Q4_K_M).
  - Run: `02-lora-banking77/README.md` and `03-serving-benchmark/README.md`
  - Headline results: Banking77 intent classification 73.0% exact match after LoRA (vs 37.0% 5-shot and 19.0% bare prompt); Q4_K_M served WikiText-2 at 85.30 tokens/sec across 8 concurrent requests, with prefix caching cutting 1500-token median TTFT from 5,784.8 ms to 30.3 ms.

- **RAG and retrieval.** Hybrid BM25 + dense search with Reciprocal Rank Fusion, plus a bounded SQLite tool-using agent.
  - Run: `06-hybrid-notes-search/README.md` and `07-bounded-db-agent/README.md`
  - Headline results: RRF hybrid retrieval over 67 chunks reached 100.0% recall@5; heading boost lifted BM25 recall@5 further; the bounded agent lifted exact-answer success from 35.0% to 65.0%.

- **Structured extraction and evaluation.** Pydantic-structured pipelines with statistical evaluation, not just final numbers.
  - Run: `04-support-desk-pipeline/README.md` and `05-model-eval-report/README.md`
  - Headline results: enforced Pydantic schemas raised 27-intent support routing parse rate from 92.0% to 100.0%; GSM8K eval compared llama3.2:3b (66.0%) vs qwen2.5:3b (49.0%) with 10,000 bootstrap CIs, paired sign test (p = 0.0003), and Cohen's kappa = 1.000.

- **Training from scratch.** A decoder-only transformer trained from math and code, plus 17 ML/RL algorithms implemented from first principles in another repo.
  - Run: `01-small-gpt-shakespeare/README.md` and its linked repo `The-first-prinicple`

- **Knowledge base for agents.** A small, CI-validated agent wiki with cited sources and abstentions.
  - Run: `08-agent-knowledge-base/README.md`

## What you will find here

- Python-first. Most systems are FastAPI + pytest + CI.
- Honest results. Each capstone states what it achieved, what it did not, and how it was measured.
- Public and reproducible. Results live in the repo, not only in my head.

## How I use this portfolio

These are individual projects, not a single product. Treat each numbered folder as its own system. Start with the README inside the folder, then read the code if you want detail.

## License

MIT. See `LICENSE` in this repo.
