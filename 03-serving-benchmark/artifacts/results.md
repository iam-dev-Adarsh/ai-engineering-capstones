# Serving benchmark results

## Run configuration

- Host: Windows x64, AMD Ryzen 7 4800H, CPU backend, 8 threads
- Runtime: llama.cpp `b13065` (`5bc3f57a4`), local `llama-server`
- Model: `Qwen/Qwen2.5-0.5B-Instruct-GGUF`, revision
  `9217f5db79a29953eb74d5343926648285ec7e67`
- Dataset: `Salesforce/wikitext`, `wikitext-2-raw-v1` test split, revision
  `b08601e04326c79dfdd32d625aee71d232d685c3` (4,358 rows)
- Server: 8 slots, 4,096 tokens per slot, CPU-only, F16 K/V cache
- Load suite: same 100 deterministic prompts, max 48 generated tokens,
  temperature 0, prompt caching enabled, 3 runs per precision and concurrency
- Cache suite: Q4_K_M, exact 1,500-token system-prompt content, 3 runs and
  10 measured requests per run and cache mode; one warm-up request discarded

## Size, quality, and single-stream speed

| Precision | File size (bytes) | WikiText-2 perplexity | Prefill (tokens/s) | Decode (tokens/s) |
|---|---:|---:|---:|---:|
| F16 | 1,266,425,696 | 15.8629 | 373.57 | 25.10 |
| Q8_0 | 675,710,816 | 15.9511 | 291.80 | 43.35 |
| Q4_K_M | 491,400,032 | 16.5561 | 263.39 | 55.42 |

`llama-bench` used a 512-token prompt, 128 generated tokens, and three
repetitions per prefill/decode case. Perplexity used context 512 and 8 threads.
Lower perplexity is better.

## Concurrent serving

Each cell summarizes three 100-request runs on the named precision. P50 is the
median and p99 uses the nearest-rank method; the values shown are medians of the
three run-level metrics. Throughput is total completion tokens divided by the
run's wall time.

| Precision | Concurrent requests | TTFT p50 (ms) | TTFT p99 (ms) | Output throughput (tokens/s) |
|---|---:|---:|---:|---:|
| F16 | 1 | 54.9 | 93.5 | 22.32 |
| F16 | 2 | 126.1 | 168.7 | 36.62 |
| F16 | 4 | 191.2 | 266.6 | 50.80 |
| F16 | 8 | 272.2 | 463.0 | 61.48 |
| Q8_0 | 1 | 49.5 | 74.0 | 37.59 |
| Q8_0 | 2 | 83.8 | 120.0 | 57.78 |
| Q8_0 | 4 | 131.6 | 184.0 | 71.94 |
| Q8_0 | 8 | 218.9 | 315.8 | 82.01 |
| Q4_K_M | 1 | 54.4 | 103.8 | 43.76 |
| Q4_K_M | 2 | 80.3 | 115.5 | 66.21 |
| Q4_K_M | 4 | 135.1 | 250.0 | 73.92 |
| Q4_K_M | 8 | 216.4 | 325.0 | 85.30 |

The JSON files under `artifacts/serving-load-*.json` retain individual request
timings, run summaries, total latency percentiles, and throughput measurements.

## Prompt-cache comparison

Q4_K_M, same 1,500-token system-prompt content and user request in every measured
request. Values are medians across the three trials; each trial's p99 is based on
10 requests (nearest-rank p99 is the maximum for this sample size).

| Prompt cache | TTFT p50 (ms) | TTFT p99 (ms) | Total latency p50 (ms) | Total latency p99 (ms) |
|---|---:|---:|---:|---:|
| On | 30.3 | 66.9 | 585.0 | 684.6 |
| Off | 5,784.8 | 6,100.0 | 6,329.2 | 6,647.3 |

With this repeated prompt, caching reduced median TTFT by about 99.5% (roughly
191x). The result is specific to a repeated prefix and this server configuration.

## KV-cache calculation

GGUF metadata: 24 layers, 2 KV heads, 64 dimensions per K/V head, and 2 bytes per
F16 cache value:

```text
24 * 2 * 64 * 2 (K and V) * 2 bytes = 12,288 bytes per token
12,288 * 4,096 tokens per slot = 50,331,648 bytes = 48 MiB per slot
48 MiB * 8 slots = 384 MiB = 402,653,184 bytes
```

The server reported a 384 MiB KV buffer (192 MiB for K and 192 MiB for V), with
4,096 cells across 8 sequences. Difference from the hand calculation: 0%.
Details are in [kv_cache.json](./kv_cache.json).

## Takeaways and caveats

- F16 had the best perplexity. Q8_0 was 0.56% higher; Q4_K_M was 4.37% higher.
- Q4_K_M was the smallest file and had the fastest single-stream decode in this
  CPU benchmark. At concurrency 8 it reached 85.30 output tokens/s, with 216.4 ms
  median and 325.0 ms p99 TTFT.
- Increasing concurrency raised total throughput and TTFT. This trade-off is
  visible across all three precision formats.
- Every perplexity log contains a nonfatal llama.cpp warning for token 128247
  (`</s>`); the loader overrides its token type and each full-set run completed.
- These are measurements from one CPU machine and one llama.cpp build, not
  hardware-independent performance guarantees.

