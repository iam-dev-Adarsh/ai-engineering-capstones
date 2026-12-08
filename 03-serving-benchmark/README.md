# Local model serving benchmark

Compare Qwen2.5-0.5B-Instruct at F16, Q8_0, and Q4_K_M using local CPU inference:
WikiText-2 perplexity, prefill/decode speed, concurrent streaming latency, and
prompt-cache behavior. The F16 source model and dataset are downloaded from pinned
Hugging Face revisions; quantized models are created locally. No hosted inference
API is used.

## Measured results

The consolidated tables, run medians, and interpretation are in
[artifacts/results.md](./artifacts/results.md). Raw measurements are retained in
JSON files under `artifacts/`.

| Precision | GGUF size on disk | WikiText-2 perplexity | Prefill (tokens/s) | Decode (tokens/s) |
|---|---:|---:|---:|---:|
| F16 | 1,266,425,696 bytes | 15.8629 | 373.57 | 25.10 |
| Q8_0 | 675,710,816 bytes | 15.9511 | 291.80 | 43.35 |
| Q4_K_M | 491,400,032 bytes | 16.5561 | 263.39 | 55.42 |

At 8 concurrent requests, Q4_K_M reached 85.30 output tokens/s with 216.4 ms
median TTFT and 325.0 ms p99 TTFT. For the repeated 1,500-token system prompt,
cache-on median TTFT was 30.3 ms versus 5,784.8 ms with caching off. The hand
calculated KV requirement matched the server's 384 MiB allocation exactly.

Perplexity used all 4,358 rows of the pinned WikiText-2 raw test split. `llama-bench`
used 512 prompt tokens, 128 generated tokens, 8 CPU threads, and three repetitions.
The host was Windows x64 with an AMD Ryzen 7 4800H; inference used llama.cpp CPU
build `b13065` (`5bc3f57a4`).

## Environment and setup

Use Python 3.12 and PowerShell. From this directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

Download the official [llama.cpp `b13065` Windows CPU x64 release archive](https://github.com/ggml-org/llama.cpp/releases/tag/b13065)
and extract its contents to `.tools\llama.cpp-b13065\`. Download the pinned F16
file from [Qwen's GGUF repository](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67):

```powershell
.\.venv\Scripts\hf.exe download Qwen/Qwen2.5-0.5B-Instruct-GGUF `
  qwen2.5-0.5b-instruct-fp16.gguf `
  --revision 9217f5db79a29953eb74d5343926648285ec7e67 `
  --local-dir .\models
```

Create the two quantized files with the bundled `llama-quantize`:

```powershell
& .\.tools\llama.cpp-b13065\llama-quantize.exe `
  .\models\qwen2.5-0.5b-instruct-fp16.gguf `
  .\models\qwen2.5-0.5b-instruct-q8_0.gguf Q8_0
& .\.tools\llama.cpp-b13065\llama-quantize.exe `
  .\models\qwen2.5-0.5b-instruct-fp16.gguf `
  .\models\qwen2.5-0.5b-instruct-q4_k_m.gguf Q4_K_M
```

Model files, downloaded data, the llama.cpp archive, and extracted tools are local
and excluded from Git.

## Reproduce the measurements

Run these commands from this directory. The dataset script downloads the pinned
WikiText-2 raw test split and verifies its 4,358-row count.

```powershell
.\.venv\Scripts\python.exe .\prepare_wikitext.py
.\.venv\Scripts\python.exe .\run_perplexity.py
.\.venv\Scripts\python.exe .\run_speed_bench.py
```

`run_perplexity.py` evaluates all three GGUF files with context 512, CPU-only
inference, and 8 threads. `run_speed_bench.py` records the three raw samples for
each prefill and decode case in `artifacts/speed.json`.

For server benchmarks, start the chosen model in one PowerShell window:

```powershell
.\start_server.ps1 -Model q4_k_m -PromptCache on
```

The server binds only to `127.0.0.1:8080`, uses a local API key, 8 slots of 4,096
tokens each, 8 CPU threads, and F16 K/V cache. Leave it running while invoking the
benchmark from a second PowerShell window. Run each precision with the same 100
deterministic prompts at each concurrency level:

```powershell
.\.venv\Scripts\python.exe .\run_serving_benchmark.py load `
  --runs 3 --requests 100 --label q4_k_m
```

Stop the server with Ctrl+C, restart it with `-Model fp16` or `-Model q8_0`, and
repeat the load command using the matching `--label`. The JSON report stores every
request, each run's p50/p99, throughput, and medians across the three runs. If a
server interruption occurs, completed runs are saved incrementally.
TTFT p50 is the median; p99 uses the nearest-rank method. Reported values are the
medians of the three run-level metrics. Total throughput is generated completion
tokens divided by the wall time for all requests in that run.

For the prompt-cache comparison, run the same Q4_K_M server with caching enabled,
then disabled. Each trial discards one warm-up request and measures ten requests
with the same system prompt:

```powershell
.\start_server.ps1 -Model q4_k_m -PromptCache on
.\.venv\Scripts\python.exe .\run_serving_benchmark.py cache `
  --cache-mode on --runs 3 --cache-samples 10 --system-tokens 1500
```

Stop and restart the server using `-PromptCache off`, then repeat with
`--cache-mode off`. The runner builds the system-prompt content from the local
server tokenizer and verifies that it contains exactly 1,500 tokens before timing.
It measures TTFT from request start to the first non-empty streamed content chunk.
Completion-token usage from the server is used for total output throughput.
The cache comparison reports medians of three trials, with ten measured requests
per trial in each mode.

## KV-cache calculation

The GGUF metadata reports 24 layers, 2 KV heads, and 64 dimensions per K/V head.
With F16 K and V values:

```text
24 layers * 2 KV heads * 64 dimensions * 2 (K and V) * 2 bytes
= 12,288 bytes per token
12,288 * 4,096 tokens * 8 slots = 402,653,184 bytes = 384 MiB
```

Starting the server with `-ShowMemoryDetails` prints a 384 MiB CPU KV buffer:

```powershell
.\start_server.ps1 -Model q4_k_m -PromptCache on -ShowMemoryDetails
```

The recorded server allocation is 384 MiB (192 MiB each for K and V), matching
the calculation with 0% difference. See [artifacts/kv_cache.json](./artifacts/kv_cache.json).

## Outputs

- `artifacts/perplexity.json` and `perplexity-*.log` — quality scores and CLI logs
- `artifacts/speed.json` — raw `llama-bench` samples and summary throughput
- `artifacts/serving-load-<precision>.json` — request timings and load summaries
- `artifacts/prompt-cache-on.json` and `prompt-cache-off.json` — cache trials
- `artifacts/kv_cache.json` — hand calculation and server allocation
- `artifacts/results.md` — consolidated tables and interpretation

## Notes and limitations

- The three perplexity logs contain a nonfatal llama.cpp warning that token 128247
  (`</s>`) is not marked as a control token; this build overrides its type and all
  full-set runs completed. The warning is retained for transparency.
- The load benchmark uses one selected GGUF at a time; the consolidated report
  lists the per-precision results separately. The cache on/off comparison uses
  Q4_K_M.
- Results describe this CPU and llama.cpp build; they are not portable performance
  guarantees.

## Engineering challenges and fixes

- **Missing Windows build tools:** CMake and the MSVC compiler were unavailable,
  so the benchmark uses the official Windows CPU release rather than an unverified
  local build. Its archive checksum was verified before use.
- **Comparable measurements:** Precision, model revision, dataset revision, and
  benchmark settings were pinned; load and cache measurements use repeated runs
  and report medians. The 1,500-token cache prompt is token-counted and checked
  before timing.
- **Memory estimate validation:** The KV requirement was calculated from the
  model's layer and head configuration, then compared with llama-server's
  allocation. Both were 384 MiB, a 0% difference.
- **Tokenizer metadata warning:** llama.cpp reported that token 128247 (`</s>`)
  was not marked as a control token. The full runs completed with the runtime's
  override; the warning and logs are retained rather than treated as a clean
  resolution.

## AI assistance

AI tools assisted with implementation, debugging, local benchmark execution, and
report preparation. The project scope and acceptance criteria were user-defined.
