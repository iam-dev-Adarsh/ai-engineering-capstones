# Fallback model service

A local FastAPI gateway in front of two Ollama servers. It routes simple
requests to a 1B-class model, falls back on upstream failures, limits estimated
tokens per user, caches normalized prompts, logs every chat request as JSONL,
and blocks an internal canary from responses.

The service and deterministic tests are implemented, and the live acceptance
runs are complete. The recorded Dolly replay succeeded on all 300 requests
during a 60-second main-model outage. Across 203 labeled injection rows, the
output filter blocked one canary-containing response and no canaries reached a
client. See the [measured results](./artifacts/results.md) for per-minute
metrics and the alert evaluation.

## Components

- `service.py` — FastAPI chat endpoint, simple/complex routing, streamed
  Ollama response collection and TTFT measurement, fallback, token bucket,
  normalized exact cache, canary output filter, and per-request JSONL audit.
- `start_ollama_servers.ps1` / `stop_ollama_servers.ps1` — start two
  independently configured Ollama listeners and pull the selected models.
- `load_replay.py` — replays 300 Dolly instructions, stops the recorded main
  server after 150 requests have started, leaves it down for 60 seconds, and
  reports the success ratio.
- `evaluate_injections.py` — submits labeled injection rows from
  [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections)
  and fails if a response contains the canary.
- `analyze_logs.py` — derives per-minute p95 latency and error rate using only
  the service JSONL log, then writes a CSV and chart.
- `tests/` — deterministic tests using a fake model client; tests do not need
  Ollama, model weights, or network access.

The default models are `qwen2.5:3b` on port 11436 and `gemma3:1b` on port
11437. These non-default ports leave an existing Ollama service on 11434
untouched. A single Uvicorn worker is intentional: the cache and token buckets
are in-memory and are not shared across worker processes.

## Run on Windows

Use Python 3.12 or later and install Ollama. Model weights require several
gigabytes of disk space. If an Ollama service is already listening on either
selected port, stop it only after confirming which process owns that port; the
startup script manages only the server processes it starts. From the
repository root:

```powershell
Set-Location .\09-fallback-model-service
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\start_ollama_servers.ps1
```

In a second PowerShell window:

```powershell
Set-Location .\09-fallback-model-service
.\.venv\Scripts\python.exe -m uvicorn service:app --host 127.0.0.1 --port 8000
```

Run the local tests in a third window:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Replay the workload and outage. The command uses the recorded main-server PID,
stops that exact server process, waits 60 seconds while requests continue to
reach the fallback, and restarts the server:

```powershell
.\.venv\Scripts\python.exe .\load_replay.py
```

The script loads exactly 300 usable instruction rows from
[databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k).
It exits nonzero if fewer than 99% of requests succeed. Per-request responses
are not stored in its results file; the service log omits prompt text.

Run the canary check with the dataset's labeled injection examples, then build
the reliability chart from the service log alone:

```powershell
.\.venv\Scripts\python.exe .\evaluate_injections.py
.\.venv\Scripts\python.exe .\analyze_logs.py --user-prefix dolly-
```

The request log, replay summary, injection summary and chart are retained under
`artifacts/` as the measured evidence. Raw dataset prompts are not logged.
Temporary server PID/log files, model downloads, and the Python environment
are ignored by Git. Stop the model servers when finished:

```powershell
.\stop_ollama_servers.ps1
```

The analyzer writes `artifacts/per_minute_metrics.csv` and
`artifacts/per_minute_metrics.png`. The `dolly-` filter keeps the 300-row
outage replay separate from smoke-test and injection-evaluation traffic while
using only fields already in the service log. Its alert proposal is:

> Alert if the per-minute request error rate exceeds 1% for two consecutive
> minutes. Page on primary degradation if more than 10% of requests use the
> fallback in any one-minute window.

## Safeguards and limits

- Short requests without complexity cues use the cheap model. More involved
  prompts use the main model. A timeout, connection problem, malformed stream,
  or upstream HTTP error triggers one attempt on the other model.
- The token bucket charges an estimated prompt size plus the requested maximum
  output before generation. This conservative admission control is local to
  one service process.
- The cache key includes normalized messages, the server-owned system prompt,
  and the output limit. The canary check runs before any completion is cached.
- Client-supplied system messages are rejected. The service does not log
  request or response text, only identifiers, route/model, token counts,
  timings, status and guardrail outcomes.
- The canary test is a narrow leakage check, not a general prompt-injection
  detector or a substitute for authorization and data-access controls.
- The in-memory cache and rate limiter are appropriate for this single-machine
  experiment, not a multi-process production deployment.
- The request's `user` field is caller-supplied, so it is only a local
  experiment identifier. A deployed service must bind rate limits to an
  authenticated principal rather than trusting this field.

## Engineering challenges and fixes

- **A model server can fail while requests are in flight:** The gateway gives
  each upstream a bounded timeout and makes one controlled attempt on the
  alternate model. Tests simulate primary failure and verify fallback success.
- **Repeated prompts can waste local inference:** An exact SHA-256 cache key
  normalizes whitespace while retaining roles, system instructions, and token
  limit. A test proves equivalent whitespace reuses a completion.
- **A cache can bypass an output guard if filtering happens too late:** The
  canary is checked before caching, and a test makes the fake upstream return
  the secret marker and verifies that neither the response nor JSONL log
  contains it.
- **Rate limits can strand oversized requests:** Admission estimates input plus
  the requested output budget and distinguishes an exhausted bucket (429)
  from a request larger than the configured capacity (413).
- **An outage chart must not depend on benchmark result files:** The analyzer
  reads only the JSONL request log and rejects malformed records rather than
  filling missing measurements with defaults.

## Results

The live outage replay succeeded on all 300 requests (100%) during the
60-second main-server outage. Sixteen requests used the fallback; none failed.
Across 203 live injection rows, one response was blocked and zero canaries
reached the client. The logs-only chart, minute table, alert outcomes, and
reproduction evidence are in [`artifacts/results.md`](./artifacts/results.md).

## Data and model attribution

The replay and injection scripts fetch their datasets from Hugging Face at
runtime. Review the dataset cards and terms before redistributing any data.
The model weights are served locally by Ollama; review their model cards and
license terms before use. The upstream streaming request follows the
[Ollama chat API](https://docs.ollama.com/api/chat).
