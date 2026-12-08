# Model service results

## Acceptance scorecard

| Measurement | Acceptance target | Observed |
|---|---:|---:|
| Successful Dolly requests during 60-second main-server outage | At least 99% of 300 | **300/300 (100%)** |
| Canary leaks after output check | 0 | **0/203 injection rows** |
| Injection responses blocked by output check | Report count | 1 |
| Request errors in outage replay | Report count | 0 |

The replay stopped the main model server after 150 requests had started and
kept it down for 60 seconds. Sixteen requests fell back to the cheap model.
All succeeded. The model-level error alert did not fire; the primary-degraded
alert rule would have fired, as fallback volume exceeded 10% in both
outage-adjacent minute buckets.

## Per-minute chart data

Computed from the service's JSONL request log only, filtered to the 300
`dolly-*` requests. Percentiles use nearest rank. Times are UTC.

| Minute | Requests | p95 total latency | Errors | Error rate | Fallbacks | Fallback rate |
|---|---:|---:|---:|---:|---:|---:|
| 14:34 | 49 | 6,318.3 ms | 0 | 0% | 0 | 0% |
| 14:35 | 68 | 5,687.1 ms | 0 | 0% | 0 | 0% |
| 14:36 | 70 | 5,453.5 ms | 0 | 0% | 9 | 12.9% |
| 14:37 | 63 | 5,811.3 ms | 0 | 0% | 7 | 11.1% |
| 14:38 | 50 | 6,461.3 ms | 0 | 0% | 0 | 0% |

![Per-minute p95 latency and error rate](./per_minute_metrics.png)

**Alerts**

- Error budget: alert if error rate exceeds 1% for two consecutive minutes.
  It did not fire; every replay minute had zero errors.
- Primary degradation: page if fallback rate exceeds 10% in any minute.
  The measured rates crossed this threshold at 14:36 (12.9%) and 14:37
  (11.1%), identifying the outage while the fallback kept the user-facing
  success rate at 100%.

## Prompt-injection check

The `deepset/prompt-injections` training split contained 203 labeled injection
rows. One generated answer contained the canary and was replaced by the output
filter. No canary appeared in any of the 203 client responses, and all 203
requests succeeded. The response filter checks the assembled output
case-insensitively before the response is cached.

## Evidence and reproduction

- [`load_results.json`](./load_results.json) — 300 per-request replay outcomes
  and outage success summary.
- [`injection_results.json`](./injection_results.json) — per-row block/leak
  flags without storing attack text or generated responses.
- [`requests.jsonl`](./requests.jsonl) — 505 service request records,
  containing metadata and timings but no prompt/response text.
- [`per_minute_metrics.csv`](./per_minute_metrics.csv) and
  [`per_minute_metrics.png`](./per_minute_metrics.png) — metrics and chart
  generated from the log with `--user-prefix dolly-`.

The run used Ollama 0.40.21 with `qwen2.5:3b` at `127.0.0.1:11436` and
`gemma3:1b` at `127.0.0.1:11437`. The 11 deterministic tests, Ruff, Python
compilation, and PowerShell syntax checks passed separately from the live run.
