# Local support desk pipeline

Classify customer-support messages into 27 intents, return validated JSON, and
look up synthetic order data with one read-only local tool. The experiment
compares three JSON prompting modes, three-shot examples in both orders, and a
small prompt ablation on the same held-out messages.

## Dataset and split

The project downloads the CSV from the pinned
[Bitext Hugging Face dataset revision](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/tree/430d1a89bd93bd1fa23c16f29dd53e73f0087443).
It verifies the source SHA-256 before use. The deterministic, seed-417 split
contains 100 examples: 50 for demonstrations and 50 held out for every
evaluation. All 27 intents occur in both subsets. The 100 samples are stratified
at three or four per intent, so per-intent scores are descriptive rather than
statistically conclusive.

`{{Order Number}}` placeholders in sampled messages are replaced with fabricated
IDs. The order lookup data is also synthetic; it does not contact a shop or
contain real customer records. Dataset rows, split files, and per-message
predictions are excluded from Git.

## Setup

Use Python 3.12 and PowerShell from this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\prepare_ollama.ps1
```

`prepare_ollama.ps1` downloads the official Windows x64 Ollama v0.40.21 archive,
checks its SHA-256, and extracts it under `.tools\ollama\`. This is a portable,
project-local runtime; no system-wide installation is required. The model
(`qwen2.5:3b`, about 1.9 GB) is pulled separately and is stored under the ignored
`.tools\models\` directory:

```powershell
# Terminal 1: start the local service
$env:OLLAMA_MODELS = Join-Path (Get-Location) '.tools\models'
& .\.tools\ollama\ollama.exe serve

# Terminal 2: download the pinned model tag
$env:OLLAMA_MODELS = Join-Path (Get-Location) '.tools\models'
& .\.tools\ollama\ollama.exe pull qwen2.5:3b
```

The benchmark sends requests only to `127.0.0.1:11434`; it does not use a hosted
inference API. Qwen2.5 3B is distributed under the Qwen Research License, so
review the [model license](https://ollama.com/library/qwen2.5:3b) before using it
outside this local experiment.

## Run and validate

From a third PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe .\prepare_data.py
.\.venv\Scripts\python.exe .\run_benchmark.py --model qwen2.5:3b
.\.venv\Scripts\python.exe -m pytest .\tests -q
```

The runner evaluates each test message with:

1. A prompt asking for JSON in words.
2. Ollama JSON mode (`format="json"`).
3. The Pydantic JSON schema passed as `format`.
4. The schema prompt with three messages from the tuning split and concise
   schema-conforming example replies.
5. The same three examples in reverse order.
6. The schema prompt without its optional tone guidance.

Every response is parsed and validated by Pydantic. Invalid output counts as an
incorrect intent in the 50-message accuracy denominator. The `get_order` tool is
available only in the tool evaluation, and only when a valid synthetic
`ORD-#####` ID appears in the current message. Dispatch rechecks that exact ID
before reading the in-memory dictionary, so a model cannot query an order from
another example or invent an ID. The assistant's tool result is returned for a
schema-constrained final reply. Tool-call accuracy is the share of held-out,
order-specific questions with a matching successful `get_order(order_id)` call.

The prompt breakdown tokenizes each component with the local Ollama model using
`raw=true` and records the server's `prompt_eval_count`. Standalone component
counts do not sum exactly to a chat prompt because the chat template adds tokens.
The tone ablation quantifies whether that optional prompt text changes held-out
accuracy or parse rate before recommending it for removal.

## Measured results

The results below use Qwen2.5 3B Q4_K_M (model size 1,929,912,432 bytes) on the
same 50 held-out messages. The per-intent sample is small, so these numbers are
an experiment on this fixed split, not a general performance claim.

| Setup | Parse rate | Exact intent accuracy | Order-field accuracy | Mean prompt tokens |
|---|---:|---:|---:|---:|
| JSON requested in words | 92% | 74% | 92% | 253.8 |
| Ollama JSON mode | 92% | 74% | 92% | 253.8 |
| Pydantic schema | 100% | 74% | 100% | 253.8 |
| Three examples, order A | 100% | 72% | 98% | 430.8 |
| Same three examples, order B | 100% | 68% | 98% | 430.8 |
| Schema without optional tone guidance | 100% | 70% | 100% | 230.8 |

The schema-constrained runs all parsed successfully. The three-shot variants
lowered average intent accuracy; removing their examples saves 177 prompt tokens
per request and improves mean accuracy by 4 percentage points. Removing the
short tone instruction loses 4 points, so it remains. The order tool parsed all
50 final responses, classified 72% of intents correctly, and called the correct
order for all 6 eligible messages (no unexpected calls). The tool pipeline's
mean prompt count includes its tool-decision and final-response requests.
Mean prompt tokens are Ollama `prompt_eval_count` for chat messages; schema and
tool metadata are tokenized separately in the detailed report rather than added
to the chat-prompt count.

See [the full results and token breakdown](./artifacts/results.md) and
aggregate machine-readable metrics in `artifacts/results.json`. The runner also
writes per-message records to `data/evaluation_records.jsonl`; those records are
intentionally local and ignored by Git.

## Engineering challenges and fixes

- **Reliable JSON:** Asking for JSON in plain-language instructions parsed only
  92% of held-out replies. JSON mode improved structure, and passing the Pydantic
  schema to Ollama produced a 100% parse rate in this evaluation.
- **Reversing few-shot examples:** The first reordered variant reversed individual
  user/assistant turns, breaking the examples. The reorder now reverses complete
  example pairs, with a regression test covering the behavior.
- **Invoice numbers mistaken for order IDs:** The model sometimes tried to use an
  invoice number for an order lookup. The tool is offered only when the current
  message contains a synthetic `ORD-#####` ID, and dispatch verifies that exact
  ID against the message before looking it up. Pydantic also validates the
  returned order-number format.

## Outputs

- `artifacts/results.md` — parse rate, exact intent accuracy, prompt tokens,
  order-tool score, and prompt component breakdown
- `artifacts/results.json` — aggregate metrics and dataset/model run settings
- `data/manifest.json` — source hash, split seed, class distribution, and
  placeholder counts (local)
- `data/evaluation_records.jsonl` — per-message traces (local)

## Dataset attribution

Bitext, [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset),
revision `430d1a89bd93bd1fa23c16f29dd53e73f0087443`, licensed under
[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). The data are used locally for
evaluation and are not redistributed in this repository.

## AI assistance

AI tools assisted with implementation, debugging, test and report preparation,
and local experiment execution. The project scope and acceptance criteria were
user-defined.
