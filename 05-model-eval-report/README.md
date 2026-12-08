# GSM8K local-model evaluation

Compare `llama3.2:3b` and `qwen2.5:3b` on a reproducible sample of GSM8K math
word problems. The evaluation includes strict answer checking, uncertainty
intervals, paired significance testing, categorized failures, a reasoning-grader
agreement check, and a small regression suite.

## Results

The completed run scored `llama3.2:3b` at 132/200 (66%) and `qwen2.5:3b` at
98/200 (49%). The paired sign test was significant (p = 0.0003), so llama3.2
wins under the pre-registered decision rule. The one-page report includes both
95% intervals, failure counts, grader agreement, model digests, and caveats:
[measured results](./artifacts/results.md).

## Pre-registered evaluation plan

This plan was recorded before sampling data or running model evaluations.

- **Primary success measure:** exact numeric-answer accuracy on the same 200
  questions. A response is correct only when the strict checker extracts a final
  number matching the dataset's final answer; missing, ambiguous, or malformed
  answers count as incorrect. There is no partial credit.
- **Decision rule:** select a model as the winner only if it has higher accuracy
  and the two-sided paired sign test on discordant question outcomes has
  `p < 0.05`. Otherwise report **no clear winner**.
- **Uncertainty:** report 95% percentile-bootstrap intervals for each model's
  accuracy using 10,000 resamples and seed `417`. The intervals describe
  uncertainty; the paired sign-test rule determines the winner.
- **Question sample:** draw 200 unique questions without replacement from the
  `main` configuration's GSM8K `test` split, using seed `417`. The Hugging Face
  dataset revision is pinned in `prepare_data.py`; the selected source indices
  and sample hash are recorded in `artifacts/dataset_manifest.json`.
- **Model comparison:** use the same prompt and question text for both models,
  at temperature zero. Do not adjust prompts or model settings based on the
  held-out scores.
- **Failure review:** select up to 30 incorrect answers per model without
  replacement using fixed seeds `417` and `418`. Assign one primary category:
  arithmetic slip, misread/omitted information, invalid strategy/logic,
  unsupported/incomplete reasoning, answer-format failure, or other.
- **Reasoning-grader check:** randomly select 15 answers from each model using
  fixed seeds `517` and `518`. The grader sees the question, reference number,
  and response; it marks reasoning valid only when the substantive steps support
  the reference answer. The assistant will make separate manual reference
  judgments. Their provenance will be disclosed; they are not independent human
  labels.

The test split contains 1,319 questions. Only a fixed seeded subset is used for
this capstone; conclusions are limited to that evaluation sample.

## Reproduce the evaluation

Use Python 3.12 and a local Ollama service listening on
`http://127.0.0.1:11434`. From the repository root, enter this project with
`Set-Location .\05-model-eval-report`. Install Ollama separately if it is not
already available, then download the pinned model tags:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
.\.venv\Scripts\python.exe .\prepare_data.py
.\.venv\Scripts\python.exe .\run_evaluation.py
```

`run_evaluation.py` uses the same fixed system prompt and options for both
3B models. It records model digests, raw outputs, token counts, and correctness
after every question; interrupted runs resume only when the model, sample, and
prompt/settings hashes still match. `--limit 2` runs a small smoke check and can
be followed by the full command, which resumes from the remaining questions.

After both 200-question runs finish, create the deterministic review queues:

```powershell
.\.venv\Scripts\python.exe .\prepare_reviews.py
```

Read each selected failure and enter one primary `failure_category` in
`data/reviews/failures_*.jsonl`. The allowed categories are
`arithmetic_slip`, `misread_or_omitted_information`,
`invalid_strategy_or_logic`, `unsupported_or_incomplete_reasoning`,
`answer_format`, and `other`. For the 30 grader cases, enter
`manual_reasoning_valid` as `true` or `false` in
`data/reviews/grader_review.jsonl`. Judge whether the mathematical steps support
the reference answer; ignore style and final-answer formatting. These local
review files are ignored by Git.

Run the larger local grader and build the report:

```powershell
.\.venv\Scripts\python.exe .\run_grader.py
.\.venv\Scripts\python.exe .\report_results.py
.\.venv\Scripts\python.exe -m pytest -q
```

The regression suite uses 20 fixed GSM8K questions and needs neither model
downloads nor Ollama; it can also be run immediately after installing the
requirements. `artifacts/results.md` is the concise report, and
`artifacts/results.json` contains the complete aggregate metrics. The sampled
200 questions and per-question model responses stay local under `data/`.

The actual assistant review labels used for Cohen's kappa are not independent
human judgments. That limitation is stated in the report; a human-reviewed
replication can replace them before running `run_grader.py`.

## Engineering challenges and fixes

- **Dataset drift:** Hugging Face's `main` branch can change. The data-preparation
  script pins a repository revision, checks the expected test-split size, and
  uses a fixed random seed. It records the selected indices and generated-sample
  hash so the evaluation set can be reproduced and verified.
- **Model tags are mutable:** `ollama show` did not expose a digest in the
  installed SDK response. The runner reads the local model list instead and
  records each model's digest, size, and quantization with its results.
- **Interrupted long runs:** Re-running a partial evaluation could otherwise
  mix settings or duplicate questions. Responses are flushed per question, and
  resume checks the model digest, sample hash, and prompt/settings hash before
  continuing.
- **Strict answer formatting:** The parser correctly rejected missing final
  markers, trailing punctuation, and extra units under the fixed output
  contract. In the reviewed failures, answer-format issues accounted for 13
  llama3.2 and 15 Qwen responses. The checker was not relaxed after seeing the
  held-out outputs; format sensitivity is a limitation of this metric.
- **Source wording and answer-key mismatches:** Several sampled GSM8K items
  contain ambiguous wording or a mismatch between the question and its
  reference answer. They remain scored against the pinned answer key to avoid
  post-hoc changes, and are noted as `other` in the failure review.
- **Grader agreement is not independent validation:** The assistant's
  reference labels matched Qwen2.5 7B on all 30 reviewed cases (κ = 1.000).
  Because those labels were AI-assisted rather than independent human marks,
  this agreement should not be read as a human-validated grader result.

Strictly malformed final answers are counted as wrong rather than silently
repaired. The same temperature-zero prompt and checker are used for both models.

## Dataset attribution

GSM8K, `openai/gsm8k`, configuration `main`, is distributed under the MIT
License. The source revision and sample metadata are recorded in the manifest.
Model terms differ; review the [Llama 3.2](https://ollama.com/library/llama3.2)
and [Qwen2.5](https://ollama.com/library/qwen2.5) model pages before using or
redistributing weights.

## AI assistance

AI tools assisted with implementation, debugging, test and report preparation,
and local evaluation. The project scope and acceptance criteria were
user-defined.
