# Banking77 LoRA intent classifier

Fine-tune `Qwen/Qwen2.5-0.5B-Instruct` with a LoRA adapter for the 77 Banking77
intents, then compare its exact-match score with zero-shot and five-shot prompts.
The base model and dataset are downloaded from Hugging Face; inference and training
run locally.

## Data protocol

`prepare_data.py` samples deterministic, stratified subsets from the public
`PolyAI/banking77` dataset:

- 2,000 training messages from the official training split
- 200 validation messages from the remaining official training split
- 200 held-out test messages from the official test split

The same saved test rows are used for both prompt baselines and the selected adapter.
The adapter checkpoint is selected using validation exact-match accuracy, with
validation loss as a tie-breaker. The adapter is not scored on the test split until
checkpoint selection is complete.

## Environment

Use Python 3.12 or newer and install a PyTorch build compatible with your GPU first.
The verified Windows setup uses PyTorch 2.11.0 with CUDA 12.8 and a 4 GB RTX 3050 Ti.
The 4 GB VRAM limit is why training uses batch size 1, gradient accumulation, and
activation checkpointing. It uses BF16 when the CUDA device supports it and FP16
otherwise.

From this directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For the already configured environment in this workspace, run commands with
`.\.venv\Scripts\python.exe`. The environment uses the machine's global CUDA-enabled
PyTorch; the other Hugging Face packages are installed in the project virtual
environment.

## Run order

Run each command from this directory:

```powershell
.\.venv\Scripts\python.exe .\prepare_data.py
.\.venv\Scripts\python.exe .\run_baselines.py
.\.venv\Scripts\python.exe .\train_adapter.py
.\.venv\Scripts\python.exe .\evaluate_adapter.py
```

`run_baselines.py` evaluates the bare prompt and a five-example prompt on validation
and test. The five demonstrations are selected only from the training subset.
`train_adapter.py` uses TRL's `SFTTrainer` with LoRA on `q_proj` and `v_proj`, logs
training and validation loss, supervises the assistant label completion, and keeps
one checkpoint per epoch. Sequences are capped at 640 tokens; the longest prepared
training example was measured at 614 tokens.
`evaluate_adapter.py` compares each checkpoint on validation, saves the selected
adapter, evaluates it once on the held-out test messages, and compares five general
questions answered by the base model and adapter.

The test prompt-token count is the mean number of tokens in each serialized chat
input, including the system prompt and any demonstrations. Exact-match scoring
strips only leading and trailing whitespace; label spelling and capitalization
must otherwise match exactly.

## Engineering challenges and fixes

- **Limited GPU memory:** The RTX 3050 Ti has 4 GB of VRAM. Training uses
  micro-batches of one, gradient accumulation, and activation checkpointing.
  An FP16 smoke run produced non-finite gradients; BF16 produced finite values,
  so training selects BF16 when supported and retains FP16 as the fallback.
- **Windows kernel compatibility:** Transformers' automatic kernel loading
  attempted to use Liger, which required unavailable Triton support. Disabling
  automatic kernel loading kept training on the standard supported path.
- **Assistant-only loss masking:** The Qwen chat template has no generation
  markers for assistant-only masking. Training therefore uses conversational
  prompt/completion examples with `completion_only_loss=True`.
- **Sequence truncation:** Prepared examples reached 614 tokens, beyond the
  initial 512-token assumption. The training limit was set to 640 so those
  examples and their target labels are retained.

## Outputs

Generated artifacts are saved under `artifacts/`:

- `baseline_results.json` — validation and test scores and per-message predictions
- `checkpoints/` — epoch checkpoints and Trainer state
- `training_history.json` — training and validation loss logs
- `validation_checkpoint_scores.json` — validation accuracy/loss by checkpoint
- `best_adapter/` — selected LoRA adapter and tokenizer files
- `final_results.json` — selected checkpoint, test metrics, and adapter size
- `general_questions.json` — base and adapted responses to the five general prompts
- `results.md` — final exact-match, prompt-token, and adapter-size table

The prepared dataset and intermediate epoch checkpoints are generated locally
and excluded from Git. The selected adapter and compact experiment results remain
available under `artifacts/`.

## AI assistance

AI tools assisted with implementation, debugging, test and report preparation,
and local experiment execution. The project scope and acceptance criteria were
user-defined.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest .\tests
```
