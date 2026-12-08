import gc
import json
import re
from pathlib import Path
from typing import Any

import torch
from common import (
    ARTIFACTS_DIR,
    BEST_ADAPTER_DIR,
    CHECKPOINT_DIR,
    MODEL_ID,
    generate_text,
    get_label_names,
    load_base_model,
    load_splits,
    load_tokenizer,
    save_json,
    score_dataset,
)
from peft import PeftModel

BASELINE_PATH = ARTIFACTS_DIR / "baseline_results.json"
HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"
CHECKPOINT_SCORES_PATH = ARTIFACTS_DIR / "validation_checkpoint_scores.json"
FINAL_RESULTS_PATH = ARTIFACTS_DIR / "final_results.json"
GENERAL_QA_PATH = ARTIFACTS_DIR / "general_questions.json"
REPORT_PATH = ARTIFACTS_DIR / "results.md"

GENERAL_QUESTIONS = (
    "Explain in simple terms how a solar eclipse happens.",
    "Write a short haiku about a rainy afternoon.",
    "What are three useful habits for staying organized at school or work?",
    "In Python, what is the difference between a list and a tuple?",
    "How do a bicycle's gears help when riding uphill?",
)


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required run output not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_epoch(checkpoint: Path, fallback_epoch: int) -> int:
    state_path = checkpoint / "trainer_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        epoch = state.get("epoch")
        if epoch is not None:
            return int(round(float(epoch)))
    return fallback_epoch


def loss_by_epoch(history: list[dict[str, Any]]) -> dict[int, float]:
    losses: dict[int, float] = {}
    for entry in history:
        if "eval_loss" in entry and "epoch" in entry:
            losses[int(round(float(entry["epoch"])))] = float(entry["eval_loss"])
    return losses


def adapter_directory_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def run_general_questions(
    model: Any,
    tokenizer: Any,
    model_name: str,
) -> list[dict[str, str]]:
    answers = []
    for question in GENERAL_QUESTIONS:
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer clearly and directly.",
            },
            {"role": "user", "content": question},
        ]
        answer, _ = generate_text(model, tokenizer, messages, max_new_tokens=128)
        answers.append({"question": question, "answer": answer, "model": model_name})
    return answers


def format_report(
    baseline: dict[str, Any],
    adapter: dict[str, Any],
    validation_scores: list[dict[str, Any]],
    general_answers: list[dict[str, Any]],
    adapter_size_bytes: int,
) -> str:
    rows = [
        (
            "Bare prompt",
            baseline["test"]["bare_prompt"],
            "n/a",
        ),
        (
            "Five-shot prompt",
            baseline["test"]["five_shot_prompt"],
            "n/a",
        ),
        (
            "LoRA adapter",
            adapter,
            f"{adapter_size_bytes / (1024 * 1024):.2f} MiB",
        ),
    ]
    table_lines = [
        "| Setup | Exact-match accuracy | Prompt tokens/request (mean) | Adapter size on disk |",
        "|---|---:|---:|---:|",
    ]
    for name, result, size in rows:
        table_lines.append(
            f"| {name} | {result['correct']}/{result['total']} "
            f"({result['accuracy']:.2%}) | "
            f"{result['prompt_tokens_per_request']:.1f} | {size} |"
        )

    best_prompt = max(
        baseline["test"]["bare_prompt"]["accuracy"],
        baseline["test"]["five_shot_prompt"]["accuracy"],
    )
    adapter_ahead = adapter["accuracy"] > best_prompt
    checkpoint_lines = [
        "| Epoch | Validation loss | Validation exact-match | Checkpoint |",
        "|---:|---:|---:|---|",
    ]
    for result in validation_scores:
        loss = result["validation_loss"]
        loss_text = "n/a" if loss is None else f"{loss:.4f}"
        checkpoint_lines.append(
            f"| {result['epoch']} | {loss_text} | "
            f"{result['correct']}/{result['total']} "
            f"({result['accuracy']:.2%}) | `{result['checkpoint']}` |"
        )

    general_lines = [
        "| Question | Base model | LoRA adapter |",
        "|---|---|---|",
    ]
    for base_answer, adapter_answer in zip(general_answers[:5], general_answers[5:], strict=True):
        question = base_answer["question"].replace("|", "\\|")
        base_text = base_answer["answer"].replace("|", "\\|").replace("\n", " ")[:180]
        adapter_text = adapter_answer["answer"].replace("|", "\\|").replace("\n", " ")[:180]
        general_lines.append(f"| {question} | {base_text} | {adapter_text} |")

    status = "PASS" if adapter_ahead else "NOT MET"
    return "\n".join(
        [
            "# Banking77 LoRA experiment",
            "",
            f"Model: `{MODEL_ID}`",
            "",
            "## Test results",
            "",
            *table_lines,
            "",
            f"Adapter ahead of the best prompt on the test set: **{status}**.",
            "Prompt-token count is the mean number of tokens in the serialized input "
            "for each of the same 200 test messages. Adapter size includes the saved "
            "adapter directory, not the base model.",
            "",
            "## Checkpoint selection (validation only)",
            "",
            *checkpoint_lines,
            "",
            "The selected checkpoint is the one with the highest validation exact-match "
            "accuracy; the test set was not used for checkpoint selection.",
            "",
            "## General-question spot check",
            "",
            *general_lines,
            "",
            "The general-question comparison is qualitative, not an additional accuracy score.",
            "",
        ]
    )


def main() -> None:
    baseline = load_json(BASELINE_PATH)
    history = load_json(HISTORY_PATH)
    splits = load_splits()
    label_names = get_label_names(splits)
    tokenizer = load_tokenizer()

    checkpoints = sorted(
        (path for path in CHECKPOINT_DIR.glob("checkpoint-*") if path.is_dir()),
        key=lambda path: int(re.fullmatch(r"checkpoint-(\d+)", path.name).group(1)),
    )
    if not checkpoints:
        raise FileNotFoundError(f"No epoch checkpoints found in {CHECKPOINT_DIR}")

    eval_losses = loss_by_epoch(history)
    validation_scores: list[dict[str, Any]] = []
    for index, checkpoint in enumerate(checkpoints, start=1):
        epoch = checkpoint_epoch(checkpoint, index)
        model = PeftModel.from_pretrained(load_base_model(), str(checkpoint)).to(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        model.eval()
        score = score_dataset(
            model,
            tokenizer,
            splits["validation"],
            label_names,
            run_name=f"validation/checkpoint-{epoch}",
        )
        validation_scores.append(
            {
                "epoch": epoch,
                "checkpoint": str(checkpoint.relative_to(CHECKPOINT_DIR.parent)),
                "validation_loss": eval_losses.get(epoch),
                "accuracy": score["accuracy"],
                "correct": score["correct"],
                "total": score["total"],
            }
        )
        print(
            f"Epoch {epoch}: validation accuracy {score['accuracy']:.3%}; "
            f"validation loss {eval_losses.get(epoch, float('nan')):.4f}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    if any(result["validation_loss"] is None for result in validation_scores):
        raise ValueError("Training history is missing an evaluation loss for one or more epochs.")

    best = max(
        validation_scores,
        key=lambda result: (
            result["accuracy"],
            -float(result["validation_loss"]),
            -result["epoch"],
        ),
    )
    save_json(CHECKPOINT_SCORES_PATH, validation_scores)

    prompt_validation_accuracy = max(
        baseline["validation"]["bare_prompt"]["accuracy"],
        baseline["validation"]["five_shot_prompt"]["accuracy"],
    )
    if best["accuracy"] <= prompt_validation_accuracy:
        raise SystemExit(
            "The best adapter checkpoint did not beat the best prompt on validation "
            f"({best['accuracy']:.2%} vs {prompt_validation_accuracy:.2%}). "
            "No adapter test inference was run. Adjust training using validation results, "
            "then train and select again before the final test."
        )

    base_model = load_base_model()
    base_answers = run_general_questions(base_model, tokenizer, "base")
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    selected_model = PeftModel.from_pretrained(
        load_base_model(),
        str(CHECKPOINT_DIR.parent / best["checkpoint"]),
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    selected_model.save_pretrained(str(BEST_ADAPTER_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(BEST_ADAPTER_DIR))
    adapter_size = adapter_directory_size(BEST_ADAPTER_DIR)
    print(
        f"Selected epoch {best['epoch']} with validation accuracy "
        f"{best['accuracy']:.3%}; saved adapter ({adapter_size / (1024 * 1024):.2f} MiB)."
    )

    adapter_answers = run_general_questions(selected_model, tokenizer, "lora_adapter")
    general_answers = base_answers + adapter_answers
    save_json(GENERAL_QA_PATH, general_answers)

    adapter_test = score_dataset(
        selected_model,
        tokenizer,
        splits["test"],
        label_names,
        run_name="test/lora_adapter",
    )
    final_results = {
        "model": MODEL_ID,
        "selected_checkpoint": best["checkpoint"],
        "selected_epoch": best["epoch"],
        "validation_accuracy": best["accuracy"],
        "validation_loss": best["validation_loss"],
        "adapter_directory_bytes": adapter_size,
        "adapter_test": adapter_test,
    }
    save_json(FINAL_RESULTS_PATH, final_results)
    save_json(CHECKPOINT_SCORES_PATH, validation_scores)
    report = format_report(
        baseline,
        adapter_test,
        validation_scores,
        general_answers,
        adapter_size,
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Final report: {REPORT_PATH}")
    print(
        f"Adapter test exact match: {adapter_test['correct']}/{adapter_test['total']} "
        f"({adapter_test['accuracy']:.2%}); prompt tokens/request "
        f"{adapter_test['prompt_tokens_per_request']:.1f}"
    )
    print(f"Adapter size on disk: {adapter_size / (1024 * 1024):.2f} MiB")


if __name__ == "__main__":
    main()
