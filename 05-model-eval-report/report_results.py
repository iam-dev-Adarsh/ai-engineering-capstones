from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation import (
    bootstrap_accuracy_interval,
    cohen_kappa,
    paired_sign_test,
)
from prepare_reviews import DEFAULT_MODELS, SEED, model_slug
from run_evaluation import read_jsonl

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
MANIFEST_PATH = ARTIFACTS_DIR / "dataset_manifest.json"
FAILURE_CATEGORIES = {
    "arithmetic_slip",
    "misread_or_omitted_information",
    "invalid_strategy_or_logic",
    "unsupported_or_incomplete_reasoning",
    "answer_format",
    "other",
}


def read_model_results(model: str) -> list[dict[str, Any]]:
    path = DATA_DIR / "responses" / f"{model_slug(model)}.jsonl"
    records = read_jsonl(path)
    if len(records) != 200:
        raise ValueError(f"{model} has {len(records)} evaluated questions, not 200")
    if sorted(row["question_index"] for row in records) != list(range(200)):
        raise ValueError(f"{model} results do not cover the sample exactly once")
    return sorted(records, key=lambda row: row["question_index"])


def load_failure_annotations(model: str) -> list[dict[str, Any]]:
    path = (
        DATA_DIR
        / "reviews"
        / f"failures_{model_slug(model)}.jsonl"
    )
    rows = read_jsonl(path)
    if not 1 <= len(rows) <= 30:
        raise ValueError(
            f"Expected 1 to 30 reviewed failures for {model}, found {len(rows)}"
        )
    if any(row["answer_checker_correct"] for row in rows):
        raise ValueError(f"Failure review for {model} contains a correct answer")
    invalid = [
        row["question_index"]
        for row in rows
        if row["failure_category"] not in FAILURE_CATEGORIES
    ]
    if invalid:
        raise ValueError(f"Uncategorized failure rows for {model}: {invalid}")
    return rows


def load_grader_agreement() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reviews = read_jsonl(DATA_DIR / "reviews" / "grader_review.jsonl")
    grades = read_jsonl(DATA_DIR / "reviews" / "grader_results.jsonl")
    if len(reviews) != 30 or len(grades) != 30:
        raise ValueError("Expected 30 manual and model grader annotations")
    by_id = {row["review_id"]: row for row in grades}
    if set(by_id) != {row["review_id"] for row in reviews}:
        raise ValueError("Manual review and grader result IDs do not match")
    ordered_grades = [by_id[row["review_id"]] for row in reviews]
    return reviews, ordered_grades


def markdown_report(results: dict[str, Any]) -> str:
    model_rows = results["models"]
    lines = [
        "# GSM8K local-model evaluation",
        "",
        f"**Decision: {results['decision']}**",
        "",
        "## Accuracy",
        "",
        "| Model | Quant / size | Exact numeric answers | 95% bootstrap interval | Model digest |",
        "|---|---|---:|---:|---|",
    ]
    for row in model_rows:
        interval = row["accuracy_ci_95"]
        lines.append(
            f"| `{row['model']}` | {row['model_quantization']} / "
            f"{row['model_size_bytes'] / 1024**3:.2f} GiB | "
            f"{row['correct']}/{row['n']} "
            f"({row['accuracy']:.1%}) | [{interval[0]:.1%}, {interval[1]:.1%}] "
            f"| `{row['model_digest'][:12]}` |"
        )

    sign = results["paired_sign_test"]
    lines.extend(
        [
            "",
            f"Paired two-sided sign test: **p = {sign['p_value']:.4f}** "
            f"on {sign['discordant_questions']} discordant questions "
            f"({sign['left_only_correct']} vs {sign['right_only_correct']}).",
            "",
            "## Reviewed failures",
            "",
            "| Primary failure category | "
            + " | ".join(f"`{row['model']}`" for row in model_rows)
            + " |",
            "|---|"
            + "---:|" * len(model_rows),
        ]
    )
    for category in sorted(FAILURE_CATEGORIES):
        counts = [
            row["failure_categories"].get(category, 0) for row in model_rows
        ]
        lines.append(
            f"| {category.replace('_', ' ')} | "
            + " | ".join(str(value) for value in counts)
            + " |"
        )

    grader = results["grader_agreement"]
    kappa_text = (
        f"Cohen's κ = **{grader['kappa']:.3f}**"
        if grader["kappa"] is not None
        else "Cohen's κ was undefined because a label set had no variation"
    )
    lines.extend(
        [
            "",
            "## Reasoning grader",
            "",
            f"`{grader['model']}` reviewed {grader['n']} responses; {kappa_text} "
            f"({grader['agreement']:.1%} raw agreement). The manual labels were "
            "assigned in a single-author review and are not an independent multi-annotator study.",
            "",
            "## Protocol and limitations",
            "",
            f"GSM8K `main/test`, pinned revision `{results['dataset_revision']}`; "
            f"{results['sample_n']} seeded questions (seed {results['sample_seed']}). "
            "Both 3B models used the same prompt and temperature 0. Invalid or "
            "ambiguous final-answer formats count as wrong. The winner rule was "
            "pre-registered: higher accuracy and paired sign-test p < 0.05; "
            "otherwise no clear winner.",
            "",
            "Failure counts use a deterministic sample of up to 30 incorrect "
            "responses per model. The evaluation is one fixed 200-question sample; "
            "it does not establish broad model superiority.",
            "",
            "The reviewed sample also exposed source ambiguities: one question asks "
            "for ticket cost while its answer key includes supplies, another says "
            "both ten and twenty stalls, and a groups question's wording conflicts "
            "with the answer-key interpretation. These items remain scored against "
            "the pinned source answers and are classified as `other` where sampled.",
            "",
        ]
    )
    return "\n".join(lines)


def build_report() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    model_records = {
        model: read_model_results(model) for model in DEFAULT_MODELS
    }
    if any(
        row["sample_sha256"] != manifest["sample_sha256"]
        for rows in model_records.values()
        for row in rows
    ):
        raise ValueError("Model results do not match the recorded evaluation sample")

    labels = {
        model: [bool(row["correct"]) for row in model_records[model]]
        for model in DEFAULT_MODELS
    }
    model_summaries: list[dict[str, Any]] = []
    for model in DEFAULT_MODELS:
        rows = model_records[model]
        outcomes = labels[model]
        failures = load_failure_annotations(model)
        model_summaries.append(
            {
                "model": model,
                "model_digest": rows[0]["model_digest"],
                "model_size_bytes": rows[0]["model_size_bytes"],
                "model_parameter_size": rows[0]["model_parameter_size"],
                "model_quantization": rows[0]["model_quantization"],
                "n": len(rows),
                "correct": sum(outcomes),
                "accuracy": sum(outcomes) / len(outcomes),
                "accuracy_ci_95": list(bootstrap_accuracy_interval(outcomes, SEED)),
                "mean_prompt_tokens": sum(
                    row["prompt_tokens"] or 0 for row in rows
                )
                / len(rows),
                "mean_completion_tokens": sum(
                    row["completion_tokens"] or 0 for row in rows
                )
                / len(rows),
                "failure_reviewed": len(failures),
                "failure_categories": dict(
                    sorted(Counter(row["failure_category"] for row in failures).items())
                ),
            }
        )

    sign_test = paired_sign_test(
        labels[DEFAULT_MODELS[0]],
        labels[DEFAULT_MODELS[1]],
    )
    if sign_test["p_value"] < 0.05:
        winner_index = (
            0
            if sign_test["left_only_correct"] > sign_test["right_only_correct"]
            else 1
        )
        decision = f"{DEFAULT_MODELS[winner_index]} wins under the pre-registered rule"
    else:
        decision = "No clear winner under the pre-registered rule"

    grader_reviews, grader_results = load_grader_agreement()
    human_labels = [row["manual_reasoning_valid"] for row in grader_reviews]
    grader_labels = [row["grader_reasoning_valid"] for row in grader_results]
    if any(not isinstance(value, bool) for value in human_labels + grader_labels):
        raise ValueError("Reasoning annotations must all be boolean")
    grader_agreement = {
        "model": grader_results[0]["grader_model"],
        "model_digest": grader_results[0]["model_digest"],
        "n": len(grader_results),
        "kappa": cohen_kappa(human_labels, grader_labels),
        "agreement": sum(a == b for a, b in zip(human_labels, grader_labels, strict=True))
        / len(human_labels),
        "manual_label_source": "single-author review",
    }
    results = {
        "dataset": manifest["dataset"],
        "dataset_revision": manifest["revision"],
        "sample_n": manifest["sample_size"],
        "sample_seed": manifest["seed"],
        "sample_sha256": manifest["sample_sha256"],
        "decision_rule": manifest["decision_rule"],
        "decision": decision,
        "models": model_summaries,
        "paired_sign_test": sign_test,
        "grader_agreement": grader_agreement,
        "bootstrap": {
            "method": "percentile",
            "resamples": 10_000,
            "seed": SEED,
            "confidence": 0.95,
        },
        "manual_review": {
            "failure_categories": sorted(FAILURE_CATEGORIES),
            "failure_sample_per_model": 30,
            "grader_sample": 30,
            "manual_label_source": "single-author review",
        },
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "results.json").write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )
    (ARTIFACTS_DIR / "results.md").write_text(
        markdown_report(results),
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    print(json.dumps(build_report(), indent=2))
