from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from run_evaluation import DEFAULT_MODELS, model_slug, read_jsonl

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REVIEW_DIR = DATA_DIR / "reviews"
FAILURES_PER_MODEL = 30
GRADER_PER_MODEL = 15
SEED = 417


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_reviews() -> dict[str, int]:
    expected_outputs = [
        *(REVIEW_DIR / f"failures_{model_slug(model)}.jsonl" for model in DEFAULT_MODELS),
        REVIEW_DIR / "grader_review.jsonl",
    ]
    existing = [path for path in expected_outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "Review files already exist; refusing to overwrite annotations: "
            + ", ".join(str(path) for path in existing)
        )

    failure_counts: dict[str, int] = {}
    grader_rows: list[dict[str, Any]] = []

    for model_index, model in enumerate(DEFAULT_MODELS):
        response_path = DATA_DIR / "responses" / f"{model_slug(model)}.jsonl"
        records = read_jsonl(response_path)
        if len(records) != 200:
            raise ValueError(f"{model} has {len(records)} results; expected 200")

        failures = [record for record in records if not record["correct"]]
        failure_sample = random.Random(SEED + model_index).sample(
            failures, min(FAILURES_PER_MODEL, len(failures))
        )
        failure_sample.sort(key=lambda record: record["question_index"])
        failure_path = REVIEW_DIR / f"failures_{model_slug(model)}.jsonl"
        write_jsonl(
            failure_path,
            [
                {
                    "model": model,
                    "question_index": record["question_index"],
                    "source_index": record["source_index"],
                    "question": record["question"],
                    "gold_answer": record["gold_answer"],
                    "response": record["response"],
                    "predicted_answer": record["predicted_answer"],
                    "answer_checker_correct": record["correct"],
                    "failure_category": None,
                    "review_note": None,
                }
                for record in failure_sample
            ],
        )
        failure_counts[model] = len(failure_sample)

        grader_sample = random.Random(SEED + 100 + model_index).sample(
            records, min(GRADER_PER_MODEL, len(records))
        )
        grader_sample.sort(key=lambda record: record["question_index"])
        for record in grader_sample:
            grader_rows.append(
                {
                    "review_id": f"{model_slug(model)}:{record['question_index']}",
                    "model": model,
                    "question_index": record["question_index"],
                    "source_index": record["source_index"],
                    "question": record["question"],
                    "gold_answer": record["gold_answer"],
                    "response": record["response"],
                    "answer_checker_correct": record["correct"],
                    "manual_reasoning_valid": None,
                }
            )

    if len(grader_rows) != 2 * GRADER_PER_MODEL:
        raise ValueError("Expected 30 grader-review responses")
    write_jsonl(REVIEW_DIR / "grader_review.jsonl", grader_rows)
    return failure_counts


if __name__ == "__main__":
    print(json.dumps(prepare_reviews(), indent=2))
