from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import ollama
from run_evaluation import read_jsonl

ROOT = Path(__file__).resolve().parent
REVIEW_DIR = ROOT / "data" / "reviews"
INPUT_PATH = REVIEW_DIR / "grader_review.jsonl"
OUTPUT_PATH = REVIEW_DIR / "grader_results.jsonl"
GRADER_MODEL = "qwen2.5:7b"
GRADER_OPTIONS = {
    "temperature": 0,
    "seed": 419,
    "top_p": 1,
    "num_ctx": 4096,
    "num_predict": 256,
}
GRADER_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning_valid": {"type": "boolean"},
        "brief_rationale": {"type": "string"},
    },
    "required": ["reasoning_valid", "brief_rationale"],
    "additionalProperties": False,
}
SYSTEM_PROMPT = (
    "You are a strict math-solution reviewer. Judge whether the response's "
    "reasoning is mathematically valid for the question and supports the "
    "reference numeric answer. Ignore style and final-answer formatting. Mark "
    "reasoning_valid true only when the substantive steps are justified and "
    "the conclusion follows. Mark it false for a material arithmetic or logic "
    "error, unsupported conclusion, or missing reasoning. Return only the "
    "requested JSON object with a brief rationale."
)


def grader_config_sha256() -> str:
    config = {
        "model": GRADER_MODEL,
        "system_prompt": SYSTEM_PROMPT,
        "schema": GRADER_SCHEMA,
        "options": GRADER_OPTIONS,
    }
    serialized = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def existing_results() -> dict[str, dict[str, Any]]:
    if not OUTPUT_PATH.exists():
        return {}
    rows = read_jsonl(OUTPUT_PATH)
    results: dict[str, dict[str, Any]] = {}
    for row in rows:
        review_id = row["review_id"]
        if review_id in results:
            raise ValueError(f"Duplicate grader result for {review_id}")
        results[review_id] = row
    return results


def run_grader() -> dict[str, Any]:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError("Run prepare_reviews.py before the grader")
    reviews = read_jsonl(INPUT_PATH)
    if len(reviews) != 30:
        raise ValueError(f"Expected 30 reviewed responses, found {len(reviews)}")
    if any(not isinstance(row["manual_reasoning_valid"], bool) for row in reviews):
        raise ValueError(
            "Each review needs a manual_reasoning_valid true/false label "
            "before the grader is run."
        )

    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    client = ollama.Client(host=host)
    model_rows = [item for item in client.list().models if item.name == GRADER_MODEL]
    if not model_rows:
        raise RuntimeError(f"Pull the grader model first: ollama pull {GRADER_MODEL}")
    model_info = model_rows[0]
    config_sha256 = grader_config_sha256()
    completed = existing_results()
    expected_ids = {row["review_id"] for row in reviews}
    if not set(completed).issubset(expected_ids):
        raise ValueError("Grader output contains review IDs outside this fixed sample")

    with OUTPUT_PATH.open("a", encoding="utf-8", newline="\n") as output:
        for review in reviews:
            review_id = review["review_id"]
            if review_id in completed:
                previous = completed[review_id]
                if (
                    previous["model_digest"] != model_info.digest
                    or previous["manual_reasoning_valid"]
                    != review["manual_reasoning_valid"]
                    or previous["grader_config_sha256"] != config_sha256
                ):
                    raise ValueError(
                        f"Existing grader result does not match review {review_id}"
                    )
                continue

            user_prompt = (
                f"Question:\n{review['question']}\n\n"
                f"Reference numeric answer:\n{review['gold_answer']}\n\n"
                f"Model response to assess:\n{review['response']}"
            )
            response = client.chat(
                model=GRADER_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                format=GRADER_SCHEMA,
                options=GRADER_OPTIONS,
                keep_alive="10m",
            )
            try:
                grade = json.loads(response.message.content)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Grader returned invalid JSON for {review_id}"
                ) from error
            if (
                set(grade) != {"reasoning_valid", "brief_rationale"}
                or not isinstance(grade["reasoning_valid"], bool)
                or not isinstance(grade["brief_rationale"], str)
                or not grade["brief_rationale"].strip()
            ):
                raise ValueError(f"Grader returned an invalid schema for {review_id}")

            result = {
                "review_id": review_id,
                "model": review["model"],
                "question_index": review["question_index"],
                "manual_reasoning_valid": review["manual_reasoning_valid"],
                "grader_reasoning_valid": grade["reasoning_valid"],
                "brief_rationale": grade["brief_rationale"],
                "grader_model": GRADER_MODEL,
                "model_digest": model_info.digest,
                "grader_config_sha256": config_sha256,
                "total_duration_ns": response.total_duration,
            }
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            completed[review_id] = result
            print(
                f"Graded {len(completed)}/30: {review_id} "
                f"(valid={grade['reasoning_valid']})",
                flush=True,
            )

    return {
        "graded": len(completed),
        "model": GRADER_MODEL,
        "model_digest": model_info.digest,
        "output": str(OUTPUT_PATH.relative_to(ROOT)),
    }


if __name__ == "__main__":
    print(json.dumps(run_grader(), indent=2))
