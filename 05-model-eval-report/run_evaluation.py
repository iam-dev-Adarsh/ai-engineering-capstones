from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import ollama
from evaluation import build_messages, is_correct_response, parse_final_number

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SAMPLE_PATH = DATA_DIR / "evaluation_sample.jsonl"
MANIFEST_PATH = ROOT / "artifacts" / "dataset_manifest.json"
OUTPUT_DIR = DATA_DIR / "responses"
DEFAULT_MODELS = ("llama3.2:3b", "qwen2.5:3b")
MODEL_OPTIONS = {
    "temperature": 0,
    "seed": 417,
    "top_p": 1,
    "num_ctx": 4096,
    "num_predict": 768,
}


def evaluation_config_sha256(model: str) -> str:
    config = {
        "model": model,
        "system_prompt": build_messages("")[0]["content"],
        "options": MODEL_OPTIONS,
    }
    serialized = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def model_slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model)


def get_model_metadata(client: ollama.Client, model: str) -> dict[str, Any]:
    listing = client.list()
    for item in listing.models:
        if item.name == model or item.model == model:
            return {
                "name": item.name,
                "digest": item.digest,
                "size_bytes": item.size,
                "parameter_size": item.details.parameter_size,
                "quantization": item.details.quantization_level,
            }
    raise RuntimeError(
        f"Model {model!r} is not available in Ollama. Pull it with `ollama pull {model}`."
    )


def load_existing(
    path: Path,
    model: str,
    digest: str,
    sample_sha256: str,
    config_sha256: str,
) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    existing: dict[int, dict[str, Any]] = {}
    for record in read_jsonl(path):
        if record["model"] != model or record["model_digest"] != digest:
            raise ValueError(
                f"{path} contains results from a different model digest; "
                "move the old file before starting a new run."
            )
        if record["sample_sha256"] != sample_sha256:
            raise ValueError(f"{path} was produced from a different sample")
        if record.get("evaluation_config_sha256") != config_sha256:
            raise ValueError(
                f"{path} was produced with a different prompt or sampling setup"
            )
        question_index = record["question_index"]
        if question_index in existing:
            raise ValueError(f"Duplicate question index {question_index} in {path}")
        existing[question_index] = record
    return existing


def run_model(
    client: ollama.Client,
    model: str,
    rows: list[dict[str, Any]],
    sample_sha256: str,
    limit: int | None,
) -> dict[str, Any]:
    metadata = get_model_metadata(client, model)
    output_path = OUTPUT_DIR / f"{model_slug(model)}.jsonl"
    config_sha256 = evaluation_config_sha256(model)
    completed = load_existing(
        output_path,
        model,
        metadata["digest"],
        sample_sha256,
        config_sha256,
    )
    selected_rows = rows[:limit] if limit is not None else rows
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with output_path.open("a", encoding="utf-8", newline="\n") as output:
        for question_index, row in enumerate(selected_rows):
            if question_index in completed:
                continue
            response = client.chat(
                model=model,
                messages=build_messages(row["question"]),
                options=MODEL_OPTIONS,
                keep_alive="10m",
            )
            if (
                response.total_duration is None
                or response.prompt_eval_count is None
                or response.eval_count is None
            ):
                raise RuntimeError(
                    f"Ollama omitted timing or token metadata for question "
                    f"{question_index}"
                )
            text = response.message.content or ""
            prediction = parse_final_number(text)
            record = {
                "question_index": question_index,
                "source_index": row["source_index"],
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "response": text,
                "predicted_answer": (
                    str(prediction) if prediction is not None else None
                ),
                "correct": is_correct_response(text, row["gold_answer"]),
                "model": model,
                "model_digest": metadata["digest"],
                "model_size_bytes": metadata["size_bytes"],
                "model_parameter_size": metadata["parameter_size"],
                "model_quantization": metadata["quantization"],
                "sample_sha256": sample_sha256,
                "evaluation_config_sha256": config_sha256,
                "temperature": MODEL_OPTIONS["temperature"],
                "seed": MODEL_OPTIONS["seed"],
                "total_duration_ns": response.total_duration,
                "prompt_tokens": response.prompt_eval_count,
                "completion_tokens": response.eval_count,
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            completed[question_index] = record
            print(
                f"{model}: {len(completed)}/{len(selected_rows)} "
                f"finished (q{question_index + 1}, correct={record['correct']})",
                flush=True,
            )

    missing = [index for index in range(len(selected_rows)) if index not in completed]
    if missing:
        raise RuntimeError(f"Incomplete evaluation for {model}; missing {missing}")
    selected_records = [completed[index] for index in range(len(selected_rows))]
    correct = sum(bool(record["correct"]) for record in selected_records)
    return {
        **metadata,
        "sample_sha256": sample_sha256,
        "question_count": len(selected_rows),
        "correct_count": correct,
        "accuracy": correct / len(selected_rows),
        "evaluation_config_sha256": config_sha256,
        "response_file": str(output_path.relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate local Ollama models on the fixed GSM8K sample."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Ollama model tags to evaluate in order.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional prefix size for a smoke run; the full run resumes later.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    if not SAMPLE_PATH.is_file() or not MANIFEST_PATH.is_file():
        raise FileNotFoundError("Run prepare_data.py before evaluating models")
    rows = read_jsonl(SAMPLE_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sample_sha256 = hashlib.sha256(SAMPLE_PATH.read_bytes()).hexdigest()
    if sample_sha256 != manifest["sample_sha256"]:
        raise ValueError("Evaluation sample hash does not match the manifest")
    if len(rows) != manifest["sample_size"]:
        raise ValueError("Sample row count does not match the manifest")

    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    client = ollama.Client(host=host)
    results = [
        run_model(client, model, rows, sample_sha256, args.limit)
        for model in args.models
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
