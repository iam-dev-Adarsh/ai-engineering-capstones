from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
DATASET_ID = "openai/gsm8k"
DATASET_CONFIG = "main"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
DATASET_SPLIT = "test"
EXPECTED_SPLIT_SIZE = 1319
SAMPLE_SIZE = 200
SEED = 417


def extract_gold_answer(answer: str) -> str:
    marker = "####"
    if marker not in answer:
        raise ValueError("GSM8K answer is missing its final-answer marker")
    gold_answer = answer.rsplit(marker, maxsplit=1)[1].strip()
    if not gold_answer:
        raise ValueError("GSM8K answer has an empty final answer")
    return gold_answer


def write_sample(rows: list[dict[str, Any]], destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            )
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def prepare_data() -> dict[str, Any]:
    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
    )
    if len(dataset) != EXPECTED_SPLIT_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_SPLIT_SIZE} test questions, found {len(dataset)}"
        )

    indices = sorted(random.Random(SEED).sample(range(len(dataset)), SAMPLE_SIZE))
    sample: list[dict[str, Any]] = []
    for source_index in indices:
        source_row = dataset[source_index]
        question = str(source_row["question"]).strip()
        answer = str(source_row["answer"]).strip()
        if not question or not answer:
            raise ValueError(f"Empty question or answer at source index {source_index}")
        sample.append(
            {
                "source_index": source_index,
                "question": question,
                "answer": answer,
                "gold_answer": extract_gold_answer(answer),
            }
        )

    sample_path = DATA_DIR / "evaluation_sample.jsonl"
    sample_sha256 = write_sample(sample, sample_path)
    manifest = {
        "dataset": DATASET_ID,
        "config": DATASET_CONFIG,
        "revision": DATASET_REVISION,
        "split": DATASET_SPLIT,
        "source_split_size": len(dataset),
        "sample_size": len(sample),
        "seed": SEED,
        "source_indices": indices,
        "sample_sha256": sample_sha256,
        "success_measure": "strict exact numeric-answer accuracy",
        "decision_rule": (
            "higher accuracy wins only if the two-sided paired sign test "
            "on discordant outcomes has p < 0.05; otherwise no clear winner"
        ),
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(prepare_data(), indent=2))
