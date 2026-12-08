from __future__ import annotations

import csv
import hashlib
import json
import random
import urllib.request
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SOURCE_REVISION = "430d1a89bd93bd1fa23c16f29dd53e73f0087443"
SOURCE_FILENAME = (
    "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
SOURCE_URL = (
    "https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset/resolve/"
    f"{SOURCE_REVISION}/{SOURCE_FILENAME}?download=true"
)
SOURCE_SHA256 = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"
SEED = 417
PLACEHOLDER = "{{Order Number}}"


def fetch_dataset(destination: Path = DATA_DIR / SOURCE_FILENAME) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest == SOURCE_SHA256:
            return digest

    request = urllib.request.Request(
        SOURCE_URL,
        headers={"User-Agent": "ai-engineering-capstone/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(
            f"Dataset checksum mismatch: expected {SOURCE_SHA256}, got {digest}"
        )
    destination.write_bytes(content)
    return digest


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        required = {"instruction", "category", "intent", "response"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

        rows: list[dict[str, Any]] = []
        for source_row, raw in enumerate(reader, start=2):
            instruction = raw["instruction"].strip()
            intent = raw["intent"].strip()
            if not instruction or not intent:
                continue
            order_number = (
                f"ORD-{source_row:05d}" if PLACEHOLDER in instruction else None
            )
            response = raw["response"].replace(PLACEHOLDER, order_number or "")
            rows.append(
                {
                    "source_row": source_row,
                    "category": raw["category"].strip(),
                    "intent": intent,
                    "instruction": instruction.replace(
                        PLACEHOLDER, order_number or ""
                    ),
                    "response": " ".join(response.split()),
                    "order_number": order_number,
                }
            )
    return rows


def split_rows(
    rows: list[dict[str, Any]], seed: int = SEED
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    by_intent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_intent[row["intent"]].append(row)

    intents = sorted(by_intent)
    if len(intents) != 27:
        raise ValueError(f"Expected 27 intents, found {len(intents)}")
    if any(len(by_intent[intent]) < 4 for intent in intents):
        raise ValueError("Each intent needs at least four source examples")

    rng = random.Random(seed)
    four_example_intents = set(rng.sample(intents, 19))
    three_example_intents = [i for i in intents if i not in four_example_intents]
    tune_heavy_intents = set(rng.sample(three_example_intents, 4))

    tuning: list[dict[str, Any]] = []
    testing: list[dict[str, Any]] = []
    quotas: dict[str, int] = {}
    for intent in intents:
        class_rng = random.Random(seed + zlib.crc32(intent.encode("utf-8")))
        candidates = list(by_intent[intent])
        class_rng.shuffle(candidates)
        quota = 4 if intent in four_example_intents else 3
        tune_count = 2 if quota == 4 or intent in tune_heavy_intents else 1
        quotas[intent] = quota
        tuning.extend(candidates[:tune_count])
        testing.extend(candidates[tune_count:quota])

    random.Random(seed + 1).shuffle(tuning)
    random.Random(seed + 2).shuffle(testing)
    if len(tuning) != 50 or len(testing) != 50:
        raise AssertionError("Stratified split must contain 50 tune and 50 test rows")
    return tuning, testing, quotas


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_data() -> dict[str, Any]:
    dataset_hash = fetch_dataset()
    source_path = DATA_DIR / SOURCE_FILENAME
    rows = load_rows(source_path)
    tuning, testing, quotas = split_rows(rows)

    write_jsonl(DATA_DIR / "tune.jsonl", tuning)
    write_jsonl(DATA_DIR / "test.jsonl", testing)
    all_intents = sorted({row["intent"] for row in rows})
    manifest = {
        "dataset": "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        "revision": SOURCE_REVISION,
        "source_filename": SOURCE_FILENAME,
        "source_sha256": dataset_hash,
        "source_rows": len(rows),
        "seed": SEED,
        "sample_rows": 100,
        "tune_rows": len(tuning),
        "test_rows": len(testing),
        "intents": all_intents,
        "intent_count": len(all_intents),
        "sample_quota_by_intent": quotas,
        "tune_intent_counts": dict(sorted(Counter(r["intent"] for r in tuning).items())),
        "test_intent_counts": dict(sorted(Counter(r["intent"] for r in testing).items())),
        "tune_order_numbers": sum(bool(r["order_number"]) for r in tuning),
        "test_order_numbers": sum(bool(r["order_number"]) for r in testing),
        "split_overlap": sorted(
            set(r["source_row"] for r in tuning)
            & set(r["source_row"] for r in testing)
        ),
    }
    (DATA_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(prepare_data(), indent=2))
