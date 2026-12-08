from pathlib import Path

from datasets import DatasetDict, load_dataset

raw = load_dataset("PolyAI/banking77")

train_partition = raw["train"].train_test_split(
    test_size=2_000,
    seed=42,
    stratify_by_column="label",
)
train_rows = train_partition["test"]
remaining_train = train_partition["train"]

validation_rows = remaining_train.train_test_split(
    test_size=200,
    seed=43,
    stratify_by_column="label",
)["test"]

test_rows = raw["test"].train_test_split(
    test_size=200,
    seed=44,
    stratify_by_column="label",
)["test"]

splits = DatasetDict(
    {
        "train": train_rows,
        "validation": validation_rows,
        "test": test_rows,
    }
)

Path("data").mkdir(exist_ok=True)
splits.save_to_disk("data/banking77-splits")

intent_count = len(raw["train"].features["label"].names)
for split_name, split in splits.items():
    label_count = len(set(split["label"]))
    print(f"{split_name}: {len(split)} rows; {label_count}/{intent_count} intents")
