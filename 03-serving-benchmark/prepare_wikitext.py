from pathlib import Path

from datasets import load_dataset

DATASET_ID = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_CONFIG = "wikitext-2-raw-v1"
SPLIT = "test"
EXPECTED_ROWS = 4_358
OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / DATASET_CONFIG
    / "test.txt"
)


def main() -> None:
    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=SPLIT,
        revision=DATASET_REVISION,
    )
    if len(dataset) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} WikiText-2 test rows, got {len(dataset)}."
        )

    text = "\n".join(str(row["text"]) for row in dataset) + "\n"
    if not text.strip():
        raise ValueError("The WikiText-2 test split produced an empty text file.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(text, encoding="utf-8")
    print(
        f"Saved {len(dataset)} rows ({OUTPUT_PATH.stat().st_size:,} bytes) "
        f"to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
