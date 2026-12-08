import gc
from pathlib import Path
from typing import Any

import torch
from common import (
    ARTIFACTS_DIR,
    MODEL_ID,
    get_label_names,
    load_base_model,
    load_splits,
    load_tokenizer,
    save_json,
    score_dataset,
    select_few_shot_examples,
)

RESULTS_PATH = ARTIFACTS_DIR / "baseline_results.json"


def main() -> None:
    splits = load_splits()
    label_names = get_label_names(splits)
    tokenizer = load_tokenizer()
    model = load_base_model()
    model.eval()
    demonstrations = select_few_shot_examples(splits["train"], label_names)

    results: dict[str, Any] = {
        "model": MODEL_ID,
        "test_split_rows": len(splits["test"]),
        "few_shot_examples": demonstrations,
        "validation": {},
        "test": {},
    }
    configurations = (
        ("bare_prompt", ()),
        ("five_shot_prompt", demonstrations),
    )
    for split_name in ("validation", "test"):
        for configuration_name, examples in configurations:
            score = score_dataset(
                model,
                tokenizer,
                splits[split_name],
                label_names,
                demonstrations=examples,
                run_name=f"{split_name}/{configuration_name}",
            )
            results[split_name][configuration_name] = score
            save_json(RESULTS_PATH, results)
            print(
                f"{split_name}/{configuration_name}: "
                f"{score['correct']}/{score['total']} "
                f"({score['accuracy']:.3%}), "
                f"{score['prompt_tokens_per_request']:.1f} prompt tokens/request"
            )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print(f"Saved baseline metrics and predictions to {Path(RESULTS_PATH)}")


if __name__ == "__main__":
    main()
