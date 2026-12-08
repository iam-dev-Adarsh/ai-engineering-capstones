import gc
from typing import Any

import torch
from common import (
    ARTIFACTS_DIR,
    CHECKPOINT_DIR,
    build_prompt_completion,
    get_label_names,
    load_base_model,
    load_splits,
    load_tokenizer,
    save_json,
)
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"


def build_training_dataset(split: Any, label_names: list[str]) -> Dataset:
    examples = [
        build_prompt_completion(
            str(row["text"]),
            label_names[int(row["label"])],
            label_names,
        )
        for row in split
    ]
    return Dataset.from_list(examples)


def main() -> None:
    existing_checkpoints = list(CHECKPOINT_DIR.glob("checkpoint-*"))
    if existing_checkpoints:
        raise FileExistsError(
            f"Training checkpoints already exist in {CHECKPOINT_DIR}. "
            "Run evaluate_adapter.py or move the existing checkpoints before retraining."
        )

    splits = load_splits()
    label_names = get_label_names(splits)
    tokenizer = load_tokenizer()
    train_dataset = build_training_dataset(splits["train"], label_names)
    validation_dataset = build_training_dataset(splits["validation"], label_names)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else None
    model = load_base_model(dtype=model_dtype)
    model.config.use_cache = False
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    training_args = SFTConfig(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        warmup_steps=10,
        weight_decay=0.01,
        logging_strategy="steps",
        logging_steps=25,
        logging_first_step=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        max_length=640,
        completion_only_loss=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        fp16=torch.cuda.is_available() and not use_bf16,
        bf16=use_bf16,
        optim="adamw_torch",
        dataloader_num_workers=0,
        eval_accumulation_steps=8,
        report_to="none",
        seed=42,
        data_seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainer.train()
    trainer.save_state()
    save_json(HISTORY_PATH, trainer.state.log_history)
    print(f"Saved training and validation loss history to {HISTORY_PATH}")
    print(f"Epoch checkpoints are in {CHECKPOINT_DIR}")

    del trainer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
