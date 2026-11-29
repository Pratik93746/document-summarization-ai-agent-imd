"""
train_summarizer.py — Fine-tune T5-small on a 5 000-example subset of
CNN/DailyMail (3.0.0) for 2 epochs using Seq2SeqTrainer.

Saves the fine-tuned model to ./models/summarizer.

Usage
-----
    python train_summarizer.py
"""

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
MODEL_NAME = "t5-small"
OUTPUT_DIR = "./models/summarizer"
TRAIN_SIZE = 5_000
VAL_SIZE = 500
MAX_INPUT_LEN = 512
MAX_TARGET_LEN = 128
BATCH_SIZE = 8
EPOCHS = 2
PREFIX = "summarize: "


def main() -> None:
    # ---- data --------------------------------------------------------
    print("Loading CNN/DailyMail dataset …")
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0")
    train_ds = ds["train"].select(range(TRAIN_SIZE))
    val_ds = ds["validation"].select(range(VAL_SIZE))

    # ---- tokeniser & model -------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # ---- preprocessing -----------------------------------------------
    def preprocess(examples):
        inputs = [PREFIX + article for article in examples["article"]]
        model_inputs = tokenizer(
            inputs,
            max_length=MAX_INPUT_LEN,
            truncation=True,
            padding="max_length",
        )
        labels = tokenizer(
            text_target=examples["highlights"],
            max_length=MAX_TARGET_LEN,
            truncation=True,
            padding="max_length",
        )
        # Replace pad-token ids with -100 so they are ignored by the loss
        label_ids = labels["input_ids"]
        label_ids = [
            [(tok if tok != tokenizer.pad_token_id else -100) for tok in ids]
            for ids in label_ids
        ]
        model_inputs["labels"] = label_ids
        return model_inputs

    print("Tokenising …")
    train_ds = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # ---- training args -----------------------------------------------
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=100,
        weight_decay=0.01,
        learning_rate=3e-4,
        logging_dir="./logs/summarizer",
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LEN,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        save_total_limit=2,
        report_to="none",
    )

    # ---- train -------------------------------------------------------
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    print(f"\n{'='*60}")
    print(f"Training {MODEL_NAME} on {TRAIN_SIZE} examples for {EPOCHS} epochs")
    print(f"{'='*60}\n")
    trainer.train()

    # ---- save --------------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\n✓ Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

