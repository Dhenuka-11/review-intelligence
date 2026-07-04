"""Stage 4a upgrade — fine-tune DistilBERT for sentiment on beauty reviews.

Weak supervision: star rating -> label. 1-2* = negative, 3* = neutral,
4-5* = positive. Classes are balanced so the model learns negative/neutral
signal instead of always guessing positive.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

LABELS = ["negative", "neutral", "positive"]


def star_to_label(rating: float) -> int:
    if rating <= 2:
        return 0
    if rating == 3:
        return 1
    return 2


def build_dataset(df: pd.DataFrame, per_class: int, seed: int):
    df = df.copy()
    df["label"] = df["rating"].map(star_to_label)
    parts = []
    for lbl in (0, 1, 2):
        sub = df[df["label"] == lbl]
        parts.append(sub.sample(min(len(sub), per_class), random_state=seed))
    balanced = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    return balanced[["review", "label"]]


def compute_metrics(eval_pred):
    from sklearn.metrics import accuracy_score, f1_score
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=6000)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    import torch  # noqa: F401  (initializes torch/MPS backend)
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    cfg = config.load_config()
    seed = cfg.get("seed", 42)

    clean = pd.read_parquet(config.clean_file())
    data = build_dataset(clean, args.per_class, seed)
    print(f"Balanced training pool: {len(data):,} rows")
    print(data["label"].value_counts().rename(index=dict(enumerate(LABELS))).to_string())

    ds = Dataset.from_pandas(data, preserve_index=False)
    ds = ds.train_test_split(test_size=0.15, seed=seed)

    tok = AutoTokenizer.from_pretrained(args.model)

    def tokenize(batch):
        return tok(batch["review"], truncation=True, max_length=args.max_len)

    ds = ds.map(tokenize, batched=True, remove_columns=["review"])
    collator = DataCollatorWithPadding(tokenizer=tok)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=3,
        id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)},
    )

    out_dir = config.ROOT / "models" / "distilbert-sentiment"
    targs = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
        report_to="none",
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        data_collator=collator,
        processing_class=tok,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("\nFinal eval:", {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})

    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    print(f"\nSaved model -> {out_dir}")


if __name__ == "__main__":
    main()
