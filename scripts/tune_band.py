"""Calibrate the neutral band for the continuous sentiment score.

DistilBERT outputs P(pos)-P(neg), which is confident/bimodal, so the default
+/-0.05 neutral band almost never fires. Sweep the band width and report the
macro-F1-optimal threshold. Scores each review ONCE, then sweeps cheaply.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.models.aspect_sentiment import (  # noqa: E402
    BaselineAspectSentiment,
    TransformerAspectSentiment,
)
from scripts.eval_sentiment import build_eval_set, LABELS  # noqa: E402


def raw_score(model, review, aspect):
    s = model.score_review(review)
    return s.scores.get(aspect, 0.0)


def classify(scores, band):
    return np.where(scores < -band, 0, np.where(scores > band, 2, 1))


def sweep(name, scores, y_true):
    from sklearn.metrics import f1_score
    best_band, best_f1 = 0.05, -1.0
    for band in np.arange(0.0, 0.95, 0.05):
        f1 = f1_score(y_true, classify(scores, band), average="macro")
        if f1 > best_f1:
            best_band, best_f1 = band, f1
    default_f1 = f1_score(y_true, classify(scores, 0.05), average="macro")
    print(f"{name:12s} default(0.05) macro-F1 {default_f1:.3f}  ->  "
          f"best band {best_band:.2f} macro-F1 {best_f1:.3f}")
    return best_band, best_f1


def main():
    cfg = config.load_config()
    seed = cfg.get("seed", 42)
    df = pd.read_parquet(config.clean_file())
    ev = build_eval_set(df, cfg["aspects"], 1500, seed)
    y_true = np.array(ev["label"].tolist())
    print(f"Eval set: {len(ev)} single-aspect reviews\n")

    vader = BaselineAspectSentiment()
    bert = TransformerAspectSentiment()

    v_scores = np.array([raw_score(vader, r.review, r.aspect) for r in ev.itertuples()])
    b_scores = np.array([raw_score(bert, r.review, r.aspect) for r in ev.itertuples()])

    print("Sweeping neutral band [0.00 .. 0.90]:")
    sweep("VADER", v_scores, y_true)
    bb, _ = sweep("DistilBERT", b_scores, y_true)

    print(f"\nSet sentiment.neutral_band: {bb:.2f} in config.yaml to use the tuned value.")


if __name__ == "__main__":
    main()
