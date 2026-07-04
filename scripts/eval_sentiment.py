"""Compare VADER vs DistilBERT for aspect sentiment.

Proxy label: for reviews mentioning exactly ONE aspect, the star rating labels
that aspect's sentiment. Caveat for the writeup: stars label OVERALL sentiment,
so this measures agreement with the reviewer's rating, not gold aspect labels —
but both models are judged identically, and it surfaces concrete lexicon failures.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.models.aspect_sentiment import (  # noqa: E402
    BaselineAspectSentiment,
    TransformerAspectSentiment,
    aspects_for,
    split_sentences,
)

LABELS = ["negative", "neutral", "positive"]


def star_label(rating: float) -> int:
    return 0 if rating <= 2 else (1 if rating == 3 else 2)


def to_class(score: float, band: float = 0.05) -> int:
    return 0 if score < -band else (2 if score > band else 1)


def build_eval_set(df, aspects, n, seed):
    rows = []
    for _, r in df.iterrows():
        hits = set()
        for sent in split_sentences(r["review"]):
            hits.update(aspects_for(sent, aspects))
        if len(hits) == 1:
            rows.append({"review": r["review"], "aspect": next(iter(hits)),
                         "label": star_label(r["rating"])})
    ev = pd.DataFrame(rows)
    parts = [ev[ev["label"] == c].sample(min((ev["label"] == c).sum(), n // 3),
             random_state=seed) for c in (0, 1, 2)]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def predict(model, review, aspect):
    s = model.score_review(review)
    if aspect not in s.scores:
        return 1
    return to_class(s.scores[aspect])


def report(name, y_true, y_pred):
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")
    print(f"\n=== {name} ===")
    print(f"accuracy {acc:.3f} | macro-F1 {mf1:.3f}")
    print(classification_report(y_true, y_pred, target_names=LABELS,
                                labels=[0, 1, 2], zero_division=0, digits=3))
    return mf1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    args = ap.parse_args()

    cfg = config.load_config()
    seed = cfg.get("seed", 42)
    df = pd.read_parquet(config.clean_file())
    ev = build_eval_set(df, cfg["aspects"], args.n, seed)
    print(f"Eval set: {len(ev)} single-aspect reviews")
    print(ev["label"].value_counts().rename(index=dict(enumerate(LABELS))).to_string())

    vader = BaselineAspectSentiment()
    bert = TransformerAspectSentiment()

    y_true = ev["label"].tolist()
    v_pred = [predict(vader, r.review, r.aspect) for r in ev.itertuples()]
    b_pred = [predict(bert, r.review, r.aspect) for r in ev.itertuples()]

    v_f1 = report("VADER (lexicon baseline)", y_true, v_pred)
    b_f1 = report("DistilBERT (fine-tuned)", y_true, b_pred)
    print(f"\n>>> macro-F1: VADER {v_f1:.3f}  ->  DistilBERT {b_f1:.3f}  (+{b_f1 - v_f1:.3f})")

    print("\nExamples DistilBERT fixed (VADER wrong -> DistilBERT right):")
    shown = 0
    for r, vp, bp in zip(ev.itertuples(), v_pred, b_pred):
        if bp == r.label and vp != r.label:
            print(f"  [{r.aspect}] true={LABELS[r.label]} vader={LABELS[vp]} bert={LABELS[bp]}")
            print(f"    {r.review[:90]!r}")
            shown += 1
        if shown >= 5:
            break


if __name__ == "__main__":
    main()
