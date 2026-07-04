"""Stage 5 — Aggregate + score.

Turn three models into one product verdict:
  1. score trust per review, drop/down-weight low-trust ones
  2. per-aspect sentiment, weighted by helpfulness * trust
  3. grounded summary from the surviving reviews
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src import config

from src.models.aspect_sentiment import get_aspect_model
from src.models.fake_detect import trust_score
from src.models.summarize import extractive_summary
from src.models.llm_summary import grounded_summary


@dataclass
class ProductVerdict:
    parent_asin: str
    n_reviews: int
    trust: float
    aspects: dict[str, float] = field(default_factory=dict)
    summary: list[tuple[str, str]] = field(default_factory=list)


def verdict_for_product(df: pd.DataFrame, asin: str, trust_floor: float = 0.4) -> ProductVerdict:
    prod = df[df["parent_asin"] == asin].copy()
    if prod.empty:
        raise ValueError(f"No reviews for {asin}")

    prod["trust"] = trust_score(prod)
    used = prod[prod["trust"] >= trust_floor]
    if used.empty:
        used = prod.sort_values("trust", ascending=False).head(max(3, len(prod) // 5))

    used = used.assign(weight=(used.get("helpful_vote", 0) + 1) * used["trust"])

    model = get_aspect_model()
    agg: dict[str, list[tuple[float, float]]] = {}
    for _, row in used.iterrows():
        s = model.score_review(row["review"])
        for aspect, val in s.scores.items():
            agg.setdefault(aspect, []).append((val, row["weight"]))

    aspects = {
        a: sum(v * w for v, w in pairs) / sum(w for _, w in pairs)
        for a, pairs in agg.items() if pairs
    }
    review_list = used["review"].tolist()
    if config.load_config().get("summary", {}).get("backend") == "llm":
        summary = grounded_summary(review_list).lines
    else:
        summary = extractive_summary(review_list).lines

    return ProductVerdict(
        parent_asin=asin,
        n_reviews=len(used),
        trust=float(used["trust"].mean()),
        aspects=aspects,
        summary=summary,
    )


if __name__ == "__main__":
    from src import config
    df = pd.read_parquet(config.clean_file())
    top = df["parent_asin"].value_counts().idxmax()
    v = verdict_for_product(df, top)
    print(f"Product {v.parent_asin}: {v.n_reviews} reviews, trust {v.trust:.2f}")
    for a, val in v.aspects.items():
        print(f"  {a:10s} {val:+.2f}")
    print("Summary:")
    for aspect, snip in v.summary:
        print(f"  [{aspect}] {snip}")
