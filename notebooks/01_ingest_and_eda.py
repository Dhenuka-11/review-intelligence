# %% [markdown]
# # 01 — Ingest & EDA
# Run stages 1–2, then look at the data before modeling.
# Open in Jupyter/VS Code (the `# %%` markers make cells), or run top-to-bottom.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parents[0] if Path.cwd().name == "notebooks" else Path.cwd()))

import pandas as pd
import matplotlib.pyplot as plt  # noqa: E402  (add to requirements if you want plots)

from src import config
from src.data.clean import clean_frame

# %% [markdown]
# ## Load the clean frame
# (Run `python scripts/download_data.py` then `python -m src.data.clean` first,
# or load raw and clean inline as below.)

# %%
raw_path = config.raw_file()
if config.clean_file().exists():
    df = pd.read_parquet(config.clean_file())
elif raw_path.exists():
    df = clean_frame(pd.read_parquet(raw_path), min_chars=config.load_config()["dataset"]["min_review_chars"])
else:
    raise SystemExit("Download the data first: python scripts/download_data.py")

print(f"{len(df):,} reviews, {df['parent_asin'].nunique():,} products")
df.head(3)

# %% [markdown]
# ## Rating distribution
# Reviews skew heavily 5-star — note this; it justifies the time-aware split and
# affects how you read the sentiment output.

# %%
print(df["rating"].value_counts().sort_index())

# %% [markdown]
# ## Review length & reviews-per-product

# %%
df["len"] = df["text"].str.len()
print(df["len"].describe())
print("\nreviews per product:")
print(df["parent_asin"].value_counts().describe())

# %% [markdown]
# ## Verified vs unverified, helpful votes

# %%
if "verified_purchase" in df.columns:
    print(df["verified_purchase"].value_counts(dropna=False))
if "helpful_vote" in df.columns:
    print("\nhelpful votes:")
    print(df["helpful_vote"].describe())

# %% [markdown]
# ## Sanity-check the aspect baseline on a few reviews

# %%
from src.models.aspect_sentiment import BaselineAspectSentiment

model = BaselineAspectSentiment()
for r in df["review"].head(5):
    s = model.score_review(r)
    print(r[:80], "->", {k: round(v, 2) for k, v in s.scores.items()})
