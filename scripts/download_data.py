"""Stage 1 — Ingest.

Stream the Amazon Reviews 2023 dataset for one category and save a capped
raw parquet. Streaming means we never download the full (multi-GB) category
file — we pull rows until we hit `max_reviews`, then stop.

Usage:
    python scripts/download_data.py                     # uses config.yaml
    python scripts/download_data.py --category Electronics --max-reviews 100000
    python scripts/download_data.py --max-reviews 0     # 0/null => full category
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402


def download(category: str, max_reviews: int | None, repo: str) -> Path:
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit(
            "The 'datasets' package is required. Run: pip install -r requirements.txt"
        ) from e

    # Read the category's raw review jsonl DIRECTLY via the generic 'json'
    # builder. Bypasses the repo's loading script (unsupported in datasets>=4.0).
    url = f"hf://datasets/{repo}/raw/review_categories/{category}.jsonl"
    print(f"Streaming {url} ...")
    ds = load_dataset("json", data_files=url, split="train", streaming=True)

    rows: list[dict] = []
    limit = max_reviews if max_reviews else None
    bar = tqdm(ds, total=limit, unit="rev", desc=category)
    for i, row in enumerate(bar):
        rows.append(row)
        if limit and i + 1 >= limit:
            break

    df = pd.DataFrame(rows)
    out = config.data_path("raw") / f"{category}_reviews.parquet"
    df.to_parquet(out, index=False)
    print(f"\nSaved {len(df):,} reviews -> {out}")
    print(f"Columns: {list(df.columns)}")
    return out


def main() -> None:
    cfg = config.load_config()
    d = cfg["dataset"]
    ap = argparse.ArgumentParser(description="Download Amazon Reviews 2023 (one category).")
    ap.add_argument("--category", default=d["category"])
    ap.add_argument("--max-reviews", type=int, default=d["max_reviews"] or 0)
    ap.add_argument("--repo", default=d["hf_repo"])
    args = ap.parse_args()
    download(args.category, args.max_reviews or None, args.repo)


if __name__ == "__main__":
    main()
