"""Stage 2 — Clean + store.

Takes the raw parquet and produces a clean, deduped, English-only interim
parquet ready for modeling. Pure pandas/regex — no heavy deps — so it's fast
and easy to unit-test.

Run:
    python -m src.data.clean
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

from src import config

_HTML_TAG = re.compile(r"<[^>]+>")
_MULTISPACE = re.compile(r"\s+")
# crude but dependency-free English gate: share of ascii-letter chars
_ASCII_LETTERS = re.compile(r"[a-zA-Z]")


def normalize_text(text: object) -> str:
    """Strip HTML, normalize unicode, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = _HTML_TAG.sub(" ", t)
    t = t.replace("&amp;", "&").replace("&quot;", '"').replace("&#34;", '"')
    t = _MULTISPACE.sub(" ", t).strip()
    return t


def looks_english(text: str, min_ratio: float = 0.6) -> bool:
    """Lightweight language gate: enough of the letters are ascii.

    Swap for `langdetect`/`fasttext` if you need real language ID; this keeps
    the dependency surface small for the starter pipeline.
    """
    if not text:
        return False
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    ascii_letters = sum(bool(_ASCII_LETTERS.match(c)) for c in letters)
    return ascii_letters / len(letters) >= min_ratio


def clean_frame(df: pd.DataFrame, min_chars: int = 20) -> pd.DataFrame:
    """Full cleaning pass. Returns a new frame; does not mutate input."""
    df = df.copy()

    # 1. normalize the text fields
    df["title"] = df.get("title", "").map(normalize_text)
    df["text"] = df.get("text", "").map(normalize_text)
    # combined field is what downstream models consume
    df["review"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).str.strip(". ").str.strip()

    # 2. drop empties / too-short
    df = df[df["text"].str.len() >= min_chars]

    # 3. english gate
    df = df[df["text"].map(looks_english)]

    # 4. dedupe exact-duplicate review text (keep first) — but remember the
    #    duplicate count, it's a fake-detection signal later
    dup_counts = df.groupby("text")["text"].transform("size")
    df["dup_count"] = dup_counts
    df = df.drop_duplicates(subset="text", keep="first")

    # 5. normalize types + a parsed timestamp
    if "timestamp" in df.columns:
        # HF stores ms since epoch
        df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    if "helpful_vote" in df.columns:
        df["helpful_vote"] = pd.to_numeric(df["helpful_vote"], errors="coerce").fillna(0).astype(int)
    if "verified_purchase" in df.columns:
        df["verified_purchase"] = df["verified_purchase"].astype("boolean")

    df = df.dropna(subset=["rating"]).reset_index(drop=True)
    return df


def run() -> None:
    cfg = config.load_config()
    src = config.raw_file()
    if not src.exists():
        raise SystemExit(f"Raw file not found: {src}\nRun scripts/download_data.py first.")

    raw = pd.read_parquet(src)
    print(f"Loaded {len(raw):,} raw reviews")

    clean = clean_frame(raw, min_chars=cfg["dataset"]["min_review_chars"])
    out = config.clean_file()
    clean.to_parquet(out, index=False)
    print(f"Kept {len(clean):,} clean reviews ({len(clean)/max(len(raw),1):.1%}) -> {out}")


if __name__ == "__main__":
    run()
