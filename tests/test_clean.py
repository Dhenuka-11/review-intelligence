"""Unit tests for stage 2 cleaning. Run: pytest -q"""
import pandas as pd

from src.data.clean import clean_frame, looks_english, normalize_text


def test_normalize_strips_html_and_whitespace():
    assert normalize_text("<b>Great</b>   product\n\n") == "Great product"
    assert normalize_text(None) == ""
    assert normalize_text("A &amp; B") == "A & B"


def test_looks_english():
    assert looks_english("this is a normal english review")
    assert not looks_english("这是一条中文评论完全不是英文的内容")
    assert not looks_english("")


def test_clean_frame_drops_short_and_dupes():
    df = pd.DataFrame({
        "title": ["Nice", "Bad", "Nice", "x"],
        "text": [
            "This is a genuinely useful long review about quality.",
            "This is a genuinely useful long review about quality.",  # exact dup
            "Another totally different review that is also long enough.",
            "too short",                                              # below min_chars
        ],
        "rating": [5.0, 5.0, 4.0, 1.0],
        "timestamp": [1_600_000_000_000] * 4,
        "parent_asin": ["A", "A", "B", "C"],
        "verified_purchase": [True, True, False, True],
        "helpful_vote": [3, 0, 1, 0],
    })
    out = clean_frame(df, min_chars=20)
    # the dup and the too-short row are removed -> 2 rows
    assert len(out) == 2
    # duplicate count is preserved as a signal
    assert out["dup_count"].max() == 2
    # combined review field exists and is non-empty
    assert (out["review"].str.len() > 0).all()
    # timestamp parsed
    assert "ts" in out.columns and out["ts"].notna().all()
