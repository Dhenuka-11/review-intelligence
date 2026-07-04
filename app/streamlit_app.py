"""Stage 6 — Streamlit verdict UI.

Run:
    streamlit run app/streamlit_app.py

Pick a product with enough reviews -> see per-aspect sentiment, a grounded
summary with real snippets, and the trust score with flagged reviews.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config                         # noqa: E402
from src.aggregate import verdict_for_product  # noqa: E402
from src.models.fake_detect import trust_score  # noqa: E402


@st.cache_data
def load_clean() -> pd.DataFrame:
    path = config.clean_file()
    if not path.exists():
        st.stop()
    return pd.read_parquet(path)


st.set_page_config(page_title="Review Intelligence", layout="wide")
st.title("Is this actually worth buying?")

df = load_clean()

# products with enough reviews to say something meaningful
counts = df["parent_asin"].value_counts()
choices = counts[counts >= 10].index.tolist()
if not choices:
    st.warning("No products with >=10 reviews in this slice. Increase max_reviews and re-run.")
    st.stop()

asin = st.selectbox("Pick a product", choices, format_func=lambda a: f"{a}  ({counts[a]} reviews)")

if asin:
    v = verdict_for_product(df, asin)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Per-aspect sentiment")
        if v.aspects:
            chart_df = pd.DataFrame(
                {"aspect": list(v.aspects), "sentiment": list(v.aspects.values())}
            )
            st.bar_chart(chart_df.set_index("aspect"))
        else:
            st.caption("No aspect mentions found for this product.")

        st.metric("Trust score", f"{v.trust:.0%}", help="Higher = fewer fake-review signals")
        st.caption(f"Based on {v.n_reviews} reviews after filtering.")

    with c2:
        st.subheader("What people actually say")
        for aspect, snippet in v.summary:
            st.markdown(f"**{aspect}** — {snippet}")

    with st.expander("Flagged reviews (low trust)"):
        prod = df[df["parent_asin"] == asin].copy()
        prod["trust"] = trust_score(prod)
        flagged = prod[prod["trust"] < 0.6].sort_values("trust")
        st.caption(f"{len(flagged)} of {len(prod)} reviews flagged.")
        st.dataframe(
            flagged[["rating", "trust", "text"]].head(20),
            use_container_width=True,
            hide_index=True,
        )
