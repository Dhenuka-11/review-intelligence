# Review Intelligence

**"Is this actually worth buying?"** — a review intelligence tool that turns hundreds of raw product reviews into a structured verdict: per-aspect sentiment, a grounded (snippet-cited) summary, and a trust score that flags likely fake reviews.

Star averages hide everything. *4.3 stars across 2,000 reviews* tells you nothing about **what** is good, **what** is bad, or **which** reviews to believe. This project fixes that.

## Why it's built this way

| Design choice | Reason |
|---|---|
| Aspect-level sentiment, not just positive/negative | "great battery, terrible support" is the useful answer; one score isn't |
| Grounded summary (every line is a real snippet) | no hallucinated praise — the summary is verifiable by construction |
| Time-aware train/test split | random splits leak; you must predict *newer* reviews from *older* ones |
| Baseline → strong model per track | the comparison is the portfolio signal — it shows judgment, not hype |
| Trust score is weak-supervised, and I say so | Amazon has no ground-truth "fake" label; honesty about that is the point |

## Quickstart

```bash
pip install -r requirements.txt

# stage 1 — stream a category (starts small; edit config.yaml for Electronics)
python scripts/download_data.py --category All_Beauty --max-reviews 50000

# stage 2 — clean -> interim parquet
python -m src.data.clean

# stage 6 — launch the demo
streamlit run app/streamlit_app.py
```

`config.yaml` is the single control panel — category, sample size, aspect taxonomy, split strategy all live there.

## Pipeline

```
ingest → clean+store → label+split → ┬ aspect sentiment ┐
                                     ├ grounded summary  ┼ aggregate+score → streamlit verdict
                                     └ fake detection    ┘
```

| Stage | File | Status |
|---|---|---|
| 1. Ingest | `scripts/download_data.py` | ✅ working (HF streaming, capped) |
| 2. Clean + store | `src/data/clean.py` | ✅ working + unit-tested |
| EDA | `notebooks/01_ingest_and_eda.py` | ✅ working |
| 4a. Aspect sentiment | `src/models/aspect_sentiment.py` | ✅ VADER baseline · ⬜ DistilBERT upgrade |
| 4b. Grounded summary | `src/models/summarize.py` | ✅ extractive baseline · ⬜ LLM upgrade |
| 4c. Fake detection | `src/models/fake_detect.py` | ✅ rule-based trust · ⬜ supervised model |
| 5. Aggregate | `src/aggregate.py` | ✅ working |
| 6. Streamlit | `app/streamlit_app.py` | ✅ working |

A thin slice already runs end-to-end today. The ⬜ items are the upgrades that turn each baseline into a portfolio result — each has a `TODO` sketch in its module.

## Roadmap (4–5 weeks, part-time)

- **Wk 1** — data pipeline + EDA (done: run it on your category)
- **Wk 2** — aspect sentiment: fine-tune DistilBERT, report per-aspect F1 vs baseline
- **Wk 3** — grounded summary: LLM layer with snippet citations + faithfulness metric
- **Wk 4** — fake detection: supervised model on YelpZip labels, tune for precision
- **Wk 5** — polish Streamlit, write results table + screenshots + limitations

## Layout

```
review-intelligence/
├── config.yaml            # single control panel
├── scripts/download_data.py
├── src/
│   ├── config.py
│   ├── data/clean.py
│   ├── models/{aspect_sentiment,summarize,fake_detect}.py
│   └── aggregate.py
├── notebooks/01_ingest_and_eda.py
├── app/streamlit_app.py
└── tests/test_clean.py
```

## Data

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab), streamed per-category from HuggingFace. Not committed — reproducible via the download script.

## Limitations (read before trusting the output)

- The trust score uses **weak signals**, not verified fake labels — treat it as a heuristic until the supervised model lands.
- The baseline sentiment is lexicon-based (VADER); it misses implicit sentiment like "lasts forever" — that gap is exactly what the transformer upgrade closes.
- English-only, single-category at a time.
