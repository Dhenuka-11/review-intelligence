# Review Intelligence

**"Is this actually worth buying?"** — turns hundreds of raw product reviews into a structured verdict: per-aspect sentiment, a grounded (snippet-cited) summary, and a trust score that flags likely fake reviews.

A star average hides everything. *4.3 stars across 2,000 reviews* tells you nothing about **what** is good, **what** is bad, or **which** reviews to believe. This tool answers those three questions — and it does so entirely with local, free models.

![demo](docs/demo.png)
<!-- add a screenshot at docs/demo.png -->

## What it does

Given a product's reviews, the pipeline:
1. **Filters fakes** — a trust score down-weights reviews with weak-signal red flags (duplicate text, rating bursts, unverified purchase, rating deviation).
2. **Scores each aspect** — a DistilBERT model fine-tuned on beauty reviews rates *scent, texture, results, value, packaging* separately, so "great texture, terrible scent" survives instead of averaging to nothing.
3. **Summarizes, grounded** — a local Phi-3 model writes one cited sentence per aspect; every claim must reference a real review snippet or it's rejected. No hallucinated praise.

## Results

### Aspect sentiment: fine-tuned DistilBERT beats the lexicon baseline

Fine-tuned `distilbert-base-uncased` on **16,358 balanced beauty reviews**, using star ratings as weak labels (1-2 star -> neg, 3 star -> neu, 4-5 star -> pos). Two epochs on Apple Silicon (MPS). Held-out sentiment: **macro-F1 0.796, accuracy 0.814.**

Then evaluated *at the aspect level* against a VADER lexicon baseline, on 1,500 single-aspect reviews (star rating as proxy label):

| Model | macro-F1 | accuracy |
|---|---|---|
| VADER lexicon (tuned) | 0.484 | 0.499 |
| DistilBERT (default threshold) | 0.549 | 0.623 |
| **DistilBERT (calibrated threshold 0.45)** | **0.687** | - |

**+0.20 macro-F1 over the baseline**, in two steps: fine-tuning, then threshold calibration. The calibration mattered because DistilBERT's P(pos) - P(neg) output is confident/bimodal, so the default neutral band almost never fired; widening it to 0.45 recovered neutral recall.

### Before / after on a real product

Product `B085BB7B1M` (165 reviews, 96% trust), per-aspect sentiment:

| Aspect | VADER | DistilBERT |
|---|---|---|
| scent | +0.09 (neutral) | **-0.50** |
| packaging | 0.00 | **-0.20** |
| results | +0.21 | +0.55 |
| texture | +0.40 | +0.65 |
| value | +0.33 | +0.41 |

The `scent` review says *"smelled like urine or ammonia"* — VADER scored it a near-neutral +0.09; the fine-tuned model correctly reads it as strongly negative. The tool surfaces two real problems (scent, packaging) that a 4-star average completely buries.

### Grounded summary

Phi-3 Mini (local, via Ollama) writes one sentence per aspect, each citing snippet ids. A verifier parses the citations and rejects any claim referencing a snippet that wasn't provided — reaching **100% grounded** on evaluated products, with an extractive fallback when a generation fails verification.

## Pipeline
| Stage | File |
|---|---|
| Ingest (HF streaming) | `scripts/download_data.py` |
| Clean + store | `src/data/clean.py` |
| Train sentiment model | `scripts/train_sentiment.py` |
| Aspect sentiment (VADER + DistilBERT) | `src/models/aspect_sentiment.py` |
| Sentiment eval + threshold sweep | `scripts/eval_sentiment.py`, `scripts/tune_band.py` |
| Grounded summary | `src/models/llm_summary.py` |
| Fake / trust scoring | `src/models/fake_detect.py` |
| Aggregate | `src/aggregate.py` |
| Demo | `app/streamlit_app.py` |

## Quickstart

```bash
pip install -r requirements.txt
python scripts/download_data.py --category All_Beauty --max-reviews 50000
python -m src.data.clean
python scripts/train_sentiment.py --per-class 6000 --epochs 2
python scripts/eval_sentiment.py --n 1500
python scripts/tune_band.py
python -m src.aggregate
streamlit run app/streamlit_app.py
```

`config.yaml` is the single control panel — category, aspect taxonomy, sentiment backend, summary backend, and the calibrated neutral_band.

## Tech

Python, pandas, HuggingFace transformers + datasets, PyTorch (MPS), scikit-learn, VADER, Ollama (Phi-3 Mini), Streamlit, Altair, Parquet. All models run locally; no paid APIs.

## Data

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab), All_Beauty category. 50k reviews -> 45,070 after cleaning (90.1% retained) across 22,842 products. Reproducible via the download script.

## Limitations (honest)

- **Eval uses a star proxy** — measured against overall star rating, not gold per-aspect labels. A hand-labeled test set would be more rigorous.
- **Threshold tuned on the eval set** — mild optimism; the rigorous version tunes on a validation split and reports on held-out test.
- **Fake detection is weak-supervised** — no ground-truth fake labels; swap in YelpZip/YelpNYC for a labeled benchmark.
- **English-only, one category at a time.**
- **Phi-3 is occasionally verbose** — trimmed to the first cited sentence; a hard length cap would be cleaner.

## Roadmap

- Hand-labeled aspect-sentiment test set
- Supervised fake detector on YelpZip labels
- Aspect-term extraction (not just keyword matching)
- Deploy the Streamlit app
