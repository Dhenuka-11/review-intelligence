"""Load config.yaml once and expose typed accessors + resolved paths."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

# Project root = two levels up from this file (src/config.py -> repo root)
ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def data_path(kind: str) -> Path:
    """kind in {'raw','interim','processed'} -> absolute Path, created if missing."""
    cfg = load_config()
    p = ROOT / cfg["paths"][kind]
    p.mkdir(parents=True, exist_ok=True)
    return p


def category() -> str:
    return load_config()["dataset"]["category"]


def raw_file() -> Path:
    """Canonical location for the downloaded raw parquet for the active category."""
    return data_path("raw") / f"{category()}_reviews.parquet"


def clean_file() -> Path:
    return data_path("interim") / f"{category()}_clean.parquet"
