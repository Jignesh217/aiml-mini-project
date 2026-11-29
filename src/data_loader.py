"""Part A -- data collection / loading and raw-data profiling.

The dataset is UCI Machine Learning Repository ID 697,
"Predict Students' Dropout and Academic Success" (Realinho et al., 2021),
4 424 students enrolled in a Portuguese higher-education institution,
36 predictive attributes + 3-class target.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config


def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    """Read the semicolon-separated raw file and normalise column names."""
    path = Path(path) if path else config.DATA_RAW / "data.csv"
    df = pd.read_csv(path, sep=";")
    # The UCI export has a trailing tab inside one header name.
    df.columns = [c.strip() for c in df.columns]
    # Keep only the modelling columns, drop anything configured as leakage.
    df = df.drop(columns=[c for c in config.DROP_COLUMNS if c in df.columns])
    return df


def dataset_card(df: pd.DataFrame) -> dict:
    """Structured facts used in the report (shape, dtypes, target balance)."""
    n_rows, n_cols = df.shape
    target_counts = df[config.TARGET].value_counts().reindex(config.TARGET_ORDER)
    card = {
        "n_rows": int(n_rows),
        "n_columns": int(n_cols),
        "n_features": int(n_cols - 1),
        "n_numeric": int(df.drop(columns=[config.TARGET]).select_dtypes("number").shape[1]),
        "n_missing_cells": int(df.isna().sum().sum()),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "target_counts": {k: int(v) for k, v in target_counts.items()},
        "target_share": {k: round(float(v) / n_rows, 4) for k, v in target_counts.items()},
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 3),
        "features": [
            {
                "name": c,
                "dtype": str(df[c].dtype),
                "n_unique": int(df[c].nunique()),
                "min": (None if not pd.api.types.is_numeric_dtype(df[c]) else float(df[c].min())),
                "max": (None if not pd.api.types.is_numeric_dtype(df[c]) else float(df[c].max())),
                "missing": int(df[c].isna().sum()),
            }
            for c in df.columns
        ],
    }
    return card


def main() -> dict:
    df = load_raw()
    card = dataset_card(df)
    out = config.METRICS_DIR / "dataset_card.json"
    out.write_text(json.dumps(card, indent=2))
    print(f"[A] {card['n_rows']} rows x {card['n_features']} features -> {out}")
    print(f"    target: {card['target_counts']}  missing={card['n_missing_cells']} "
          f"duplicates={card['n_duplicate_rows']}")
    return card


if __name__ == "__main__":
    main()
