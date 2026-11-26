"""Part A -- data collection / loading and raw-data profiling.

Two datasets are supported, selected by ``config.DATASET``:

* ``uci``   UCI Machine Learning Repository ID 697, "Predict Students'
            Dropout and Academic Success" (Realinho et al., 2021), 4,424
            students, 36 predictive attributes + 3-class target.
* ``oulad`` the 32,593-row student-level table built by ``src.fetch_oulad``
            from the Open University Learning Analytics dataset, target
            ``dropout`` (1 = withdrew).

Both loaders return the same contract: one DataFrame with the target column
named ``config.TARGET``, rows in it, leakage columns already dropped.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def _load_oulad(path: Path | str | None = None) -> pd.DataFrame:
    """Read the flattened OULAD table and put it in the pipeline's contract."""
    path = Path(path) if path else config.DATA_EXTERNAL / "oulad_student_level.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run `python -m src.fetch_oulad` first")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    # disability arrives as Y/N; the pipeline expects 0/1 flags.
    df["disability"] = df["disability"].map({"Y": 1, "N": 0}).astype("int8")

    # A missing click/assessment row means the student produced no activity in
    # that source table, so 0 is the true value rather than an unknown one.
    for c in ("n_assessments", "n_submitted", "n_late", "n_banked",
              "submit_rate", "total_clicks", "active_days", "distinct_sites",
              "clicks_per_active_day"):
        df[c] = df[c].fillna(0)

    df = df.drop(columns=[c for c in config.DROP_COLUMNS if c in df.columns])

    # 1/0 -> the same string labels the reports and figures use everywhere.
    df[config.TARGET] = np.where(df[config.TARGET].astype(int) == 1,
                                 "Dropout", "Completed")
    return df


def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    """Read the semicolon-separated raw file and normalise column names."""
    if config.DATASET == "oulad":
        return _load_oulad(path)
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
