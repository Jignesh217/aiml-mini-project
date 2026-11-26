"""Subgroup fairness audit for the deployed model (Part H).

A single aggregate accuracy hides the fact that a model can be much worse for
one group of students than another.  This module scores the exported pipeline
separately for each sensitive/administrative subgroup and reports:

  * accuracy and macro-F1 per subgroup
  * recall on the "Dropout" class (the class an intervention depends on)
  * the share of the subgroup that the model flags as Dropout
  * the max-minus-min gap across subgroups (demographic-parity style check)

Run:  python -m src.fairness
"""
from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from . import config

# Sensitive / administrative attributes that exist in the modelling frame.
if config.DATASET == "uci":
    ATTRIBUTES = {
        "Gender": {1: "male", 0: "female"},
        "Scholarship holder": {1: "scholarship", 0: "no scholarship"},
        "Tuition fees up to date": {1: "fees up to date", 0: "fees in arrears"},
        "Debtor": {1: "debtor", 0: "not a debtor"},
    }
else:  # OULAD
    ATTRIBUTES = {
        "gender": {"M": "male", "F": "female"},
        "disability": {0: "no disability", 1: "disability"},
        "imd_band": {band: band for band in
                     ("0-10%", "10-20%", "20-30%", "30-40%", "40-50%",
                      "50-60%", "60-70%", "70-80%", "80-90%", "90-100%")},
    }


def age_band(age: pd.Series) -> pd.Series:
    """UCI: continuous age -> the report's four bands."""
    bins = [0, 20, 25, 35, 200]
    labels = ["<=20", "21-25", "26-35", "36+"]
    return pd.cut(age, bins=bins, labels=labels).astype(str)


def age_groups(df: pd.DataFrame) -> pd.Series:
    """Age group column per dataset: derived bands (UCI) or the shipped band."""
    if config.DATASET == "oulad":
        return df["age_band"].astype(str)
    return age_band(df["Age at enrollment"])


def subgroup_metrics(df: pd.DataFrame, pred, proba) -> list[dict]:
    rows = []
    for attr, labels in ATTRIBUTES.items():
        for value, name in labels.items():
            mask = df[attr] == value
            if mask.sum() < 20:
                continue
            rows.append(_row(attr, name, df[mask], pred[mask], proba[mask]))
    bands = age_groups(df)
    for band in sorted(bands.unique()):
        mask = bands == band
        if mask.sum() < 20:
            continue
        rows.append(_row("Age band", band, df[mask], pred[mask], proba[mask]))
    return rows


def _row(attr: str, subgroup: str, sub: pd.DataFrame, pred, proba) -> dict:
    y = sub[config.TARGET]
    return {
        "attribute": attr,
        "subgroup": subgroup,
        "n": int(len(sub)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "dropout_recall": round(float(recall_score(
            y, pred, labels=["Dropout"], average="macro")), 4),
        "flagged_dropout_share": round(float((pred == "Dropout").mean()), 4),
        "actual_dropout_share": round(float((y == "Dropout").mean()), 4),
    }


def gaps(rows: list[dict]) -> list[dict]:
    out = []
    for attr in sorted({r["attribute"] for r in rows}):
        sub = [r for r in rows if r["attribute"] == attr]
        out.append({
            "attribute": attr,
            "max_dropout_recall": max(r["dropout_recall"] for r in sub),
            "min_dropout_recall": min(r["dropout_recall"] for r in sub),
            "recall_gap": round(max(r["dropout_recall"] for r in sub)
                                - min(r["dropout_recall"] for r in sub), 4),
            "accuracy_gap": round(max(r["accuracy"] for r in sub)
                                  - min(r["accuracy"] for r in sub), 4),
            "flag_rate_gap": round(max(r["flagged_dropout_share"] for r in sub)
                                   - min(r["flagged_dropout_share"] for r in sub), 4),
        })
    return out


def main() -> dict:
    test = pd.read_csv(config.DATA_PROCESSED / "test.csv")
    model = joblib.load(config.MODELS_DIR / f"{config.PRIMARY_MODEL}.joblib")
    X = test.drop(columns=[config.TARGET])
    pred = model.predict(X)
    proba = model.predict_proba(X)
    rows = subgroup_metrics(test, pred, proba)
    result = {"model": config.PRIMARY_MODEL, "n_test": int(len(test)),
              "subgroups": rows, "gaps": gaps(rows)}

    (config.METRICS_DIR / "fairness.json").write_text(json.dumps(result, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(pd.DataFrame(result["gaps"]).to_string(index=False))
    return result


if __name__ == "__main__":
    main()
