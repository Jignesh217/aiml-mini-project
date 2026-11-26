"""Fetch the OULAD dataset and build a single student-level table for modelling.

Why this exists
---------------
The original project uses UCI #697 (4,424 students, 36 columns, 3 classes). The
OULAD is the natural "bigger" version of the same problem: 32,593
student-module-presentations (7.4x more rows), 10,655,280 clickstream rows, and a
withdrawal label. It is multi-table, so it cannot be fed to a classifier as-is;
this module does the join + aggregation once and writes one flat file.

Usage
-----
    python -m src.fetch_oulad                # download if needed, then build
    python -m src.fetch_oulad --skip-build   # only download + extract

Output
------
    data/external/oulad.zip                  raw download (git-ignored)
    data/external/oulad_raw/*.csv            extracted source tables (git-ignored)
    data/external/oulad_student_level.csv    one row per student-presentation (tracked)

Licence / citation
------------------
CC BY 4.0, Kuzilek J., Hlosta M., Zdrahal Z. (2017) "Open University Learning
Analytics dataset", Scientific Data 4:170171, doi:10.1038/sdata.2017.171.
UCI mirror: https://archive.ics.uci.edu/dataset/349
"""
from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "data" / "external"
RAW = EXTERNAL / "oulad_raw"
ZIP_PATH = EXTERNAL / "oulad.zip"
OUT_PATH = EXTERNAL / "oulad_student_level.csv"

UCI_URL = ("https://archive.ics.uci.edu/static/public/349/"
           "open+university+learning+analytics+dataset.zip")
EXPECTED_BYTES = 46_748_244          # published UCI zip size
TABLES = ["courses", "assessments", "vle", "studentInfo",
          "studentRegistration", "studentAssessment", "studentVle"]

# Read studentVle with tight dtypes: the file is 433 MB of text but only
# ~250 MB as int32/int16 columns, which keeps the aggregation in RAM.
# Columns that are recorded at or after the end of the presentation. They are
# kept in the file because they are useful for description, but using them to
# predict dropout gives ~99.7% accuracy for the wrong reason (the unregistration
# date *is* the withdrawal). Drop them for any early-warning experiment.
LEAKY_COLUMNS = [
    "date_unregistration",
    "withdrew_before_end",
    "last_active_day",
    "active_span",
]

VLE_DTYPES = {
    "code_module": "category", "code_presentation": "category",
    "id_student": "int32", "id_site": "int32",
    "date": "int16", "sum_click": "int32",
}


def download() -> None:
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size == EXPECTED_BYTES:
        print(f"[1/3] zip already present ({ZIP_PATH.stat().st_size:,} bytes)")
        return
    print(f"[1/3] downloading {UCI_URL}")
    urllib.request.urlretrieve(UCI_URL, ZIP_PATH)
    size = ZIP_PATH.stat().st_size
    if size != EXPECTED_BYTES:
        raise RuntimeError(f"unexpected download size {size:,} (expected {EXPECTED_BYTES:,})")
    print(f"      saved {size:,} bytes -> {ZIP_PATH.relative_to(ROOT)}")


def extract() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        for name in TABLES:
            zf.extract(f"{name}.csv", RAW)
    print(f"[2/3] extracted {len(TABLES)} csv files -> {RAW.relative_to(ROOT)}")


def assessment_features() -> pd.DataFrame:
    """Per student-presentation summary of assessment performance."""
    sa = pd.read_csv(RAW / "studentAssessment.csv")
    meta = pd.read_csv(RAW / "assessments.csv")[
        ["id_assessment", "code_module", "code_presentation", "date", "weight"]]
    # these columns ship as text ('?' markers, quoted numbers), so coerce them
    for col in ("score", "date_submitted", "is_banked"):
        sa[col] = pd.to_numeric(sa[col], errors="coerce")
    meta["date"] = pd.to_numeric(meta["date"], errors="coerce")
    meta["weight"] = pd.to_numeric(meta["weight"], errors="coerce").fillna(0.0)
    df = sa.merge(meta, on="id_assessment", how="left")

    # a submission after the assessment deadline counts as late
    df["late"] = (df["date_submitted"] > df["date"]).fillna(False).astype("int8")
    df["weighted"] = df["score"] * df["weight"] / 100.0
    keys = ["code_module", "code_presentation", "id_student"]
    out = df.groupby(keys, observed=True).agg(
        n_assessments=("id_assessment", "nunique"),
        n_submitted=("score", "count"),        mean_score=("score", "mean"),
        min_score=("score", "min"),
        weighted_score=("weighted", "sum"),
        n_late=("late", "sum"),
        n_banked=("is_banked", "sum"),
    ).reset_index()
    out["submit_rate"] = out["n_submitted"] / out["n_assessments"].replace(0, np.nan)
    return out


def vle_features() -> pd.DataFrame:
    """Per student-presentation clickstream summary from 10.66M raw rows."""
    vle = pd.read_csv(RAW / "studentVle.csv", dtype=VLE_DTYPES)
    print(f"      studentVle rows: {len(vle):,}")
    keys = ["code_module", "code_presentation", "id_student"]
    out = vle.groupby(keys, observed=True).agg(
        total_clicks=("sum_click", "sum"),
        active_days=("date", "nunique"),
        distinct_sites=("id_site", "nunique"),
        last_active_day=("date", "max"),
        first_active_day=("date", "min"),
    ).reset_index()
    out["clicks_per_active_day"] = (
        out["total_clicks"] / out["active_days"].replace(0, np.nan))
    out["active_span"] = out["last_active_day"] - out["first_active_day"]
    return out


def build() -> pd.DataFrame:
    keys = ["code_module", "code_presentation", "id_student"]
    info = pd.read_csv(RAW / "studentInfo.csv")
    reg = pd.read_csv(RAW / "studentRegistration.csv")

    # registration dates use '?' for "not recorded"
    reg["date_registration"] = pd.to_numeric(reg["date_registration"], errors="coerce")
    reg["date_unregistration"] = pd.to_numeric(reg["date_unregistration"], errors="coerce")
    for col in ("num_of_prev_attempts", "studied_credits"):
        info[col] = pd.to_numeric(info[col], errors="coerce")

    df = (info
          .merge(reg, on=keys, how="left")
          .merge(assessment_features(), on=keys, how="left")
          .merge(vle_features(), on=keys, how="left"))

    # In the source, '?' means "no registration date recorded"; keep it
    # explicit rather than silently becoming 0.
    df["no_registration_date"] = df["date_registration"].isna().astype("int8")
    df["registered_after_start"] = (df["date_registration"].fillna(0) > 0).astype("int8")
    df["withdrew_before_end"] = df["date_unregistration"].notna().astype("int8")
    df["credits_per_attempt"] = df["studied_credits"] / (df["num_of_prev_attempts"] + 1)
    df["clicks_per_credit"] = df["total_clicks"] / df["studied_credits"].replace(0, np.nan)

    # Binary target that matches the original project's "Dropout" concept.
    df["dropout"] = (df["final_result"] == "Withdrawn").astype("int8")

    # id_student is an identifier, not a feature: keep it for auditing only.
    df = df.sort_values(keys).reset_index(drop=True)
    return df


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    download()
    extract()
    if "--skip-build" in argv:
        return

    df = build()
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"[3/3] wrote {OUT_PATH.relative_to(ROOT)}: "
          f"{len(df):,} rows x {df.shape[1]} columns, "
          f"{OUT_PATH.stat().st_size / 1e6:.1f} MB")

    print("\nrows           :", f"{len(df):,}  (original project: 4,424)")
    print("unique students:", f"{df['id_student'].nunique():,}")
    print("presentations  :", df.groupby(['code_module', 'code_presentation'],
                                         observed=True).ngroups)
    print("\nfinal_result   :\n" + df["final_result"].value_counts().to_string())
    print(f"\ndropout rate   : {df['dropout'].mean():.4f}")
    print("missing values :")
    miss = df.isna().sum()
    print(miss[miss > 0].to_string() if miss.any() else "  none")
    print("\npost-outcome columns (drop for early prediction):", ", ".join(LEAKY_COLUMNS))


if __name__ == "__main__":
    main()
