"""Part D -- data preparation: cleaning, feature engineering, encoding, scaling.

Everything that *learns* from data (imputation values, scaling statistics,
category vocabulary) lives inside a scikit-learn ``Pipeline`` so it is fitted
only on training folds.  That prevents the classic preprocessing leak.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config


# --------------------------------------------------------------------------
# 1. Cleaning rules (reasons are quoted in the report)
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # a) exact duplicate rows: double-count the same student -> drop
    before = len(df)
    df = df.drop_duplicates()
    print(f"    duplicate rows removed: {before - len(df)}")

    # b) impossible / out-of-range values:
    #    - semester curricular unit grades live on 0-20
    #    - entry grades (Admission grade, Previous qualification (grade)) live on 0-200
    #    - unit counts cannot be negative
    #    Clipping keeps valid extreme zeros while removing impossible entries.
    sem_grade_cols = [
        c for c in ("Curricular units 1st sem (grade)", "Curricular units 2nd sem (grade)")
        if c in df.columns
    ]
    entry_grade_cols = [
        c for c in ("Admission grade", "Previous qualification (grade)")
        if c in df.columns
    ]
    count_cols = [c for c in df.columns if "Curricular units" in c and "(grade)" not in c]

    clipped_cells = 0
    for c in sem_grade_cols:
        before_col = df[c].copy()
        df[c] = df[c].clip(lower=0, upper=20)
        clipped_cells += int((before_col != df[c]).sum())
    for c in entry_grade_cols:
        before_col = df[c].copy()
        df[c] = df[c].clip(lower=0, upper=200)
        clipped_cells += int((before_col != df[c]).sum())
    for c in count_cols:
        before_col = df[c].copy()
        df[c] = df[c].clip(lower=0)
        clipped_cells += int((before_col != df[c]).sum())
    print(f"    out-of-range cells clipped: {clipped_cells}")

    # c) target hygiene: keep the three documented classes only
    df[config.TARGET] = df[config.TARGET].astype(str).str.strip()
    df = df[df[config.TARGET].isin(config.TARGET_ORDER)]

    # d) dtypes: the encoded nominals arrive as int64; store them as strings so
    #    that one-hot encoding is explicit rather than implied by numeric order.
    for c in config.NOMINAL_FEATURES:
        df[c] = df[c].astype(str)
    for c in config.BINARY_FEATURES:
        if not df[c].isna().any():
            df[c] = df[c].astype("int8")

    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. Feature engineering (domain motivated)
# --------------------------------------------------------------------------
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    e1 = "Curricular units 1st sem (enrolled)"
    e2 = "Curricular units 2nd sem (enrolled)"
    a1 = "Curricular units 1st sem (approved)"
    a2 = "Curricular units 2nd sem (approved)"
    g1 = "Curricular units 1st sem (grade)"
    g2 = "Curricular units 2nd sem (grade)"
    v1 = "Curricular units 1st sem (evaluations)"
    v2 = "Curricular units 2nd sem (evaluations)"

    df["total_enrolled"] = df[e1] + df[e2]
    df["total_approved"] = df[a1] + df[a2]
    tot_enr = df["total_enrolled"].to_numpy(dtype=float)
    s1_enr = df[e1].to_numpy(dtype=float)
    s2_enr = df[e2].to_numpy(dtype=float)

    df["overall_approval_ratio"] = np.divide(
        df["total_approved"].to_numpy(dtype=float), tot_enr,
        out=np.zeros(len(df), dtype=float), where=tot_enr > 0,
    )
    df["sem1_approval_ratio"] = np.divide(
        df[a1].to_numpy(dtype=float), s1_enr,
        out=np.zeros(len(df), dtype=float), where=s1_enr > 0,
    )
    df["sem2_approval_ratio"] = np.divide(
        df[a2].to_numpy(dtype=float), s2_enr,
        out=np.zeros(len(df), dtype=float), where=s2_enr > 0,
    )
    df["avg_grade"] = (df[g1] + df[g2]) / 2.0
    df["grade_change"] = df[g2] - df[g1]
    df["approved_change"] = df[a2] - df[a1]
    df["evaluations_per_enrolled"] = np.divide(
        (df[v1] + df[v2]).to_numpy(dtype=float), tot_enr,
        out=np.zeros(len(df), dtype=float), where=tot_enr > 0,
    )
    df["has_zero_approved"] = ((df[a1] == 0) | (df[a2] == 0)).astype("int8")
    return df


# --------------------------------------------------------------------------
# 3. Preprocessing transformer
# --------------------------------------------------------------------------
def build_preprocessor(scale: bool = True, onehot_min_frequency: int = 20) -> ColumnTransformer:
    """Numeric -> median impute (+ standardise); nominal -> mode impute + one-hot.

    ``scale`` is switched off for tree ensembles (they are invariant to
    monotone rescaling) and on for distance / gradient based models.
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(numeric_steps)
    nominal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # Rare levels (<20 students) are folded into one "infrequent" column:
        # they cannot support a reliable split and would add ~80 sparse columns.
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=onehot_min_frequency,
                                 sparse_output=False)),
    ])

    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    numeric_cols = config.NUMERIC_FEATURES + config.ENGINEERED_FEATURES
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", nominal_pipe, config.NOMINAL_FEATURES),
            ("bin", binary_pipe, config.BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def feature_names(fitted_preprocessor: ColumnTransformer) -> list[str]:
    return list(fitted_preprocessor.get_feature_names_out())


def build_model_pipeline(estimator, scale: bool = True) -> Pipeline:
    """Raw cleaned rows -> engineered features -> preprocessing -> estimator.

    Feature engineering is *inside* the pipeline, so a single exported .joblib
    file accepts raw student records at inference time (used by the web app).
    All steps are row-wise or learned on training data only -> no leakage.
    """
    return Pipeline([
        ("engineer", FunctionTransformer(engineer, validate=False)),
        ("prep", build_preprocessor(scale=scale)),
        ("clf", estimator),
    ])
