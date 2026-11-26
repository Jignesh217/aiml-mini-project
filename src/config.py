"""Central configuration for the student-success (dropout) ML project.

Every design decision that the report justifies is expressed here as a
constant, so the experiment can be reproduced or re-run for a different
allocated algorithm or a different dataset by changing a single line
(``PRIMARY_MODEL``) or one environment variable (``STUDENT_DATASET``).

Datasets
--------
``uci``   (default) UCI #697, "Predict Students' Dropout and Academic
          Success": 4,424 students, 36 features, 3 classes.
``oulad`` OULAD (UCI #349 mirror): 32,593 student-presentations flattened by
          ``src.fetch_oulad`` into ``data/external/oulad_student_level.csv``,
          modelled as a binary "withdrawn vs completed" problem.

Switch with the environment so no file has to be edited::

    STUDENT_DATASET=oulad python -m src.train

Every artefact of a non-default dataset is written to its own sub-directory,
so the committed UCI results in ``reports/`` and ``data/processed/`` are never
overwritten.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_EXTERNAL = ROOT / "data" / "external"
REPORTS = ROOT / "reports"

# --------------------------------------------------------------------------
# Dataset switch
# --------------------------------------------------------------------------
DATASET = os.environ.get("STUDENT_DATASET", "uci").strip().lower()
if DATASET not in ("uci", "oulad"):
    raise ValueError(
        f"STUDENT_DATASET must be 'uci' or 'oulad', got {DATASET!r}")

DATASET_LABEL = {
    "uci": "UCI #697 - 4,424 students (3 classes)",
    "oulad": "OULAD - 32,593 student-presentations (binary)",
}[DATASET]

if DATASET == "uci":
    DATA_PROCESSED = ROOT / "data" / "processed"
    FIGURES = REPORTS / "figures"
    METRICS_DIR = REPORTS / "metrics"
    MODELS_DIR = ROOT / "artifacts" / "models"
else:
    # Keep the committed UCI evidence untouched: everything the OULAD run
    # produces lives in a sub-directory named after the dataset.
    DATA_PROCESSED = ROOT / "data" / "processed" / DATASET
    FIGURES = REPORTS / "figures" / DATASET
    METRICS_DIR = REPORTS / "metrics" / DATASET
    MODELS_DIR = ROOT / "artifacts" / "models" / DATASET

for _p in (DATA_PROCESSED, FIGURES, METRICS_DIR, MODELS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Experiment settings
# --------------------------------------------------------------------------
RANDOM_STATE = 42          # reproducibility for every split / search / model
TEST_SIZE = 0.20           # 20 % stratified hold-out, touched only once (Part G)
CV_FOLDS = 5               # stratified k-fold on the training partition (Part E)
N_ITER_SEARCH = 25         # randomised-search draws per model

# Macro-F1 is the primary selection metric because the target is imbalanced.
PRIMARY_METRIC = "f1_macro"
SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc_ovr_weighted",
}

# The algorithm allocated for this project.
# Change to one of: random_forest, gradient_boosting, logistic_regression,
#                   svm_rbf, knn  -- the whole pipeline follows this constant.
# An environment override (STUDENT_PRIMARY_MODEL) makes it easy to evaluate a
# single model without editing the file.
PRIMARY_MODEL = os.environ.get("STUDENT_PRIMARY_MODEL", "random_forest")

# --------------------------------------------------------------------------
# Target and feature groups
# --------------------------------------------------------------------------
if DATASET == "uci":
    TARGET = "Target"
    TARGET_ORDER = ["Dropout", "Enrolled", "Graduate"]
    CLASS_COLORS = {"Dropout": "#d1495b", "Enrolled": "#edae49",
                    "Graduate": "#00798c"}

    # UCI dataset 697 -- "Predict Students' Dropout and Academic Success".
    # Names are the raw CSV headers with the stray tab removed.
    BINARY_FEATURES = [
        "Daytime/evening attendance",
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Gender",                      # 1 = male, 0 = female (dataset codebook)
        "Scholarship holder",
        "International",
    ]

    NOMINAL_FEATURES = [
        "Marital status",
        "Application mode",
        "Course",
        "Previous qualification",
        "Nacionality",
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
    ]

    NUMERIC_FEATURES = [
        "Application order",
        "Previous qualification (grade)",
        "Admission grade",
        "Age at enrollment",
        "Curricular units 1st sem (credited)",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (without evaluations)",
        "Curricular units 2nd sem (credited)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 2nd sem (without evaluations)",
        "Unemployment rate",
        "Inflation rate",
        "GDP",
    ]

    ENGINEERED_FEATURES = [
        "total_enrolled",
        "total_approved",
        "overall_approval_ratio",
        "sem1_approval_ratio",
        "sem2_approval_ratio",
        "avg_grade",
        "grade_change",
        "approved_change",
        "evaluations_per_enrolled",
        "has_zero_approved",
    ]

    # Columns of the raw file that are identifiers / leakage risks rather than
    # predictive features.  The UCI release contains no student id, so this is
    # empty -- kept explicit so the cleaning step is auditable.
    DROP_COLUMNS: list[str] = []

else:  # OULAD
    TARGET = "dropout"                       # 1 = withdrew, 0 = completed
    TARGET_ORDER = ["Completed", "Dropout"]  # label order used by every report
    CLASS_COLORS = {"Completed": "#00798c", "Dropout": "#d1495b"}

    # Y/N flags are mapped to 0/1 while loading (see data_loader.load_raw).
    BINARY_FEATURES = [
        "disability",
        "no_registration_date",
        "registered_after_start",
    ]

    NOMINAL_FEATURES = [
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "code_module",
        "code_presentation",
    ]

    # End-of-presentation aggregates produced by fetch_oulad.assessment_features
    # and .vle_features.  The post-outcome columns (last_active_day,
    # active_span, date_unregistration, withdrew_before_end) are excluded.
    NUMERIC_FEATURES = [
        "num_of_prev_attempts",
        "studied_credits",
        "date_registration",
        "first_active_day",
        "n_assessments",
        "n_submitted",
        "mean_score",
        "min_score",
        "weighted_score",
        "n_late",
        "n_banked",
        "submit_rate",
        "total_clicks",
        "active_days",
        "distinct_sites",
        "clicks_per_active_day",
        "credits_per_attempt",
        "clicks_per_credit",
    ]

    ENGINEERED_FEATURES = [
        "late_rate",
        "assessments_per_credit",
        "clicks_per_assessment",
        "score_range",
        "weighted_gap",
    ]

    # Identifiers, the 4-class source label, and the columns recorded at or
    # after the end of the presentation (they encode the outcome itself).
    DROP_COLUMNS = [
        "id_student",
        "final_result",
        "date_unregistration",
        "withdrew_before_end",
        "last_active_day",
        "active_span",
    ]
