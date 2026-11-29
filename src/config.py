"""Central configuration for the student-success (dropout) ML project.

Every design decision that the report justifies is expressed here as a
constant, so the experiment can be reproduced or re-run for a different
allocated algorithm by changing a single line (``PRIMARY_MODEL``).
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS_DIR = REPORTS / "metrics"
MODELS_DIR = ROOT / "artifacts" / "models"

for _p in (DATA_PROCESSED, FIGURES, METRICS_DIR, MODELS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Experiment settings
# --------------------------------------------------------------------------
RANDOM_STATE = 42          # reproducibility for every split / search / model
TEST_SIZE = 0.20           # 20 % stratified hold-out, touched only once (Part G)
CV_FOLDS = 5               # stratified k-fold on the training partition (Part E)
N_ITER_SEARCH = 25         # randomised-search draws per model

# Macro-F1 is the primary selection metric because the target is imbalanced
# (Graduate 49.9 %, Dropout 32.1 %, Enrolled 18.0 %): accuracy alone would let
# a model ignore "Enrolled" and still score ~0.5.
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
PRIMARY_MODEL = "random_forest"

# --------------------------------------------------------------------------
# Target
# --------------------------------------------------------------------------
TARGET = "Target"
TARGET_ORDER = ["Dropout", "Enrolled", "Graduate"]

# --------------------------------------------------------------------------
# Feature groups (UCI dataset 697 -- "Predict Students' Dropout and Academic
# Success"). Names are the raw CSV headers with the stray tab removed.
# --------------------------------------------------------------------------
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
