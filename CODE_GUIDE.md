# The Complete Code Guide
### Student Dropout / Academic-Success Prediction — from zero to a deployed model

This document explains the project **from the very basics to the advanced details**.
For every file, every function and every non-obvious line of code it answers three
questions:

1. **What is it?** — plain-language description.
2. **What does it do, mechanically?** — what actually happens to the data.
3. **Why is it there?** — the design reason, the alternative we rejected, and the
   consequence if it were missing.

Nothing here assumes prior machine-learning knowledge. A beginner can read it top to
bottom; an examiner can jump to any section and find the justification for a specific
line.

**Table of contents**

- [0. How to read this document](#0-how-to-read-this-document)
- [1. What this project is (plain language)](#1-what-this-project-is-plain-language)
- [2. The mental model: what `python -m run_all` actually does](#2-the-mental-model-what-python--m-run_all-actually-does)
- [3. The dataset](#3-the-dataset)
- [4. Project anatomy](#4-project-anatomy)
- [5. File-by-file, line-by-line walkthrough](#5-file-by-file-line-by-line-walkthrough)
  - [5.1 `src/config.py`](#51-srcconfigpy--the-single-source-of-truth)
  - [5.2 `src/data_loader.py`](#52-srcdata_loaderpy--part-a-data-collection-and-profiling)
  - [5.3 `src/preprocess.py`](#53-srcpreprocesspy--part-d-cleaning-features-and-preprocessing)
  - [5.4 `src/eda.py`](#54-srcedapy--parts-b-and-c-statistics-and-visualisation)
  - [5.5 `src/train.py`](#55-srctrainpy--parts-e-and-f-splitting-cross-validation-and-tuning)
  - [5.6 `src/evaluate.py`](#56-srcevaluatepy--part-g-evaluation-and-comparison)
  - [5.7 `src/fairness.py`](#57-srcfairnesspy--part-h-subgroup-audit)
  - [5.8 `src/app.py`](#58-srcapppy--part-h-the-scoring-service)
  - [5.9 `src/templates/index.html`](#59-srctemplatesindexhtml--the-web-front-end)
  - [5.10 `run_all.py`](#510-run_allpy--the-orchestrator)
  - [5.11 `notebooks/build_walkthrough.py`](#511-notebooksbuild_walkthroughpy--generating-the-notebook)
  - [5.12 `requirements.txt`](#512-requirementstxt--why-every-version-is-pinned)
- [6. The mathematics, basic to advanced](#6-the-mathematics-basic-to-advanced)
- [7. Results and how to read them](#7-results-and-how-to-read-them)
- [8. Assignment part → code → artefact map](#8-assignment-part--code--artefact-map)
- [9. Reproducing everything from scratch](#9-reproducing-everything-from-scratch)
- [10. Deployment: scalability, reliability, ethics](#10-deployment-scalability-reliability-ethics)
- [11. Viva / oral questions with short answers](#11-viva--oral-questions-with-short-answers)
- [12. Glossary](#12-glossary)

---

## 0. How to read this document

The project has two "layers" and they are deliberately separated:

| Layer | Files | Audience |
|---|---|---|
| **Narrative layer** | `REPORT.md`, `CODE_GUIDE.md` (this file), `SLIDES.md` | humans reading the submission |
| **Executable layer** | `src/*.py`, `run_all.py`, `notebooks/walkthrough.ipynb` | the computer |

The golden rule of this repository: **the report contains no number that the code did
not produce.** Every table in `REPORT.md` can be traced to a JSON/CSV file in
`reports/metrics/`, and every JSON/CSV file is written by a specific function that is
explained below. If you change the data or a hyper-parameter and re-run, the numbers
change and the report's claims would need updating — that is the definition of a
reproducible analysis.

Conventions used in this guide:

- `code font` = an identifier that exists in the repository.
- **Why:** = the justification an examiner is most likely to ask for.
- **If removed:** = the failure that would appear.
- Cross-references look like `src/train.py → main()`.

---

## 1. What this project is (plain language)

### 1.1 The problem

A university admits students. Some of them graduate, some stay enrolled, some drop
out. Dropout is expensive for the student (lost years, debt), for the institution
(lost funding, empty seats) and for society. Institutions already record a lot of
information about each student: what they applied with, whether their tuition is
paid, and — crucially — how many course units they enrolled in, were evaluated in,
passed, and what grades they obtained in each semester.

The question this project answers:

> Given a student's administrative record and their first- and second-semester
> performance, can we predict **Dropout / Enrolled / Graduate** well enough to
> support an early intervention?

This is a **supervised, multi-class classification** problem:

- *supervised* — we have historical students whose final outcome is known, so the
  computer can learn the mapping from record → outcome;
- *multi-class* — three possible answers, not two;
- *classification* (not regression) — the output is a category, not a number.

### 1.2 Why this dataset is defensible (Part A of the assignment)

The brief asks for a dataset that is **not** one of the class-cliché teaching sets
(iris, titanic, wine, digits, MNIST). This project uses
**UCI Machine Learning Repository ID 697, "Predict Students' Dropout and Academic
Success"** (Realinho, Martins, Machado & Baptista, 2021):

- real records from a Portuguese higher-education institution, not synthetic data;
- 4,424 students × 36 predictive attributes + 1 target;
- published with a DOI and a peer-reviewed data descriptor, licensed **CC BY 4.0**
  (free to use with attribution);
- genuinely hard: three classes, 2.8 : 1 imbalance, correlated features, mixed
  numeric/categorical types, and a real ethical dimension (predicting people).

### 1.3 What "the model" physically is

After training, the model is a single `.joblib` file — a serialised scikit-learn
`Pipeline` object. It contains:

1. a **feature-engineering step** (turns 36 raw columns into 46),
2. a **preprocessing step** (imputation + encoding + optional scaling → 129 numeric
   columns),
3. a **classifier** (500 decision trees that vote).

You give it one row of raw student data and it returns three probabilities that sum
to 1. Nothing about the student is looked up: the file is self-contained, which is
why it can be shipped to a web service (Section 5.8).

### 1.4 The headline result

| | value |
|---|---|
| Test set | 885 students never seen during training or tuning |
| Accuracy | **0.7616** (76.2 %) |
| Macro-F1 | **0.7095** |
| ROC-AUC (one-vs-rest, weighted) | **0.9045** |
| Majority-class baseline | 0.4994 accuracy / 0.2221 macro-F1 |

Read that last row carefully: a model that always says "Graduate" is 49.9 % accurate
but only 0.22 macro-F1. Accuracy alone would have made a useless model look
half-decent. This is the single most important methodological point of the project,
and it is the reason every design choice below is tuned for **macro-F1**, not
accuracy.

---

## 2. The mental model: what `python -m run_all` actually does

Before reading code, hold this pipeline in your head. It is the entire project:

```
data/raw/data.csv  (semicolon-separated text, 4,424 rows)
        │
        │  Part A  src/data_loader.py::load_raw
        ▼
pandas DataFrame (4,424 × 37)  ──► reports/metrics/dataset_card.json
        │
        │  Part B  src/eda.py::descriptive_statistics
        │  Part C  src/eda.py::plot_*            ──► reports/figures/01..06.png
        ▼
        │  Part D  src/preprocess.py::clean  (dedupe, clip, dtype, target hygiene)
        ▼
cleaned DataFrame (4,424 × 37)
        │
        │  Part E  src/train.py::split_data   (stratified 80/20, seed 42)
        ├───────────────────────────────► data/processed/train.csv (3,539)
        └───────────────────────────────► data/processed/test.csv  (885)  ← sealed
        │
        │  Part F  src/train.py::main
        │     for each of 6 models:
        │        Pipeline(engineer → ColumnTransformer → estimator)
        │        RandomizedSearchCV(25 draws × 5 stratified folds, score=macro-F1)
        ▼
artifacts/models/<name>.joblib          ──► reports/metrics/cv_results.json
        │
        │  Part G  src/evaluate.py::main      (test.csv opened for the first time)
        ▼
reports/metrics/comparison_table.csv, test_metrics.json,
reports/figures/07..12.png
        │
        │  Part H  src/fairness.py::main      ──► reports/metrics/fairness.json
        ▼
src/app.py  (FastAPI)  ──►  http://localhost:8000/   browser form
                            POST /predict, GET /health, GET /metrics
```

Two properties of this diagram matter more than any single number:

- **The test set is written to disk in Part E and is not touched again until Part G.**
  All tuning happens inside the training partition using cross-validation. This is
  what makes the Part G numbers an honest estimate of performance on new students.
- **All learned transformations live inside the `Pipeline`.** Nothing is fitted on the
  whole dataset before splitting. This prevents *data leakage* — the classic mistake
  that makes a project's results unreproducible in the real world (Section 5.3).

---

## 3. The dataset

### 3.1 Source and licence

| field | value |
|---|---|
| Repository | UCI Machine Learning Repository |
| ID / DOI | 697 / [10.24432/C5MC89](https://doi.org/10.24432/C5MC89) |
| Title | Predict Students' Dropout and Academic Success |
| Authors | V. Realinho, L. Vieira Martins, J. Machado, L. Baptista (2021) |
| Institution | Instituto Politécnico de Portalegre, Portugal |
| Rows | 4,424 students |
| Attributes | 36 predictive + `Target` |
| Missing cells | 0 |
| Duplicate rows | 0 |
| Licence | CC BY 4.0 (attribution required — see `LICENSE`) |
| File | `data/raw/data.csv`, **semicolon** separated |

The dataset describes students enrolled in a variety of undergraduate degrees
(agronomy, design, nursing, journalism, management, social service, technologies…)
who were enrolled between 2008 and 2019. The target is the student's status at the
end of the normal duration of the course.

### 3.2 The target: three classes, imbalanced

| class | students | share |
|---|---:|---:|
| Dropout | 1,421 | 32.1 % |
| Enrolled | 794 | 18.0 % |
| Graduate | 2,209 | 49.9 % |

Two consequences that drive the whole design:

1. **Imbalance.** "Enrolled" is 2.8× rarer than "Graduate". A model optimised for
   accuracy can simply never predict "Enrolled" and still score ~0.50. That is why
   the project selects on **macro-F1** (which averages the three per-class F1 scores
   with equal weight) and uses **class weights** in the estimators.
2. **Ordinal-ish but not ordinal.** The three outcomes form a rough progression
   (Dropout → Enrolled → Graduate) but "Enrolled" is a *censored* observation: the
   student has neither dropped out nor finished yet. This makes "Enrolled" inherently
   the hardest class, and it is where the model loses most of its F1 (0.506).

### 3.3 The 36 attributes, grouped by meaning

The project groups features programmatically in `src/config.py`. Understanding the
grouping is essential to understanding the preprocessing.

**A. Administrative / demographic (categorical or binary)**

`Marital status`, `Application mode`, `Application order`, `Course`,
`Daytime/evening attendance`, `Previous qualification`, `Nacionality`,
`Mother's qualification`, `Father's qualification`, `Mother's occupation`,
`Father's occupation`, `Displaced`, `Educational special needs`, `Debtor`,
`Tuition fees up to date`, `Gender`, `Scholarship holder`, `International`,
`Age at enrollment`.

Most of these are delivered as **integer codes** (e.g. `Course = 9500`,
`Application mode = 17`). The code is a label, not a quantity — course 9500 is not
"more" than course 33. Treating them as numbers would inject a fake ordering, so they
are converted to strings and one-hot encoded (Section 5.3).

**B. Academic performance in each semester**

For semester 1 and 2: `(credited)`, `(enrolled)`, `(evaluations)`, `(approved)`,
`(grade)`, `(without evaluations)`.

These are counts and averages: how many curricular units the student registered for,
took exams in, passed, and their average grade on the Portuguese 0–20 scale.

**C. Macro-economic context of the enrolment year**

`Unemployment rate`, `Inflation rate`, `GDP`.

Only 9–10 distinct values each (one per year), so they act as a coarse "year effect".

**D. The engineered features (not in the file)**

Ten new columns computed from B during preprocessing (approval ratios, semester-over-
semester change, total enrolled/approved, etc. — Section 5.3.2).

### 3.4 What the numbers already tell you (before any model)

From `reports/metrics/descriptive_stats.json`:

- Mean **semester-2 approved units**: Dropout **1.94**, Enrolled **4.68**,
  Graduate **6.18**. The classes are almost separable on behaviour alone.
- Mean **admission grade**: 126.0 / 128.2 / 129.8 — nearly flat, i.e. *entry*
  aptitude barely predicts the outcome; *in-course* behaviour does.
- **Tuition fees up to date**: 46 % of future dropouts are in arrears vs 12 % of
  future graduates (Cramér's V ≈ 0.43, the strongest categorical association).

That last point is the domain insight the project exploits later for its fairness
audit (Section 5.7).

---

## 4. Project anatomy

```
.
├── CODE_GUIDE.md               ← this document (how and why everything works)
├── REPORT.md                   ← the submission report, Parts A–H, with figures
├── README.md                   ← 2-minute orientation + quick start
├── LICENSE                     ← MIT for the code, CC BY 4.0 for the data
├── requirements.txt            ← pinned dependencies
├── run_all.py                  ← one command to run A→H
├── data/
│   ├── raw/data.csv            ← untouched UCI file (semicolon-separated)
│   └── processed/
│       ├── train.csv           ← exact 3,539-row training partition
│       └── test.csv            ← exact 885-row hold-out partition
├── artifacts/
│   └── models/*.joblib         ← one complete pipeline per model (generated)
├── notebooks/
│   ├── build_walkthrough.py    ← generates the notebook programmatically
│   └── walkthrough.ipynb       ← executed narrative notebook (A→H)
├── reports/
│   ├── figures/01..14.png      ← every figure in the report
│   └── metrics/
│       ├── dataset_card.json       ← Part A facts (shape, dtypes, balance)
│       ├── descriptive_stats.json  ← Part B numbers
│       ├── cv_results.json         ← Part E/F per-fold scores + tuned params
│       ├── comparison_table.csv    ← Part G model comparison
│       ├── test_metrics.json       ← Part G headline metrics, CM, t-tests
│       └── fairness.json           ← Part H subgroup audit
├── SLIDES.md                   ← presentation / viva deck
└── src/
    ├── __init__.py             ← marks `src` as an importable package
    ├── config.py               ← every constant and design decision
    ├── data_loader.py          ← A: load + profile
    ├── eda.py                  ← B, C: statistics + figures
    ├── preprocess.py           ← D: cleaning, engineering, transformers
    ├── train.py                ← E, F: split, CV, tuning, export
    ├── evaluate.py             ← G: metrics, curves, importance, t-tests
    ├── fairness.py             ← H: subgroup audit
    ├── app.py                  ← H: FastAPI service
    └── templates/index.html    ← H: browser UI
```

**Dependency graph** (who imports whom). It is a DAG — no cycles — which is why any
stage can be run alone:

```
config  ◄── data_loader ◄── eda
   ▲             ▲
   │             └──────── preprocess ◄── train ◄── evaluate
   │                                        ▲          ▲
   ├──────────────────────── fairness ──────┘          │
   └──────────────────────── app ─────────────────────-┘
run_all ── imports all of the above
```

**Naming convention.** Part letters (A–H) follow the assignment. File names are verbs
(`load`, `clean`, `train`, `evaluate`) and every module has a `main()` so
`python -m src.module` always works.

## 5. File-by-file, line-by-line walkthrough

Each subsection follows the same pattern: what the file is for, then the code with an
annotation block under every logical chunk. Import lines are grouped and explained
once — the same import in two files is not re-explained.

### 5.1 `src/config.py` — the single source of truth

**What it is:** ~270 lines, no modelling logic, only constants and one dispatch. **Why it
exists:** every choice a marker might question (seed, split ratio, metric, model, feature
lists) is written down once, in one file. The report can cite it, the tests can import it,
and switching the allocated algorithm is a one-line edit. It also decides *which dataset*
the whole project runs on (see §5.14).

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS_DIR = REPORTS / "metrics"
MODELS_DIR = ROOT / "artifacts" / "models"

for _p in (DATA_PROCESSED, FIGURES, METRICS_DIR, MODELS_DIR):
    _p.mkdir(parents=True, exist_ok=True)
```

- `Path(__file__).resolve().parents[1]` — `__file__` is `.../src/config.py`;
  `.resolve()` makes it absolute and resolves symlinks; `.parents[1]` goes up two
  levels (`config.py` → `src/` → project root). **Why:** all other paths are built
  from `ROOT`, so the project runs from any working directory and on any OS (no
  hard-coded `C:\\Users\\...`, no `/home/...`). This is the single most common reason
  student projects fail to run on the examiner's laptop.
- **`DATASET`** — read once from `STUDENT_DATASET` (default `"uci"`) and then used to
  choose the input file, the target column, the class labels, the feature groups and the
  four output folders. Nothing else in the project is allowed to branch on the filename.
  The full reasoning is in §5.14.
- `_p.mkdir(parents=True, exist_ok=True)` at import time — **why:** every stage writes
  output without first checking that the folder exists. `exist_ok=True` makes it
  idempotent (calling it 100 times is harmless); `parents=True` creates intermediate
  folders too. The leading underscore marks the loop variable as throw-away.

```python
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_ITER_SEARCH = 25
```

- **`RANDOM_STATE = 42`** — one seed for *everything*: the train/test split, the CV
  shuffling, `RandomizedSearchCV`, the forest, the SVM, the learning curve. **Why:**
  without it, two runs give different numbers and "my result is 76 %" becomes
  unfalsifiable. With it, the project is deterministic: same seed, same data, same
  bytes of output. (42 is convention, not magic.)
- **`TEST_SIZE = 0.20`** — 20 % held out = 885 students. **Why 20 % and not 10 %?**
  With 10 %, the rarest class would have only ~80 test examples, and a single flipped
  prediction would move per-class recall by 1.2 points — too noisy to compare models.
  With 20 %, each class still has enough support (Dropout 284, Enrolled 159,
  Graduate 442) for stable estimates, while 3,539 training rows are plenty for this
  model size. 70/15/15 would leave the test set too small to be decisive; 90/10 the
  same problem.
- **`CV_FOLDS = 5`** — 5-fold cross-validation. **Why 5?** The classic bias/variance
  trade-off for the *estimate*: 10 folds gives a slightly less biased estimate but
  costs twice the compute and has higher variance; 3 folds trains on only 67 % of the
  data each time and over-estimates the error. 5 is the standard default and, with
  3,539 rows, each fold's validation part is ~708 students — large enough to be
  meaningful, small enough to fit in seconds per model.
- **`N_ITER_SEARCH = 25`** — number of random hyper-parameter draws.

```python
PRIMARY_METRIC = "f1_macro"
SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc_ovr_weighted",
}
```

- **`PRIMARY_METRIC = "f1_macro"`** — the metric every search maximises and every
  comparison ranks by. **Why not accuracy:** with 49.9 % Graduates, "always Graduate"
  scores 0.499 accuracy. Macro-F1 averages the three per-class F1 scores with *equal
  weight*, so ignoring "Enrolled" costs a third of the score. Because the assignment is
  about *identifying students at risk*, equal weight per class is the ethically and
  statistically correct choice.
- **`SCORING`** — the four metrics requested from `cross_validate` in one pass. Doing
  it in one dict (one `cross_validate` call) instead of four calls means the folds are
  identical across metrics and the compute is paid once. `roc_auc_ovr_weighted` is the
  one-vs-rest multi-class form of AUC, weighted by class support.

```python
PRIMARY_MODEL = "random_forest"
```

**The allocated-algorithm switch.** `train.py`, `evaluate.py`, `fairness.py` and
`app.py` all read this constant; nothing else hard-codes a model name. **Why:** the
assignment says the algorithm is allocated per roll number, so the project must be
able to honour any allocation. To use, say, SVM instead:

```bash
# 1. edit src/config.py -> PRIMARY_MODEL = "svm_rbf"
# 2. retrain, evaluate, audit
python -m src.train svm_rbf && python -m src.evaluate && python -m src.fairness
```

Every downstream figure title, the API's `/health` payload, the confusion matrix and
`test_metrics.json` follow automatically. Valid values: `random_forest`,
`gradient_boosting`, `logistic_regression`, `svm_rbf`, `knn`.

```python
TARGET = "Target"
TARGET_ORDER = ["Dropout", "Enrolled", "Graduate"]
```

- `TARGET` is the column name in the CSV, used everywhere instead of the bare string
  (typo-proofing, refactor-friendly).
- **`TARGET_ORDER`** fixes the class order for **every** matrix, table and plot. **Why
  it matters:** `sklearn` orders classes *alphabetically* (`Dropout, Enrolled,
  Graduate` here, but that is a coincidence of the alphabet). If you plot a confusion
  matrix from `model.classes_` while labelling axes from a different list, rows and
  columns silently swap and the reported precision/recall become wrong. Explicit order
  makes the code auditable and gives the colour coding stable meaning.

```python
BINARY_FEATURES = ["Daytime/evening attendance", "Displaced",
                   "Educational special needs", "Debtor",
                   "Tuition fees up to date", "Gender", "Scholarship holder",
                   "International"]
NOMINAL_FEATURES = ["Marital status", "Application mode", "Course",
                    "Previous qualification", "Nacionality",
                    "Mother's qualification", "Father's qualification",
                    "Mother's occupation", "Father's occupation"]
NUMERIC_FEATURES = [... 19 columns ...]
ENGINEERED_FEATURES = ["total_enrolled", "total_approved", "overall_approval_ratio",
                       "sem1_approval_ratio", "sem2_approval_ratio", "avg_grade",
                       "grade_change", "approved_change",
                       "evaluations_per_enrolled", "has_zero_approved"]
```

**Why three groups instead of "everything is a number":** each group gets a different
preprocessing recipe (Section 5.3.3). Binary flags need nothing; nominals must be
one-hot encoded; numerics need imputation and (for some models) scaling. Getting this
wrong is the most common source of "my model is 99 % accurate but useless" bugs — for
instance, letting `Course = 9500` enter a linear model as a magnitude implies that
course 9500 is 9,467 units "more" than course 33.

`DROP_COLUMNS` is deliberately **empty** and documented. **Why keep an empty list:**
it makes the leakage check *explicit* — a reviewer can see that a decision was made
("is there an ID to drop? No, UCI ships none") rather than silently omitted.

---

### 5.2 `src/data_loader.py` — Part A: data collection and profiling

**What it is:** the only module that knows how the raw file is encoded. **Why
separate:** if the source ever changes (new CSV, a database query, an API), exactly
one function changes and nothing downstream is affected.

```python
def load_raw(path=None) -> pd.DataFrame:
    path = Path(path) if path else config.DATA_RAW / "data.csv"
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]
    df = df.drop(columns=[c for c in config.DROP_COLUMNS if c in df.columns])
    return df
```

- **`sep=";"`** — the UCI export is semicolon-separated (a Portuguese-locale Excel
  artefact). With the default comma separator, pandas would read the entire header as
  one giant column and every later step would fail with a confusing `KeyError`. This
  is line 1 of "know your data".
- **`c.strip()` on every column name** — the original header contains a trailing tab
  inside one name (`"Target\t"` or `"Daytime/evening attendance\t"`). A tab is
  invisible in Excel, so the column looks right but `df["Target"]` raises
  `KeyError: 'Target'`. Stripping makes the names match the code.
- **conditional drop** — `if c in df.columns` guards against a `KeyError` when the list
  is empty or names change; the intent (drop identifiers/leakage) is documented in
  config even though this release has none.
- **`path=None` default + override** — allows a test or a notebook to load a subset
  file without monkey-patching config.

```python
def dataset_card(df) -> dict:
    target_counts = df[config.TARGET].value_counts().reindex(config.TARGET_ORDER)
```

The *dataset card* is a structured summary of the data — the kind of thing a data
catalogue publishes. Fields and their purpose:

| field | code | why it is recorded |
|---|---|---|
| `n_rows`, `n_columns`, `n_features` | `df.shape` | the basic contract of the dataset; `n_features = n_columns - 1` because one column is the target |
| `n_missing_cells` | `df.isna().sum().sum()` | drives the imputation decision in Part D; here 0, so imputation is *defensive* rather than necessary |
| `n_duplicate_rows` | `df.duplicated().sum()` | duplicates would leak the same student into train and test |
| `target_counts` / `target_share` | `value_counts().reindex(...)` | quantifies imbalance, which dictates the metric and class weights |
| `memory_mb` | `df.memory_usage(deep=True).sum()` | `deep=True` counts the actual string buffers, not just pointers — the honest memory figure |
| `features[]` | per-column `dtype`, `nunique`, `min`, `max`, `missing` | lets a reader spot code-like columns (`Course`, `Nacionality`) that must be treated categorically |

Three details worth defending in a viva:

1. **`.reindex(config.TARGET_ORDER)`** — `value_counts()` returns classes in descending
   frequency. Reindexing forces `Dropout, Enrolled, Graduate` order so the JSON is
   stable and diff-able between runs.
2. **`int(v)` / `float(v)` casts** — numpy integers (`np.int64`) are not JSON
   serialisable; without the cast, `json.dumps` raises `TypeError`. This is a real bug
   that bites every project that writes metrics to disk.
3. **`None if not is_numeric_dtype(...)`** — a categorical column has no meaningful
   min/max, so `None` is written instead of a misleading `0.0`.

`main()` simply loads, profiles, writes `reports/metrics/dataset_card.json` and prints
a one-line confirmation. **Why the print:** every stage announces itself, so a long
run (`run_all.py`) shows exactly where it is and where it failed.

---

### 5.3 `src/preprocess.py` — Part D: cleaning, features and preprocessing

This is the most important file for marks: it is where each transformation is
justified.

#### 5.3.1 `clean()` — six decisions, each defensible

```python
df = df.copy()
df.columns = [c.strip() for c in df.columns]
```
`df.copy()` prevents `SettingWithCopyWarning` and, more importantly, prevents the
caller's DataFrame from being mutated (a function must not have side effects on its
argument).

```python
before = len(df)
df = df.drop_duplicates()
print(f"    duplicate rows removed: {before - len(df)}")
```
**Why drop duplicates:** the same student appearing twice would end up in both the
training and the test partition, and the model would be "tested" on a row it memorised
— an inflated score. Here 0 rows are removed, but the step is kept because the
pipeline must be correct for *any* input, and because the count is printed as evidence. (The assignment asks for preprocessing *with reasons*, including the
operations that turned out to be no-ops.)

```python
grade_cols = [c for c in df.columns if "(grade)" in c]
for c in grade_cols:
    df[c] = df[c].clip(lower=0, upper=20)
count_cols = [c for c in df.columns if "Curricular units" in c and "(grade)" not in c]
for c in count_cols:
    df[c] = df[c].clip(lower=0)
```
**Why clip instead of delete:** Portuguese grades live on 0–20 and unit counts cannot
be negative, so anything outside those bounds is a data-entry error. `clip` (winsorise)
keeps the row and caps the value; deleting the row would throw away a real student's
other 35 correct fields. **Crucially, this is not outlier removal:** a grade of 0 and a
count of 0 are *legitimate and highly informative* (a student who passed nothing),
so they stay. The distinction — "impossible" vs "unusual" — is exactly what the
assignment expects you to articulate.

```python
df[config.TARGET] = df[config.TARGET].astype(str).str.strip()
df = df[df[config.TARGET].isin(config.TARGET_ORDER)]
```
**Target hygiene.** `astype(str).str.strip()` removes whitespace (from the tab-in-
header problem) and `isin` drops any row whose label is not one of the three documented
classes. **Why:** an unexpected label such as `"Graduate "` or `"Unknown"` would become
its own class, inflating the class count and silently corrupting every metric. This is
an assertion in disguise — the pipeline refuses to proceed on unexplained labels.

```python
for c in config.NOMINAL_FEATURES:
    df[c] = df[c].astype(str)
for c in config.BINARY_FEATURES:
    df[c] = df[c].astype("int8")
```
**The most consequential two lines in the file.**

- Nominals arrive as `int64` codes. Casting to `str` guarantees that the one-hot
  encoder treats them as categories; if they stayed numeric, `ColumnTransformer` would
  send them to the numeric branch and the model would learn a meaningless order.
- Binaries as `int8` (not `int64`) — a 1-byte integer is enough for 0/1, which saves
  memory and, more usefully, documents the type in the schema.
- `reset_index(drop=True)` at the end — after filtering, the index has gaps (e.g.
  0,1,3,4…). Resetting prevents alignment bugs when the index is later used to index
  a numpy prediction array (`pred[mask]` in `fairness.py` would otherwise be
  silently misaligned). **This is a subtle bug class that the reset prevents.**

#### 5.3.2 `engineer()` — ten domain-motivated features

**Why engineer at all:** a decision tree can only split on `column > threshold`. It can
represent "approved/enrolled" *implicitly* if given enough depth, but a ratio computed
explicitly is (a) available in one split instead of many, (b) the same for all tree
depths, and (c) interpretable to a counsellor. Domain knowledge is therefore injected
before the algorithm, which is exactly the "feature engineering" the brief rewards.

| feature | formula | why it should help |
|---|---|---|
| `total_enrolled` | `sem1_enrolled + sem2_enrolled` | overall study load; a proxy for how much the student was actually taking |
| `total_approved` | `sem1_approved + sem2_approved` | the single strongest raw signal, summed |
| `overall_approval_ratio` | `total_approved / total_enrolled` | **success rate normalised by load** — 5/5 and 5/10 are very different students |
| `sem1_approval_ratio` | `sem1_approved / sem1_enrolled` | early warning: available after semester 1, so a counsellor could act sooner |
| `sem2_approval_ratio` | `sem2_approved / sem2_enrolled` | current-state risk |
| `avg_grade` | `(g1 + g2) / 2` | average achievement independent of the number of units |
| `grade_change` | `g2 − g1` | **trajectory**: improving or deteriorating? Two students with the same average can be moving in opposite directions |
| `approved_change` | `a2 − a1` | the same idea in the currency that matters (units passed) |
| `evaluations_per_enrolled` | `(v1 + v2) / total_enrolled` | exam-taking behaviour; very low values flag disengagement (stopped sitting exams) |
| `has_zero_approved` | `1 if a1 == 0 or a2 == 0` | an explicit flag for the exact-zero cluster, which is the highest-risk group |

```python
df["overall_approval_ratio"] = np.where(df["total_enrolled"] > 0,
                                        df["total_approved"] / df["total_enrolled"], 0.0)
```

**Why `np.where` and not `/`:** division by zero. Some records have
`enrolled = 0` in a semester. A raw division would produce `inf` or `nan`; `inf`
breaks scaling (`StandardScaler` gives `nan`), `nan` forces imputation and can leak.
`np.where(cond, a, b)` evaluates both branches, but the guard is on the *inputs*, and
the explicit `0.0` is a documented, stable convention ("no units registered → no
approval"). Note that `np.where` still evaluates the division, producing a
`RuntimeWarning` in some numpy versions — harmless because the value is discarded,
but worth knowing when you see the warning.

`has_zero_approved.astype("int8")` — booleans are stored as 0/1 so the numeric branch
can take them without a separate preprocessing rule.

**Leakage check:** all ten features use only information from the same row (no
cross-row statistics like means or group aggregates), which is why it is safe to run
this step *before* splitting. Nothing is learned from other students.

#### 5.3.3 `build_preprocessor()` — the `ColumnTransformer`

```python
numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
if scale:
    numeric_steps.append(("scaler", StandardScaler()))
numeric_pipe = Pipeline(numeric_steps)
```
- **Median imputation** — with zero missing values today this is a no-op, but the API
takes *partial* payloads, so a production path can genuinely have missing cells. The
  **median** (not mean) is chosen because grade distributions are heavily left-skewed
  by the exact-zero cluster; the mean would be dragged down by it and impute an
  unrealistically low grade. Imputation values are learned on the training fold only.
- **`scale` is conditional** — `StandardScaler` subtracts the fold-mean and divides by
  the fold standard deviation. Needed for anything that uses Euclidean distance or
  gradient magnitude (logistic regression, SVM, k-NN); **harmful nowhere but pointless
  for trees**, which are invariant to monotone transforms (a split at `x > 6.5` is the
  same as `(x−μ)/σ > (6.5−μ)/σ`). Skipping it for the forest and the booster makes them
  faster and the exported artefact smaller, and it demonstrates understanding in the
  viva.

```python
nominal_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                             min_frequency=onehot_min_frequency,
                             sparse_output=False)),
])
```
- **`most_frequent` for nominals** — a median is undefined for a category; the mode
  is the equivalent robust default (a missing `Course` becomes the most common course).
- **`OneHotEncoder`** — turns one categorical column of *k* levels into *k* 0/1
  columns, so the model never invents an order.
- **`min_frequency=20`** — every level with fewer than 20 students is folded into a
  single `infrequent_sklearn` column. **Why:** `Father's occupation` alone has 46
  levels, many with a handful of students. Those levels cannot support a reliable
  split; a tree that isolates 3 students is memorising, and sparse columns dilute
  `max_features="sqrt"`. This is the single biggest dimensionality reduction in the
  pipeline (36 raw → 129 encoded instead of ~200).
- **`handle_unknown="infrequent_if_exist"`** — at prediction time the API may receive a
  course code never seen in training. Without this, sklearn raises
  `ValueError: Found unknown categories`. With it, the unseen level maps to the
  infrequent bucket, so the service degrades gracefully instead of returning HTTP
  500. **This one argument is what makes the deployed model robust.**
- **`sparse_output=False`** — returns a dense array; required by
  `HistGradientBoostingClassifier` (which does not accept sparse input) and
  convenient for permutation importance. Cost: memory, irrelevant at this scale.

```python
return ColumnTransformer(
    transformers=[("num", numeric_pipe, numeric_cols),
                  ("cat", nominal_pipe, config.NOMINAL_FEATURES),
                  ("bin", "passthrough", config.BINARY_FEATURES)],
    remainder="drop",
    verbose_feature_names_out=False,
)
```
- `ColumnTransformer` applies a different transformer to different column subsets and
  concatenates the results. This is the sklearn-idiomatic way to express "different
  types need different treatment".
- `"passthrough"` — binary 0/1 columns are already model-ready; no transformation.
- **`remainder="drop"`** — anything not listed is discarded. **Why:** it is a
  *whitelist*. If a new column is added to the CSV and nobody classifies it, it is
  silently ignored rather than silently fed to the model as if it were numeric (which
  would be a leakage or nonsense-feature risk). Explicit exclusion is safer than
  accidental inclusion.
- **`verbose_feature_names_out=False`** — feature names come out as
  `Curricular units 2nd sem (approved)` instead of
  `num__Curricular units 2nd sem (approved)`. **Why:** the permutation-importance
  figure labels its axis with these names, and the reader should see the human column
  name, not the pipeline prefix.

`feature_names()` is a thin wrapper over `get_feature_names_out()` so any caller can
list the 129 encoded columns without knowing the internals.

#### 5.3.4 `build_model_pipeline()` — the leakage-proof assembly

```python
return Pipeline([
    ("engineer", FunctionTransformer(engineer, validate=False)),
    ("prep", build_preprocessor(scale=scale)),
    ("clf", estimator),
])
```

This 5-line function is the architectural heart of the project.

- **`Pipeline`** chains steps: `fit` fits each in order on the transformed output of
  the previous one; `predict` replays the transformations. Its `fit` is guaranteed to
  fit the scaler/imputer/encoder on **training rows only**. If you instead did
  `scaler.fit(X)` on the full dataset *before* `train_test_split`, the training would
  have seen the mean and standard deviation of the test set — a subtle leak that
  typically inflates the score by 1–3 points and collapses in production.
- **`FunctionTransformer(engineer)`** — lets a plain pandas function live inside the
  pipeline. `validate=False` says "do not run sklearn's input checks"; needed because
  `engineer` adds columns and sklearn would otherwise validate the output shape.
- **Why engineering *inside* the pipeline:** the exported `.joblib` then accepts a
  **raw** student record. If engineering happened outside, the API would have to
  duplicate the ten formulas — two copies of the same logic that drift apart. One
  artefact, one code path: the notebook, the CLI and the web service cannot disagree.
- **`scale` threading** — the caller (from `model_specs()`) decides; the default is
  `True`, which is the safe choice for an unknown estimator.

---

### 5.4 `src/eda.py` — Parts B and C: statistics and visualisation

#### 5.4.1 Setup lines that matter

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
```
**`matplotlib.use("Agg")` before importing pyplot** — selects a non-interactive
backend that renders straight to PNG. **Why:** on a headless server (and in this cloud
sandbox) there is no display; the default backend would try to open a window and
crash or hang. The order matters: the backend must be chosen before `pyplot` is
imported.

```python
sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"Dropout": "#d1495b", "Enrolled": "#edae49", "Graduate": "#00798c"}
```
`set_theme` centralises typography and grid styling so all 14 figures look like one
set. The **fixed class palette** (red / amber / teal) is used by every figure and the
web UI: colour is a *label* here, not decoration, so `Dropout` is red everywhere. It
is also colour-blind-reasonable (red vs teal differ in lightness, not only hue).

```python
warnings.filterwarnings("ignore")
```
Seaborn emits `FutureWarning`s and a `RuntimeWarning` from the guarded divisions
above. Silencing them keeps the run log readable; the alternatives (fixing each
warning, or leaving 40 lines of noise in the transcript) are worse for a submission
where the log is evidence.

#### 5.4.2 `descriptive_statistics()` — Part B, six operations

The brief asks for **at least three** descriptive operations. This function performs
six families and stores all of them.

**Operation 1 — five-number summary + mean/std.**
```python
desc = df[numeric].describe().T
```
`describe()` gives count, mean, std, min, 25 %, 50 %, 75 %, max; `.T` transposes so
rows are features (readable). This is the baseline table every dataset description
needs, and it is what exposes the huge ranges (approved units 0–26, age 17–70).

**Operation 2 — shape: skewness and kurtosis.**
```python
skew = df[numeric].skew()
kurt = df[numeric].kurtosis()
```
- *Skewness* measures asymmetry. 0 = symmetric; positive = long right tail. The grade
  columns are strongly positive (a large mass at 0 plus a tail up to 18.9), which is a
  *finding*, not a defect: it identifies the "passed nothing" cluster.
- *Kurtosis* (pandas reports **excess** kurtosis, so a normal distribution = 0)
  measures tail weight. High kurtosis means extreme values are more common than in a
  normal distribution — relevant because it argues *against* mean-based summaries.
- **Consequence used later:** these two numbers are the statistical justification for
  median imputation and for keeping outliers (Section 5.3.3).

**Operation 3 — dispersion via the IQR outlier rule.**
```python
q1, q3 = df[numeric].quantile(0.25), df[numeric].quantile(0.75)
iqr = q3 - q1
outliers = ((df[numeric] < q1 - 1.5*iqr) | (df[numeric] > q3 + 1.5*iqr)).sum()
```
The 1.5 × IQR fence is Tukey's rule: values beyond 1.5 box-lengths from the quartiles
are "unusual". **Why count rather than remove:** the count quantifies how much of the
signal is extreme (e.g. many zero-grade records), and the decision to *keep* them is
justified by the fact that they are the dropout cluster. This is the difference
between blindly applying a rule and interpreting it.

**Operation 4 — association with the target (numeric).**
```python
y_ord = df[TARGET].map({c: i for i, c in enumerate(TARGET_ORDER)})
corr_with_target = df[numeric].corrwith(y_ord).sort_values(key=abs, ascending=False)
```
Encodes the three classes as 0/1/2 and computes Pearson correlation of each numeric
feature with that code. **Why this is only a screening tool:** the encoding imposes an
order (Dropout < Enrolled < Graduate) that is only *approximately* meaningful, and
Pearson measures only *linear* association. It is used to rank features for the
heatmap, never to select features for the model. `key=abs` ranks by strength
regardless of direction; `.round(3)` keeps the JSON readable.

**Operation 5 — class-conditional means.**
```python
grouped = df.groupby(TARGET, observed=True)[numeric].mean().round(2)
```
The mean of every numeric feature *per outcome*. This is the table that produces the
headline insight of the whole project: semester-2 approved units average 1.94 / 4.68 /
6.18 across the three classes, while admission grade is flat. `observed=True` prevents
pandas from creating a row for unused categorical combinations.

**Operation 6a — one-way ANOVA for every numeric feature.**
```python
for c in numeric:
    groups = [g[c].dropna() for _, g in df.groupby(TARGET, observed=True)]
    f, p = stats.f_oneway(*groups)
```
ANOVA tests H₀: "the mean of this feature is the same in all three classes." The
F-statistic is between-group variance ÷ within-group variance; a large F (small p)
means the feature separates the classes. **Why report it:** it converts "the means look
different" into a defensible statistical statement, and the ranking by F gives an
objective feature ranking that is independent of any model. `dropna()` guards the
assumption (ANOVA needs complete cases).

**Operation 6b — chi-square + Cramér's V for every categorical feature.**
```python
table = pd.crosstab(df[c], df[TARGET])
chi, p, dof, _ = stats.chi2_contingency(table)
cramers_v = np.sqrt(chi / (table.values.sum() * (min(table.shape) - 1)))
```
- `crosstab` builds the contingency table (rows = category, columns = outcome).
- `chi2_contingency` tests independence: are outcomes distributed the same way within
  each category? Pearson's chi-square, no continuity correction by default here.
- **Cramér's V** rescales χ² to 0–1 so different tables are comparable:
  V = √(χ² / (n · (min(r, c) − 1))). Without it you cannot compare a 2×3 table
  (`Debtor`) with a 17×3 table (`Course`) — χ² grows with the number of cells.
- The result ranks `Tuition fees up to date` (V ≈ 0.43) top, which is exactly the
  variable the fairness audit later finds the model leans on most.

Everything is written to `descriptive_stats.json` with `json.dumps(indent=2)` so it is
human-readable and diff-able. The function **returns** the dict as well, so the
notebook can use it without re-reading the file.

#### 5.4.3 The six Part-C figures

`_save(fig, name)` is a tiny helper: `savefig(dpi=150, bbox_inches="tight")` then
`plt.close(fig)`. **Why `plt.close`:** matplotlib keeps every figure in global memory;
in a loop over 14 figures that leaks tens of MB and, in a long-lived process, slows
everything down. `bbox_inches="tight"` removes the white border so the figure embeds
cleanly in the report.

**Figure 1 — `plot_target_distribution`.** Two panels: a bar chart with counts and
percentages annotated (`ax.text(i, v + 25, ...)` places the label just above the bar)
and a pie chart of shares. **Why both:** the bar answers "how many", the pie answers
"what proportion" at a glance, and together they make the imbalance impossible to miss
— which is the single most important fact about the dataset.

**Figure 2 — `plot_numeric_distributions`.** A 2×3 grid of histograms with KDE curves,
split by outcome:
```python
sns.histplot(data=df, x=col, hue=TARGET, hue_order=TARGET_ORDER, palette=PALETTE,
             kde=True, element="step", stat="density", common_norm=False, ax=ax,
             legend=(col == cols[0]))
```
- `hue` splits by class; `hue_order` keeps the legend order stable.
- `stat="density"` makes the y-axis a probability density so classes of different size
  are comparable.
- **`common_norm=False`** is essential: by default seaborn normalises across all hue
  levels, which would shrink the small "Enrolled" curve into invisibility and make the
  visual comparison misleading. With it, each class is normalised to its own area.
- `element="step"` draws outlines instead of filled bars so overlapping distributions
  stay readable.
- `legend=(col == cols[0])` puts one legend on the whole figure instead of six.

**Figure 3 — `plot_correlation_heatmap`.** Pearson correlations among the 14 features
most associated with the target, with a triangular mask:
```python
mask = np.triu(np.ones_like(sub, dtype=bool), k=1)
sns.heatmap(sub, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True)
```
- `np.triu(..., k=1)` hides the upper triangle, which duplicates the lower one — half
  the ink, same information.
- `center=0` with a diverging colormap makes "no correlation" visually neutral;
  `vmin/vmax=±1` fixes the scale so colours mean the same in every cell.
- **The finding:** the two semesters' approved counts correlate at ~0.90. That is
  multicollinearity — it does not hurt trees, but it does make linear coefficients
  unstable, and it is *the* reason ratio features (`grade_change`, `approved_change`)
  are useful: they capture the difference that the raw correlated columns blur.

**Figure 4 — `plot_boxplots`.** Box plots of four key variables by outcome. A box shows
median (line), IQR (box), 1.5-IQR whiskers and individual outliers (dots). **Why:**
the report can state "the median approved-units for dropouts is 0 while for graduates
it is 6" with a picture that also shows the overlap — i.e. it shows *why* the problem
is not trivial despite the strong signal.

**Figure 5 — `plot_categorical_patterns`.** Stacked 100 % bars:
```python
share = pd.crosstab(df[col], df[TARGET], normalize="index") * 100
share.plot(kind="bar", stacked=True, ...)
```
`normalize="index"` converts counts to row percentages, so subgroups of different
sizes are comparable ("of the students in arrears, 63 % dropped out" vs "of those up
to date, 23 %"). **Why this matters:** it is the picture that motivates the fairness
audit — the outcome composition changes drastically between financial subgroups.

**Figure 6 — `plot_performance_scatter`.** Left: a scatter of semester-1 vs semester-2
approved units, coloured by outcome, on 1,500 sampled points (`df.sample(1500,
random_state=RANDOM_STATE)` — sampling for legibility, seed for reproducibility).
Right: a KDE of the semester-2 approval *ratio* by class.
**Why:** the scatter shows the near-diagonal structure (students who passed semester 1
also passed semester 2) and the large mass at the origin (the dropout cluster). The KDE
shows the three classes separated on the *ratio* scale, which is the engineered feature
the model will actually use — a visual justification for feature engineering.

`run(df)` orchestrates B and C and returns the stats dict; `__main__` lets
`python -m src.eda` regenerate just this stage.

### 5.5 `src/train.py` — Parts E and F: splitting, cross-validation and tuning

**What it is:** 247 lines that turn a cleaned table into six tuned, exported,
reproducible models, plus the evidence (per-fold scores) that the tuning was honest.
**Why one file for E and F:** the split and the cross-validation are the same
experiment viewed from two distances; separating them would force the CV splitter to
be passed around and risk two different fold definitions.

#### 5.5.1 `model_specs()` — the model zoo

Each entry is a dictionary of four things: a **factory** (a zero-argument function
that builds a fresh, unfitted estimator — a lambda, so each CV fold gets a clean
object), a **params** search space, a **scale** flag, and a **n_iter** budget.

**`dummy_most_frequent`** — always predicts the most common class. **Why it is in the
project at all:** it is the *baseline*. Without it, 76 % accuracy sounds good; next to
a model that scores 49.9 % by ignoring the data, 76 % is properly interpreted as
"26 points above a trivial rule, and 0.49 macro-F1 above a trivial rule". Every
respectable evaluation includes a majority/random baseline, and the assignment's
"compare with another model" mark is partly about this.

**`logistic_regression`** — the linear reference model.
```python
LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE)
params: {"clf__C": loguniform(1e-3, 1e2)}
```
- `max_iter=3000` — lbfgs needs more than the default 100 iterations to converge on 129
  standardised features; without it sklearn emits `ConvergenceWarning` and the
  coefficients are half-trained (silently worse model).
- `class_weight="balanced"` — re-weights the loss by `n_samples / (n_classes * count)`,
  so a mistake on the 794 "Enrolled" students counts ~2.8× as much as a mistake on the
  2,209 "Graduates". **Why:** it is a cheap, principled way to stop the majority class
  dominating, and it is what makes a linear model competitive here.
- `C` is the **inverse** regularisation strength: small C = strong L2 penalty = simpler
  model. Searching over `loguniform(1e-3, 1e2)` covers five orders of magnitude, which
  *cannot* be done sensibly with a linear grid (a grid of 0.001…100 with 6 points
  would almost certainly miss the optimum). `loguniform` draws uniformly in log space.
- Note the absence of `penalty` / `solver`: scikit-learn 1.9 deprecated the
  `penalty` argument in favour of `l1_ratio`, so the project keeps the default L2 and
  promotes `lbfgs`, and documents the choice instead of shipping a `FutureWarning`.

**`knn`** — the non-parametric, distance-based instance-based learner.
```python
params: {n_neighbors: range(3, 42, 2), weights: ["uniform", "distance"], p: [1, 2]}
```
- `n_neighbors` odd values 3…41: odd so a binary tie is impossible, wide because the
  optimal k on 3,539 rows is not predictable.
- `weights="distance"` — nearer neighbours vote more; useful when the classes overlap.
- `p=1` (Manhattan) vs `p=2` (Euclidean) — which distance works better depends on the
  feature geometry; on this data Manhattan wins (p=1).
- **Why k-NN is here:** it is the clearest demonstration that *scaling matters*. With
  `Age` up to 70 and `GDP` in single digits, unscaled Euclidean distance would be
  dominated by age alone. k-NN is the model whose score would collapse without the
  `StandardScaler`.

**`svm_rbf`** — the kernel model.
```python
SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=...)
params: {C: loguniform(1e-1, 1e3), gamma: loguniform(1e-4, 1e0)}
```
- `probability=True` enables **Platt scaling** (an internal 5-fold logistic calibration
  fitted after the SVM) so `predict_proba` exists. **Why it is needed:** the ROC-AUC
  scorer and the API both require probabilities; without it sklearn refuses the scorer
  and the service cannot report a confidence. It also makes the SVM slower — a real
  trade-off, documented rather than hidden.
- `C` (misclassification penalty) and `gamma` (RBF width) are the two knobs that
  control the bias/variance balance; both are searched over four orders of magnitude.
  The winning values, C ≈ 214 and γ ≈ 7e-4, describe a fairly smooth boundary with
  expensive mistakes — consistent with the data being nearly separable but noisy.

**`random_forest`** — the allocated primary model.
```python
RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", n_jobs=-1, random_state=...)
params: {n_estimators: [300,500,800], max_depth: [None,8,12,16,24],
         min_samples_leaf: [1,2,4,8], max_features: ["sqrt","log2",0.3]}
```
- `n_estimators` — number of trees. More trees = lower variance with diminishing
  returns; 500 is where the curve flattens (the search confirms 500 beats 300 and
  ties 800, at less cost).
- `max_depth` — the main capacity control. `None` = fully grown trees (memorise the
  training set); the winning value is 12.
- `min_samples_leaf` — minimum rows in a leaf. Raising it smooths the tree; it is the
  second regulariser and it matters most on the rare "Enrolled" class.
- `max_features` — how many features each split may consider. `"sqrt"` = √129 ≈ 11,
  `"log2"` = 7, `0.3` = 39. This is the *random subspace* part of the algorithm; a
  smaller value decorrelates the trees (better ensemble) but weakens each one. 0.3 won.
- `class_weight="balanced_subsample"` — like `balanced`, but recomputed **inside each
  bootstrap sample**. **Why the subsample variant:** the plain `balanced` weights are
  computed once on the full training set and can make a bootstrap that happens to
  contain few "Enrolled" rows over-weight them wildly; per-sample weights are the
  statistically consistent choice for bagging.
- `n_jobs=-1` — use all cores for fitting. On this 2-core VM the forest still takes
  ~20 s; on a laptop it is a few seconds.

**`gradient_boosting`** — the modern boosted-tree comparator.
```python
HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1,
                               n_iter_no_change=20, random_state=...)
params: {learning_rate: [.05,.1,.2], max_iter: [200,400],
         max_leaf_nodes: [15,31,63], min_samples_leaf: [10,20,40],
         l2_regularization: [0,0.1,1.0]}
```
- **`Hist` prefix** — histogram-based binning of continuous features (255 bins), which
  is what makes gradient boosting fast enough to tune at all; it is the sklearn
  implementation of LightGBM-style boosting.
- `early_stopping=True` + `validation_fraction=0.1` + `n_iter_no_change=20` — the model
  holds out 10 % of *its own training data* to detect when validation loss stops
  improving for 20 iterations, then stops. **Why:** it caps the compute (the original
  grid without it was killed after 16 minutes) and acts as a regulariser, so the search
  can be smaller without under-fitting.
- `learning_rate` × `max_iter` is the classic trade-off: many small steps generalise
  better but cost more; the search picked a small rate (0.05) with 200 iterations.
- `l2_regularization` penalises leaf values — the boosting analogue of ridge.
- **Why include it:** it is the strongest *different* inductive bias in the zoo (trees
  built sequentially on residuals vs in parallel on bootstraps), so the Part-G
  comparison is scientifically meaningful rather than "four flavours of the same model".

#### 5.5.2 `split_data()`

```python
return train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
```
- **`stratify=y`** — preserves the class proportions in both partitions. Dropout 32.1 %
  / Enrolled 18.0 % / Graduate 49.9 % in the full data becomes 284 / 159 / 442 in the
  test set. **Why:** a random split could (with 794 Enrolled students) produce a test
  set with only 130 of them, making per-class metrics noisier and the comparison
  unfair; stratification removes that lottery. It is also *why* the reported
  per-class scores are trustworthy at this dataset size.
- **`random_state=42`** — with a fixed seed the exact 885 rows are always the same, so
  the numbers in `REPORT.md` can be re-derived byte-for-byte by anyone.

#### 5.5.3 `main()` — the orchestration, step by step

```python
df = clean(load_raw())
X_train, X_test, y_train, y_test = split_data(df)
train_out = X_train.assign(**{config.TARGET: y_train})
train_out.to_csv(config.DATA_PROCESSED / "train.csv", index=False)
```
- Cleaning happens **before** the split; engineering happens **inside** the pipeline.
  This split of responsibilities is deliberate: `clean` only removes impossible rows and
  fixes types (no statistics), so it cannot leak; `engineer` adds columns row-wise, so
  it is safe either way — putting it inside the pipeline is about *serving*, not leakage.
- **Writing `train.csv` / `test.csv` to disk** — **why:** every later stage
  (`evaluate.py`, `fairness.py`, `app.py`) reads the *same bytes*. If evaluation
  re-derived the split from a different seed or a different cleaning order, the
  "hold-out" model would have been trained on rows the evaluator thinks are unseen.
  Persisting the split turns a convention into a guarantee, and makes the whole
  experiment auditable by opening a CSV.
- `index=False` — no pandas row numbers in the CSV (they would become a fake feature if
  someone re-read the file carelessly).

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```
- **`StratifiedKFold`** — each fold keeps the class proportions. **Why not plain
  `KFold`:** with 18 % "Enrolled", a random fold could contain very few of them, so the
  fold's macro-F1 would swing wildly and the tuning would chase noise.
- `shuffle=True` + `random_state` — the rows are sorted by class in the source file, so
  without shuffling the first fold would be all Dropouts. `shuffle=True` is mandatory
  here, and the seed makes it reproducible.

```python
cv_path = config.METRICS_DIR / "cv_results.json"
cv_results = json.loads(cv_path.read_text()) if cv_path.exists() else {}
```
**The resume mechanism.** On start, existing results are loaded; only models named on
the command line are recomputed. **Why:** the full search takes tens of minutes on a
2-core VM and gradient boosting is the slow one. If the run dies at model 5, restarting
from zero wastes 40 minutes. This is engineering pragmatism that also protects the
project: a re-run for one model cannot silently change the others' numbers.
```bash
python -m src.train                # all models
python -m src.train gradient_boosting   # just one
```

```python
search = RandomizedSearchCV(pipe, spec["params"], n_iter=spec["n_iter"], cv=cv,
                            scoring=config.PRIMARY_METRIC, refit=True,
                            random_state=42, n_jobs=-1)
search.fit(X_train, y_train)
best = search.best_estimator_
```
- **Why randomised and not grid search:** the forest space is 3 × 5 × 4 × 3 = 180
  combinations × 5 folds = 900 fits. Random search samples 25 of them and, as Bergstra
  & Bengio (2012) showed, finds an equally good configuration far more often, because
  only a few hyper-parameters actually matter and random draws explore each dimension
  independently. This is a *defensible* choice with a citation, which is what the
  brief's "justify" mark wants.
- **`scoring=PRIMARY_METRIC`** — the search maximises macro-F1, not accuracy. This is
  the mechanism by which the whole "accuracy is misleading" argument becomes
  operational.
- **`refit=True`** — after choosing the best hyper-parameters, retrain on the *whole*
  training partition (not just the winning fold) and expose that model as
  `best_estimator_`. **Why:** the final model should use all available training data.
- **`cv=cv`** — the *same* splitter object is reused for every model, which is what
  makes the paired t-test in Part G valid: model A and model B are compared on
  identical folds.
- `n_jobs=-1` parallelises over folds/parameter settings.

```python
best_params = {k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
               for k, v in search.best_params_.items()}
```
- The `clf__` prefix comes from pipeline naming (`step_name__param`); stripping it makes
  the JSON readable.
- **`.item()`** — `loguniform` returns numpy scalars (`np.float64`), which
  `json.dumps` cannot serialise. `.item()` converts to a native Python `float`. This is
  a real crash that was hit and fixed; it is worth mentioning in the viva as an example
  of "the report's JSON is a program's output, not a hand-written table".

```python
scores = fold_scores(best, X_train, y_train, cv)
```
`cross_validate` re-runs the *already tuned* pipeline on the 5 folds and returns every
metric in `config.SCORING` for every fold. **Why re-run:** `best_score_` is the score of
the winning candidate at search time and only for the selection metric; Part G needs
per-fold values for all four metrics to compute standard deviations and paired
t-tests. `fold_scores` keeps every number, not just the mean — important because a mean
of 0.72 hiding folds of 0.55 and 0.90 is a very different model from one with 0.71–0.73.

```python
joblib.dump(best, config.MODELS_DIR / f"{name}.joblib")
```
**Why joblib and not pickle:** joblib is the sklearn-recommended serialiser — it is
faster and more memory-efficient for large numpy arrays, which is exactly what a
500-tree forest is. The stored object is the **whole pipeline**, so loading it needs no
knowledge of the preprocessing.

`plot_validation_curve(best, ...)` is called only for the forest, and only to produce
Figure 14. **Why a validation curve in addition to the search:** the search reports the
best value; the curve shows the *shape* around it (under-fitting → sweet spot →
over-fitting) which is the evidence for the bias-variance discussion. Reusing the
fitted pipeline as the estimator means the curve isolates one parameter against the already-tuned rest.

#### 5.5.4 The two training figures

**Figure 13 — `plot_cv_stability`.** A box plot (plus jittered points) of the 5 fold
scores of each model. **Why:** it shows both the *level* and the *stability*. The
random forest's spread (σ ≈ 0.010) is tighter than k-NN's (σ ≈ 0.017), which is a
practical argument for choosing it even where the means are close. `stripplot` overlays
the 5 raw points so nobody can mistake a box for a large sample.

**Figure 14 — `plot_validation_curve`.**
```python
validation_curve(best_rf, X_train, y_train, param_name="clf__max_depth",
                 param_range=[2,4,6,8,12,16,24], cv=cv, scoring="f1_macro")
```
For each depth it trains 5 models and returns train and validation scores. The plot
shows the training curve rising monotonically (deeper = fits training data better) while
the CV curve flattens and dips — the textbook picture of over-fitting. **Why it earns
marks:** it is direct evidence that the chosen depth (12) sits in the flat region rather
than on the training-score peak, i.e. the model was selected for *generalisation*.

---

### 5.6 `src/evaluate.py` — Part G: evaluation and comparison

**What it is:** the only module allowed to open `test.csv`. Everything it writes is a
Part-G deliverable: comparison table, confusion matrix, ROC/PR curves, permutation
importance, learning curve and paired t-tests.

#### 5.6.1 `_proba()` — one probability interface for all models

```python
def _proba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    scores = model.decision_function(X)
    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
```
**Why it exists:** AUC and PR curves need scores, but not every estimator exposes
probabilities. All models here happen to have `predict_proba` (the SVM because of
`probability=True`); the fallback min-max-normalises a `decision_function` output so
the function still works if a model is added later. The `+1e-9` avoids division by zero
when all scores are identical (e.g. a degenerate model). Note that min-max-normalised
margins are **not** calibrated probabilities — acceptable for ranking-based metrics
(AUC, PR), not for reporting a confidence to a student; the API only ever serves the
primary model, which does have real probabilities.

#### 5.6.2 `evaluate_models()` — eight metrics, each with a purpose

```python
pred = model.predict(X_test)
t0 = time.perf_counter(); pred = ...; infer_ms = (perf_counter()-t0)*1000/len(X_test)
```
**Why measure latency inside the evaluation:** deployment feasibility is Part H, and
"milliseconds per row" is the number that decides whether a synchronous HTTP endpoint is
viable. Measuring it here means the comparison table contains both quality and cost,
which is what an engineering decision needs.

| metric | code | what it answers | why it is included |
|---|---|---|---|
| accuracy | `accuracy_score` | share of correct predictions | the intuitive baseline, and the number that exposes the imbalance trap |
| balanced accuracy | `balanced_accuracy_score` | mean of per-class recalls | the multi-class analogue of "sensitivity", insensitive to class size |
| macro-F1 | `f1_score(average="macro")` | unweighted mean of the 3 class F1s | **the selection metric**; a model that ignores "Enrolled" is punished |
| weighted-F1 | `f1_score(average="weighted")` | F1 weighted by class support | the "realistic" view of what a user experiences, since Graduates dominate |
| ROC-AUC (OvR, weighted) | `roc_auc_score(multi_class="ovr", average="weighted")` | ranking quality, class-size weighted | threshold-free measure of separability; the standard for imbalanced multi-class |
| MCC | `matthews_corrcoef` | correlation between prediction and truth across all classes | a single balanced number that stays honest under imbalance (−1…+1) |
| Cohen's kappa | `cohen_kappa_score` | agreement above chance | shows how much better than "guessing with the class priors" the model is |
| latency | time per row | cost | feasibility for deployment (Part H) |

**Why so many:** each one can be gamed or misunderstood; a table where all eight point
the same way is a robust conclusion. Concretely: random forest accuracy 0.7616 and
gradient boosting 0.7627 — GB "wins" on accuracy, but RF wins on macro-F1 (0.7095 vs
0.7087) and MCC, and the paired t-test says the difference is noise. Reporting only one
metric would have produced a false "winner".

`labels=list(model.classes_)` in the AUC call is a subtle correctness detail: it tells
the scorer which column of `proba` belongs to which class, guarding against a
probability matrix whose column order differs from the label order.

#### 5.6.3 `plot_confusion()` — the most informative single figure

```python
cm = confusion_matrix(y_test, pred, labels=config.TARGET_ORDER)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
```
- Two panels: raw **counts** and **row-normalised** values. **Why both:** counts tell you
  how many students are affected (a business number); row-normalisation divides by the
  true class size, turning each row into a **recall** (a statistical number). A reader
  who sees only counts will under-rate the "Enrolled" row because that class is small.
- `labels=TARGET_ORDER` forces the axes into the documented order regardless of what
  `model.classes_` happens to be.

For the primary model the matrix is

```
                 pred Dropout  pred Enrolled  pred Graduate
actual Dropout         204            46            34
actual Enrolled         29            85            45
actual Graduate         11            46           385
```

Reading it out loud (this is the paragraph an examiner wants):

- 204 of 284 dropouts are caught (**recall 0.718**) — the model finds ~72 % of the
  students who will leave, which is the operational purpose of the system.
- 46 dropouts are misread as "Enrolled" and 34 as "Graduate" — the 34 are the dangerous
  errors (a student at risk being told they are fine).
- "Enrolled" is where the model is weakest: **precision 0.480**, recall 0.535, F1 0.506.
  79 of 159 are confused with the adjacent classes. **Why this is expected:** "Enrolled"
  is a *censored* label — the student has neither failed out nor finished, so their
  record looks like a "Graduate" who simply has not accumulated enough units yet, and
  like a "Dropout" who has not yet left. The two errors are structurally symmetric,
  which is exactly what the matrix shows (45 → Graduate, 29 from Dropout).
- Graduates are handled well: recall 0.871, precision 0.830.

The per-class block is then computed **explicitly from the matrix** rather than by
calling `precision_recall_fscore_support`, so the report's arithmetic is transparent:
`precision = tp / column_sum`, `recall = tp / row_sum`, `f1 = 2·tp / (row_sum +
column_sum)`. A reviewer can verify every number by hand — that is the point.
`classification_report(..., zero_division=0)` is also stored for completeness.

#### 5.6.4 `plot_roc()` — one-vs-rest ROC

```python
y_bin = label_binarize(y_test, classes=config.TARGET_ORDER)
fpr, tpr, _ = roc_curve(y_bin.ravel(), proba.ravel())
auc = roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
```
- **Multi-class → binary:** `label_binarize` creates three one-vs-rest indicator
  matrices ("is this student a Dropout?", etc.).
- **`.ravel()`** flattens both the 885×3 truth matrix and the 885×3 probability matrix
  into 2,655 pairs and computes a single micro-averaged ROC. **Why this is acceptable
  and where it is limited:** micro-averaging weights every (student, class) pair
  equally, so the curve is dominated by the frequent classes — useful as a summary,
  which is why the legend also prints the *weighted* OvR AUC computed separately. The
  rigorous per-class curves are in Figure 10; the two figures together cover both views,
  and the report says which is which rather than pretending the ravel version is a
  per-class curve.
- The diagonal dashed line is the "random guessing" reference; any curve above it has
  skill.

AUC 0.9045 means: pick one student from class *c* and one from another class at random;
with 90 % probability the model gives the class-*c* student the higher score for class
*c*. It is threshold-free, so it is not affected by the 0.5 decision cut-off.

#### 5.6.5 `plot_precision_recall()` — where the model is actually weak

```python
prec, rec, _ = precision_recall_curve(y_bin[:, i], proba[:, i])
axes[i].axhline(y_bin[:, i].mean(), ls="--", label=f"baseline {y_bin[:,i].mean():.2f}")
```
- **Why PR curves when we already have ROC:** under imbalance, ROC looks optimistic
  because the false-positive rate has a huge denominator (all non-class students). The
  PR curve's baseline is the *prevalence* (0.18 for Enrolled, 0.50 for Graduate), so it
  shows honestly how hard the rare class is. The dashed baseline is drawn *from the
  data* rather than assumed at 0.5 — a detail many student projects get wrong.
- Enrolled (middle panel) hugs its baseline much more closely than the other two: the
  visual statement of the 0.506 F1.

#### 5.6.6 `plot_importance()` — permutation importance

```python
res = permutation_importance(model, X_test, y_test, scoring="f1_macro",
                             n_repeats=5, random_state=42, n_jobs=-1)
```
**What it does:** shuffle one column of the *test* set, re-score, and measure how much
macro-F1 drops. Repeat 5 times (the model is non-deterministic in its interactions, and
repeating gives an error bar).

**Why permutation and not `feature_importances_` (impurity importance):**
- impurity importance is computed on training data, is biased toward high-cardinality
  and continuous features, and cannot be compared across models;
- permutation importance is measured on held-out data with the *actual metric of
  interest*, so it answers "how much does the deployed score depend on this column?"
  and it is model-agnostic.
Cost: it requires 129 columns × 5 repeats × 885 rows of prediction — fast here, expensive
for a large model. The trade-off is stated rather than hidden.

**The result** (top six, drop in macro-F1 when shuffled):

| feature | importance |
|---|---:|
| Curricular units 2nd sem (approved) | 0.242 |
| Curricular units 1st sem (approved) | 0.081 |
| Curricular units 2nd sem (enrolled) | 0.042 |
| Tuition fees up to date | 0.030 |
| Curricular units 1st sem (enrolled) | 0.018 |
| Age at enrollment | 0.012 |

**Interpretation that earns marks:** one variable carries a quarter of the model's
skill (semester-2 passes), and the top five are all academic-progress or financial
variables. Nothing demographic dominates — which is the empirical basis for the ethical
argument in Part H. It also matches the EDA (Section 5.4.2, Operation 5) and the
correlation heatmap, so three independent methods agree.

#### 5.6.7 `plot_learning_curve()`

```python
learning_curve(model, X_train, y_train, cv=StratifiedKFold(5),
               train_sizes=np.linspace(0.1, 1.0, 6), scoring="f1_macro")
```
Trains the model on 10 %, 28 %, 46 %, 64 %, 82 % and 100 % of the training data, five
times each (once per fold), and plots training vs cross-validated score. **Why:** it
answers the question the examiner will ask — "would more data help?". If the CV curve
is still rising at 100 %, more students would improve the model; if it has flattened,
the limitation is the features or the label noise, and collecting more of the same data
is pointless. The gap between the two curves is the variance the model still carries.

#### 5.6.8 `paired_tests()` — is the difference real?

```python
t, p = ttest_rel(base, other)   # base, other = the 5 fold scores of two models
```
**Why a *paired* test:** both models were evaluated on the *same five folds*, so the
fold-to-fold difficulty is a shared nuisance factor. A paired test removes it and is
far more powerful than comparing two independent means. The null hypothesis is "the two
models have the same mean macro-F1 across folds".

Results:

| comparison | mean diff | t | p | significant? |
|---|---:|---:|---:|---|
| RF vs Logistic Regression | −0.003 | −0.395 | 0.713 | no |
| RF vs SVM (RBF) | −0.001 | −0.241 | 0.821 | no |
| RF vs Gradient Boosting | +0.003 | +0.640 | 0.557 | no |
| RF vs k-NN | +0.060 | +8.306 | 0.001 | **yes** |

**How to read this honestly:** with only 5 folds the test has low power, so "not
significant" means "no evidence of a difference", not "proven identical". The correct
conclusion is: RF, LR, SVM and GB are statistically indistinguishable on this data,
k-NN is clearly worse, and the choice among the top four must therefore be made on
non-statistical grounds (interpretability, cost, calibration). That is a stronger and
more defensible statement than "my model is the best", and it is exactly the kind of
nuance the 8-mark evaluation criterion rewards.

#### 5.6.9 `main()`

```python
test_df = pd.read_csv(config.DATA_PROCESSED / "test.csv")
for c in config.NOMINAL_FEATURES:
    test_df[c] = test_df[c].astype(str)
```
**Why re-cast the nominals after reading the CSV:** `to_csv` writes everything as text,
and `read_csv` infers `int64` for columns like `Course`. Without the cast, the pipeline's
`ColumnTransformer` would route those columns to the *numeric* branch (they are in
`NOMINAL_FEATURES`, so the transformer selects them by name — but `OneHotEncoder` on an
int column still works while `SimpleImputer(most_frequent)` may behave differently and
the string categories would not match the training vocabulary). Casting restores exactly
the dtype the pipeline was fitted on. **This is the classic "works in the notebook,
breaks in production" dtype bug**, and it is handled explicitly.

Everything is then written to `test_metrics.json`, including the raw confusion matrix,
the per-class table, the importance list, the t-tests and the full comparison records—
so the report can be regenerated from JSON alone. The final print is the one-line
summary that a CI job or a marker can read.

---

### 5.7 `src/fairness.py` — Part H: subgroup audit

**What it is:** 106 lines that answer "does the model work equally well for every group
of students?" **Why it exists:** aggregate accuracy of 76 % can hide a model that is
97 % accurate for one group and 60 % for another. Deploying such a model to allocate
support would systematically fail the group that needs it most. This module makes that
risk measurable.

```python
ATTRIBUTES = {"Gender": {1: "male", 0: "female"},
              "Scholarship holder": {1: "scholarship", 0: "no scholarship"},
              "Tuition fees up to date": {1: "fees up to date", 0: "fees in arrears"},
              "Debtor": {1: "debtor", 0: "not a debtor"}}
```
**Why these four:** gender is the classic protected attribute; the other three are
*administrative* attributes the model is allowed to use but which correlate with
socio-economic status, so they are the realistic proxy-discrimination risk. Mapping the
codes to labels is not cosmetic — the JSON must be readable by a non-programmer on an
ethics committee.

```python
def age_band(age):
    return pd.cut(age, bins=[0,20,25,35,200], labels=["<=20","21-25","26-35","36+"]).astype(str)
```
**Why band age instead of using it raw:** a per-year breakdown would produce 46 groups,
most with fewer than 20 students, and each estimate would be noise. `pd.cut` creates
interpretable bands that match how universities think about "mature students". The
`200` upper bound is an open-ended catch-all; `.astype(str)` avoids categorical-dtype
surprises in the groupby.

```python
if mask.sum() < 20:
    continue
```
**The minimum-group-size rule.** Below ~20 students, a single prediction moves the
reported recall by 5 percentage points, so publishing it would invite false conclusions.
Skipping small groups is an honest limitation, and it is stated in the report rather
than silently producing a number.

```python
def _row(...):
    return {"attribute", "subgroup", "n", "accuracy", "macro_f1",
            "dropout_recall", "flagged_dropout_share", "actual_dropout_share"}
```
Why each:
- `n` — the reader must be able to judge the reliability of the row.
- `accuracy`, `macro_f1` — overall quality per group.
- **`dropout_recall`** — the metric that matters operationally: of the students who
  actually dropped out in this group, what fraction did we flag? A low value means the
  system fails to help that group.
- **`flagged_dropout_share` vs `actual_dropout_share`** — a pair that exposes
  *over-flagging*: if a group is flagged at 40 % while only 20 % of it drops out, the
  system is over-reacting for that group (and its precision is poor), which is a
  burden, not a benefit.
- `recall_score(..., labels=["Dropout"], average="macro")` is the idiomatic way to get
a single-class recall in a multi-class setting.

`gaps()` computes max − min across the subgroups of each attribute for three quantities
(recall, accuracy, flag rate). **Why max−min and not a statistical test:** it is the
same quantity a regulator computes for a *demographic-parity*-style check, it is
trivially explainable, and with small groups a test would be either underpowered or
over-powered. The number is a screening flag, not a verdict — the report says so.

The measured gaps:

| attribute | dropout-recall gap | accuracy gap | flag-rate gap |
|---|---:|---:|---:|
| Tuition fees up to date | **0.386** (0.957 vs 0.571) | 0.154 | 0.702 |
| Age band | 0.325 (0.905 vs 0.579) | 0.150 | 0.370 |
| Scholarship holder | 0.183 | 0.096 | 0.243 |
| Debtor | 0.165 | 0.020 | 0.279 |
| Gender | **0.013** | 0.044 | 0.170 |

**The honest interpretation** (and this is the paragraph that earns the ethics marks):
the model is essentially fair on **gender** (1.3-point recall gap) but has a large gap
on **fee status** — it catches 95.7 % of dropouts among students in arrears and only
57.1 % among those up to date. That is not necessarily "bias": fee arrears are a
direct, strongly predictive risk signal, so the model is more confident in a group where
it has more evidence. But the *consequence* is unequal service: students who are
financially fine but academically at risk are under-detected. The mitigation
recommended in Part H is class-conditional thresholds or a per-group precision floor,
plus human review — not deleting the variable, which would only hide the disparity.

### 5.8 `src/app.py` — Part H: the scoring service

**What it is:** a FastAPI application (134 lines) that loads one exported pipeline and
exposes it over HTTP with validation, logging, health checks and a human-in-the-loop
disclaimer. **Why FastAPI and not Flask:** it gives automatic request validation from
Pydantic type hints (422 errors instead of 500s), automatic OpenAPI documentation at
`/docs`, and async-capable performance — for free, in fewer lines. **Why a web service
at all:** the assignment's deployment mark is about more than "run the script"; a
service is the realistic form in which a university would consume a model.

#### 5.8.1 Startup: logging, artefact loading, defaults

```python
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("student-success-api")
```
**Why structured logging:** every prediction is logged as a JSON line with a timestamp
and level, so a monitoring system can parse it. `logger` rather than `print` because
print has no levels, no timestamps and no way to route to a file or aggregator.

```python
MODEL_PATH = config.MODELS_DIR / f"{config.PRIMARY_MODEL}.joblib"
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
```
- One artefact, loaded **once at import time** (not per request) — loading a 29 MB
  forest per request would dominate latency.
- **`... else None`** — the service must start even if the model is missing, so that
  `/health` can report the problem instead of the process crashing in a boot loop.
  That is the difference between a debuggable container and an opaque restart loop.
- The whole preprocessing lives inside this object, so the request path contains no
  feature-engineering code at all — the single most important reliability property here.

```python
_train = pd.read_csv(config.DATA_PROCESSED / "train.csv")
DEFAULTS = {}
for c in _train.columns:
    if c == config.TARGET: continue
    DEFAULTS[c] = float(_train[c].median()) if is_numeric else str(_train[c].mode().iloc[0])
```
**What this does:** builds a "typical student" — the median of every numeric column and
the mode of every categorical one, computed on the *training partition only*.

**Why it exists:** the UI and a counsellor will not have all 36 fields (nobody types
`Father's occupation` into a form). `build_row` starts from these defaults and overwrites
the fields the caller supplied. So the API is usable with 14 fields and degrades
gracefully instead of demanding 36.

**Why median/mode and not 0:** a missing `Age` filled with 0 would create a
17-year-old's record with age 0 — an out-of-distribution input on which the forest's
behaviour is arbitrary. The median puts the record in the middle of the training
distribution, which is the least surprising guess and keeps the *other* fields'
contributions meaningful.

**Why the training partition:** it must be the same distribution the model was fitted
on. Using the full dataset would leak test statistics into the serving path.

#### 5.8.2 `StudentRecord` — the schema as documentation

```python
class StudentRecord(BaseModel):
    admission_grade: float = Field(0, ge=0, le=200, alias="Admission grade")
    ...
    model_config = {"populate_by_name": True}
```

- **`Field(..., ge=, le=)`** — bounds. `age: int = Field(19, ge=16, le=90)` means a
  request with `age = 5` is rejected with **HTTP 422** and an explanatory JSON body,
  *before* any model code runs. **Why this matters:** silent garbage-in is the most
  common production failure. A model that receives `age = 5` will still return a
  confident probability — it has no idea the input is impossible. Validation at the
  boundary is the only place to catch it.
- **`alias="Admission grade"`** — the JSON keys use the exact dataset column names, so
  a caller can copy a row from the CSV and post it directly; the Python attributes stay
  PEP-8 snake_case. `populate_by_name=True` allows both spellings, which is what makes
  the HTML form (which sends column names) and Python callers (which send attribute
  names) both work.
- **`Literal[0, 1]`** for the binary flags — a boolean variable should not accept 2.
  Pydantic rejects it with a 422 listing the allowed values.
- **Only 14 fields** — the ones a counsellor realistically has. **Why deliberately
  incomplete:** data minimisation. Every field the API does not accept is a field it
  cannot store, leak or be pressured to reveal. This is the privacy argument from
  Part H expressed as a type signature.
- **No name, no student ID, no email.** The service is structurally incapable of
  identifying a person.

#### 5.8.3 `build_row()`

```python
row = dict(DEFAULTS)
row.update(payload.model_dump(by_alias=True))
return pd.DataFrame([row])
```
- `dict(DEFAULTS)` copies (never mutates the module-level defaults — a classic bug if
  you updated `DEFAULTS` in place: the first request would poison every later one).
- `model_dump(by_alias=True)` returns the dataset column names so the single row matches
  the pipeline's expected schema exactly.
- A one-row DataFrame keeps dtypes and column names identical to training. Passing a
  numpy array instead would lose the names and reorder silently.

#### 5.8.4 The three endpoints

```python
@app.get("/health")
def health():
    return {"status": "ok" if model is not None else "model_missing", "model": ...}
```
**Why a health endpoint:** orchestrators (Kubernetes, Docker health checks, load
balancers) poll it. It must be *cheap* (no model inference) and must report the
*reason* for failure. Returning 200 with `"model_missing"` lets the probe distinguish
"process alive but unusable" from "process dead".

```python
@app.get("/metrics")
def metrics():
    data = json.loads((config.METRICS_DIR / "test_metrics.json").read_text())
    return {k: data[k] for k in ("primary_model", "primary_accuracy",
                                 "primary_macro_f1", "test_set")}
```
**Why expose metrics:** the UI prints the model's test accuracy next to predictions, so
a user always knows how much to trust the number in front of them. Transparency about
accuracy is an ethical requirement, not a nicety. Only four fields are returned — no
internal paths, no feature importances that could be gamed.

```python
@app.post("/predict")
def predict(payload: StudentRecord, request: Request) -> dict:
    if model is None:
        raise HTTPException(503, "model artifact not found; run src/train.py")
    t0 = time.perf_counter()
    proba = model.predict_proba(build_row(payload))[0]
    latency_ms = (time.perf_counter() - t0) * 1000
```
- **503 (service unavailable), not 500** — a semantically correct, retryable status for
  "dependency missing". **Why the message names the fix** (`run src/train.py`): the
  person who sees this error is a developer, and the error should be self-healing
  documentation.
- `time.perf_counter()` — the highest-resolution clock Python exposes, appropriate for
  sub-millisecond measurements (`time.time()` has coarser resolution and can jump if the
  system clock is adjusted).

```python
classes = list(model.classes_)
probs = {c: round(float(proba[classes.index(c)]), 4) for c in ["Dropout","Enrolled","Graduate"]}
top = max(probs, key=probs.get)
```
**Why index by `classes.index(c)` and not by position:** `predict_proba` columns follow
`model.classes_`, whose order is alphabetical but must never be *assumed*. Looking the
class up by name makes the mapping explicit and immune to a change in sklearn's or the
model's ordering — a one-line defence against the most embarrassing class of ML bug
(predicting the right probability for the wrong label).

```python
log.info(json.dumps({"event": "prediction", "client": ..., "prediction": top,
                     "confidence": probs[top], "latency_ms": ...}))
```
**Why log this:** (1) it gives latency percentiles for the scalability discussion;
(2) it records the prediction *distribution* over time, which is how you detect model
drift; (3) **it deliberately logs no personal data** — no age, no grades, no identifier -
only the outcome. A production audit trail that cannot be used to re-identify a student
is a design requirement under GDPR's data-minimisation principle.

```python
"risk_level": "high" if top == "Dropout" else ("medium" if top == "Enrolled" else "low"),
"recommended_action": ("Assign academic mentor + check financial/deposit situation" if ...),
```
**Why map the prediction to an action:** a bare label ("Dropout, 0.61") is not
something a counsellor can act on. The mapping encodes domain policy in one readable
place: high risk → mentor + financial check (because fee arrears are the strongest
administrative signal in the data); medium → monitor and offer tutoring; low → nothing.
It also makes the human-in-the-loop explicit: the system proposes, a person decides.

```python
"model": {"name", "version", "trained_on": int(len(_train)), "latency_ms": ...},
"disclaimer": "Statistical decision support only - not a final academic judgement. ..."
```
**Why return model metadata and a disclaimer with every prediction:** reproducibility
(which model produced this?) and accountability (a machine's guess is not a verdict).
The disclaimer is part of the API contract, so no client can display the prediction
without also receiving the caveat — you cannot build a UI that hides it accidentally.

`GET /` returns `templates/index.html` verbatim (`HTMLResponse`).
`__main__` runs uvicorn on `0.0.0.0:8000` — **`0.0.0.0` and not `127.0.0.1`** so the
container/VM port is reachable from outside; binding to loopback is the number-one
reason a working service looks broken when deployed.

---

### 5.9 `src/templates/index.html` — the web front-end

**What it is:** one self-contained 147-line file — no build step, no framework, no CDN
dependency. **Why vanilla HTML/CSS/JS:** the deployment target is a single Python
container; a React build would add a Node toolchain, a bundler and a second deployment
artefact for a 14-field form. Fewer moving parts means fewer ways for the demo to fail
in front of an examiner.

**Structure:** a `<header>` with the title and the one-sentence framing, a `<main>` grid
with two cards (form on the left, result on the right), and a footer with model
provenance.

**CSS (all in `<style>`):**
- `:root { --bg, --card, --accent, --drop, --enr, --grad ... }` — CSS custom properties,
  so the class colours defined once match the matplotlib palette in `eda.py`/
  `evaluate.py`. The whole app is visually consistent with the report's figures.
- `main{display:grid; grid-template-columns:1.35fr .95fr}` with
  `@media(max-width:860px){grid-template-columns:1fr}` — a two-column desktop layout that
  becomes one column on a phone. Responsive with two declarations and no framework.
- `.badge.high/.medium/.low` — the risk pill's colour is driven by a class name that
  comes straight from the API's `risk_level`, so the visual and the data cannot drift.
- `.bar span{transition:width .45s ease}` — the probability bars animate to their value,
  which makes the relative sizes readable at a glance.

**The form:** 14 inputs whose `name` attributes are **exactly the dataset column names**
(`name="Curricular units 1st sem (approved)"`). **Why:** the JavaScript builds the JSON
body keyed by those names, which the Pydantic aliases accept — so the field names are
validated end-to-end by the schema with no translation layer to get out of sync. Each
numeric input also carries `min`/`max` matching the server-side `Field(ge=, le=)`;
the browser's validation is a *courtesy*, the server's is the *guarantee*.

**The JavaScript:**
```javascript
fetch('/metrics').then(r=>r.json()).then(m=>{ ... })
```
On load, fetch the model's test accuracy and print it in the footer. **Why:** the user
sees the model's real-world reliability next to the interface, and it proves the API is
alive without any inference.

```javascript
new FormData(form).forEach((v, k) => {
  const numeric = /grade|units|Age|Course/i.test(k);
  payload[k] = numeric && k !== 'Course' ? parseFloat(v) : parseInt(v, 10);
});
```
FormData gives strings; Pydantic's `float`/`int` fields need numbers. The regex decides
which fields parse as float (grades) versus int (counts and codes); `Course` is excluded
from the float branch because it is an integer code (`9500`), not a measurement. Getting
this wrong yields a 422, which the code surfaces to the user rather than swallowing.

```javascript
if (!res.ok) throw new Error('HTTP ' + res.status);
```
**Why check `res.ok` explicitly:** `fetch` only rejects on *network* failure; an HTTP
422 or 500 arrives as a resolved promise with `ok === false`. Without this line the app
would try to render `undefined` probabilities and show a silently broken result. This is
the single most common fetch bug, and handling it is what makes the demo trustworthy.

```javascript
out.innerHTML = `... ${Object.entries(d.probabilities).map(([k,v])=>`...`).join('')} ...`;
```
The result card renders: a risk badge, the predicted class in its class colour, the
confidence and measured latency, one bar per class, the suggested action, and the
disclaimer. Showing **all three probabilities** (not just the winner) is an ethical
choice: a counsellor can see that a "Graduate" prediction was 0.44 vs 0.41 and treat it
as uncertain, instead of trusting a hard label.

```javascript
finally { btn.disabled = false; btn.textContent = 'Predict outcome'; }
```
**Why `finally`:** if the request throws, the button must be re-enabled or the demo is
dead until a reload. Defensive UI hygiene that costs one keyword.

---

### 5.10 `run_all.py` — the orchestrator

**What it is:** 42 lines that run Parts A→H in the correct order with printed section
headers. **Why it exists:** "it works on my machine" becomes "one command reproduces
every artefact", which is what a marker needs. It imports the modules and calls their
`main()` / `run()` functions rather than shelling out, so an exception is a real Python
traceback with the failing line.

Details worth noting:
- It calls `data_loader.main()`, then `eda.run(df)` with the *same* DataFrame it loaded
  separately — avoids reading the 1.1 MB CSV twice.
- `train.main()` returns the CV results dict, which the last lines use to print the best
  configuration across all models (excluding the dummy, which is not a candidate).
- **It does not start the API.** Serving is a separate, long-running process
  (`uvicorn src.app:app`), and mixing a server into a batch script would hang the run.
  The project keeps "compute" and "serve" as separate concerns, which is also how they
  are deployed.

---

### 5.11 `notebooks/build_walkthrough.py` — generating the notebook

**What it is:** a Python script that writes `walkthrough.ipynb` as JSON. **Why generate a
notebook instead of hand-editing one:** `.ipynb` is JSON with cell outputs and execution
counts embedded; editing it by hand is error-prone and produces huge, unreadable diffs.
Building it from a list of cells keeps the *content* in a reviewable Python file and lets
it be regenerated after any change.

- `md(text)` / `code(text)` are 2-line helpers returning the JSON cell dicts;
  `text.strip().splitlines(True)` splits into lines *keeping* the newlines, which is the
  format Jupyter's `source` field expects (a list of lines).
- The envelope `{"cells", "metadata": {"kernelspec", "language_info"}, "nbformat": 4,
  "nbformat_minor": 5}` is the minimum valid notebook envelope.
- **Every code cell calls the same `src/` functions as the CLI.** That is the notebook's
  real value: it is a *narration* of the pipeline, not a fork of it. A student copying a
  notebook that re-implements the preprocessing would produce numbers that disagree with
  the report; here they cannot.
- The single interactive cell is commented out (`# train.main()`) with the runtime noted
  (~10 min on 2 cores), so executing the notebook is fast but the reader can re-train.

---

### 5.12 `requirements.txt` — why every version is pinned

```
pandas==2.2.3   numpy==2.1.3   scikit-learn==1.9.1   scipy==1.14.1
matplotlib==3.9.2   seaborn==0.13.2   joblib==1.4.2
fastapi==0.115.5   uvicorn[standard]==0.32.1   pydantic==2.10.3
jupyter==1.1.1   nbconvert==7.16.4
```

- **`==` (exact pins), not `>=`.** **Why:** scikit-learn changes defaults between minor
  versions (e.g. `LogisticRegression`'s `penalty`/`l1_ratio` deprecation in 1.9, the
  `SVC(probability=True)` warning, the `OneHotEncoder(sparse=)` → `sparse_output=` rename).
  An unpinned install on the examiner's machine can silently change the numbers or crash
  on a removed argument. Pinning makes the submission reproducible months later.
- **`scipy`** is not imported directly everywhere but powers `f_oneway`,
  `chi2_contingency` and `ttest_rel` inside `eda.py` / `evaluate.py`.
- **`joblib`** — the serialiser for the artefacts (bundled with sklearn but pinned
  explicitly because the API loads files with it).
- **`pydantic`** — pinned separately because FastAPI's behaviour depends on the Pydantic
  major version (v2 here; `Field(alias=)` + `model_config` semantics differ in v1).
- **`uvicorn[standard]`** — the extra installs `uvloop` and `httptools`, which is what
  makes the ASGI server fast; plain `uvicorn` is noticeably slower.
- **`jupyter` / `nbconvert`** are development-only, listed together so a single
  `pip install -r requirements.txt` gives a complete environment (the alternative — a
  separate `requirements-dev.txt` — is extra ceremony for a one-user project).

### 5.13 `src/fetch_oulad.py` — the bigger dataset (optional module)

Everything above trains on 4,424 students. If the question is "can this hold up on more
data?", the honest answer needs a bigger, *different* dataset, not more rows of the same
one. This module builds that: the **Open University Learning Analytics Dataset** (OULAD),
32,593 student-presentations from 28,785 students across 22 module presentations, with
10,655,280 daily clickstream rows. Same question (will this student withdraw?), 7.4× the
rows, and a rich behavioural signal the original data does not have.

- **Why a loader is needed at all.** OULAD is *relational*: `studentInfo` (demographics
  and result), `studentRegistration` (start/end dates), `assessments` + `studentAssessment`
  (marks), `vle` + `studentVle` (clicks per site per day), `courses`. A classifier cannot
  eat seven tables, so the module performs the join and the aggregation once and writes a
  single flat file — the same shape of artefact as `data/processed/train.csv`.
- **`download()`** fetches the UCI mirror (`archive.ics.uci.edu/dataset/349`) with
  `urllib.request.urlretrieve`, then checks the byte count against `EXPECTED_BYTES`. The size
  check is the cheap substitute for a checksum: an HTML error page saved as `oulad.zip`
  fails loudly instead of failing mysteriously three steps later.
- **`extract()`** pulls only the seven needed CSVs out of the zip into
  `data/external/oulad_raw/`, so the 433 MB `studentVle.csv` never enters git
  (see `.gitignore`) and the repo stays small.
- **`assessment_features()`** joins `studentAssessment` to `assessments` to recover each
  assessment's weight and deadline, then aggregates per student: number of assessments,
  number submitted, mean/min score, `weighted_score` (the closest analogue of a final
  grade), `n_late` (submitted after the deadline) and `n_banked` (credit carried over from
  an earlier attempt). `submit_rate = submitted / offered` is the single strongest
  behavioural feature in the resulting table.
  The `'?'` markers in the source (exam rows have no day offset, some scores are blank)
  are coerced with `pd.to_numeric(..., errors="coerce")`; that is why the columns arrive as
  text and why a bare comparison raises `TypeError: '<' not supported ... 'str' and 'int'`
  if the coercion is skipped.
- **`vle_features()`** reads the entire 433 MB clickstream in one pass with explicit
  dtypes (`VLE_DTYPES`: `int32` ids and clicks, `int16` day offsets, categoricals for the
  module codes). As text that file is 433 MB; with these dtypes the in-memory frame is about
  250 MB, which is why 4 GB of RAM is enough on a laptop. It then aggregates total clicks,
  active days (`nunique` of the day column), distinct sites, first/last active day, and the
  derived `clicks_per_active_day`.
- **`build()`** left-joins everything onto `studentInfo` so the row count stays exactly
  32,593 — an inner join would silently drop the students with no clicks, who are
  disproportionately the ones who withdrew. It adds four ratio/flag features
  (`no_registration_date`, `registered_after_start`, `credits_per_attempt`,
  `clicks_per_credit`) and the target `dropout = (final_result == "Withdrawn")`.
- **`LEAKY_COLUMNS`** is the most important line in the file. `date_unregistration`
  records when the student left — using it predicts withdrawal with 99.7 % accuracy for a
  reason that does not generalise, and `last_active_day`/`active_span`/`withdrew_before_end`
  are the same information in disguise. The loader keeps them (they are useful for
  description) but names them so they can be dropped in one line. This is exactly the
  leakage discussion in §6.12, made concrete on a second dataset.
- **Output.** `data/external/oulad_student_level.csv` — 32,593 × 35, 6.4 MB, committed, with
  `dropout` (31.2 % positive) and the raw 4-class `final_result` for a multi-class variant.

Measured on that file (80/20 stratified split, seed 42, `LEAKY_COLUMNS` dropped):
HistGradientBoosting 0.8750 accuracy / 0.8072 F1 / 0.9473 AUC, Random Forest 0.8676 / 0.7915
/ 0.9435, Logistic Regression 0.8208 / 0.7498 / 0.8804. Those numbers are *not* directly
comparable with the 0.76 accuracy in §7 — OULAD is a binary task on distance-learning
students with clickstream data, so it is easier than the three-class problem here. The
point of the second dataset is scale and a sanity check, not a leaderboard entry.

```bash
python -m src.fetch_oulad            # download + join + write the flat CSV (~40 s)
python -m src.fetch_oulad --skip-build   # download and extract only
```

### 5.14 `STUDENT_DATASET` — one pipeline, two datasets

A second dataset is only useful if the **same** pipeline, not a fork of it, can learn
from it. `src/config.py` therefore resolves the dataset first and derives everything else
from it; no other module knows which file the rows came from.

```python
DATASET = os.environ.get("STUDENT_DATASET", "uci").strip().lower()
if DATASET not in ("uci", "oulad"):
    raise ValueError(f"STUDENT_DATASET must be 'uci' or 'oulad', got {DATASET!r}")

if DATASET == "uci":
    DATA_PROCESSED = ROOT / "data" / "processed"
    FIGURES = REPORTS / "figures"
    METRICS_DIR = REPORTS / "metrics"
    MODELS_DIR = ROOT / "artifacts" / "models"
else:
    DATA_PROCESSED = ROOT / "data" / "processed" / DATASET
    FIGURES = REPORTS / "figures" / DATASET
    METRICS_DIR = REPORTS / "metrics" / DATASET
    MODELS_DIR = ROOT / "artifacts" / "models" / DATASET
```

- **Why an environment variable and not a constant?** The committed `reports/` and
  `data/processed/` hold the UCI #697 evidence quoted in `REPORT.md`. A configuration
  flag inside the file invites "which value was committed?" confusion and a dirty diff;
  an environment variable is per-run, so `main` always means UCI and an experiment always
  names its dataset: `STUDENT_DATASET=oulad python -m src.train`.
- **Why fail loudly on an unknown value?** A typo such as `STUDENT_DATASET=oulad2` would
  otherwise silently fall back to the default and you would spend an hour reading the
  wrong numbers.
- **Why sub-directories for the non-default dataset?** `src.train` writes
  `train.csv`/`test.csv`, `evaluate` writes figures 07–12 and `train` writes
  `cv_results.json`. Writing those on top of the tracked UCI files would overwrite the
  report's evidence with a different dataset's numbers — the worst kind of silent
  corruption. Each dataset owning its own folder makes both runs coexist.

What else the switch conditionalises, and why each piece is data-dependent:

| constant | UCI #697 | OULAD | why it cannot be shared |
|---|---|---|---|
| `TARGET` | `Target` | `dropout` | different column names |
| `TARGET_ORDER` | Dropout, Enrolled, Graduate | Completed, Dropout | 3 classes vs binary; every confusion matrix, ROC and fairness row iterates this list |
| `CLASS_COLORS` | red/amber/teal | teal/red | the same colour must mean the same class in every figure |
| `BINARY_FEATURES` | 8 yes/no flags | disability + 2 registration flags | feature sets do not intersect |
| `NOMINAL_FEATURES` | 9 coded attributes | gender, region, education, IMD, age band, module, presentation | ditto |
| `NUMERIC_FEATURES` | 19 grades/counts/macro indicators | 18 aggregates | ditto |
| `ENGINEERED_FEATURES` | semester approval ratios | late rate, submission/credit ratios | the domain questions differ |
| `DROP_COLUMNS` | `[]` | id, `final_result` + 4 post-outcome columns | leakage is dataset-specific |

Downstream, each module makes exactly one dataset decision, and nothing else changes:

- **`data_loader.load_raw`** dispatches to `_load_oulad`, which maps `disability` Y/N →
  1/0, fills *activity* columns with 0 (a missing click row means no clicks, not an
  unknown value — median-imputing them would invent engagement), drops `DROP_COLUMNS`,
  and maps the 1/0 target to the string labels in `TARGET_ORDER`. Both loaders then
  return the same contract: target column named `config.TARGET`, rows only, no leakage.
- **`preprocess.clean`** needed no dataset branch at all: the grade/count clipping loops
  match column names that simply do not occur in OULAD, and `drop_duplicates` plus the
  `isin(TARGET_ORDER)` filter apply unchanged.
- **`preprocess.engineer`** dispatches to `_engineer_oulad`, which builds `late_rate`,
  `assessments_per_credit`, `clicks_per_assessment`, `score_range` and `weighted_gap` —
  all row-wise, so they stay inside the fitted pipeline and cannot leak.
- **`evaluate._auc`** picks the right ROC-AUC: `roc_auc_score(y, proba[:, 1],
  pos_label=...)` for two classes, weighted one-vs-rest for three. The old single call
  with `multi_class="ovr"` raises on binary labels, and `label_binarize` returns one
  column instead of three, which is why `plot_roc` and `plot_precision_recall` branch on
  `len(classes)`. `plot_confusion` reads its support count from `len(y_test)` instead of
  a hard-coded 885, and the PR figure allocates one panel per class rather than three.
- **`fairness`** swaps `ATTRIBUTES` (UCI: gender, scholarship, fees, debtor; OULAD:
  gender, disability, IMD band) and `age_groups` (derived bands vs the shipped
  `age_band`). `dropout_recall` still asks the same operational question.
- **`eda`** keeps its plotting code and swaps the column lists in `DIST_COLS`,
  `BOX_COLS`, `SCATTER` and `SUBGROUP_SPECS`; figure titles count classes from
  `TARGET_ORDER` instead of asserting "three-class".
- **`train`** required no change at all — it calls `clean(load_raw())` and lets
  `config.NUMERIC_FEATURES + ENGINEERED_FEATURES` decide what the preprocessor sees.

```bash
STUDENT_DATASET=oulad python -m src.train               # all models, 32,588 rows after dedup
STUDENT_DATASET=oulad STUDENT_PRIMARY_MODEL=gradient_boosting python -m src.evaluate
```

Expect the OULAD run to be slower than UCI: 7.4× the rows and ~66 preprocessed columns,
so the random-forest search (25 draws × 5 folds × 400 trees) is the long pole, and
`train` also spends one full validation-curve sweep on the forest for Figure 14.

## 6. The mathematics, basic to advanced

This section explains the theory the code implements, in the order a beginner needs it.
Each block ends with "where in the code" so the theory can be traced to a line.

### 6.1 What a decision tree is

A tree asks a sequence of yes/no questions about features:

```
Curricular units 2nd sem (approved) <= 0.5 ?
├─ yes →  Curricular units 1st sem (approved) <= 0.5 ?
│          ├─ yes → Dropout  (purity 0.91)
│          └─ no  → Enrolled (purity 0.55)
└─ no  →  ... → Graduate
```

At each node the algorithm searches every feature and every possible threshold for the
split that most reduces **impurity**. Two common impurity measures:

- **Gini**: `G = 1 − Σ p_k²` (probability that two random samples from the node have
different labels).
- **Entropy**: `H = −Σ p_k log₂ p_k` (information content).

A split's quality is the **weighted** impurity drop:
`Δ = impurity(parent) − (n_left/n)·impurity(left) − (n_right/n)·impurity(right)`.
This is what the forest maximises, internally, for every node of every tree.

A single deep tree has low bias and huge variance: change a few rows and the structure
changes completely. That is the problem the next sections solve.

*In the code:* `RandomForestClassifier` (sklearn) — the trees themselves are Cython, but
their depth and leaf size are tuned in `src/train.py::model_specs`.

### 6.2 Bagging and the random forest

**Bootstrap aggregating (bagging):**
1. Draw `n` rows **with replacement** from the training set (≈63 % of unique rows appear
   in each sample; the rest are "out-of-bag").
2. Fit a deep tree on each sample.
3. Average the trees' predicted probabilities.

Averaging `B` trees each with variance σ² and pairwise correlation ρ gives ensemble
variance `ρσ² + (1−ρ)σ²/B`. Increasing B shrinks the second term to zero but *not* the
first — so the only way to improve further is to **reduce the correlation between trees**.
That is the random-forest trick: at each split, consider only a random subset of
`max_features` features. Two trees that cannot both use the same dominant feature are
forced to be different, ρ falls, and the ensemble improves.

**Where the code sets it:** `n_estimators=500` (B), `max_features=0.3` (the random
subspace), `max_depth=12` and `min_samples_leaf=1` (capacity), and
`class_weight="balanced_subsample"` (per-bootstrap class re-weighting so the 18 %
"Enrolled" class is not drowned).

**Why the forest is a defensible choice for this problem:** it handles mixed types and
non-linear interactions without scaling, is robust to the correlated semester features
(Figure 3), tolerates irrelevant columns, and gives an interpretable importance ranking.
Its weakness (no extrapolation, large artefacts, poor calibration on rare classes) is
stated in the report rather than hidden.

### 6.3 Gradient boosting (the main comparator)

Boosting builds trees **sequentially**, each one fitted to the *residual errors* of the
current ensemble:

```
F₀ = constant (log-odds of the class priors)
for m = 1..M:  F_m = F_{m−1} + ν · h_m(x)      # h_m fitted to the negative gradient of the loss
```

`ν` is the **learning rate** (shrinkage): each tree contributes only a fraction of its
prediction, so many small steps approximate the target smoothly. Lower ν needs larger M,
which is exactly the `learning_rate=0.05, max_iter=200` pair found by the search.

**Why it is a fair comparison:** it uses the same hypothesis space (trees) but the
opposite ensembling strategy (sequential error correction vs parallel variance
reduction). If both reach ~0.71 macro-F1 by different routes, the conclusion "the signal
is in the data, not in the algorithm" is well supported.

`HistGradientBoostingClassifier` bins each continuous feature into 255 histogram buckets
before splitting — this is what makes the search tractable (O(features·bins) instead of
O(features·unique values)), and `early_stopping=True` stops when the internal validation
loss has not improved for 20 iterations.

*In the code:* `src/train.py::model_specs()["gradient_boosting"]`.

### 6.4 Logistic regression

For two classes: `P(y=1|x) = σ(wᵀx + b)` with `σ(z)=1/(1+e^{−z})`. Fitted by minimising
the **negative log-likelihood** plus an L2 penalty:

```
J(w) = −(1/n) Σ [ y_i log p_i + (1−y_i) log(1−p_i) ] + (1/2C)·‖w‖²
```

For three classes sklearn uses **multinomial** logistic regression (softmax):
`P(y=k|x) = e^{w_kᵀx} / Σ_j e^{w_jᵀx}`. This is fitted by L-BFGS (a quasi-Newton
optimiser), which is why `max_iter=3000` is needed.

**What C does:** `C` is the inverse of the penalty strength. `C → 0` forces all weights to
zero (under-fitting); `C → ∞` fits the training data exactly (over-fitting). The search
picked `C ≈ 0.075`, i.e. fairly strong regularisation — expected with 129 correlated
features and 3,539 rows.

**Why it is in the project:** it is the *interpretable linear baseline*. If a linear model
with 129 features reaches 0.720 macro-F1 and a 500-tree forest reaches 0.717 on CV, then
the relationship is close to linearly separable in this feature space, and the forest's
extra capacity is not buying anything. That is a genuinely useful finding, and it is the
kind of comparison the 8-mark criterion is looking for.

### 6.5 Support vector machine with an RBF kernel

The SVM finds the separating surface that maximises the **margin** — the distance to the
nearest points of each class (the support vectors). Soft-margin formulation:

```
minimise  ½‖w‖² + C Σ ξ_i     subject to   y_i(wᵀφ(x_i)+b) ≥ 1 − ξ_i
```

- `C` trades margin width against training errors.
- The **kernel trick** replaces the inner product with `K(x,x') = exp(−γ‖x−x'‖²)`, which
  implicitly maps to an infinite-dimensional space where a linear separator can represent
  a very curved boundary — without ever computing φ.
- `γ` controls the radius of influence of each point: small γ = smooth, wide boundaries;
  large γ = each point only affects its own neighbourhood (over-fitting).

The search chose `C ≈ 214` (expensive mistakes, wide margin preferred) and `γ ≈ 7×10⁻⁴`
(a very smooth kernel) — consistent with 129 standardised features where the average
squared distance is large.

**Cost, and why it matters for Part H:** training is O(n²)–O(n³) and prediction requires
comparing against stored support vectors, so the model grows with the data. At 3,539 rows
it is fine; at 300,000 students it would be the wrong choice. The comparison table's
`inference_ms_per_row` column is where that cost shows up.

`probability=True` wraps the fitted SVM in **Platt scaling**: a 5-fold internal CV fits a
sigmoid `P(y=1|f) = 1/(1+exp(Af+B))` to the SVM's margins, which is how a margin-based
classifier gets usable probabilities.

### 6.6 k-nearest neighbours

Prediction = vote among the `k` closest training points under a distance metric. With
`p=1` the metric is Manhattan (`Σ|x_i−y_i|`), with `p=2` Euclidean. `weights="distance"`
inverse-weights the votes by distance.

**Why it fails without scaling:** Manhattan distance sums raw differences. `Age` ranges
0–70 while `GDP` ranges −4 to 3.5; without `StandardScaler` the distance would be
essentially "age difference" and the model would ignore every academic variable. This is
the most vivid demonstration in the project that preprocessing is not optional.

**Its role:** a non-parametric reference with no training phase. Its 0.658 CV macro-F1
being *significantly* worse than the forest (p = 0.001) is the one statistically
conclusive comparison in the table — which makes the paired-test section meaningful
rather than decorative.

### 6.7 The confusion matrix and the metrics derived from it

For a 3-class problem the matrix `C[i][j]` counts rows with true class `i` predicted as
`j`. Everything else is arithmetic on it:

```
TP_c = C[c][c]          FP_c = Σ_{i≠c} C[i][c]         FN_c = Σ_{j≠c} C[c][j]
precision_c = TP_c / (TP_c + FP_c)      "of those I flagged, how many were right?"
recall_c    = TP_c / (TP_c + FN_c)      "of those that were true, how many did I find?"
F1_c        = 2·P·R / (P+R)             harmonic mean: punishes a lopsided P/R
```

**Macro vs weighted F1:**

```
macro-F1    = (F1_dropout + F1_enrolled + F1_graduate) / 3
weighted-F1 = Σ (n_c / n) · F1_c
```

Macro gives "Enrolled" (159 students, 18 %) the same weight as "Graduate" (442, 50 %).
Weighted gives it 18 %. **For a system whose purpose is to find at-risk students, macro
is the right choice**, because a model that ignores the rare class is useless exactly
where it matters — and weighted-F1 would reward it for being good at the big class.

**Accuracy** = trace(C)/n. **Balanced accuracy** = mean of the three recalls. The gap
between them (0.7616 vs 0.7143 for the forest) is a direct measure of how unevenly the
model performs across classes.

**Cohen's kappa** = `(p_o − p_e)/(1 − p_e)` where `p_o` is observed agreement and `p_e` the
agreement expected by chance from the marginals. It answers "how much better than a
class-prior-aware guess?" — 0.64 here means substantial agreement beyond chance.

**MCC** (Matthews correlation coefficient) generalises the 2×2 phi coefficient:

```
MCC = (c·s − Σ_k p_k·t_k) / sqrt((s² − Σ p_k²)(s² − Σ t_k²))
```
with `c` = total correct, `s` = total samples, `p_k` = predicted count of class k,
`t_k` = true count. It uses all four cells, so it cannot be inflated by a majority class;
+1 perfect, 0 random, −1 inverted. 0.6131 is a strong result for a 3-class problem.

### 6.8 ROC, AUC and precision–recall

Sweep the decision threshold from 0 to 1 and plot TPR against FPR:

```
TPR = TP/(TP+FN)   (recall)          FPR = FP/(FP+TN) = 1 − specificity
```

`AUC` is the area under that curve, equal to the probability that a random positive is
scored above a random negative. 0.5 = no skill. For three classes it is computed
one-vs-rest and averaged (`average="weighted"`, support-weighted).

**Why PR curves are shown too:** with 18 % prevalence, FPR has a huge denominator, so a
large absolute number of false positives still looks small on the ROC. The PR curve's
baseline is the prevalence itself, so it exposes that difference honestly. The code draws
the *empirical* baseline (`y_bin[:, i].mean()`), not 0.5.

### 6.9 Cross-validation and why the test set stayed closed

**k-fold CV:** split the training data into k parts; train on k−1, validate on the held-out
part; repeat k times so every row is validated exactly once; average the k scores. This
gives a lower-variance estimate than a single split, which matters when you are comparing
models whose scores differ by 0.003.

**Why the test set must stay closed:** every time you look at the test score and then
change something (a hyper-parameter, a feature, the metric), you leak information from the
test set into your decisions, and the reported score becomes optimistic. Doing it 25 times
during a random search would overfit the test set badly. Here the test partition is
written to disk in Part E, all tuning happens on CV inside the training partition, and
the 885 rows are opened exactly once in Part G.

**Paired t-test:** with the same folds, the difference `d_i = score_A,i − score_B,i` over
the k folds is tested against zero: `t = d̄ / (s_d/√k)`, df = k−1. It removes fold
difficulty as a nuisance factor, so it needs far fewer folds than an unpaired test. With
k = 5 the power is low — which is why the report says "no evidence of a difference"
rather than "equal".

### 6.10 Bias, variance and the validation curve

Expected error decomposes as `bias² + variance + irreducible noise`.

- Shallow tree → high bias (under-fits; both train and CV scores low).
- Deep tree → low bias, high variance (train score near 1.0, CV score falls).

Figure 14 shows exactly this: training macro-F1 rises with depth while CV macro-F1 peaks
and declines. The chosen depth (12) is in the flat, high region — the model is selected for
generalisation, not for training accuracy.

### 6.11 Feature importance: two different questions

| method | question | computed on | bias |
|---|---|---|---|
| `feature_importances_` (impurity) | "how much did this feature reduce impurity during training?" | training data | favours high-cardinality/continuous features; inflated for correlated features |
| permutation importance | "how much does the *held-out* score drop if I destroy this feature?" | test data, with the real metric | model-agnostic; expensive; still misleading for strongly correlated pairs (each can be replaced by the other) |

The project uses permutation importance and says *why*. The correlated-pair caveat is
visible in the results: the two semesters' approved counts both rank high although they
correlate at 0.90, so their individual importances understate the *joint* contribution.

### 6.12 Leakage, in three concrete forms

1. **Preprocessing leak** — fitting a scaler/imputer/encoder on all rows before splitting.
   The model then "knows" test-set statistics. *Prevented by* putting every learned
   transform inside the `Pipeline` (Section 5.3.4).
2. **Duplicate leak** — the same student in train and test. *Prevented by* `drop_duplicates`
   and by persisting the split.
3. **Selection leak** — choosing features or hyper-parameters by looking at test scores.
   *Prevented by* tuning with CV on the training partition and opening the test set once.

---

## 7. Results and how to read them

### 7.1 Cross-validation (training partition, 5 folds, macro-F1)

| model | CV macro-F1 | ±σ | CV accuracy | tuned configuration |
|---|---:|---:|---:|---|
| Logistic Regression | **0.7203** | 0.0168 | 0.7604 | C = 0.0746 |
| SVM (RBF) | 0.7183 | 0.0128 | 0.7578 | C = 213.7, γ = 7.07e-4 |
| Random Forest | 0.7173 | 0.0099 | 0.7714 | 500 trees, depth 12, max_features 0.3 |
| Gradient Boosting | 0.7143 | 0.0144 | 0.7827 | lr 0.05, 200 iters, 15 leaves |
| k-NN | 0.6578 | 0.0172 | 0.7372 | k = 5, Manhattan, uniform |
| Dummy (majority) | 0.2220 | 0.0002 | 0.4993 | — |

**Read this table like a statistician, not a leaderboard.** The top four are within
0.006 of each other with fold standard deviations of ~0.010 — the ordering is inside the
noise, which the paired t-tests confirm. The forest has the *tightest* spread, which is a
real (if modest) practical advantage: it is the model least likely to behave differently
on next year's intake.

### 7.2 Hold-out test set (885 unseen students)

| model | accuracy | macro-F1 | ROC-AUC |
|---|---:|---:|---:|
| Gradient Boosting | 0.7627 | 0.7087 | 0.9013 |
| **Random Forest (primary)** | **0.7616** | **0.7095** | **0.9045** |
| SVM (RBF) | 0.7593 | 0.7061 | 0.9038 |
| Logistic Regression | 0.7514 | 0.6972 | 0.8981 |
| k-NN | 0.7254 | 0.6494 | 0.8519 |
| Dummy (majority) | 0.4994 | 0.2221 | 0.5000 |

(Exact values for every metric, including MCC, kappa and latency, are in
`reports/metrics/comparison_table.csv`.)

### 7.3 Per-class behaviour of the primary model

| class | support | precision | recall | F1 |
|---|---:|---:|---:|---:|
| Dropout | 284 | 0.836 | 0.718 | 0.773 |
| Enrolled | 159 | 0.480 | 0.535 | **0.506** |
| Graduate | 442 | 0.830 | 0.871 | 0.850 |

**The honest reading:** the model is good at recognising the two *terminal* states and
mediocre at the *transient* one. This is not a bug in the model; it is a property of the
label. "Enrolled" means "still studying", which is by definition the state just before
becoming either a Graduate or a Dropout. Two students with nearly identical records can
end in different terminal states depending on what happens next — the information needed
to separate them simply is not in the snapshot.

### 7.4 What the model learned

Top permutation importances (drop in test macro-F1 when the column is shuffled):

1. `Curricular units 2nd sem (approved)` — 0.242
2. `Curricular units 1st sem (approved)` — 0.081
3. `Curricular units 2nd sem (enrolled)` — 0.042
4. `Tuition fees up to date` — 0.030
5. `Curricular units 1st sem (enrolled)` — 0.018
6. `Age at enrollment` — 0.012

**Three independent methods agree** (class means in Part B, the correlation heatmap in
Part C, permutation importance in Part G): academic progress and fee status carry the
signal, entry grades do not, and no demographic attribute dominates. That agreement is
worth more than any single number.

### 7.5 Operational figures for Part H

| quantity | measured value |
|---|---|
| Inference, single core, batch of 885 | ≈ 0.215 ms per row |
| End-to-end HTTP request (`curl` → `/predict`) | 92–105 ms (dominated by request overhead) |
| Resident memory of the API process | ≈ 338 MB |
| Random-forest artefact size | 29.5 MB |
| Encoded feature count | 129 |

**What these imply:** one 2-core container handles roughly 4,000–9,000 predictions/second
of *model time*; the HTTP overhead is 400× the model time, so the service scales on
web-server engineering (workers, keep-alive, batching), not on model optimisation. That
is a concrete, defensible scalability statement rather than a hand-wave.

---

## 8. Assignment part → code → artefact map

| Part | Requirement | Code | Artefact / evidence |
|---|---|---|---|
| A | Real dataset, described | `data_loader.py::load_raw`, `dataset_card` | `dataset_card.json`, §3 of `REPORT.md` |
| B | ≥3 descriptive operations | `eda.py::descriptive_statistics` (six families) | `descriptive_stats.json`, §4 |
| C | 3–5 visualisations | `eda.py::plot_*` (six) | `figures/01`–`06`, §5 |
| D | Preprocessing with reasons | `preprocess.py::clean`, `engineer`, `build_preprocessor` | §6, the reasoning table |
| E | Split + CV with remarks | `train.py::split_data`, `StratifiedKFold` | `train.csv`/`test.csv`, `cv_results.json`, `figures/13` |
| F | Implement, tune, justify | `train.py::model_specs`, `main` | `cv_results.json`, `figures/14`, §7–8 |
| G | Evaluate + compare + unseen accuracy | `evaluate.py` | `comparison_table.csv`, `test_metrics.json`, `figures/07`–`12`, §9 |
| H | Deployment: scalability, reliability, ethics | `app.py`, `templates/index.html`, `fairness.py` | live service, `fairness.json`, §10 |

---

## 9. Reproducing everything from scratch

```bash
# 0. prerequisites: Python 3.10+ (3.12 tested), ~1 GB disk, 2 GB RAM
git clone <this-repo-url> student-success && cd student-success

# 1. isolate the environment (never install into the system Python)
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. run the full workflow A→H (~45 min on 2 cores; the forest and the booster dominate)
python -m run_all

# 2b. or run stages individually
python -m src.data_loader     # A
python -m src.eda             # B, C
python -m src.train           # D, E, F   (add a model name to retrain one)
python -m src.evaluate        # G
python -m src.fairness        # H

# 3. serve the model
uvicorn src.app:app --host 0.0.0.0 --port 8000
#    browser UI  -> http://localhost:8000/
#    interactive API docs -> http://localhost:8000/docs

# 4. or read the notebook
jupyter lab notebooks/walkthrough.ipynb
```

**Verification commands** (what "it works" means):

```bash
curl -s localhost:8000/health                      # {"status":"ok",...}
curl -s localhost:8000/metrics | jq '.primary_accuracy'   # 0.7616
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"Admission grade":126.1,"Age at enrollment":19,
       "Curricular units 2nd sem (approved)":3}' | jq
curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' -d '{"Age at enrollment":5}'   # 422
```

**Determinism:** with `RANDOM_STATE = 42` fixed, a re-run on the same versions reproduces
the same split, the same folds and the same scores. The model files may differ byte-wise
across CPU architectures (BLAS threading order), but the reported metrics are stable to
~1e-3. That is why the *metrics* are committed as JSON and the heavy artefacts are not.

---

## 10. Deployment: scalability, reliability, ethics

### 10.1 Scalability

| concern | what the code does | what would change at 10×–100× scale |
|---|---|---|
| Model load | loaded **once** at import, not per request | keep one process per core; never reload |
| Inference | 0.215 ms/row single-core; `predict_proba` on a batch is vectorised | batch endpoints, `n_jobs`/ONNX export, or a queue for bulk scoring |
| Serialisation | joblib, 29.5 MB | switch to `onnxruntime` or reduce `n_estimators` if memory-bound |
| Statelessness | the API holds no per-user state | scale horizontally behind a load balancer with no sticky sessions |
| Retraining | `python -m src.train <model>` after `config` changes | an offline job writing a versioned artefact; blue-green swap |
| Storage | none — the service persists nothing about students | if predictions must be stored, encrypt and set a retention period |

### 10.2 Reliability

- **Validation at the boundary** — Pydantic rejects impossible inputs with 422 before
  inference; a model never silently scores nonsense.
- **Graceful degradation** — missing artefacts give a 503 naming the fix, not a crash;
  `/health` reports `model_missing`.
- **Unknown categories** — `handle_unknown="infrequent_if_exist"` means an unseen course
  code maps to the infrequent bucket instead of raising.
- **Observability** — one structured JSON log line per prediction (prediction,
  confidence, latency) enables latency percentiles and drift detection.
- **Reproducibility** — pinned versions, a fixed seed, persisted splits, committed
  metrics. A deployed number can be traced back to a specific run.
- **Human in the loop** — the disclaimer is part of the API response, so no client can
  present a prediction as a verdict.

### 10.3 Ethics

| risk | mitigation in this project |
|---|---|
| Re-identification / privacy | no name, ID or contact field exists in the schema; logs contain the outcome only |
| Unfair performance across groups | `fairness.py` measures per-subgroup recall and flag rate; gaps are published, not hidden |
| Proxy discrimination (fee status, age) | the fairness table reports the 0.386 and 0.325 recall gaps explicitly, with a mitigation plan |
| Automation bias | probabilities shown, not just a label; mandatory human review for high risk |
| Feedback loops | the system is advisory and is not used to *decide* anything automatically |
| Consent / purpose limitation | records are institutional data used for support, not for discipline or admission |
| Transparency | accuracy and macro-F1 served at `/metrics`; feature importances published |

**The strongest ethical statement the project can make** is empirical: gender recall gap
of 0.013 and no demographic variable in the top six importances. It is a claim backed by
`fairness.json`, not by intent.

### 10.4 Limitations (state these before an examiner finds them)

1. **External validity** — one Portuguese institution, 2008–2019. The model is not
   validated on another country, level of study, or post-2020 cohort.
2. **Label censoring** — "Enrolled" is a snapshot, not an end state; that is why its F1
   is 0.506.
3. **Temporal leakage by design** — both semesters' results are used, so the model is a
   *concurrent* risk detector, not a pre-enrolment predictor. A semester-1-only variant
   would be less accurate but actionable earlier.
4. **No calibration study** — the probabilities come from tree voting and are not
   formally calibrated; a reliability diagram / Brier score would be the next step.
5. **Correlated features** — permutation importance under-reports the joint contribution
   of the two semester blocks.
6. **No cost-sensitive threshold** — a missed dropout and a false alarm do not cost the
   same; an explicit cost matrix would move the operating point.

---

## 11. Viva / oral questions with short answers

**Q: Why not use accuracy?** Because 49.9 % of students graduate: always answering
"Graduate" scores 0.499 accuracy. Macro-F1 weights all three classes equally, so it
cannot be gamed by ignoring the minority.

**Q: Why is your test accuracy only 76 %?** Because the label is genuinely uncertain —
"Enrolled" is a transient state. 76 % with 0.71 macro-F1 and 0.90 AUC against a 50 %
baseline is a strong result for a 3-class problem with 18 % minority class.

**Q: Why a random forest and not a neural network?** 3,539 training rows and 129 features:
a deep network would over-fit and need far more tuning. The forest is competitive
(statistically indistinguishable from a tuned SVM and gradient boosting), needs no
scaling, and gives an interpretable importance ranking — which matters when the output
must be explained to a counsellor.

**Q: Isn't 5-fold CV with 25 random draws still over-fitting the CV?** It can be, which is
exactly why the test set was opened once, at the end, and why the four top models are
within one standard deviation of each other rather than one being "best".

**Q: What is the difference between your CV score and your test score?** CV macro-F1
0.7173 vs test 0.7095 — about 0.008, i.e. no meaningful optimism. If the CV score had
been 0.80 and the test 0.71, that gap would be the finding.

**Q: Where would this leak?** Three places, all closed: preprocessing fitted outside the
split, duplicate students across the split, and selecting features by test performance.
Section 6.12.

**Q: What happens if a new course code appears at prediction time?** It is encoded as
`infrequent_sklearn` rather than raising, so the service stays up and the prediction uses
the remaining information.

**Q: Why does the API accept only 14 fields?** Data minimisation, and because those are
the fields a counsellor actually has. Everything else is filled from training medians so
the record stays in-distribution.

**Q: How would you deploy this for 300,000 students?** Batch-score nightly into the
student-information system, keep a thin real-time endpoint for individual queries, version
the artefact, monitor per-group recall monthly, and retrain per intake. The SVM would be
dropped there because its cost grows with the number of support vectors.

**Q: Which single change would most improve the model?** A semester-1-only model for
*early* intervention (trading accuracy for timeliness), or a cost-sensitive threshold
that trades precision for dropout recall — both are product decisions, not modelling
tricks.

---

## 12. Glossary

| term | meaning |
|---|---|
| **Bagging** | training many models on bootstrap samples and averaging them |
| **Bias** | error from a model too simple to represent the pattern |
| **C (SVM / logistic)** | regularisation knob; small C = simpler model |
| **Class weight** | per-class multiplier on the loss, used to counter imbalance |
| **ColumnTransformer** | sklearn object applying different transforms to different column subsets |
| **Cross-validation** | repeated train/validate splits to estimate generalisation |
| **Early stopping** | halt training when validation loss stops improving |
| **Feature engineering** | creating new columns from domain knowledge |
| **FunctionTransformer** | wraps a plain function so it can live inside a Pipeline |
| **Gamma (RBF)** | width of the SVM kernel; small = smooth boundary |
| **Imputation** | filling missing values (median/mode here) |
| **IQR** | Q3 − Q1; the box in a box plot |
| **joblib** | fast serialiser for numpy-heavy objects |
| **Kappa** | agreement above chance |
| **Leakage** | information from the test set influencing training |
| **Macro-F1** | unweighted mean of per-class F1 |
| **MCC** | balanced correlation between predictions and truth (−1…+1) |
| **One-hot encoding** | one 0/1 column per category level |
| **Permutation importance** | score drop when a feature's values are shuffled |
| **Pipeline** | chained preprocessing + estimator fitted as one object |
| **Platt scaling** | fitting a sigmoid to SVM margins to obtain probabilities |
| **ROC-AUC** | probability a positive outranks a negative; threshold-free |
| **Stratified split** | split preserving class proportions |
| **Variance** | error from a model too sensitive to the particular training sample |

---

## Where to go next

- **`REPORT.md`** — the formal submission, Parts A–H, with the figures inline.
- **`notebooks/walkthrough.ipynb`** — the same pipeline executed with commentary.
- **`README.md`** — quick start in under two minutes.

The project is deliberately small enough to read in one sitting (≈1,300 lines of Python)
and complete enough to defend: every number is produced by code, every design decision is
written down, and every limitation is stated before it is asked about.

