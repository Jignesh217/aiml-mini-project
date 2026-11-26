# Student Dropout / Academic-Success Prediction

An end-to-end, reproducible machine-learning project that predicts whether a
higher-education student will **Drop out**, stay **Enrolled**, or **Graduate** — built
on the real UCI dataset [*Predict Students' Dropout and Academic Success*](https://doi.org/10.24432/C5MC89)
(4,424 students × 36 attributes, 3 classes, CC BY 4.0).

It covers the full workflow the assignment asks for: data collection → descriptive
statistics → visualisation → preprocessing → splitting and cross-validation → model
implementation and tuning → evaluation on unseen data and comparison → deployment with
a fairness audit.

| | |
|---|---|
| **Test accuracy** | **0.7616** (885 students never seen during training or tuning) |
| **Test macro-F1** | **0.7095** |
| **ROC-AUC (one-vs-rest)** | **0.9045** |
| **MCC** | **0.6131** |
| **Majority-class baseline** | 0.4994 accuracy / 0.2221 macro-F1 |
| **Inference cost** | 0.215 ms per row (single core, batch) |

![Confusion matrix on the hold-out set](reports/figures/08_confusion_matrix.png)

Semester-2 approved units alone account for 24 % of the model's skill: the signal is in
in-course behaviour, not in entry grades. Gender recall gap is 0.013 — the model is
essentially fair across gender, and the larger gaps it *does* have (fee status, age) are
reported rather than hidden.

## Documentation

| document | what it is |
|---|---|
| **[CODE_GUIDE.md](CODE_GUIDE.md)** | the complete walkthrough: every file, every function, every non-obvious line — **what** it does, **why** it is there, and the theory behind it, from zero to advanced |
| **[REPORT.md](REPORT.md)** | the formal submission: Parts A–H, all figures and numbers |
| **[notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb)** | the same pipeline executed with commentary |
| **[SLIDES.md](SLIDES.md)** | presentation / viva deck, 17 slides |

## Quick start

```bash
git clone <this-repo-url> && cd <repo>
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m run_all          # Parts A–H: data → figures → tuned models → metrics (~45 min on 2 cores)
python -m src.fairness     # subgroup audit

uvicorn src.app:app --host 0.0.0.0 --port 8000        # web UI at /, API docs at /docs
```

### Prebuilt models (no training needed)

The tuned pipelines are attached to the **[v1.0.0 release](https://github.com/Jignesh217/aiml-mini-project/releases/tag/v1.0.0)** (~36 MB, with `SHA256SUMS.txt`), so a grader can load a working model without waiting for the ~45 min search:

```bash
curl -LO https://github.com/Jignesh217/aiml-mini-project/releases/download/v1.0.0/random_forest.joblib
```

`artifacts/models/*.joblib` is git-ignored on purpose; pushing a `v*` tag makes `.github/workflows/release-models.yml` retrain from the committed dataset and re-attach the files.

### Bigger dataset: OULAD (32,593 students)

The assignment data (UCI #697) has 4,424 rows. For a larger training set this repo also
ships a builder for the Open University Learning Analytics Dataset: **32,593
student-presentations — 7.4× more rows — 28,785 distinct students, 22 module
presentations and 10,655,280 clickstream rows**, CC BY 4.0.

```bash
python -m src.fetch_oulad    # download 45 MB, join the 7 source tables, write one flat CSV
```

Output: [`data/external/oulad_student_level.csv`](data/external/oulad_student_level.csv)
(32,593 × 35, 6.4 MB, committed), one row per student-presentation: demographics,
registration offsets, assessment aggregates (mean/weighted score, late and banked counts)
and clickstream aggregates (clicks, active days, distinct sites). Target `dropout`
(1 = `Withdrawn`, **31.2 %** of rows) plus the raw 4-class `final_result`.

Sanity benchmark — 80/20 stratified split, seed 42, the post-outcome columns listed in
`src/fetch_oulad.LEAKY_COLUMNS` removed:

| model | accuracy | F1 | ROC-AUC |
|---|---|---|---|
| HistGradientBoosting | 0.8750 | 0.8072 | 0.9473 |
| Random Forest (200 trees) | 0.8676 | 0.7915 | 0.9435 |
| Logistic Regression | 0.8208 | 0.7498 | 0.8804 |

Keep `date_unregistration` in the feature set and accuracy jumps to 0.997 — for the wrong
reason, because that column *is* the withdrawal. The loader keeps it for description and
lists it in `LEAKY_COLUMNS` so it is easy to drop.

#### Training the real pipeline on OULAD

The bigger table is wired into the main pipeline, not a side script: one environment
variable switches dataset, target, feature groups, class labels and output folders.
Nothing has to be edited.

```bash
STUDENT_DATASET=oulad python -m src.train                  # D/E/F on all 32,593 rows
STUDENT_DATASET=oulad python -m src.train logistic_regression   # or one model
STUDENT_DATASET=oulad python -m src.evaluate               # G  hold-out metrics + figures 07–12
STUDENT_DATASET=oulad python -m src.fairness               # H  subgroup audit on gender/disability/IMD
STUDENT_DATASET=oulad python -m src.eda                    # B/C statistics + figures 01–06
```

What the switch changes:

| | `STUDENT_DATASET=uci` (default) | `STUDENT_DATASET=oulad` |
|---|---|---|
| input | `data/raw/data.csv` | `data/external/oulad_student_level.csv` |
| target | `Target`, 3 classes | `dropout` → `Completed` / `Dropout` |
| features | 36 attributes, 10 engineered | 28 attributes, 5 engineered |
| governance columns dropped | — | id, `final_result`, 4 post-outcome columns |
| outputs | `data/processed/`, `reports/{metrics,figures}/`, `artifacts/models/` | same paths under a `oulad/` sub-folder |

`STUDENT_PRIMARY_MODEL=<name>` (e.g. `gradient_boosting`) overrides `PRIMARY_MODEL` when
you want to evaluate a single model without touching `src/config.py`. The committed UCI
results in `reports/` are never overwritten by a run on a different dataset.

Stages can also be run one at a time (`STUDENT_DATASET=oulad` prefix works on every one):

```bash
python -m src.data_loader           # A  profile the dataset
python -m src.eda                   # B, C  statistics + figures 01–06
python -m src.train                 # D, E, F  clean, split, 5-fold CV, tune, export
python -m src.train random_forest   # retrain a single model only
python -m src.evaluate              # G  hold-out metrics, comparison, figures 07–12
python -m src.fairness              # H  per-subgroup recall audit
```

### API

```bash
curl -s localhost:8000/health
curl -s localhost:8000/metrics

curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "Admission grade": 126.1, "Age at enrollment": 19,
  "Curricular units 1st sem (enrolled)": 6,
  "Curricular units 1st sem (approved)": 4,
  "Curricular units 2nd sem (enrolled)": 6,
  "Curricular units 2nd sem (approved)": 3,
  "Tuition fees up to date": 1 }'
```

```json
{
  "prediction": "Dropout",
  "confidence": 0.61,
  "probabilities": {"Dropout": 0.61, "Enrolled": 0.24, "Graduate": 0.15},
  "risk_level": "high",
  "recommended_action": "Assign academic mentor + check financial/deposit situation",
  "model": {"name": "random_forest", "version": "1.0.0", "trained_on": 3539, "latency_ms": 12.4},
  "disclaimer": "Statistical decision support only - not a final academic judgement..."
}
```

The service accepts a partial record: any field not supplied is filled from the
training-set median (numeric) or mode (categorical), so a counsellor only enters what
they actually have. Pydantic rejects out-of-range input with HTTP 422.

## Results

**Cross-validation** (training partition, 5 stratified folds, macro-F1 selection):

| model | CV macro-F1 | ±σ | CV accuracy | tuned configuration |
|---|---:|---:|---:|---|
| Logistic Regression | 0.7203 | 0.0168 | 0.7604 | C = 0.0746 |
| SVM (RBF) | 0.7183 | 0.0128 | 0.7578 | C = 213.7, γ = 7.07e-4 |
| **Random Forest** | 0.7173 | **0.0099** | 0.7714 | 500 trees, depth 12, max_features 0.3 |
| Gradient Boosting | 0.7143 | 0.0144 | 0.7827 | lr 0.05, 200 iters, 15 leaves |
| k-NN | 0.6578 | 0.0172 | 0.7372 | k = 5, Manhattan |
| Dummy (majority) | 0.2220 | 0.0002 | 0.4993 | — |

**Hold-out test set** (885 students):

| model | accuracy | macro-F1 | ROC-AUC |
|---|---:|---:|---:|
| Gradient Boosting | 0.7627 | 0.7087 | 0.9013 |
| **Random Forest (primary)** | **0.7616** | **0.7095** | **0.9045** |
| SVM (RBF) | 0.7593 | 0.7061 | 0.9038 |
| Logistic Regression | 0.7514 | 0.6972 | 0.8981 |
| k-NN | 0.7254 | 0.6494 | 0.8519 |
| Dummy (majority) | 0.4994 | 0.2221 | 0.5000 |

Per-class (primary model): Dropout P .836 / R .718 / F1 .773 · Enrolled P .480 / R .535 /
F1 .506 · Graduate P .830 / R .871 / F1 .850.

Paired t-tests over the shared folds show the forest is statistically indistinguishable
from logistic regression (p = 0.713), SVM (p = 0.821) and gradient boosting (p = 0.557),
and significantly better than k-NN (p = 0.001). With four models inside one standard
deviation, the choice is made on non-statistical grounds — interpretability, artefact
size, stability — rather than on a leaderboard.

Full numbers: [`reports/metrics/`](reports/metrics/) · figures: [`reports/figures/`](reports/figures/).

## Repository layout

```
src/config.py          every constant, seed and feature group (single source of truth)
src/data_loader.py     Part A — loading + dataset card
src/eda.py             Parts B & C — six descriptive operations, six figures
src/preprocess.py      Part D — cleaning, 10 engineered features, ColumnTransformer, Pipeline
src/train.py           Parts E & F — stratified split, 5-fold CV, randomised search, export
src/evaluate.py        Part G — 8 metrics, confusion/ROC/PR, permutation importance, t-tests
src/fairness.py        Part H — subgroup recall and flag-rate audit
src/fetch_oulad.py     optional — builds the bigger OULAD table (32,593 rows)
src/app.py             Part H — FastAPI service (validation, logging, /health, /metrics)
src/templates/         Part H — the browser form
run_all.py             one command for the whole workflow
data/raw/data.csv      untouched UCI source (semicolon separated)
data/processed/        the exact train / test partitions used everywhere
data/external/         OULAD student-level table (raw download is git-ignored)
reports/figures/       14 figures used in the report
reports/metrics/       every number quoted in the report (JSON/CSV)
notebooks/             generated + executed walkthrough notebook
SLIDES.md              presentation / viva deck source
```

## Reproducibility

`config.RANDOM_STATE = 42` fixes the split, the fold shuffling and every model seed;
`config.PRIMARY_MODEL` selects the algorithm the whole pipeline follows. The train/test
partitions are written to disk so every later stage reads the same bytes, and all learned
transformations live inside the scikit-learn `Pipeline` (fitted on training folds only),
so there is no preprocessing leakage. Dependencies are pinned exactly in
`requirements.txt`.

Switching the allocated algorithm is one line in `src/config.py`:

```python
PRIMARY_MODEL = "svm_rbf"     # random_forest | gradient_boosting | logistic_regression | knn
```

then

```bash
python -m src.train svm_rbf && python -m src.evaluate && python -m src.fairness
```

## Data source & licence

Realinho, V., Vieira Martins, L., Machado, J., & Baptista, L. (2021).
*Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning
Repository. DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89). Licensed CC BY 4.0.

The code in this repository is MIT licensed (see [LICENSE](LICENSE)); the dataset keeps
its own CC BY 4.0 licence and is redistributed here with attribution.

---

**Intended use.** Decision support for student-success teams. This is a statistical
estimate, not an academic judgement: no prediction should be acted upon without a human
counsellor, and the service deliberately accepts no name, ID or contact detail.
