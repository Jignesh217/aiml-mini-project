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
| **Test accuracy** | **0.7638** (885 students never seen during training or tuning) |
| **Test macro-F1** | **0.7102** |
| **ROC-AUC (one-vs-rest)** | **0.9082** |
| **MCC** | **0.6160** |
| **Majority-class baseline** | 0.4994 accuracy / 0.2221 macro-F1 |
| **Inference cost** | 0.186 ms per row (single core, batch) |

![Confusion matrix on the hold-out set](reports/figures/08_confusion_matrix.png)

Semester-2 approved units alone account for ~20.3 % macro-F1 drop when permuted: the signal is in
in-course behaviour, not in entry grades. Gender dropout-recall gap is 0.034 — the model is
nearly balanced across gender, and the larger gaps it *does* have (fee status, age) are
reported rather than hidden.

## Documentation

| document | what it is |
|---|---|
| **[CODE_GUIDE.md](CODE_GUIDE.md)** | the complete walkthrough: every file, every function, every non-obvious line — **what** it does, **why** it is there, and the theory behind it, from zero to advanced |
| **[REPORT.md](REPORT.md)** | the formal submission: Parts A–I, all figures, mathematical formulations, and verified metrics |
| **[notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb)** | the same pipeline executed with commentary |
| **[reports/bi_dashboard.html](reports/bi_dashboard.html)** | standalone interactive BI cohort dashboard with slicers |
| **[SLIDES.md](SLIDES.md)** / `Student_Dropout_Presentation.pptx` | presentation / viva deck (17 slides) |
| **[POSTER.md](POSTER.md)** | conference/practical exam poster summary |
| **[ARTICLE.md](ARTICLE.md)** | technical article explaining the methodology and findings |
| **[VIVA_GUIDE.md](VIVA_GUIDE.md)** | concise oral viva preparation guide |

## Quick start

```bash
git clone https://github.com/Jignesh217/aiml-mini-project && cd aiml-mini-project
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

Stages can also be run one at a time:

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
| Logistic Regression | 0.7179 | 0.0176 | 0.7578 | C = 0.0746 |
| SVM (RBF) | 0.7171 | **0.0100** | 0.7567 | C = 213.7, γ = 7.07e-4 |
| **Random Forest** | 0.7168 | 0.0166 | 0.7703 | 800 trees, depth 16, min_leaf 2, log2 |
| Gradient Boosting | 0.7142 | 0.0184 | 0.7818 | lr 0.1, 200 iters, 15 leaves, min_leaf 20 |
| k-NN | 0.6615 | 0.0097 | 0.7409 | k = 5, Manhattan, uniform |
| Dummy (majority) | 0.2220 | 0.0002 | 0.4993 | — |

**Hold-out test set** (885 students):

| model | accuracy | macro-F1 | ROC-AUC |
|---|---:|---:|---:|
| **Random Forest (primary)** | **0.7638** | **0.7102** | **0.9082** |
| SVM (RBF) | 0.7424 | 0.7049 | 0.9044 |
| Logistic Regression | 0.7345 | 0.6962 | 0.9046 |
| Gradient Boosting | 0.7627 | 0.6957 | 0.9025 |
| k-NN | 0.7435 | 0.6602 | 0.8531 |
| Dummy (majority) | 0.4994 | 0.2221 | 0.5000 |

Per-class (primary model): Dropout P .820 / R .722 / F1 .768 · Enrolled P .488 / R .528 /
F1 .508 · Graduate P .836 / R .876 / F1 .855.

Paired t-tests over the shared folds show the forest is statistically indistinguishable
from logistic regression (p = 0.842), SVM (p = 0.950) and gradient boosting (p = 0.415),
and significantly better than k-NN (p = 0.002). With four models inside one standard
deviation, the choice is made on non-statistical grounds — interpretability, artefact
balance, stability across 5-fold/10-fold/repeated CV — rather than on a leaderboard.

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
src/app.py             Part H — FastAPI service (validation, logging, /health, /metrics)
src/templates/         Part H — the browser form
run_all.py             one command for the whole workflow
data/raw/data.csv      untouched UCI source (semicolon separated)
data/processed/        the exact train / test partitions used everywhere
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
