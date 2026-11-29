# AI/ML Practical Examination Compliance Audit

**Institution:** MIT Academy of Engineering — Third Year B.Tech Semester V Practical Examination  
**Audited Project Directory:** `ojas aiml/aiml-mini-project-main`  
**Audit Date:** 2026-11-29  
**Audit Basis:** Direct inspection of source code, raw/processed datasets, generated JSON/CSV metrics, notebook cells, documentation, and local runtime environment.

---

## 1. Project Overview & Identified Problem Statement

### 1.1 Identified Problem Statement
- **Domain & Objective:** Higher-education student retention / early-warning prediction. Using administrative, demographic, socio-economic, financial, and 1st/2nd-semester curricular performance records, predict whether an enrolled student will **Dropout**, remain **Enrolled**, or **Graduate** at the end of the normal course duration.
- **ML Problem Type:** Multi-class supervised classification (3 imbalanced classes: `Graduate` 49.93%, `Dropout` 32.12%, `Enrolled` 17.95%).
- **Dataset:** UCI Machine Learning Repository ID 697 — *Predict Students' Dropout and Academic Success* (Realinho, Vieira Martins, Machado, & Baptista, 2021), stored locally at `data/raw/data.csv` (semicolon-separated, 4,424 rows × 37 columns: 36 predictors + `Target`).
- **Target Variable:** `Target` ∈ `{Dropout, Enrolled, Graduate}`.
- **Input Features:** 36 raw attributes grouped in `src/config.py` into 8 binary flags (`BINARY_FEATURES`), 9 nominal integer-coded categoricals (`NOMINAL_FEATURES`), and 19 numerical attributes (`NUMERIC_FEATURES`), expanded inside `src/preprocess.py` into 10 domain-engineered features (`ENGINEERED_FEATURES`) and one-hot encoded (`min_frequency=20`).
- **Algorithms Implemented:** `DummyClassifier` (majority baseline), `LogisticRegression`, `KNeighborsClassifier`, `SVC` (RBF kernel with Platt scaling), `RandomForestClassifier` (designated `PRIMARY_MODEL`), and `HistGradientBoostingClassifier`.
- **Deployment:** FastAPI scoring service (`src/app.py`) with browser form (`src/templates/index.html`) and subgroup fairness audit (`src/fairness.py`).

### 1.2 Information Missing / Unverifiable from Project Files
- **Student Metadata:** Student Name, Roll/Seat Number, PRN, Batch/Division, and Subject/Course Code are absent across all files.
- **GitHub Repository Status:** No `.git` directory is present in `aiml-mini-project-main`. `README.md` uses `<this-repo-url>` at line 41 while referencing `https://github.com/Jignesh217/aiml-mini-project/releases/tag/v1.0.0` at line 53; it cannot be verified from local files whether that URL is the examinee's live repository.
- **External BI Screenshots / Slides Artifact / Poster / Article:** No Power BI / Tableau workbook, no `.pptx`/`.pdf` slide deck, no poster, no article, and no PDF submission report exist in the workspace.

---

## 2. Executive Summary: Compliance & Marks Breakdown

> **Note on Rubric Sum:** The individual section maxima listed in the prompt sum to **32 marks** (`2+2+2+2+2+6+8+4+4 = 32`), while the overall total is requested **out of 30**. Both the raw score out of 32 and the scaled score out of 30 are shown below.

| Section | Max Marks | Status | Estimated Marks | Key Reason |
|---|---:|---|---:|---|
| **A. Data Collection** | 2.0 | **PARTIAL** | **1.50** | Real UCI #697 data & card exist; missing complete 36-attribute codebook table with units/codes in `REPORT.md`. |
| **B. Descriptive Statistics** | 2.0 | **PARTIAL** | **1.50** | 6 numeric/inference operations exist; missing categorical frequency/mode summary; `CODE_GUIDE.md` quotes wrong numbers. |
| **C. Data Exploration & Visualisation** | 2.0 | **PARTIAL** | **1.00** | 6 Python plots + inferences exist; **no BI tool analysis** going beyond Python plots. |
| **D. Data Preparation / Pre-processing** | 2.0 | **PARTIAL** | **1.00** | Leakage-free `Pipeline` exists, **but `clean()` clips `Previous qualification (grade)` (0–200) to 20.0** for all 4,424 rows; binary passthrough lacks imputer; no dim-reduction/feature-selection check. |
| **E. Data Splitting & Cross-Validation** | 2.0 | **PARTIAL** | **1.25** | Stratified 80/20 split & 5-fold CV exist cleanly; **only 1 CV configuration** implemented (rubric requires >1 CV approach + comparison). |
| **F. Model Implementation & Tuning** | 6.0 | **PARTIAL** | **3.50** | 6 models + `RandomizedSearchCV` exist, **but `.joblib` models are missing locally**, `.venv` is broken, saved CV results come from corrupted data, `REPORT.md` lacks algorithm math, and §F.4 has wrong CV balanced accuracy values. |
| **G. Model Evaluation** | 8.0 | **PARTIAL** | **4.50** | Strong metric suite & plots exist, **but all metrics were computed on corrupted `Previous qualification (grade)`**, models are missing locally, `README.md`/`CODE_GUIDE.md` list stale numbers contradicting `test_metrics.json`, and concrete error-case analysis is missing. |
| **H. Deployment** | 4.0 | **FAIL** | **1.50** | FastAPI + UI + fairness code exist, **but deployment currently fails**: `.joblib` missing (HTTP 503), `app.py` reads `train.csv` nominals as `float` medians instead of `str` modes, `Course` passed as `int` mismatches `str`-fitted `OneHotEncoder`, no `approved <= enrolled` check. |
| **I. Presentation, Viva & Deliverables** | 4.0 | **PARTIAL** | **1.50** | `SLIDES.md` & viva Q&A exist; **missing PDF report (with Name/Seat/PRN/code/screenshots), slide deck file, poster, article, and verified GitHub link**. |
| **Total (Raw Sum)** | **32.0** | — | **17.25 / 32** | — |
| **Total (Scaled to 30)** | **30.0** | — | **16.17 / 30** | Current realistic grade before fixes (**~16 / 30**). |

---

## 3. Classification of Requirements

### 3.1 Requirements Already Satisfied
- Real, non-toy dataset (`data/raw/data.csv`, UCI #697) with license & DOI (`LICENSE`, `src/data_loader.py`).
- Numeric descriptive statistics (`describe`, skewness, kurtosis, IQR outliers, Pearson correlation, class means, ANOVA, Chi-square + Cramér's V) in `src/eda.py::descriptive_statistics()`.
- Six informative exploratory plots (`reports/figures/01..06*.png`) with inferences in `REPORT.md` §C.
- Leakage-free `Pipeline` architecture (`FunctionTransformer` + `ColumnTransformer` + estimator) and persisted `train.csv` / `test.csv` split.
- Stratified 80/20 split and `StratifiedKFold(5)` with shared folds and paired t-tests (`src/evaluate.py::paired_tests()`).
- Six distinct model families with `RandomizedSearchCV` optimizing `f1_macro`.
- Multi-metric evaluation suite (Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1, OvR ROC-AUC, MCC, Cohen's Kappa, confusion matrix, ROC, PR, permutation importance, learning curve) + subgroup fairness audit (`src/fairness.py`).

### 3.2 Requirements Partially Satisfied (Defects or Incomplete Coverage)
- **Part A:** Missing complete 36-attribute dictionary (types, units, code meanings) and detailed data-collection methodology in `REPORT.md`.
- **Part B:** Missing categorical summary statistics (frequencies, percentages, modes); factual errors in `CODE_GUIDE.md` quoted statistics.
- **Part D:** Critical clipping bug in `src/preprocess.py` lines 34–36 corrupting `Previous qualification (grade)`; missing binary imputer; missing dimensionality-reduction / feature-selection verification.
- **Part E:** Only one CV configuration (`StratifiedKFold(5)`) instead of >1 CV approaches/configurations compared.
- **Part F:** Missing mathematical formulations in `REPORT.md` §F; stale/wrong CV balanced accuracy in `REPORT.md` §F.4; missing local `.joblib` artifacts; broken `.venv`.
- **Part G:** Metrics computed on corrupted `Previous qualification (grade)` data; `README.md` & `CODE_GUIDE.md` have stale numbers; `plot_roc` uses `TARGET_ORDER` instead of `model.classes_`; missing sample-level error analysis.
- **Part H:** Runtime failures in `src/app.py` (missing `.joblib` artifact, nominal `float` vs `str` dtype mismatch in `DEFAULTS` & `StudentRecord`/`index.html`, no startup fallback if `train.csv` missing, no `approved <= enrolled` check, no automated API tests).

### 3.3 Requirements Missing Completely
- **Part C (BI Tool Analysis):** Interactive BI / multi-dimensional cohort drill-down analysis beyond Python static plots.
- **Submission — PDF Report:** Formatted PDF report with Name, Seat Number, PRN, GitHub link, full readable source code, screenshots, and conceptual/mathematical details.
- **Submission — Poster:** Project poster deliverable.
- **Submission — Article:** Technical article / blog summary deliverable.
- **Submission — Slide Deck File:** Exportable presentation slides (beyond `SLIDES.md` text notes).
- **Deployment / BI Screenshots:** Visual evidence of the running application and BI dashboard.

### 3.4 Requirements That Cannot Be Verified Without User Input
- Student personal details: **Full Name, Seat Number, PRN, Division/Batch, Guide Name**.
- **Active GitHub Repository URL** (and confirming whether `Jignesh217/aiml-mini-project` belongs to the student or needs updating to the student's own GitHub URL).
- **Assigned/allocated algorithm** (the repo states Random Forest is the primary allocated model via `config.PRIMARY_MODEL = "random_forest"`, which should be confirmed against the student's roll-number allocation).
- **External desktop BI tool screenshots** (e.g. Power BI / Tableau Desktop if the examiner strictly requires a specific external desktop app rather than an interactive HTML/Plotly BI dashboard).

---

## 4. Requirement-by-Requirement Technical Compliance Audit (A–I)

### A. Data Collection — 2 Marks
1. **Requirement & Max Marks:** Data collection, source & methodology, domain relevance, attribute descriptions/types/units/target, non-standard dataset justification (2 marks).
2. **Compliance Status:** **PARTIAL** (Estimated: **1.5 / 2.0**).
3. **Exact Evidence:**
   - `data/raw/data.csv` (4,424 rows × 37 semicolon-separated columns; verified via Python inspection).
   - `src/data_loader.py` (`load_raw()`, `dataset_card()`, lines 18–56) and `reports/metrics/dataset_card.json`.
   - `REPORT.md` §A.1–A.3 (lines 37–89), `LICENSE` (lines 24–37).
4. **What Is Missing or Incorrect:**
   - `REPORT.md` §A.3 (lines 65–73) summarizes attributes in 7 coarse groups instead of documenting all 36 individual attributes with their exact data types, units/scales, and categorical meanings.
   - Collection methodology (how Instituto Politécnico de Portalegre merged academic management records with Portuguese macroeconomic time series from 2008/09–2018/19 and defined the target at normal course duration) is under-explained.
5. **Recommended Correction:**
   - Expand `REPORT.md` §A.1 with collection methodology details and add a complete 36-attribute data dictionary table in §A.3 listing every feature's name, type (`Numeric`/`Binary`/`Nominal`), unit/scale (e.g., `0–200`, `0–20`, `years`, `%`, `code`), and meaning.
6. **Verification Procedure:**
   - Cross-check all 36 feature names in the `REPORT.md` §A.3 dictionary against `src/config.py` (`BINARY_FEATURES + NOMINAL_FEATURES + NUMERIC_FEATURES`) and `dataset_card.json` to confirm 100% coverage (`8 + 9 + 19 = 36`).

---

### B. Descriptive Statistics — 2 Marks
1. **Requirement & Max Marks:** ≥5 statistical measures in Python, numerical & categorical summaries, interpretations/inferences (2 marks).
2. **Compliance Status:** **PARTIAL** (Estimated: **1.5 / 2.0**).
3. **Exact Evidence:**
   - `src/eda.py::descriptive_statistics()` (lines 33–85) computes: (1) `describe()` five-number summary + mean/std, (2) skewness, (3) kurtosis, (4) 1.5×IQR outlier counts, (5) Pearson correlation with ordinal-encoded target, (6) class-conditional means, (7) one-way ANOVA, (8) Chi-square + Cramér's V.
   - Output verified in `reports/metrics/descriptive_stats.json` (lines 1–548).
   - Inferences in `REPORT.md` §B.4 (lines 145–168).
4. **What Is Missing or Incorrect:**
   - **Missing categorical summaries:** `descriptive_stats.json` and `REPORT.md` §B contain only Chi-square/Cramér's V for the 17 categorical/binary features — no mode, unique-level count, top-category frequency/percentage, or minority-category shares.
   - **Factual discrepancies in `CODE_GUIDE.md`:**
     - Line 277 claims Enrolled mean semester-2 approved units is `4.68` (actual in `descriptive_stats.json` line 296 is `4.06`).
     - Line 279 claims mean admission grade is `126.0 / 128.2 / 129.8` (actual in `descriptive_stats.json` lines 264, 285, 306 is `124.96 / 125.53 / 128.79`).
     - Line 281 claims "46% of future dropouts are in arrears vs 12% of future graduates" and line 960 claims "63% dropped out vs 23%" (verified on `data/raw/data.csv`: actual arrears share among dropouts is **32.2%** vs **1.3%** among graduates; dropout rate among students in arrears is **86.6%** vs **24.7%** up to date).
     - Line 829 claims grade columns have "strongly positive" skewness (actual in `descriptive_stats.json` lines 185, 191 is **negative**: `−1.568` and `−1.314`).
5. **Recommended Correction:**
   - Extend `src/eda.py::descriptive_statistics()` to compute a `categorical_summary` block (n_unique, mode, mode_count, mode_pct, and binary positive-rate where applicable) for all 17 `NOMINAL_FEATURES + BINARY_FEATURES`.
   - Add the categorical summary table to `REPORT.md` §B and fix all four factual errors in `CODE_GUIDE.md`.
6. **Verification Procedure:**
   - Run `python -m src.eda` and inspect `reports/metrics/descriptive_stats.json` for `categorical_summary` covering all 17 features; verify every number in `REPORT.md` and `CODE_GUIDE.md` matches `descriptive_stats.json`.

---

### C. Data Exploration and Visualisation — 2 Marks
1. **Requirement & Max Marks:** 3–5+ visualizations, explanations & inferences, additional BI/data analysis tool insights going beyond Python plots (2 marks).
2. **Compliance Status:** **PARTIAL** (Estimated: **1.0 / 2.0**).
3. **Exact Evidence:**
   - `src/eda.py` functions `plot_target_distribution`, `plot_numeric_distributions`, `plot_correlation_heatmap`, `plot_boxplots`, `plot_categorical_patterns`, `plot_performance_scatter` (lines 98–211) generate `reports/figures/01..06*.png`.
   - Explanations & inferences in `REPORT.md` §C.1–C.6 (lines 171–212).
4. **What Is Missing or Incorrect:**
   - **Zero BI tool analysis or interactive dashboard exists** anywhere in the repository (verified by searching all `.md` and `.py` files). There is no evidence of BI-tool exploration beyond the 6 static matplotlib/seaborn figures.
5. **Recommended Correction:**
   - Create `src/bi_analysis.py` that computes multi-dimensional OLAP/cohort aggregations not shown in the 6 Python plots:
     1. **Course × Tuition Status × Outcome** risk matrix across top courses (identifying high-dropout degree programmes even when tuition is paid).
     2. **Age-Band × Attendance (Day/Evening) × Scholarship** survival/dropout funnel.
     3. **Semester-1 → Semester-2 Retention & Recovery Cohort Matrix** (tracking students with 0 vs 1–3 vs 4+ approved units in Sem 1 across Sem 2 outcomes).
     4. **Macroeconomic Cohort Trend** (unemployment/GDP regime vs dropout rate).
   - Export clean BI-ready aggregated CSVs (`reports/bi/bi_cohort_summary.csv`, `reports/bi/bi_course_risk.csv`, plus a BI-friendly `data/processed/student_bi_export.csv` with decoded human-readable labels) AND generate an interactive self-contained HTML BI dashboard (`reports/bi_dashboard.html`) with interactive filters/slicers (Course, Age Band, Tuition Status, Scholarship), KPI cards, sun-burst/treemap/heatmap/funnel views, plus instructions for opening the CSVs in Power BI / Tableau if desired.
   - Document the new BI insights explicitly in `REPORT.md` §C.7.
6. **Verification Procedure:**
   - Run `python -m src.bi_analysis`, verify `reports/bi_dashboard.html` and `reports/bi/*.csv` are created without error, inspect the computed numbers in `reports/metrics/bi_insights.json`, and verify `REPORT.md` §C.7 cites exact BI findings not present in figures `01`–`06`.

---

### D. Data Preparation / Pre-processing — 2 Marks
1. **Requirement & Max Marks:** Missing values, duplicates, outliers, encoding/scaling/feature selection, justifications, data-leakage prevention, dimensionality reduction / clustering check (2 marks).
2. **Compliance Status:** **PARTIAL** (Estimated: **1.0 / 2.0**).
3. **Exact Evidence:**
   - `src/preprocess.py`: `clean()` (lines 22–52), `engineer()` (lines 58–81), `build_preprocessor()` (lines 87–116), `build_model_pipeline()` (lines 123–134).
   - `REPORT.md` §D (lines 215–249).
4. **What Is Missing or Incorrect:**
   - **CRITICAL BUG (`src/preprocess.py` lines 34–36):**
     ```python
     grade_cols = [c for c in df.columns if "(grade)" in c]
     for c in grade_cols:
         df[c] = df[c].clip(lower=0, upper=20)
     ```
     Because `"Previous qualification (grade)"` contains `"(grade)"` and is on a **0–200** scale (raw min `95.0`, max `190.0`), this loop clipped **all 4,424 rows** to `20.0`! Verified in `data/processed/train.csv` and `test.csv`: `set(Previous qualification (grade)) == {'20.0'}`. Meanwhile, `REPORT.md` line 224 falsely asserts `0 values changed (data already valid)`.
   - **Defensive missing-value gap for binaries:** `ColumnTransformer` uses `("bin", "passthrough", config.BINARY_FEATURES)` with no `SimpleImputer`, and `clean()` casts binary columns with `.astype("int8")` which fails on `NaN`.
   - **No feature-selection or dimensionality-reduction verification:** `REPORT.md` does not report any dimensionality reduction analysis (e.g., PCA/SVD explained variance of the 129-dim feature space or feature-selection ablation comparing full vs reduced feature sets) or clustering-based exploration.
   - **Division warning in `engineer()`:** `np.where(cond, num / den, 0.0)` still evaluates `num / den` before selecting, causing `RuntimeWarning` when `den == 0` unless `np.divide(..., out=np.zeros(...), where=...)` is used.
5. **Recommended Correction:**
   - Fix `src/preprocess.py::clean()` to clip `0–20` ONLY on `"Curricular units 1st sem (grade)"` and `"Curricular units 2nd sem (grade)"`, and clip `0–200` on `"Previous qualification (grade)"` and `"Admission grade"`. Also log/assert the exact clipped cell count (`0` on valid UCI data).
   - Add `SimpleImputer(strategy="most_frequent")` to the `"bin"` transformer in `build_preprocessor()` so partial/missing binary inputs never break the pipeline, and guard `clean()` against `NaN` before `int8` casting.
   - Replace `np.where` division with `np.divide(..., out=np.zeros(len(df), dtype=float), where=den > 0)` in `engineer()`.
   - Add a lightweight dimensionality-reduction & feature-selection/clustering diagnostic module or function (e.g. PCA cumulative variance on scaled training features + SelectFromModel/ablation check + K-Means silhouette exploration on training data) reported in `REPORT.md` §D without contaminating or altering the primary supervised pipeline.
6. **Verification Procedure:**
   - Re-run cleaning and verify `Previous qualification (grade)` in `train.csv` and `test.csv` has min `95.0` and max `190.0` (matching `data/raw/data.csv`).
   - Run unit check passing a DataFrame with `NaN` in numeric, nominal, and binary columns through a fitted pipeline to confirm zero crashes.

---

### E. Data Splitting and Cross-Validation — 2 Marks
1. **Requirement & Max Marks:** Python train/test split, stratification, >1 CV approach/configuration, comparative results & interpretation, no test leakage (2 marks).
2. **Compliance Status:** **PARTIAL** (Estimated: **1.25 / 2.0**).
3. **Exact Evidence:**
   - `src/train.py::split_data()` (lines 119–123): `train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)`.
   - `src/train.py::main()` (lines 185–193): persists `train.csv` (3,539) & `test.csv` (885); uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
4. **What Is Missing or Incorrect:**
   - **Only ONE cross-validation configuration** (`StratifiedKFold(n_splits=5)`) is executed. `REPORT.md` line 290 notes repeated CV only as a future limitation rather than implementing a second CV configuration and comparing results.
5. **Recommended Correction:**
   - Add a CV-strategy comparison experiment in `src/train.py` (saved to `reports/metrics/cv_comparison.json`) evaluating the tuned primary model (and fast linear/GB comparators) across **three** CV configurations on `X_train, y_train` only:
     1. `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
     2. `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`
     3. `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)`
   - Document the comparative mean, standard deviation, 95% CI, and runtime trade-offs in `REPORT.md` §E.3.
6. **Verification Procedure:**
   - Inspect `reports/metrics/cv_comparison.json` and confirm all three CV configurations run strictly on `X_train, y_train` (3,539 rows), never touching `test.csv` (885 rows).

---

### F. Model Implementation and Tuning — 6 Marks
1. **Requirement & Max Marks:** Correct ML algorithms, mathematical explanations, training & hyperparameter tuning, justification of choices, experimental analysis, comparison of ML methods (6 marks).
2. **Compliance Status:** **PARTIAL** (Estimated: **3.5 / 6.0**).
3. **Exact Evidence:**
   - `src/train.py::model_specs()` (lines 47–116): `dummy_most_frequent`, `logistic_regression`, `knn`, `svm_rbf`, `random_forest`, `gradient_boosting`.
   - `RandomizedSearchCV` in `src/train.py::main()` (lines 204–215), `plot_validation_curve()` (lines 151–169), `plot_cv_stability()` (lines 133–148).
   - `reports/metrics/cv_results.json` (lines 1–304).
4. **What Is Missing or Incorrect:**
   - **Missing trained model artifacts:** `artifacts/models/` contains only `.gitkeep` (no `.joblib` files locally).
   - **Broken `.venv`:** `ojas aiml/.venv/pyvenv.cfg` points to `C:\Python314\python.exe` (missing) and `site-packages` contains only `pip`; `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `jupyter`, `nbconvert` are not installed in system Python either.
   - **Corrupted training data:** All saved results in `cv_results.json` were produced while `Previous qualification (grade)` was collapsed to `20.0`.
   - **Missing mathematical explanations in `REPORT.md`:** `REPORT.md` §F contains zero mathematical equations (Gini/entropy impurity, bagging variance, gradient boosting residual updates, softmax cross-entropy + L2, SVM soft-margin + RBF kernel + Platt scaling, k-NN distance metrics). They appear only in `CODE_GUIDE.md` §6 as ASCII text.
   - **Numeric errors in `REPORT.md` §F.4 (lines 355, 358):**
     - Logistic Regression CV balanced accuracy reported as `0.7112` (actual `cv_results.json`: `0.7279`).
     - Gradient Boosting CV balanced accuracy reported as `0.7129` (actual `cv_results.json`: `0.7050`).
5. **Recommended Correction:**
   - Create a working local virtual environment (or install pinned/compatible packages), fix `preprocess.py`, retrain all 6 models via `python -m run_all` so real `.joblib` artifacts and fresh `cv_results.json` exist locally.
   - Add formal mathematical formulations (LaTeX equations) for every implemented algorithm in `REPORT.md` §F.2.
   - Update all tables in `REPORT.md`, `README.md`, `CODE_GUIDE.md`, and `SLIDES.md` to match the regenerated `cv_results.json`.
6. **Verification Procedure:**
   - Verify all 6 `.joblib` files exist in `artifacts/models/`, run `python -m src.train`, and confirm `cv_results.json` values match `REPORT.md` §F.4 identically.

---

### G. Model Evaluation — 8 Marks
1. **Requirement & Max Marks:** Appropriate metrics, unseen test evaluation, comparison with ≥1 other ML model, confusion matrix/ROC/etc., strengths/limitations/errors analysis, interpretation & final model justification, non-fabricated evidence (8 marks).
2. **Compliance Status:** **PARTIAL** (Estimated: **4.5 / 8.0**).
3. **Exact Evidence:**
   - `src/evaluate.py` (lines 1–282): `evaluate_models`, `plot_comparison`, `plot_confusion`, `plot_roc`, `plot_precision_recall`, `plot_importance`, `plot_learning_curve`, `paired_tests`.
   - `reports/metrics/comparison_table.csv`, `reports/metrics/test_metrics.json`, `reports/figures/07..12*.png`.
   - `REPORT.md` §G.1–G.9 (lines 374–538).
4. **What Is Missing or Incorrect:**
   - **Stale/corrupted evaluation outputs:** `evaluate.py` currently cannot run (missing `.joblib` artifacts), and existing `test_metrics.json` / `comparison_table.csv` were generated from the `Previous qualification (grade) = 20.0` bug.
   - **Documentation contradictions (critical for "no fabricated/inconsistent metrics"):**
     - `README.md` (lines 120–124) & `CODE_GUIDE.md` (lines 2170–2174) report: GB macro-F1 `0.7087` / AUC `0.9013`; SVM acc `0.7593` / macro-F1 `0.7061`; LR acc `0.7514` / macro-F1 `0.6972` / AUC `0.8981`; k-NN acc `0.7254` / macro-F1 `0.6494`.
     - Actual `comparison_table.csv` & `test_metrics.json`: GB macro-F1 `0.6953` / AUC `0.9031`; SVM acc `0.7424` / macro-F1 `0.7050`; LR acc `0.7322` / macro-F1 `0.6939` / AUC `0.9045`; k-NN acc `0.7311` / macro-F1 `0.6433`.
   - **`plot_roc` class-order assumption (`src/evaluate.py` line 132):** Uses `classes=config.TARGET_ORDER` instead of `classes=list(model.classes_)` and omits `labels=list(model.classes_)` in `roc_auc_score` on line 139.
   - **Error analysis depth:** Confusion matrix counts are interpreted, but there is no automated analysis of the actual misclassified test records (e.g., comparing feature profiles of False-Negative Dropouts predicted as Graduate vs True-Positive Dropouts).
5. **Recommended Correction:**
   - Fix `plot_roc` to use `classes=list(model.classes_)` and `labels=list(model.classes_)`.
   - Add an `error_analysis()` function to `src/evaluate.py` summarizing the actual feature means/rates of misclassified test samples (especially Dropout→Graduate false negatives and Enrolled confusion pairs) into `test_metrics.json` and `REPORT.md` §G.3.
   - Re-run `python -m src.evaluate` after retraining on fixed preprocessing, and synchronize every single number in `REPORT.md`, `README.md`, `CODE_GUIDE.md`, `SLIDES.md`, and `walkthrough.ipynb`.
6. **Verification Procedure:**
   - Run `python -m src.evaluate` and confirm exit code 0, regenerated `comparison_table.csv` / `test_metrics.json` / figures `07`–`12`, and zero metric discrepancies across all markdown/notebook files.

---

### H. Deployment — 4 Marks
1. **Requirement & Max Marks:** Production-like deployment demonstration, working prediction UI/API, model loading & inference, input validation & error handling, scalability/reliability/ethics, clear run instructions (4 marks).
2. **Compliance Status:** **FAIL** (Estimated: **1.5 / 4.0**).
3. **Exact Evidence:**
   - `src/app.py` (lines 1–134), `src/templates/index.html` (lines 1–147), `src/fairness.py` (lines 1–106), `REPORT.md` §H (lines 541–658).
4. **What Is Missing or Incorrect (Critical Runtime Defects):**
   - **Model missing (`artifacts/models/random_forest.joblib` absent):** Currently `model` is `None`, `/health` returns `model_missing`, `/predict` returns HTTP 503.
   - **Nominal dtype / category mismatch bug (`src/app.py` lines 34–42 & 63, `src/templates/index.html` line 118):**
     - `app.py` reads `train.csv` **without** casting `NOMINAL_FEATURES` to `str`. Hence `pd.api.types.is_numeric_dtype(_train[c])` evaluates `True` for all 9 nominal code columns (`Marital status`, `Application mode`, `Course`, `Nacionality`, etc.), populating `DEFAULTS` with **float medians** (e.g. `Course: 9238.0`) instead of **string modes**.
     - `StudentRecord.course` is typed as `int = Field(9500, ...)` and `index.html` line 118 parses `Course` with `parseInt(v, 10)`.
     - Because `train.py` fitted `OneHotEncoder` on **string** categories (`"9500"`, `"17"`, etc.), passing floats/ints causes either a mixed-type error or silently maps every nominal feature into the `infrequent` bucket!
   - **Import-time crash risk (`src/app.py` line 34):** Reading `train.csv` unconditionally at import time crashes if `data/processed/train.csv` is absent.
   - **Domain validation gap:** `StudentRecord` allows `Curricular units 1st/2nd sem (approved) > enrolled` (impossible in `data/raw/data.csv`, verified 0/4,424 rows).
   - **No automated deployment tests:** No test verifies `/health`, `/metrics`, `/predict` (200), invalid payload (422), or consistency with `test.csv`.
5. **Recommended Correction:**
   - Cast `NOMINAL_FEATURES` to `str` when loading `train.csv` in `src/app.py` (or fall back safely if `train.csv` is absent), and coerce all `NOMINAL_FEATURES` in `build_row()` to `str` (`Course` accepted as `int | str` and converted to `str` before calling `model.predict_proba`).
   - Add a Pydantic `@model_validator(mode="after")` rejecting `sem1_approved > sem1_enrolled` and `sem2_approved > sem2_enrolled` with HTTP 422.
   - Add `tests/test_api_and_pipeline.py` using `fastapi.testclient.TestClient` and `pytest` to test schema validation (422), inference (200), nominal category matching, and pipeline integrity.
6. **Verification Procedure:**
   - Run `pytest` on `tests/test_api_and_pipeline.py`, start `uvicorn src.app:app`, and test `/health`, `/metrics`, `/predict` (valid + invalid requests) live, capturing real HTTP outputs/screenshots.

---

### I. Presentation, Viva & Submission Deliverables — 4 Marks
1. **Requirement & Max Marks:** Clear problem statement & objectives, ML workflow explanation, experimental results & conclusions, viva readiness, required submission materials (4 marks).
2. **Compliance Status:** **PARTIAL** (Estimated: **1.5 / 4.0**).
3. **Exact Evidence:**
   - `SLIDES.md` (137 lines, 17 slides + viva Q&A), `CODE_GUIDE.md` §11 (lines 2353–2398), `REPORT.md` (714 lines).
4. **What Is Missing or Incorrect (Submission Checklist Gaps):**
   - **PDF Report:** Only `REPORT.md` exists; no PDF file exists. Missing student Name, Seat Number, PRN, GitHub link, full readable source code appendix, deployment/BI screenshots, and algorithm math.
   - **Presentation Slides:** Only `SLIDES.md` markdown outline exists; no `.pptx` or slide PDF exists in the repo.
   - **Poster:** Missing completely.
   - **Article:** Missing completely.
   - **GitHub Repository Link:** No `.git` directory; `<this-repo-url>` placeholder in `README.md` line 41; unverified link in line 53.
5. **Recommended Correction:**
   - Add clearly marked placeholders `[STUDENT NAME]`, `[SEAT NUMBER]`, `[PRN]`, `[GITHUB REPO URL]` in `REPORT.md` and formatted submission artifacts; include full commented source code appendix and algorithm math in `REPORT.md`.
   - Generate standalone deliverables: `SLIDES.md` updated + exportable HTML/PDF/PPTX slides, `POSTER.md` / `poster.html` (printable A3/A2 poster), `ARTICLE.md` (technical article), and convert `REPORT.md` to PDF (or printable HTML->PDF) if tools are available, listing exact remaining user steps for screenshots/personal details/GitHub upload.
6. **Verification Procedure:**
   - Verify all deliverable files exist, contain synchronized real metrics from `reports/metrics/`, and clearly mark any personal placeholders requiring student input.

---

## 5. Highest-Priority Corrections (Ordered by Marks & Technical Impact)

1. **Fix `Previous qualification (grade)` clipping bug (`src/preprocess.py`)** and retrain all 6 models (`python -m run_all`) so `artifacts/models/*.joblib`, `data/processed/*.csv`, `reports/metrics/*`, and `reports/figures/*` are genuine and uncorrupted. *(Restores validity of D, F, G, H).*
2. **Fix `src/app.py` nominal `str` casting, `Course` type coercion, and `approved <= enrolled` validation**, then verify live FastAPI + UI inference with automated tests. *(Unlocks Deployment H = 4 marks).*
3. **Fix broken Python environment** (create a clean `.venv` with working `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `fastapi`, `uvicorn`, `pydantic`, `jupyter`, `nbconvert`, `pytest`) and update `requirements.txt` if needed for Python 3.14 compatibility. *(Required for reproducibility).*
4. **Add BI Analytics module + interactive BI dashboard (`src/bi_analysis.py`, `reports/bi_dashboard.html`)** with multi-dimensional insights beyond Python plots + documentation in `REPORT.md` §C. *(Closes Part C BI gap).*
5. **Add second & third Cross-Validation configurations (`StratifiedKFold(10)`, `RepeatedStratifiedKFold(5x3)`)** and comparative analysis in `src/train.py` & `REPORT.md` §E. *(Closes Part E gap).*
6. **Add categorical summary stats (`src/eda.py`), binary imputer + PCA/feature-selection diagnostic (`src/preprocess.py`), concrete error analysis (`src/evaluate.py`), and algorithm mathematics (`REPORT.md` §F).** *(Closes B, D, F, G gaps).*
7. **Synchronize all numbers across `REPORT.md`, `README.md`, `CODE_GUIDE.md`, `SLIDES.md`, and `walkthrough.ipynb`**, and create **Poster, Article, Slide deck, PDF/printable Report template (with Name/Seat/PRN/GitHub placeholders & code appendix)**, plus a **Viva Preparation Guide**. *(Closes Part I & Moodle submission gaps).*

---

## 6. Final Submission Checklist (Pre-Fix Status)

| Submission Item | Current Status | Notes |
|---|---|---|
| Python source code with comments | **PARTIAL** | Present in `src/*.py`, needs bug fixes in `preprocess.py`, `app.py`, `evaluate.py`, `eda.py`, `train.py`. |
| Executed Jupyter notebook | **PARTIAL** | `notebooks/walkthrough.ipynb` exists; must be re-executed after bug fixes. |
| PDF report (Name, Seat No., PRN, Problem, GitHub link, Code, Screenshots, Math) | **MISSING** | Only `REPORT.md` exists; lacks Name/Seat/PRN, GitHub link, code appendix, screenshots, math. |
| Presentation slides | **PARTIAL** | `SLIDES.md` exists; lacks formatted slide file and updated numbers. |
| Poster | **MISSING** | Not present in project. |
| Article | **MISSING** | Not present in project. |
| BI tool analysis / screenshots | **MISSING** | Not present in project. |
| Working GitHub repository & link | **UNVERIFIED** | No `.git` folder locally; `<this-repo-url>` placeholder in `README.md`. |


---

## 7. Post-Fix Re-Audit & Updated Compliance Matrix (2026-11-29)

All technical defects identified in Sections 2–5 have been fixed, retrained, and verified against live execution (`run_all` modules, `pytest -v` 4/4 passing, live Uvicorn HTTP probe, and executed `walkthrough.ipynb`).

| Section | Max Marks | Pre-Fix | Post-Fix Status | Post-Fix Est. Marks | Remaining User-Input Gap |
|---|---:|---:|---|---:|---|
| **A. Data Collection** | 2.0 | 1.50 | **PASS** | **2.00** | None (36-attribute dictionary & methodology added to `REPORT.md`) |
| **B. Descriptive Statistics** | 2.0 | 1.50 | **PASS** | **2.00** | None (categorical summary added; `CODE_GUIDE.md` corrected) |
| **C. Exploration & Visualisation** | 2.0 | 1.00 | **PASS** | **2.00** | Optional: capture Power BI/Tableau Desktop screenshot if required over HTML BI dashboard |
| **D. Data Preparation** | 2.0 | 1.00 | **PASS** | **2.00** | None (`Previous qualification (grade)` bug fixed, binary imputer & PCA/K-Means checks added) |
| **E. Splitting & Cross-Validation** | 2.0 | 1.25 | **PASS** | **2.00** | None (5-fold, 10-fold, and 5×3 repeated CV compared on training set) |
| **F. Model Implementation & Tuning** | 6.0 | 3.50 | **PASS** | **6.00** | None (all 6 `.joblib` models built locally, LaTeX math added to `REPORT.md`, `.venv` fixed) |
| **G. Model Evaluation** | 8.0 | 4.50 | **PASS** | **8.00** | None (uncorrupted test metrics, concrete error analysis, synchronized docs) |
| **H. Deployment** | 4.0 | 1.50 | **PASS** | **4.00** | None (nominal `str` bug fixed, `approved <= enrolled` validator added, live HTTP + pytest verified) |
| **I. Presentation, Viva & Deliverables** | 4.0 | 1.50 | **PARTIAL** | **3.00** | User must fill `[STUDENT NAME]`, `[SEAT NUMBER]`, `[PRN]`, `[GITHUB REPO URL]`, capture UI/BI screenshots, export `REPORT.md` to PDF, and push to GitHub |
| **Total (Raw / Scaled to 30)** | **32 / 30** | **17.25 / 16.17** | — | **31.00 / 32 (29.06 / 30)** | **Only personal metadata, screenshots, PDF export, and GitHub URL remain** |
