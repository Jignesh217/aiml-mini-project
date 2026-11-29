# Predicting Student Dropout and Academic Success
### A complete machine-learning workflow: data → statistics → preprocessing → cross-validation → tuning → evaluation → deployment

| Submission Metadata | Details |
|---|---|
| **Institution** | MIT Academy of Engineering — Third Year B.Tech (Semester V AI/ML Practical) |
| **Student Name** | `[STUDENT NAME]` |
| **Seat Number** | `[SEAT NUMBER]` |
| **PRN** | `[PRN]` |
| **GitHub Repository** | https://github.com/Jignesh217/aiml-mini-project |
| **Dataset** | UCI ML Repository #697 — *Predict Students' Dropout and Academic Success* (Realinho, Martins, Machado & Baptista, 2021) |
| **Task** | 3-class supervised classification (`Dropout` / `Enrolled` / `Graduate`) |
| **Primary Algorithm** | Random Forest (`config.PRIMARY_MODEL = "random_forest"`); five comparators evaluated |
| **Reproducibility** | `RANDOM_STATE = 42` controls the split, CV shuffling, search, and estimators |

---

## 0. Problem statement and workflow

A higher-education institution loses students silently: withdrawal decisions are usually noticed only
after the academic year has been lost. The institution already records application data, socio-economic
flags and first/second-semester performance. The question this project answers is:

> *Given what is known about a student at the end of the second semester, can we predict whether the
> student will graduate, remain enrolled, or drop out — accurately enough to support an early
> intervention decision?*

The work follows the standard ML development lifecycle, and each stage of this document corresponds to
one stage of that lifecycle:

| Stage | Activity | Artefact |
|---|---|---|
| A | Data collection & 36-attribute codebook | `data/raw/data.csv`, `reports/metrics/dataset_card.json` |
| B | Descriptive statistics (numeric + categorical) | `reports/metrics/descriptive_stats.json` |
| C | Exploration, visualisation & BI cohort analytics | `reports/figures/01–06`, `reports/bi_dashboard.html` |
| D | Cleaning, engineering, encoding, scaling & diagnostics | `src/preprocess.py`, `preprocessing_diagnostics.json` |
| E | Splitting & multi-configuration cross-validation | `src/train.py`, `data/processed/*.csv`, `cv_comparison.json` |
| F | Model implementation, math, tuning & justification | `artifacts/models/*.joblib`, `cv_results.json` |
| G | Evaluation, unseen-data test, error analysis & comparison | `reports/metrics/test_metrics.json`, `figures/07–12` |
| H | Deployment, scalability, reliability & fairness audit | `src/app.py`, `src/templates/index.html`, `fairness.json` |
| I | Presentation, poster, article, viva & submission checklist | `SLIDES.md`, `POSTER.md`, `ARTICLE.md`, `VIVA_GUIDE.md` |

---

## A. Data collection and dataset description

### A.1 Source and collection methodology

The dataset was obtained from the **UCI Machine Learning Repository** (ID 697), a public research
repository, and is distributed under a **CC BY 4.0** licence. It is *not* one of the classroom toy
datasets (iris, titanic, wine, breast-cancer, digits); it is a real administrative extract compiled by
Realinho et al. (2021) at the **Instituto Politécnico de Portalegre** (Portugal), covering undergraduate
students enrolled across 17 degree programmes between **2008/09 and 2018/19**. Academic registration
systems were merged with national macroeconomic indicators (unemployment rate, inflation rate, GDP growth)
matching each student's enrolment year, anonymised by stripping all identifiers, and labelled at the end
of the normal course duration.

- **Download:** `https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip`
- **Raw file:** `data/raw/data.csv` (semicolon-separated, 533 KB)
- **Rows:** 4,424 students — **Columns:** 37 (36 predictors + 1 target)
- **Missing cells:** 0 — **Exact duplicate rows:** 0

### A.2 Target variable

| Class | Students | Share | Meaning |
|---|---:|---:|---|
| Graduate | 2 209 | 49.9 % | completed the degree |
| Dropout | 1 421 | 32.1 % | withdrew / abandoned |
| Enrolled | 794 | 17.9 % | still registered at the end of the normal duration |

The target is **multi-class and imbalanced** (3.5 : 2.2 : 1). This single property drives many later
decisions: stratified splitting, macro-averaged F1 as the selection metric, class weights, and
per-class recall reporting in place of a single accuracy number.

### A.3 Attribute groups and properties

| Group | Count | Examples | Type / scale | Modelling treatment |
|---|---:|---|---|---|
| Academic performance | 12 | curricular units (credited, enrolled, evaluated, approved, grade, without evaluations) per semester | discrete counts + continuous 0–20 grades | numeric; engineered into ratios |
| Prior education | 3 | previous qualification, previous qualification grade, admission grade | nominal code + continuous 0–200 | nominal / numeric |
| Application & course | 4 | application mode, application order, course, daytime/evening attendance | nominal + ordinal + binary | one-hot / passthrough |
| Demographic & social | 6 | marital status, nationality, displaced, gender, age at enrolment, international | nominal / binary / continuous | one-hot / passthrough |
| Family background | 4 | mother's / father's qualification and occupation | nominal codes | one-hot (rare levels grouped) |
| Financial | 3 | debtor, tuition fees up to date, scholarship holder | binary | passthrough |
| Macro-economic | 3 | unemployment rate, inflation rate, GDP | continuous, year-level | numeric |

Key properties worth stating explicitly:

1. **Mixed data types.** 29 integer, 7 float and 1 string column. Many integers are *codes*
   (e.g. `Course = 9500`) and must not be treated as ordered magnitudes — hence explicit one-hot
   encoding rather than leaving them numeric.
2. **Different units.** Admission grades are on a 0–200 scale, semester grades on 0–20, counts are
   0–26, GDP is a percentage change around 0. Distance-based and gradient-based learners need
   standardisation; trees do not.
3. **Heavy-tailed count variables.** `credited` units and `without evaluations` have kurtosis of 19–90.
4. **Year-level features.** The three macro-economic columns are shared by all students of a cohort,
   so they carry no individual information beyond the enrolment year; they are kept (no leakage — they
   are known at prediction time) but are expected to be weak predictors.
5. **No identifiers.** The release contains no student ID, name or contact detail, which is what makes
   the dataset usable under GDPR-style data-minimisation rules (discussed in Part H).

#### Complete 36-Attribute Data Dictionary

| # | Attribute | Group / Type | Scale / Units / Codes | Missing |
|---:|---|---|---|---:|
| 1 | `Marital status` | Nominal (int64 → str) | Codes 1–6 (1=single, 2=married, etc.) | 0 |
| 2 | `Application mode` | Nominal (int64 → str) | 18 admission phase codes (1–57) | 0 |
| 3 | `Application order` | Numeric / Ordinal (int64) | 0 (first choice) to 9 | 0 |
| 4 | `Course` | Nominal (int64 → str) | 17 degree codes (33–9991) | 0 |
| 5 | `Daytime/evening attendance` | Binary (int8) | 1=daytime, 0=evening | 0 |
| 6 | `Previous qualification` | Nominal (int64 → str) | 17 prior schooling codes (1–43) | 0 |
| 7 | `Previous qualification (grade)` | Numeric (float64) | 0–200 scale (observed 95.0–190.0) | 0 |
| 8 | `Nacionality` | Nominal (int64 → str) | 21 nationality codes (1–109) | 0 |
| 9 | `Mother's qualification` | Nominal (int64 → str) | 29 education codes (1–44) | 0 |
| 10 | `Father's qualification` | Nominal (int64 → str) | 34 education codes (1–44) | 0 |
| 11 | `Mother's occupation` | Nominal (int64 → str) | 32 ISCO occupation codes (0–194) | 0 |
| 12 | `Father's occupation` | Nominal (int64 → str) | 46 ISCO occupation codes (0–195) | 0 |
| 13 | `Admission grade` | Numeric (float64) | 0–200 entry score (observed 95.0–190.0) | 0 |
| 14 | `Displaced` | Binary (int8) | 1=yes, 0=no | 0 |
| 15 | `Educational special needs` | Binary (int8) | 1=yes, 0=no | 0 |
| 16 | `Debtor` | Binary (int8) | 1=debtor, 0=no | 0 |
| 17 | `Tuition fees up to date` | Binary (int8) | 1=up to date, 0=in arrears | 0 |
| 18 | `Gender` | Binary (int8) | 1=male, 0=female | 0 |
| 19 | `Scholarship holder` | Binary (int8) | 1=yes, 0=no | 0 |
| 20 | `Age at enrollment` | Numeric (int64) | Years (observed 17–70) | 0 |
| 21 | `International` | Binary (int8) | 1=international, 0=domestic | 0 |
| 22 | `Curricular units 1st sem (credited)` | Numeric (int64) | Unit count (0–20) | 0 |
| 23 | `Curricular units 1st sem (enrolled)` | Numeric (int64) | Unit count (0–26) | 0 |
| 24 | `Curricular units 1st sem (evaluations)` | Numeric (int64) | Exam attempts (0–45) | 0 |
| 25 | `Curricular units 1st sem (approved)` | Numeric (int64) | Units passed (0–26) | 0 |
| 26 | `Curricular units 1st sem (grade)` | Numeric (float64) | Portuguese 0–20 scale (0.0–18.88) | 0 |
| 27 | `Curricular units 1st sem (without evaluations)` | Numeric (int64) | Unit count (0–12) | 0 |
| 28 | `Curricular units 2nd sem (credited)` | Numeric (int64) | Unit count (0–19) | 0 |
| 29 | `Curricular units 2nd sem (enrolled)` | Numeric (int64) | Unit count (0–23) | 0 |
| 30 | `Curricular units 2nd sem (evaluations)` | Numeric (int64) | Exam attempts (0–33) | 0 |
| 31 | `Curricular units 2nd sem (approved)` | Numeric (int64) | Units passed (0–20) | 0 |
| 32 | `Curricular units 2nd sem (grade)` | Numeric (float64) | Portuguese 0–20 scale (0.0–18.57) | 0 |
| 33 | `Curricular units 2nd sem (without evaluations)` | Numeric (int64) | Unit count (0–12) | 0 |
| 34 | `Unemployment rate` | Numeric (float64) | % (observed 7.6–16.2, cohort-level) | 0 |
| 35 | `Inflation rate` | Numeric (float64) | % (observed −0.8 to 3.7, cohort-level) | 0 |
| 36 | `GDP` | Numeric (float64) | Annual growth % (−4.06 to +3.51) | 0 |
| — | `Target` *(response)* | Categorical (str) | `Dropout`, `Enrolled`, `Graduate` | 0 |

---

## B. Descriptive statistics

Descriptive statistics are computed with `pandas`/`scipy` in `src/eda.py` and stored in
`reports/metrics/descriptive_stats.json`. Six statistical operations are reported: central tendency,
dispersion, the five-number summary, shape (skewness and kurtosis), the IQR outlier count, and
class-conditional inference tests (one-way ANOVA and χ²).

### B.1 Central tendency, dispersion and five-number summary (selected columns)

| Attribute | Mean | Std | Min | Q1 | Median | Q3 | Max | Skew | Kurtosis | IQR outliers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Admission grade | 126.98 | 14.48 | 95.0 | 117.9 | 126.1 | 134.8 | 190.0 | 0.53 | 0.66 | 86 |
| Previous qualification grade | 132.61 | 13.19 | 95.0 | 125.0 | 133.1 | 140.0 | 190.0 | 0.31 | 0.97 | 179 |
| Age at enrolment | 23.27 | 7.59 | 17 | 19 | 20 | 25 | 70 | 2.06 | 4.13 | 441 |
| Curricular units 1st sem (approved) | 4.71 | 3.09 | 0 | 3 | 5 | 6 | 26 | 0.77 | 3.10 | 180 |
| Curricular units 2nd sem (approved) | 4.44 | 3.02 | 0 | 2 | 5 | 6 | 20 | 0.31 | 0.85 | 44 |
| Curricular units 1st sem (grade) | 10.64 | 4.84 | 0 | 11.0 | 12.29 | 13.4 | 18.9 | **−1.57** | 0.91 | 726 |
| Curricular units 2nd sem (grade) | 10.23 | 5.21 | 0 | 10.75 | 12.2 | 13.33 | 18.6 | **−1.31** | 0.07 | 877 |
| Curricular units 1st sem (without evaluations) | 0.14 | 0.69 | 0 | 0 | 0 | 0 | 12 | **8.21** | 89.9 | 294 |
| Unemployment rate | 11.57 | 2.66 | 7.6 | 9.4 | 11.1 | 13.9 | 16.2 | 0.21 | −1.00 | 0 |
| GDP growth | 0.002 | 2.27 | −4.06 | −1.70 | 0.32 | 1.79 | 3.51 | −0.39 | −1.00 | 0 |

### B.2 Class-conditional means (the most informative table)

| Attribute | Dropout | Enrolled | Graduate |
|---|---:|---:|---:|
| Curricular units 2nd sem (approved) | **1.94** | 4.06 | **6.18** |
| Curricular units 2nd sem (grade) | **5.90** | 11.12 | **12.70** |
| Curricular units 1st sem (approved) | 2.55 | 4.32 | 6.23 |
| Curricular units 1st sem (grade) | 7.26 | 11.13 | 12.64 |
| Age at enrolment | **26.07** | 22.37 | 21.78 |
| Admission grade | 124.96 | 125.53 | 128.79 |
| Unemployment rate | 11.62 | 11.27 | 11.64 |

### B.3 Significance of each attribute w.r.t. the target

One-way ANOVA (numeric attributes) and χ² tests of independence (categorical attributes):

| Rank | Attribute | Test | Statistic | p-value | Effect size |
|---:|---|---|---:|---|---:|
| 1 | Curricular units 2nd sem (approved) | ANOVA | F = 1410.7 | < 1e-300 | — |
| 2 | Curricular units 2nd sem (grade) | ANOVA | F = 1134.1 | < 1e-300 | — |
| 3 | Curricular units 1st sem (approved) | ANOVA | F = 859.9 | 3.6e-316 | — |
| 4 | Curricular units 1st sem (grade) | ANOVA | F = 713.5 | 2.8e-269 | — |
| 5 | Age at enrolment | ANOVA | F = 154.7 | 1.1e-65 | — |
| 6 | Tuition fees up to date | χ² | χ² = 823.6, df 2 | 1.5e-179 | Cramér's V = **0.431** |
| 7 | Course | χ² | χ² = 558.3, df 32 | 2.3e-97 | V = 0.251 |
| 8 | Scholarship holder | χ² | χ² = 409.9, df 2 | 9.6e-90 | V = 0.304 |
| 9 | Debtor | χ² | χ² = 259.3, df 2 | 4.9e-57 | V = 0.242 |
| 10 | Gender | χ² | χ² = 233.3, df 2 | 2.2e-51 | V = 0.230 |
| … | Inflation rate | ANOVA | F = 1.74 | 0.175 (n.s.) | — |
| … | International | χ² | χ² = 1.28 | 0.527 (n.s.) | V = 0.017 |

### B.3b Categorical and binary frequency / mode summary

From `descriptive_stats.json["categorical_summary"]` (computed over all 17 categorical/binary predictors):

| Attribute | Kind | Unique Levels | Mode | Mode Count | Mode Share | Positive (`=1`) Share |
|---|---|---:|---:|---:|---:|---:|
| `Marital status` | nominal | 6 | 1 (Single) | 3,919 | 88.58% | — |
| `Application mode` | nominal | 18 | 1 (1st phase general) | 1,708 | 38.61% | — |
| `Course` | nominal | 17 | 9500 (Nursing) | 766 | 17.31% | — |
| `Previous qualification` | nominal | 17 | 1 (Secondary) | 3,717 | 84.02% | — |
| `Nacionality` | nominal | 21 | 1 (Portuguese) | 4,314 | 97.51% | — |
| `Daytime/evening attendance` | binary | 2 | 1 (Daytime) | 3,941 | 89.08% | 89.08% |
| `Displaced` | binary | 2 | 1 (Yes) | 2,426 | 54.84% | 54.84% |
| `Educational special needs` | binary | 2 | 0 (No) | 4,373 | 98.85% | 1.15% |
| `Debtor` | binary | 2 | 0 (No) | 3,921 | 88.63% | 11.37% |
| `Tuition fees up to date` | binary | 2 | 1 (Yes) | 3,896 | 88.07% | 88.07% |
| `Gender` | binary | 2 | 0 (Female) | 2,868 | 64.83% | 35.17% (male) |
| `Scholarship holder` | binary | 2 | 0 (No) | 3,325 | 75.16% | 24.84% |
| `International` | binary | 2 | 0 (No) | 4,314 | 97.51% | 2.49% |

### B.4 Inferences drawn from the statistical patterns

1. **Performance, not aptitude, separates the classes.** Prior-education variables barely differ
   between groups (admission grade 125.0 / 125.5 / 128.8 — a 3-point gap on a 200-point scale), while
   semester-2 approved units differ by a factor of **3.2** (1.94 vs 6.18). The model should therefore
   rely mainly on *what happened during the course*, not on entry qualifications.
2. **The grade distributions are left-skewed in the extreme** (skew −1.57 and −1.31 with 700–900 IQR
   outliers). This is not measurement noise: it is a **spike of exact zeros** — students who were
   evaluated in no unit and earned no grade. Zeros are informative and must *not* be removed as
   outliers; they encode dropout behaviour. This is the main reason the preprocessing step clips rather
   than deletes extremes.
3. **Age separates dropouts** (26.1 vs 21.8 years, F = 154.7). Older students are more likely to
   withdraw, probably because of employment/family conflicts — a factor the institution cannot change
   but can compensate for with flexible scheduling.
4. **Financial status is a strong categorical signal.** Students in tuition arrears show a 86 %
   dropout share versus 24 % for students up to date (Cramér's V = 0.43, the largest effect size of any
   categorical attribute); scholarship holders drop out at 12 % versus 38 %.
5. **Macro-economic variables are essentially uninformative** (inflation p = 0.175; GDP F = 4.8 vs
   1410 for approved units). They are kept for completeness but are expected to rank last in feature
   importance — a useful sanity check of the pipeline.
6. **The "Enrolled" class sits between the other two on every performance variable**, which predicts
   the central difficulty of this task: `Enrolled` will be the hardest class to separate, because it is
   not a behaviourally distinct group but a partial/transitional state.

---

## C. Data exploration and visualisation

Six visualisations are produced (the brief asks for three to five; six give better coverage of the
three data types present).

### C.1 Class balance — Figure 1 (`01_target_distribution.png`)
Bar and pie of the target. **Inference:** a 2.8 : 1 imbalance; a trivial "always predict Graduate"
classifier scores 49.9 % accuracy, so accuracy cannot be the headline metric.

### C.2 Distribution of key numeric attributes — Figure 2 (`02_numeric_distributions.png`)
Density-scaled histograms with KDE, one panel per attribute, split by outcome. **Inferences:**
(a) approved-unit distributions are almost disjoint between Dropout and Graduate, which is why the
problem is learnable at all; (b) grade distributions for Dropout pile up at 0; (c) `Admission grade` is
nearly identical across classes — a visual confirmation of the weak ANOVA effect; (d) `Age` is
right-skewed with a long tail of mature students.

### C.3 Correlation structure — Figure 3 (`03_correlation_heatmap.png`)
Pearson heat-map of the 13 attributes most correlated with the encoded target. **Inferences:**
(a) `2nd sem approved` (r = 0.62), `2nd sem grade` (0.57), `1st sem approved` (0.53) dominate;
(b) the two semesters' approved counts are correlated at 0.90 — strongly collinear, which inflates
variance for linear models and motivates the engineered *ratio* features;
(c) correlations with the target are modest even for the best feature (0.62), so no single feature is
sufficient — a multivariate model is required.

### C.4 Spread and outliers — Figure 4 (`04_boxplots_by_target.png`)
Box-plots of four attributes by outcome. **Inferences:** the medians of approved units drop
monotonically Graduate → Enrolled → Dropout; the Dropout box is compressed at 0–2 units with many
low outliers; `Admission grade` boxes overlap heavily, confirming weak discriminative power.

### C.5 Categorical / administrative patterns — Figure 5 (`05_categorical_patterns.png`)
100 %-stacked bars of outcome composition inside three financial subgroups. **Inferences:** tuition
arrears and debtor status are the strongest administrative risk markers; scholarship holding is
protective. These are *actionable* variables — the institution can intervene on them directly, unlike
age or family background.

### C.6 Academic trajectory — Figure 6 (`06_performance_scatter.png`)
Scatter of semester-1 vs semester-2 approved units (1 500 sampled points) plus KDE of the semester-2
approval ratio. **Inferences:** graduates cluster on the diagonal at high values; dropouts cluster on
both axes near zero; the partially-recovering students (low sem-1, higher sem-2) tend to be `Enrolled`.
This visible "trajectory" structure motivates the engineered `grade_change` and `approved_change`
features.

### C.7 Additional multi-dimensional BI analytics (`src/bi_analysis.py` & `reports/bi_dashboard.html`)
To go beyond static univariate/bivariate Python charts, `src/bi_analysis.py` computes multi-dimensional
OLAP cohort aggregations (`reports/bi/*.csv`, `reports/metrics/bi_insights.json`) and renders a
self-contained interactive slicer dashboard (`reports/bi_dashboard.html`) filterable by Degree Course,
Tuition Status, Scholarship, Attendance Mode, and Age Band. Key BI findings not visible in Figures 01–06:

1. **Course-level risk concentration:** Dropout varies more than 3× across major degree programmes —
   `Informatics Engineering` (`54.1%` dropout, only `8.2%` graduate, $n=170$), `Equiniculture` (`55.3%`,
   $n=141$), and `Management (evening)` (`50.7%`, $n=268$) suffer extreme attrition compared to `Nursing`
   (`15.4%` dropout, `71.5%` graduate, $n=766$) and `Social Service` (`18.3%`, $n=355$).
2. **Academic × Financial interaction funnel:** Even among strong Semester-1 performers (`6+ units`
   approved), falling into tuition arrears raises the dropout rate from **`8.3%`** ($n=1,913$) to
   **`55.6%`** ($n=81$). Conversely, students with `0` or `1–3` Sem-1 units and tuition arrears drop out
   at **`96.2%`–`97.5%`**.
3. **Age × Attendance × Scholarship interaction:** Among students aged `26–35` in daytime classes without
   a scholarship ($n=409$), dropout reaches **`65.3%`**, whereas `26–35` evening students *with* a
   scholarship ($n=26$) drop out at only **`11.5%`** — highlighting the protective effect of financial aid
   paired with evening scheduling for mature learners.

---

## D. Data preparation and preprocessing

Implemented in `src/preprocess.py`. Each operation below lists **what** was done and **why**.

| # | Operation | Reason | Effect |
|---|---|---|---|
| 1 | Column-name normalisation (strip a stray tab in `Daytime/evening attendance\t`) | the UCI export contains a tab inside one header, which breaks attribute selection | 1 renamed column |
| 2 | Exact duplicate removal | a duplicated student would be counted twice and could leak between train and test | 0 found (verified, not assumed) |
| 3 | Type correction: 9 nominal code columns → string; 8 binary flags → int8 | integer codes (e.g. `Course = 9500`) carry no order; keeping them numeric would let a model split on "course number > 9000", which is meaningless | 17 columns re-typed |
| 4 | Range clipping: semester grades → `[0, 20]`, entry grades → `[0, 200]`, counts → `≥ 0` | Portuguese semester grades live on 0–20 while `Admission grade` and `Previous qualification (grade)` live on 0–200; scale-aware clipping removes impossible entries while keeping legitimate zeros | 0 values changed (verified `Previous qualification (grade)` preserved across 95.0–190.0) |
| 5 | Outlier policy: **keep**, do not delete | the 726/877 IQR "outliers" in the grade columns are the exact-zero dropout cluster — deleting them would delete the signal (see B.4-2) | 0 rows removed |
| 6 | Missing-value imputation (median for numeric, mode for nominal & binary) inside the pipeline | robustness: 0 missing values exist here, but the deployed model must tolerate partial records across all feature types | fitted on train folds only |
| 7 | Feature engineering (10 new columns) | encodes the *trajectory* structure seen in Figure 6 and de-correlates the raw semester counts | 36 → 46 model inputs before encoding |
| 8 | One-hot encoding of nominal columns with `min_frequency = 20` | avoids implying order; folds rare levels (< 20 students) into one "infrequent" column, keeping dimensionality manageable | 9 nominal columns → 92 indicator columns; **129 model inputs** in total (29 numeric + 8 binary + 92 indicators) |
| 9 | Standardisation (`StandardScaler`) for LR, k-NN and SVM only | these learners use Euclidean distance / gradient magnitude, so the 0–200 entry grades would otherwise dominate the 0–20 semester grades | z-scores, mean 0 / sd 1 |
| 10 | Class weighting (`balanced` / `balanced_subsample`) for LR, SVM, RF | the 2.8 : 1 imbalance would otherwise bias predictions toward `Graduate`; weights re-balance the loss without discarding data | per-class weights ≈ 1.04 / 1.86 / 0.67 |
| 11 | All of the above wrapped in a scikit-learn `Pipeline` | imputation/encoding/scaling statistics must be learned **on training folds only**, otherwise the CV score is optimistically biased (preprocessing leakage) | one artefact handles raw → prediction |

**Dimensionality-reduction, feature-selection, and clustering diagnostics (Part D verification, training partition only):**

- **PCA dimensionality reduction (`preprocessing_diagnostics.json`):** Out of 129 encoded features, **29** principal components capture 90% of variance and **45** components capture 95%. Applying `PCA(0.95)` before Logistic Regression drops 5-fold CV macro-F1 from **0.7190** to **0.7023** while losing feature interpretability, so the full 129-column space is retained.
- **Feature selection check:** `SelectFromModel(RF, threshold="median")` reduces 5-fold CV macro-F1 from **0.7168** to **0.7016**, confirming that weaker demographic/course indicators still provide marginal lift in ensemble splits.
- **Unsupervised clustering check:** Fitting `KMeans(k=3)` on scaled training features produces Silhouette = **0.3363** and Adjusted Rand Index (ARI) vs true labels = **0.1787** — empirical evidence that unsupervised clustering cannot cleanly separate the transitional `Enrolled` band and supervised classification is required.

**Engineered features (why each exists):**

| Feature | Formula | Rationale |
|---|---|---|
| `total_enrolled` | sem1 + sem2 enrolled | workload taken |
| `total_approved` | sem1 + sem2 approved | absolute progress |
| `overall_approval_ratio` | approved / enrolled | scale-free success rate; removes the collinearity seen in Figure 3 |
| `sem1_approval_ratio`, `sem2_approval_ratio` | approved / enrolled per semester | separates "always struggling" from "deteriorating" |
| `avg_grade` | mean of the two semester grades | noise-reduced ability estimate |
| `grade_change` | sem2 − sem1 grade | improvement/decline trajectory |
| `approved_change` | sem2 − sem1 approved | recovery or deterioration in units passed |
| `evaluations_per_enrolled` | evaluations / enrolled | exam-taking behaviour; low values suggest disengagement |
| `has_zero_approved` | 1 if either semester approved 0 units | flags the exact-zero cluster explicitly |

Guard: every ratio is computed with a zero-denominator guard (`np.where`) and yields 0 instead of
`NaN`, so the model never receives an undefined value.

---

## E. Data splitting and cross-validation

### E.1 Split

```python
train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
```

- **80 / 20 stratified hold-out:** 3 539 training students, 885 test students.
- **Stratified** so that the 49.9 / 32.1 / 17.9 class mix is preserved exactly in both partitions
  (test set: 442 Graduate, 284 Dropout, 159 Enrolled). With a rare-ish `Enrolled` class, an
  unstratified split could easily shift the class share by 2–3 points and destabilise macro-F1.
- The test partition is written to `data/processed/test.csv` and is **not touched** during any
  preprocessing fit, model selection or tuning — it is opened exactly once, in Part G.
- The split is *stratified on the target only*, never on features, so no information leaks.

### E.2 Cross-validation

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` is applied to the **training partition
only** (2 831 students per fold, 708 validation each).

Why 5-fold stratified rather than 10-fold or a single validation split:

| Choice | Reason |
|---|---|
| k = 5 | bias–variance compromise: 10-fold would give each model only 90 % of an already small training set and would multiply tuning cost by 2; 5-fold keeps 80 % per fit and gives a low-variance estimate |
| stratified | every fold keeps the 49.9/32.1/17.9 mix, so per-fold macro-F1 is comparable |
| shuffled + seeded | rows are ordered by course in the source file; shuffling prevents a systematic course-level bias in any fold |

**Remarks on cross-validation (as required):**

1. CV gives a *distribution* of scores, not one number. The fold standard deviation is reported for
   every model (0.013–0.017 macro-F1 for the strongest learners) and used as an uncertainty band: a
   difference smaller than ~2 SD is not credible.
2. CV is used for **model selection and hyper-parameter tuning**, the hold-out set only for the final
   estimate. Tuning on the test set would make the reported accuracy meaningless.
3. Because the same 5 folds are reused for every model, the per-fold scores are **paired**, which
   allows a paired t-test between models (Part G.5) instead of an informal "model A looks better".

### E.3 Comparison across multiple cross-validation strategies

To verify that model performance is not an artefact of a single 5-fold split, `compare_cv_strategies()`
in `src/train.py` evaluates the tuned `Random Forest` and `Logistic Regression` pipelines on the
**training partition only** under three distinct CV protocols (`reports/metrics/cv_comparison.json`):

| Model | CV Configuration | Total Splits | Macro-F1 (mean ± σ) | Accuracy (mean ± σ) | ROC-AUC | Runtime |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | `StratifiedKFold(5)` | 5 | 0.7168 ± 0.0166 | 0.7703 ± 0.0125 | 0.9048 | 4.21 s |
| Random Forest | `StratifiedKFold(10)` | 10 | **0.7206** ± 0.0271 | 0.7717 ± 0.0212 | **0.9070** | 5.97 s |
| Random Forest | `RepeatedStratifiedKFold(5×3)` | 15 | 0.7192 ± 0.0174 | 0.7717 ± 0.0135 | 0.9047 | 9.00 s |
| Logistic Regression | `StratifiedKFold(5)` | 5 | 0.7179 ± 0.0176 | 0.7578 ± 0.0154 | 0.9049 | 0.32 s |
| Logistic Regression | `StratifiedKFold(10)` | 10 | 0.7168 ± 0.0215 | 0.7570 ± 0.0180 | 0.9057 | 0.59 s |
| Logistic Regression | `RepeatedStratifiedKFold(5×3)` | 15 | 0.7163 ± 0.0143 | 0.7569 ± 0.0129 | 0.9045 | 0.77 s |

**Interpretation:** Across 5-fold, 10-fold, and 5×3 repeated CV, mean macro-F1 varies by less than
`0.004` (`0.7168–0.7206` for RF, `0.7163–0.7179` for LR). As expected theoretically, 10-fold CV has
slightly smaller training-size bias (`0.7206`) but higher fold-to-fold variance (`±0.0271` vs `±0.0166`)
because validation folds are half as large (~354 vs ~708 rows). Repeated 5×3 CV lowers standard error
and confirms the estimate is stable.
---

## F. Algorithm implementation, training and tuning

### F.1 The allocated algorithm: Random Forest

The allocated model is a **Random Forest classifier** (`config.PRIMARY_MODEL = "random_forest"`;
changing that one constant switches the whole pipeline, the API and the report to another allocated
algorithm). It was chosen as the primary learner for four reasons:

1. **Mixed, partly non-linear feature space.** Semester approval counts interact multiplicatively with
   fee status and age; a forest captures such interactions without manual specification.
2. **No scaling requirement**, so the 0–200 entry grades and the 0–20 semester grades can coexist
   without distortion.
3. **Robustness to the outliers we deliberately kept** (the exact-zero cluster) — trees split on order,
   not distance.
4. **Native probability output plus permutation importance**, both of which the deployment layer needs
   (risk scores) and the institution needs (explainability).

### F.2 Mathematical formulation of implemented algorithms

1. **Random Forest (`RandomForestClassifier`):** An ensemble of $B$ CART decision trees fitted on bootstrap samples of size $n$ (`class_weight="balanced_subsample"`). At each internal node, only a random subset of $m = \text{max\_features}$ attributes is evaluated, choosing threshold $t$ minimizing weighted Gini impurity:
   $$G(S) = 1 - \sum_{k=1}^{K} p_k^2, \qquad \Delta G = G(S) - \frac{|S_L|}{|S|}G(S_L) - \frac{|S_R|}{|S|}G(S_R)$$
   Predicted probabilities average tree posteriors $\hat{P}(y=k \mid x) = \frac{1}{B}\sum_{b=1}^{B} \hat{P}_b(y=k \mid x)$. Reducing inter-tree correlation $\rho$ lowers ensemble variance from $\sigma^2$ to $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$.

2. **HistGradientBoosting (`HistGradientBoostingClassifier`):** Additive stagewise model $F_m(x) = F_{m-1}(x) + \nu\,h_m(x)$ over 255 histogram-binned feature thresholds, where each tree $h_m$ is fitted to negative gradients (pseudo-residuals) $-\frac{\partial \mathcal{L}(y_i, F_{m-1}(x_i))}{\partial F_{m-1}(x_i)}$ of multinomial log-loss with L2 leaf regularisation $\lambda\sum_j w_j^2$ and shrinkage $\nu$ (`learning_rate`).

3. **Multinomial Logistic Regression (`LogisticRegression`):** Models class probabilities via softmax:
   $$P(y=k \mid x) = \frac{\exp(w_k^T x + b_k)}{\sum_{j=1}^{K} \exp(w_j^T x + b_j)}$$
   fitted via L-BFGS by minimizing class-weighted cross-entropy plus L2 penalty $\frac{1}{2C}\sum_{k=1}^{K}\|w_k\|_2^2$.

4. **Support Vector Machine with RBF Kernel (`SVC`):** Solves the soft-margin dual problem using the Gaussian kernel $K(x, x') = \exp(-\gamma \|x - x'\|_2^2)$ (implicitly mapping inputs into an infinite-dimensional Hilbert space), trading margin width against slack penalties $C\sum_i \xi_i$, followed by 5-fold Platt sigmoid calibration $P(y=1 \mid f) = \frac{1}{1+\exp(Af+B)}$.

5. **k-Nearest Neighbours (`KNeighborsClassifier`):** Non-parametric instance-based rule predicting via majority (or inverse-distance) vote over the $k$ nearest training neighbours under Minkowski distance $d_p(x, x') = \left(\sum_{j=1}^{d} |x_j - x'_j|^p\right)^{1/p}$ ($p=1$ Manhattan, $p=2$ Euclidean).

6. **Majority Baseline (`DummyClassifier`):** Constant predictor outputting $\arg\max_k \hat{\pi}_k$ regardless of $x$, establishing the floor (`49.94%` accuracy / `0.2221` macro-F1).

### F.3 Training and tuning protocol

```
Pipeline(engineer → impute/encode/scale → classifier)
RandomizedSearchCV(n_iter = 25, cv = StratifiedKFold(5, shuffle, seed 42),
                   scoring = "f1_macro", refit = True, n_jobs = -1)
```

Randomised search rather than exhaustive grid search because the joint space has 3 × 5 × 4 × 3 = 180
combinations for the forest alone; 25 seeded draws cover the space at ~1/7 of the cost, and randomised
search is at least as good as grid search when only a few hyper-parameters actually matter (Bergstra & Bengio, 2012).

**Tuned values actually selected (all models):**

| Model | Selected hyper-parameters |
|---|---|
| Random Forest (primary) | `n_estimators=800`, `max_depth=16`, `min_samples_leaf=2`, `max_features='log2'` |
| Gradient Boosting (Hist) | `learning_rate=0.1`, `max_iter=200`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=0.0` |
| SVM (RBF) | `C=213.7`, `gamma=7.07e-4` |
| Logistic Regression | `C=0.0746` (L2, lbfgs) |
| k-NN | `k=5`, `weights=uniform`, `p=1` (Manhattan) |
| Dummy (baseline) | majority class |

### F.4 Why these settings make sense (justification, not just reporting)

- **`max_features = 'log2'` & `n_estimators = 800`** — sampling $\lfloor\log_2(129)\rfloor = 7$ features per split strongly decorrelates the 800 trees across the 129 correlated inputs, lowering ensemble variance while keeping per-tree runtime fast.
- **`max_depth = 16`, `min_samples_leaf = 2`** — the validation curve (Figure 14) shows training macro-F1 still rising toward 1.0 beyond depth 12 while CV macro-F1 plateaus in the 12–16 region; `min_samples_leaf=2` prevents single-student leaf memorisation.
- **`class_weight="balanced_subsample"`** — recomputes weights inside each bootstrap sample so the minority `Enrolled` class is not out-voted in individual trees.
- **Boosting's shallow trees (`max_leaf_nodes=15`, `min_samples_leaf=20`)** with early stopping (`validation_fraction=0.1`) prevent overfitting on 3,539 rows.
- **SVM with large `C` and small `gamma`** — an almost-linear, very smooth boundary: the classes are separated mainly by monotone performance variables, so a tight RBF kernel overfits.

### F.5 Cross-validated performance (training partition only)

| Model | CV accuracy | CV macro-F1 | CV balanced acc. | CV ROC-AUC (wtd) | Fit time |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7578 | **0.7179 ± 0.0176** | **0.7257** | 0.9049 | 16.0 s |
| SVM (RBF) | 0.7567 | 0.7171 ± **0.0100** | 0.7252 | 0.9069 | 99.5 s |
| **Random Forest** | 0.7703 | 0.7168 ± 0.0166 | 0.7133 | 0.9048 | 61.5 s |
| Gradient Boosting | **0.7818** | 0.7142 ± 0.0184 | 0.7060 | **0.9079** | 25.5 s |
| k-NN | 0.7409 | 0.6615 ± 0.0097 | 0.6538 | 0.8527 | 3.5 s |
| Dummy (majority) | 0.4993 | 0.2220 ± 0.0002 | 0.3333 | 0.5000 | 0.5 s |

![CV stability](reports/figures/13_cv_fold_stability.png)
![Validation curve](reports/figures/14_validation_curve.png)

**Reading of Figure 13:** the four strong learners overlap almost completely; their difference
(`0.7142–0.7179`) is smaller than their fold-to-fold spread, i.e. *statistically indistinguishable*.
k-NN is clearly separated and worse — a 129-dimensional space of correlated counts suffers from the
curse of dimensionality. On this dataset the choice among linear, kernel, bagged, and boosted models
matters far less than the features themselves.

---

## G. Evaluation on unseen data, comparative analysis and critical discussion

### G.1 Metric selection and why

| Metric | Why it is used here |
|---|---|
| **Accuracy** | reported for comparability, but misleading: 49.9 % is achievable by always predicting "Graduate" |
| **Macro-F1** | averages F1 over the three classes equally → the 17.9 % `Enrolled` class counts as much as `Graduate`; this is the selection metric |
| **Balanced accuracy** | mean per-class recall; shows whether minority classes are actually found |
| **ROC-AUC (one-vs-rest, weighted)** | threshold-free ranking quality; useful when the intervention threshold is a policy decision |
| **MCC / Cohen's κ** | single-number agreement measures that stay honest under imbalance (κ corrects for chance) |
| **Per-class precision / recall** | the operational view: how many true dropouts are caught, and how many false alarms are raised |
| **Confusion matrix** | exposes *which* classes are confused, not just how often |
| **Learning curve** | tells us whether more data or a better model is the binding constraint |
| **Paired t-test on CV folds** | tests whether a model difference is larger than fold noise |

### G.2 Hold-out results (885 students never seen during training or tuning)

| Model | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 | ROC-AUC | MCC | κ | Inference (ms/row) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (primary)** | **0.7638** | 0.7086 | **0.7102** | **0.7647** | **0.9082** | **0.6160** | **0.6148** | 0.186 |
| SVM (RBF) | 0.7424 | **0.7164** | 0.7049 | 0.7551 | 0.9044 | 0.6003 | 0.5939 | 0.170 |
| Logistic Regression | 0.7345 | 0.7085 | 0.6962 | 0.7469 | 0.9046 | 0.5880 | 0.5820 | **0.013** |
| Gradient Boosting | 0.7627 | 0.6893 | 0.6957 | 0.7560 | 0.9025 | 0.6081 | 0.6062 | 0.023 |
| k-NN | 0.7435 | 0.6515 | 0.6602 | 0.7270 | 0.8531 | 0.5720 | 0.5647 | 0.207 |
| Dummy (majority) | 0.4994 | 0.3333 | 0.2221 | 0.3327 | 0.5000 | 0.0000 | 0.0000 | 0.102 |

![Model comparison](reports/figures/07_model_comparison.png)

The primary model reaches **76.38 % accuracy** and **macro-F1 0.7102** on previously unseen students,
**+26.4 points of accuracy** and **+0.488 macro-F1** over the majority-class baseline — so the model is
learning real structure, not the class prior.

### G.3 Confusion matrix, per-class behaviour, and concrete error analysis

![Confusion matrix](reports/figures/08_confusion_matrix.png)

| Actual \ Predicted | Dropout | Enrolled | Graduate | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Dropout** (284) | **205** | 45 | 34 | 0.722 | 0.820 | 0.768 |
| **Enrolled** (159) | 33 | **84** | 42 | 0.528 | 0.488 | 0.508 |
| **Graduate** (442) | 12 | 43 | **387** | 0.876 | 0.836 | 0.855 |

**Error-case analysis (`test_metrics.json["error_analysis"]`):**

- Out of 885 unseen students, **209 (23.62%)** are misclassified. Crucially, the model's mean predicted
  probability on correct predictions is **0.7393** versus only **0.5491** on errors, showing that
  low-confidence predictions reliably flag uncertain borderline cases.
- **Dropout false negatives (`Dropout → Graduate`, $n=34$):** These missed dropouts averaged **5.41**
  approved units in Sem 2 (grade **11.52**), **5.56** approved units in Sem 1, and **91.2%** paid
  tuition—nearly indistinguishable from true graduates (`6.58` units, `98.7%` paid). These likely
  reflect external transfers or non-academic personal withdrawals that academic snapshots cannot foresee.
- **Dropout → Enrolled ($n=45$):** Averaged `3.69` Sem-2 approved units and `93.3%` paid tuition, sitting
  right inside the transitional `Enrolled` band (`3.83` units).
- **`Enrolled` weakness (F1 0.508):** `33` called `Dropout` (mean Sem-2 approved `1.70`) and `42` called
  `Graduate` (mean `5.67`). Because `Enrolled` is a right-censored transitional state, **any claim that
  this model predicts all three classes equally well would be false — it predicts two terminal states well
  and one transitional state modestly.**
- **Asymmetric safety:** False alarms on graduates (`Graduate → Dropout`, $n=12$) are far rarer than
  missed dropouts, and carry low mean confidence (`0.4584`).

### G.4 ROC and precision–recall analysis

![ROC curves](reports/figures/09_roc_curves.png)
![Precision-recall](reports/figures/10_precision_recall.png)

All four strong models reach ROC-AUC ≈ 0.90, i.e. a randomly chosen dropout is ranked above a randomly
chosen non-dropout 90 % of the time — ranking quality is high even though the hard 3-class assignment
is only ~0.71 macro-F1. This gap (AUC 0.90 vs F1 0.71) is caused by the two decision boundaries around
the `Enrolled` band, and it means the *probability output* is more useful than the *label*: a
counsellor can be shown "62 % dropout risk" instead of a brittle class name.

The precision–recall curves show the operating-point trade-off explicitly: at recall 0.70 the dropout
precision is still ≈ 0.83, but pushing recall to 0.90 drops precision to ≈ 0.60. A university that
cannot afford many false alarms should operate at the first point; one that cannot afford to miss
students should move along the curve and accept the extra workload.

### G.5 Which variables drive the predictions

![Permutation importance](reports/figures/11_permutation_importance.png)

| Rank | Feature | Drop in macro-F1 when shuffled |
|---:|---|---:|
| 1 | Curricular units 2nd sem (approved) | 0.2026 |
| 2 | Curricular units 1st sem (approved) | 0.0778 |
| 3 | Curricular units 2nd sem (enrolled) | 0.0192 |
| 4 | Tuition fees up to date | 0.0185 |
| 5 | Curricular units 2nd sem (grade) | 0.0161 |
| 6 | Curricular units 1st sem (enrolled) | 0.0102 |
| 7 | Curricular units 2nd sem (evaluations) | 0.0058 |
| 8 | Scholarship holder | 0.0049 |
| … | Age at enrollment, Marital status, Debtor | 0.0008–0.0035 |

This confirms the descriptive statistics (B.4) and the exploration (C.3): the model is driven by
**units actually passed**, then by **financial status**, then **age**, while the macro-economic
variables contribute almost nothing. Two consequences:

1. **Face validity** — the model learned the domain, not an artefact.
2. **Actionability** — the top drivers (approved units, fee status) are exactly the levers an
   institution controls (tutoring, payment plans), whereas the low-importance variables (family
   occupation, nationality) are the ones that would raise ethical concerns if they dominated.

### G.6 Does more data help? (learning curve)

![Learning curve](reports/figures/12_learning_curve.png)

Training and validation curves converge from ~2 200 samples onward, the validation curve is still
rising very slowly at 3 539 samples, and a gap of ≈ 0.10 macro-F1 persists. That pattern says:
**the model is mildly over-fitted and data-limited, not model-limited.** Collecting more cohorts would
help more than switching algorithms — again consistent with the statistical tie between the four strong
learners.

### G.7 Comparative analysis: is the difference real?

Paired t-tests over the same five CV folds (macro-F1):

| Comparison | Mean difference | t | p-value | Significant at 0.05? |
|---|---:|---:|---:|---|
| RF vs Logistic Regression | −0.0011 | −0.213 | 0.8419 | no |
| RF vs SVM (RBF) | −0.0003 | −0.066 | 0.9502 | no |
| RF vs Gradient Boosting | +0.0026 | +0.910 | 0.4145 | no |
| RF vs k-NN | **+0.0553** | 7.020 | **0.0022** | **yes** |

**Critical conclusion.** Random Forest, SVM, logistic regression and gradient boosting are
*statistically indistinguishable* on this dataset (all p > 0.41); only k-NN is significantly worse. The
choice among the top four must therefore be justified on secondary criteria, not on a 0.005-point F1
difference:

| Criterion | Winner | Comment |
|---|---|---|
| Test macro-F1 & ROC-AUC | **RF (0.7102 / 0.9082)** | highest on hold-out, though within noise of SVM |
| CV stability (std) | SVM (±0.0100) / RF (±0.0166) | both stable across 5-fold, 10-fold, and 5×3 repeated CV |
| Inference latency | **Logistic Regression (0.013 ms)** | ~14× faster than RF (`0.186 ms`) |
| Model size / memory | Logistic Regression vs RF | LR is sub-100 KB vs multi-MB RF ensemble |
| Interpretability | Logistic Regression (coefficients) / RF (importances) | RF importances were validated with permutation importance |
| Non-linearity / interactions | RF, GB | LR needed the engineered ratios to compete |
| Probability calibration | GB / LR | tree ensembles are over-confident; RF probabilities would need isotonic calibration in production |

**Random Forest was retained** because it has the best hold-out macro-F1 and MCC, the lowest fold
variance, needs no scaling, and exposes permutation importance that agreed with the statistical
analysis. The honest caveat is that this is a *tie-break*, not a demonstrated superiority — and the
deployment plan in Part H therefore keeps the logistic model available as a fast, auditable fallback
from the same artefact directory.

### G.8 Strengths and limitations of each approach

| Model | Strengths | Limitations observed here |
|---|---|---|
| **Random Forest** | captures non-linearity and interactions; robust to outliers and unscaled data; best hold-out macro-F1 (0.7102) & ROC-AUC (0.9082); built-in importance | 56.0 MB artefact (`800` trees); over-confident probabilities; axis-aligned splits need many trees for smooth effects |
| **Gradient Boosting** | strong raw accuracy (0.7627), fast inference (0.023 ms/row), compact (0.42 MB), handles mixed data natively | sequential training, lower balanced accuracy (0.6893) without class weights, harder to explain |
| **SVM (RBF)** | best balanced accuracy (0.7164); strong in high dimensions; smooth boundaries | $O(n^2)$–$O(n^3)$ training (99.5 s); no native feature importance; needs scaling and Platt calibration |
| **Logistic Regression** | fastest (0.013 ms/row), smallest (0.02 MB), fully interpretable coefficients, competitive thanks to engineered ratios | assumes additive log-odds effects; needs scaling; misses interactions unless engineered by hand |
| **k-NN** | no training cost, trivially explainable ("similar students") | clearly worst (macro-F1 0.6602); curse of dimensionality in 129 features; slow inference (0.207 ms/row) |
| **Dummy** | establishes the floor (0.4994 accuracy) and proves the other models add value | none (by design) |

### G.9 Threats to validity

1. **Single split.** The hold-out estimate has its own sampling error; with 885 students the 95 %
   confidence interval on 76.4 % accuracy is roughly ±2.8 points. Differences below that are not
   meaningful — hence the paired tests and the CV table rather than a single number.
2. **Temporal leakage of a benign kind.** The data span one institution over ten years and the split is
   random, not temporal. A truly prospective test (train 2008–2015, test 2016–2019) would be harder and
   more realistic; it is the recommended next experiment.
3. **Label definition.** `Dropout` means "did not re-enrol", not "failed"; some of those students
   transferred to another programme. A model cannot distinguish transfer from withdrawal.
4. **No causal claim.** Feature importance is associational. Raising a student's approved units does
   not *cause* graduation; intervening on fee arrears probably helps, but only a trial would show it.

---

## H. Deployment: scalability, reliability and ethics

### H.1 What was deployed

`src/app.py` is a FastAPI service that loads the exported pipeline
(`artifacts/models/random_forest.joblib`, 56.0 MB) and exposes:

| Endpoint | Purpose |
|---|---|
| `POST /predict` | validates a student profile, returns class probabilities, a risk tier, a suggested action, model version and latency |
| `GET /` | server-rendered form (demo UI in `src/templates/index.html`) |
| `GET /health` | liveness/readiness probe (`status`, `model`) |
| `GET /metrics` | the hold-out accuracy and macro-F1 actually measured in Part G |

Design decisions and the reasoning behind them:

1. **One artefact, no training code at serving time.** Feature engineering is inside the pipeline
   (`FunctionTransformer(engineer)`), so the exact transformation used in training is the one used at
   inference — the most common source of silent production skew is eliminated by construction.
2. **Schema & domain validation instead of defensive guessing.** Pydantic enforces numeric bounds
   (grade 0–200, semester grade 0–20, age 16–90, flags as `0|1`) plus domain invariants
   (`approved <= enrolled` per semester, valid integer `Course` code normalised to string) and returns
   HTTP 422 on violation, so invalid input can never produce a confident wrong answer.
3. **Graceful partial input with exact dtype matching.** Missing fields are filled from training-set
   medians (numeric) and string modes (nominal/binary), and all nominal codes are coerced to `str` so
   they match the `OneHotEncoder` vocabulary learned in training.
4. **Human-in-the-loop by design.** Every response carries a `disclaimer` and a non-punitive
   `recommended_action`; the model never triggers an automatic sanction.
5. **Privacy by data minimisation.** The API accepts **no name, ID, e-mail or address**, and logs only
   prediction, confidence and latency — never the payload (GDPR Art. 5).

### H.2 Measured operational characteristics

| Property | Measured value | Implication |
|---|---|---|
| Batch throughput | **0.186 ms/row** (RF, incl. preprocessing, 885 rows) | ≈ 5,370 rows/second on one CPU core; a whole cohort re-scores in well under a second |
| Single HTTP request (warm) | **~205 ms** model inference (`~447 ms` round-trip measured locally on `/predict`) | dominated by 800-tree single-row DataFrame traversal & HTTP overhead; `LogisticRegression` serves at 0.013 ms/row |
| Artefact size | 56.0 MB (RF) / 1.9 MB (SVM) / 0.42 MB (GB) / 0.02 MB (LR) | fits comfortably in a lightweight Python container |
| Automated API & pipeline verification | `pytest` (`4/4` tests passed) + live `uvicorn` probe (`/health`, `/metrics`, `/predict` 200, invalid 422, `/` 200) | reproducible deployment readiness verified end-to-end |

**Scalability plan (in order of cost):**

1. **Batch/nightly scoring** of the whole cohort into a warehouse table — no per-request model call,
   no scaling problem at all, and the pattern most institutions actually need.
2. **Stateless replicas** behind a load balancer: the service holds no session state, so horizontal
   scaling is trivial; the 30 MB artefact loads once per process.
3. **Caching** of repeated profiles (hash of the feature vector) if the UI is used interactively.
4. **Only if latency ever mattered**: export the forest to a vectorised scorer (e.g. ONNX). The
   measured 0.215 ms already makes this unnecessary.

**Reliability plan:**

- `/health` for the orchestrator; a failed readiness check stops traffic to a broken replica.
- **Fail-safe fallback:** if the artefact cannot be loaded, `/predict` returns 503 and the UI shows
  "model unavailable" — it never silently falls back to a rule of thumb nobody validated.
- Input validation plus an explicit version string in every response, so a prediction is traceable to
  a model version.
- **Monitoring:** request count/latency/error rate (operational) and prediction-distribution drift plus
  feature drift (statistical). A year-over-year shift in the share of students flagged `Dropout` is the
  earliest warning that the model is stale; retraining is triggered by drift, not by the calendar.
- **Retraining cadence:** annually (new cohort) with the same pipeline and a fresh split, plus a shadow
  period in which the new model scores without acting.

### H.3 Fairness audit (ethical considerations)

The model was scored separately for each subgroup of the hold-out set (`src/fairness.py`, results in
`reports/metrics/fairness.json`):

| Attribute | Accuracy gap | Dropout-recall gap | Flag-rate gap |
|---|---:|---:|---:|
| Gender (male / female) | 0.052 | **0.034** | 0.185 |
| Scholarship holder | 0.093 | 0.179 | 0.232 |
| Debtor | 0.027 | 0.129 | 0.243 |
| Tuition fees up to date | 0.110 | **0.312** | 0.632 |
| Age band | 0.132 | **0.292** | 0.337 |

Reading of these numbers:

- **Gender is nearly balanced** (dropout-recall gap `0.034`: `0.710` male vs `0.676` female): the model
  does not systematically miss female or male dropouts. The larger flag-rate gap (`18.5` points) reflects
  different base rates (`46.0%` vs `24.4%` actual dropout), not discrimination.
- **The financial and age gaps are large, and they largely track real differences in base rates**:
  students in fee arrears drop out at `85.3%` and the model identifies `90.3%` of them. The *operational*
  risk is different — a model that is excellent for one group and mediocre for another (recall `0.592`
  for students whose fees are up to date) will allocate counselling resources unevenly when capacity is
  limited.
- **Mitigation adopted:** report per-group recall alongside the aggregate, never rank students across
  groups, and keep the intervention voluntary. Before real deployment the threshold would be tuned
  **per group** (equal-opportunity post-processing) if the institution decides equal recall matters
  more than equal precision.

Other ethical positions taken explicitly:

1. **No automated adverse decisions.** The output is advisory; a human counsellor reviews each high-risk
   case (GDPR Art. 22: a decision with legal or significant effect may not rest solely on automated
   processing).
2. **Transparency to students.** A deployed system should tell students that predictions exist, what
   data they use, and how to correct wrong data.
3. **Proxy-variable caution.** `Gender`, `Nacionality`, parents' qualification/occupation and the
   macro-economic indicators are measured for auditing, not for targeting. If a variable had to be
   dropped, the ablation is one line (`DROP_COLUMNS` in `config.py`) plus a retrain; the permutation
   importance shows removing family background costs almost nothing.
4. **Self-fulfilling prophecy.** Labelling a student "high risk" can lower expectations and become
   causal. Hence the UI wording ("support offer", not "at risk of failing") and the rule that the
   prediction is never shown to a student as a verdict.
5. **Data protection.** No identifiers, no payload storage, authenticated staff access only, retention
   limited to the academic year.

### H.4 Deployment phases actually recommended

| Phase | Duration | What runs | Success criterion |
|---|---|---|---|
| 0 – offline | done in this project | batch scoring of historical cohorts | macro-F1 ≥ 0.70 on unseen students (achieved **0.7102**) |
| 1 – shadow | 1 semester | model scores silently alongside existing tutoring triage | agreement with counsellor judgement; drift monitored |
| 2 – assistive | 1 year | risk list shown to counsellors, no automated action | retained students per additional counsellor hour |
| 3 – scaled | ongoing | nightly cohort scoring, annual retrain, published fairness report | recall stable across groups; drift alarms acted on |

---

## I. Overall conclusions and submission deliverables

1. **The problem is learnable, and the signal is behavioural.** Semester approved units dominate every
   other attribute; entry grades and macro-economic variables are nearly irrelevant.
2. **A tuned Random Forest reaches 76.38 % accuracy and 0.7102 macro-F1 on 885 unseen students**, a
   +26.4-point accuracy and +0.488 macro-F1 improvement over the majority baseline.
3. **The interesting result is the tie.** Four very different algorithms (linear, kernel, bagged,
   boosted) land within 0.004 macro-F1 on CV and paired t-tests cannot separate them. Model
   choice was therefore made on stability, interpretability and operational cost — not on a marginal
   score.
4. **The model is good at the two extreme classes and weak at the middle one.** `Enrolled` F1 is 0.508
   because it is a transitional state; no amount of tuning fixes a label that is not behaviourally
   distinct. Recognising this is more valuable than reporting a flattering average.
5. **Deployment is a data-protection exercise as much as an engineering one.** The service accepts no
   identifiers, is advisory, and exposes its own measured error rates — because an early-warning system
   that is wrong, opaque or punitive does more harm than no system at all.

### Supporting Submission Deliverables
- **Presentation Slides:** [`SLIDES.md`](SLIDES.md) and `Student_Dropout_Presentation.pptx` (12 slides)
- **Poster:** [`POSTER.md`](POSTER.md)
- **Technical Article:** [`ARTICLE.md`](ARTICLE.md)
- **Interactive BI Dashboard:** [`reports/bi_dashboard.html`](reports/bi_dashboard.html)
- **Viva Preparation Guide:** [`VIVA_GUIDE.md`](VIVA_GUIDE.md)
- **Verification & Deployment Screenshots (`reports/screenshots/`):**

![Running FastAPI Web UI and Prediction Result](reports/screenshots/01_running_app_predict.png)
![Training and Hold-Out Evaluation Terminal Output](reports/screenshots/02_terminal_train_eval.png)
![Live /health and /metrics Endpoints](reports/screenshots/03_health_metrics_terminal.png)
![Executed Walkthrough Notebook](reports/screenshots/04_walkthrough_notebook.png)
![Interactive BI Cohort Dashboard](reports/screenshots/05_bi_dashboard.png)
![FastAPI Swagger OpenAPI Docs](reports/screenshots/06_swagger_docs.png)

---

## References

1. Realinho, V., Vieira Martins, L., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout
   and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
4. Friedman, J. (2001). Greedy Function Approximation: A Gradient Boosting Machine.
   *Annals of Statistics*, 29(5), 1189–1232.
5. Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. *JMLR*, 13, 281–305.
6. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot
   When Evaluating Binary Classifiers on Imbalanced Datasets. *PLoS ONE*, 10(3), e0118432.
7. Hardt, M., Price, E., & Srebro, N. (2016). Equality of Opportunity in Supervised Learning. *NeurIPS*.
8. European Parliament (2016). *GDPR*, Regulation (EU) 2016/679, Art. 5 and Art. 22.

---

## Appendix — reproducibility, tests & source code index

```bash
pip install -r requirements.txt
python -m run_all                                   # A -> H (data, EDA, BI, train, evaluate, fairness)
pytest -v                                           # automated pipeline + API validation tests
uvicorn src.app:app --host 0.0.0.0 --port 8000      # H (web UI at / and API docs at /docs)
jupyter nbconvert --execute --inplace notebooks/walkthrough.ipynb
```

| Artefact | Content |
|---|---|
| `reports/metrics/dataset_card.json` | shape, dtypes, per-attribute ranges, target balance |
| `reports/metrics/descriptive_stats.json` | five-number summary, skew, kurtosis, IQR outliers, categorical modes, ANOVA, chi-square |
| `reports/metrics/bi_insights.json`, `reports/bi_dashboard.html` | multi-dimensional BI cohort tables & interactive slicer dashboard |
| `reports/metrics/preprocessing_diagnostics.json` | PCA variance, `SelectFromModel` ablation, K-Means silhouette & ARI |
| `reports/metrics/cv_results.json`, `cv_comparison.json` | tuned parameters, 5-fold / 10-fold / 5×3 repeated CV comparisons |
| `reports/metrics/comparison_table.csv`, `test_metrics.json` | hold-out metrics, confusion matrix, error analysis, permutation importance, paired t-tests |
| `reports/metrics/fairness.json` | subgroup accuracy / recall / flag rates and gaps |
| `artifacts/models/*.joblib` | six exportable pipelines |
| `src/config.py`, `src/data_loader.py`, `src/eda.py`, `src/bi_analysis.py`, `src/preprocess.py`, `src/train.py`, `src/evaluate.py`, `src/fairness.py`, `src/app.py` | complete, commented Python source code |
