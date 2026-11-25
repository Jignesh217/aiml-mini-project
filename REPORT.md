# Predicting Student Dropout and Academic Success
### A complete machine-learning workflow: data → statistics → preprocessing → cross-validation → tuning → evaluation → deployment

**Dataset:** UCI ML Repository #697 — *Predict Students' Dropout and Academic Success* (Realinho, Martins, Machado & Baptista, 2021)
**Task:** 3-class supervised classification (`Dropout` / `Enrolled` / `Graduate`)
**Primary algorithm:** Random Forest (allocated model); five alternative learners used for the comparative analysis
**Reproducibility:** one seed (`RANDOM_STATE = 42`) controls the split, the CV shuffling and every estimator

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
| A | Data collection & attribute description | `data/raw/data.csv`, `reports/metrics/dataset_card.json` |
| B | Descriptive statistics | `reports/metrics/descriptive_stats.json` |
| C | Exploration & visualisation | `reports/figures/01–06` |
| D | Cleaning, engineering, encoding, scaling | `src/preprocess.py` |
| E | Splitting & cross-validation | `src/train.py`, `data/processed/*.csv` |
| F | Model implementation, tuning, justification | `artifacts/models/*.joblib`, `cv_results.json` |
| G | Evaluation, unseen-data test, comparison | `reports/metrics/test_metrics.json`, `figures/07–12` |
| H | Deployment, scalability, reliability, ethics | `src/app.py`, `src/templates/index.html` |

---

## A. Data collection and dataset description

### A.1 Source

The dataset was obtained from the **UCI Machine Learning Repository** (ID 697), a public research
repository, and is distributed under a **CC BY 4.0** licence. It is *not* one of the toy datasets used
in class (iris, titanic, wine, breast-cancer, digits); it is a real administrative extract from a
Portuguese polytechnic institute covering students enrolled between 2008/09 and 2018/19.

- **Download:** `https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip`
- **Raw file:** `data.csv` (semicolon-separated, 533 KB)
- **Rows:** 4 424 students — **Columns:** 37 (36 predictors + 1 target)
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

---

## D. Data preparation and preprocessing

Implemented in `src/preprocess.py`. Each operation below lists **what** was done and **why**.

| # | Operation | Reason | Effect |
|---|---|---|---|
| 1 | Column-name normalisation (strip a stray tab in `Daytime/evening attendance\t`) | the UCI export contains a tab inside one header, which breaks attribute selection | 1 renamed column |
| 2 | Exact duplicate removal | a duplicated student would be counted twice and could leak between train and test | 0 found (verified, not assumed) |
| 3 | Type correction: 9 nominal code columns → string; 8 binary flags → int8 | integer codes (e.g. `Course = 9500`) carry no order; keeping them numeric would let a model split on "course number > 9000", which is meaningless | 17 columns re-typed |
| 4 | Range clipping (grades → [0, 20], counts → ≥ 0) | grades are defined on 0–20 and counts cannot be negative; clipping removes impossible values while keeping legitimate extreme zeros | 0 values changed (data already valid) — the rule is defensive |
| 5 | Outlier policy: **keep**, do not delete | the 726/877 IQR "outliers" in the grade columns are the exact-zero dropout cluster — deleting them would delete the signal (see B.4-2) | 0 rows removed |
| 6 | Missing-value imputation (median for numeric, mode for nominal) inside the pipeline | robustness: 0 missing values exist here, but the deployed model must tolerate partial records | fitted on train folds only |
| 7 | Feature engineering (10 new columns) | encodes the *trajectory* structure seen in Figure 6 and de-correlates the raw semester counts | 36 → 46 model inputs before encoding |
| 8 | One-hot encoding of nominal columns with `min_frequency = 20` | avoids implying order; folds rare levels (< 20 students) into one "infrequent" column, keeping dimensionality manageable | 9 nominal columns → 92 indicator columns; **129 model inputs** in total (29 numeric + 8 binary + 92 indicators) |
| 9 | Standardisation (`StandardScaler`) for LR, k-NN and SVM only | these learners use Euclidean distance / gradient magnitude, so the 0–200 admission grade would otherwise dominate the 0–20 semester grades | z-scores, mean 0 / sd 1 |
| 10 | Class weighting (`balanced` / `balanced_subsample`) for LR, SVM, RF | the 2.8 : 1 imbalance would otherwise bias predictions toward `Graduate`; weights re-balance the loss without discarding data | per-class weights ≈ 1.04 / 1.86 / 0.67 |
| 11 | All of the above wrapped in a scikit-learn `Pipeline` | imputation/encoding/scaling statistics must be learned **on training folds only**, otherwise the CV score is optimistically biased (preprocessing leakage) | one artefact handles raw → prediction |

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
4. Limitation: CV on a single random partition still has variance from the split itself. A repeated
   (5×5) CV or nested CV would reduce it further, at 5× the compute; the learning curve in Part G
   shows the estimate is stable enough here.
---

## F. Algorithm implementation, training and tuning

### F.1 The allocated algorithm: Random Forest

The allocated model is a **Random Forest classifier** (`config.PRIMARY_MODEL = "random_forest"`;
changing that one constant switches the whole pipeline, the API and the report to another allocated
algorithm). It was chosen as the primary learner for four reasons:

1. **Mixed, partly non-linear feature space.** Semester approval counts interact multiplicatively with
   fee status and age; a forest captures such interactions without manual specification.
2. **No scaling requirement**, so the 0–200 admission grade and the 0–20 semester grades can coexist
   without distortion.
3. **Robustness to the outliers we deliberately kept** (the exact-zero cluster) — trees split on order,
   not distance.
4. **Native probability output plus permutation importance**, both of which the deployment layer needs
   (risk scores) and the institution needs (explainability).

### F.2 Training and tuning protocol

```
Pipeline(engineer → impute/encode/scale → classifier)
RandomizedSearchCV(n_iter = 25, cv = StratifiedKFold(5, shuffle, seed 42),
                   scoring = "f1_macro", refit = True, n_jobs = -1)
```

Randomised search rather than exhaustive grid search because the joint space has 3 × 5 × 4 × 3 = 180
combinations for the forest alone; 25 seeded draws cover the space at ~1/7 of the cost, and randomised
search is at least as good as grid search when only a few hyper-parameters actually matter.

**Tuned values actually selected (all models):**

| Model | Selected hyper-parameters |
|---|---|
| Random Forest (primary) | `n_estimators=500`, `max_depth=12`, `min_samples_leaf=1`, `max_features=0.3` |
| Gradient Boosting (Hist) | `learning_rate=0.05`, `max_iter=200`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=0.1` |
| SVM (RBF) | `C=213.7`, `gamma=7.07e-4` |
| Logistic Regression | `C=0.0746` (L2, lbfgs) |
| k-NN | `k=5`, `weights=uniform`, `p=1` (Manhattan) |
| Dummy (baseline) | majority class |

### F.3 Why these settings make sense (justification, not just reporting)

- **`max_features = 0.3`** — with 129 correlated inputs, sampling ~39 features per split decorrelates
  the trees. This is what turns a bag of trees into an ensemble: fold-to-fold standard deviation drops
  to **±0.0099**, the smallest of all models (Figure 13).
- **`max_depth = 12`** — the validation curve (Figure 14) shows training macro-F1 still rising beyond
  depth 16 while CV macro-F1 plateaus at 12–16 and declines after; the search selected the plateau.
- **`class_weight="balanced_subsample"`** — recomputes weights inside each bootstrap sample so the
  minority `Enrolled` class is not out-voted in individual trees; the plain `balanced` option
  over-corrected in preliminary runs.
- **Boosting's shallow trees (`max_leaf_nodes=15`, `min_samples_leaf=20`)** with a low learning rate
  and L2 penalty — the classical bias–variance trade-off for gradient boosting: many weak, heavily
  regularised learners rather than few deep ones.
- **SVM with large `C` and small `gamma`** — an almost-linear, very smooth boundary: the classes are
  separated mainly by a few monotone performance variables, so a flexible kernel over-fits.

### F.4 Cross-validated performance (training partition only)

| Model | CV accuracy | CV macro-F1 | CV balanced acc. | CV ROC-AUC (wtd) | Fit time |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7604 | **0.7203 ± 0.0168** | 0.7112 | 0.9055 | 44 s |
| SVM (RBF) | 0.7578 | 0.7183 ± 0.0128 | 0.7263 | 0.9080 | 172 s |
| **Random Forest** | 0.7714 | 0.7173 ± **0.0099** | 0.7123 | 0.9033 | 375 s |
| Gradient Boosting | 0.7827 | 0.7143 ± 0.0144 | 0.7129 | 0.9080 | 131 s |
| k-NN | 0.7372 | 0.6578 ± 0.0172 | 0.6441 | 0.8533 | 16 s |
| Dummy (majority) | 0.4993 | 0.2220 ± 0.0002 | 0.3333 | 0.5000 | 1 s |

![CV stability](reports/figures/13_cv_fold_stability.png)
![Validation curve](reports/figures/14_validation_curve.png)

**Reading of Figure 13:** the four strong learners overlap almost completely; their difference
(0.7143–0.7203) is smaller than their fold-to-fold spread, i.e. *statistically indistinguishable*.
k-NN is clearly separated and worse — a 129-dimensional space of correlated counts is a bad
environment for a distance metric (curse of dimensionality). This is the first important critical
finding: on this dataset the choice among linear, kernel, bagged and boosted models matters far less
than the features themselves.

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
| **Random Forest (primary)** | 0.7616 | 0.7080 | **0.7095** | 0.7633 | 0.9045 | **0.6131** | **0.6115** | 0.215 |
| Gradient Boosting | **0.7627** | 0.6893 | 0.6953 | 0.7564 | 0.9031 | 0.6084 | 0.6066 | **0.085** |
| SVM (RBF) | 0.7424 | **0.7173** | 0.7050 | 0.7558 | 0.9038 | 0.6017 | 0.5947 | 0.177 |
| Logistic Regression | 0.7322 | 0.7057 | 0.6939 | 0.7448 | **0.9045** | 0.5843 | 0.5783 | 0.032 |
| k-NN | 0.7311 | 0.6370 | 0.6433 | 0.7143 | 0.8530 | 0.5509 | 0.5443 | 0.666 |
| Dummy (majority) | 0.4994 | 0.3333 | 0.2221 | 0.3327 | 0.5000 | 0.0000 | 0.0000 | 0.116 |

![Model comparison](reports/figures/07_model_comparison.png)

The primary model reaches **76.16 % accuracy** and **macro-F1 0.7095** on previously unseen students,
**+26.2 points of accuracy** and **+0.49 macro-F1** over the majority-class baseline — so the model is
learning real structure, not the class prior.

### G.3 Confusion matrix and per-class behaviour

![Confusion matrix](reports/figures/08_confusion_matrix.png)

| Actual \ Predicted | Dropout | Enrolled | Graduate | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Dropout** (284) | **204** | 46 | 34 | 0.718 | 0.836 | 0.773 |
| **Enrolled** (159) | 29 | **85** | 45 | 0.535 | 0.480 | 0.506 |
| **Graduate** (442) | 11 | 46 | **385** | 0.871 | 0.830 | 0.850 |

**Interpretation.**

- `Graduate` is almost solved (87.1 % recall, 83.0 % precision): the model rarely wastes a "safe"
  prediction.
- `Dropout` — the operationally most valuable class — is detected with **71.8 % recall** at **83.6 %
  precision**. 80 of 284 future dropouts are still missed, which is the honest headline number for an
  early-warning system.
- `Enrolled` is by far the weakest (F1 0.506). 46 of 159 are called `Graduate` and 29 `Dropout`. This
  is exactly the difficulty predicted in Part B: `Enrolled` is not a distinct behaviour but a
  transitional state whose features sit between the other two classes. **Any claim that this model
  "predicts three classes well" would be false — it predicts two classes well and one poorly.**
- Errors are asymmetric in a useful way: false alarms on graduates (11) are far rarer than missed
  dropouts, which is the safer direction for an intervention system (a false alarm costs a
  conversation; a missed dropout costs a student).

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
| 1 | Curricular units 2nd sem (approved) | 0.242 |
| 2 | Curricular units 1st sem (approved) | 0.081 |
| 3 | Curricular units 2nd sem (enrolled) | 0.042 |
| 4 | Tuition fees up to date | 0.030 |
| 5 | Curricular units 1st sem (enrolled) | 0.018 |
| 6 | Age at enrollment | 0.012 |
| 7 | Father's occupation | 0.006 |
| 8 | Curricular units 2nd sem (evaluations) | 0.005 |
| … | Unemployment rate, GDP, inflation | ≤ 0.003 |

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
| RF vs Logistic Regression | −0.003 | −0.40 | 0.713 | no |
| RF vs SVM (RBF) | −0.001 | −0.24 | 0.821 | no |
| RF vs Gradient Boosting | +0.003 | 0.64 | 0.557 | no |
| RF vs k-NN | **+0.060** | 8.31 | **0.001** | **yes** |

**Critical conclusion.** Random Forest, SVM, logistic regression and gradient boosting are
*statistically indistinguishable* on this dataset (all p > 0.55); only k-NN is significantly worse. The
choice among the top four must therefore be justified on secondary criteria, not on a 0.3-point F1
difference:

| Criterion | Winner | Comment |
|---|---|---|
| Test macro-F1 | RF (0.7095) | best, but within noise of SVM |
| CV stability (std) | **RF (±0.0099)** | least sensitive to which students land in which fold |
| Inference latency | Logistic Regression (0.032 ms) | 7× faster than RF |
| Model size / memory | Logistic Regression (0.02 MB) vs RF (29.5 MB) | matters for edge or embedded deployment |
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
| **Random Forest** | captures non-linearity and interactions; robust to outliers and unscaled data; low variance; built-in importance | 29.5 MB artefact; over-confident probabilities; axis-aligned splits need many trees for smooth effects; slowest to tune |
| **Gradient Boosting** | best raw accuracy (0.7627), fastest of the strong models (0.085 ms/row), handles mixed data natively | sequential training, easy to over-fit on 3.5 k rows, least stable per class (weakest `Enrolled`), harder to explain |
| **SVM (RBF)** | best balanced accuracy (0.7173); strong in high dimensions; smooth boundaries | O(n²)–O(n³) training; no native feature importance; needs scaling and Platt calibration; C/gamma sensitive |
| **Logistic Regression** | fastest, smallest, fully interpretable coefficients, well-calibrated probabilities; competitive thanks to engineered ratios | assumes additive log-odds effects; needs scaling; misses interactions unless engineered by hand |
| **k-NN** | no training cost, trivially explainable ("similar students") | clearly worst (macro-F1 0.643); curse of dimensionality in 129 correlated features; slow inference that grows with the dataset |
| **Dummy** | establishes the floor (0.4994 accuracy) and proves the other models add value | none (by design) |

### G.9 Threats to validity

1. **Single split.** The hold-out estimate has its own sampling error; with 885 students the 95 %
   confidence interval on 76.2 % accuracy is roughly ±2.8 points. Differences below that are not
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
(`artifacts/models/random_forest.joblib`, 29.5 MB) and exposes:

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
2. **Schema validation instead of defensive guessing.** Pydantic enforces ranges (grade 0–200, age
   16–90, flags as `0|1`) and returns HTTP 422 on violation, so an out-of-range input can never produce
   a confident wrong answer.
3. **Graceful partial input.** Missing fields are filled from training-set medians/modes, so a
   counsellor can score a student with only semester results in hand.
4. **Human-in-the-loop by design.** Every response carries a `disclaimer` and a non-punitive
   `recommended_action`; the model never triggers an automatic sanction (no automatic expulsion, no
   automatic fee block).
5. **Privacy by data minimisation.** The API accepts **no name, ID, e-mail or address**, and logs only
   prediction, confidence and latency — never the payload. Nothing that could re-identify a student is
   stored, which keeps the service inside GDPR Art. 5 and shrinks the blast radius of a breach.

### H.2 Measured operational characteristics

| Property | Measured value | Implication |
|---|---|---|
| Batch throughput | **0.215 ms/row** (RF, incl. preprocessing, 885 rows) | ≈ 4 650 rows/second on one CPU core; a whole cohort re-scores in well under a second |
| Single HTTP request (warm) | **92–105 ms** wall-clock, measured on `/predict` | dominated by fixed per-request cost (JSON parse, 36-column DataFrame build, 500-tree traversal), not by model size |
| Artefact size | 29.5 MB (RF) / 2.0 MB (SVM) / 0.02 MB (LR) | a container image with Python is ≈ 150 MB (estimate); fits any small VM |
| Cold start | ≈ 1 s (joblib load + imports) | compatible with scale-to-zero hosting |
| Resident memory | **338 MB** RSS with the API running (measured) | one replica on a 512 MB instance is sufficient for a faculty |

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
| Gender (male / female) | 0.044 | **0.013** | 0.170 |
| Scholarship holder | 0.096 | 0.183 | 0.243 |
| Debtor | 0.020 | 0.165 | 0.279 |
| Tuition fees up to date | 0.154 | **0.386** | 0.702 |
| Age band | 0.150 | **0.325** | 0.370 |

Reading of these numbers:

- **Gender is nearly neutral** (dropout-recall gap 0.013): the model does not systematically miss
  female or male dropouts. The larger flag-rate gap (17 points) reflects the different base rates
  (46 % vs 24 % actual dropout), not discrimination.
- **The financial and age gaps are large, and they largely track real differences in base rates**:
  students in fee arrears drop out at 85 % and the model identifies 95.7 % of them. The *operational*
  risk is different — a model that is excellent for one group and mediocre for another (recall 0.571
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
| 0 – offline | done in this project | batch scoring of historical cohorts | macro-F1 ≥ 0.70 on unseen students (achieved 0.7095) |
| 1 – shadow | 1 semester | model scores silently alongside existing tutoring triage | agreement with counsellor judgement; drift monitored |
| 2 – assistive | 1 year | risk list shown to counsellors, no automated action | retained students per additional counsellor hour |
| 3 – scaled | ongoing | nightly cohort scoring, annual retrain, published fairness report | recall stable across groups; drift alarms acted on |

---

## I. Overall conclusions

1. **The problem is learnable, and the signal is behavioural.** Semester approved units dominate every
   other attribute; entry grades and macro-economic variables are nearly irrelevant.
2. **A tuned Random Forest reaches 76.2 % accuracy and 0.7095 macro-F1 on 885 unseen students**, a
   +26-point accuracy and +0.49 macro-F1 improvement over the majority baseline.
3. **The interesting result is the tie.** Four very different algorithms (linear, kernel, bagged,
   boosted) land within 0.006 macro-F1 of each other and paired t-tests cannot separate them. Model
   choice was therefore made on stability, interpretability and operational cost — not on a marginal
   score.
4. **The model is good at the two extreme classes and weak at the middle one.** `Enrolled` F1 is 0.506
   because it is a transitional state; no amount of tuning fixes a label that is not behaviourally
   distinct. Recognising this is more valuable than reporting a flattering average.
5. **Deployment is a data-protection exercise as much as an engineering one.** The service accepts no
   identifiers, is advisory, and exposes its own measured error rates — because an early-warning system
   that is wrong, opaque or punitive does more harm than no system at all.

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

## Appendix — reproducibility

```bash
pip install -r requirements.txt
python -m run_all                                   # A -> G  (about 15 min on 2 cores)
uvicorn src.app:app --host 0.0.0.0 --port 8000      # H
python -m src.fairness                              # subgroup audit
jupyter nbconvert --execute --inplace notebooks/walkthrough.ipynb
```

| Artefact | Content |
|---|---|
| `reports/metrics/dataset_card.json` | shape, dtypes, per-attribute ranges, target balance |
| `reports/metrics/descriptive_stats.json` | five-number summary, skew, kurtosis, IQR outliers, ANOVA, chi-square |
| `reports/metrics/cv_results.json` | tuned parameters, per-fold scores, fit time per model |
| `reports/metrics/comparison_table.csv` | hold-out metrics for all six models |
| `reports/metrics/test_metrics.json` | confusion matrix, per-class metrics, permutation importance, paired tests |
| `reports/metrics/fairness.json` | subgroup accuracy / recall / flag rates and gaps |
| `artifacts/models/*.joblib` | six exportable pipelines |
