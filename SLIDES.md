# Presentation outline — Predicting Student Dropout and Academic Success

17 slides, ~10 minutes + Q&A. The same deck exists as a slide artifact in the chat
(`Predicting Student Dropout — ML Workflow Presentation`); this file is the plain-text
version with the speaker notes, useful for rehearsal and for the written submission.

---

### 1. Title
**Predicting Student Dropout and Academic Success** — a complete ML workflow on 4 424 students,
Random Forest + 5 comparators.
*Notes:* every number here comes from the executed pipeline (`REPORT.md`, 14 figures).

### 2. Problem statement
- Withdrawal is discovered after the year is lost.
- Data already exists: application, financial, semester performance.
- Question: can it predict the outcome well enough to justify an intervention?
- 3 classes, imbalanced 49.9 / 32.1 / 17.9 %.
- Success criterion fixed in advance: **macro-F1 ≥ 0.70** on unseen students.

### 3. A. Dataset — UCI #697
| Property | Value |
|---|---|
| Students | 4 424 (2008/09–2018/19) |
| Predictors | 36 (academic, prior education, social, financial, macro) |
| Target | Dropout 1 421 · Enrolled 794 · Graduate 2 209 |
| Missing / duplicates | 0 / 0 (verified) |
| Licence | CC BY 4.0 |

- Not a classroom toy set; no student identifier → data minimisation by design.

### 4. B. Descriptive statistics — where the signal lives
- Semester-2 approved units: **1.94 / 4.06 / 6.18** — ANOVA F = 1 410.
- Admission grade: 125.0 / 125.5 / 128.8 on a 200 scale — almost no separation.
- Grade skew −1.57 / −1.31 caused by an exact-zero cluster.
- Cramér's V: tuition arrears **0.43**, scholarship 0.30, debtor 0.24.
- Inflation p = 0.175 → macro-economic variables are noise here.
- Inference: **behaviour during the course, not aptitude at entry, predicts outcome.**

### 5. C. Six visualisations → six inferences
1. Class balance → accuracy is unusable.
2. Approved-unit densities nearly disjoint → learnable.
3. Semester counts correlate at 0.90 → add ratio features.
4. Medians fall monotonically Graduate → Enrolled → Dropout.
5. 86 % dropout share in fee arrears vs 24 % up to date.
6. Trajectory plot → `grade_change` / `approved_change` features.

### 6. D. Preprocessing
- Duplicates 0; **outliers kept** (zero cluster is the signal).
- Nominal codes → strings → one-hot (`min_frequency=20`) → 129 inputs.
- 10 engineered features (ratios, changes, zero-approved flag).
- Impute + scale **inside the pipeline** → no leakage.
- Scaling only for LR / kNN / SVM; class weights for imbalance.

### 7. E. Split and cross-validation
- Stratified 80/20 → 3 539 / 885, class mix preserved.
- Test locked until the final evaluation.
- StratifiedKFold(5, shuffle, seed 42) on training only.
- Fold SD used as an uncertainty band; same folds for all models → paired t-tests.

### 8. F. CV macro-F1 (chart)
Logistic 0.7203 · SVM 0.7183 · **RF 0.7173** · GB 0.7143 · k-NN 0.6578 · Dummy 0.2220.
*Point:* the top four differ by 0.006 — less than fold noise.

### 9. F. Tuning that mattered
- RandomizedSearchCV, 25 draws, 5 folds, macro-F1.
- RF: 500 trees, depth 12, `max_features=0.3` → smallest fold variance (±0.0099).
- Validation curve: CV F1 plateaus at depth 12–16 → chose 12.
- Boosting shallow + L2; SVM large C, tiny gamma (smooth boundary).

### 10. G. Hold-out results (885 unseen)
RF **0.7616 acc / 0.7095 macro-F1 / 0.9045 AUC / 0.613 MCC**; GB 0.7627 / 0.6953;
SVM 0.7424 / 0.7050; LR 0.7322 / 0.6939; k-NN 0.7311 / 0.6433; Dummy 0.4994 / 0.2221.
*Point:* +26 accuracy points and +0.49 macro-F1 over the majority baseline.

### 11. G. Confusion matrix
- Dropout 204/284 (recall 0.718, precision 0.836), 80 missed.
- Graduate 385/442 (0.871 / 0.830).
- Enrolled 85/159 (0.535, F1 0.506) — the ceiling of this task.
- Enrolled is a transitional state, not a behaviour.
- Errors lean safe: 11 false alarms vs 80 missed dropouts.

### 12. G. Per-class precision / recall (chart)
Dropout 0.836 / 0.718 / 0.773 · Enrolled 0.480 / 0.535 / 0.506 · Graduate 0.830 / 0.871 / 0.850.

### 13. G. Comparative verdict
| Comparison | Δ macro-F1 | p | Significant |
|---|---:|---:|---|
| RF vs LR | −0.003 | 0.713 | no |
| RF vs SVM | −0.001 | 0.821 | no |
| RF vs k-NN | +0.060 | 0.001 | yes |

*Point:* RF is a tie-break on stability, interpretability and cost — not a proven winner.

### 14. H. Deployment
- FastAPI: `/predict`, `/health`, `/metrics`, demo UI at `/`.
- One artefact (engineering inside the pipeline) → no train/serve skew.
- Pydantic → 422 on invalid input; medians fill missing fields.
- 0.215 ms/row batch; 92–105 ms per HTTP request; 338 MB RSS.
- Fails safe (503) rather than guessing; drift monitoring + annual retrain.

### 15. H. Fairness audit (chart)
Dropout recall: fees in arrears 0.957 · 36+ 0.905 · debtor 0.825 · no scholarship 0.709 ·
male 0.703 · female 0.691 · 21–25 0.638 · ≤20 0.579 · fees up to date 0.571.
Gender gap 0.013; financial/age gaps track base rates but shift counselling workload.
Ethics: advisory only (GDPR Art. 22), no identifiers, per-group recall reported.

### 16. Limitations and conclusions
- Random split, not temporal; ±2.8 points CI on 76.2 %.
- "Dropout" = did not re-enrol; transfers indistinguishable.
- Importance is associational, not causal.
- Signal is behavioural; +0.49 macro-F1 over baseline; four algorithms tie; Enrolled unsolved.

### 17. Likely viva questions
- Why macro-F1? → imbalance; majority alone = 49.9 %.
- Why 5-fold stratified? → minority class preserved, half the cost of 10-fold.
- Why keep outliers? → the zero-approved cluster defines dropouts.
- Is RF significantly better? → only than k-NN (p = 0.001).
- How is leakage prevented? → all learned steps inside the pipeline; test opened once.
- How would it scale? → nightly batch scoring, then stateless replicas.

---

## Numbers to memorise

| Quantity | Value |
|---|---|
| Rows / features / classes | 4 424 / 36 / 3 |
| Class shares | 49.9 / 32.1 / 17.9 % |
| Train / test | 3 539 / 885 |
| RF hold-out accuracy | 0.7616 |
| RF hold-out macro-F1 | 0.7095 |
| Dummy macro-F1 | 0.2221 |
| RF ROC-AUC | 0.9045 |
| Enrolled F1 | 0.506 |
| Top-4 CV spread | 0.006 macro-F1 |
| Inference | 0.215 ms/row batch, ~100 ms per HTTP request |
