# Presentation Outline — Predicting Student Dropout and Academic Success

17 slides, ~10 minutes + Q&A. Also exported as `Student_Dropout_Presentation.pptx`
using the exact verified numbers from `reports/metrics/`.

---

### 1. Title
**Predicting Student Dropout and Academic Success** — a complete ML workflow on 4,424 students,
Random Forest + 5 comparators.
**Presenter:** `[STUDENT NAME]` · **Seat No.:** `[SEAT NUMBER]` · **PRN:** `[PRN]` · **MIT Academy of Engineering**
**GitHub:** https://github.com/Jignesh217/aiml-mini-project

### 2. Problem statement
- Withdrawal is discovered after the year is lost.
- Data already exists: application, financial, semester performance.
- Question: can it predict the outcome well enough to justify an intervention?
- 3 classes, imbalanced 49.9 / 32.1 / 17.9 %.
- Success criterion fixed in advance: **macro-F1 ≥ 0.70** on unseen students.

### 3. A. Dataset — UCI #697
| Property | Value |
|---|---|
| Students | 4,424 (2008/09–2018/19) |
| Predictors | 36 (19 numeric, 9 nominal, 8 binary) |
| Target | Dropout 1,421 · Enrolled 794 · Graduate 2,209 |
| Missing / duplicates | 0 / 0 (verified) |
| Licence | CC BY 4.0 |

- Not a classroom toy set; no student identifier → data minimisation by design.

### 4. B. Descriptive statistics — where the signal lives
- Semester-2 approved units: **1.94 / 4.06 / 6.18** — ANOVA F = 1,410.7.
- Admission grade: 124.96 / 125.53 / 128.79 on a 200 scale — weak separation.
- Grade skew −1.57 / −1.31 caused by an exact-zero cluster.
- Cramér's V: tuition arrears **0.431**, scholarship 0.304, debtor 0.242.
- Categorical modes: 88.1% tuition up to date, 24.8% scholarship, 35.2% male.
- Inference: **behaviour during the course, not aptitude at entry, predicts outcome.**

### 5. C. Six visualisations + BI cohort analytics
1. Class balance → accuracy is unusable.
2. Approved-unit densities nearly disjoint → learnable.
3. Semester counts correlate at 0.90 → add ratio features.
4. Medians fall monotonically Graduate → Enrolled → Dropout.
5. 86.6 % dropout share in fee arrears vs 24.7 % up to date.
6. BI Cohort Insights (`reports/bi_dashboard.html`): `6+ Sem-1 units` drops out at **55.6%** if fees are in arrears vs **8.3%** if up to date; `Informatics Engineering` has 54.1% dropout vs `Nursing` 15.4%.

### 6. D. Preprocessing & leakage prevention
- Duplicates 0; **outliers kept** (zero cluster is the signal).
- Scale-aware clipping: `[0, 20]` for semester grades, `[0, 200]` for entry grades.
- Nominal codes → strings → one-hot (`min_frequency=20`) → 129 inputs.
- 10 engineered features inside `Pipeline`; PCA(95%) needs 45 components (loses F1 0.719→0.702); K-Means clustering ARI = 0.179 confirms supervised learning is necessary.
- Scaling only for LR / kNN / SVM; class weights for imbalance.

### 7. E. Split and multi-configuration cross-validation
- Stratified 80/20 → 3,539 / 885, class mix preserved (`test.csv` locked until Part G).
- Three CV configs compared on training data only (RF):
  - `StratifiedKFold(5)`: **0.7168 ± 0.0166** (4.2s)
  - `StratifiedKFold(10)`: **0.7206 ± 0.0271** (6.0s)
  - `RepeatedStratifiedKFold(5×3)`: **0.7192 ± 0.0174** (9.0s)

### 8. F. CV macro-F1 (chart)
Logistic 0.7179 · SVM 0.7171 · **RF 0.7168** · GB 0.7142 · k-NN 0.6615 · Dummy 0.2220.
*Point:* the top four differ by 0.0037 — well inside fold noise.

### 9. F. Tuning & algorithm math
- RandomizedSearchCV, 5 stratified folds, macro-F1.
- RF: 800 trees, depth 16, `min_samples_leaf=2`, `max_features='log2'` → CV F1 0.7168.
- Validation curve: CV F1 plateaus beyond depth 12–16 while training F1 keeps climbing.
- Boosting shallow + early stopping; SVM large C (213.7), tiny gamma (7.07e-4).

### 10. G. Hold-out results (885 unseen students)
RF **0.7638 acc / 0.7102 macro-F1 / 0.9082 AUC / 0.6160 MCC**;
SVM 0.7424 / 0.7049; LR 0.7345 / 0.6962; GB 0.7627 / 0.6957; k-NN 0.7435 / 0.6602; Dummy 0.4994 / 0.2221.
*Point:* +26.4 accuracy points and +0.488 macro-F1 over the majority baseline.

### 11. G. Confusion matrix & error analysis
- Dropout 205/284 (recall 0.722, precision 0.820), 79 missed.
- Graduate 387/442 (recall 0.876, precision 0.836).
- Enrolled 84/159 (recall 0.528, F1 0.508) — transitional censored state.
- Error analysis: the 34 Dropout→Graduate false negatives averaged 5.41 Sem-2 approved units and 91.2% paid fees (likely transfers/non-academic withdrawals).

### 12. G. Per-class precision / recall & ROC/PR
Dropout 0.820 / 0.722 / 0.768 · Enrolled 0.488 / 0.528 / 0.508 · Graduate 0.836 / 0.876 / 0.855.

### 13. G. Comparative verdict (paired t-tests)
| Comparison | Δ macro-F1 | p | Significant |
|---|---:|---:|---|
| RF vs LR | −0.0011 | 0.842 | no |
| RF vs SVM | −0.0003 | 0.950 | no |
| RF vs GB | +0.0026 | 0.415 | no |
| RF vs k-NN | +0.0553 | **0.002** | **yes** |

### 14. H. Deployment
- FastAPI: `/predict`, `/health`, `/metrics`, demo UI at `/`.
- One `.joblib` pipeline (engineering + preprocessing + RF) → no train/serve skew.
- Pydantic validates ranges + `approved <= enrolled` (HTTP 422); nominals coerced to `str`.
- Verified live: `0.186 ms/row` batch; `~205 ms` warm inference in HTTP `/predict`; fails safe (503).

### 15. H. Fairness audit
Dropout recall: fees in arrears 0.903 · 36+ 0.881 · debtor 0.794 · male 0.710 · female 0.676 · ≤20 0.589 · fees up to date 0.592.
Gender recall gap **0.034**; fee/age gaps reflect base rates and inform counsellor workload mitigation.

### 16. Limitations & conclusions
- Random split, not temporal; "Dropout" includes transfers; associational, not causal.
- Behavioural signal dominates; +0.49 macro-F1 over baseline; 4 algorithms statistically tie.

### 17. Likely viva questions
- Why macro-F1? → imbalance; majority alone = 49.9%.
- Why 5-fold + 10-fold + repeated 5×3 CV? → confirms stability (~0.717–0.721) within ~0.004.
- How is leakage prevented? → pipeline fitted inside CV folds only; `test.csv` locked until Part G.
- Why keep zero-grade outliers? → exact-zero cluster is the primary dropout signal.
