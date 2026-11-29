# Why In-Course Behaviour Outperforms Entry Grades in Predicting Student Dropout: A Reproducible Machine-Learning Case Study

**Author:** `[STUDENT NAME]` (`[PRN]` · MIT Academy of Engineering)  
**Code & Artifacts:** https://github.com/Jignesh217/aiml-mini-project

---

## Introduction: The Silent Attrition Problem

Every academic year, universities lose students not in a single dramatic moment, but quietly between semester registrations. When an institution only notices withdrawal after final exam results are published, the opportunity for timely academic mentoring or financial aid has already passed.

Institutions already store rich administrative and academic records: prior qualification grades, admission scores, tuition payment status, scholarship flags, and semester-wise unit completions. The practical question we set out to answer is simple: **given what is known about a student up to the end of their second semester, can a machine-learning pipeline reliably identify who is at risk of dropping out—and do so fairly, transparently, and without data leakage?**

Using the real-world **UCI Machine Learning Repository dataset #697** (*Predict Students' Dropout and Academic Success*, Realinho et al., 2021), covering **4,424 undergraduate students** across 17 degree programmes from 2008/09 to 2018/19, we built, audited, and deployed an end-to-end 3-class early-warning system (`Dropout`, `Enrolled`, `Graduate`).

---

## 1. The First Surprise: Entry Aptitude Barely Matters

Before fitting a single model, descriptive statistics and statistical hypothesis testing revealed a striking pattern:

- **Prior-education grades barely separate outcomes:** Mean `Admission grade` is `124.96` for future dropouts, `125.53` for still-enrolled students, and `128.79` for graduates—less than 4 points apart on a 200-point scale.
- **In-course progress separates outcomes dramatically:** Mean `Curricular units 2nd sem (approved)` is **1.94** for dropouts, **4.06** for enrolled students, and **6.18** for graduates (one-way ANOVA $F = 1410.7$, $p < 10^{-300}$).
- **Financial status is the strongest non-academic risk marker:** Students whose tuition fees are in arrears drop out **86.6%** of the time, compared to **24.7%** among students whose fees are up to date (Cramér's $V = 0.431$).

Our interactive BI cohort analysis (`reports/bi_dashboard.html`) uncovered an even sharper interaction: **even among high-achieving students who passed 6 or more units in Semester 1, falling behind on tuition fees pushes the dropout rate from 8.3% to 55.6%.** Academic advising and financial aid cannot operate in separate silos.

---

## 2. Engineering a Leakage-Free, Bug-Free Pipeline

A subtle bug discovered during our technical audit underscored why automated testing and data verification matter as much as model selection. An overly broad column filter (`"(grade)" in col`) initially clipped `Previous qualification (grade)` (which is on a 0–200 scale, ranging 95–190) down to 20.0, erasing the entire feature. Fixing the scale-aware cleaning rules (`[0, 20]` for semester grades, `[0, 200]` for entry grades) restored the genuine feature distribution and improved hold-out ROC-AUC from `0.9045` to **`0.9082`**.

Every learned transformation—median imputation for skewed numeric features, mode imputation and `OneHotEncoder(min_frequency=20)` for integer-coded nominals like `Course`, and conditional `StandardScaler`—lives strictly inside a `scikit-learn` `Pipeline` alongside 10 domain-engineered trajectory features (`overall_approval_ratio`, `grade_change`, `approved_change`, `has_zero_approved`). Nothing is ever fitted on the 885-student hold-out test set.

---

## 3. Why Macro-F1 and Model Comparison Matter

Because 49.93% of students graduate, 32.12% drop out, and only 17.95% remain enrolled, a trivial majority-class baseline scores **49.94% accuracy** without learning anything. To prevent models from ignoring the minority `Enrolled` class, we optimized **Macro-F1** across 5-fold, 10-fold, and 5×3 repeated stratified cross-validation on the 3,539 training rows.

Evaluating all six tuned pipelines on the untouched 885-student test partition yielded:

- **Random Forest (Primary):** **76.38% Accuracy**, **0.7102 Macro-F1**, **0.9082 ROC-AUC**, **0.6160 MCC**.
- **SVM (RBF):** 74.24% Accuracy, 0.7049 Macro-F1, 0.9044 ROC-AUC.
- **Logistic Regression:** 73.45% Accuracy, 0.6962 Macro-F1, 0.9046 ROC-AUC (`0.013 ms/row` latency).
- **HistGradientBoosting:** 76.27% Accuracy, 0.6957 Macro-F1, 0.9025 ROC-AUC.
- **k-NN ($k=5$, Manhattan):** 74.35% Accuracy, 0.6602 Macro-F1, 0.8531 ROC-AUC.

Paired t-tests across shared CV folds show the top four learners are statistically indistinguishable ($p > 0.41$), while all four significantly outperform k-NN ($p = 0.002$). Error analysis explains the ceiling: `Graduate` (F1 `0.855`) and `Dropout` (F1 `0.768`) are separated cleanly, whereas `Enrolled` (F1 `0.508`) is a transient, censored state sitting between them. Moreover, the 34 `Dropout` students misclassified as `Graduate` averaged `5.41` approved Semester-2 units and `91.2%` paid tuition—indicating external transfers or personal withdrawals that administrative snapshots cannot foresee.

---

## 4. Responsible Deployment with FastAPI

A model only creates value when counsellors can use it safely. We packaged the complete `Pipeline` into a FastAPI service (`src/app.py`) with a responsive dark-mode web UI (`src/templates/index.html`):

- **Schema & domain validation:** Pydantic enforces bounds and checks that `approved <= enrolled` (returning HTTP 422 on invalid input).
- **Partial-record support:** Counsellors only enter 14 accessible fields; omitted attributes default to training-set medians and string modes.
- **Privacy & Fairness:** Zero PII (names, student IDs, emails) is accepted or logged. A subgroup audit (`src/fairness.py`) shows a small gender dropout-recall gap (**0.034**) while transparently reporting larger gaps across tuition status (**0.312**) and age bands (**0.292**) so human counsellors remain in full control of interventions.

---

## Conclusion

Predicting student dropout is less about discovering an exotic algorithm and more about disciplined data engineering, honest imbalance-aware evaluation, and ethical deployment. When four distinct model families converge near `0.71` macro-F1 and `0.90+` ROC-AUC, the practical next frontier is earlier semester-1 intervention and human-centered counselling triage.
