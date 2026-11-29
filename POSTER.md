# Predicting Student Dropout & Academic Success: An Interpretable, Leakage-Free Early-Warning System

**Author:** `[STUDENT NAME]` (`[PRN]` · Seat No.: `[SEAT NUMBER]`) · MIT Academy of Engineering  
**Repository:** https://github.com/Jignesh217/aiml-mini-project

---

## Abstract & Problem Statement

Higher-education institutions often detect student attrition only after an academic year has already been lost. Using the real-world **UCI Machine Learning Repository #697** dataset (*Predict Students' Dropout and Academic Success*, 4,424 students × 36 predictors across 2008/09–2018/19, CC BY 4.0), we formulate a 3-class supervised classification system (`Dropout`, `Enrolled`, `Graduate`) designed as an ethical, human-in-the-loop early-warning aid.

| **Dataset** | **Primary Model** | **Hold-Out Test (885 students)** | **Baseline Gain** |
|---|---|---|---|
| 4,424 students × 36 features | Random Forest (`Pipeline`) | **76.38% Accuracy · 0.7102 Macro-F1** | **+26.4 pts Acc · +0.488 Macro-F1** |
| 49.9% Grad / 32.1% Drop / 18.0% Enr | 800 trees, depth 16, `log2` | **0.9082 OvR ROC-AUC · 0.6160 MCC** | vs Majority Dummy (49.9% / 0.222) |

---

## 1. Key Statistical & BI Insights

- **Behaviour beats entry aptitude:** Semester-2 approved units average **1.94** (Dropout), **4.06** (Enrolled), and **6.18** (Graduate) ($F = 1410.7$), whereas Admission Grade differs by less than 4 points on a 200-point scale (124.96 vs 128.79).
- **Zero-grade spike:** Grade skewness is strongly negative ($-1.57$ / $-1.31$); IQR "outliers" at 0 represent disengaged students and are **retained**, not deleted.
- **BI Cohort Funnel (`reports/bi_dashboard.html`):** Even students passing **6+ units in Semester 1** drop out **55.6%** of the time if tuition falls into arrears (vs **8.3%** when up to date). Course risk ranges from **54.1%** dropout (`Informatics Engineering`) to **15.4%** (`Nursing`).

---

## 2. Leakage-Free Pipeline & Experimental Methodology

```
Raw CSV (4,424 × 37) → Scale-aware Clean (0–20 sem / 0–200 entry) → Stratified 80/20 Split
    ├─ Train (3,539) → Pipeline(Engineer 10 features → Impute/OHE/Scale → Classifier)
    │                  ├─ 5-Fold / 10-Fold / 5×3 Repeated Stratified CV
    │                  └─ RandomizedSearchCV (macro-F1)
    └─ Hold-out Test (885, touched once) → Metrics + Error Analysis + Fairness Audit
```

- **Dimensionality & Clustering Checks:** PCA needs 45/129 components for 95% variance (drops LR CV macro-F1 from 0.7190 to 0.7023); `KMeans(k=3)` yields ARI = 0.1787, confirming unsupervised clustering cannot isolate the transitional `Enrolled` band.

---

## 3. Model Comparison & Error Analysis (885 Unseen Students)

| Model | Accuracy | Macro-F1 | ROC-AUC | MCC | Latency (ms/row) |
|---|---:|---:|---:|---:|---:|
| **Random Forest (Primary)** | **0.7638** | **0.7102** | **0.9082** | **0.6160** | 0.186 |
| SVM (RBF) | 0.7424 | 0.7049 | 0.9044 | 0.6003 | 0.170 |
| Logistic Regression | 0.7345 | 0.6962 | 0.9046 | 0.5880 | **0.013** |
| Gradient Boosting (Hist) | 0.7627 | 0.6957 | 0.9025 | 0.6081 | 0.023 |
| k-NN ($k=5$, Manhattan) | 0.7435 | 0.6602 | 0.8531 | 0.5720 | 0.207 |
| Dummy (Majority) | 0.4994 | 0.2221 | 0.5000 | 0.0000 | 0.102 |

- **Paired t-tests (5 folds):** RF, LR ($p=0.842$), SVM ($p=0.950$), and GB ($p=0.415$) form a statistical tie; all four significantly outperform k-NN ($p=0.002$).
- **Confusion & Error Insights:** `Graduate` F1 = **0.855**, `Dropout` F1 = **0.768** (recall 0.722, precision 0.820), `Enrolled` F1 = **0.508**. The 34 `Dropout → Graduate` false negatives averaged 5.41 Sem-2 approved units and 91.2% paid tuition — likely transfers or external withdrawals invisible in academic snapshots.

---

## 4. Production Deployment & Fairness Audit

- **FastAPI + Web UI (`src/app.py`):** Exposes `/predict`, `/health`, `/metrics`, and responsive browser form (`/`). Validates numeric ranges and `approved <= enrolled` (HTTP 422), fills partial fields from training-only medians/modes, and enforces string casting for nominal codes.
- **Ethics & Privacy:** Zero PII accepted (no name/ID/email). Gender dropout-recall gap is **0.034** (0.710 male vs 0.676 female); larger fee-status (0.312) and age-band (0.292) gaps are audited openly in `fairness.json` with mandatory human-in-the-loop review.

![Confusion Matrix](reports/figures/08_confusion_matrix.png) ![Permutation Importance](reports/figures/11_permutation_importance.png)
