# Oral Examination & Viva Preparation Guide

**Project:** Student Dropout & Academic-Success Prediction (UCI #697)  
**Primary Model:** Random Forest Classifier (`config.PRIMARY_MODEL = "random_forest"`)

---

## 1. Two-Minute Project Pitch (Memorise This Structure)
> *"Our project predicts whether a higher-education student will **Dropout**, remain **Enrolled**, or **Graduate** using the real UCI #697 dataset of **4,424 students and 36 attributes**. Because the classes are imbalanced (49.9% Graduate, 32.1% Dropout, 18.0% Enrolled), we optimize **Macro-F1** rather than accuracy. All feature engineering, imputation, encoding, and conditional scaling are wrapped inside a leakage-free `scikit-learn` `Pipeline` fitted strictly on the 80% stratified training partition (3,539 students) and tuned via `RandomizedSearchCV`. Comparing six models across 5-fold, 10-fold, and 5×3 repeated CV shows the top four learners statistically tie around ~0.717 CV macro-F1. On the sealed 885-student test set, our tuned Random Forest achieves **76.38% accuracy**, **0.7102 macro-F1**, **0.9082 OvR ROC-AUC**, and **0.6160 MCC** (+26.4 points accuracy and +0.488 macro-F1 over the majority baseline). Finally, we deployed the complete pipeline as a FastAPI web service with Pydantic validation, partial-record defaults, and a subgroup fairness audit."*

---

## 2. Quick Reference Numbers to Know Cold

| Metric / Fact | Exact Value |
|---|---|
| Dataset size | 4,424 students × 36 predictors + 1 target (`Dropout`: 1,421, `Enrolled`: 794, `Graduate`: 2,209) |
| Missing / Duplicate rows | 0 / 0 |
| Train / Test split | 3,539 (80%) / 885 (20%), stratified (`seed=42`) |
| Encoded feature count | 129 (19 raw numeric + 10 engineered + 8 binary + 92 one-hot indicators with `min_frequency=20`) |
| Tuned RF hyperparameters | `n_estimators=800`, `max_depth=16`, `min_samples_leaf=2`, `max_features="log2"`, `class_weight="balanced_subsample"` |
| RF CV Macro-F1 (5-fold / 10-fold / 5×3) | `0.7168 ± 0.0166` / `0.7206 ± 0.0271` / `0.7192 ± 0.0174` |
| RF Hold-out Test Metrics | Accuracy **0.7638**, Macro-F1 **0.7102**, Balanced Acc **0.7086**, ROC-AUC **0.9082**, MCC **0.6160**, Kappa **0.6148** |
| Majority Baseline | Accuracy `0.4994`, Macro-F1 `0.2221`, ROC-AUC `0.5000` |
| Per-class F1 (RF) | Dropout **0.768** (P 0.820 / R 0.722), Enrolled **0.508** (P 0.488 / R 0.528), Graduate **0.855** (P 0.836 / R 0.876) |
| Top 3 drivers (Permutation Imp.) | Sem-2 approved (`0.203`), Sem-1 approved (`0.078`), Sem-2 enrolled (`0.019`) |
| Gender Dropout-Recall Gap | **0.034** (`0.710` male vs `0.676` female) |

---

## 3. Core Technical Concepts & Math Summary

- **Random Forest (Primary):** Bootstrap aggregation (bagging) of $B=800$ CART trees with Gini impurity $G = 1 - \sum_k p_k^2$ and random feature subspace sampling (`max_features='log2'`). Reduces variance from $\sigma^2$ to $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$ by lowering inter-tree correlation $\rho$.
- **Logistic Regression:** Multinomial softmax $P(y=k \mid x) = \frac{e^{w_k^T x}}{\sum_j e^{w_j^T x}}$ minimizing weighted cross-entropy + L2 penalty $\frac{1}{2C}\|w\|^2$ ($C=0.0746$).
- **SVM (RBF):** Soft-margin hyperplane maximizing $\frac{2}{\|w\|}$ with Gaussian kernel $K(x, x') = \exp(-\gamma\|x-x'\|^2)$ ($C=213.7, \gamma=7.07\times 10^{-4}$) + Platt scaling for probabilities.
- **HistGradientBoosting:** Additive sequential trees $F_m(x) = F_{m-1}(x) + \nu h_m(x)$ fitted to negative gradients of log-loss over 255 histogram bins with early stopping.
- **k-NN:** Non-parametric distance voting ($k=5$, Manhattan $L_1$ distance) — requires `StandardScaler` so large-scale features (`Admission grade` 0–200) do not dominate small-scale ones (`GDP` −4 to +3.5).

---

## 4. Expected Examiner Questions & Crisp Answers

1. **Why not use accuracy as your primary metric?**  
   Because 49.9% of students graduate. A dummy classifier predicting "Graduate" for everyone gets 49.9% accuracy and 0.222 macro-F1. Macro-F1 weights all three classes equally, forcing the model to detect `Dropout` and `Enrolled` students.
2. **Why did you NOT remove the ~700–880 IQR outliers in semester grades?**  
   Grade skewness is negative (−1.57 / −1.31) because of a large spike of exact zeros (`0.0`). Those zeros are students who failed or did not attend exams—they are the strongest dropout signal, not sensor noise.
3. **Why did you clip semester grades to [0, 20] vs entry grades to [0, 200]?**  
   Portuguese higher-education semester grades are on a 0–20 scale, while `Admission grade` and `Previous qualification (grade)` are on a 0–200 scale. (During our audit, we fixed a bug that mistakenly clipped `Previous qualification (grade)` to 20.)
4. **How did you prevent data leakage?**  
   Three safeguards: (a) duplicate removal before splitting, (b) persisting the stratified 80/20 split so `test.csv` is locked until final evaluation in `evaluate.py`, and (c) putting `engineer()`, `SimpleImputer`, `OneHotEncoder`, and `StandardScaler` inside a `scikit-learn` `Pipeline` so statistics are learned exclusively from training folds.
5. **Why are nominal codes like `Course = 9500` converted to strings?**  
   `9500` is an identifier code, not a numeric magnitude. Converting to `str` forces `OneHotEncoder` to treat each course as an unordered category, with `min_frequency=20` and `handle_unknown="infrequent_if_exist"` preventing overfitting and unseen-category crashes in production.
6. **Why did you keep the full 129-feature space instead of PCA or aggressive feature selection?**  
   We tested both on training CV: `PCA(95% variance)` needs 45 components and drops Logistic Regression CV macro-F1 from `0.7190` to `0.7023` while destroying feature interpretability; `SelectFromModel` drops RF CV macro-F1 from `0.7168` to `0.7016`.
7. **Why not use unsupervised K-Means clustering instead of classification?**  
   Running `KMeans(k=3)` on scaled training features yields Silhouette = `0.3363` and Adjusted Rand Index = `0.1787` against true outcomes—showing unsupervised clusters do not align with the transitional `Enrolled` boundary.
8. **Is Random Forest significantly better than SVM, Logistic Regression, and Gradient Boosting?**  
   No. Paired t-tests over the 5 shared CV folds give $p = 0.842$ (vs LR), $p = 0.950$ (vs SVM), and $p = 0.415$ (vs GB). Only k-NN is significantly worse ($p = 0.002$). RF is chosen on non-statistical tie-breakers: highest hold-out macro-F1 (`0.7102`) & ROC-AUC (`0.9082`), scale-invariance, and permutation explainability.
9. **Why is `Enrolled` F1 only 0.508?**  
   `Enrolled` is a right-censored transitional state (still studying at normal course end). Its feature distribution overlaps both `Dropout` and `Graduate`, so no snapshot-based model can cleanly isolate it without Semester 3+ data.
10. **What happens if a counsellor enters partial data or an impossible number in the web UI?**  
    Pydantic validates types, bounds, and `approved <= enrolled`, returning HTTP 422 on invalid input. Any omitted fields are filled from training-set medians and string modes, and the service never accepts or logs PII.
