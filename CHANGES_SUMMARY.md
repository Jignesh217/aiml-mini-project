# Complete Summary of Audit Findings & Applied Changes

**Project:** Student Dropout / Academic-Success Prediction (`ojas aiml/aiml-mini-project-main`)  
**Date:** 2026-11-29  
**Reference Rubric:** MIT Academy of Engineering — T.Y. B.Tech Sem V AI/ML Practical Examination

---

## 1. Critical Bugs & Gaps Discovered During Initial Audit

1. **Silent Data-Corruption Bug (`src/preprocess.py` lines 34–36):**
   - `grade_cols = [c for c in df.columns if "(grade)" in c]` matched `"Previous qualification (grade)"` (which is on a **0–200** scale, raw values `95.0–190.0`) and clipped every single row in `data/processed/train.csv` and `test.csv` down to `20.0`, destroying the feature while `REPORT.md` falsely claimed `0 values changed`.
2. **Broken Deployment Inference (`src/app.py` lines 34–42 & 63, `src/templates/index.html`):**
   - `artifacts/models/*.joblib` were missing locally (HTTP 503 on `/predict`).
   - `app.py` read `train.csv` without casting `NOMINAL_FEATURES` to `str`, causing `DEFAULTS` to store `float` medians (e.g., `Course: 9238.0`) instead of `str` modes, while `StudentRecord.course` was typed as `int`. Since `OneHotEncoder` was fitted on `str` categories, nominal features mismatched at inference.
   - Missing `approved <= enrolled` domain validation and missing startup fallback if `train.csv` is absent.
3. **Broken Virtual Environment & Outdated Pins (`ojas aiml/.venv`, `requirements.txt`):**
   - Existing `.venv` pointed to a non-existent `C:\Python314\python.exe` from another user's directory and contained only `pip`.
   - `pandas==2.2.3` lacked a Python 3.14 wheel and failed to build from source without MSVC.
4. **Missing Rubric Requirements & Documentation Mismatches:**
   - **Part A:** Missing complete 36-attribute dictionary table & collection methodology details in `REPORT.md`.
   - **Part B:** Missing categorical frequency/mode summaries in `eda.py` & `REPORT.md`; factual errors in `CODE_GUIDE.md` (wrong Enrolled mean, wrong grade skewness sign, wrong tuition arrears percentages).
   - **Part C:** Missing BI tool analysis beyond static Python plots.
   - **Part D:** Binary `passthrough` lacked an imputer; no PCA / feature-selection / clustering diagnostics.
   - **Part E:** Only 1 CV configuration (`StratifiedKFold(5)`) instead of comparing >1 CV approach.
   - **Part F:** Missing LaTeX algorithm math in `REPORT.md`; wrong CV balanced accuracy values in `REPORT.md` §F.4.
   - **Part G:** Stale/contradictory test metrics in `README.md` and `CODE_GUIDE.md`; `plot_roc` relied on `TARGET_ORDER` instead of `model.classes_`; missing concrete error-case analysis.
   - **Part I & Submission:** Missing student metadata placeholders, Poster, Article, PowerPoint `.pptx` deck, and Viva Guide.

---

## 2. File-by-File Changelog & Rubric Mapping

| File | Action | Summary of Changes | Rubric Requirement Satisfied |
|---|---|---|---|
| `src/preprocess.py` | **Modified** | Fixed scale-aware clipping (`[0,20]` for semester grades, `[0,200]` for entry grades) + logged exact clipped count (`0`); replaced `np.where` division with `np.divide(..., where=...)`; added `SimpleImputer(strategy="most_frequent")` for `BINARY_FEATURES`; guarded `int8` cast against `NaN`. | **D** (Correct preprocessing, missing-value safety, zero data corruption) |
| `src/eda.py` | **Modified** | Added `categorical_summary` (unique count, mode, mode count, mode share, binary positive share) for all 17 nominal/binary attributes into `descriptive_stats.json`. | **B** (Both numerical and categorical descriptive summaries) |
| `src/bi_analysis.py` | **Created** | Added multi-dimensional OLAP cohort analytics (Course × Tuition risk, Sem-1 approval tier × Tuition funnel, Age × Attendance × Scholarship matrix, macro cohort view); exports `reports/bi/*.csv`, `reports/metrics/bi_insights.json`, and interactive `reports/bi_dashboard.html`. | **C** (BI tool analysis & insights beyond Python plots) |
| `src/train.py` | **Modified** | Added `compare_cv_strategies()` comparing `StratifiedKFold(5)`, `StratifiedKFold(10)`, and `RepeatedStratifiedKFold(5×3)` (`cv_comparison.json`), plus `preprocessing_diagnostics()` for PCA, `SelectFromModel`, and `KMeans(k=3)` clustering on training data only (`preprocessing_diagnostics.json`). | **D & E** (Multiple CV configurations + dimensionality reduction / clustering checks without leakage) |
| `src/evaluate.py` | **Modified** | Fixed `plot_roc()` to use `list(model.classes_)` explicitly; added `error_analysis()` computing per-confusion-pair counts, mean confidence, and feature profiles on test errors (`test_metrics.json`). | **G** (Bug-free ROC & concrete error-case analysis) |
| `src/app.py` | **Modified** | Fixed nominal `str` casting in `_load_training_defaults()` and `build_row()`; added safe fallback if `train.csv` missing; accepted `int \| str` for `Course` normalised to `str`; added `@model_validator` enforcing `approved <= enrolled` (HTTP 422). | **H** (Working model inference, input validation, error handling) |
| `src/templates/index.html` | **Modified** | Surfaced detailed FastAPI/Pydantic HTTP 422 validation error messages in the UI instead of generic status text. | **H** (UI error handling) |
| `run_all.py` | **Modified** | Integrated `bi_analysis.main()` into the single-command pipeline. | **C & Reproducibility** |
| `requirements.txt` | **Modified** | Updated to compatible minimum version bounds (`>=`) and added `pytest`, `httpx`, `python-pptx` so clean installs work on Python 3.10–3.14. | **Reproducibility** |
| `tests/test_api_and_pipeline.py` | **Created** | Added 4 `pytest` tests verifying `Previous qualification (grade)` preservation, zero-enrolled engineering, FastAPI `/health`, `/metrics`, `/predict`, and HTTP 422 validation rejection. | **D & H** (Automated verification) |
| `notebooks/build_walkthrough.py` & `walkthrough.ipynb` | **Modified & Executed** | Added BI cohort insights, categorical summary, preprocessing diagnostics, and multi-CV comparison cells; regenerated and executed `walkthrough.ipynb` cleanly. | **A–H & Reproducibility** |
| `REPORT.md` | **Modified** | Added Name/Seat/PRN/GitHub placeholders, §A.1 methodology & §A.3 36-attribute codebook, §B.3b categorical summary table, §C.7 BI findings, §D diagnostics, §E.3 multi-CV table, §F.2 LaTeX algorithm math, §G error analysis & updated test metrics, §H updated operational/fairness figures, §I deliverables index. | **A–I** (Formal submission report) |
| `README.md` & `CODE_GUIDE.md` | **Modified** | Synchronized all CV, hold-out, permutation importance, and descriptive statistics numbers to match regenerated `reports/metrics/*.json`; fixed factual errors in `CODE_GUIDE.md`. | **B, F, G** (Consistency & accuracy) |
| `SLIDES.md` & `Student_Dropout_Presentation.pptx` | **Modified / Created** | Synchronized 17-slide outline with verified numbers and generated a 12-slide formatted PowerPoint deck with embedded figures. | **I** (Presentation slides) |
| `POSTER.md` | **Created** | Created concise exam poster layout summarizing problem, BI insights, methodology, results, and deployment. | **I** (Poster deliverable) |
| `ARTICLE.md` | **Created** | Created narrative technical article explaining insights, bug discovery, evaluation, and ethical deployment. | **I** (Article deliverable) |
| `VIVA_GUIDE.md` | **Created** | Created concise oral exam guide covering 2-minute pitch, exact numbers, math, and 10 viva Q&As. | **I** (Viva readiness) |
| `AI_ML_Practical_Compliance_Audit.md` | **Created** | Full requirement-by-requirement A–I audit report with evidence, defects, marks breakdown, and post-fix status. | **Audit Deliverable** |
| `CHANGES_SUMMARY.md` | **Created** | This complete summary of all audit findings, file changes, and verified outputs. | **Documentation** |

---

## 3. Verified Execution & Test Results (Post-Fix)

- **Clean Environment Setup:** Created local `.venv` (Python 3.14.5) and installed all dependencies cleanly.
- **Pipeline Execution (`src.data_loader`, `src.eda`, `src.bi_analysis`, `src.train`, `src.evaluate`, `src.fairness`):** All 6 modules executed with exit code `0`.
  - `data/processed/train.csv` (`3,539` rows) & `test.csv` (`885` rows) regenerated with `Previous qualification (grade)` intact (`95.0–190.0`).
  - All 6 tuned pipelines exported to `artifacts/models/*.joblib`.
  - **Hold-out Test Results (Primary Random Forest, 885 unseen students):**
    - Accuracy: **`0.7638`** (vs Dummy `0.4994`)
    - Macro-F1: **`0.7102`** (vs Dummy `0.2221`)
    - Balanced Accuracy: **`0.7086`**
    - ROC-AUC (OvR weighted): **`0.9082`**
    - MCC: **`0.6160`** · Cohen's $\kappa$: **`0.6148`**
  - **Multiple CV Configurations (RF on training data):**
    - `StratifiedKFold(5)`: `0.7168 ± 0.0166`
    - `StratifiedKFold(10)`: `0.7206 ± 0.0271`
    - `RepeatedStratifiedKFold(5×3)`: `0.7192 ± 0.0174`
- **Automated Tests (`pytest -v`):** **`4/4` tests PASSED** (`test_clean_preserves_entry_grade_scale`, `test_engineer_handles_zero_enrolled_without_nan`, `test_api_health_metrics_and_predict`, `test_api_rejects_invalid_inputs`).
- **Live FastAPI HTTP Verification (`uvicorn src.app:app`):**
  - `GET /health` -> `200` `{"status": "ok", "model": "random_forest"}`
  - `GET /metrics` -> `200` (`primary_accuracy: 0.7638`, `primary_macro_f1: 0.7102`)
  - `POST /predict` -> `200` (valid JSON probabilities + risk level + recommended action + disclaimer)
  - `POST /predict` (invalid age `5`) -> `422`
  - `GET /` -> `200` (`8,542` bytes HTML UI)
- **Notebook Execution (`jupyter nbconvert --execute --inplace notebooks/walkthrough.ipynb`):** Exited with code `0`, generating executed notebook (`1,924,814` bytes).
