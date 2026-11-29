"""Part G -- evaluation on the untouched hold-out set + comparative analysis.

Produces every metric and figure quoted in the evaluation section:
confusion matrix, per-class precision/recall/F1, ROC-AUC, PR curves,
permutation importance, learning curve, model comparison and paired t-tests.
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ttest_rel
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, cohen_kappa_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_recall_curve,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.preprocessing import label_binarize

from . import config
from .train import model_specs

sns.set_theme(style="whitegrid", context="notebook")
COLORS = {"Dropout": "#d1495b", "Enrolled": "#edae49", "Graduate": "#00798c"}
MODEL_LABELS = {
    "dummy_most_frequent": "Dummy (majority)",
    "logistic_regression": "Logistic Regression",
    "knn": "k-NN",
    "svm_rbf": "SVM (RBF)",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


def _proba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    scores = model.decision_function(X)
    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)


def evaluate_models(X_test, y_test) -> pd.DataFrame:
    rows = []
    for name in model_specs():
        path = config.MODELS_DIR / f"{name}.joblib"
        if not path.exists():
            continue
        model = joblib.load(path)
        t0 = time.perf_counter()
        pred = model.predict(X_test)
        infer_ms = (time.perf_counter() - t0) * 1000 / len(X_test)
        proba = _proba(model, X_test)
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "f1_macro": f1_score(y_test, pred, average="macro"),
            "f1_weighted": f1_score(y_test, pred, average="weighted"),
            "roc_auc_ovr": roc_auc_score(y_test, proba, multi_class="ovr",
                                         average="weighted",
                                         labels=list(model.classes_)),
            "mcc": matthews_corrcoef(y_test, pred),
            "kappa": cohen_kappa_score(y_test, pred),
            "inference_ms_per_row": infer_ms,
        })
    return pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)


def plot_comparison(table: pd.DataFrame) -> None:
    metrics = ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc_ovr"]
    melted = table.melt(id_vars="model", value_vars=metrics,
                       var_name="metric", value_name="score")
    melted["model_label"] = melted["model"].map(MODEL_LABELS)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=melted, x="model_label", y="score", hue="metric",
                palette="viridis", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Figure 7 - Hold-out performance across models and metrics")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(config.FIGURES / "07_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=config.TARGET_ORDER)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mat, title, fmt in [
        (axes[0], cm, "counts", "d"),
        (axes[1], cm_norm, "row-normalised (recall)", ".2f"),
    ]:
        sns.heatmap(mat, annot=True, fmt=fmt, cmap="Blues", cbar=False,
                    xticklabels=config.TARGET_ORDER, yticklabels=config.TARGET_ORDER, ax=ax)
        ax.set_title(f"Confusion matrix - {title}")
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
    fig.suptitle(f"Figure 8 - {MODEL_LABELS.get(config.PRIMARY_MODEL)} on 885 unseen students",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "08_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    per_class = {}
    for i, cls in enumerate(config.TARGET_ORDER):
        tp = cm[i, i]
        per_class[cls] = {
            "support": int(cm[i].sum()),
            "precision": round(float(tp / cm[:, i].sum()), 4) if cm[:, i].sum() else 0.0,
            "recall": round(float(tp / cm[i].sum()), 4),
            "f1": round(float(2 * tp / (cm[i].sum() + cm[:, i].sum())), 4),
        }
    return {"matrix": cm.tolist(), "per_class": per_class,
            "report": classification_report(y_test, pred, output_dict=True, zero_division=0)}


def plot_roc(models: dict, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in models.items():
        if name == "dummy_most_frequent":
            continue
        classes = list(model.classes_)
        y_bin = label_binarize(y_test, classes=classes)
        proba = _proba(model, X_test)
        fpr, tpr, _ = roc_curve(y_bin.ravel(), proba.ravel())
        auc = roc_auc_score(y_test, proba, multi_class="ovr",
                            average="weighted", labels=classes)
        ax.plot(fpr, tpr, lw=2, label=f"{MODEL_LABELS[name]} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("Figure 9 - One-vs-rest ROC curves on the hold-out set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "09_roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall(model, X_test, y_test) -> None:
    proba = _proba(model, X_test)
    y_bin = label_binarize(y_test, classes=list(model.classes_))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for i, cls in enumerate(model.classes_):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], proba[:, i])
        axes[i].plot(rec, prec, lw=2, color=COLORS[cls])
        axes[i].fill_between(rec, prec, alpha=0.15, color=COLORS[cls])
        axes[i].axhline(y_bin[:, i].mean(), ls="--", color="grey", lw=1,
                        label=f"baseline {y_bin[:, i].mean():.2f}")
        axes[i].set_title(f"{cls}")
        axes[i].set_xlabel("recall")
        axes[i].legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("precision")
    fig.suptitle("Figure 10 - Precision-recall curves per class (primary model)", fontsize=12)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "10_precision_recall.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_importance(model, X_test, y_test) -> list[dict]:
    res = permutation_importance(model, X_test, y_test, scoring="f1_macro",
                                 n_repeats=5, random_state=config.RANDOM_STATE,
                                 n_jobs=-1)
    imp = (pd.DataFrame({"feature": X_test.columns,
                         "importance": res.importances_mean,
                         "std": res.importances_std})
           .sort_values("importance", ascending=False).head(15).iloc[::-1])
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(imp["feature"], imp["importance"], xerr=imp["std"],
            color="#00798c", alpha=0.85, error_kw={"elinewidth": 0.8})
    ax.set_xlabel("drop in macro-F1 when the feature is shuffled")
    ax.set_title("Figure 11 - Permutation importance on the hold-out set (top 15)")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "11_permutation_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return imp.iloc[::-1].round(4).to_dict(orient="records")


def plot_learning_curve(model, X_train, y_train) -> None:
    sizes, train_s, val_s = learning_curve(
        model, X_train, y_train, cv=StratifiedKFold(5, shuffle=True,
                                                    random_state=config.RANDOM_STATE),
        train_sizes=np.linspace(0.1, 1.0, 6), scoring="f1_macro", n_jobs=-1)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(sizes, train_s.mean(1), "o-", color="#00798c", label="training macro-F1")
    ax.fill_between(sizes, train_s.mean(1) - train_s.std(1), train_s.mean(1) + train_s.std(1),
                    alpha=0.15, color="#00798c")
    ax.plot(sizes, val_s.mean(1), "s-", color="#d1495b", label="cross-validated macro-F1")
    ax.fill_between(sizes, val_s.mean(1) - val_s.std(1), val_s.mean(1) + val_s.std(1),
                    alpha=0.15, color="#d1495b")
    ax.set_xlabel("training samples")
    ax.set_ylabel("macro-F1")
    ax.set_title("Figure 12 - Learning curve: does more data help?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES / "12_learning_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def paired_tests(cv_results: dict) -> list[dict]:
    primary = config.PRIMARY_MODEL
    if primary not in cv_results:
        return []
    base = np.array(cv_results[primary]["fold_scores"]["f1_macro"])
    out = []
    for name, r in cv_results.items():
        if name in (primary, "dummy_most_frequent"):
            continue
        other = np.array(r["fold_scores"]["f1_macro"])
        t, p = ttest_rel(base, other)
        out.append({
            "comparison": f"{MODEL_LABELS[primary]} vs {MODEL_LABELS[name]}",
            "mean_diff": round(float(np.mean(base - other)), 4),
            "t_stat": round(float(t), 3),
            "p_value": round(float(p), 4),
            "significant_at_0.05": bool(p < 0.05),
        })
    return out


def error_analysis(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Inspect misclassified hold-out students to understand failure modes."""
    pred = pd.Series(model.predict(X_test), index=X_test.index)
    proba = _proba(model, X_test)
    max_conf = proba.max(axis=1)
    frame = X_test.copy()
    frame["actual"] = y_test.values
    frame["predicted"] = pred.values
    frame["correct"] = frame["actual"] == frame["predicted"]
    frame["confidence"] = max_conf

    key_cols = [
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 1st sem (approved)",
        "Tuition fees up to date",
        "Age at enrollment",
        "Admission grade",
    ]

    summary = {
        "total_test": int(len(frame)),
        "total_errors": int((~frame["correct"]).sum()),
        "error_rate": round(float((~frame["correct"]).mean()), 4),
        "mean_conf_correct": round(float(frame.loc[frame["correct"], "confidence"].mean()), 4),
        "mean_conf_error": round(float(frame.loc[~frame["correct"], "confidence"].mean()), 4),
        "confusion_pairs": [],
    }
    for actual in config.TARGET_ORDER:
        for predicted in config.TARGET_ORDER:
            sub = frame[(frame["actual"] == actual) & (frame["predicted"] == predicted)]
            if sub.empty:
                continue
            row = {
                "actual": actual,
                "predicted": predicted,
                "is_error": actual != predicted,
                "count": int(len(sub)),
                "mean_confidence": round(float(sub["confidence"].mean()), 4),
                "feature_means": {c: round(float(sub[c].mean()), 3) for c in key_cols if c in sub.columns},
            }
            summary["confusion_pairs"].append(row)
    return summary


def main() -> dict:
    test_df = pd.read_csv(config.DATA_PROCESSED / "test.csv")
    train_df = pd.read_csv(config.DATA_PROCESSED / "train.csv")
    for c in config.NOMINAL_FEATURES:
        test_df[c] = test_df[c].astype(str)
        train_df[c] = train_df[c].astype(str)

    X_test, y_test = test_df.drop(columns=[config.TARGET]), test_df[config.TARGET]
    X_train, y_train = train_df.drop(columns=[config.TARGET]), train_df[config.TARGET]

    table = evaluate_models(X_test, y_test)
    table.to_csv(config.METRICS_DIR / "comparison_table.csv", index=False)
    print("[G] hold-out comparison")
    print(table.round(4).to_string(index=False))

    models = {n: joblib.load(config.MODELS_DIR / f"{n}.joblib")
              for n in model_specs() if (config.MODELS_DIR / f"{n}.joblib").exists()}
    primary = models[config.PRIMARY_MODEL]

    plot_comparison(table)
    cm_info = plot_confusion(primary, X_test, y_test)
    plot_roc(models, X_test, y_test)
    plot_precision_recall(primary, X_test, y_test)
    importance = plot_importance(primary, X_test, y_test)
    plot_learning_curve(primary, X_train, y_train)

    cv_results = json.loads((config.METRICS_DIR / "cv_results.json").read_text())
    tests = paired_tests(cv_results)
    err_summary = error_analysis(primary, X_test, y_test)

    pred = primary.predict(X_test)
    out = {
        "primary_model": config.PRIMARY_MODEL,
        "test_set": {"n": int(len(y_test)),
                     "share": config.TEST_SIZE,
                     "class_counts": {k: int(v) for k, v
                                      in y_test.value_counts().reindex(config.TARGET_ORDER).items()}},
        "primary_accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "primary_macro_f1": round(float(f1_score(y_test, pred, average="macro")), 4),
        "confusion": cm_info,
        "error_analysis": err_summary,
        "feature_importance": importance,
        "paired_t_tests": tests,
        "comparison": table.round(4).to_dict(orient="records"),
    }
    (config.METRICS_DIR / "test_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"[G] primary={config.PRIMARY_MODEL}  test accuracy={out['primary_accuracy']:.4f}  "
          f"macro-F1={out['primary_macro_f1']:.4f}")
    return out


if __name__ == "__main__":
    main()
