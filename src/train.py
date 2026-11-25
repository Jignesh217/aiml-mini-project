"""Part E (split + CV) and Part F (training + hyper-parameter tuning).

Run order
---------
1. clean + (row-wise) feature engineering
2. stratified 80/20 hold-out -- the test partition is written to disk and is
   *not* used again until evaluation.py
3. stratified 5-fold CV on the training partition only
4. randomised hyper-parameter search, refitting each candidate with the same
   CV splitter and scoring it on macro-F1
5. export every tuned pipeline + all CV numbers
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import loguniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_validate, learning_curve,
    train_test_split, validation_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from . import config
from .data_loader import load_raw
from .preprocess import build_model_pipeline, clean

sns.set_theme(style="whitegrid", context="notebook")


# --------------------------------------------------------------------------
# Model zoo: estimator + search space + whether standardisation is needed
# --------------------------------------------------------------------------
def model_specs() -> dict:
    return {
        "dummy_most_frequent": {
            "factory": lambda: DummyClassifier(strategy="most_frequent"),
            "params": None,
            "scale": False,
            "n_iter": 0,
        },
        "logistic_regression": {
            "factory": lambda: LogisticRegression(max_iter=3000, class_weight="balanced",
                                                  random_state=config.RANDOM_STATE),
            # lbfgs + L2 is the default configuration: only the inverse
            # regularisation strength C is searched.
            "params": {"clf__C": loguniform(1e-3, 1e2)},
            "scale": True,
            "n_iter": 20,
        },
        "knn": {
            "factory": lambda: KNeighborsClassifier(),
            "params": {
                "clf__n_neighbors": list(range(3, 42, 2)),
                "clf__weights": ["uniform", "distance"],
                "clf__p": [1, 2],
            },
            "scale": True,
            "n_iter": 15,
        },
        "svm_rbf": {
            # probability=True adds Platt scaling so the SVM exposes
            # predict_proba, which the ROC-AUC scorer and the API need.
            "factory": lambda: SVC(kernel="rbf", probability=True,
                                   class_weight="balanced",
                                   random_state=config.RANDOM_STATE),
            "params": {
                "clf__C": loguniform(1e-1, 1e3),
                "clf__gamma": loguniform(1e-4, 1e0),
            },
            "scale": True,
            "n_iter": 10,
        },
        "random_forest": {
            "factory": lambda: RandomForestClassifier(
                n_estimators=400, class_weight="balanced_subsample",
                random_state=config.RANDOM_STATE, n_jobs=-1),
            "params": {
                "clf__n_estimators": [300, 500, 800],
                "clf__max_depth": [None, 8, 12, 16, 24],
                "clf__min_samples_leaf": [1, 2, 4, 8],
                "clf__max_features": ["sqrt", "log2", 0.3],
            },
            "scale": False,
            "n_iter": 25,
        },
        "gradient_boosting": {
            "factory": lambda: HistGradientBoostingClassifier(
                # internal early stopping keeps the search tractable and is
                # itself a regulariser (stops when validation loss plateaus)
                early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=20, random_state=config.RANDOM_STATE),
            "params": {
                "clf__learning_rate": [0.05, 0.1, 0.2],
                "clf__max_iter": [200, 400],
                "clf__max_leaf_nodes": [15, 31, 63],
                "clf__min_samples_leaf": [10, 20, 40],
                "clf__l2_regularization": [0.0, 0.1, 1.0],
            },
            "scale": False,
            "n_iter": 12,
        },
    }


def split_data(df: pd.DataFrame):
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE,
                            stratify=y, random_state=config.RANDOM_STATE)


def fold_scores(estimator, X, y, cv) -> dict:
    """Per-fold scores of a fitted pipeline, used for stability + paired t-tests."""
    res = cross_validate(estimator, X, y, cv=cv, scoring=config.SCORING, n_jobs=1)
    return {k.replace("test_", ""): [round(float(v), 4) for v in res[k]]
            for k in res if k.startswith("test_")}


def plot_cv_stability(cv_results: dict) -> None:
    rows = [(name, s) for name, r in cv_results.items()
            for s in r["fold_scores"]["f1_macro"] if name != "dummy_most_frequent"]
    data = pd.DataFrame(rows, columns=["model", "f1_macro"])
    order = data.groupby("model")["f1_macro"].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(data=data, x="model", y="f1_macro", order=order,
                palette="viridis", hue="model", legend=False, ax=ax)
    sns.stripplot(data=data, x="model", y="f1_macro", order=order,
                  color="black", size=4, alpha=0.6, ax=ax)
    ax.set_title("Figure 13 - Fold-to-fold stability of macro-F1 (5-fold CV on training set)")
    ax.set_ylabel("macro-F1 per fold")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "13_cv_fold_stability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_validation_curve(best_rf, X_train, y_train, cv) -> None:
    depths = [2, 4, 6, 8, 12, 16, 24]
    train_scores, val_scores = validation_curve(
        best_rf, X_train, y_train, param_name="clf__max_depth", param_range=depths,
        cv=cv, scoring="f1_macro", n_jobs=-1)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(depths, train_scores.mean(1), "o-", label="training macro-F1", color="#00798c")
    ax.fill_between(depths, train_scores.mean(1) - train_scores.std(1),
                    train_scores.mean(1) + train_scores.std(1), alpha=0.15, color="#00798c")
    ax.plot(depths, val_scores.mean(1), "s-", label="5-fold CV macro-F1", color="#d1495b")
    ax.fill_between(depths, val_scores.mean(1) - val_scores.std(1),
                    val_scores.mean(1) + val_scores.std(1), alpha=0.15, color="#d1495b")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("macro-F1")
    ax.set_title("Figure 14 - Validation curve: tree depth vs bias-variance trade-off")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES / "14_validation_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(only: list[str] | None = None) -> dict:
    """Train (and tune) every model, or only the models named in ``only``.

    Results already present in ``cv_results.json`` are preserved, so an
    interrupted run can be resumed without re-searching finished models.
    """
    t0 = time.time()
    print("[E] loading + cleaning ...")
    df = clean(load_raw())
    print(f"    modelling frame: {df.shape}")

    X_train, X_test, y_train, y_test = split_data(df)
    # persist the exact partitions so every later stage is reproducible
    train_out = X_train.assign(**{config.TARGET: y_train})
    test_out = X_test.assign(**{config.TARGET: y_test})
    train_out.to_csv(config.DATA_PROCESSED / "train.csv", index=False)
    test_out.to_csv(config.DATA_PROCESSED / "test.csv", index=False)
    print(f"    train {X_train.shape} / test {X_test.shape} "
          f"(stratified, seed={config.RANDOM_STATE})")

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)

    specs = model_specs()
    cv_path = config.METRICS_DIR / "cv_results.json"
    cv_results: dict = json.loads(cv_path.read_text()) if cv_path.exists() else {}

    for i, (name, spec) in enumerate(specs.items(), start=1):
        if only and name not in only:
            continue
        t = time.time()
        pipe = build_model_pipeline(spec["factory"](), scale=spec["scale"])
        if spec["params"]:
            search = RandomizedSearchCV(
                pipe, spec["params"], n_iter=spec["n_iter"], cv=cv,
                scoring=config.PRIMARY_METRIC, refit=True,
                random_state=config.RANDOM_STATE, n_jobs=-1, verbose=0,
            )
            search.fit(X_train, y_train)
            best = search.best_estimator_
            best_params = {k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
                           for k, v in search.best_params_.items()}
            search_score = round(float(search.best_score_), 4)
        else:
            pipe.fit(X_train, y_train)
            best, best_params, search_score = pipe, {}, None

        scores = fold_scores(best, X_train, y_train, cv)
        cv_results[name] = {
            "best_params": best_params,
            "best_cv_macro_f1": search_score,
            "cv_mean": {m: round(float(np.mean(v)), 4) for m, v in scores.items()},
            "cv_std": {m: round(float(np.std(v)), 4) for m, v in scores.items()},
            "fold_scores": scores,
            "fit_seconds": round(time.time() - t, 1),
        }
        joblib.dump(best, config.MODELS_DIR / f"{name}.joblib")
        print(f"    [{i}/{len(specs)}] {name:22s} cv macro-F1 "
              f"{cv_results[name]['cv_mean']['f1_macro']:.4f} "
              f"+/- {cv_results[name]['cv_std']['f1_macro']:.4f} "
              f"({cv_results[name]['fit_seconds']}s)")
        # keep RandomForest for the validation curve regardless of allocation
        if name == "random_forest":
            plot_validation_curve(best, X_train, y_train, cv)

    cv_path.write_text(json.dumps(cv_results, indent=2))
    plot_cv_stability(cv_results)

    print(f"[F] done in {round(time.time() - t0, 1)}s; primary model = {config.PRIMARY_MODEL}")
    return cv_results


if __name__ == "__main__":
    import sys

    main(sys.argv[1:] or None)
