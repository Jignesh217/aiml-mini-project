"""Parts B & C -- descriptive statistics and exploratory visualisation.

Outputs
-------
reports/metrics/descriptive_stats.json   (numbers quoted in the report)
reports/figures/01..06*.png              (figures embedded in the report)
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from . import config
from .data_loader import load_raw

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
PALETTE = dict(config.CLASS_COLORS)

# Columns plotted by each figure, per dataset.  Keeping them in one place is
# what lets the same exploratory code run on UCI #697 and on OULAD.
if config.DATASET == "uci":
    DIST_COLS = ["Admission grade", "Age at enrollment",
                 "Curricular units 1st sem (approved)",
                 "Curricular units 2nd sem (approved)",
                 "Curricular units 1st sem (grade)",
                 "Curricular units 2nd sem (grade)"]
    BOX_COLS = ["Curricular units 2nd sem (approved)",
                "Curricular units 2nd sem (grade)",
                "Admission grade", "Age at enrollment"]
    SCATTER = ("Curricular units 1st sem (approved)",
               "Curricular units 2nd sem (approved)")
    SUBGROUP_SPECS = [
        ("Tuition fees up to date", {0: "fees in arrears", 1: "fees up to date"}),
        ("Scholarship holder", {0: "no scholarship", 1: "scholarship"}),
        ("Debtor", {0: "not a debtor", 1: "debtor"}),
    ]
else:  # OULAD
    DIST_COLS = ["mean_score", "weighted_score", "total_clicks",
                 "active_days", "studied_credits", "submit_rate"]
    BOX_COLS = ["mean_score", "total_clicks", "studied_credits", "active_days"]
    SCATTER = ("total_clicks", "mean_score")
    SUBGROUP_SPECS = [
        ("disability", {0: "no disability", 1: "disability"}),
        ("gender", {"M": "male", "F": "female"}),
        ("highest_education", {}),
    ]


# --------------------------------------------------------------------------
# B. Descriptive statistics
# --------------------------------------------------------------------------
def descriptive_statistics(df: pd.DataFrame) -> dict:
    numeric = [c for c in config.NUMERIC_FEATURES]
    desc = df[numeric].describe().T  # count, mean, std, min, 25%, 50%, 75%, max

    skew = df[numeric].skew()
    kurt = df[numeric].kurtosis()

    # Outlier count by the 1.5 * IQR rule.
    q1, q3 = df[numeric].quantile(0.25), df[numeric].quantile(0.75)
    iqr = q3 - q1
    outliers = ((df[numeric] < q1 - 1.5 * iqr) | (df[numeric] > q3 + 1.5 * iqr)).sum()

    # Correlation of every numeric feature with the ordinal-encoded target.
    y_ord = df[config.TARGET].map({c: i for i, c in enumerate(config.TARGET_ORDER)})
    corr_with_target = (
        df[numeric].corrwith(y_ord).sort_values(key=abs, ascending=False).round(3)
    )

    # Mean of each numeric feature per class.
    grouped = df.groupby(config.TARGET, observed=True)[numeric].mean().round(2)

    # Class-conditional inference tests.
    anova, chi2 = [], []
    for c in numeric:
        groups = [g[c].dropna() for _, g in df.groupby(config.TARGET, observed=True)]
        f, p = stats.f_oneway(*groups)
        anova.append({"feature": c, "F": round(float(f), 2), "p_value": float(p)})
    for c in config.NOMINAL_FEATURES + config.BINARY_FEATURES:
        table = pd.crosstab(df[c], df[config.TARGET])
        chi, p, dof, _ = stats.chi2_contingency(table)
        chi2.append({
            "feature": c, "chi2": round(float(chi), 2), "dof": int(dof), "p_value": float(p),
            "cramers_v": round(float(np.sqrt(chi / (table.values.sum() * (min(table.shape) - 1)))), 3),
        })

    stats_out = {
        "n_rows": int(len(df)),
        "five_number_summary": {
            c: {k: round(float(desc.loc[c, k]), 3)
                for k in ["mean", "std", "min", "25%", "50%", "75%", "max"]}
            for c in numeric
        },
        "skewness": {c: round(float(skew[c]), 3) for c in numeric},
        "kurtosis": {c: round(float(kurt[c]), 3) for c in numeric},
        "iqr_outliers": {c: int(outliers[c]) for c in numeric},
        "correlation_with_target": {c: float(corr_with_target[c]) for c in numeric},
        "class_means": json.loads(grouped.to_json(orient="index")),
        "anova_numeric_vs_target": sorted(anova, key=lambda r: -r["F"]),
        "chi2_categorical_vs_target": sorted(chi2, key=lambda r: -r["chi2"]),
        "target_counts": {k: int(v) for k, v in df[config.TARGET].value_counts().items()},
    }
    (config.METRICS_DIR / "descriptive_stats.json").write_text(json.dumps(stats_out, indent=2))
    return stats_out


# --------------------------------------------------------------------------
# C. Visualisation
# --------------------------------------------------------------------------
def _save(fig, name: str) -> None:
    path = config.FIGURES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    figure -> {path.relative_to(config.ROOT)}")


def plot_target_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = df[config.TARGET].value_counts().reindex(config.TARGET_ORDER)
    sns.barplot(x=counts.index, y=counts.values, ax=axes[0],
                palette=PALETTE, hue=counts.index, legend=False)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + len(df) * 0.005, f"{v}\n({v/len(df):.1%})",
                     ha="center", fontsize=9)
    axes[0].set_title("Class counts (target)")
    axes[0].set_ylabel("students")

    axes[1].pie(counts.values, labels=counts.index, colors=[PALETTE[c] for c in counts.index],
                autopct="%1.1f%%", startangle=90, wedgeprops={"edgecolor": "white"})
    axes[1].set_title("Class share")
    fig.suptitle(f"Figure 1 - Target variable ({len(counts)} classes, imbalanced)",
                 fontsize=12)
    _save(fig, "01_target_distribution.png")


def plot_numeric_distributions(df: pd.DataFrame) -> None:
    cols = DIST_COLS
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, col in zip(axes.ravel(), cols):
        sns.histplot(data=df, x=col, hue=config.TARGET, hue_order=config.TARGET_ORDER,
                     palette=PALETTE, kde=True, element="step", stat="density",
                     common_norm=False, ax=ax, legend=(col == cols[0]))
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("density")
    fig.suptitle("Figure 2 - Distributions of key numeric attributes by outcome", fontsize=12)
    fig.tight_layout()
    _save(fig, "02_numeric_distributions.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric = config.NUMERIC_FEATURES
    y_ord = df[config.TARGET].map({c: i for i, c in enumerate(config.TARGET_ORDER)})
    corr = df[numeric].assign(Target_encoded=y_ord).corr()
    top = corr["Target_encoded"].abs().sort_values(ascending=False).head(14).index
    sub = corr.loc[top, top]

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(sub, dtype=bool), k=1)
    sns.heatmap(sub, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, square=True, cbar_kws={"shrink": .75},
                annot_kws={"size": 7}, ax=ax)
    ax.set_title(f"Figure 3 - Pearson correlation, {len(sub)} attributes most "
                 "correlated with the target")
    _save(fig, "03_correlation_heatmap.png")


def plot_boxplots(df: pd.DataFrame) -> None:
    cols = BOX_COLS
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4.5),
                             squeeze=False)
    for ax, col in zip(axes.ravel(), cols):
        sns.boxplot(data=df, x=config.TARGET, y=col, order=config.TARGET_ORDER,
                    palette=PALETTE, hue=config.TARGET, legend=False, ax=ax)
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Figure 4 - Spread of academic performance by outcome (median, IQR, outliers)",
                 fontsize=12)
    fig.tight_layout()
    _save(fig, "04_boxplots_by_target.png")


def plot_categorical_patterns(df: pd.DataFrame) -> None:
    """Outcome composition within subgroups, using three binary/ordinal flags."""
    specs = SUBGROUP_SPECS
    fig, axes = plt.subplots(1, len(specs), figsize=(5 * len(specs), 4.5),
                             squeeze=False)
    for ax, (col, labels) in zip(axes.ravel(), specs):
        share = (pd.crosstab(df[col], df[config.TARGET], normalize="index")
                 .reindex(columns=config.TARGET_ORDER) * 100)
        share.index = [labels.get(i, str(i)) for i in share.index]
        share.plot(kind="bar", stacked=True, ax=ax,
                   color=[PALETTE[c] for c in config.TARGET_ORDER], width=0.6)
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("% of subgroup")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0, labelsize=8)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Figure 5 - Outcome composition within administrative / financial subgroups",
                 fontsize=12)
    fig.tight_layout()
    _save(fig, "05_categorical_patterns.png")


def plot_performance_scatter(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sample = df.sample(min(1500, len(df)), random_state=config.RANDOM_STATE)
    x_col, y_col = SCATTER
    sns.scatterplot(data=sample, x=x_col, y=y_col,
                    hue=config.TARGET, hue_order=config.TARGET_ORDER, palette=PALETTE,
                    alpha=0.55, s=22, ax=axes[0])
    axes[0].set_title(f"{x_col} vs {y_col} ({len(sample):,} sampled)", fontsize=10)

    if config.DATASET == "uci":
        # Engagement measure: approval ratio of the second semester.
        ratio = df.assign(
            sem2=np.where(df["Curricular units 2nd sem (enrolled)"] > 0,
                          df["Curricular units 2nd sem (approved)"] /
                          df["Curricular units 2nd sem (enrolled)"].replace(0, np.nan), 0),
        )
        sns.kdeplot(data=ratio, x="sem2", hue=config.TARGET,
                    hue_order=config.TARGET_ORDER, palette=PALETTE, fill=True,
                    common_norm=False, alpha=0.35, ax=axes[1])
        axes[1].set_title("Density of semester-2 approval ratio by outcome")
    else:
        sns.kdeplot(data=df, x="submit_rate", hue=config.TARGET,
                    hue_order=config.TARGET_ORDER, palette=PALETTE, fill=True,
                    common_norm=False, alpha=0.35, ax=axes[1])
        axes[1].set_title("Density of assessment submission rate by outcome")
    axes[1].set_xlim(-0.05, 1.05)
    fig.suptitle(f"Figure 6 - {len(config.TARGET_ORDER)} outcomes separate on "
                 "engagement and performance", fontsize=12)
    fig.tight_layout()
    _save(fig, "06_performance_scatter.png")


def run(df: pd.DataFrame) -> dict:
    print("[B] descriptive statistics ...")
    stats_out = descriptive_statistics(df)
    print("[C] visualisations ...")
    plot_target_distribution(df)
    plot_numeric_distributions(df)
    plot_correlation_heatmap(df)
    plot_boxplots(df)
    plot_categorical_patterns(df)
    plot_performance_scatter(df)
    return stats_out


if __name__ == "__main__":
    run(load_raw())
