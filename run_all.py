"""Run the complete workflow: A/B/C -> D -> E -> F -> G.

Usage:  python -m run_all
"""
from __future__ import annotations

import time

from src import bi_analysis, config, data_loader, eda, evaluate, fairness, train


def main() -> None:
    t0 = time.time()
    print("=" * 78)
    print("Student dropout / academic-success ML workflow")
    print("=" * 78)

    print("\n--- Part A: data collection & profiling ---")
    data_loader.main()

    print("\n--- Parts B & C: descriptive statistics + visualisation + BI ---")
    df = data_loader.load_raw()
    eda.run(df)
    bi_analysis.main()

    print("\n--- Parts D/E/F: cleaning, split, CV, tuning ---")
    cv = train.main()

    print("\n--- Part G: hold-out evaluation & comparison ---")
    evaluate.main()

    print("\n--- Part H: subgroup fairness audit ---")
    fairness.main()

    best = max((r for k, r in cv.items() if k != "dummy_most_frequent"),
               key=lambda r: r["cv_mean"]["f1_macro"])
    print("\nBest CV configuration:", best["best_params"] or "default")
    print(f"Total runtime: {round(time.time() - t0, 1)} s")
    print(f"Artefacts: {config.METRICS_DIR} | {config.FIGURES} | {config.MODELS_DIR}")


if __name__ == "__main__":
    main()
