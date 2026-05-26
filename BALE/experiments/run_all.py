"""
Run BALE experiments on real downloaded datasets.

Usage:
    pip install -e ..
    python experiments/run_all.py
"""

import os
import time
import yaml

from bale.ale_traditional import compute_all_2d_ale
from bale.bale_core import BALE
from experiments.data.loader import load_dataset
from experiments.models.trainer import train_and_evaluate
from experiments.evaluation.comparison import (
    run_full_comparison,
    print_cross_dataset_summary,
    print_heuristic_comparison,
    print_timing_table,
    save_timings,
)


def run_experiment(dataset_key: str, cfg: dict) -> dict:
    display = cfg["display"]
    task = cfg["task"]
    rs = cfg.get("random_state", 42)
    n_bins = cfg["n_bins"]
    budget_frac = cfg["budget_frac"]

    print("=" * 65)
    print(f"  Experiment: {display}")
    print("=" * 65)

    # 1. Load data
    print(f"\n[1/5] Loading {display}...")
    data = load_dataset(cfg)
    X, y = data["X"], data["y"]
    feature_names = data["feature_names"]
    p = X.shape[1]
    n_pairs = p * (p - 1) // 2
    print(f"  Samples: {X.shape[0]}, Features: {p}, Pairs: {n_pairs}")

    # 2. Train model
    print(f"\n[2/5] Training model...")
    result = train_and_evaluate(
        X, y, cfg["model"],
        train_size=cfg.get("train_size", 0.80),
        random_state=rs,
    )
    model = result["model"]
    metrics = result["metrics"]
    print(f"  Train: {metrics['train_score']:.4f}  Test: {metrics['test_score']:.4f}")

    # 3. Traditional ALE on training set only
    X_train = result["X_train"]
    y_train = result["y_train"]
    print(f"\n[3/5] Traditional ALE on {len(X_train)} training samples...")
    t0 = time.perf_counter()
    trad_results = compute_all_2d_ale(
        model, X_train, n_bins=n_bins, feature_names=feature_names,
    )
    print(f"  Time: {trad_results['total_time']:.2f}s, Pairs: {trad_results['n_total_pairs']}")

    # 4. BALE
    print(f"\n[4/5] BALE (budget={budget_frac:.0%})...")
    bale = BALE(
        model=model, X=X_train, y=y_train, task=task,
        feature_importances=getattr(model, "feature_importances_", None),
        n_bins=n_bins, budget_frac=budget_frac,
        feature_names=feature_names, random_state=rs,
    )
    bale_results = bale.run()
    print(f"  Time: {bale_results['total_time']:.2f}s, "
          f"Eval: {bale_results['pairs_evaluated']}/{bale_results['n_total_pairs']}, "
          f"Mode: {bale_results['acquisition_mode']}")

    # 5. Metrics
    print(f"\n[5/5] Computing metrics...")
    summary = run_full_comparison(
        display, trad_results, bale_results,
        X_train, y_train, model, task, feature_names,
        n_bins=n_bins, random_state=rs,
    )
    summary["train_score"] = metrics["train_score"]
    summary["test_score"] = metrics["test_score"]
    print(f"  Jaccard@3={summary['jaccard@3']:.3f}  Lift@3={summary['lift@3']:.3f}  GP R2={summary['gp_r2']:.4f}")
    print()
    return summary


def main():
    config_path = os.path.join(os.path.dirname(__file__), "config", "datasets.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(results_dir, exist_ok=True)

    summaries = []
    for key, cfg in config["datasets"].items():
        summary = run_experiment(key, cfg)
        summaries.append(summary)

    print_cross_dataset_summary(summaries)
    print_heuristic_comparison(summaries)
    print_timing_table(summaries)
    json_path = save_timings(summaries, results_dir)
    print(f"  Timings saved to: {os.path.abspath(json_path)}")

    return summaries


if __name__ == "__main__":
    main()
