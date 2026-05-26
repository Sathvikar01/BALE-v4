"""Cross-dataset summary tables."""

import os
import json
import platform
from typing import Dict, List, Any

from experiments.evaluation.baselines import random_baseline_jaccard, heuristic_baseline_jaccard
from experiments.evaluation.metrics import compare_results, compute_gp_r2, compute_lift


def run_full_comparison(
    dataset_name: str,
    trad_results: Dict[str, Any],
    bale_results: Dict[str, Any],
    X: Any,
    y: Any,
    model: Any,
    task: str,
    feature_names: List[str],
    n_bins: int = 15,
    random_state: int = 42,
) -> Dict[str, Any]:
    metrics = compare_results(trad_results, bale_results, k_values=[3, 5])
    gp_r2 = compute_gp_r2(bale_results, trad_results["strengths"])

    rand_metrics = random_baseline_jaccard(
        trad_results, n_eval=bale_results["pairs_evaluated"],
        k_values=[3, 5], n_trials=20, random_state=0,
    )
    lift_3 = compute_lift(metrics["jaccard@3"], rand_metrics["random_jaccard@3"])
    lift_5 = compute_lift(metrics["jaccard@5"], rand_metrics["random_jaccard@5"])

    heuristic_results = heuristic_baseline_jaccard(
        trad_results, X=X, y=y, model=model,
        n_eval=bale_results["pairs_evaluated"],
        k_values=[3, 5], task=task, n_bins=n_bins,
        random_state=random_state,
    )

    ph_3 = metrics.get("jaccard_ph@3", metrics["jaccard@3"])
    ph_5 = metrics.get("jaccard_ph@5", metrics["jaccard@5"])
    ph_lift_3 = compute_lift(ph_3, rand_metrics["random_jaccard@3"])
    ph_lift_5 = compute_lift(ph_5, rand_metrics["random_jaccard@5"])

    return {
        "dataset": dataset_name,
        "task": task,
        "jaccard@3": metrics["jaccard@3"],
        "jaccard@5": metrics["jaccard@5"],
        "jaccard_ph@3": ph_3,
        "jaccard_ph@5": ph_5,
        "random_jaccard@3": rand_metrics["random_jaccard@3"],
        "random_jaccard@5": rand_metrics["random_jaccard@5"],
        "lift@3": lift_3,
        "lift@5": lift_5,
        "lift_ph@3": ph_lift_3,
        "lift_ph@5": ph_lift_5,
        "gp_r2": gp_r2,
        "trad_time": trad_results["total_time"],
        "bale_time": bale_results["total_time"],
        "time_ratio": metrics["time_ratio"],
        "pairs_evaluated": bale_results["pairs_evaluated"],
        "total_pairs": bale_results["n_total_pairs"],
        "heuristic_results": heuristic_results,
    }


def save_timings(summaries: List[Dict], results_dir: str) -> str:
    os.makedirs(results_dir, exist_ok=True)
    timings = {}
    for s in summaries:
        key = s["dataset"].lower().replace(" ", "_").replace("(", "").replace(")", "")
        timings[key] = {
            "trad_time": round(s["trad_time"], 4),
            "bale_time": round(s["bale_time"], 4),
            "pairs_total": s["total_pairs"],
            "pairs_evaluated": s["pairs_evaluated"],
        }
    json_path = os.path.join(results_dir, "verified_timings.json")
    with open(json_path, "w") as f:
        json.dump(timings, f, indent=2)
    return json_path


def print_cross_dataset_summary(summaries: List[Dict]):
    print()
    print("=" * 110)
    print("  FINAL SUMMARY TABLE — BALE vs Traditional ALE  [J@3 / PH-J@3 / Lift@3 / GP-R2 / Ratio]")
    print("=" * 130)
    print()

    header = (
        f"  {'Dataset':<24s}"
        f"{'Task':>6s}"
        f"{'J@3':>7s}"
        f"{'PH-J3':>7s}"
        f"{'J@5':>7s}"
        f"{'Rnd@3':>7s}"
        f"{'Lift@3':>8s}"
        f"{'GP R2':>8s}"
        f"{'Ratio':>7s}"
    )
    print(header)
    print("  " + "-" * 87)

    for s in summaries:
        task_short = "CLS" if s["task"] == "classification" else "REG"
        row = (
            f"  {s['dataset']:<24s}"
            f"{task_short:>6s}"
            f"{s['jaccard@3']:>7.3f}"
            f"{s.get('jaccard_ph@3', s['jaccard@3']):>7.3f}"
            f"{s['jaccard@5']:>7.3f}"
            f"{s['random_jaccard@3']:>7.3f}"
            f"{s['lift@3']:>8.3f}"
            f"{s['gp_r2']:>8.4f}"
            f"{s['time_ratio']:>6.1%}"
        )
        print(row)

    print("  " + "-" * 87)
    n = len(summaries)
    for label in ["jaccard@3", "jaccard_ph@3", "jaccard@5", "lift@3", "lift_ph@3", "gp_r2"]:
        if label in summaries[0]:
            avg = sum(s[label] for s in summaries) / n
            print(f"  Average {label:<22s} {avg:.4f}")
    avg_ratio = sum(s["time_ratio"] for s in summaries) / n
    print(f"  Average time_ratio          {avg_ratio:.1%}")
    print("=" * 130)


def print_heuristic_comparison(summaries: List[Dict]):
    print()
    print("=" * 135)
    print("  BALE vs HEURISTIC BASELINES — Jaccard@3 / Jaccard@5 / Lift@3")
    print("=" * 135)
    methods = ["BALE", "Random", "Corr", "MI", "RF-Imp", "1D-ALE"]
    hdr = f"  {'Dataset':<24s}"
    for m in methods:
        hdr += f"{m:>18s}"
    print(hdr)
    print("  " + "-" * (24 + 18 * len(methods)))
    for s in summaries:
        t = "C" if s["task"] == "classification" else "R"
        row = f"  {s['dataset']:<22s}{t}"

        b = f"{s['jaccard@3']:.3f}/{s['jaccard@5']:.3f}/{s['lift@3']:.3f}"
        row += f"{b:>18s}"

        r = f"{s['random_jaccard@3']:.3f}/---/---"
        row += f"{r:>18s}"

        for bl in ["Corr", "MI", "RF-Imp", "1D-ALE"]:
            hr = s["heuristic_results"][bl]
            l3 = compute_lift(hr["jaccard@3"], s["random_jaccard@3"])
            h = f"{hr['jaccard@3']:.3f}/{hr['jaccard@5']:.3f}/{l3:.3f}"
            row += f"{h:>18s}"
        print(row)
    print("=" * 135)


def print_timing_table(summaries: List[Dict]):
    print()
    print("=" * 90)
    print("  TIMING TABLE")
    print("=" * 90)
    print()

    header = f"  {'Dataset':<28s}{'Pairs':>8s}{'Trad (s)':>10s}{'BALE (s)':>10s}{'Eval.':>8s}{'Speedup':>10s}"
    print(header)
    print("  " + "-" * 74)
    speedups = []
    for s in summaries:
        speedup = s["trad_time"] / max(s["bale_time"], 1e-9)
        speedups.append(speedup)
        row = (f"  {s['dataset']:<28s}{s['total_pairs']:>8d}"
               f"{s['trad_time']:>10.3f}{s['bale_time']:>10.3f}"
               f"{s['pairs_evaluated']:>8d}{speedup:>9.2f}x")
        print(row)
    print("  " + "-" * 74)
    avg = sum(speedups) / len(speedups) if speedups else 0
    print(f"  {'Average':<28s}{'':>8s}{'':>10s}{'':>10s}{'':>8s}{avg:>9.2f}x")
    print(f"  Platform: {platform.processor() or 'Unknown'}, Python {platform.python_version()}")
    print("=" * 90)
    print()
