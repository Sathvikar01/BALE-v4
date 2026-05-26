"""Random and heuristic baselines for Jaccard comparison."""

import numpy as np
from typing import Callable, Dict, List, Any

from bale.utils import all_pairs, compute_pairwise_mi
from bale.ale_traditional import compute_ale_1d


def random_baseline_jaccard(
    trad_results: Dict[str, Any],
    n_eval: int,
    k_values: List[int] = [3, 5],
    n_trials: int = 20,
    random_state: int = 0,
) -> Dict[str, float]:
    trad_strengths = trad_results["strengths"]
    trad_ranked = sorted(trad_strengths.items(), key=lambda x: -x[1])
    all_pairs_list = list(trad_strengths.keys())
    n_total = len(all_pairs_list)
    n_eval = min(n_eval, n_total)

    accum = {k: 0.0 for k in k_values}
    for trial in range(n_trials):
        rng = np.random.RandomState(random_state + trial)
        chosen_idx = rng.choice(n_total, size=n_eval, replace=False)
        chosen_pairs = [all_pairs_list[i] for i in chosen_idx]
        chosen_ranked = sorted(chosen_pairs, key=lambda p: -trad_strengths[p])
        for k in k_values:
            trad_topk = set(p for p, _ in trad_ranked[:k])
            rand_topk = set(chosen_ranked[:k])
            union = trad_topk | rand_topk
            accum[k] += len(trad_topk & rand_topk) / len(union) if union else 0.0
    return {f"random_jaccard@{k}": accum[k] / n_trials for k in k_values}


def heuristic_baseline_jaccard(
    trad_results: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    model: Callable,
    n_eval: int,
    k_values: List[int] = [3, 5],
    task: str = "regression",
    n_bins: int = 15,
    random_state: int = 42,
) -> Dict[str, Dict[str, float]]:
    trad_strengths = trad_results["strengths"]
    trad_ranked = sorted(trad_strengths.items(), key=lambda x: -x[1])
    p = X.shape[1]
    pairs = all_pairs(p)
    n_eval = min(n_eval, len(pairs))

    corr_matrix = np.corrcoef(X, rowvar=False)
    mi_matrix = compute_pairwise_mi(X, y, task=task, random_state=random_state)

    rf_imp = getattr(model, "feature_importances_", None)
    if rf_imp is None:
        rf_imp = np.ones(p) / p

    ale_1d_var = np.zeros(p)
    for feat in range(p):
        res_1d = compute_ale_1d(model, X, feat, n_bins=n_bins)
        ale_1d_var[feat] = float(np.var(res_1d["ale"]))

    pair_scores = {"Corr": {}, "MI": {}, "RF-Imp": {}, "1D-ALE": {}}
    for (i, j) in pairs:
        pair_scores["Corr"][(i, j)] = abs(corr_matrix[i, j])
        pair_scores["MI"][(i, j)] = mi_matrix[i, j]
        pair_scores["RF-Imp"][(i, j)] = rf_imp[i] * rf_imp[j]
        pair_scores["1D-ALE"][(i, j)] = ale_1d_var[i] * ale_1d_var[j]

    results = {}
    for baseline_name, scores in pair_scores.items():
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        chosen_pairs = [p for p, _ in ranked[:n_eval]]
        chosen_ranked = sorted(chosen_pairs, key=lambda p: -trad_strengths[p])
        metrics = {}
        for k in k_values:
            trad_topk = set(p for p, _ in trad_ranked[:k])
            baseline_topk = set(chosen_ranked[:k])
            union = trad_topk | baseline_topk
            jaccard = len(trad_topk & baseline_topk) / len(union) if union else 0.0
            metrics[f"jaccard@{k}"] = jaccard
        results[baseline_name] = metrics
    return results
