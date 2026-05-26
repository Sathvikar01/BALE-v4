"""Evaluation metrics for BALE vs traditional ALE comparison."""

from typing import Dict, List, Tuple, Any


def compute_jaccard(
    bale_strengths: Dict[Tuple[int, int], float],
    trad_strengths: Dict[Tuple[int, int], float],
    k_values: List[int] = [3, 5],
) -> Dict[str, float]:
    trad_ranked = sorted(trad_strengths.items(), key=lambda x: -x[1])
    bale_ranked = sorted(bale_strengths.items(), key=lambda x: -x[1])

    results = {}
    for k in k_values:
        trad_topk = set(p for p, _ in trad_ranked[:k])
        bale_topk = set(p for p, _ in bale_ranked[:k])
        union = trad_topk | bale_topk
        jaccard = len(trad_topk & bale_topk) / len(union) if union else 0.0
        results[f"jaccard@{k}"] = jaccard
        results[f"trad_top{k}"] = [(p, s) for p, s in trad_ranked[:k]]
        results[f"bale_top{k}"] = [(p, s) for p, s in bale_ranked[:k]]
    return results


def compute_gp_r2(
    bale_results: Dict[str, Any],
    trad_strengths: Dict[Tuple[int, int], float],
) -> float:
    import numpy as np
    pairs = bale_results["all_pairs"]
    gp_mu = bale_results["gp_mu"]
    if gp_mu is None:
        return 0.0

    y_true, y_pred = [], []
    for idx, pair in enumerate(pairs):
        if pair in trad_strengths:
            y_true.append(trad_strengths[pair])
            y_pred.append(gp_mu[idx])

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    if len(y_true) < 2:
        return 0.0
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-15:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def compute_lift(bale_jaccard: float, random_jaccard: float) -> float:
    if random_jaccard >= 1.0:
        return 0.0
    return max(0.0, (bale_jaccard - random_jaccard) / (1.0 - random_jaccard))


def compare_results(
    trad_results: Dict[str, Any],
    bale_results: Dict[str, Any],
    k_values: List[int] = [3, 5],
) -> Dict[str, Any]:
    trad_strengths = trad_results["strengths"]
    bale_strengths = bale_results["strengths"]
    trad_ranked = sorted(trad_strengths.items(), key=lambda x: -x[1])
    bale_ranked = sorted(bale_strengths.items(), key=lambda x: -x[1])

    metrics = {}
    for k in k_values:
        trad_topk = set(p for p, _ in trad_ranked[:k])
        bale_topk = set(p for p, _ in bale_ranked[:k])
        union = trad_topk | bale_topk
        jaccard = len(trad_topk & bale_topk) / len(union) if union else 0.0
        metrics[f"jaccard@{k}"] = jaccard
        metrics[f"trad_top{k}"] = [(p, s) for p, s in trad_ranked[:k]]
        metrics[f"bale_top{k}"] = [(p, s) for p, s in bale_ranked[:k]]

    metrics["trad_total_time"] = trad_results["total_time"]
    metrics["bale_total_time"] = bale_results["total_time"]
    metrics["time_ratio"] = bale_results["total_time"] / max(trad_results["total_time"], 1e-9)

    top1_pair = trad_ranked[0][0] if trad_ranked else None
    metrics["top1_pair"] = top1_pair
    if top1_pair and top1_pair in bale_results["strengths"]:
        order = bale_results["evaluation_order"]
        idx = order.index(top1_pair)
        metrics["bale_steps_to_top1"] = idx + 1
        metrics["bale_time_to_top1"] = sum(bale_results["times"][: idx + 1])
    else:
        metrics["bale_steps_to_top1"] = None
        metrics["bale_time_to_top1"] = None

    trad_top3 = set(p for p, _ in trad_ranked[:3])
    found = set()
    metrics["bale_steps_to_top3"] = None
    for step_idx, pair in enumerate(bale_results["evaluation_order"]):
        if pair in trad_top3:
            found.add(pair)
        if found == trad_top3:
            metrics["bale_steps_to_top3"] = step_idx + 1
            break

    # Post-hoc Jaccard: uses GP-predicted strengths for unevaluated pairs
    if "posthoc_strengths" in bale_results:
        ph_strengths = bale_results["posthoc_strengths"]
        ph_ranked = sorted(ph_strengths.items(), key=lambda x: -x[1])
        for k in k_values:
            trad_topk = set(p for p, _ in trad_ranked[:k])
            ph_topk = set(p for p, _ in ph_ranked[:k])
            union = trad_topk | ph_topk
            ph_j = len(trad_topk & ph_topk) / len(union) if union else 0.0
            metrics[f"jaccard_ph@{k}"] = ph_j

    metrics["trad_pairs_evaluated"] = trad_results["n_total_pairs"]
    metrics["bale_pairs_evaluated"] = bale_results["pairs_evaluated"]
    metrics["pairs_ratio"] = bale_results["pairs_evaluated"] / max(trad_results["n_total_pairs"], 1)
    return metrics
