"""
Traditional 1D and 2D ALE implementation from scratch.

No dependency on alibi or PyALE. Follows the original Apley & Zhu (2020)
algorithm for Accumulated Local Effects.

The 2D implementation is fully vectorized: it makes exactly 4 batch
predict() calls per feature pair (one per corner), regardless of the
number of bins.
"""

import time
import numpy as np
from typing import Callable, Dict, Any, List, Optional, Tuple, Union

from bale.utils import quantile_bins, assign_bins, interaction_strength, all_pairs


# ---------------------------------------------------------------------------
# 1D ALE (vectorized: 2 predict calls total)
# ---------------------------------------------------------------------------

def compute_ale_1d(
    model: Callable[..., Any],
    X: np.ndarray,
    feature: int,
    n_bins: int = 20,
) -> Dict[str, Any]:
    """Compute the 1D ALE for a single feature."""
    edges = quantile_bins(X[:, feature], n_bins)
    n_edges = len(edges)
    if n_edges < 3:
        return {
            "edges": edges,
            "ale": np.zeros(max(n_edges - 1, 1)),
            "feature": feature,
        }

    n_intervals = n_edges - 1
    bin_idx = assign_bins(X[:, feature], edges)  # 1-indexed

    # Build two copies: lo-edge and hi-edge replacements for all observations
    X_lo = X.copy()
    X_hi = X.copy()
    X_lo[:, feature] = edges[bin_idx - 1]
    X_hi[:, feature] = edges[bin_idx]

    # Two batch predictions
    preds_hi = model.predict(X_hi)
    preds_lo = model.predict(X_lo)
    deltas = preds_hi - preds_lo

    # Aggregate per bin
    effects = np.zeros(n_intervals)
    counts = np.zeros(n_intervals)
    for k in range(1, n_intervals + 1):
        mask = bin_idx == k
        n_k = mask.sum()
        if n_k > 0:
            effects[k - 1] = deltas[mask].mean()
            counts[k - 1] = n_k

    ale = np.cumsum(effects)
    total = counts.sum()
    if total > 0:
        ale -= np.sum(ale * counts) / total

    return {"edges": edges, "ale": ale, "feature": feature}


# ---------------------------------------------------------------------------
# 2D ALE (vectorized: 4 predict calls total)
# ---------------------------------------------------------------------------

def compute_ale_2d(
    model: Callable[..., Any],
    X: np.ndarray,
    feature_i: int,
    feature_j: int,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute the 2D ALE interaction surface for two features.

    Fully vectorized: exactly 4 model.predict() calls regardless of n_bins.
    """
    t0 = time.perf_counter()

    edges_i = quantile_bins(X[:, feature_i], n_bins)
    edges_j = quantile_bins(X[:, feature_j], n_bins)

    ni = len(edges_i) - 1
    nj = len(edges_j) - 1

    if ni < 1 or nj < 1:
        elapsed = time.perf_counter() - t0
        surface = np.zeros((max(ni, 1), max(nj, 1)))
        return {
            "edges_i": edges_i,
            "edges_j": edges_j,
            "ale_surface": surface,
            "feature_i": feature_i,
            "feature_j": feature_j,
            "interaction_strength": 0.0,
            "time": elapsed,
        }

    bin_i = assign_bins(X[:, feature_i], edges_i)  # 1-indexed, shape (n,)
    bin_j = assign_bins(X[:, feature_j], edges_j)  # 1-indexed, shape (n,)

    # Build 4 corner versions of X (batch, no loops)
    X_hh = X.copy()
    X_hh[:, feature_i] = edges_i[bin_i]        # hi edge of bin_i
    X_hh[:, feature_j] = edges_j[bin_j]        # hi edge of bin_j

    X_lh = X.copy()
    X_lh[:, feature_i] = edges_i[bin_i - 1]    # lo edge of bin_i
    X_lh[:, feature_j] = edges_j[bin_j]        # hi edge of bin_j

    X_hl = X.copy()
    X_hl[:, feature_i] = edges_i[bin_i]        # hi edge of bin_i
    X_hl[:, feature_j] = edges_j[bin_j - 1]    # lo edge of bin_j

    X_ll = X.copy()
    X_ll[:, feature_i] = edges_i[bin_i - 1]    # lo edge of bin_i
    X_ll[:, feature_j] = edges_j[bin_j - 1]    # lo edge of bin_j

    # 4 batch predictions (the only expensive calls)
    pred_hh = model.predict(X_hh)
    pred_lh = model.predict(X_lh)
    pred_hl = model.predict(X_hl)
    pred_ll = model.predict(X_ll)

    # Second-order finite differences per observation
    deltas = pred_hh - pred_lh - pred_hl + pred_ll

    # Aggregate into (ni, nj) grid using np.add.at for speed
    effects = np.zeros((ni, nj))
    counts = np.zeros((ni, nj))

    # Convert to 0-indexed for grid placement
    gi = bin_i - 1  # shape (n,)
    gj = bin_j - 1  # shape (n,)

    np.add.at(effects, (gi, gj), deltas)
    np.add.at(counts, (gi, gj), 1)

    # Average effects per cell
    nonzero = counts > 0
    effects[nonzero] /= counts[nonzero]

    # Accumulate along axis 0, then axis 1
    ale_surface = np.cumsum(np.cumsum(effects, axis=0), axis=1)

    # Centre the surface
    total = counts.sum()
    if total > 0:
        ale_surface -= np.sum(ale_surface * counts) / total

    elapsed = time.perf_counter() - t0
    strength = interaction_strength(ale_surface)

    return {
        "edges_i": edges_i,
        "edges_j": edges_j,
        "ale_surface": ale_surface,
        "feature_i": feature_i,
        "feature_j": feature_j,
        "interaction_strength": strength,
        "time": elapsed,
    }


# ---------------------------------------------------------------------------
# Exhaustive 2D ALE for all pairs
# ---------------------------------------------------------------------------

def compute_all_2d_ale(
    model: Callable[..., Any],
    X: np.ndarray,
    n_bins: int = 15,
    feature_names: Optional[list] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Compute exhaustive 2D ALE for all C(p,2) feature pairs.

    This is the full-information baseline: every pair is evaluated with the
    same 2D ALE routine used by BALE and ALE-Rand.
    """
    p = X.shape[1]
    pairs = all_pairs(p)

    if feature_names is None:
        feature_names = [f"x{k}" for k in range(p)]

    results = {}
    strengths = {}
    evaluation_order = []
    times = []
    cumulative_max_strength = []
    current_max = -np.inf
    t_start = time.perf_counter()

    for i, j in pairs:
        res = compute_ale_2d(model, X, i, j, n_bins=n_bins)
        results[(i, j)] = res
        strengths[(i, j)] = res["interaction_strength"]
        evaluation_order.append((i, j))
        times.append(res["time"])
        current_max = max(current_max, res["interaction_strength"])
        cumulative_max_strength.append(current_max)

    total_time = time.perf_counter() - t_start
    ranked = sorted(strengths.items(), key=lambda x: -x[1])
    top_pairs = [pair for pair, _ in ranked[:top_k]]

    return {
        "evaluated": results,
        "results": results,
        "strengths": strengths,
        "scores": strengths,
        "total_time": total_time,
        "pairs": pairs,
        "all_pairs": pairs,
        "evaluation_order": evaluation_order,
        "times": times,
        "budget": len(pairs),
        "n_total_pairs": len(pairs),
        "pairs_evaluated": len(pairs),
        "cumulative_max_strength": cumulative_max_strength,
        "converged": True,
        "gp_mu": None,
        "gp_sigma": None,
        "acquisition_mode": "Full-Enumeration",
        "loo_r2": None,
        "selected_kernel": None,
        "top_pairs": top_pairs,
        "top_k": top_k,
        "method": "Full-2D-ALE",
        "feature_names": feature_names,
    }


def run_full_2d_ale(
    model: Callable[..., Any],
    X: np.ndarray,
    n_bins: int = 15,
    feature_names: Optional[list] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Run exhaustive 2D ALE as a first-class comparison baseline."""
    return compute_all_2d_ale(
        model=model,
        X=X,
        n_bins=n_bins,
        feature_names=feature_names,
        top_k=top_k,
    )


def full_2d_ale(
    model: Callable[..., Any],
    X: np.ndarray,
    n_bins: int = 15,
    top_k: int = 3,
) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float]]:
    """Return top-k pairs and scores from the exhaustive 2D ALE baseline."""
    results = run_full_2d_ale(
        model=model,
        X=X,
        n_bins=n_bins,
        top_k=top_k,
    )
    return results["top_pairs"], results["scores"]
