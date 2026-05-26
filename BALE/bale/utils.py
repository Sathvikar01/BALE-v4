"""
Utility functions for ALE computation.

Provides binning, accumulation helpers, and interaction strength scoring.
"""

import itertools
import numpy as np
from typing import Tuple, List, Optional


def quantile_bins(x: np.ndarray, n_bins: int = 20) -> np.ndarray:
    """Compute quantile-based bin edges for a feature.

    Parameters
    ----------
    x : array of shape (n_samples,)
        Feature values.
    n_bins : int
        Desired number of bins.

    Returns
    -------
    edges : array of shape (n_edges,)
        Unique bin edge values based on quantiles.
    """
    percentiles = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(x, percentiles)
    edges = np.unique(edges)
    return edges


def assign_bins(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Assign observations to bins defined by edges.

    Parameters
    ----------
    x : array of shape (n_samples,)
    edges : array of shape (n_edges,)

    Returns
    -------
    bin_indices : array of shape (n_samples,)
        Bin index for each observation (1-indexed, capped to n_bins).
    """
    bin_idx = np.searchsorted(edges, x, side="right")
    bin_idx = np.clip(bin_idx, 1, len(edges) - 1)
    return bin_idx


def interaction_strength(ale_surface: np.ndarray) -> float:
    """Compute a scalar summary of 2D ALE interaction strength.

    Uses the variance of the ALE surface as the measure.

    Parameters
    ----------
    ale_surface : 2D array
        The accumulated local effect surface.

    Returns
    -------
    strength : float
        Variance of the surface (ignoring NaN cells).
    """
    valid = ale_surface[~np.isnan(ale_surface)]
    if len(valid) == 0:
        return 0.0
    return float(np.var(valid))


def encode_pair(
    i: int,
    j: int,
    X: np.ndarray,
    feature_importances: Optional[np.ndarray] = None,
    mi_scores: Optional[np.ndarray] = None,
    ale_1d_variances: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Encode a feature pair as a 12D descriptor for the GP surrogate.

    Base 8 features: [var_i, var_j, |corr_ij|, MI(i,j), rf_imp_i, rf_imp_j,
                      ale1d_var_i, ale1d_var_j]
    Added 4 features (v4): joint importance product, correlation × ALE,
                           scale difference, MI × importance sum.

    Parameters
    ----------
    i, j : int
        Feature column indices.
    X : array of shape (n_samples, n_features)
        Training data.
    feature_importances : array of shape (n_features,) or None
        RF feature_importances_. Falls back to 0 if not provided.
    mi_scores : array of shape (n_features, n_features) or None
        Precomputed pairwise MI matrix. Falls back to 0 if not provided.
    ale_1d_variances : array of shape (n_features,) or None
        Variance of each feature's 1D ALE curve. Falls back to 0 if not
        provided.

    Returns
    -------
    descriptor : array of shape (12,)
    """
    var_i = np.var(X[:, i])
    var_j = np.var(X[:, j])

    # Absolute correlation
    std_i = np.std(X[:, i])
    std_j = np.std(X[:, j])
    if std_i < 1e-12 or std_j < 1e-12:
        corr = 0.0
    else:
        corr = np.abs(np.corrcoef(X[:, i], X[:, j])[0, 1])

    # Mutual information between feature i and feature j
    if mi_scores is not None:
        mi = mi_scores[i, j]
    else:
        mi = 0.0

    # RF feature importances
    if feature_importances is not None:
        imp_i = feature_importances[i]
        imp_j = feature_importances[j]
    else:
        imp_i = 0.0
        imp_j = 0.0

    # 1D ALE variances (how "active" each feature is in the model)
    if ale_1d_variances is not None:
        ale_var_i = ale_1d_variances[i]
        ale_var_j = ale_1d_variances[j]
    else:
        ale_var_i = 0.0
        ale_var_j = 0.0

    # --- v4 augmented features ---
    # 8: Joint RF importance product — high only when BOTH features are important
    imp_product = imp_i * imp_j

    # 9: Correlation × ALE joint activity — correlated features where both
    #    have high main-effect variability are strong interaction candidates
    corr_x_ale = corr * (ale_var_i * ale_var_j)

    # 10: Absolute scale difference — large differences make interactions
    #     harder to detect in ALE plots
    scale_diff = np.abs(var_i - var_j)

    # 11: Mutual info weighted by importance sum — informative+important
    #     pairs rank higher
    mi_x_imp = mi * (imp_i + imp_j)

    return np.array([
        var_i, var_j, corr, mi, imp_i, imp_j, ale_var_i, ale_var_j,
        imp_product, corr_x_ale, scale_diff, mi_x_imp,
    ])


def compute_pairwise_mi(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    random_state: int = 42,
) -> np.ndarray:
    """Compute a pairwise mutual information proxy matrix.

    For each pair (i, j), MI is estimated as the average of MI(x_i, y)
    and MI(x_j, y), which captures how informative each feature is
    about the target -- pairs of informative features are more likely
    to have strong interactions.

    Parameters
    ----------
    X : array of shape (n_samples, n_features)
    y : array of shape (n_samples,)
    task : "regression" or "classification"
    random_state : int

    Returns
    -------
    mi_matrix : array of shape (n_features, n_features)
        Symmetric matrix where mi_matrix[i,j] = (MI(i,y) + MI(j,y)) / 2.
    """
    from sklearn.feature_selection import (
        mutual_info_regression,
        mutual_info_classif,
    )

    if task == "classification":
        mi_func = mutual_info_classif
    else:
        mi_func = mutual_info_regression

    mi_per_feature = mi_func(X, y, random_state=random_state)
    p = X.shape[1]
    mi_matrix = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            mi_matrix[i, j] = (mi_per_feature[i] + mi_per_feature[j]) / 2.0

    return mi_matrix


def all_pairs(p: int) -> List[Tuple[int, int]]:
    """Return all C(p, 2) unique feature pairs."""
    return list(itertools.combinations(range(p), 2))
