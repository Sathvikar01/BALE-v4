"""
BALE — Bayesian Accumulated Local Effects

A research implementation comparing traditional ALE vs BALE (Bayesian ALE)
for 2D interaction plots. BALE uses Bayesian Optimization to intelligently
select which feature pairs to evaluate, reducing cost while finding the
most important interactions first.
"""

from bale.ale_traditional import (
    compute_ale_1d,
    compute_ale_2d,
    compute_all_2d_ale,
    run_full_2d_ale,
    full_2d_ale,
)
from bale.bale_core import (
    BALE,
    ale_budget_random,
    run_ale_budget_random,
    compute_gp_r2,
    random_baseline_jaccard,
    compute_lift,
    heuristic_baseline_jaccard,
)
from bale.utils import quantile_bins, interaction_strength, compute_pairwise_mi
from bale.visualize import (
    plot_ale_2d,
    plot_correlation_heatmap,
    plot_convergence,
    plot_time_comparison,
    plot_gp_posterior,
    plot_results_table,
)

__version__ = "0.1.0"

__all__ = [
    "compute_ale_1d",
    "compute_ale_2d",
    "compute_all_2d_ale",
    "run_full_2d_ale",
    "full_2d_ale",
    "BALE",
    "ale_budget_random",
    "run_ale_budget_random",
    "compute_gp_r2",
    "random_baseline_jaccard",
    "compute_lift",
    "heuristic_baseline_jaccard",
    "quantile_bins",
    "interaction_strength",
    "compute_pairwise_mi",
    "plot_ale_2d",
    "plot_correlation_heatmap",
    "plot_convergence",
    "plot_time_comparison",
    "plot_gp_posterior",
    "plot_results_table",
]
