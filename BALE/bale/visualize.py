"""
Visualization utilities for ALE and BALE comparison.

All plots are saved as PNG files and optionally displayed.
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional, Tuple


def _use_agg_backend():
    """Switch to Agg backend; no-op if already set or non-interactive."""
    if matplotlib.get_backend() in ("agg", "Agg", "pdf", "svg", "ps"):
        return
    try:
        matplotlib.use("Agg")
    except Exception:
        pass


def _ensure_dir(path: str):
    _use_agg_backend()
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)


# ---------------------------------------------------------------------------
# 2D ALE heatmap
# ---------------------------------------------------------------------------

def plot_ale_2d(
    ale_result: Dict[str, Any],
    feature_names: List[str],
    save_path: Optional[str] = None,
    title: Optional[str] = None,
):
    """Plot a single 2D ALE surface as a heatmap."""
    surface = ale_result["ale_surface"]
    fi = ale_result["feature_i"]
    fj = ale_result["feature_j"]
    edges_i = ale_result["edges_i"]
    edges_j = ale_result["edges_j"]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(
        surface.T,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        extent=[edges_i[0], edges_i[-1], edges_j[0], edges_j[-1]],
    )
    ax.set_xlabel(feature_names[fi])
    ax.set_ylabel(feature_names[fj])
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f"2D ALE: {feature_names[fi]} x {feature_names[fj]}")
    plt.colorbar(im, ax=ax, label="ALE effect")
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Feature correlation heatmap
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(
    X: np.ndarray,
    feature_names: List[str],
    save_path: Optional[str] = None,
    title: str = "Feature Correlation Heatmap",
):
    """Plot the absolute correlation matrix of features."""
    corr = np.corrcoef(X, rowvar=False)
    fig, ax = plt.subplots(figsize=(8, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        np.abs(corr),
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=feature_names,
        yticklabels=feature_names,
        ax=ax,
        vmin=0,
        vmax=1,
        square=True,
    )
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Convergence plot
# ---------------------------------------------------------------------------

def plot_convergence(
    bale_results: Dict[str, Any],
    trad_max_strength: float,
    save_path: Optional[str] = None,
    title: str = "BALE Convergence",
):
    """Plot cumulative max interaction strength vs pairs evaluated."""
    cum_max = bale_results["cumulative_max_strength"]
    steps = list(range(1, len(cum_max) + 1))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, cum_max, "b-o", markersize=4, label="BALE cumulative max strength")
    ax.axhline(
        y=trad_max_strength,
        color="r",
        linestyle="--",
        label=f"Traditional max = {trad_max_strength:.4f}",
    )
    ax.axvline(
        x=bale_results["budget"],
        color="gray",
        linestyle=":",
        alpha=0.5,
        label=f"Budget = {bale_results['budget']} pairs",
    )
    ax.set_xlabel("Pairs Evaluated")
    ax.set_ylabel("Cumulative Max Interaction Strength")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Wall-clock time comparison
# ---------------------------------------------------------------------------

def plot_time_comparison(
    trad_time: float,
    bale_time: float,
    save_path: Optional[str] = None,
    title: str = "Wall-Clock Time Comparison",
):
    """Bar chart comparing traditional ALE vs BALE times."""
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        ["Traditional ALE", "BALE"],
        [trad_time, bale_time],
        color=["#e74c3c", "#2ecc71"],
        edgecolor="black",
        width=0.5,
    )
    for bar, val in zip(bars, [trad_time, bale_time]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02 * max(trad_time, bale_time),
            f"{val:.2f}s",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ratio = bale_time / max(trad_time, 1e-9)
    ax.set_ylabel("Time (seconds)")
    ax.set_title(f"{title}\nBALE / Traditional = {ratio:.2%}")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# GP posterior: predicted vs actual
# ---------------------------------------------------------------------------

def plot_gp_posterior(
    bale_results: Dict[str, Any],
    trad_strengths: Dict[Tuple[int, int], float],
    save_path: Optional[str] = None,
    title: str = "GP Posterior: Predicted vs Actual Interaction Strength",
):
    """Scatter plot of GP predictions vs true interaction strengths."""
    pairs = bale_results["all_pairs"]
    gp_mu = bale_results["gp_mu"]
    gp_sigma = bale_results["gp_sigma"]
    evaluated_set = set(bale_results["evaluation_order"])

    actual = []
    predicted = []
    uncertainty = []
    is_evaluated = []

    for idx, pair in enumerate(pairs):
        if pair in trad_strengths:
            actual.append(trad_strengths[pair])
            predicted.append(gp_mu[idx])
            uncertainty.append(gp_sigma[idx])
            is_evaluated.append(pair in evaluated_set)

    actual = np.array(actual)
    predicted = np.array(predicted)
    uncertainty = np.array(uncertainty)
    is_evaluated = np.array(is_evaluated)

    fig, ax = plt.subplots(figsize=(7, 6))

    # Unevaluated pairs
    mask_uneval = ~is_evaluated
    if mask_uneval.any():
        ax.errorbar(
            actual[mask_uneval],
            predicted[mask_uneval],
            yerr=2 * uncertainty[mask_uneval],
            fmt="o",
            color="gray",
            alpha=0.4,
            markersize=4,
            label="Unevaluated (GP prediction)",
            elinewidth=0.5,
            capsize=2,
        )

    # Evaluated pairs
    mask_eval = is_evaluated
    if mask_eval.any():
        ax.scatter(
            actual[mask_eval],
            predicted[mask_eval],
            color="blue",
            s=40,
            zorder=5,
            label="Evaluated by BALE",
            edgecolors="black",
            linewidths=0.5,
        )

    # Diagonal reference
    lo = min(actual.min(), predicted.min()) - 0.001
    hi = max(actual.max(), predicted.max()) + 0.001
    ax.plot([lo, hi], [lo, hi], "r--", alpha=0.7, label="Perfect prediction")

    ax.set_xlabel("Actual Interaction Strength")
    ax.set_ylabel("GP Predicted Interaction Strength")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Results table (printed + saved)
# ---------------------------------------------------------------------------

def plot_results_table(
    metrics: Dict[str, Any],
    feature_names: List[str],
    save_path: Optional[str] = None,
    title: str = "ALE vs BALE Comparison",
):
    """Print and optionally save a summary table as a figure."""

    def pair_name(pair):
        return f"{feature_names[pair[0]]} x {feature_names[pair[1]]}"

    lines = []
    lines.append(f"{'='*65}")
    lines.append(f"  {title}")
    lines.append(f"{'='*65}")
    lines.append("")

    # Top interactions
    for k in [3, 5]:
        key_t = f"trad_top{k}"
        key_b = f"bale_top{k}"
        if key_t in metrics and key_b in metrics:
            lines.append(f"  Top-{k} Interactions (Traditional):")
            for rank, (pair, strength) in enumerate(metrics[key_t], 1):
                lines.append(f"    {rank}. {pair_name(pair):30s} strength={strength:.6f}")
            lines.append(f"  Top-{k} Interactions (BALE):")
            for rank, (pair, strength) in enumerate(metrics[key_b], 1):
                lines.append(f"    {rank}. {pair_name(pair):30s} strength={strength:.6f}")
            jk = f"jaccard@{k}"
            lines.append(f"  Jaccard@{k} = {metrics.get(jk, 0.0):.3f}")
            lines.append("")

    lines.append(f"  Timing")
    lines.append(f"  {'-'*40}")
    lines.append(f"  Traditional total time : {metrics['trad_total_time']:.2f}s")
    lines.append(f"  BALE total time        : {metrics['bale_total_time']:.2f}s")
    lines.append(f"  Time ratio (BALE/Trad) : {metrics['time_ratio']:.2%}")
    lines.append("")

    lines.append(f"  Pairs Evaluated")
    lines.append(f"  {'-'*40}")
    lines.append(f"  Traditional : {metrics['trad_pairs_evaluated']}")
    lines.append(f"  BALE        : {metrics['bale_pairs_evaluated']}")
    lines.append(f"  Ratio       : {metrics['pairs_ratio']:.2%}")
    lines.append("")

    if metrics.get("bale_steps_to_top1") is not None:
        lines.append(f"  Discovery Speed")
        lines.append(f"  {'-'*40}")
        lines.append(f"  BALE steps to find top-1 : {metrics['bale_steps_to_top1']}")
        lines.append(f"  BALE time to find top-1  : {metrics['bale_time_to_top1']:.2f}s")
    if metrics.get("bale_steps_to_top3") is not None:
        lines.append(f"  BALE steps to find top-3 : {metrics['bale_steps_to_top3']}")
    else:
        lines.append(f"  BALE did not find all top-3 within budget")
    lines.append(f"{'='*65}")

    table_str = "\n".join(lines)
    print(table_str)

    # Save as figure
    if save_path:
        _ensure_dir(save_path)
        fig, ax = plt.subplots(figsize=(10, max(6, len(lines) * 0.22)))
        ax.axis("off")
        ax.text(
            0.02, 0.98, table_str,
            transform=ax.transAxes,
            fontfamily="monospace",
            fontsize=8,
            verticalalignment="top",
        )
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return table_str


# ---------------------------------------------------------------------------
# Interaction strength heatmap (for all-pairs results)
# ---------------------------------------------------------------------------

def plot_interaction_heatmap(
    strengths: Dict[Tuple[int, int], float],
    feature_names: List[str],
    save_path: Optional[str] = None,
    title: str = "2D ALE Interaction Strength",
):
    """Plot a symmetric heatmap of interaction strengths for all pairs."""
    p = len(feature_names)
    matrix = np.zeros((p, p))
    for (i, j), s in strengths.items():
        matrix[i, j] = s
        matrix[j, i] = s

    fig, ax = plt.subplots(figsize=(8, 7))
    mask = np.eye(p, dtype=bool)
    sns.heatmap(
        matrix,
        mask=mask,
        annot=True,
        fmt=".4f",
        cmap="YlOrRd",
        xticklabels=feature_names,
        yticklabels=feature_names,
        ax=ax,
        square=True,
    )
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Top-k ALE surface comparison (side-by-side)
# ---------------------------------------------------------------------------

def plot_top_ale_surfaces(
    trad_results: Dict[str, Any],
    bale_results: Dict[str, Any],
    feature_names: List[str],
    k: int = 3,
    save_path: Optional[str] = None,
    title: str = "Top ALE Surfaces: Traditional vs BALE",
):
    """Side-by-side 2D ALE surfaces for top-k pairs from each method."""
    trad_ranked = sorted(
        trad_results["strengths"].items(), key=lambda x: -x[1]
    )[:k]
    bale_ranked = sorted(
        bale_results["strengths"].items(), key=lambda x: -x[1]
    )[:k]

    fig, axes = plt.subplots(k, 2, figsize=(12, 4 * k))
    if k == 1:
        axes = axes.reshape(1, 2)

    for row, (pair, strength) in enumerate(trad_ranked):
        ax = axes[row, 0]
        res = trad_results["results"][pair]
        surface = res["ale_surface"]
        fi, fj = pair
        im = ax.imshow(
            surface.T, origin="lower", aspect="auto", cmap="RdBu_r",
            extent=[
                res["edges_i"][0], res["edges_i"][-1],
                res["edges_j"][0], res["edges_j"][-1],
            ],
        )
        ax.set_xlabel(feature_names[fi])
        ax.set_ylabel(feature_names[fj])
        ax.set_title(
            f"Trad #{row+1}: {feature_names[fi]} x {feature_names[fj]}\n"
            f"strength={strength:.5f}"
        )
        plt.colorbar(im, ax=ax)

    for row, (pair, strength) in enumerate(bale_ranked):
        ax = axes[row, 1]
        res = bale_results["evaluated"][pair]
        surface = res["ale_surface"]
        fi, fj = pair
        im = ax.imshow(
            surface.T, origin="lower", aspect="auto", cmap="RdBu_r",
            extent=[
                res["edges_i"][0], res["edges_i"][-1],
                res["edges_j"][0], res["edges_j"][-1],
            ],
        )
        ax.set_xlabel(feature_names[fi])
        ax.set_ylabel(feature_names[fj])
        ax.set_title(
            f"BALE #{row+1}: {feature_names[fi]} x {feature_names[fj]}\n"
            f"strength={strength:.5f}"
        )
        plt.colorbar(im, ax=ax)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        _ensure_dir(save_path)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
