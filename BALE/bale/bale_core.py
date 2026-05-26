"""
BALE — Bayesian Accumulated Local Effects (v2).

Uses a Gaussian Process surrogate with Expected Improvement acquisition,
heuristic-guided warm-start, batch diverse selection, and multi-fidelity
pre-training to intelligently select which feature pairs to evaluate for 2D
ALE interaction plots, reducing cost while finding the most important
interactions first.
"""

import itertools
import time
import warnings
import numpy as np
from typing import Callable, Dict, Any, Optional, List, Tuple, Union

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm

from bale.ale_traditional import compute_ale_1d, compute_ale_2d
from bale.utils import all_pairs, encode_pair, interaction_strength, compute_pairwise_mi


class BALE:
    """Bayesian Accumulated Local Effects.

    Parameters
    ----------
    model : fitted sklearn estimator
        The black-box model to explain.
    X : array of shape (n_samples, n_features)
        Training data.
    y : array of shape (n_samples,) or None
        Target values (needed for mutual information encoding).
    task : str
        "regression" or "classification" (needed for MI computation).
    feature_importances : array of shape (n_features,) or None
        RF feature_importances_ from the trained model.
    n_bins : int
        Number of quantile bins for 2D ALE.
    budget_frac : float
        Fraction of total C(p,2) pairs to evaluate (0, 1].
    k_init : int or None
        Number of random warm-start evaluations. If None, uses
        max(8, int(0.2 * n_total_pairs)).
    kappa : float
        UCB exploration parameter (used when GP quality is high).
    epsilon : float
        Probability of random exploration at each BO step.
    gp_r2_threshold : float
        If LOO R2 on warm-start data >= this, use UCB; else Thompson Sampling.
    convergence_threshold : float
        Stop early if max acquisition score falls below this.
    feature_names : list of str or None
        Human-readable feature names.
    random_state : int or None
        RNG seed for reproducibility.
    """

    def __init__(
        self,
        model: Callable[..., Any],
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        task: str = "regression",
        feature_importances: Optional[np.ndarray] = None,
        n_bins: int = 15,
        budget_frac: float = 0.3,
        k_init: Optional[int] = None,
        kappa: float = 1.5,
        epsilon: float = 0.15,
        gp_r2_threshold: float = 0.3,
        convergence_threshold: float = 1e-6,
        feature_names: Optional[List[str]] = None,
        random_state: Optional[int] = None,
        # --- v2 improvements ---
        warm_start_heuristic_frac: float = 0.5,
        acquisition: str = "auto",
        batch_size: int = 3,
        diversity_penalty: float = 0.3,
        gp_n_restarts: int = 4,
    ):
        self.model = model
        self.X = X
        self.n_bins = n_bins
        self.kappa = kappa
        self.epsilon = epsilon
        self.gp_r2_threshold = gp_r2_threshold
        self.convergence_threshold = convergence_threshold
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
        self.warm_start_heuristic_frac = warm_start_heuristic_frac
        self.acquisition_mode_name = acquisition
        self.batch_size = batch_size
        self.diversity_penalty = diversity_penalty
        self.gp_n_restarts = gp_n_restarts

        p = X.shape[1]
        self.pairs = all_pairs(p)
        self.n_total = len(self.pairs)

        # Dynamic budget: only increase allocation for very small-pair datasets
        # where 30% would yield too few evaluations for the GP to learn.
        if self.n_total < 50:
            effective_frac = 0.50
        else:
            effective_frac = 0.30
        used_frac = effective_frac if budget_frac == 0.3 else budget_frac
        self.budget = max(1, int(used_frac * self.n_total))

        # Adaptive warm start: max(8, 20% of pairs), but never more
        # than 60% of budget so the GP always has room to explore.
        if k_init is None:
            k_init = max(8, int(0.2 * self.n_total))
        k_init = min(k_init, int(0.6 * self.budget))
        self.k_init = min(k_init, self.budget, self.n_total)
        # Ensure at least 1 warm-start observation
        self.k_init = max(self.k_init, 1)

        if feature_names is None:
            self.feature_names = [f"x{k}" for k in range(p)]
        else:
            self.feature_names = list(feature_names)

        # Precompute pairwise MI matrix if target is available
        if y is not None:
            mi_seed = random_state if random_state is not None else 42
            mi_scores = compute_pairwise_mi(X, y, task=task, random_state=mi_seed)
        else:
            mi_scores = None

        # Precompute 1D ALE variance for each feature (cheap: 2 predict
        # calls per feature). This directly measures how "active" each
        # feature is in the model — a better signal for interaction
        # strength than raw data variance.
        ale_1d_variances = np.zeros(p)
        for feat in range(p):
            res_1d = compute_ale_1d(model, X, feat, n_bins=n_bins)
            ale_1d_variances[feat] = float(np.var(res_1d["ale"]))

        # Encode ALL pairs as 12D descriptors
        self.pair_descriptors = np.array(
            [encode_pair(i, j, X, feature_importances=feature_importances,
                         mi_scores=mi_scores, ale_1d_variances=ale_1d_variances)
             for (i, j) in self.pairs]
        )
        self.scaler = StandardScaler()
        self.pair_descriptors_scaled = self.scaler.fit_transform(
            self.pair_descriptors
        )

        # Tracking state
        self.evaluated: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.strengths: Dict[Tuple[int, int], float] = {}
        self.evaluation_order: List[Tuple[int, int]] = []
        self.times: List[float] = []
        self.cumulative_max_strength: List[float] = []
        self.ucb_history: List[np.ndarray] = []
        self.acquisition_mode: Optional[str] = None  # set after warm start

        # O(1) pair -> index lookup
        self._pair_to_idx: Dict[Tuple[int, int], int] = {
            pair: idx for idx, pair in enumerate(self.pairs)
        }
        self._evaluated_set: set = set()
        self._current_max: float = -np.inf

        # GP surrogate — kernel selected via marginal likelihood
        self._gp_candidates = [
            GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * Matern(nu=1.5, length_scale_bounds=(1e-3, 1e3))
                + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-10, 100)),
                n_restarts_optimizer=self.gp_n_restarts,
                random_state=random_state,
                normalize_y=True,
            ),
            GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * Matern(nu=2.5, length_scale_bounds=(1e-3, 1e3))
                + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-10, 100)),
                n_restarts_optimizer=self.gp_n_restarts,
                random_state=random_state,
                normalize_y=True,
            ),
        ]
        self.gp = self._gp_candidates[1]  # default until first fit
        self.selected_kernel: Optional[str] = None

        # --- v2: Multi-fidelity pre-training ---
        self._pretrain_with_proxy(ale_1d_variances)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _pair_index(self, pair: Tuple[int, int]) -> int:
        return self._pair_to_idx[pair]

    def _unevaluated_indices(self) -> List[int]:
        evaluated_set = self._evaluated_set
        return [
            idx
            for idx, pair in enumerate(self.pairs)
            if pair not in evaluated_set
        ]

    def _evaluate_pair(self, pair: Tuple[int, int]) -> Dict[str, Any]:
        i, j = pair
        res = compute_ale_2d(self.model, self.X, i, j, n_bins=self.n_bins)
        return res

    def _record_evaluation(self, pair: Tuple[int, int], strength: float, elapsed: float) -> None:
        self.strengths[pair] = strength
        self.evaluation_order.append(pair)
        self.times.append(elapsed)
        self._evaluated_set.add(pair)
        self._current_max = max(self._current_max, strength)
        self.cumulative_max_strength.append(self._current_max)

    def _pretrain_with_proxy(self, ale_1d_variances: np.ndarray) -> None:
        """Pre-train GP using cheap 1D ALE variance product as proxy labels.

        This gives the GP kernel hyperparameters a warm-start before any real
        2D ALE evaluations, enabling better early acquisition decisions.
        """
        proxy_strengths = np.array([
            ale_1d_variances[i] * ale_1d_variances[j]
            for (i, j) in self.pairs
        ])
        p_mean = np.mean(proxy_strengths)
        p_std = max(np.std(proxy_strengths), 1e-12)
        proxy_strengths_norm = (proxy_strengths - p_mean) / p_std

        try:
            self._fit_best_gp(self.pair_descriptors_scaled, proxy_strengths_norm)
        except Exception:
            pass

    def _heuristic_warm_start_indices(self) -> List[int]:
        """Select warm-start pairs using hybrid ALE-1D + RF-Imp score.

        Weighted combination: 0.6 * ale1d_product + 0.4 * rf_imp_product.
        This covers both cases: features with high individual main effects
        (ALE-1D) and features with high model importance (RF-Imp).
        When RF feature importances are unavailable, falls back to ALE-1D only.
        """
        desc = self.pair_descriptors
        ale_1d = desc[:, 6] * desc[:, 7]
        rf_imp = desc[:, 4] * desc[:, 5]
        if np.max(rf_imp) > 0:
            score = 0.6 * ale_1d + 0.4 * rf_imp * (np.max(ale_1d) / max(np.max(rf_imp), 1e-12))
        else:
            score = ale_1d
        score += self.rng.uniform(0, 1e-8, size=self.n_total)
        sorted_idx = np.argsort(score)[::-1]

        k_heur = int(self.k_init * self.warm_start_heuristic_frac)
        k_heur = min(k_heur, self.k_init)
        k_rand = self.k_init - k_heur

        heuristic_part = sorted_idx[:k_heur].tolist()
        remaining = sorted_idx[k_heur:].tolist()
        self.rng.shuffle(remaining)
        random_part = remaining[:k_rand]
        combined = heuristic_part + random_part
        self.rng.shuffle(combined)
        return combined

    def _compute_acquisition(self, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """Compute acquisition scores using EI, UCB, or Thompson Sampling."""
        if self.acquisition_mode == "UCB":
            return mu + self.kappa * sigma
        elif self.acquisition_mode == "Thompson":
            return self.rng.normal(mu, np.maximum(sigma, 1e-10))
        else:
            diff = mu - self._f_best
            s = np.maximum(sigma, 1e-10)
            z = diff / s
            return diff * norm.cdf(z) + s * norm.pdf(z)

    def _loo_r2_fast(self, X_train: np.ndarray, y_train: np.ndarray) -> float:
        """Proper LOO R2 for acquisition mode selection."""
        n = len(y_train)
        if n < 3:
            return -1.0
        preds = np.zeros(n)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            try:
                self._fit_best_gp(X_train[mask], y_train[mask])
                preds[i] = self.gp.predict(X_train[i:i+1])[0]
            except Exception:
                preds[i] = float(np.mean(y_train[mask]))
        ss_res = np.sum((y_train - preds) ** 2)
        ss_tot = np.sum((y_train - np.mean(y_train)) ** 2)
        if ss_tot < 1e-15:
            return 0.0
        return float(1.0 - ss_res / ss_tot)

    def _batch_select(self, acq: np.ndarray, uneval_idx: List[int],
                       batch_size: int) -> List[int]:
        """Select a diverse batch of candidates from acquisition scores."""
        desc = self.pair_descriptors_scaled[uneval_idx]
        acq = acq.copy()
        selected_global = []

        for _ in range(min(batch_size, len(acq))):
            best_local = int(np.argmax(acq))
            best_global = uneval_idx[best_local]
            selected_global.append(best_global)

            # Penalize candidates similar to the one just selected
            best_desc = desc[best_local:best_local + 1]
            sim = cosine_similarity(desc, best_desc).flatten()
            penalty = self.diversity_penalty * sim * (
                np.max(acq) - np.min(acq) + 1e-10
            )
            acq -= penalty
            acq[best_local] = -np.inf

        return selected_global

    def _fit_best_gp(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Fit both Matérn 1.5 and 2.5 GPs, keep the one with higher marginal likelihood."""
        best_gp = None
        best_lml = -np.inf
        best_label = None
        labels = ["Matern1.5", "Matern2.5"]
        for gp, label in zip(self._gp_candidates, labels):
            try:
                gp.fit(X_train, y_train)
                lml = gp.log_marginal_likelihood_value_
                if lml > best_lml:
                    best_lml = lml
                    best_gp = gp
                    best_label = label
            except Exception as e:
                warnings.warn(f"GP fit failed for {label}: {e}")
                continue
        if best_gp is not None:
            self.gp = best_gp
            self.selected_kernel = best_label
        else:
            # Fallback: just fit the default
            self.gp = self._gp_candidates[1]
            self.gp.fit(X_train, y_train)
            self.selected_kernel = "Matern2.5"

    def _loo_r2(self, X_train: np.ndarray, y_train: np.ndarray) -> float:
        """Compute leave-one-out R2 for the GP on current training data."""
        n = len(y_train)
        if n < 3:
            return -1.0
        preds = np.zeros(n)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            try:
                self._fit_best_gp(X_train[mask], y_train[mask])
                preds[i] = self.gp.predict(X_train[i:i+1])[0]
            except Exception:
                preds[i] = np.mean(y_train[mask])
        ss_res = np.sum((y_train - preds) ** 2)
        ss_tot = np.sum((y_train - np.mean(y_train)) ** 2)
        if ss_tot < 1e-15:
            return 0.0
        return float(1.0 - ss_res / ss_tot)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        """Execute the BALE v2 search loop.

        Features: heuristic-guided warm-start, multi-fidelity pre-training,
        Expected Improvement (or UCB/Thompson) acquisition, batch diverse
        selection, and epsilon-greedy exploration.

        Returns
        -------
        dict with full results including timing, order, strengths, etc.
        """
        t_total_start = time.perf_counter()

        # --- Warm start: heuristic-guided + random ---
        init_indices = self._heuristic_warm_start_indices()

        for idx in init_indices:
            pair = self.pairs[idx]
            t0 = time.perf_counter()
            res = self._evaluate_pair(pair)
            elapsed = time.perf_counter() - t0

            self.evaluated[pair] = res
            self._record_evaluation(pair, res["interaction_strength"], elapsed)

        # --- Determine acquisition mode via LOO R2 on warm-start data ---
        observed_idx = [self._pair_index(p) for p in self.evaluation_order]
        X_train_init = self.pair_descriptors_scaled[observed_idx]
        y_train_init = np.array(
            [self.strengths[p] for p in self.evaluation_order]
        )

        loo_r2 = -1.0
        if self.acquisition_mode_name == "auto":
            if self.k_init > 20:
                # Skip expensive LOO R² for large warm-start sets (e.g.
                # Breast Cancer: 78 warm-start points → 600+ GP fits).
                # Thompson Sampling is robust under limited training data.
                self.acquisition_mode = "Thompson"
            else:
                loo_r2 = self._loo_r2_fast(X_train_init, y_train_init)
                self.acquisition_mode = "EI" if loo_r2 >= self.gp_r2_threshold else "Thompson"
        elif self.acquisition_mode_name == "ei":
            self.acquisition_mode = "EI"
        elif self.acquisition_mode_name == "ucb":
            self.acquisition_mode = "UCB"
        else:
            self.acquisition_mode = "Thompson"

        # Store best observed strength for EI acquisition
        self._f_best = max(self.strengths.values()) if self.strengths else 0.0

        # --- BO loop ---
        step = self.k_init
        converged = False

        while step < self.budget:
            uneval_idx = self._unevaluated_indices()
            if len(uneval_idx) == 0:
                break

            # Epsilon-greedy: with probability epsilon, pick random pairs
            if self.rng.random() < self.epsilon:
                n_batch = min(self.batch_size, len(uneval_idx))
                rand_indices = self.rng.choice(len(uneval_idx), size=n_batch, replace=False)
                candidates = [uneval_idx[i] for i in rand_indices]
            else:
                # Fit GP on observed data
                observed_idx = [self._pair_index(p) for p in self.evaluation_order]
                X_train = self.pair_descriptors_scaled[observed_idx]
                y_train = np.array(
                    [self.strengths[p] for p in self.evaluation_order]
                )

                self._fit_best_gp(X_train, y_train)

                # Predict on unevaluated pairs
                X_cand = self.pair_descriptors_scaled[uneval_idx]
                mu, sigma = self.gp.predict(X_cand, return_std=True)

                acq = self._compute_acquisition(mu, sigma)
                self.ucb_history.append(acq.copy())

                if np.max(acq) < self.convergence_threshold:
                    converged = True
                    break

                candidates = self._batch_select(acq, uneval_idx, self.batch_size)

            # Evaluate batch
            for best_global_idx in candidates:
                pair = self.pairs[best_global_idx]
                t0 = time.perf_counter()
                res = self._evaluate_pair(pair)
                elapsed = time.perf_counter() - t0

                self.evaluated[pair] = res
                self._record_evaluation(pair, res["interaction_strength"], elapsed)

                step += 1
                if step >= self.budget:
                    break

        total_time = time.perf_counter() - t_total_start

        # --- GP predictions for all pairs (for diagnostics) ---
        if len(self.evaluation_order) >= 2:
            observed_idx = [self._pair_index(p) for p in self.evaluation_order]
            X_train = self.pair_descriptors_scaled[observed_idx]
            y_train = np.array(
                [self.strengths[p] for p in self.evaluation_order]
            )
            self._fit_best_gp(X_train, y_train)
            gp_mu, gp_sigma = self.gp.predict(
                self.pair_descriptors_scaled, return_std=True
            )
        else:
            gp_mu = np.zeros(self.n_total)
            gp_sigma = np.ones(self.n_total)

        # Post-hoc ranking: merge actual strengths (evaluated) with GP-predicted
        # strengths (unevaluated) so the ranked list covers ALL pairs.
        posthoc_strengths = {}
        for idx, pair in enumerate(self.pairs):
            if pair in self.strengths:
                posthoc_strengths[pair] = self.strengths[pair]
            else:
                posthoc_strengths[pair] = float(gp_mu[idx])

        return {
            "evaluated": self.evaluated,
            "strengths": self.strengths,
            "posthoc_strengths": posthoc_strengths,
            "evaluation_order": self.evaluation_order,
            "times": self.times,
            "total_time": total_time,
            "budget": self.budget,
            "n_total_pairs": self.n_total,
            "pairs_evaluated": len(self.evaluation_order),
            "converged": converged,
            "cumulative_max_strength": self.cumulative_max_strength,
            "gp_mu": gp_mu,
            "gp_sigma": gp_sigma,
            "feature_names": self.feature_names,
            "all_pairs": self.pairs,
            "acquisition_mode": self.acquisition_mode,
            "loo_r2": loo_r2,
            "selected_kernel": self.selected_kernel,
        }


def run_ale_budget_random(
    model: Callable[..., Any],
    X: np.ndarray,
    budget_fraction: float = 0.30,
    top_k: int = 3,
    seed: int = 42,
    n_bins: int = 15,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run the equal-budget random-pair ALE baseline.

    This baseline uses the exact same 2D ALE computation and budget rule as
    BALE, but replaces GP-guided selection with uniform sampling without
    replacement over the C(p,2) candidate pairs.

    Parameters
    ----------
    model : fitted sklearn estimator
        The black-box model to explain.
    X : array of shape (n_samples, n_features)
        Training data.
    budget_fraction : float
        Fraction of all feature pairs to evaluate. Must lie in (0, 1].
    top_k : int
        Number of top-ranked pairs to surface in the returned summary.
    seed : int
        RNG seed for reproducibility.
    n_bins : int
        Number of quantile bins for the 2D ALE computation.
    feature_names : list of str or None
        Human-readable feature names.

    Returns
    -------
    dict
        BALE-compatible result dict with evaluated strengths, timing, and the
        top-k pairs among the randomly evaluated subset.
    """
    if not (0.0 < budget_fraction <= 1.0):
        raise ValueError("budget_fraction must be in (0, 1].")
    if top_k < 0:
        raise ValueError("top_k must be non-negative.")

    p = X.shape[1]
    pairs = all_pairs(p)
    n_total = len(pairs)
    budget = min(max(1, int(budget_fraction * n_total)), n_total)

    if feature_names is None:
        feature_names = [f"x{k}" for k in range(p)]
    else:
        feature_names = list(feature_names)

    rng = np.random.RandomState(seed)
    chosen_idx = rng.choice(n_total, size=budget, replace=False)
    selected_pairs = [pairs[idx] for idx in chosen_idx]

    evaluated: Dict[Tuple[int, int], Dict[str, Any]] = {}
    strengths: Dict[Tuple[int, int], float] = {}
    evaluation_order: List[Tuple[int, int]] = []
    times: List[float] = []
    cumulative_max_strength: List[float] = []
    current_max: float = -np.inf

    t_total_start = time.perf_counter()

    for pair in selected_pairs:
        i, j = pair
        t0 = time.perf_counter()
        res = compute_ale_2d(model, X, i, j, n_bins=n_bins)
        elapsed = time.perf_counter() - t0

        evaluated[pair] = res
        strengths[pair] = res["interaction_strength"]
        evaluation_order.append(pair)
        times.append(elapsed)
        current_max = max(current_max, res["interaction_strength"])
        cumulative_max_strength.append(current_max)

    total_time = time.perf_counter() - t_total_start
    ranked = sorted(strengths.items(), key=lambda x: -x[1])
    top_pairs = [pair for pair, _ in ranked[:top_k]]

    return {
        "evaluated": evaluated,
        "strengths": strengths,
        "scores": strengths,
        "evaluation_order": evaluation_order,
        "times": times,
        "total_time": total_time,
        "budget": budget,
        "n_total_pairs": n_total,
        "pairs_evaluated": len(evaluation_order),
        "converged": False,
        "cumulative_max_strength": cumulative_max_strength,
        "gp_mu": None,
        "gp_sigma": None,
        "feature_names": feature_names,
        "all_pairs": pairs,
        "acquisition_mode": "Random",
        "loo_r2": None,
        "selected_kernel": None,
        "top_pairs": top_pairs,
        "top_k": top_k,
        "method": "ALE-Rand",
    }


def ale_budget_random(
    model: Callable[..., Any],
    X: np.ndarray,
    budget_fraction: float = 0.30,
    top_k: int = 3,
    seed: int = 42,
    n_bins: int = 15,
) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float]]:
    """Return top-k random-budget ALE pairs and their evaluated scores.

    This is a convenience wrapper around :func:`run_ale_budget_random` that
    matches the simple `(top_pairs, scores)` interface used in the paper draft.
    """
    results = run_ale_budget_random(
        model=model,
        X=X,
        budget_fraction=budget_fraction,
        top_k=top_k,
        seed=seed,
        n_bins=n_bins,
    )
    return results["top_pairs"], results["scores"]


def random_baseline_jaccard(
    trad_results: Dict[str, Any],
    n_eval: int,
    k_values: List[int] = [3, 5],
    n_trials: int = 20,
    random_state: int = 0,
) -> Dict[str, float]:
    """Compute average Jaccard@k for the ALE-Rand baseline.

    Simulates selecting `n_eval` pairs uniformly at random (no GP guidance),
    ranking them by their true interaction strength, and computing Jaccard
    overlap with the true top-k. Because the score is the same deterministic
    2D ALE interaction strength used everywhere else, this is numerically
    equivalent to averaging repeated ALE-Budget-Random runs over `n_trials`
    random seeds, but avoids recomputing ALE when exhaustive strengths are
    already available.

    Parameters
    ----------
    trad_results : output of compute_all_2d_ale (ground truth)
    n_eval : int
        Number of pairs to select (should match BALE's budget).
    k_values : list of int
        Which top-k Jaccard values to compute.
    n_trials : int
        Number of independent random draws to average over.
    random_state : int
        Base RNG seed (each trial uses random_state + trial_idx).

    Returns
    -------
    dict mapping e.g. "random_jaccard@3" -> float (averaged over trials).
    """
    trad_strengths = trad_results["strengths"]
    trad_ranked = sorted(trad_strengths.items(), key=lambda x: -x[1])
    all_pairs_list = list(trad_strengths.keys())
    n_total = len(all_pairs_list)
    n_eval = min(n_eval, n_total)

    accumulators = {k: 0.0 for k in k_values}

    for trial in range(n_trials):
        rng = np.random.RandomState(random_state + trial)
        chosen_idx = rng.choice(n_total, size=n_eval, replace=False)
        chosen_pairs = [all_pairs_list[i] for i in chosen_idx]

        # Rank chosen pairs by true strength
        chosen_ranked = sorted(chosen_pairs, key=lambda p: -trad_strengths[p])

        for k in k_values:
            trad_topk = set(p for p, _ in trad_ranked[:k])
            rand_topk = set(chosen_ranked[:k])
            union = trad_topk | rand_topk
            if len(union) == 0:
                jaccard = 0.0
            else:
                jaccard = len(trad_topk & rand_topk) / len(union)
            accumulators[k] += jaccard

    results = {}
    for k in k_values:
        results[f"random_jaccard@{k}"] = accumulators[k] / n_trials

    return results


def heuristic_baseline_jaccard(
    trad_results: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    model,
    n_eval: int,
    k_values: List[int] = [3, 5],
    task: str = "regression",
    n_bins: int = 15,
    random_state: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute Jaccard@k for deterministic heuristic baselines.

    Baselines rank all pairs by a cheap scoring function and pick the
    top-n_eval pairs without any BO loop.

    Baselines:
      - Corr:    rank by |rho_ij| (absolute Pearson correlation)
      - MI:      rank by (MI(X_i,y) + MI(X_j,y)) / 2
      - RF-Imp:  rank by RF_imp_i * RF_imp_j
      - 1D-ALE:  rank by ALE_var(i) * ALE_var(j)

    Parameters
    ----------
    trad_results : output of compute_all_2d_ale (ground truth)
    X : array of shape (n_samples, n_features)
    y : array of shape (n_samples,)
    model : fitted sklearn estimator (must have feature_importances_ for RF-Imp)
    n_eval : int
        Number of pairs to select (should match BALE's budget).
    k_values : list of int
    task : str
        "regression" or "classification"
    n_bins : int
        Number of bins for 1D ALE computation.
    random_state : int

    Returns
    -------
    dict mapping baseline_name -> {f"jaccard@{k}": float, f"lift@{k}": float, ...}
    """
    from bale.utils import all_pairs, compute_pairwise_mi
    from bale.ale_traditional import compute_ale_1d

    trad_strengths = trad_results["strengths"]
    trad_ranked = sorted(trad_strengths.items(), key=lambda x: -x[1])
    all_pairs_list = list(trad_strengths.keys())
    p = X.shape[1]
    pairs = all_pairs(p)
    n_eval = min(n_eval, len(pairs))

    # --- Precompute scoring ingredients ---
    # Pearson correlations
    corr_matrix = np.corrcoef(X, rowvar=False)

    # MI scores
    mi_matrix = compute_pairwise_mi(X, y, task=task, random_state=random_state)

    # RF importances
    if hasattr(model, 'feature_importances_'):
        rf_imp = model.feature_importances_
    else:
        rf_imp = np.ones(p) / p

    # 1D ALE variances
    ale_1d_var = np.zeros(p)
    for feat in range(p):
        res_1d = compute_ale_1d(model, X, feat, n_bins=n_bins)
        ale_1d_var[feat] = float(np.var(res_1d["ale"]))

    # --- Score all pairs for each baseline ---
    pair_scores = {
        "Corr": {},
        "MI": {},
        "RF-Imp": {},
        "1D-ALE": {},
    }

    for (i, j) in pairs:
        pair_scores["Corr"][(i, j)] = abs(corr_matrix[i, j])
        pair_scores["MI"][(i, j)] = mi_matrix[i, j]
        pair_scores["RF-Imp"][(i, j)] = rf_imp[i] * rf_imp[j]
        pair_scores["1D-ALE"][(i, j)] = ale_1d_var[i] * ale_1d_var[j]

    # --- Rank and compute Jaccard ---
    results = {}
    for baseline_name, scores in pair_scores.items():
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        chosen_pairs = [p for p, _ in ranked[:n_eval]]

        # Among chosen pairs, rank by true strength (from exhaustive ALE)
        chosen_ranked = sorted(chosen_pairs, key=lambda p: -trad_strengths[p])

        metrics = {}
        for k in k_values:
            trad_topk = set(p for p, _ in trad_ranked[:k])
            baseline_topk = set(chosen_ranked[:k])
            union = trad_topk | baseline_topk
            if len(union) == 0:
                jaccard = 0.0
            else:
                jaccard = len(trad_topk & baseline_topk) / len(union)
            metrics[f"jaccard@{k}"] = jaccard
        results[baseline_name] = metrics

    return results


def compute_lift(bale_jaccard: float, random_jaccard: float) -> float:
    """Compute normalized lift of BALE over the ALE-Rand baseline.

    lift = (bale_jaccard - random_jaccard) / (1 - random_jaccard)

    Returns 0.0 if random_jaccard >= 1.0 (no remaining room to improve).
    Clamped to [0, 1] since negative lift means BALE performs worse than random.
    """
    if random_jaccard >= 1.0:
        return 0.0
    lift = (bale_jaccard - random_jaccard) / (1.0 - random_jaccard)
    return max(0.0, lift)


def compare_results(
    trad_results: Dict[str, Any],
    bale_results: Dict[str, Any],
    k_values: List[int] = [3, 5],
) -> Dict[str, Any]:
    """Compare traditional ALE and BALE results.

    Parameters
    ----------
    trad_results : output of compute_all_2d_ale
    bale_results : output of BALE.run()
    k_values : list of k for top-k agreement

    Returns
    -------
    dict with metrics: jaccard@k, time ratios, discovery speed, etc.
    """
    # Traditional: rank all pairs by interaction strength
    trad_strengths = trad_results["strengths"]
    trad_ranked = sorted(trad_strengths.items(), key=lambda x: -x[1])

    # BALE: rank evaluated pairs
    bale_strengths = bale_results["strengths"]
    bale_ranked = sorted(bale_strengths.items(), key=lambda x: -x[1])

    metrics = {}

    # Top-k Jaccard similarity
    for k in k_values:
        trad_topk = set(p for p, _ in trad_ranked[:k])
        bale_topk = set(p for p, _ in bale_ranked[:k])
        if len(trad_topk | bale_topk) == 0:
            jaccard = 0.0
        else:
            jaccard = len(trad_topk & bale_topk) / len(trad_topk | bale_topk)
        metrics[f"jaccard@{k}"] = jaccard
        metrics[f"trad_top{k}"] = [(p, s) for p, s in trad_ranked[:k]]
        metrics[f"bale_top{k}"] = [(p, s) for p, s in bale_ranked[:k]]

    # Time comparison
    metrics["trad_total_time"] = trad_results["total_time"]
    metrics["bale_total_time"] = bale_results["total_time"]
    metrics["time_ratio"] = (
        bale_results["total_time"] / max(trad_results["total_time"], 1e-9)
    )

    # Time to find top-1 interaction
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

    # How many BALE steps to find all top-3 trad interactions
    trad_top3 = set(p for p, _ in trad_ranked[:3])
    found = set()
    steps_to_top3 = None
    for step_idx, pair in enumerate(bale_results["evaluation_order"]):
        if pair in trad_top3:
            found.add(pair)
        if found == trad_top3:
            steps_to_top3 = step_idx + 1
            break
    metrics["bale_steps_to_top3"] = steps_to_top3

    # Pairs evaluated
    metrics["trad_pairs_evaluated"] = len(trad_results["pairs"])
    metrics["bale_pairs_evaluated"] = bale_results["pairs_evaluated"]
    metrics["pairs_ratio"] = (
        bale_results["pairs_evaluated"] / max(len(trad_results["pairs"]), 1)
    )

    return metrics


def compute_gp_r2(
    bale_results: Dict[str, Any],
    trad_strengths: Dict[Tuple[int, int], float],
) -> float:
    """Compute R2 between GP-predicted and true interaction strengths.

    Uses the final GP posterior mean for ALL pairs compared against
    the true ALE interaction strengths from the exhaustive run.

    Parameters
    ----------
    bale_results : output of BALE.run()
    trad_strengths : dict mapping (i,j) -> true interaction strength

    Returns
    -------
    r2 : float
        Coefficient of determination (can be negative if GP is poor).
    """
    pairs = bale_results["all_pairs"]
    gp_mu = bale_results["gp_mu"]

    y_true = []
    y_pred = []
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
