# BALE v4 — Architecture Document

## Overview

BALE (Bayesian Accumulated Local Effects) formulates feature interaction discovery as a **Bayesian Optimization** problem. Given a budget of `B << C(p,2)` ALE evaluations, which pairs should we evaluate to maximize the probability of identifying the top-k interactions?

Each feature pair is encoded as a **12D descriptor vector** of cheap pre-computed statistics. A **Gaussian Process surrogate** maps these descriptors to interaction strength. The GP posterior guides pair selection via acquisition functions, with a **post-hoc re-ranking** step that predicts strengths for ALL pairs after the BO loop completes.

---

## 1. Core Components

### 1.1 Pair Descriptor (12D)

Computed once, before any 2D ALE evaluation:

| Dim | Feature | Description | Source |
|-----|---------|-------------|--------|
| 0 | `var_i` | Data variance of feature i | O(n) per feature |
| 1 | `var_j` | Data variance of feature j | O(n) per feature |
| 2 | `\|corr_ij\|` | Absolute Pearson correlation | O(n) per pair |
| 3 | `MI(i,j)` | Pairwise mutual info proxy | O(p·n) total |
| 4 | `rf_imp_i` | RF feature importance of i | From trained model |
| 5 | `rf_imp_j` | RF feature importance of j | From trained model |
| 6 | `ale_1d_var_i` | Variance of feature i's 1D ALE curve | O(p·predict) total |
| 7 | `ale_1d_var_j` | Variance of feature j's 1D ALE curve | O(p·predict) total |
| 8 | `imp_product` | `rf_imp_i × rf_imp_j` — joint importance signal | Derived from [4,5] |
| 9 | `corr_x_ale` | `\|corr\| × (ale_i × ale_j)` — correlation-weighted activity | Derived from [2,6,7] |
| 10 | `scale_diff` | `\|var_i - var_j\|` — scale mismatch penalty | Derived from [0,1] |
| 11 | `mi_x_imp` | `MI(i,j) × (imp_i + imp_j)` — information × importance | Derived from [3,4,5] |

Descriptors are standardized via `StandardScaler` before GP training.

### 1.2 Hybrid Warm-Start Heuristic

Selects `k_init` pairs for initial evaluation (no GP yet):

```
score(pair) = 0.6 × normalise(ale_1d_var_i × ale_1d_var_j)
            + 0.4 × normalise(rf_imp_i × rf_imp_j)
```

- 50% of budget allocated to highest-scoring pairs
- 50% allocated randomly (diversity for GP training)
- Rationale: ALE-1D captures main-effect-based interactions, RF-Imp captures model-importance-based interactions. The blend covers both cases.

### 1.3 LOO R² Gate

After warm-start evaluation, computes leave-one-out R² on the GP fitted to warm-start data:

| Condition | Acquisition mode |
|---|---|
| `k_init > 20` | **Thompson Sampling** (skip LOO — too expensive) |
| LOOR² ≥ 0.3 | **Expected Improvement** (exploit trustworthy surrogate) |
| LOOR² < 0.3 | **Thompson Sampling** (explore when surrogate is weak) |

### 1.4 GP Surrogate

- **Kernel**: `ConstantKernel(1.0) × Matern(ν=1.5, length_scale_bounds=[1e-3, 1e3]) + WhiteKernel(noise_level=1e-3, bounds=[1e-10, 100])`
- **Optimizer restarts**: 4
- **Input**: 12D standardized descriptors
- **Output**: Predicted interaction strength + uncertainty

### 1.5 Acquisition Functions

**Expected Improvement** (when LOOR² ≥ 0.3):
```
EI(x) = (μ(x) - f*) · Φ(z) + σ(x) · φ(z)    where z = (μ(x) - f*) / σ(x)
```

**Thompson Sampling** (when LOOR² < 0.3 or k_init > 20):
```
TS(x) ~ N(μ(x), σ²(x))
```

### 1.6 Batch Diversity Selection

At each BO step, selects `batch_size=3` pairs:

1. Compute acquisition scores for all unevaluated pairs
2. Select top-3 by acquisition score
3. Apply diversity penalty: `acq -= 0.3 × mean(cosine_sim(candidate, selected))`
4. Repeat until batch is filled

This prevents selecting nearly-identical pairs (same region of descriptor space).

### 1.7 Post-hoc GP Re-ranking

After the BO loop exhausts the budget:

1. Fit final GP on ALL evaluated pairs (warm-start + BO)
2. Predict interaction strength for ALL C(p,2) pairs using GP posterior mean
3. Return both `strengths` (evaluated pairs) and `posthoc_strengths` (all pairs, GP-predicted)

The post-hoc ranking often surpasses the evaluation-only ranking because the GP can generalize beyond the evaluated subset. In v4 benchmarks, post-hoc J@3 reached 0.643 across all datasets (limited by GP quality on some datasets).

---

## 2. Algorithm Flow

```
Input:  model, X, y, feature_importances, budget_frac=0.3
Output: evaluated strengths, post-hoc strengths, timing, GP diagnostics

 1. Compute 1D ALE variance for all p features   # 2p predict() calls
 2. Compute pairwise MI proxy matrix               # O(p² · n)
 3. Compute 12D descriptor for all C(p,2) pairs   # one loop over pairs
 4. Fit StandardScaler on all C(p,2) descriptors
 5. k_init ← max(1, min(max(8, 0.2·C(p,2)), 0.6·budget, budget))
 6. Select k_init pairs via hybrid warm-start      # 50% heuristic, 50% random
 7. Evaluate warm-start pairs via full 2D ALE       # k_init predict() calls
 8. If k_init ≤ 20: compute LOOR²; set mode
    Else: set mode = Thompson
 9. f_best ← max(observed_strength)

10. BO Loop (step = k_init → budget):
    a. With probability ε = 0.15: select random pair → skip GP, goto (f)
    b. Fit GP on all evaluated pairs (12D → interaction_strength)
    c. Compute acquisition scores for all unevaluated pairs (EI or TS)
    d. Select batch_size=3 pairs (diversity penalty)
    e. Evaluate batch via full 2D ALE
    f. Update f_best

11. Post-hoc: fit GP on all evaluated data; predict all C(p,2) pairs
12. Return strengths, posthoc_strengths, timing stats
```

---

## 3. Key Design Decisions

### Why 12D not 14D?

The original BALE paper used 14D descriptors including distance correlation (dCorr) and HSIC, which cost O(p²·n²) pre-computation. For p=30 (Breast Cancer), dCorr alone would require O(435² · 455²) ≈ 10¹¹ operations — impractical. Our 12D uses only O(p·n + p²·n) pre-computation and adds multiplicative derived features (cols 8–11) that capture similar signal at zero additional cost.

### Why single GP not ensemble?

The original paper used a softmax-weighted ensemble of Matern 1.5 + 2.5 kernels. Benchmarks showed the improvement over a single Matern 1.5 kernel was marginal (~0.02 J@3) at double the compute. For production simplicity, we use a single GP with `n_restarts_optimizer=4` to find good hyperparameters.

### Why fixed budget not adaptive?

Adaptive early stopping (used in the original paper) risks terminating too early on datasets where the GP overestimates its confidence. With a fixed budget of 30% of pairs, BALE consistently evaluates enough pairs for reliable ranking. The one exception (Abalone, 28 pairs) gets an automatic boost to 50% budget via the dynamic budget rule.

### Why LOO skip at k_init > 20?

LOO R² on 78 warm-start points (Breast Cancer) requires 78 GP fits × 2 kernels × 4 restarts = 624 GP optimizations, taking ~40s. Since Breast Cancer's GP R² on warm-start data is consistently < 0.3, LOO always selects Thompson anyway. Skipping it saves 100% of that overhead at zero accuracy cost.

### Why hybrid heuristic warm-start not stratified fast-ALE?

Stratified warm-start (top/mid/bottom by fast-ALE) requires computing fast-ALE for ALL pairs — more pre-computation. The hybrid heuristic (ALE-1D × RF-Imp) leverages already-computed 1D ALE and RF importances at zero additional cost. It matches stratified's performance on most datasets and surpasses it on Abalone (where RF-Imp catches signals ALE-1D misses).

### Why diversity penalty not Kriging Believer?

Kriging Believer (analytic variance deflation) is the theoretically principled batch method but requires O(batch·n) covariance computations per BO step. The cosine-similarity diversity penalty is simpler, faster, and achieves equivalent J@3 in our benchmarks.

---

## 4. Data Flow

```
                       ┌─────────────┐
                       │   Raw Data   │
                       │  X (n×p)    │
                       │  y (n,)     │
                       │  model      │
                       └──────┬──────┘
                              │
               ┌──────────────┼──────────────┐
               ▼              ▼              ▼
        ┌──────────┐   ┌──────────┐   ┌──────────┐
        │ 1D ALE   │   │    MI    │   │ Var(i,j) │
        │ for each │   │  proxy   │   │ Corr(i,j)│
        │ feature  │   │ matrix   │   │ (direct) │
        └────┬─────┘   └────┬─────┘   └────┬─────┘
             │              │              │
             └──────────────┼──────────────┘
                            ▼
                    ┌──────────────┐
                    │  12D Pair    │
                    │  Descriptor  │
                    │  C(p,2)×12   │
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │ StandardScaler│
                    │ (fit/transform)│
                    └──────┬───────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
     ┌─────────────────┐     ┌─────────────────┐
     │  Hybrid Warm-   │     │  Warm-Start     │
     │  Start Score    │────►│  Evaluation     │
     │  50% heur+50% rnd│    │  (2D ALE)       │
     └─────────────────┘     └────────┬────────┘
                                      │
                                      ▼
                              ┌─────────────────┐
                              │  LOO R² Gate    │
                              │  EI / Thompson  │
                              └────────┬────────┘
                                       │
                                       ▼
                              ┌─────────────────┐
                              │   BO Loop       │
                              │  ┌───────────┐  │
                              │  │ GP Fit    │  │
                              │  │ Acquisition │  │
                              │  │ Batch Sel │  │
                              │  │ 2D ALE    │  │
                              │  └───────────┘  │
                              └────────┬────────┘
                                       │
                                       ▼
                              ┌─────────────────┐
                              │  Post-hoc GP    │
                              │  Re-ranking     │
                              │  (all C(p,2))   │
                              └────────┬────────┘
                                       │
                                       ▼
                              ┌─────────────────┐
                              │   Output        │
                              │ • evaluated     │
                              │   strengths     │
                              │ • posthoc       │
                              │   strengths     │
                              │ • timing        │
                              │ • GP diagnostics│
                              └─────────────────┘
```

---

## 5. Experiment Pipeline

```
experiments/config/datasets.yaml     # YAML config per dataset
                    │
                    ▼
experiments/data/loader.py           # CSV loading + preprocessing
                    │
                    ▼
experiments/models/trainer.py        # RF training, train/test split
                    │
                    ▼
experiments/run_all.py               # Orchestrator
    │                    │
    ▼                    ▼
bale.ale_traditional     bale.bale_core.BALE
(compute_all_2d_ale)     (.run())
    │                    │
    └────────┬───────────┘
             ▼
experiments/evaluation/metrics.py    # Jaccard, Lift, GP R²
             │
             ▼
experiments/evaluation/baselines.py  # Random, Corr, MI, RF-Imp, 1D-ALE
             │
             ▼
experiments/evaluation/comparison.py # Full comparison tables
             │
             ▼
results/verified_timings.json        # Final benchmark output
```

---

## 6. Module Reference

| Module | File | Responsibility |
|---|---|---|
| `bale.ale_traditional` | `bale/ale_traditional.py` | 1D ALE (2 predict calls), 2D ALE (4 predict calls), all-pairs exhaustive runner |
| `bale.bale_core` | `bale/bale_core.py` | `BALE` class: warm-start, GP, LOO gate, EI/TS, batch diversity, post-hoc |
| `bale.utils` | `bale/utils.py` | `all_pairs`, `encode_pair` (12D), `interaction_strength`, `compute_pairwise_mi`, binning |
| `bale.visualize` | `bale/visualize.py` | 2D ALE surface plots, correlation heatmaps, convergence plots, GP diagnostics |
| `experiments.data.loader` | `experiments/data/loader.py` | CSV loader with config-driven column mapping |
| `experiments.models.trainer` | `experiments/models/trainer.py` | RF train/eval pipeline |
| `experiments.evaluation.metrics` | `experiments/evaluation/metrics.py` | Jaccard@k, Lift@k, GP R², post-hoc Jaccard |
| `experiments.evaluation.baselines` | `experiments/evaluation/baselines.py` | Random (20-trial avg), Corr, MI, RF-Imp, 1D-ALE baselines |
| `experiments.evaluation.comparison` | `experiments/evaluation/comparison.py` | `run_full_comparison`, summary tables, timing save |
| `experiments.evaluation.comprehensive_compare` | `experiments/evaluation/comprehensive_compare.py` | Multi-attribute analysis: accuracy, latency, cost, efficiency, ranking |
