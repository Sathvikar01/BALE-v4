# Figure 1: BALE Algorithm Flowchart

**Paper section:** III. Methodology
**Caption:** Overview of the BALE-v2 algorithm. Dashed border indicates the Bayesian
Optimization loop. The LOO R² gate selects between UCB (reliable surrogate) and Thompson
Sampling (unreliable surrogate). Epsilon-greedy exploration fires *before* the acquisition
function is evaluated, short-circuiting it entirely with probability ε = 0.15.

---

## Mermaid Diagram Source

```mermaid
flowchart TD
    A([Start]) --> B[Train RF Model on X, y]
    B --> C["Compute 1D ALE variance\nfor all p features\n(2p predict calls)"]
    C --> D["Compute pairwise MI proxy matrix\nfrom X and y"]
    D --> E["Encode all C(p,2) pairs\nas 8D descriptor vectors\n[Var_i, Var_j, |corr|, MI,\nRF_imp_i, RF_imp_j,\nALE1D_var_i, ALE1D_var_j]"]
    E --> F["Fit StandardScaler\non all C(p,2) descriptors"]
    F --> G["Warm Start\nEvaluate k_init random pairs\nvia full 2D ALE"]

    G --> H["Compute LOO R²\non warm-start observations"]

    H --> I{LOO R² ≥ 0.3?}
    I -- Yes --> J["Set mode = UCB\nκ = 1.5"]
    I -- No  --> K["Set mode = Thompson Sampling"]

    J --> L
    K --> L

    subgraph BO ["  Bayesian Optimization Loop  "]
        direction TB
        L{Budget\nexhausted?} -- No --> M{Random draw\n< ε = 0.15?}
        M -- Yes\nepsilon-greedy --> N["Select random\nunevaluated pair"]
        M -- No --> O["Fit GP Surrogate\nMatérn 1.5 vs 2.5\npick by log-MLL"]
        O --> P{mode?}
        P -- UCB --> Q["acq = μ + κσ\nfor all candidates"]
        P -- TS  --> R["acq ~ N(μ, σ²)\none sample per candidate"]
        Q --> S{max acq\n< threshold?}
        R --> S
        S -- Yes --> T([Converged — Exit])
        S -- No --> U["Select pair with\nhighest acq score"]
        N --> V
        U --> V["Evaluate selected pair\nvia full 2D ALE\nRecord interaction_strength"]
        V --> W["Update observed set\nand GP training data"]
        W --> L
    end

    L -- Yes --> X["Fit final GP on all\nevaluated pairs\n(for diagnostics)"]
    X --> Y["Rank pairs by\nGP posterior mean μ\nfor unevaluated pairs;\nby true strength\nfor evaluated pairs"]
    Y --> Z(["Output: top-k pairs\n+ strengths\n+ GP posterior\n+ timing diagnostics"])
```

---

## Rendering Instructions

To render this diagram:

1. **GitHub / GitLab**: Paste the code block directly into a `.md` file — both platforms render Mermaid natively.

2. **VS Code**: Install the [Markdown Preview Mermaid Support](https://marketplace.visualstudio.com/items?itemName=bierner.markdown-mermaid) extension, then open preview (`Ctrl+Shift+V`).

3. **Mermaid Live Editor**: Go to https://mermaid.live and paste the content between the triple backticks.

4. **Export to PNG/SVG for paper**: Use the Mermaid CLI:
   ```bash
   npx -p @mermaid-js/mermaid-cli mmdc -i docs/fig1_description.md -o docs/fig1_flowchart.png -w 1200
   ```
   Or export directly from https://mermaid.live using the download button.

5. **For IEEE paper (LaTeX)**: Export as PDF from Mermaid Live, then include with:
   ```latex
   \begin{figure}[t]
     \centering
     \includegraphics[width=\columnwidth]{fig1_flowchart.pdf}
     \caption{BALE-v2 algorithm flowchart. The dashed subgraph is the BO loop.}
     \label{fig:algorithm}
   \end{figure}
   ```

---

## Node Descriptions (for manual drawing in draw.io or PowerPoint)

| Node | Shape | Color | Label |
|------|-------|-------|-------|
| Start / End | Rounded rect (stadium) | Green | Start / Output |
| Train RF Model | Rectangle | Light blue | Train RF Model on X, y |
| Compute 1D ALE | Rectangle | Light blue | Compute 1D ALE variance for all p features |
| Compute MI | Rectangle | Light blue | Compute pairwise MI proxy matrix |
| Encode 8D | Rectangle | Light blue | Encode all C(p,2) pairs as 8D descriptors |
| Fit Scaler | Rectangle | Light blue | Fit StandardScaler on all descriptors |
| Warm Start | Rectangle | Orange | Warm Start: evaluate k_init random pairs |
| LOO R² gate | Diamond | Yellow | LOO R² ≥ 0.3? |
| Set UCB | Rectangle | Light green | mode = UCB, κ=1.5 |
| Set Thompson | Rectangle | Light coral | mode = Thompson Sampling |
| Budget gate | Diamond | Yellow | Budget exhausted? |
| Epsilon gate | Diamond | Yellow | Random draw < ε=0.15? |
| Random select | Rectangle | Light coral | Select random unevaluated pair |
| Fit GP | Rectangle | Purple/light | Fit GP: Matérn 1.5 vs 2.5 by log-MLL |
| mode gate | Diamond | Yellow | mode? |
| UCB acq | Rectangle | Light green | acq = μ + κσ |
| TS acq | Rectangle | Light coral | acq ~ N(μ, σ²) |
| Converge gate | Diamond | Yellow | max(acq) < threshold? |
| Converged | Rounded rect | Green | Converged — Exit |
| Select pair | Rectangle | Light blue | Select pair with highest acq score |
| Evaluate 2D ALE | Rectangle | Orange | Evaluate selected pair via 2D ALE |
| Update GP data | Rectangle | Light blue | Update observed set and GP training data |
| Final GP fit | Rectangle | Purple/light | Fit final GP on all evaluated pairs |
| Rank pairs | Rectangle | Light blue | Rank pairs by GP posterior mean |
| Output | Rounded rect | Green | Output: top-k pairs + diagnostics |

**BO loop boundary**: Draw a dashed rectangle around nodes: Budget gate → Epsilon gate → (Random select OR Fit GP → mode → acq → Converge) → Select pair → Evaluate → Update → back to Budget gate.

---

## Key Design Decisions to Highlight in Figure Caption

1. **Warm start is random, not GP-guided** — this is intentional; the GP has no training data yet.
2. **LOO R² gate fires once** (after warm start), not at every step — mode is fixed for the entire BO loop.
3. **Epsilon-greedy fires before GP inference** — when it triggers, the GP is not fitted for that step (saving time).
4. **Kernel selection happens inside every GP fit call** — it is not a one-time decision.
5. **Convergence check uses acquisition scores**, not observed strengths — so convergence is a property of the GP uncertainty, not the actual interaction landscape.
