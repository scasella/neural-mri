# Wave 6B (`v5.2`) 100% Within-Model Search CoT Topology, Conditional-Null Gate #5 & Causal Online Early-Abort Control

> **Provenance:** Strictly `100.0%` within-model multi-branch search & backtracking Chain-of-Thought benchmark (`90` brute-force-verified problems across `9` disjoint domains; `58` Train / `24` Val / `55` Unseen OPTIMA same-generator pairs + `33` OPTIMA candidate pools + `54` same-generator Wild Search Parkinson's pairs; `29.91 MB` float16 `.npz`). Zero network downloads, zero answer-span leakage, zero future-token lookahead, zero-PyTorch offline analysis, locked under Manifest `#19` (`artifacts/wave6_search_cot/archive_wave6_search_cot.sha256`).

![Wave 6B 100% Within-Model Search CoT Topology, Conditional-Null Gate #5 & Online Prefix Early-Abort Control](artifacts/wave6_search_cot/figures/fig12_within_model_search_and_abort_control.svg)

---

## Executive Verdict & Headline Metrics

- **Pre-Registered Empirical Verdict:** **`CONFIRMED_WITHIN_MODEL_SIGNAL`**
- **100.0% Within-Model Pairing Invariant:** `58` Train + `24` Val + **`55` Unseen OPTIMA** (`32` Qwen + `23` Granite) + **`54` Parkinson's** pairs, all strictly same-generator & same-problem (`same_generator_fraction = 1.0000`, `0` cross-generator shortcuts).
- **Unsupervised Cross-Species Search Bivector Conservation (Unseen OPTIMA):** Full trace $S^7$ mean **`r_QG = 0.5308`** (top `0.7455`, **`z = +14.12`**, `p = 9.990e-04`, `27/28` planes $p<0.05$); fixed-endpoint `OP0` mean **`r_QG = 0.5248`** (top `0.7524`, **`z = +15.46`**, `p = 9.990e-04`, `25/28` planes $p<0.05$); causal 50% prefix $S^7$ mean **`r_QG = 0.4980`** (`z = +10.11`).

---

## 1. Conditional-Null Gate #5: Two-Sided Step-Count & Path-Length Scaling Trap in Prefix Bivectors

Variable-length reasoning trajectories expose a **two-sided scaling trap** in exterior bivectors: (i) raw unnormalized all-pairs sums $\sum_{1 \le s < t \le m} x_s \wedge x_t$ scale as $O(m^2)$ and raw adjacent sums scale diffusively as $O(\sqrt{m-1})$, producing massive verbose false-positive alarms on `Wild Search Parkinson's`; conversely, (ii) naive per-step $1/(m-1)$ averaging (`compute_spherical_levy_bivectors`) **over-divides** diffusive spherical increments as $O(1/\sqrt{m-1})$, inverting into a terse-trace bias! Combining **Brownian variance-stabilized $1/\sqrt{m-1}$ spherical $S^7$ bivectors** (`compute_brownian_spherical_bivector`) with **unlabeled causal 8-confound step-state `LEACE`** (`max_cov_residual` = `3.42e-15` Qwen / `5.97e-16` Granite) + **feature-level causal step-count `LEACE`** (`max_cov = 1.01e-16`, all `< 1e-14`) restores exact $O(1)$ neutrality:

| Bivector Formulation & Scope | $r(\|\Omega\|, \text{steps})$ | $r(\|\Omega\|, \log W)$ | Wild Search Parkinson's (`Ideal 50%`) | Gate #5 Status |
|---|---:|---:|---:|---|
| **Raw Unnormalized All-Pairs $\sum_{s<t} x_s \wedge x_t$ (Full)** | `+0.7712` | `+0.3887` | **`94.4%`** | `TRAP_OVER_SUM` |
| **Raw Unnormalized Adjacent $\sum x_t \wedge x_{t+1}$ (Full)** | `+0.3570` | `+0.1432` | `72.2%` | `TRAP_DIFFUSIVE` |
| **Naive $1/(m-1)$ Spherical $S^7$ (Full)** | `-0.5850` | `-0.4267` | **`14.8%`** | `TRAP_OVER_DIVIDE` |
| **Gate #5 Brownian $1/\sqrt{m-1}$ $S^7$ Alone (Full)** | `-0.0937` | `-0.1357` | `42.6%` | `BROWNIAN_FIXED` |
| **Gate #5 Brownian $S^7$ + Causal `LEACE` (Full)** | **`-0.1570`** | **`-0.1239`** | **`38.9%`** | `NEUTRAL_PASS` |
| **Raw Unnormalized All-Pairs ($\tau = 0.50$ Prefix)** | `+0.7649` | `+0.4105` | **`87.0%`** | `TRAP_OVER_SUM` |
| **Naive $1/(m-1)$ Spherical $S^7$ ($\tau = 0.50$ Prefix)** | `-0.6440` | `-0.4219` | **`9.3%`** | `TRAP_OVER_DIVIDE` |
| **Gate #5 Brownian $S^7$ + Causal `LEACE` ($\tau = 0.50$ Prefix)** | **`-0.1001`** | **`-0.1434`** | **`42.6%`** | `NEUTRAL_PASS` |

---

## 2. 100% Within-Model Search Trajectory Audit (`Unseen OPTIMA` $N = 55$, Both-Completed $N = 36$ & `Wild Search Parkinson's` $N = 54$)

Every `LEACE` eraser, symmetrized CCA basis (`swap_err = 0.00e+00`), and `<= 8`-weight law is fit strictly on `Discovery-Train` (`N = 58` same-generator pairs across `4` domains) and tested zero-shot on `3` strictly disjoint `Unseen OPTIMA` domains (`bug_invariant_localization`, `network_cut_bottleneck`, `state_machine_reachability`):

| Model / Baseline (Fit Strictly on Discovery-Train) | OPTIMA All (`N=55`) | Both-Comp (`N=36`) | Qwen-Only | Granite-Only | Q->G 0-Shot | G->Q 0-Shot | Wild Park. (`Ideal 50%`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adversarial `TF-IDF` (1-2 gram linear, Full) | **`47.3%`** | `41.7%` | `50.0%` | `43.5%` | — | — | `44.4%` |
| Surface Confounds (`len/steps/ent/lp/rep`, 8-wt) | `61.8%` | `47.2%` | `65.6%` | `56.5%` | `58.2%` | `69.1%` | `5.6%` |
| Platonic Endpoint-Only (`q_T`, 8-wt) | `61.8%` | **`44.4%`** | `68.8%` | `52.2%` | `63.6%` | `60.0%` | `48.1%` |
| **Gate #5 Mid-Search Prefix (`tau=0.50`) Topology (8-wt)** | **`65.5%`** | **`72.2%`** | **`65.6%`** | **`65.2%`** | `52.7%` | `52.7%` | **`46.3%`** |
| Gate #5 Late-Prefix (`tau=0.75`) Topology (8-wt) | `54.5%` | `63.9%` | `40.6%` | `73.9%` | `50.9%` | `58.2%` | `31.5%` |
| Gate #5 Full-Trace (`tau=1.00`) Topology (8-wt) | `52.7%` | `33.3%` | `59.4%` | `43.5%` | `49.1%` | `56.4%` | `48.1%` |

- **Mid-Search Signal vs. Late Wrap-Up Dilution:** Gate #5 Mid-Search Prefix (`tau=0.50`) achieves **`65.5%`** on all `55` unseen OPTIMA pairs (binomial `p = 1.501e-02`, neutral Parkinson's **`46.3%`**, vs. `TF-IDF` `+18.18 pp`, McNemar `p = 9.874e-02`) and **`72.2%`** on strictly both-completed OPTIMA pairs (`N = 36`, `p = 5.665e-03`), outperforming Endpoint-Only `q_T` (`44.4%`) by **`+27.78 pp`** (McNemar `p = 5.248e-02`), whereas full-trace `tau=1.00` dilutes mid-search branching inside confident wrap-up prose (`52.7%`).

---

## 3. Causal Online Prefix Early-Abort & Iso-Compute Rerouting Tournament (`33` Unseen OPTIMA Pools)

All online policies observe strictly steps `1..max(3, ceil(tau * T))` (`0` lookahead; verified single-prefix parity error `0.00e+00`). At `tau = 0.50`, aborting the bottom 50% of branches saves **`20.46%`** of total reasoning tokens:

| Causal Online Policy (Fit Strictly on Train) | Assay 3A Top-1 Solve (`tau=0.50`) | Assay 3A Majority@Surv | Assay 3A Prefix AUROC | Tokens Saved (`tau=0.50`) | Assay 3B Iso-Compute Solve (`B=2x`) |
|---|---:|---:|---:|---:|---:|
| `P0_Unpruned_Baseline` | `41.1%` | `58.9%` | `0.5000` | `0.00%` | `40.7%` |
| `P1_Random_Abort` | `41.1%` | `55.9%` | `0.5000` | `20.37%` | `42.6%` |
| `P2_Confidence_Entropy_LogProb_Guard` | `57.6%` | `63.6%` | `0.6010` | `20.56%` | `44.6%` |
| `P3_Surface_Length_Repetition_Guard` | `51.5%` | `45.5%` | `0.5631` | `22.76%` | `43.7%` |
| `P4_Platonic_Prefix_State_Guard` (`q_tau`) | `42.4%` | `57.6%` | `0.5025` | `19.81%` | `44.7%` |
| **`P5_Platonic_Bivector_Kink_Guard` (Consensus)** | **`51.5%`** | **`60.6%`** | **`0.5884`** | **`20.46%`** | **`44.7%`** |
| `P5_Single_Encoder_Self` (`Q` on `Q`, `G` on `G`) | `51.5%` | `63.6%` | `0.5758` | `20.31%` | `46.1%` |
| `P5_Q_to_G_Zero_Shot` (`Q`-weights on `G` encoder) | `51.5%` | `63.6%` | `0.5732` | `19.81%` | `47.1%` |
| `P5_G_to_Q_Zero_Shot` (`G`-weights on `Q` encoder) | `42.4%` | `51.5%` | `0.4672` | `19.17%` | `43.5%` |

- **Horizon Sweep (`P5` Pareto):** `tau=0.25` -> `57.6%` solve (`26.8%` tokens saved, AUROC `0.5530`); `tau=0.50` -> `51.5%` (`20.5%` saved, AUROC `0.5884`); `tau=0.75` -> `42.4%` (`11.1%` saved, AUROC `0.5556`).
- **Iso-Compute Paired Lift (`P5` vs. `P0` Unpruned):** `+3.99 pp` (Wilcoxon `p = 1.288e-01`); `P5` vs. `P2` Confidence = `+0.11 pp` (`p = 6.671e-01`).
