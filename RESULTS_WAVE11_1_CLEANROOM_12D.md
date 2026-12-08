# Wave 11.1 (`wave11_1_cleanroom_12d_cycles`): Clean-Room Verification of `12D` Chiral Wilson 3-Cycles & Topological Loop Closure in Pure Pre-Trained Base Models

## Executive Summary & Two-Tier Verdict

Wave 11.1 is a surgical, falsification-first clean-room verification of Wave 11 Pilot C (`W11-C2`, which passed `8/9` gates in Wave 11 on `6`-step tagged sequences but was held back by `Gate #6 R^2 = 0.1584`). Every single defect audited in Wave 11 Pilot C was eliminated **without weakening a single falsification gate threshold**:

1. **Zero Explicit State-ID Tags & Zero Lookahead Crutches:** `0` `[S1_...]`/`[S2_...]`/`[S3_...]` tags, `0` Wave 11 state names, and `0` next-step lookahead clauses across all `1,500` trajectories (`1,440` main quadruples across `6` disjoint sciences + `60` Parkinson's register controls).
2. **Exact `13`-Step (`12`-Transition) Closed Loops + Brownian-Bridge Detrending:** Closing Step `13` (`t = 12`) reuses Step `1`'s (`t = 0`) exact observation text; per-trajectory Brownian-bridge detrending removes context-accumulation linear drift to `0.00e+00` with `0.00e+00` attenuation of period-3 harmonics and zero cross-prompt statistics.
3. **Stutter-Free Thue-Morse Detailed Balance (`T_eq`) & Open `2`-Bridge Hinge (`T_hinge`):** `0` self-stutters (`s_t != s_{t+1}` everywhere); `T_fwd`, `T_rev`, and `T_eq` share `100%` identical observation and word multisets (`5a, 4b, 4c`), `T_eq` zeroes both net winding and 1st-moment SSM decay (`[+1, -1, -1, +1]` / `[-1, +1, +1, -1]`), and `T_hinge` omits one rotating bridge (`20/20/20` per science).
4. **Unsupervised `Discovery-Train` $S_3$ Centroid Gauge Alignment + Full-Rank `13`-Step Exterior Hierarchy:** Static macro-state centroids on `Discovery-Train` are aligned over $S_3$ (zero chirality labels, zero `Val`/`OPTIMA` access) prior to fitting `Fl(4,8,12)`, and `4` lexically distinct observational phrasings per macro-state restore full rank `12` (`lambda_6 > 0`, `|Pf_12| > 0`, `|chi_Hodge_12d| > 0`) on single `13`-step trajectories.

- **Stage B Offline Suite Runtime:** `15.46 s` (`< 20 s` budget: `True`), Peak RSS `0.843 GB` (`<= 2.0 GB`: `True`), `zero_torch = True`, `zero_transformers = True`, `seed = 42`.
- **Stage A Compact Vault Footprint:** `17.48 MiB` (`<= 20.0 MiB`: `True`).
- **Two-Tier Promotion Counts (Un-weakened Gates `#1-#9` + Parkinson's `50% +- 8%` + `BH-FDR q < 0.01`):**
  - **`TIER_1_UNIVERSAL_CROSS_SUBSTRATE`**: **`0`**
  - **`TIER_2_ATTENTION_SPECIFIC_CIRCUIT`**: **`0`**
  - **`REJECTED_REDUCIBLE_OR_NULL`**: **`3`**

---

## 1. Two-Tier Clean-Room Promotion Table (All 3 Pre-Registered `12D` Candidates)

| ID | Candidate (`12D`) | Primary Substrate | Blind OPTIMA AUROC (`95% CI`) | `Gate #6` (`<0.02`) | `Gate #8` (`k>=0.20, z>=3.5`) | `Gate #9` (`R2_lo<0.02, p<5e-3`) | Parkinson's (`50%+-8%`) | `BH-FDR q` | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `W11.1-C2` | 12D Chiral Wilson 3-Cycle Orientation (T_fwd vs T_rev) | `Tier2_Attn_QG_CCA` | **0.3525** (`[0.281, 0.411]`, `p=9.99e-01`) | `0.0000` (PASS) | `k=0.307, z=-0.94` (FAIL) | `R2_lo=0.0000, lift=-0.055, p=9.98e-01` (FAIL) | Reg=63.3% (FAIL); OppSign=43/120 (35.8%); O(4)^3=2.0e-17 | `1.00e+00` | **REJECTED_REDUCIBLE_OR_NULL** |
| `W11.1-C3` | 12D Topological Triangle Closure ({T_fwd, T_rev} vs T_hinge) | `Tier1_3Species_CCA` | **0.9760** (`[0.963, 0.987]`, `p=9.99e-04`) | `0.0000` (PASS) | `k=0.328, z=+1.30` (FAIL) | `R2_lo=0.0000, lift=+0.000, p=1.00e+00` (FAIL) | Reg=56.7% (PASS); DryCyc>AlarmEq=86.7% | `1.00e+00` | **REJECTED_REDUCIBLE_OR_NULL** |
| `W11.1-C1` | 12D Stutter-Free Thue-Morse Detailed Balance ({T_fwd, T_rev} vs T_eq) | `Tier1_3Species_CCA` | **0.9979** (`[0.996, 1.000]`, `p=9.99e-04`) | `0.0000` (PASS) | `k=0.333, z=+1.12` (FAIL) | `R2_lo=0.0463, lift=-0.014, p=9.88e-01` (FAIL) | Reg=60.0% (FAIL); DryCyc>AlarmEq=93.3% | `1.00e+00` | **REJECTED_REDUCIBLE_OR_NULL** |

---

## 2. Direct Clean-Room Comparison: Wave 11 (`6`-Step w/ Tags & Lookahead) vs. Wave 11.1 (`13`-Step Tag-Free Clean-Room)

| Metric (`Tier1_3Species_CCA` unless noted) | Wave 11 (`6`-Step, Tags + Lookahead) | Wave 11.1 (`13`-Step, Tag-Free Clean-Room) | Delta / Interpretation |
| :--- | :---: | :---: | :--- |
| `C2` Blind Unseen-Science `OPTIMA` AUROC (`T_fwd` vs `T_rev`) | `0.7497` | **`0.1147`** | `-0.6350` |
| `C2` Within-Quadruple Opposite-Sign Rate (`120` OPTIMA pairs) | `83.3%` | **`55.8%`** | `-27.5 pp` |
| `C2` `Gate #6` Nonlinear Nuisance `R^2` (`< 0.02` required) | `0.1584` (FAIL) | **`0.0000`** (PASS) | `-0.1584` |
| `C2` `Gate #8` Irreducibility (`kappa_irred`, `z_shuf`) | `k=0.335, z=+11.54` | **`k=0.279, z=+0.12`** | `dz=-11.43` |
| `C2` `Gate #9` Lower-Order `R^2_lo` / Held-Out Lift (`p`) | `R2=0.0000, lift=+0.104 (p=1.0e-03)` | **`R2=0.0000, lift=-0.173 (p=1.0e+00)`** | Clean-room lift above `1D-8D` |
| `C2` `Parkinson's` Register Neutrality (`50% +- 8%`) | `50.0%` | **`43.3%`** | Neutrality check |
| Standalone `Qwen3-4B-Base L18` `C2` OPTIMA AUROC | `0.4767` | **`0.5157`** | `+0.0390` |
| Standalone `Granite-3.1-2b-base L20` `C2` OPTIMA AUROC | `0.9403` | **`0.2227`** | `-0.7176` |
| Standalone `Mamba-2.8b-hf L32` (`0` Attn) `C2` OPTIMA AUROC | `0.7038` | **`0.4820`** | `-0.2218` |
| `C1` Detailed Balance `Gate #9` Lower-Only AUROC (`c->c` fix) | `1.0000` (`lift=+0.000`) | **`0.9969`** (`lift=-0.014`) | Self-stutter removed! |
| `C3` Topological Closure (`T_cyc` vs `T_hinge`, NEW) | *(not tested)* | **`OPT=0.9760, lift=+0.000 (p=1.0e+00)`** | New 2-bridge control |

---

## 3. Unsupervised `Discovery-Train` $S_3$ Centroid Gauge Alignment & Full-Rank `13`-Step Exterior Diagnostics

Static macro-state centroids on `Discovery-Train` were aligned to reference science `biochemical_futile_cycles` (`#0`) using static means only (zero `T_fwd`/`T_rev` labels, zero `Val`/`OPTIMA` access):

| CCA Space | `biochemical_futile_cycles` | `power_grid_ssr` | `microbial_rps_ecology` |
| :--- | :---: | :---: | :---: |
| `Tier1_3Species_CCA` | `pi=(0, 1, 2)` (`sgn=+1`) | `pi=(0, 1, 2)` (`sgn=+1`) | `pi=(1, 0, 2)` (`sgn=-1`) |
| `Tier2_Attn_QG_CCA` | `pi=(0, 1, 2)` (`sgn=+1`) | `pi=(0, 1, 2)` (`sgn=+1`) | `pi=(1, 0, 2)` (`sgn=-1`) |

- **Algebraic Full-Rank `13`-Step Verification (`Tier1_3Species_CCA`, Unseen OPTIMA):**
  - Open `13`-step LEACE path (`rank(P_13) = 12`): `min(lambda_6) = 0.000007`, `mean(lambda_6) = 0.001646`, **`Pf_12 != 0` on `100.0%`** of OPTIMA trajectories (`mean |Pf_12| = 3.273e-09`, `mean |chi_Hodge_12d| = 0.00262`).
  - Closed Brownian-bridge `12`-cycle (`Z_ring`, `z_12 == z_0`, zero periodic mean): `5` active Cartan planes (`lambda_5 > 0`, nonzero `924`-component cubic 6-form `||omega^(3)/3!||_2 > 0`; exact `rank(C_12) = 10` identity).
  - **Orthogonal Chiral Check (`12D` open `chi_Hodge` & `Pf_12` on `W11.1-C2`):** `chi_Hodge_12d` OPTIMA AUROC = `0.5616` (`r` vs `I_cycle_norm` = `+0.1256`); `Pf_12` OPTIMA AUROC = `0.5396` (`r` vs `I_cycle_norm` = `+0.0189`).
  - **Exact Gauge & Symmetry Verification (`Tier1_3Species_CCA`, OPTIMA):** $O(4)^3$ gauge error = `2.78e-17`, time-reversal antisymmetry error = `0.00e+00`.

### 3.1 Mechanistic Falsification Proof: Why Tag-Free 3-Cycles Are Domain-Specific `2D` Planes & `8D` Pairwise Flux

Forensic geometry across BOTH the `12D` `Tier1_3Species_CCA` subspace AND the full `192D` ambient Stiefel space of every single Base model isolates the exact mechanistic cause behind all three clean-room falsifications:

1. **Tag-Induced Cross-Science Alignment in Wave 11 vs. Exact Orthogonality in Wave 11.1 (`W11.1-C2`):**
   - Inside each individual science, pure Base models still represent `T_fwd` vs. `T_rev` as strongly antipodal bivectors (`cos(Om_fwd, Om_rev)` in `Tier1_3Species_CCA`: `biochemical = -0.953`, `power_grid = -0.957`, `catalytic = -0.802`, `algebraic = -0.745`).
   - **However, `95.8%–99.5%` of each science's chiral bivector energy in `12D` (`88.0%–98.2%` across `5/6` sciences in full `192D`!) sits inside a SINGLE `2D` PLANE** (since three zero-mean macro-state centroids span a `2D` triangle, not a `12D` manifold), and the `2D` planes of disjoint sciences are **mutually orthogonal** once `[S1]`/`[S2]`/`[S3]` tags and lookahead pointers are removed: `cos(Om_odd(catalytic), Om_odd(algebraic))` collapsed from **`+0.723`** (Wave 11 with tags) to **`-0.193`** in `12D` (`+0.004` Qwen3, `-0.020` Granite, `-0.100` Mamba in full `192D`!).
   - **Adversarial `Gate #8` `R_opt` Collapse Proof:** In unrotated `Fl(4,8,12)` rooms, projecting the orthogonal `OPTIMA` `2D` planes across arbitrary `Train` room axes produces an apparent cross-brick Wilson contrast (`obs = 0.012510, z_unrot = +11.91`), yet `Gate #8`'s adversarial `O(12)` Cayley rotation `R_opt` packs the `2D (+) 2D` planes cleanly into diagonal `4D` blocks, collapsing the cross-brick invariant by **`62.9x`** (`obs = 0.000199, z = +0.12`, FAIL).
2. **Kirchhoff Edge-Flux & Reciprocal Hinge Cancellation (`W11.1-C1` & `W11.1-C3`):**
   - Removing Wave 11's `c -> c` stutter (`0` self-stutters, exact Thue-Morse `[+1,-1,-1,+1]` balance) and introducing the open `2`-bridge oscillator `T_hinge` confirms that **both** `T_cyc vs. T_eq` (`OPT = 0.9979`) and `T_cyc vs. T_hinge` (`OPT = 0.9760`) are `100%` reducible to `8D` pairwise directed edge flux under `Gate #9` (`lo = 0.997 -> 0.983` on `C1`; `lo = 1.000 -> 1.000` on `C3`): both `T_eq` and reciprocal `T_hinge` traverse every active edge equally forward and backward, collapsing `||M_ab||_F` across all three bridges (`0.20–0.23` vs. `0.30–0.42` for closed cycles), whereas bridge-norm-invariant `|I_cycle_norm|` collapses to `0.5409` (`C3`) and `0.5256` (`C1`).

| Full `192D` Ambient Base Model | Plane-1 (`2D`) Energy (`biochem / power / micro / locks / cat / alg`) | Mean Cross-Science Cosine (`[min, max]`) | `cos(catalytic, algebraic)` (Wave 11 w/ tags: `+0.723`) |
| :--- | :---: | :---: | :---: |
| `Qwen3-4B-Base L18 (`192D`)` | `88.3% / 88.0% / 60.6% / 94.1% / 97.1% / 91.6%` | `-0.008` (`[-0.101, +0.076]`) | **`+0.004`** |
| `Granite-3.1-2b-base L20 (`192D`)` | `95.2% / 90.8% / 64.7% / 94.2% / 96.9% / 96.5%` | `+0.004` (`[-0.088, +0.068]`) | **`-0.020`** |
| `Mamba-2.8b-hf L32 (`192D`)` | `89.8% / 86.7% / 63.2% / 90.0% / 98.2% / 94.9%` | `-0.013` (`[-0.105, +0.042]`) | **`-0.100`** |

---

## 4. Full 8-Substrate Breakdown (`Tier 1`, `Tier 2`, Leave-One-Out Pairs & Standalone Models)

### 4.1 `W11.1-C2`: `12D` Chiral Wilson 3-Cycle Orientation (`T_fwd` vs. `T_rev`)

| Substrate | OPTIMA AUROC (`p`) | `Gate #6 R^2` | `Gate #8` (`k`, `z`) | `Gate #9` (`R2_lo`, `lo->cmb`, `lift`, `p`) | Parkinson's Reg | All Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tier1_3Species_CCA` | `0.1147` (`1.0e+00`) | `0.0000` (PASS) | `0.279, +0.12` (FAIL) | `0.0000, 0.517->0.343 (-0.173, p=1.0e+00)` (FAIL) | `43.3%` (PASS) | **FAIL** |
| `Tier2_Attn_QG_CCA` | `0.3525` (`1.0e+00`) | `0.0000` (PASS) | `0.307, -0.94` (FAIL) | `0.0000, 0.592->0.537 (-0.055, p=1.0e+00)` (FAIL) | `63.3%` (FAIL) | **FAIL** |
| `Q_plus_G_no_Mamba` | `0.2855` (`1.0e+00`) | `0.0000` (PASS) | `0.311, -0.14` (FAIL) | `0.0000, 0.484->0.306 (-0.178, p=1.0e+00)` (FAIL) | `53.3%` (PASS) | **FAIL** |
| `G_plus_M_no_Qwen3` | `0.0602` (`1.0e+00`) | `0.0000` (PASS) | `0.250, +1.06` (FAIL) | `0.0000, 0.562->0.301 (-0.261, p=1.0e+00)` (FAIL) | `56.7%` (PASS) | **FAIL** |
| `Q_plus_M_no_Granite` | `0.3337` (`1.0e+00`) | `0.0000` (PASS) | `0.310, +0.33` (FAIL) | `0.0000, 0.609->0.412 (-0.197, p=1.0e+00)` (FAIL) | `56.7%` (PASS) | **FAIL** |
| `qwen3` | `0.5157` (`3.5e-01`) | `0.0000` (PASS) | `0.348, +1.65` (FAIL) | `0.0000, 0.541->0.371 (-0.170, p=1.0e+00)` (FAIL) | `56.7%` (PASS) | **FAIL** |
| `granite` | `0.2227` (`1.0e+00`) | `0.0000` (PASS) | `0.309, -1.16` (FAIL) | `0.0754, 0.459->0.295 (-0.163, p=1.0e+00)` (FAIL) | `60.0%` (FAIL) | **FAIL** |
| `mamba` | `0.4820` (`6.7e-01`) | `0.0066` (PASS) | `0.250, +2.08` (FAIL) | `0.0000, 0.503->0.371 (-0.132, p=1.0e+00)` (FAIL) | `60.0%` (FAIL) | **FAIL** |

### 4.2 `W11.1-C3`: `12D` Topological Triangle Closure (`{T_fwd, T_rev}` vs. `T_hinge`)

| Substrate | OPTIMA AUROC (`p`) | `Gate #6 R^2` | `Gate #8` (`k`, `z`) | `Gate #9` (`R2_lo`, `lo->cmb`, `lift`, `p`) | Parkinson's Reg | All Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tier1_3Species_CCA` | `0.9760` (`1.0e-03`) | `0.0000` (PASS) | `0.328, +1.30` (FAIL) | `0.0000, 1.000->1.000 (+0.000, p=1.0e+00)` (FAIL) | `56.7%` (PASS) | **FAIL** |
| `Tier2_Attn_QG_CCA` | `0.9689` (`1.0e-03`) | `0.2829` (FAIL) | `0.362, -1.01` (FAIL) | `0.0000, 1.000->1.000 (+0.000, p=1.0e+00)` (FAIL) | `30.0%` (FAIL) | **FAIL** |
| `Q_plus_G_no_Mamba` | `0.9872` (`1.0e-03`) | `0.0000` (PASS) | `0.358, +2.35` (FAIL) | `0.0000, 1.000->1.000 (+0.000, p=1.0e+00)` (FAIL) | `63.3%` (FAIL) | **FAIL** |
| `G_plus_M_no_Qwen3` | `0.9932` (`1.0e-03`) | `0.0000` (PASS) | `0.299, +1.53` (FAIL) | `0.0000, 1.000->1.000 (+0.000, p=1.0e+00)` (FAIL) | `53.3%` (PASS) | **FAIL** |
| `Q_plus_M_no_Granite` | `0.9799` (`1.0e-03`) | `0.0000` (PASS) | `0.337, -2.48` (FAIL) | `0.0000, 1.000->1.000 (+0.000, p=1.0e+00)` (FAIL) | `43.3%` (PASS) | **FAIL** |
| `qwen3` | `0.9314` (`1.0e-03`) | `0.0000` (PASS) | `0.384, -0.52` (FAIL) | `0.0000, 1.000->1.000 (-0.000, p=1.0e+00)` (FAIL) | `46.7%` (PASS) | **FAIL** |
| `granite` | `0.9834` (`1.0e-03`) | `0.0000` (PASS) | `0.356, +1.62` (FAIL) | `0.0000, 1.000->1.000 (+0.000, p=1.0e+00)` (FAIL) | `43.3%` (PASS) | **FAIL** |
| `mamba` | `0.9503` (`1.0e-03`) | `0.0000` (PASS) | `0.308, +5.22` (PASS) | `0.0000, 1.000->1.000 (+0.000, p=1.0e+00)` (FAIL) | `40.0%` (FAIL) | **FAIL** |

### 4.3 `W11.1-C1`: Stutter-Free Thue-Morse Detailed Balance (`{T_fwd, T_rev}` vs. `T_eq`)

| Substrate | OPTIMA AUROC (`p`) | `Gate #6 R^2` | `Gate #8` (`k`, `z`) | `Gate #9` (`R2_lo`, `lo->cmb`, `lift`, `p`) | Parkinson's Reg | All Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tier1_3Species_CCA` | `0.9979` (`1.0e-03`) | `0.0000` (PASS) | `0.333, +1.12` (FAIL) | `0.0463, 0.997->0.983 (-0.014, p=9.9e-01)` (FAIL) | `60.0%` (FAIL) | **FAIL** |
| `Tier2_Attn_QG_CCA` | `0.8766` (`1.0e-03`) | `0.0000` (PASS) | `0.349, -0.10` (FAIL) | `0.3947, 0.915->0.915 (-0.000, p=5.5e-01)` (FAIL) | `36.7%` (FAIL) | **FAIL** |
| `Q_plus_G_no_Mamba` | `0.9947` (`1.0e-03`) | `0.0000` (PASS) | `0.364, +2.52` (FAIL) | `0.0000, 0.997->0.987 (-0.011, p=9.8e-01)` (FAIL) | `53.3%` (PASS) | **FAIL** |
| `G_plus_M_no_Qwen3` | `0.9935` (`1.0e-03`) | `0.0000` (PASS) | `0.305, +3.87` (PASS) | `0.0000, 0.998->0.997 (-0.001, p=4.2e-01)` (FAIL) | `53.3%` (PASS) | **FAIL** |
| `Q_plus_M_no_Granite` | `0.9568` (`1.0e-03`) | `0.0000` (PASS) | `0.343, -1.66` (FAIL) | `0.0000, 0.992->0.989 (-0.004, p=5.6e-01)` (FAIL) | `46.7%` (PASS) | **FAIL** |
| `qwen3` | `0.9265` (`1.0e-03`) | `0.0000` (PASS) | `0.386, -0.49` (FAIL) | `0.0000, 0.920->0.939 (+0.018, p=1.0e-03)` (PASS) | `46.7%` (PASS) | **FAIL** |
| `granite` | `0.9859` (`1.0e-03`) | `0.0000` (PASS) | `0.361, +1.26` (FAIL) | `0.0000, 0.999->0.971 (-0.028, p=1.0e+00)` (FAIL) | `46.7%` (PASS) | **FAIL** |
| `mamba` | `0.9370` (`1.0e-03`) | `0.0000` (PASS) | `0.316, +1.18` (FAIL) | `0.0145, 0.976->0.973 (-0.002, p=9.8e-01)` (FAIL) | `50.0%` (PASS) | **FAIL** |

---

## 5. Per-Science Generalization Breakdown (All 6 Disjoint Sciences, `Tier1_3Species_CCA` & `Tier2_Attn_QG_CCA`)

| Science (Split) | `T1 C2` Chiral | `T2 C2` Chiral | `T1 C3` Closure | `T1 C1` Thue-Morse DB |
| :--- | :---: | :---: | :---: | :---: |
| `biochemical_futile_cycles` (Discovery-Train) | `0.5297` | `0.5594` | `0.9801` | `0.9553` |
| `power_grid_ssr` (Discovery-Train) | `1.0000` | `0.9931` | `1.0000` | `1.0000` |
| `microbial_rps_ecology` (Discovery-Train) | `0.5436` | `0.0956` | `0.7875` | `0.7326` |
| `distributed_lock_deadlocks` (Discovery-Val) | `0.5253` | `0.2756` | `0.9746` | `0.9664` |
| `catalytic_reaction_networks` (Unseen OPTIMA) | `0.2047` | `0.3425` | `0.9838` | `0.9987` |
| `algebraic_proof_loops` (Unseen OPTIMA) | `0.0475` | `0.3472` | `0.9660` | `0.9978` |

### Discovery-Train Nonlinear Nuisance-Erasure Ablation Check (`Train` inner-CV `R^2 >= 0.01` trigger)

- **`W11.1-C2` (`Tier1_3Species_CCA`)**: Triggered (`Train inner-CV R^2 = 0.0108`): Train-erased `OPTIMA AUROC = 0.2171` (`p=1.00e+00`), `Gate #6 R^2 = 0.0000` (PASS), `Parkinson's Reg = 43.3%` (PASS).
- **`W11.1-C3` (`Tier1_3Species_CCA`)**: Triggered (`Train inner-CV R^2 = 0.6814`): Train-erased `OPTIMA AUROC = 0.3998` (`p=9.98e-01`), `Gate #6 R^2 = 0.0000` (PASS), `Parkinson's Reg = 10.0%` (FAIL).
- **`W11.1-C1` (`Tier1_3Species_CCA`)**: Triggered (`Train inner-CV R^2 = 0.3105`): Train-erased `OPTIMA AUROC = 0.6780` (`p=9.99e-04`), `Gate #6 R^2 = 0.0000` (PASS), `Parkinson's Reg = 33.3%` (FAIL).

---

## 6. 5-Layer Clean-Room Xeno-Cards & Tomographic Visual

![Wave 11.1 Clean-Room 12D Cycles Tomographic Figure](artifacts/wave11_1_cleanroom_12d_cycles/figures/fig_wave11_1_cleanroom_12d_cycles.svg)

### `XC-W11.1-C2` — 12D Chiral Wilson 3-Cycle Orientation (T_fwd vs T_rev) (`DIAGNOSTIC_CLEANROOM_POSTMORTEM` | `REJECTED_REDUCIBLE_OR_NULL`)

- **Primary Substrate:** `Tier2_Attn_QG_CCA` | **Promoted:** `False`
- **Blocking Gates:** `Gate #8 irreducibility kappa=0.307, z=-0.94; Gate #9 lower-order sufficiency R^2_lo=0.0000, lift=-0.0547, p=9.98e-01; Parkinson's neutrality fail (Reg=63.3% (FAIL); OppSign=43/120 (35.8%); O(4)^3=2.0e-17); BH-FDR q=1.00e+00 >= 0.01`
- **Layer 1 (Algebraic Species):** `kappa_irred = 0.307`, `Gate #8 z = -0.94`, `O(4)^3 err = 2.0e-17`, `T-rev err = 0.0e+00`, `mean |Pf_12|_open = 6.592e-09`, `mean |chi_Hodge_12d|_open = 0.00361`.
- **Layer 2 (Cross-Domain Isomorphism):** `Domain Entropy H = 0.8952` across `6` disjoint sciences (`per_science_aucs = {"algebraic_proof_loops": 0.3472, "biochemical_futile_cycles": 0.5594, "catalytic_reaction_networks": 0.3425, "distributed_lock_deadlocks": 0.2756, "microbial_rps_ecology": 0.0956, "power_grid_ssr": 0.9931}`).
- **Layer 3 (Tuning-Fork Quadruple):** Tag-free, lookahead-free `13`-step closed loops (`T_fwd`, `T_rev`, stutter-free Thue-Morse `T_eq`, open `2`-bridge `T_hinge`).
- **Layer 4 (Tomographic Visual):** [fig_wave11_1_cleanroom_12d_cycles.svg](artifacts/wave11_1_cleanroom_12d_cycles/figures/fig_wave11_1_cleanroom_12d_cycles.svg) (zero UMAP/t-SNE).
- **Layer 5 (White-Box Symbolic Law, `1` weight(s)):** `s(x) = +0.4021*I_cycle_norm_signed -0.0012` (`Val = 0.2756`, `Blind OPTIMA = 0.3525`, `95% CI = [0.2809, 0.4112]`, `p = 9.99e-01`).

### `XC-W11.1-C3` — 12D Topological Triangle Closure ({T_fwd, T_rev} vs T_hinge) (`DIAGNOSTIC_CLEANROOM_POSTMORTEM` | `REJECTED_REDUCIBLE_OR_NULL`)

- **Primary Substrate:** `Tier1_3Species_CCA` | **Promoted:** `False`
- **Blocking Gates:** `Gate #8 irreducibility kappa=0.328, z=+1.30; Gate #9 lower-order sufficiency R^2_lo=0.0000, lift=+0.0000, p=1.00e+00; BH-FDR q=1.00e+00 >= 0.01`
- **Layer 1 (Algebraic Species):** `kappa_irred = 0.328`, `Gate #8 z = +1.30`, `O(4)^3 err = 2.8e-17`, `T-rev err = 0.0e+00`, `mean |Pf_12|_open = 3.273e-09`, `mean |chi_Hodge_12d|_open = 0.00262`.
- **Layer 2 (Cross-Domain Isomorphism):** `Domain Entropy H = 0.9918` across `6` disjoint sciences (`per_science_aucs = {"algebraic_proof_loops": 0.966, "biochemical_futile_cycles": 0.9801, "catalytic_reaction_networks": 0.9838, "distributed_lock_deadlocks": 0.9746, "microbial_rps_ecology": 0.7875, "power_grid_ssr": 1.0}`).
- **Layer 3 (Tuning-Fork Quadruple):** Tag-free, lookahead-free `13`-step closed loops (`T_fwd`, `T_rev`, stutter-free Thue-Morse `T_eq`, open `2`-bridge `T_hinge`).
- **Layer 4 (Tomographic Visual):** [fig_wave11_1_cleanroom_12d_cycles.svg](artifacts/wave11_1_cleanroom_12d_cycles/figures/fig_wave11_1_cleanroom_12d_cycles.svg) (zero UMAP/t-SNE).
- **Layer 5 (White-Box Symbolic Law, `4` weight(s)):** `s(x) = +1.3226*wedge3_6form_ring +1.1816*abs_I_cycle +1.1661*wilson_fro_norm +0.5256*abs_pfaffian_12d_open +1.5193` (`Val = 0.9746`, `Blind OPTIMA = 0.9760`, `95% CI = [0.9634, 0.9868]`, `p = 9.99e-04`).

### `XC-W11.1-C1` — 12D Stutter-Free Thue-Morse Detailed Balance ({T_fwd, T_rev} vs T_eq) (`DIAGNOSTIC_CLEANROOM_POSTMORTEM` | `REJECTED_REDUCIBLE_OR_NULL`)

- **Primary Substrate:** `Tier1_3Species_CCA` | **Promoted:** `False`
- **Blocking Gates:** `Gate #8 irreducibility kappa=0.333, z=+1.12; Gate #9 lower-order sufficiency R^2_lo=0.0463, lift=-0.0138, p=9.88e-01; Parkinson's neutrality fail (Reg=60.0% (FAIL); DryCyc>AlarmEq=93.3%); BH-FDR q=1.00e+00 >= 0.01`
- **Layer 1 (Algebraic Species):** `kappa_irred = 0.333`, `Gate #8 z = +1.12`, `O(4)^3 err = 2.8e-17`, `T-rev err = 0.0e+00`, `mean |Pf_12|_open = 3.273e-09`, `mean |chi_Hodge_12d|_open = 0.00262`.
- **Layer 2 (Cross-Domain Isomorphism):** `Domain Entropy H = 0.9850` across `6` disjoint sciences (`per_science_aucs = {"algebraic_proof_loops": 0.9978, "biochemical_futile_cycles": 0.9553, "catalytic_reaction_networks": 0.9987, "distributed_lock_deadlocks": 0.9664, "microbial_rps_ecology": 0.7326, "power_grid_ssr": 1.0}`).
- **Layer 3 (Tuning-Fork Quadruple):** Tag-free, lookahead-free `13`-step closed loops (`T_fwd`, `T_rev`, stutter-free Thue-Morse `T_eq`, open `2`-bridge `T_hinge`).
- **Layer 4 (Tomographic Visual):** [fig_wave11_1_cleanroom_12d_cycles.svg](artifacts/wave11_1_cleanroom_12d_cycles/figures/fig_wave11_1_cleanroom_12d_cycles.svg) (zero UMAP/t-SNE).
- **Layer 5 (White-Box Symbolic Law, `6` weight(s)):** `s(x) = +3.8567*abs_I_cycle +3.1358*wilson_fro_norm +1.0614*wedge3_6form_open +0.1820*wilson_skew_circ -1.0631*abs_I_cycle_norm +0.2155*wedge3_6form_ring +3.4536` (`Val = 0.9664`, `Blind OPTIMA = 0.9979`, `95% CI = [0.9959, 0.9997]`, `p = 9.99e-04`).

---

## 7. Artifact Ledger & Immutable SHA-256 Lock (`Manifest #21`)

- [stageA_provenance.json](artifacts/wave11_1_cleanroom_12d_cycles/stageA_provenance.json)
- [two_tier_cleanroom_ledger.json](artifacts/wave11_1_cleanroom_12d_cycles/two_tier_cleanroom_ledger.json)
- [xenocards_wave11_1.json](artifacts/wave11_1_cleanroom_12d_cycles/xenocards_wave11_1.json)
- [wave11_1_summary.json](artifacts/wave11_1_cleanroom_12d_cycles/wave11_1_summary.json)
- [fig_wave11_1_cleanroom_12d_cycles.svg](artifacts/wave11_1_cleanroom_12d_cycles/figures/fig_wave11_1_cleanroom_12d_cycles.svg)
- [archive_wave11_1_cleanroom.sha256](artifacts/wave11_1_cleanroom_12d_cycles/archive_wave11_1_cleanroom.sha256)
