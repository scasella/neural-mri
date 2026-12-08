# Decision-Forcing M4 Pro Pilot: `Live-GeoKV` vs. Static `8`-Weight Distillation (`P5`)

## 1. Executive Verdict & Hardware Telemetry

- **Pre-Registered Overall Verdict:** **`FALSIFIED_KILL_CRITERION_TRIGGERED`**
  - **Kill Criterion #1 (`Arm 3a` Pure `Live-GeoKV`):** **`KILLED`** (`slow_burn_arm0_loss_frac = 66.7%`)
  - **Kill Criterion #2 (`Arm 3b` Epistemic Micro-Verification):** **`KILLED`** (`precision_lift_over_entropy = 0.00x`)
- **Hardware & Checkpoint (`100%` Offline, `0` Network Downloads):** `Apple M4 Pro` (`24.0 GiB` unified RAM) running `artifacts/mlx_gt_quant_m4pro/checkpoints/Granite-3.1-2B-Instruct-GT-Full-3bit` (`981.3 MiB`, `40` layers, target Coordinate layer `L22`).
- **Wall-Clock & Memory Budget (`< 30 min`, `< 2.4 GiB` Pre-Registered):** Total runtime **`13.62 min`** (`Gate S0` `133.3 s` + `30` OPTIMA problems `815.5 s`), Peak Metal GPU RAM **`1.978 GiB`** (`2025.8 MB`), `30 / 30` prior repository SHA-256 manifests verified intact (`True`).

![M4 Pro Live-GeoKV Decision-Forcing Pilot](artifacts/live_geokv_pilot_m4pro/figures/fig_live_geokv_pilot_m4pro.svg)

---

## 2. Step 0 (`Gate S0`) — 3-Bit `L22` Subspace Fidelity & Arithmetic-Hygiene Audit

- **3-Bit `GT_Full` vs. Reference `BF16` `L22` Cosine Alignment (`N = 248` Train+Val+Parkinson's traces, `0` `OPTIMA` exposure):**
  - Problem Goal `H_goal` cosine: mean **`0.9322`**, median **`0.9337`**
  - Step Boundary `H_steps` cosine: mean **`0.8870`**, median **`0.8917`**
- **`scot_0000`-Class Lucky-Guess Supervision Hygiene (`Discovery-Train`):** `25 / 70` positive `Discovery-Train` traces contained false intermediate numeric equalities (`LHS != RHS`) despite hitting the right final integer (`21` training pairs filtered).
- **Exact Invariance & Neutrality Checks:** 3-bit prefix `LEACE` max covariance residual = `6.27e-16`, feature `LEACE` residual = `4.57e-17`, `SymmetrizedCCA` swap error = `0.00e+00`, `SO(4)` basis `U_4` orthonormality error = `8.88e-16`, `Wild Search Parkinson's` (`54` verbose-vs-terse `0`-vs-`0` pairs) win rate = **`44.44%`** (`neutral_pass = True`).

---

## 3. Step 1 — Five-Arm Paired `OPTIMA` Tournament (`N = 30` Unseen OOD Problems, `B <= 1,080` Tokens/Problem)

| Arm & Control Paradigm | Solved (`N=30`) | Solve Rate | Sound Solved (`0` Bad Eq) | Horizon Rescues (`>360` tok) | Mean Tokens (`Max <= 1080`) | Mean Time / Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arm 0` · Uncontrolled Iso-Compute (`T=0.7`) | `3/30` | **`10.00%`** | `3/30` (`10.00%`) | `0/30` | `929.6` (`1080`) | `7.63 s` |
| `Arm 1` · Static `8`-Weight `P5` Rule (`Model -> Rule`) | `5/30` | **`16.67%`** | `5/30` (`16.67%`) | `0/30` | `982.0` (`1080`) | `8.20 s` |
| `Arm 2` · Live Scalar Confidence `P2` Early-Abort | `3/30` | **`10.00%`** | `3/30` (`10.00%`) | `0/30` | `1013.6` (`1080`) | `8.41 s` |
| `Arm 3a` · Pure `Live-GeoKV` (`L22` + `SO(4)` + `640` Ext) | `3/30` | **`10.00%`** | `2/30` (`6.67%`) | `0/30` | `869.6` (`1080`) | `7.24 s` |
| `Arm 3b` · `Live-GeoKV` + `L22` Curvature Micro-Check | `4/30` | **`13.33%`** | `4/30` (`13.33%`) | `0/30` | `847.4` (`1080`) | `7.48 s` |

### 3.1 Per-Domain Unseen `OPTIMA` Breakdown (`10` Problems / Domain)

| Unseen `OPTIMA` Domain | `Arm 0` | `Arm 1` (`Static P5`) | `Arm 2` (`Live P2`) | `Arm 3a` (`Pure GeoKV`) | `Arm 3b` (`GeoKV + MicroChk`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bug_invariant_localization` | `10.0%` | `10.0%` | `10.0%` | **`10.0%`** | **`10.0%`** |
| `network_cut_bottleneck` | `10.0%` | `0.0%` | `0.0%` | **`10.0%`** | **`10.0%`** |
| `state_machine_reachability` | `10.0%` | `40.0%` | `20.0%` | **`10.0%`** | **`20.0%`** |

### 3.2 Paired Exact McNemar Significance & Kill-Gate Evaluation

| Paired Comparison (`A vs. B`) | Solve Delta (`pp`) | Net Problems | Discordant (`A / B` Wins) | Exact McNemar `p` (1-sided) | Exact McNemar `p` (2-sided) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Arm 3a (Pure GeoKV)` vs. `Arm 1 (Static P5)` | **`-6.67 pp`** | `-2` | `2 / 4` | `0.8906` | `0.6875` |
| `Arm 3a (Pure GeoKV)` vs. `Arm 2 (Live P2)` | **`+0.00 pp`** | `+0` | `2 / 2` | `0.6875` | `1` |
| `Arm 3a (Pure GeoKV)` vs. `Arm 0 (Uncontrolled)` | **`+0.00 pp`** | `+0` | `2 / 2` | `0.6875` | `1` |
| `Arm 3b (GeoKV + MicroChk)` vs. `Arm 1 (Static P5)` | **`-3.33 pp`** | `-1` | `3 / 4` | `0.7734` | `1` |
| `Arm 3b (GeoKV + MicroChk)` vs. `Arm 2 (Live P2)` | **`+3.33 pp`** | `+1` | `3 / 2` | `0.5` | `1` |
| `Arm 3b (GeoKV + MicroChk)` vs. `Arm 3a (Pure GeoKV)` | **`+3.33 pp`** | `+1` | `2 / 1` | `0.5` | `1` |
| `Arm 2 (Live P2)` vs. `Arm 1 (Static P5)` | **`-6.67 pp`** | `-2` | `2 / 4` | `0.8906` | `0.6875` |

### 3.3 Micro-Verifier Trigger Precision (`L22` Curvature vs. Token Entropy)

- **`L22` Curvature Trigger (`kappa_k > tau_kappa`):** `0` false intermediate equalities caught across `4` checks (**precision = `0.00%`**).
- **Matched-Quantile Token-Entropy Trigger (`ent_k > tau_ent`):** `1` false intermediate equalities caught across `2` checks (**precision = `50.00%`**).
- **Precision Lift Ratio:** **`0.00x`** (`>= 1.50x` pre-registered threshold: `False`).
