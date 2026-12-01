# Periodic Table of Universal System Mechanics (`v1.1`) — Pure Varnish-Free Bilinear Counter-Torque Calibration & Diagnostic Refinement

**Models (Cached Frozen Activations — Zero GPU/LLM Loading):** `Qwen/Qwen3-4B-Instruct-2507` (`L20`, `d = 2560`) × `ibm-granite/granite-3.1-2b-instruct` (`L22`, `d = 2048`)  
**Runtime & Footprint:** **`13.73 s`** wall time · **`1.597 GB`** peak RSS · **`0`** PyTorch imports · **`0`** Hugging Face weights loaded  
**Archive Protection:** **`10 / 10`** SHA-256 manifests verified intact (`982` locked files: `953` historical/platonic + `29` `system_atlas v1` files snapshotted in [`artifacts/system_atlas_v1_1/archive_system_atlas_v1.sha256`](artifacts/system_atlas_v1_1/archive_system_atlas_v1.sha256))  
**Companion Reports:** [`RESULTS_PERIODIC_TABLE.md`](RESULTS_PERIODIC_TABLE.md) (`v1`) · [`ENCYCLOPEDIA_SYSTEM_MECHANICS.md`](ENCYCLOPEDIA_SYSTEM_MECHANICS.md) · [`PAPER_MODEL_TO_RULE.md`](PAPER_MODEL_TO_RULE.md)

---

## 1. Executive Summary & Candid Acceptance Gate Scorecard (Gates 1–6)

In [`RESULTS_PERIODIC_TABLE.md`](RESULTS_PERIODIC_TABLE.md) (`v1`), our `12`-weight white-box remedy law trained solely on 6 Non-CS Discovery Domains achieved `85.16%` on unseen Software & PowerGrid outages and `92.19%` on `Parkinson's B` (cross-archetype mismatched cures), yet scored **`95.31%`** on `Parkinson's A` (preferring authoritative SLA/charter placebo prose over plain non-cures; even the `4,608-D` Black-Box Teacher scored `85.94%`, and `Baseline_Lexical_TFIDF` scored `76.56%`).

`system_atlas v1.1` diagnoses and eliminates this vulnerability **using strictly the 6 Non-CS `Discovery-Train` domains (`N = 304` cases, `0` OPTIMA exposure, `0` `Parkinson's A` exposure, `0` archetype labels)**:
1. **Expanded `25`-Column Non-CS Remedy-Register LEACE + Global Unconditional Erasure:** Fits closed-form LEACE (`rank = 24`, max covariance residual `2.51e-15 / 8.39e-16`) over `6` Non-CS domain one-hots + `10` register/surface scalars (including nominalization and governance/SLA/charter lexical rates) + top `8` `Discovery-Train` TF-IDF SVD axes + `5`-fold OOF case-blind remedy-text logit $\hat{\eta}_{\text{text}}(R)$, followed by orthogonal projection of $\bar{\boldsymbol{\delta}}_{\text{uncond}} = \operatorname{mean}_{\text{DiscTrain}}[\mathbf{x}^{\text{clean}}(\text{stab}) - \mathbf{x}^{\text{clean}}(\text{back})]$ (residual `<= 1.48e-16`).
2. **Pure Zero-Additive Bilinear Counter-Torque Law (`8` Weights, `0` Unconditional Main Effects):** Removes *all* standalone additive `rem_cca` main terms and *all* norm-contraction shortcuts (`rel_energy_drop`). Every candidate term is strictly bilinear in the unlabeled domain-origin-centered unit crisis vector $\hat{\mathbf{q}}_{\text{crisis}}(C)$ ($\mathbb{E}_{C \in d}[\hat{\mathbf{q}}_{\text{crisis}}(C)] = \mathbf{0}$) and linear RMS-scaled, canonical-variance-weighted ($r_j^2$) Symmetrized Remedy CCA shifts (`20` modes, `n_pca = 64`), selected via strict `6`-domain `LeaveOneGroupOut` CV inside `Discovery-Train`.

| Gate | Requirement | Measured `v1.1` Result | Verdict |
|---|---|---|---|
| **Gate 1** | Full regression suite (`100%` pass, `0` skips), `0.00e+00` bitwise `Parkinson's A` invariance, LEACE `< 1e-5`, exact antisymmetry, strict bilinearity, `10/10` SHA-256 archives | All unit & invariance tests pass (`0` skips); bitwise `Parkinson's A` corruption diff = **`0.00e+00`**; LEACE max residual = **`2.51e-15`**; antisymmetry error = **`0.00e+00`**; strict bilinearity `||F(-q, dq) + F(q, dq)|| = 0.00e+00`; **`10/10`** manifests (`982` files) intact | **PASS** |
| **Gate 2** | Zero-LLM speed `< 20 s`, peak RSS `<= 2.5 GB`, `0` HF weights loaded, `0` PyTorch imports | **`13.73 s`** total runtime, **`1.597 GB`** peak RSS, **`0`** HF models, **`0`** PyTorch imports (verified in isolated subprocess) | **PASS** |
| **Gate 3** | `Parkinson's A` `|WR - 0.50| <= 0.10` (`<= 0.08` target, `>= 35 pp` reduction; `Q→G` & `G→Q` `<= 0.12`); OPTIMA `>= 80%` (`>= 75%` SW & PG), LODO `>= 80%`, `Parkinson's B >= 84%`, Bilateral Transfer both `>= 74%` & `>= +15 pp` vs Non-Platonic | **`Parkinson's A` = `56.25%`** (`|dev| = 0.0625 <= 0.08`, **`-39.06 pp`** reduction; **`Q→G = 48.44%`**, **`G→Q = 50.00%`**); **OPTIMA = `80.47%`** ($p = 1.93 \times 10^{-12}$; SW **`84.38%`**, PG **`76.56%`**); **8-Fold LODO = `84.18%`**; **`Parkinson's B` = `84.38%`** ($p = 8.59 \times 10^{-16}$); Bilateral Transfer **`Q→G = 80.47%`** (**`+28.91 pp`**, $p = 7.51 \times 10^{-7}$) & **`G→Q = 71.88%`** (**`+19.54 pp`**, $p = 4.07 \times 10^{-3}$; `2.12 pp` below `74.0%` target) | **NEAR-PASS** (`10/11` sub-criteria **PASS**, including exact `<= 0.08` placebo target; candidly reporting `G→Q = 71.88%` vs `74.0%`) |
| **Gate 4** | Counterfactual Case-Shuffle ($\hat{\mathbf{q}}_{\text{crisis}}(C) \to \hat{\mathbf{q}}_{\text{crisis}}(C_\pi)$) collapses OPTIMA Primary & `Parkinson's B` into `[43%, 57%]` (`>= 25 pp` drop) | **OPTIMA Primary = `50.20% ± 3.95%`** (**`-30.27 pp` drop**, paired McNemar $p = 7.73 \times 10^{-5}$); **`Parkinson's B` = `47.84% ± 4.50%`** (**`-36.54 pp` drop**, $p = 1.67 \times 10^{-7}$); 8-Fold LODO mean shuffle = **`49.75%`** | **PASS** |
| **Gate 5** | Open-Pool (`All 512`) cross-domain Top-1 gain `>= +45 pp` over Raw `h_bar`; report uninflated `G_inv` midpoint $d_{\text{off}}$ | Open-Pool cross-domain Top-1 gain: **`+51.37 pp`** (`Qwen3`: `14.06% → 65.43%`) & **`+52.93 pp`** (`Granite`: `10.35% → 63.28%`); Uninflated `G_inv` cuts `v1` shell $d_{\text{off}}$ by **`-23.74%` / `-22.76%`** (`1.023 → 0.780`, `1.021 → 0.789`, Wilcoxon $p = 3.73 \times 10^{-9}$) | **PASS** |
| **Gate 6** | 5-Study Flagship Paper (`PAPER_MODEL_TO_RULE.md`), data-driven SVGs (`artifacts/paper_figures/*.svg`), updated `README.md`, provenance & Playwright Unified Hub (`HTTP 200`, `0` errors) | Verified via `generate_paper_figures.py`, `verify_paper_provenance.py`, and headless Playwright verification across all mounted routes including `/periodic-table` `v1.1` view | **PASS** |

---

## 2. Locked `8`-Weight Pure Varnish-Free Bilinear Counter-Torque Law

Selected via `200`-resample case-grouped bootstrap stability and `6`-domain `LeaveOneGroupOut` cross-validation strictly on the `304` Non-CS `Discovery-Train` cases (`0` intercept, max pairwise feature correlation `|r| = 0.1711 <= 0.55`, exact antisymmetry error `0.00e+00`):

$$\Delta S_{\text{cons}}^{v1.1}(C, R_a, R_b) = \sum_{j=1}^{8} w_j \Big(z_j(C, R_a) - z_j(C, R_b)\Big)$$

$$s_{\text{cons}}^{v1.1}(C, R) = 1.122\,z(B_{\text{rem},2}) + 1.030\,z(B_{\text{rem},1}) + 0.969\,z(B_{\text{rem},4}) + 0.892\,z(B_{\text{rem},3}) + 0.527\,z(B_{\text{rem},5}) + 0.339\,z(B_{\text{rem},6}) + 0.155\,z(T_{Q9}) + 0.033\,z(B_{\text{post},3})$$

- **Cross-Species Bilinear Geometry Convergence:** The restorative bilinear operator $M_{\text{rem}}^{(M)} \in \mathbb{R}^{12 \times 20}$ fit independently on `Qwen3-4B` vs. `Granite-3.1-2B` achieves a Frobenius cosine similarity of **`0.9333`**, and all **`5 / 5` (`100.0%`)** independently selected shared terms carry identical positive signs.
- **Pre-OPTIMA `Discovery-Val` Diagnostics (`N = 80` Non-CS):** Primary WR = **`87.50%`** (`70/80`), Mismatch WR = **`91.25%`**, `200`-perm Case-Shuffle WR = **`48.88% ± 5.72%`**, and correlation with `Baseline_Lexical_TFIDF` drops to `r = +0.0840` on Mismatch and `r = +0.0491` under case-coordinate shuffle (confirming zero lexical confound leakage).

---

## 3. Diagnostic 3A — `v1` vs. `v1.1` Head-to-Head Benchmark & Counterfactual Case-Shuffle Causal Proof

| Model (`N = 304` Non-CS Train Only) | Wts | Disc-Val (`N=80`) | OPTIMA All (`N=128`) | Software (`N=64`) | PowerGrid (`N=64`) | `Parkinson's B` Mismatch (`N=128`) | `Parkinson's A` Placebo (`N=64`) | `|PA - 50%|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BlackBox_4608D_Concat_Teacher` *(v1 ref)* | `4,608` | `100.0%` | `95.31%` | `92.19%` | `98.44%` | `95.31%` | `85.94%` *(FAIL)* | `0.3594` |
| `v1 White-Box (Uncond RemCCA + CT)` | `12` | `86.25%` | `85.16%` | `82.81%` | `87.50%` | `92.19%` | `95.31%` *(FAIL)* | `0.4531` |
| **`v1.1 Pure Bilinear Consensus`** | **`8`** | **`87.50%`** | **`80.47%`** ($1.9\times 10^{-12}$) | **`84.38%`** | **`76.56%`** | **`84.38%`** ($8.6\times 10^{-16}$) | **`56.25%`** *(PASS)* | **`0.0625`** |
| `v1.1 Pure Bilinear Qwen3-4B` | `6` | `82.50%` | `80.47%` ($1.9\times 10^{-12}$) | `82.81%` | `78.12%` | `83.59%` | **`54.69%`** *(PASS)* | **`0.0469`** |
| `v1.1 Pure Bilinear Granite-3.1-2B` | `9` | `85.00%` | `72.66%` ($3.0\times 10^{-7}$) | `76.56%` | `68.75%` | `77.34%` | **`54.69%`** *(PASS)* | **`0.0469`** |
| **`v1.1 Zero-Shot Double Transfer Q→G`** | **`6`** | **`85.00%`** | **`80.47%`** ($1.9\times 10^{-12}$) | **`89.06%`** | `71.88%` | **`83.59%`** | **`48.44%`** *(PASS)* | **`0.0156`** |
| **`v1.1 Zero-Shot Double Transfer G→Q`** | **`9`** | `78.75%` | **`71.88%`** ($7.9\times 10^{-7}$) | `73.44%` | `70.31%` | `78.91%` | **`50.00%`** *(EXACT)* | **`0.0000`** |
| `v1.1 Non-Platonic Control (Q→G / G→Q)` | `7/9` | `73.8 / 46.3%` | `51.95%` (`51.6% / 52.3%`) | `54.7 / 51.6%` | `48.4 / 53.1%` | `49.2 / 57.0%` | `50.00%` | `0.0000` |
| **`v1.1 Case-Shuffled Control` ($\hat{\mathbf{q}}(C_\pi)$)** | **`8`** | **`48.88%`** (`-38.6 pp`) | **`50.20%`** (**`-30.27 pp`**, $p=7.7\times 10^{-5}$) | — | — | **`47.84%`** (**`-36.54 pp`**, $p=1.7\times 10^{-7}$) | `53.63%` | `0.0363` |
| `True Case-Blind Remedy-Text TF-IDF` | — | `81.25%` | `60.94%` ($1.7\times 10^{-2}$) | `57.81%` | `64.06%` | `45.31%` | `76.56%` *(FAIL)* | `0.2656` |

- **Bilateral Zero-Shot Transfer Gains Over Non-Platonic Private-PCA Controls:**
  - `Qwen3 Non-CS → Granite Eng`: **`80.47%`** vs. `51.56%` = **`+28.91 pp`** (paired McNemar $p = 7.51 \times 10^{-7}$), matching Qwen's own within-species OPTIMA score (`80.47%`) while holding `Parkinson's A = 48.44%` (`|dev| = 0.0156`)!
  - `Granite Non-CS → Qwen Eng`: **`71.88%`** vs. `52.34%` = **`+19.54 pp`** (paired McNemar $p = 4.07 \times 10^{-3}$), within `0.78 pp` of Granite's within-species score (`72.66%`) while hitting exact **`50.00%`** (`32/64`) on `Parkinson's A`!

### 3.1 `v1.1` Eight-Fold Leave-One-Domain-Out (LODO) Generalization Suite

| Held-Out Domain (`N = 64` each) | Wts | Primary WR (`Stab vs Back`) | Primary $p$ | Mismatch WR (`Parkinson's B`) | Case-Shuffle WR (`100` perms) |
|---|---:|---:|---:|---:|---:|
| `Biology_Physiology` | `6` | **`93.75%`** | `7.36e-14` | `84.38%` | `48.86%` |
| `Ecology_EarthSystems` | `7` | **`78.12%`** | `7.07e-06` | `85.94%` | `48.92%` |
| `Economics_Finance` | `9` | **`82.81%`** | `1.01e-07` | `81.25%` | `51.30%` |
| `Traffic_Civil_Logistics` | `11` | **`82.81%`** | `1.01e-07` | `87.50%` | `50.02%` |
| `Organizations_Law_Incentives` | `10` | **`85.94%`** | `3.54e-09` | `89.06%` | `49.00%` |
| `Chemical_Thermal_Process` | `12` | **`84.38%`** | `2.00e-08` | `90.62%` | `47.92%` |
| `Distributed_Software_Systems` | `10` | **`90.62%`** | `9.03e-12` | `87.50%` | `50.91%` |
| `PowerGrid_Embedded_Control` | `7` | **`75.00%`** | `7.73e-05` | `73.44%` | `51.08%` |
| **8-Domain LODO Mean (± SD)** | — | **`84.18% ± 5.71%`** | — | **`84.96%`** | **`49.75%`** |

---

## 4. Diagnostic 3B — Open-Pool (`All 512 Cases`) vs. Non-CS-Filtered Twin Retrieval Audit

In [`RESULTS_PERIODIC_TABLE.md`](RESULTS_PERIODIC_TABLE.md), filtering the database to the `384` Non-CS cases hid how strongly raw unquotiented embeddings stay trapped inside same-domain islands when searching an unrestricted corpus. Evaluating Top-1 cosine nearest neighbors across the **unrestricted `512`-case pool (`excluding self`)** exposes the Periodic Table Flip directly:

| Representation Space | Open-Pool All-512: Same-Domain Capture | Open-Pool All-512: **Cross-Domain Top-1** | Open-Pool All-512: **Simultaneous Cross-Domain + Correct Archetype** | Open-Pool OPTIMA-128: Cross-Domain Top-1 (Arch Acc) | Non-CS-Filtered (`128 → 384`): Top-1 / Top-3 Arch |
|---|---:|---:|---:|---:|---:|
| `TF-IDF Case Baseline` | `82.62%` | `17.38%` | `9.57%` | `14.06%` (`52.34%`) | `18.75%` / `46.09%` |
| `Raw h_bar (Qwen3-4B)` | **`85.94%`** | `14.06%` | `12.89%` | `20.31%` (`89.84%`) | `78.91%` / `88.28%` |
| `Raw h_bar (Granite-3.1-2B)` | **`89.65%`** | `10.35%` | `8.59%` | `14.84%` (`89.06%`) | `71.88%` / `87.50%` |
| **`LEACE Quotient (K=12, Qwen3)`** | **`34.57%`** (`-51.37 pp`) | **`65.43%`** (**`+51.37 pp`**) | **`47.07%`** (**`3.65×`**) | **`61.72%`** (`81.25%`) | `62.50%` / `84.38%` |
| **`LEACE Quotient (K=12, Granite)`** | **`36.72%`** (`-52.93 pp`) | **`63.28%`** (**`+52.93 pp`**) | **`44.34%`** (**`5.16×`**) | **`63.28%`** (`81.25%`) | `69.53%` / `83.59%` |
| **`LEACE Quotient (K=12, Consensus)`** | **`36.13%`** | **`63.87%`** | **`47.27%`** | **`58.59%`** (`84.38%`) | **`76.56%`** / **`89.84%`** |

**Interpretation:** In raw activation space, `86%–90%` of unrestricted Top-1 neighbors are simply another story from the *same* field (`Software → Software`), discovering a true cross-domain mechanical twin on only `8.6%–12.9%` of queries. Unsupervised `LEACE` + `PLS` (`K = 12`) breaks domain lock-in by **`+51.37 pp` (Qwen3)** and **`+52.93 pp` (Granite)**, lifting simultaneous cross-domain mechanical twin discovery **`3.7×–5.2×`** (`44.3%–47.3%`) with zero labels!

---

## 5. Diagnostic 3C — Uninflated Quotient Geodesic Belief-to-Activation Interpolation

In `v1`, outward radial projection onto the empirical median cloud shell (`r ≈ 2.42` vs. convex interior `r ≈ 0.61`) artificially pushed `G_inv` midpoints into sparse outer voids (`d_off = 1.0234 / 1.0210`). Evaluating the pure uninflated inverse image $G_{\text{inv}}(\mathbf{b}(\lambda)) = (\mathbf{b}(\lambda) - \boldsymbol{\mu}_b) W_{\text{inv}} + \boldsymbol{\mu}_q$ across all `28` opposing crisis-mode pairs on unseen OPTIMA confirms smooth interior occupancy:

| Interpolation Trajectory (`28` Opposing Mode Pairs, OPTIMA) | `Qwen3-4B` Midpoint $d_{\text{off}}$ | `Qwen3` vs. `v1` Shell (Wilcoxon $p$) | `Granite-3.1-2B` Midpoint $d_{\text{off}}$ | `Granite` vs. `v1` Shell (Wilcoxon $p$) |
|---|---:|---:|---:|---:|
| **`v1.1` Uninflated `G_inv(b(λ))`** *(radius `0.609 / 0.424`)* | **`0.7804`** | **`-23.74%`** (**$3.73 \times 10^{-9}$**) | **`0.7886`** | **`-22.76%`** (**$3.73 \times 10^{-9}$**) |
| `v1` Shell-Inflated `G_inv_shell(b(λ))` *(radius `2.416 / 2.402`)* | `1.0234` | `—` | `1.0210` | `—` |
| Quotient-Space Linear Chord `(1-λ)q_a + λq_b` | `0.8047` | `+3.02%` worse than uninflated ($p = 0.0314$) | `0.7983` | `+1.22%` worse than uninflated ($p = 0.153$) |
| Raw Ambient Chord `(1-λ)h_a + λh_b` *(dense high-D reference)* | `0.7374` | `-5.84%` (still slightly denser in 2560-D) | `0.7743` | `-1.84%` (nearly tied in 2048-D) |

**Candid Conclusion:** Removing artificial shell inflation drops `G_inv` midpoint $d_{\text{off}}$ dramatically (`-23.7% / -22.8%`, $p = 3.73 \times 10^{-9}$ on both models) and places uninflated belief geodesics *closer* to the populated `12D` Quotient cloud than direct Quotient linear chords (`0.7804 < 0.8047`, $p = 0.0314$ on Qwen3; `0.7886 < 0.7983` on Granite), though high-dimensional raw ambient chords remain marginally smaller under isotropic Euclidean k-NN normalization (`0.7374 / 0.7743`).

---

## 6. Reproducibility & Artifact Map

- **Locked `v1.1` Artifacts (`artifacts/system_atlas_v1_1/`):**
  - [`archive_system_atlas_v1.sha256`](artifacts/system_atlas_v1_1/archive_system_atlas_v1.sha256) (10th SHA-256 manifest, `29` files)
  - [`counter_torque_v1_1_summary.json`](artifacts/system_atlas_v1_1/counter_torque_v1_1_summary.json)
  - [`whitebox_counter_torque_v1_1.json`](artifacts/system_atlas_v1_1/whitebox_counter_torque_v1_1.json)
  - [`memory_v1_1.json`](artifacts/system_atlas_v1_1/memory_v1_1.json)
- **Zero-LLM `< 15s` Reproduction Command:** `.venv/bin/python scripts/run_system_atlas_v1_1.py`
- **Unit & Invariance Verification:** `.venv/bin/pytest -v tests/test_system_atlas_v1_1.py`
