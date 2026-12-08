# Wave 10.1 (`wave10_1_base_architectural_laws`): Clean-Room Registration of `1D / 2D / 2D⊕2D` Pure-Pretraining Architectural Laws & Additive-Parallelogram Theorem

## Executive Summary & Candid Two-Tier Verdict

Wave 10 (`wave10_base_dark_geometry`, commit `689ff9b`) established that pure pretraining across five ungated Base models (`Qwen/Qwen3-4B-Base`, `ibm-granite/granite-3.1-2b-base`, `state-spaces/mamba-2.8b-hf` in `float32` with `0` attention modules, `facebook/esm2_t33_650M_UR50D`, and `nferruz/ProtGPT2`; `0` `.generate()` calls, `0` chat templates, `0` tags, `0` lookahead phrases, `0` `Top-K` norm cutoffs) falsifies irreducible non-abelian `4D` `SO(4)` chiral knots and dark cross-protein epistasis (`0/10` promoted under pre-registered `4D` irreducibility gates, preserved intact in `two_tier_wave10_ledger.json`).

**Wave 10.1** runs **100% locally with zero GPU, zero PyTorch, zero Transformers, and zero network access** on the exact same `19.924 MiB` Stage A `.npz` vaults to register **four genuine clean-room `1D / 2D / 2D⊕2D` Base-model architectural laws** (`W10.1-L1`..`W10.1-L4`) alongside **two candid falsification controls** (`W10.1-N1`..`W10.1-N2`) after fixing three Wave 10 Stage B bugs (passage-constant `C_pass_base` in Pillar 1, hardcoded `k_modes = 4` in Assay 2B-i, and `axis=1`-only CCA + un-erased BPE token counts in Assay 2C) and proving the **Additive-Parallelogram Theorem** explaining Pillar 3's `Gate #7`/`Gate #8` behavior.

- **Offline Zero-PyTorch Execution:** **`4.76 s`** (`< 15.0 s` budget: `True`), Peak RSS **`0.492 GB`** (`<= 1.5 GB`: `True`), `zero_torch = True`, `zero_transformers = True`, `seed = 42`.
- **Two-Tier Master Promotion Counts (Global `BH-FDR q < 0.01`, Zero Weakened Thresholds):**
  - **`TIER_1_UNIVERSAL_CROSS_SUBSTRATE`**: **`3`** (`W10.1-L1`, `W10.1-L2`, `W10.1-L4`)
  - **`TIER_2_ATTENTION_SPECIFIC_CIRCUIT`**: **`1`** (`W10.1-L3` — Softmax Attention only; Pure Mamba SSM strictly null)
  - **`REJECTED_REDUCIBLE_OR_NULL`**: **`2`** (`W10.1-N1`, `W10.1-N2` — candid falsification controls)
- **Preservation of Wave 10 Locked Archives:** `8/9` SHA-256 hashes in `artifacts/wave10_base_dark_geometry/archive_wave10_base_dark_geometry.sha256` remain bit-for-bit identical to commit `689ff9b`; only `RESULTS_WAVE10_BASE_DARK_GEOMETRY.md` was refreshed for its Table 2 `Tier2_QG_R1..R4` `Gate #6` transcription fix and Pillar 3 Additive `2D` Parallelogram clarification. `src/neural_mri/wave3_archives.py` (`ALL_22_ARCHIVE_MANIFESTS`) is completely untouched; Wave 10.1 artifacts are locked independently in `artifacts/wave10_1_base_architectural_laws/archive_wave10_1_base_laws.sha256`.

---

## 1. Master Six-Candidate Clean-Room Ledger (`two_tier_wave10_1_ledger.json`)

| ID | Assay | Candidate Law / Control | Geometry / Scope | Primary Substrate | Primary Unseen Eval Metric | `Gate #6` (`<0.02`) | Parkinson's (`50%+-8%`) | Raw `p` | Global `BH-FDR q` | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`W10.1-L1`** | `Assay 2A` | Pure-Pretraining Expand–Compress Depth Bottleneck Law | `1D`/Spectral (`96D` PR & `5`-step SR) | `Tier1_QGM` (`Q × G × M`) | `dSR=+0.569` (`97.8%` pos; max `p=3.74e-26`) | **`0.0082` (PASS)** | N/A | `3.74e-26` | **`2.24e-25`** | **`TIER_1_UNIVERSAL_CROSS_SUBSTRATE`** |
| **`W10.1-L2`** | `Pillar 1` | Strict Step-Erased Cross-Substrate Linear Dark Continuum | `8D` Linear/Euclidean (`G8` Null) | `Tier1_QGM` (`Q × G × M`) | `min_r=0.5925, SR8=6.06, H12=0.9991` | **`0.0000` (PASS)** | **`45.0%` (PASS)** | `9.99e-04` | **`2.00e-03`** | **`TIER_1_UNIVERSAL_CROSS_SUBSTRATE`** |
| **`W10.1-L3`** | `Assay 2B-i` | Clean-Room `2D` Terminal Path-Order Hysteresis (`Val k=2`) | `2D` Vector Hysteresis (SSM Null) | `Tier2_QG_Attn` (`Q × G`) | `cos=+0.4465, z_swap=+3.76, sign=29/40` | **`0.0000` (PASS)** | N/A | `1.00e-04` | **`3.00e-04`** | **`TIER_2_ATTENTION_SPECIFIC_CIRCUIT`** |
| **`W10.1-L4`** | `Assay 2C` | Unconditional (`0`-Top-K) Abelian Toroidal Factor Splitting | `2D ⊕ 2D` Abelian Torus (Non-Hopf) | `Clean_2Axis_Tier1_QGM_4D` | `G1 z=+3.73, min_r=0.9062, wb/wp=0.50/0.50` | **`0.0000` (PASS)** | N/A | `2.00e-03` | **`3.00e-03`** | **`TIER_1_UNIVERSAL_CROSS_SUBSTRATE`** |
| `W10.1-N1` | `Pillar 3` | `AB`-Free Single-Mutant Erasure & Zero-Epistasis Parallelogram Control | `2D` Additive Parallelograms (`Pf_4 == 0`) | `ESM-2 × ProtGPT2` | `ESM2 5f +0.317 -> -0.062`, LODO `r=+0.0215` | `0.0610` (FAIL) | N/A | `9.98e-01` | `9.98e-01` | **REJECTED_REDUCIBLE_OR_NULL** |
| `W10.1-N2` | `Assay 2B` | `100%` Multiset-Identical Closed-Loop Curl Control (`Berry` & `Eq-Only`) | `4D` Closed-Loop Bivector Curl | `Tier1_QGM_4D` & `Tier2_QG_Attn_4D` | `Berry T1/T2=0.391/0.549`, `Plaq-eq=0.525/0.640` | `0.0000` (PASS) | N/A | `2.42e-01` | `2.90e-01` | **REJECTED_REDUCIBLE_OR_NULL** |

---

## 2. The Four Registered Base-Model Architectural Laws

### 2.1 Law `W10.1-L1` (`TIER_1_UNIVERSAL_CROSS_SUBSTRATE`): Pure-Pretraining Expand–Compress Depth Bottleneck Law (`Assay 2A`)

Joining `pillar2a_depth_sweep.npz` (`180` Train + `180` unseen-science `OPTIMA` passages × `5` steps across `9` relative depths $z \in \{0.0, 0.125, \dots, 1.0\}$) to `pillar1_dark_concepts.npz` via `p1_indices`, we apply strictly `Discovery-Train`-fit `LEACE` erasure of `[step_idx, step_norm(z), total_toks, mean_nll]` at every depth (`max_cov <= 5.86e-14`) for all three species.

| Species (Layers) | `PR(0.00 -> 0.50 -> 1.00)` | `SR(0.125 -> 0.50 -> 1.00)` | Mean `Delta SR (0.50 -> 1.00)` | Median `Delta SR` | Cohen's `d_z` | Passages `Delta SR > 0` | Paired Wilcoxon `p` (greater) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B-Base` (`36L` Attn) | `3.26 -> 23.28 -> 12.39` | `1.924 -> 2.272 -> 1.612` | **`+0.6600`** | `+0.6626` | `+1.635` | `174 / 180` (`96.7%`) | **`1.49e-30`** |
| `Granite-3.1-2B-Base` (`40L` Attn) | `3.01 -> 27.60 -> 18.34` | `2.079 -> 2.108 -> 1.759` | **`+0.3491`** | `+0.3471` | `+1.152` | `155 / 180` (`86.1%`) | **`3.74e-26`** |
| `Mamba-2.8B-Base` (`64L` Pure SSM) | `6.21 -> 35.13 -> 7.33` | `1.812 -> 2.345 -> 1.649` | **`+0.6966`** | `+0.6829` | `+1.636` | `169 / 180` (`93.9%`) | **`1.85e-30`** |
| **3-Species Consensus (`Q × G × M`)** | — | — | **`+0.5686`** | `+0.5530` | **`+2.100`** | **`176 / 180` (`97.8%`)** | **`2.01e-31`** |

- **Gate #6 Confound Audit (`13` features across all 3 models: `word_count`, `mid_norm`, `end_norm`, `total_toks`, `mean_nll`):** `max_nonlinear_r2 = 0.0082` (`PASS < 0.02`; unresidualized raw `Gate #6 R^2 = 0.0000`). Wilcoxon compression remains `p = 2.45e-31` after nuisance residualization.
- **Architectural Law:** Both Softmax Attention (`Qwen3`, `Granite`) and pure selective state-space recurrence (`64L` `Mamba`, `0` attention modules) obey a universal **expand-then-compress representational bottleneck**: effective dimensionality expands `5x–9x` from embedding (`z = 0.00`) to mid-network (`z = 0.50`), then contracts monotonically into the unembedding readout (`z = 1.00`) on `97.8%` of unseen-science passages.

---

### 2.2 Law `W10.1-L2` (`TIER_1_UNIVERSAL_CROSS_SUBSTRATE`): Strict Step-Erased Cross-Substrate Linear Dark Continuum (`Pillar 1`)

Fixing Wave 10's passage-constant `C_pass_base` bug, Wave 10.1 extracts **85 per-checkpoint sentence confounds** across all `5,200` individual step sentences (`48` `Discovery-Train`-fit step TF-IDF SVD axes + `18` per-sentence surface & Meadows' 8 systems-archetype counts + `9` Train field one-hots + `5` exact checkpoint position one-hots `[t == 0..4]` + `5` model step stats `[step_toks, total_toks, step_norm, step_nll, step_ent]`) and applies exact `Discovery-Train` `leace_erase` (`max_cov = 1.22e-15` Qwen3, `4.95e-16` Granite, `3.94e-16` Mamba) before fitting 8-mode `MultisetSymmetrizedCCA` (`n_pca=64, ridge=0.05`) strictly on `Discovery-Train` transitions (`t -> t+1`).

- **Unseen-Science `OPTIMA` Alignment (`N = 240` passages across `Power_Grid_Dynamics`, `Chemical_Kinetics`, `Infectious_Epidemiology`; `1,000` passage permutations):**
  - `Qwen3 ↔ Granite`: **`mean_r = 0.6514`** (`z = +57.70`, `p = 9.99e-04`, per-mode `r = [0.715, 0.703, 0.671, 0.669, 0.610, 0.601, 0.670, 0.571]`)
  - `Qwen3 ↔ Mamba`: **`mean_r = 0.6258`** (`z = +56.85`, `p = 9.99e-04`, per-mode `r = [0.685, 0.674, 0.661, 0.620, 0.587, 0.617, 0.606, 0.556]`)
  - `Granite ↔ Mamba`: **`mean_r = 0.5925`** (`z = +51.42`, `p = 9.99e-04`, per-mode `r = [0.652, 0.619, 0.652, 0.562, 0.589, 0.557, 0.617, 0.492]`)
- **Strict On-Topic Exact-Seed `OPTIMA` Subset (`55 / 240` passages):** Alignment stays completely invariant — `Q↔G = 0.6610 (+25.1σ)`, `Q↔M = 0.6166 (+24.4σ)`, `G↔M = 0.6014 (+21.9σ)`, `min_r = 0.6014`.
- **Rank, Domain Universality, & Clean-Room Gates:**
  - `8D` Stable Rank **`SR_8 = 6.06`** (`>= 5.0` PASS), Participation Ratio **`PR_8 = 7.76 / 8.00`**, `12`-field Shannon entropy **`H_12 = 0.9991`** (`>= 0.95` PASS).
  - Offline **`Gate #6 = 0.0000` (`PASS`)** against top-28 `Discovery-Train`-SVD passage confounds (`linear=0.0, rbf=0.0, gbdt=0.0`).
  - **`Parkinson's` Register Neutrality (`40` matched alarmist vs. dry-archival pairs):** **`45.0%`** (`|0.450 - 0.500| = 0.050 <= 0.08`, **PASS**).
  - **Candid Geometry Diagnosis (`Gate #8` on top 4 modes):** `kappa_irred = 0.6367`, `z_brick_shuffle = +2.058`, `p = 0.030` (**`BRICK_SHUFFLE_NULL`**), proving the cross-substrate dark subspace is a **high-rank linear/Euclidean continuum**, not a coupled non-abelian `SO(4)` chiral rotor.

---

### 2.3 Law `W10.1-L3` (`TIER_2_ATTENTION_SPECIFIC_CIRCUIT`): Clean-Room `2D` Terminal Path-Order Hysteresis (`Assay 2B-i`)

Fixing Wave 10's hardcoded `k_modes = 4` (which injected out-of-domain noise modes `3–4`), Wave 10.1 uses uniform clean-room CCA regularization (`ridge = 0.05`, matching Pillar 1 and Assay 2C) and selects `k_modes ∈ {1, 2, 3, 4}` **strictly on `Discovery-Val` (`geophysical_hydrology`, `N = 20` pairs, `0` OPTIMA access)**:

- **`Discovery-Val` Mode Selection (`0` OPTIMA leakage):** `k=1: +0.3000`, **`k=2: +0.3186` (selected)**, `k=3: +0.3000`, `k=4: +0.1671`.
- **Blind Unseen-Domain `OPTIMA` Audit (`catalytic_electrochemistry` + `aerospace_avionics`, `N = 40` `100%` word-multiset-identical `ABCA` vs `ACBA` pairs, `k = 2`):**

| Contrast (`k = 2`, Blind OPTIMA `N=40`) | Mean Pair `cos` | Within-Pair Swap `z_swap` (`p_swap`, `10k`) | Flattened Vec `r_vec` (`z_vec`, `p_vec`) | Across-Pair Row `z_row` (`p_row`, `polarity`) | `Gate #6` (`18` nuis.) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Tier 2` Attention (`Qwen3 ↔ Granite`)** | **`+0.4465`** | **`+3.755` (`1.00e-04`, PASS)** | **`+0.4221` (`+3.73`, `3.00e-04`)** | `+3.427` (`3.00e-04`, `+0.094`) | **`0.0000` (PASS)** | **Attention-Specific Signal** |
| `Tier 1` `Q↔G` (inside `Q×G×M` CCA) | `+0.5826` | `+4.729` (`1.00e-04`) | `+0.5883` (`+5.27`, `1.00e-04`) | `+4.437` (`1.00e-04`, `+0.118`) | `0.0000` (PASS) | Attention Sub-pair Aligns |
| `Tier 1` SSM (`Qwen3 ↔ Mamba`) | `-0.1581` | **`-1.387`** (`9.14e-01`, `|z|<1.5`) | `-0.2401` (`-2.17`, `9.86e-01`) | `-1.732` (`9.57e-01`, `+0.010`) | `0.0000` | **Pure Mamba SSM Null** |
| `Tier 1` SSM (`Granite ↔ Mamba`) | `-0.1403` | **`-1.382`** (`9.15e-01`, `|z|<1.5`) | `-0.1743` (`-1.56`, `9.40e-01`) | `-1.969` (`9.77e-01`, `+0.057`) | `0.0000` | **Pure Mamba SSM Null** |

- **Zero-Shot Cross-Architecture Sign Transfer (`0%` target adaptation):** Projecting unseen `Granite` `OPTIMA` deltas onto `Qwen3`'s `Discovery-Train` mean `2D` hysteresis vector yields **`29 / 40 = 72.5%`** accuracy (**exact binomial `p = 3.21e-03`**; reverse `Granite-Train -> Qwen3-OPTIMA` = `28 / 40 = 70.0%`, `p = 8.29e-03`).
- **Why `z_row` (`+3.43`) trails `z_swap` (`+3.76`):** Because `ABCA` vs `ACBA` carries a consistent cross-pair directional polarity (`row_null_mean = +0.094`), shuffling pairs across rows leaves nonzero expected alignment in the row-permutation null, inflating null variance; the exact clean-room exchangeability test (`ABCA <-> ACBA` within-pair Rademacher swap) cleanly clears `z_swap >= 3.50` (`+3.755, p = 1.00e-04, BH-FDR q = 3.00e-04`), while pure `Mamba` remains strictly null (`|z_swap| < 1.5`).

---

### 2.4 Law `W10.1-L4` (`TIER_1_UNIVERSAL_CROSS_SUBSTRATE`): Unconditional (`0`-Top-K) Abelian Toroidal Factor Splitting (`Assay 2C`)

Fixing Wave 10's two Assay 2C bugs (`axis=1`-only CCA transition rolling and un-erased `[norm, nll, toks]` BPE confounds), Wave 10.1 applies per-model `leace_erase` (`max_cov <= 5.98e-16`), constructs **512 label-blind 2-axis grid neighbor transitions** (`roll(-1, axis=1)` stacked with `roll(-1, axis=0)`, `0` ground-truth angle or normal labels), and audits unconditional (`k_active = n_total_blocks = 1`, `1,000` draws -> **`0` Top-K norm cutoff**) `Gate #1` toroidal concentration alongside `Gate #6`, `Gate #7`, `Gate #8`, and orthogonal `2D ⊕ 2D` winding in `R_opt`.

- **Cross-Species 2-Axis CCA Alignment (Zero Ground-Truth Labels):** `Q↔G = 0.9062`, `Q↔M = 0.9194`, `G↔M = 0.9306` (**`min_r = 0.9062 >= 0.85`**).

| Substrate (`256`-Item `16×16` Grid, `0` Top-K) | Uncond. `Gate #1` (`obs`, `z_cond`, `p`) | `Gate #6` (`50/50`, `9` nuis.) | `Gate #7` Hopf (`z`, verdict) | `Gate #8` (`k`, `z`, verdict) | Winding `Base` (`P1, P2`) | Winding `Phase` (`P1, P2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Clean_2Axis_Tier1_QGM_4D`** | **`0.550, +3.729` (`2.00e-03`, PASS)** | **`0.0000` (PASS)** | `-7.62` (`ABELIAN_NULL`) | `0.395, +0.48` (`BRICK_NULL`) | **`[0.500, 0.063]`** | **`[0.063, 0.500]`** |
| `Clean_Solo_Qwen3_4D` | `0.518, +1.353` (`8.79e-02`, NULL) | `0.0874` (FAIL) | `-6.23` (`ABELIAN_NULL`) | `0.387, +2.87` (`BRICK_NULL`) | `[0.188, 0.313]` | `[0.375, 0.000]` |
| `Clean_Solo_Granite_4D` | `0.499, +0.060` (`4.62e-01`, NULL) | `0.3920` (FAIL) | `-7.12` (`ABELIAN_NULL`) | `0.184, -0.27` (`REDUCIBLE`) | `[0.313, 0.438]` | `[0.625, 0.125]` |
| `Clean_Solo_Mamba_4D` | `0.518, +1.308` (`9.09e-02`, NULL) | `0.4534` (FAIL) | `-7.25` (`ABELIAN_NULL`) | `0.441, +0.37` (`BRICK_NULL`) | `[0.750, 0.063]` | `[0.063, 0.500]` |
| *`Raw_Solo_Granite` (BPE Artifact Control)* | *`0.587, +6.273` (`9.99e-04`)* | *`0.3697` (FAIL)* | *`-6.80` (`ABELIAN_NULL`)* | *`0.248, +1.60` (`BRICK_NULL`)* | *`[0.250, 0.188]`* | *`[0.000, 0.875]`* |

- **BPE Confound Exposure & Abelian Torus Law:** Comparing `Raw_Solo_Granite` (`Gate #1 z = +6.27`, `Gate #6 = 0.370 FAIL`) against `Clean_Solo_Granite` (`Gate #1 z = +0.06`, `TOPK_ORIGIN_VOID_NULL`) proves that standalone Granite's raw Wave 10 toroidal concentration was a **BPE subword-length artifact**. By contrast, cross-species 2-axis consensus (`Clean_2Axis_Tier1_QGM_4D`) cancels model-private tokenizer noise (`Gate #6 = 0.0000 PASS`) while isolating a genuine unconditional (`0` Top-K) **untwisted abelian product torus** (`Gate #1 z = +3.729, p = 2.00e-03, BH-FDR q = 3.00e-03`) with exact orthogonal `2D ⊕ 2D` winding separation (Plane 1 winds base `0.500` vs phase `0.063`; Plane 2 winds phase `0.500` vs base `0.063`), decisively non-Hopf (`Gate #7 z = -7.62`, `Gate #8 z = +0.48`).

---

## 3. Two Candid Falsification Controls (`REJECTED_REDUCIBLE_OR_NULL`)

### 3.1 Control `W10.1-N1`: Additive-Parallelogram Theorem & `AB`-Free Single-Mutant Erasure (`Pillar 3`)

1. **Zero-Epistasis Additive Parallelogram Proof on Real `ESM-2 L16` & `ProtGPT2 L18` (`N = 510` Unseen `LODO` Distal Quartets):**
   Overwriting every double-mutant corner with the exact zero-epistasis additive sum $\mathbf{z}_{AB} := \mathbf{z}_A + \mathbf{z}_B - \mathbf{z}_0$ yields literal zero Möbius interaction (`max ||delta_AB|| = 5.15e-15` on `ESM-2`, `6.51e-14` on `ProtGPT2`), forces **`obs |Pf_4| = 0.0` (`z_pf4 = 0.000, p_pf4 = 1.000`)** (exact centered 4-point subspace rank $\le 2$ theorem), and **still reproduces** both Wave 10 `Gate #7` Frobenius diamond area (**`ESM-2 z_fro = +31.69, p = 9.99e-04`**; `ProtGPT2 z_fro = +30.45`) and `Gate #8` (`ESM-2 kappa = 0.3739, z = +5.475`; `ProtGPT2 kappa = 0.4240, z = +4.231`). This proves Wave 10's Pillar 3 `Gate #7`/`Gate #8` passes reflected **tilted additive `2D` single-mutant parallelograms**, not `4D` epistasis.
2. **Strictly `AB`-Free Single-Mutant Erasure (`C_single_only`: `43` features, `0` double-mutant `AB` inputs):**

| Predictor | Within-Protein 5-Fold CV (`10` Proteins) Raw `rho` | Within-Protein 5-Fold `AB`-Free Erased `rho` | Unseen `LODO` Distal (`N=510`) Raw -> Erased `rho` | Unseen `LODO` Proximal (`N=90`) Raw -> Erased `rho` |
| :--- | :---: | :---: | :---: | :---: |
| **`C_single_only` Alone (`0` `AB` inputs!)** | **`+0.3913`** | — (Baseline) | — | — |
| `ESM-2 L16` (`208D` Möbius) | `+0.3169` | **`-0.0616`** | `+0.0073 -> -0.0960` (`p = 0.998`) | `+0.1872 -> +0.0764` |
| `ProtGPT2 L18` (`208D` Möbius) | `+0.3170` | **`-0.0168`** | `+0.0418 -> +0.0374` (`p = 0.154`) | `+0.0092 -> -0.1070` |
| `dpg_epi` (ProtGPT2 Seq-LL Epistasis) | `+0.0034` | `+0.0004` | `+0.0503 -> +0.0710` (`p = 0.158`) | `-0.2762 -> -0.2214` |

- Unseen `LODO` distal `ESM-2 ↔ ProtGPT2` Möbius alignment is strictly null (`r = +0.0215, z = +1.01, p = 0.154`). Together, `C_single_only` outperforming both protein LMs (`+0.391` vs `+0.317`) and total post-erasure collapse (`+0.317 -> -0.062 / -0.017`) prove that protein LM double-mutant epistasis predictability is driven by **global nonlinear single-mutant stability saturation**, not dark residue-pair geometry.

---

### 3.2 Control `W10.1-N2`: `100%` Word-Multiset-Identical Closed-Loop Curl Control (`Assay 2B`)

Auditing Brownian-bridge spherical bivector curl (`Gate #6 = 0.0000`) on previously uninspected `berry_steps` (`240 × 4 × 128`, `ABCA` vs `ACBA`) and on strictly `100%` word-multiset-identical `9`-step plaquettes (`{T_cw, T_ccw}` vs `T_thue_morse_eq`, excluding `T_1factor_hinge`):

| Substrate | `berry_steps` (`ABCA` vs `ACBA`, `N=80` OPTIMA) Clean AUROC (`p`) | `plaq_eq_only` (`{T_cw, T_ccw}` vs `T_thue_morse_eq`, `N=60` OPTIMA) Clean AUROC (`p`) |
| :--- | :---: | :---: |
| `Tier1_QGM_4D` | `0.3906` (`p = 0.942`, `G6=0.000`) | `0.5250` (`p = 0.392`, `G6=0.000`) |
| `Tier2_QG_Attn_4D` | `0.5494` (`p = 0.242`, `G6=0.000`) | `0.6400` (`p = 0.043`, `G6=0.000`, fails `q < 0.01`) |
| `solo_qwen3_4D` | `0.3606` (`p = 0.978`, `G6=0.000`) | `0.5700` (`p = 0.188`, `G6=0.000`) |
| `solo_granite_4D` | `0.4519` (`p = 0.784`, `G6=0.000`) | `0.4675` (`p = 0.637`, `G6=0.000`) |
| `solo_mamba_4D` | `0.7069` (`p = 9.99e-04`, private SSM order) | `0.4625` (`p = 0.693`, `G6=0.001`) |

- Shared consensus closed-loop curl fails on both tasks (`W10.1-N2` `BH-FDR q = 0.290`, `REJECTED_REDUCIBLE_OR_NULL`), confirming that while Attention models carry clean `2D` terminal path-order hysteresis (`W10.1-L3`), neither Attention nor SSMs form shared non-abelian `4D` closed-loop curl on `100%` multiset-identical trajectories.

---

## 4. Lossless 4-Panel Vector Figure & Standalone Archive Lock

- **Lossless Okabe-Ito 4-Panel SVG:** `artifacts/wave10_1_base_architectural_laws/figures/fig_wave10_1_base_architectural_laws.svg` (`28,926` bytes, `xml_valid = True`, `0` UMAP/t-SNE, `0` text overlaps, `0` canvas overflows, `0` sub-card overflows across all `145` `<text>` elements).
- **Standalone SHA-256 Manifest:** `artifacts/wave10_1_base_architectural_laws/archive_wave10_1_base_laws.sha256` locks all tracked Wave 10.1 JSON, SVG, and Markdown deliverables while keeping `ALL_22_ARCHIVE_MANIFESTS` in `src/neural_mri/wave3_archives.py` untouched for conflict-free merging into `main`.
