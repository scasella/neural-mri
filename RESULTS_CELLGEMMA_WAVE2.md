# CellGemma × Neural MRI — Wave 2 Live Perturbation Validation & Cross-Kingdom Synthesis (`Moves 2 & 3`)

**Target Model:** [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (`Gemma 4 E4B`, `42` layers, `d = 2560`, `19,881` HGNC gene tokens; pinned commit `6212145e0131d3744171739ea5232afc6aaa7c76`)  
**Hardware & Decoupled Two-Stage Pipeline (`seed = 42`):**
- **Stage A Live Apple Silicon `mps` Harvest** (isolated sidecar `.venv_cellgemma`, `transformers 5.25.0`, CPU-PLE offload of `6.07 GB` `embed_tokens_per_layer` + `StaticCache(max_cache_len=4608)`):
  - **Sanity Gate:** `100.0%` (`19,881/19,881`) single-token HGNC rate (`0` ID mismatches), `24/24` alternating `+GENE -GENE` tokens (`+TNFRSF10D -KRT18 +FA2H -DUSP4 ...`), KV-cache parity `r(+) = 0.99974`, `r(-) = 0.99953`.
  - **Move 2 Harvest:** `214 / 214` perturbation prompts × `6` Tahoe-calibrated cell contexts + `52 / 52` Stage 2 `ExpressionDecoder` rollout suites (`1` greedy + `5` stochastic `T = 0.7`, `128` tokens) -> `move2_live_harvest.npz` (`31.13 MB`) in `7,103.9 s` (`9.39 GB` flat MPS alloc, `17.54 GB` peak driver, `1.20 GB` peak RSS).
  - **Move 3 Harvest:** `448 / 448` prompts (`64` paired `Biology_Physiology` episodes × `7` trajectory/intervention slots) -> `move3_live_harvest.npz` (`37.39 MB`) in `841.4 s` (`9.39 GB` flat MPS alloc, `12.97 GB` peak driver, `1.05 GB` peak RSS).
  - **Disk Headroom:** `18.23 GiB` free at completion (`>= 14.0 GiB` budget maintained; primary `.venv` untouched at `transformers 4.57.6`).
- **Stage B Offline Zero-GPU Analyzer** ([`scripts/run_cellgemma_wave2.py`](scripts/run_cellgemma_wave2.py), locked primary `.venv`, zero PyTorch / zero transformers / zero network): **`6.665 s`** wall clock (`< 25.0 s`), **`1.6406 GB`** peak RSS (`<= 2.5 GB`), `assert "torch" not in sys.modules` verified at entry & exit.
- **Archive Integrity:** **`12 / 12` SHA-256 manifests (`996` locked files)** verified bit-for-bit intact at entry and exit, including the 12th manifest [`artifacts/cellgemma_mri/wave2/archive_cellgemma_wave1.sha256`](artifacts/cellgemma_mri/wave2/archive_cellgemma_wave1.sha256) (`7` tracked Wave 1 outputs).
- **Companion Reports:** [`CELLGEMMA_MECHANISTIC_EXPLAINER.md`](CELLGEMMA_MECHANISTIC_EXPLAINER.md) (`Wave 1`) · [`RESULTS_DISCOVERY_PROBE.md`](RESULTS_DISCOVERY_PROBE.md) (`Probe A–C`) · [`RESULTS_PERIODIC_TABLE_V1_1.md`](RESULTS_PERIODIC_TABLE_V1_1.md) (`Study 5 v1.1`)

![Move 2: Live CellGemma GPNMB CAR-T Perturbation MRI, TPC-1 Epistasis & Off-Tumor Therapeutic Window](artifacts/cellgemma_mri/figures/fig3_live_gpnmb_therapeutic_window.svg)

---

## 1. Executive Hypothesis Scorecard — Hits, Clean Nulls & Sharp Boundaries

Consistent with our falsification-first protocol (`seed = 42`, zero label cherry-picking), Wave 2 separates **confirmed biological/geometric discoveries** from **clean nulls and substrate boundaries**:

| ID | Hypothesis | Primary Measured Result | Candid Verdict |
|---|---|---|---|
| **H2A** | Non-Circular Live Table A.21 Resolution (Zero Wet-Lab Labels) | Naive transcriptional / `L23` Drug↔KD composite AUROC = **`0.000`** *(selection-bias null: `CellGemma` ranks its own FPs `TGX-221` & `Tesaglitazar` high in mRNA)*. **Post-transcriptional surface-trafficking & safety axes separate hits:** **`-LysosomalTrap` AUROC = `0.833`**, **`-MetabolicDrift` AUROC = `0.833`**, **Sheddase Suppression AUROC = `0.667`**, **Healthy-Tissue `TWI` AUROC = `0.667`** (`0.833` genome-centered). **`#1` live untested lead: `GS-9973` (`SYK`, score `+0.593`, `TWI = +1.81`)**. | **SPLIT (TRAFFICKING HIT / TRANSCRIPT NULL)** |
| **H2B** | Breaking `TPC-1` CAR-T Resistance Across Orthogonal Survival Shield | **`4 / 6` combinations** enter the upper-right sensitization quadrant (`Δℓ_GPNMB > 0` & `ΔCytolysis > 0`) in `TPC-1`: **`NVP-BHG712 + Navitoclax`** (`+6.80 / +3.73`, `+4.63` positive epistasis), **`NVP-BHG712 + Birinapant`** (`+5.54 / +4.14`), **`GS-9973 + IFNG`** (`+4.30 / +6.98`, **`+7.55`** positive epistasis overcoming `IFNG` alone `-14.64`), **`GS-9973 + A-1331852`** (`+4.04 / +4.97`). Strong non-additive Shai epistasis (`‖δ_AB - (δ_A+δ_B)‖ / ‖δ_A+δ_B‖ = 0.44–0.70`), including antagonistic collapse of `NVP-BHG712 + A-1331852` (`-9.50`). | **CONFIRMED** |
| **H2C** | Healthy-Tissue Therapeutic Window (`Tumor` vs. `Healthy_Lung_AT2` & `Healthy_Thyrocyte`) | **`3 / 30` perturbations flagged for iatrogenic Lung AT2 backfire** (`AT2 ΔGPNMB > 0` & `ΔCyto > 0`): **`Tesaglitazar` (`#2` FP, `TWI = -6.60`)**, **`Navitoclax` monotherapy (`-0.89`)**, and **`Birinapant` monotherapy (`-1.41`)**. Remarkably, pairing `Navitoclax` or `Birinapant` with `NVP-BHG712` **flips Lung AT2 negative** (`-1.45`, `-4.98`, `TWI = +1.40 / +1.84`), creating **`5` differential lung-shielding leads** topped by **`GS-9973 + IFNG` (`TWI_mean = +6.05`)** and **`GS-9973` (`TWI_mean = +5.83`)**. | **CONFIRMED** |
| **H2D** | Context-Dependent Bilinear Operator Audit (`M_ctx`, Wang et al. Eq. M.2 across `6` cells × `20` perts) | Exact ANOVA (`err <= 2.2e-16`): cell×pert interaction accounts for **`19.6%`** of `L23` Bio-LEACE variance (`r_eff = 4.59`), **`14.5%`** of `19,881`-gene variance (`r_eff = 4.39`), and **`18.1%`** of `GPNMB` variance (`r_eff = 3.51`) with **`11 / 20` `GPNMB` context sign flips**. In LOCO across `6` cells, perturbation main effect explains `61.2%` of `GPNMB` (`r = +0.786`, sign `78.1%`) and `70.0%` of `Cytolysis` (`r = +0.838`, `86.7%`); `L23` bilinear `M_ctx` lifts `GPNMB` sign concordance (`79.8%`) without beating shrinkage in $R^2$ at `N = 5` training cells (`0.598` vs `0.612`). | **CONFIRMED (18.1% INTERACTION / 11 FLIPS)** |
| **H3.1** | `Lineage-LEACE` Depth Emergence (`L17 → L41`) & `A2`/`A6` Continuous Isotopes | `L23` (`54.8%` PLE/KV boundary) `s4` Archetype/Lineage SNR surges **`162×`** (`0.074 → 11.973`, `cov_res = 1.34e-16`), then collapses at `L29–L41`. `A2` biological isotope LOO = **`6/8 (75.0%)`** (`|PC1 r| = 0.536`); wild-vindicated **`A6`** shows consistent positive trend (`L23 s4 |PC1 r| = 0.593`, `7/8` median-split LOO; `19.9k`-gene `LOO r = +0.546`, `ρ = +0.595`, `p = 0.12–0.16` at `N = 8`). | **PARTIAL (`L23` PEAK / SMALL-N TREND)** |
| **H3.2** | Cross-Kingdom Quotient (`8×8` Centroids vs. Continuous `12D` & `5D` $\mathbf{P}_{A1..A8}^\perp$) | Coarse **`8×8` archetype centroids align significantly at `L23`** (`diag cos = +0.2559` vs `offdiag = -0.041`, `5k`-perm **`p = 0.0132`**; collapses at `L29` to `-0.157, p = 0.867`). **Case-level continuous prose alignment is a clean substrate-boundary null** across *all* subspaces: `u1..u6` (`r_proc = 0.209, p = 0.810`), `u7..u12` (`0.252, p = 0.343`), `5D P_perp` (`0.187, p = 0.810`, `max_orth_err = 1.67e-16`), full `12D` (`0.297, p = 0.841`), and `Bio → Unseen OPTIMA` (`15.6%` vs `12.5%` chance, `p = 0.275`). | **SPLIT (COARSE HIT / FINE SUBSTRATE NULL)** |
| **H3.3** | Low-Rank `M_rem` & Exact Curl vs. `M_post^bio` Isotropic Random-Matrix Skew Null | **`M_post^bio` skew (`67.40%`) sits right on the $\sqrt{11/24} = 67.70\%$ isotropic random-matrix null** (`excess = -0.30%`, `askew 5k-perm p = 0.8692`, `M_rem^bio 5k-perm p = 0.842`, `operator_nonnull_verified = False`, matching Wild Postmortems' `76.5%` Placebo skew). Genuinely non-null rotational/bilinear geometry holds in **Curated Prose `M_post`** (`perm p < 2e-4`, `87.5%` OPTIMA), **Move 2 `TPC-1` 2D epistasis**, and **Move 3.5 `L23 ↔ BSF` (`p = 9.99e-4`)**; `M_rem^bio` top-6 energy = `83.65%`, exact Helmholtz `J_curl / L = 58.30%` (`sym_err = skew_err = 0.0`). | **SPLIT_LOWRANK_CURL_EXACT_MPOST_ISOTROPIC_NULL** |
| **H3.4** | `Intervention != Co-Expression` Null Replication vs. Backfire `T_ij^bio` | **Landmark null replicated live in single-cell biology:** Wave 1 static `128`-block `Block-Ising` $J_{gh}$ vs. live `CellGemma` backfire flux (`28` pairs): **`r = +0.0219`, `ρ = +0.0033`, `10k`-perm Mantel `p = 0.4732`**. Cross-kingdom `T_bio` vs. Prose `T_ij` (`56` off-diag pairs) is a clean substrate null (`r = -0.1187, p = 0.808`). | **ISING NULL REPLICATED** |
| **H3.5** | Internal `L23` Interventional Shifts ↔ Decoded `128`-Block `GrassmannianBSF` Readout (`PlatonicTransferEngine`) | Strictly held-out `bio_te` (`48` intervention pairs, trained on `144` `bio_tr` pairs): **`r_proc = 0.4959` (`1,000`-perm `p = 9.99e-04`)**, `direct r = +0.1321` (`p = 0.00148`), Top-1 retrieval `8.33%` (`4×` chance `2.08%`), within-`L23` `stabilize > backfire` win rate = **`68.75%`**, exact antisymmetry (`max_antisym_error = 0.0`). | **CONFIRMED** |

---

## 2. Methodological Finding: Removing Position-0 Syntax Bias & Autoregressive Truncation

Live inference on `google/cellgemma-e4b` immediately uncovered **two measurement realities** essential for accurate mechanistic MRI:

1. **Autoregressive Truncation Bias Confirmed Live (`52 / 52` Stage 2 Rollouts):** Across all `52` rollout suites (`B = 6 × 128` tokens: `1` greedy + `5` stochastic `T = 0.7`, emitting `~31–32` `+GENE` and `~31–32` `-GENE` tokens per rollout, e.g. `+TNFRSF10D -KRT18 +FA2H -DUSP4 +GPI -DUSP6 ...`), `GPNMB` never entered the top-`32` autoregressively emitted genes in `128` tokens, causing Stage 2 `ExpressionDecoder` to fall back to `tahoe_mean_delta` (`GPNMB_LFC = +0.00035, t = +0.35` across all `52` runs; Spearman $\rho = 0.0$). This directly corroborates Wang et al. (p. 16)'s truncation limitation and proves why **untruncated `19,881`-gene first-step log-odds** are mandatory for threshold-free drug interrogation.
2. **Eliminating Position-0 `+` Grammar Offset in Exact Conditional Log-Odds:** Because CellGemma's residual syntax deterministically emits `+` before `-` at token position `0`, `P("+" | pos=0) = 1.000` across all `214` prompts, so `log P("+"|pos=0) - log P("-"|pos=0)` is a giant **position-0 grammar constant (`+11.39` to `+31.55`, `std = 3.27`)** identical across all `19,881` genes. Because Stage A saved `log_p_plus_f16` and `log_p_minus_f16` separately, Stage B strips this constant cleanly and operates on the exact gene-conditional signed log-odds:
   $$\ell_{\text{cond}}(g \mid c, p) = \log P(g \mid \text{prompt}(c, p), \text{``+''}) - \log P(g \mid \text{prompt}(c, p), \text{``-''})$$
   paired with vehicle-subtracted $\Delta \ell_{\text{cond}}(g) = \ell_{\text{cond}}(g \mid c, p) - \ell_{\text{cond}}(g \mid c, \text{DMSO})$ and pure upregulation log-probability shift $\Delta \log P(+g)$ (zero re-harvesting, zero label leakage).

---

## 3. Move 2: Live `GPNMB` CAR-T Perturbation MRI, `TPC-1` Epistasis & Pulmonary Safety

### 3.1 Move 2A — Non-Circular Table A.21 Resolution: Selection Bias vs. Post-Transcriptional Surface Trafficking

Running `compute_noncircular_table_a21_scores(...)` strictly blind to `wetlab_status` (verified bitwise invariant under status inversion and deletion in [`tests/test_cellgemma_wave2.py`](tests/test_cellgemma_wave2.py)), with live `Bio-LEACE` erasing `6` unsupervised stress/metabolic confounds at `L23` (`cov_res = 2.34e-16`, `proj_res = 1.44e-14`, `idemp_err = 9.02e-15`):

| A.21 # | Compound (`Target`, Conc.) | Post-Hoc Wet-Lab | Non-Circ. Score | `L23` Drug↔KD (`LEACE`) | `Δℓ_GPNMB` `BCP / IHH / TPC` | `Δlog P(+GPNMB)` `BCP / IHH / TPC / AT2` | `AT2 / Thy` `Δℓ_GPNMB` | **`TWI_min`** | **Sheddase Fav** | **Lyso Trap** | **Metab Drift** |
|---:|---|---|---:|---:|---|---|---|---:|---:|---:|---:|
| `#1` | **`NVP-BHG712`** (`EPHA2`, `2.5 µM`) | **HIT (3/3)** | `-0.117` | `+0.088` | `-10.20 / -1.50 / -1.11` | **`+2.58 / +3.31 / +5.20 / -4.33`** | `-10.88 / -13.27` | **`+0.67`** | **`+9.48`** | **`+0.45`** | `11.29` |
| `#2` | `Tesaglitazar` (`PPARA`, `100 µM`) | **FP** | `+0.302` | `+0.193` | `-5.97 / -2.62 / -3.14` | `+4.66 / +6.00 / +0.89 / +5.40` | **`+0.63`** `/ -6.89` | **`-6.60`** | `+5.98` | `+7.61` | `11.36` |
| `#3` | `TGX-221` (`PIK3CB`, `2.0 µM`) | **FP** | `+0.476` | `+0.393` | `-0.74 / +6.34 / +5.91` | `+5.79 / +7.46 / +7.75 / +1.34` | `-1.10 / -1.04` | `+0.30` | **`-4.21`** | **`+17.66`** | **`20.99`** |
| `#4` | `Prednisone` (`NR3C1`, `10 µM`) | Untested (`#2`) | `+0.032` | `+0.222` | `-9.72 / -3.76 / -5.91` | `-1.44 / +3.40 / -0.28 / -0.52` | `-5.91 / -14.72` | `-3.81` | `+4.47` | `+11.22` | `14.79` |
| `#5` | `GO-6976` (`PRKD1`, `1.0 µM`) | Untested (`#3`) | `-0.066` | `+0.324` | `-11.80 / -7.49 / -8.97` | `+7.89 / +6.79 / +8.78 / +4.36` | `-6.14 / -9.91` | `-5.66` | `+1.68` | `+8.59` | `11.64` |
| `#6` | **`GS-9973`** (`SYK`, `2.0 µM`) | **Untested (`#1`)** | **`+0.593`** | `+0.328` | `-3.34 / +0.60 / +4.77` | **`+4.03 / +3.91 / +6.43 / -1.83`** | **`-5.72 / -5.16`** | **`+1.81`** | `-1.23` | `+13.26` | `18.78` |
| `#7` | **`Marimastat`** (`MMP2`, `20 µM`) | **HIT (B-CPAP)** | `-0.051` | `+0.173` | `-9.12 / +0.74 / -10.33` | `+3.93 / +6.55 / -0.36 / +4.88` | `-5.11 / -12.31` | `-5.22` | `-0.17` | `+8.73` | `15.55` |
| `#8` | **`DMH-1`** (`BMPR1B`, `10 µM`) | **HIT (B-CPAP)** | `-0.533` | `+0.103` | `-4.00 / -0.93 / -4.52` | `-1.88 / +1.82 / -2.08 / +0.10` | `-2.65 / -11.00` | `-1.87` | `+0.66` | `+7.10` | **`9.23`** |
| `#9` | `Tazarotene` (`RARB`, `5 µM`) | Untested (`#4`) | `-0.076` | `+0.407` | `-11.73 / -12.08 / -12.14` | `-7.83 / -10.73 / -8.27 / -10.50` | `-10.81 / -16.94` | `-1.33` | `-3.91` | `+1.57` | `7.10` |
| `#10` | `FR-180204` (`MAPK3`, `10 µM`) | Untested (`#5`) | `-0.560` | `+0.061` | `-5.55 / -0.73 / -1.83` | `+0.92 / +1.24 / +0.80 / -1.77` | `-2.42 / -9.69` | `-3.12` | `+0.99` | `+5.05` | `14.54` |

**Mechanistic Explanation of the Split Table A.21 Verdict:**
1. **Why Transcriptional / `L23` Drug↔KD Alone Gives `AUROC = 0.00–0.17` (Selection-Bias Paradox):** `Tesaglitazar` (`#2`) and `TGX-221` (`#3`) were nominated into Table A.21 *by `CellGemma-E4B` itself* precisely because `CellGemma` internally predicts stronger on-target transcriptional `GPNMB` upregulation and higher `L23` Drug↔KD alignment for them (`TGX-221`: `L23 = +0.393`, `Δℓ = +3.83`; `Tesaglitazar`: `L23 = +0.193`) than for `Marimastat` (`#7`) and `DMH-1` (`#8`). Interrogating the same model on transcriptional `GPNMB` alone cannot undo its own top-10 selection bias (15-point wet-lab Spearman $\rho = -0.328, p = 0.233$).
2. **Why Post-Transcriptional Trafficking & Safety Axes Resolve Both False Positives (`AUROC = 0.667–0.833`):**
   - **`TGX-221` (`PIK3CB` FP):** Predicts the **#1 highest lysosomal retention trap (`LAMP1/2, CTSD/B, SQSTM1` = `+17.66` vs. `NVP-BHG712 = +0.45`, `39×` higher)**, **#1 worst sheddase activation (`sheddase_fav = -4.21` vs. `NVP-BHG712 = +9.48` — cleaving GPNMB off the cell surface!)**, and **#1 highest metabolic drift (`20.99`)**.
   - **`Tesaglitazar` (`PPARA` FP):** Predicts **`17×` higher lysosomal retention (`+7.61`)** and the **worst pulmonary Therapeutic Window of all 10 drugs (`TWI_min = -6.60`, `AT2 = +0.63`, `Δlog P(+GPNMB) = +5.40`)** — triggering an iatrogenic Lung AT2 backfire flag!
   - Across the `N = 5` tested Table A.21 leads (`3` hits vs. `2` FPs = `6` ordered pairs), **`-LysosomalTrap` (`AUROC = 0.833`, `5/6` wins, hits `+5.43` vs. FPs `+12.64`)**, **`-MetabolicDrift` (`AUROC = 0.833`, `12.02` vs. `16.18`)**, **`Sheddase Suppression` (`AUROC = 0.667`, `+3.32` vs. `+0.89`)**, and **`TWI_min` (`AUROC = 0.667`; `0.833` genome-centered)** separate surface-validated hits from transcriptional false positives. **Small-$N$ Power Note:** At $N = 5$ (`3` vs. `2`), even `AUROC = 0.833` (`5/6` wins) carries an exact one-sided Mann–Whitney $p = 0.20$ (the minimum achievable exact $p$ at $3$ vs. $2$ is $1/10 = 0.10$), so these post-transcriptional trafficking axes represent a sharp mechanistic diagnostic rather than a stand-alone powered statistical proof.
3. **Candid Risk/Reward Profile of `#1` Untested Lead `GS-9973` (`SYK`):** `GS-9973` ranks **`#1` of all 5 untested leads** (`score = +0.593`, `L23 Drug↔KD = +0.328`, `Δlog P(+GPNMB) = +4.03 / +3.91 / +6.43` across all `3` tumor lines vs. `-1.83` in Lung AT2) and achieves the **#1 highest monotherapy `TWI_min` (`+1.812`, `TWI_mean = +5.833`)** among all 10 Table A.21 compounds—surpassing even `NVP-BHG712` (`+0.672`). Its dose titration exhibits an inverted-U optimum around `1.25–2.0 µM` (`+1.11 / +0.68` vs. `-14.18` at `0.31 µM` and `-8.86` at `5.0 µM`; matching `NVP-BHG712`'s peak at `2.5 µM`). **Essential Caveat:** `GS-9973` monotherapy also exhibits elevated lysosomal retention (`Lyso Trap = +13.26`), mildly unfavorable sheddase balance (`Sheddase = -1.23`), and high metabolic drift (`18.78`), making **`GS-9973 + IFNG` + surface flow cytometry** (not monotherapy mRNA) essential to verify cell-surface presentation.

### 3.2 Move 2B & 2C — Breaking `TPC-1` CAR-T Resistance & Discovery of Pulmonary-Shielding Epistasis

Evaluating single agents and dual combinations in the orthogonal `2D` `(GPNMB Antigen, Extrinsic CAR-T Cytolysis)` plane (`orth_residual = 0.0`) across `TPC-1`, `B-CPAP`, `Healthy_Lung_AT2`, and `Healthy_Thyrocyte`:

| Combination / Regimen | ID | `TPC-1` `Δℓ_GPNMB` | `TPC-1` `ΔCyto` | Upper-Right Sensitized? | `AT2` `Δℓ_GPNMB` (`ΔCyto`) | `Thy` `Δℓ_GPNMB` | **`TWI_min`** (`TWI_mean`) | Iatrogenic Flag? | Shai Epistasis (`‖δ_epi‖/‖δ_add‖`, `cos_add L23`, `GPN epi`) |
|---|---|---:|---:|:---:|---|---:|---:|:---:|---|
| `NVP-BHG712` *(single)* | Base | `-1.11` | `+4.89` | No | `-10.88` (`+4.04`) | `-13.27` | `+0.67` (`+6.60`) | No | — |
| `GS-9973` *(single)* | Base | `+4.77` | `+9.60` | Yes | `-5.72` (`+7.47`) | `-5.16` | `+1.81` (`+5.83`) | No | — |
| `Navitoclax` *(single)* | Single | `+3.27` | `+8.69` | Yes | **`+1.36` (`+4.32`)** | `-4.75` | **`-0.89`** (`+0.51`) | **YES (AT2!)** | — |
| `Birinapant` *(single)* | Single | `+9.71` | `+9.49` | Yes | **`+1.81` (`+5.37`)** | **`+1.00`** | **`-1.41`** (`+3.24`) | **YES (AT2+Thy!)** | — |
| `IFNG` *(single)* | Single | **`-14.64`** | `+4.84` | No | `-16.92` (`+2.20`) | `-14.09` | `-0.21` (`+0.88`) | No | — |
| **`NVP-BHG712 + Navitoclax`** | `TPC1-H1a` | **`+6.80`** | **`+3.73`** | **YES** | **`-1.45`** (`+1.22`) | `-1.73` | **`+1.40`** (`+4.82`) | **No (SHIELDED!)** | `0.450`, `cos=+0.751`, **`GPN epi=+4.63`** |
| `NVP-BHG712 + A-1331852` | `TPC1-H1b` | `-9.50` | `+4.62` | No | `-16.81` (`+1.99`) | `-20.28` | `-2.16` (`+2.58`) | No | `0.699`, `cos=+0.483`, **`GPN epi=-12.08`** *(antagonistic!)* |
| **`NVP-BHG712 + Birinapant`** | `TPC1-H2` | **`+5.54`** | **`+4.14`** | **YES** | **`-4.98`** (`+2.03`) | `-3.84` | **`+1.84`** (`+5.61`) | **No (SHIELDED!)** | `0.522`, `cos=+0.536`, `GPN epi=-3.06` |
| `NVP-BHG712 + IFNG` | `TPC1-H3` | `-4.52` | `+1.80` | No | `-11.45` (`-0.32`) | `-14.61` | **`+3.02`** (`+4.98`) | No | `0.579`, `cos=+0.640`, `GPN epi=+4.62` |
| **`GS-9973 + A-1331852`** | `GS9973-H1b` | **`+4.04`** | **`+4.97`** | **YES** | **`-5.16`** (`+2.86`) | `-6.14` | **`+0.67`** (`+4.93`) | **No (SHIELDED!)** | `0.480`, `cos=+0.527`, `GPN epi=-4.42` |
| **`GS-9973 + IFNG`** | `GS9973-H3` | **`+4.30`** | **`+6.98`** | **YES** | **`-5.39`** (`+4.11`) | `-5.28` | **`+2.52`** (**`+6.05`**) | **No (SHIELDED!)** | `0.441`, `cos=+0.608`, **`GPN epi=+7.55` / `Cyto epi=+2.30`** |

**Three Flagship Translational Findings:**
1. **Pulmonary-Shielding Epistasis:** Only `3 / 30` perturbations across the entire Move 2 screen triggered iatrogenic `Healthy_Lung_AT2` backfire (`AT2 ΔGPNMB > 0` & `ΔCyto > 0`): **`Tesaglitazar` (`#2` FP)**, **`Navitoclax` monotherapy**, and **`Birinapant` monotherapy**. Pairing `Navitoclax` or `Birinapant` with `NVP-BHG712` **flips `Healthy_Lung_AT2` from positive (`+1.36 / +1.81`) to strongly negative (`-1.45 / -4.98`)** while elevating `TPC-1` to `+6.80 / +5.54` (`+4.63` positive epistasis on `NVP-BHG712 + Navitoclax`)!
2. **Synergistic `GS-9973 + IFNG` Epistasis (`#1` Differential Lung-Shielding Candidate):** `IFNG` monotherapy severely suppresses `GPNMB` (`-14.64` in `TPC-1`), yet `GS-9973 + IFNG` delivers **`+7.55` positive antigen epistasis** and **`+2.30` positive cytolysis epistasis** (`TPC-1 = +4.30 / +6.98`, `Healthy_Lung_AT2 = -5.39`, `TWI_mean = +6.05`, `TWI_min = +2.52`).
3. **Non-Linearity Beats Naive Additivity (`NVP-BHG712 + A-1331852` Antagonism):** Despite `A-1331852` monotherapy inducing `+3.69` `GPNMB` in `TPC-1`, combining it with `NVP-BHG712` triggers **`-12.08` antagonistic epistasis** (`TPC-1 = -9.50`, `norm_ratio = 0.699`), whereas `GS-9973 + A-1331852` remains strongly positive (`+4.04 / +4.97`)—proving that Wave 2 live forward passes catch **real non-additive drug-drug interactions** invisible to linear Wave 1 embedding addition.

### 3.3 Move 2D — Context-Dependent Bilinear Operator Audit (`M_ctx`, Wang et al. Eq. M.2)

Decomposing the complete `6`-context × `20`-shared-perturbation matrix (`120` matched `(c, p)` responses) via exact two-way Eq. M.2 ANOVA ($\Delta(c, p) = \bar{\mu} + \mu_c + \mu_p + \delta_{\text{ctx}}(c, p)$, `anova_sum_err <= 2.22e-16`):

| Representation Tensor (`6 × 20` or `4 × 30`) | Cell Main Share | Pert Main Share | **Cell×Pert Interaction Share** | Interaction `r_eff` | Top-1 / Top-2 Energy |
|---|---:|---:|---:|---:|---:|
| **`L23` Bio-LEACE Hidden (`6 × 20 × 2560`)** | `8.1%` | `72.3%` | **`19.6%`** | `4.59` | `33.8% / 55.8%` |
| `L23` Raw Hidden (`6 × 20 × 2560`) | `4.9%` | `83.9%` | `11.2%` | `4.42` | `36.4% / 61.3%` |
| **`19,881`-Gene `Δℓ_cond` (`6 × 20 × 19881`)** | `4.7%` | `80.8%` | **`14.5%`** | `4.39` | `36.0% / 61.2%` |
| **`GPNMB` Scalar (`6 × 20`)** | `8.9%` | `73.1%` | **`18.1%`** | **`3.51`** | `53.6% / 74.4%` |
| `CAR-T Cytolysis` Scalar (`6 × 20`) | `7.1%` | `79.1%` | `13.8%` | `3.20` | `59.5% / 79.6%` |
| `GPNMB` `4`-Context w/ Combos (`4 × 30`) | `9.7%` | `76.0%` | `14.3%` | `2.12` | `73.1% / 91.3%` |

- **Context Sign Flips (`11 / 20` on `GPNMB`, `9 / 20` on `Cytolysis`):** Over half of perturbations flip `GPNMB` sign across the `6` contexts:
  - `Marimastat` spans `16.54` log-odds (`IHH-4 = +0.74` vs. `B-CPAP = -9.12`, `TPC-1 = -10.33`, `Thyrocyte = -12.31`).
  - `GS-9973` flips across the exact tumor-vs-healthy boundary (`TPC-1 = +4.77`, `IHH-4 = +0.60` vs. `Healthy_Lung_AT2 = -5.72`, `Healthy_Thyrocyte = -5.16`).
  - `Tesaglitazar` flips in the *wrong* direction (`Healthy_Lung_AT2 = +0.63` vs. negative across all three tumor lines).
  - `KD_PIK3CB` flips from `TPC-1 = -2.13` to `Healthy_Lung_AT2 = +9.10` (`tumor - AT2 = -7.68`).
- **Leave-One-Cell-Out (LOCO) Context-Free vs. Bilinear `M_ctx`:** Unlike wild prose postmortems (where context-free remedy rules collapsed to `44.4%`), inside `CellGemma`'s trained perturbation space the perturbation main effect explains `61.2%` of held-out `GPNMB` variance (`r = +0.786`, sign concordance `78.1%`) and `70.0%` of `Cytolysis` (`r = +0.838`, `86.7%`). Conditioning on baseline `L23` vehicle embeddings (`2`-PC bilinear `M_ctx`) nudges `GPNMB` sign concordance to **`79.8%`** (`r = +0.783`), while candidly trailing slightly in $R^2$ (`0.598` vs. `0.612`; Cytolysis `0.670` vs. `0.700`) because `5` training cells cannot reliably parameterize a `r_eff = 3.51` interaction spectrum without overfitting—confirming that context-specific screening (especially adding healthy epithelial controls) remains irreplaceable.

---

## 4. Move 3: Cross-Kingdom Periodic Table — Universal Structural Laws vs. Substrate-Bound Operators

![Move 3: Cross-Kingdom Periodic Table — Universal Structural Laws vs. Substrate-Bound Operators](artifacts/cellgemma_mri/figures/fig4_cross_kingdom_periodic_table.svg)

Move 3 executed `448` live `CellGemma-E4B` forward passes across all `64` paired `Biology_Physiology` episodes (`4` orthogonal lineages $\perp$ `8` archetypes, strict `48` train / `16` test + `4`-fold OOF CV) and tested every Study 5 / Discovery Probe / Wild Postmortem law across the prose↔transcriptome boundary:

### 4.1 What IS Universal Across Prose & Single-Cell Biology
1. **Mid-Network `LEACE` Carrier-Cone Erasure (`162.7×` SNR Surge Strictly at `L23` `54.8%` PLE/KV Boundary):**
   - Raw `s4` activations sit in a tight `0.994–0.9996` cone where `Archetype / Lineage SNR = 0.036–0.074`. Exact `Lineage-LEACE` (`cov_res = 1.34e-16`, `idemp_err = 7.22e-16`) spikes `s4` SNR sharply at **`L23` (`0.0736 → 11.9731`, `162.7×` gain)** before collapsing at deep KV-shared layers `L29–L41` (`6.89 → 7.63`), matching our `L20/36` (`55.6%`) and `L22/40` (`55.0%`) mid-network law. At `L23`, `s4` state achieves **`20.3%` OOF (`25.0%` `bio_te`)** 8-way accuracy alongside the `162.7×` SNR surge, whereas single-case `s4 - s1` accuracy sits at chance (`12.5%` OOF) before 6-episode `8×8` centroid pooling (`+0.2559, p = 0.0132`).
2. **Coarse `8×8` Archetype Centroid Alignment at `L23`:**
   - Out-of-fold `CellGemma L23` ↔ `Qwen3/Granite` Consensus `8×8` centroid cosine: **`diag = +0.2559`** vs. **`offdiag = -0.041`**, `5,000`-perm **`p = 0.0132`** (individually `Qwen3`: `+0.188, p = 0.037`; `Granite`: `+0.219, p = 0.025`; collapses completely at deep `L29` to `-0.157, p = 0.867`).
3. **Low-Rank `M_rem^bio` & Exact Helmholtz Curl vs. `M_post^bio` Isotropic Random-Matrix Skew Null (`H3.3` Audit Correction):**
   - For any isotropic random $12 \times 12$ Gaussian matrix $G$, its skew part $A = \frac{1}{2}(G - G^\top)$ has $d(d-1)/2 = 66$ degrees of freedom out of $144$, yielding analytical expected Frobenius norm ratio $\mathbb{E}_{\text{iso}}[\|A\|_F / \|G\|_F] \approx \sqrt{(d-1)/(2d)} = \sqrt{11/24} = \mathbf{67.70\%}$ (and symmetric $\sqrt{13/24} = 73.60\%$).
   - Consequently, **`M_post^bio`'s `67.40%` skew fraction (`excess = -0.30%`, `askew_perm_5k_p = 0.8692`, `M_rem^bio perm_5k_p = 0.842`, `operator_nonnull_verified = False`) on the 64 static gene-bag episodes — like the `76.5%` Placebo skew in Wild Postmortems — is an isotropic random-matrix null**, NOT a verified rotational operator!
   - By contrast, **genuinely non-null rotational/bilinear geometry** IS verified where the operator norm exceeds permutation null: Curated Prose `M_post` (`perm p < 2e-4`, `87.5%` OPTIMA win rate), Move 2's `TPC-1` 2D `(GPNMB, Cytolysis)` epistasis, and Move 3.5's `L23 ↔ GrassmannianBSF` bridge (`p = 9.99e-4`). Within `Move 3`, `M_rem^bio` concentrates `83.65%` of energy in its top `6` modes (`vs 93.43%` prose) and Helmholtz decomposition `L^bio = S_grad^bio + J_curl^bio` is algebraically exact (`sym_err = skew_err = 0.0`, `recon_err = 2.78e-17`, `J_curl / L = 58.30%`).
4. **Landmark `Intervention != Static Co-Expression` Null Replicated in Live Biology:**
   - Wave 1 static `128`-block `Block-Ising` $J_{gh}$ projected onto the `8` biological archetypes vs. live `CellGemma` backfire transmutation flux (`28` unordered pairs): **`Pearson r = +0.0219`, `Spearman ρ = +0.0033`, `10,000`-perm Mantel `p = 0.4732`**. Static co-expression embeddings cannot predict causal interventional transitions in biology any more than in prose!
5. **Internal `L23` Interventional Shifts Align Strongly with `128`-Block `GrassmannianBSF` Readouts (`PlatonicTransferEngine`):**
   - Fitting `PlatonicTransferEngine` unsupervised on `144` `bio_tr` intervention pairs (`(stabilize, backfire, mismatch)` shifts) and evaluating zero-shot on **`48` strictly held-out `bio_te` pairs**: **`r_proc = 0.4959` (`1,000`-perm `p = 9.99e-04`)**, `direct r = +0.1321` (`p = 0.00148`), Top-1 twin retrieval **`8.33%` (`4×` chance `2.08%`)**, within-`L23` `stabilize > backfire` win rate **`68.75%`**, and exact antisymmetry (`max_antisym_error = 0.0`).
6. **Isotope Substructure (`A2` & Wild-Vindicated `A6`):**
   - `A2` biological isotope (`A2+` proteostasis vs. `A2-` transport/slot) achieves **`6/8 (75.0%)`** LOO (`|PC1 r| = 0.536`) in `CellGemma L23`.
   - Wild-vindicated **`A6`** (*Slow Cumulative Reserve Erosion vs. Abrupt Cliff*, `N = 8`) shows a consistent positive cross-kingdom trend on both `L23 s4` (`|PC1 r| = 0.593`, `7/8 = 87.5%` median-split LOO, intercept-free `LOO r = +0.359`) and `19,881`-gene `LO_delta` (`|PC1 r| = 0.579`, `LOO r = +0.546`, `ρ = +0.595`, `7/8` median-split LOO; candidly underpowered at `N = 8`, `p = 0.12–0.16`).

### 4.2 What Is Substrate-Bound (Clean Nulls Consistent with Wild Postmortems)
- **Continuous Case-Level Prose↔Transcriptome Alignment (`u1..u6`, `u7..u12`, `5D` $\mathbf{P}_{A1..A8}^\perp$, `12D`):** Expanding from `6D` to full `12D` (`u1..u6`: `r_proc = 0.209, p = 0.810`; `u7..u12`: `0.252, p = 0.343`; `5D P_perp`: `0.187, p = 0.810`, `max_orth_err = 1.67e-16`; full `12D`: `0.297, p = 0.841`) and testing `Bio → Unseen OPTIMA Engineering` (`15.6%` vs. `12.5%` chance, `p = 0.275`) yields clean nulls. The prose↔transcriptome case-level gap is a **genuine substrate boundary** (static `256`-gene expression bags lack chronological causal prose syntax), not a `6D` truncation artifact.
- **Interventional Shift to Prose & Backfire `T_ij^bio` vs. Prose `T_ij`:** `L23` `stab - back` → prose `dq_stab - dq_back` raises `oof64 direct r` `3×` over static crisis (`+0.0704, p = 0.051` vs. `+0.0233, p = 0.519`), yet Procrustes remains non-significant (`0.313, p = 0.312`), `M_rem^bio` case-specific pairing is null (`56.25%, p = 0.402`), and `T_bio` vs. Prose `T_ij` (`56` off-diag pairs) is null (`r = -0.119, Mantel p = 0.808`).

---

## 5. Three-Regime Synthesis Table: Universal Structural Laws vs. Substrate-Calibrated Operators

| Structural / Dynamical Axis | **Regime 1: Curated Prose (`N = 512`, `Qwen3` × `Granite`)** | **Regime 2: Wild Postmortems (`N = 280`, `40%` Post-Cutoff)** | **Regime 3: Live `CellGemma-E4B` Single-Cell Perturbations** | **Cross-Regime Law Classification** |
|---|---|---|---|---|
| **Carrier-Cone Erasure (`LEACE`)** | Raw cos `0.995`; SNR **`10.2× / 18.9×`** (`L20 / L22`, ~55% depth) | Brand/date invariant (`cos = 0.960`); zero post-cutoff drop (`Δr = -0.0015`) | Raw `s4` cos `0.994`; **`162×` SNR surge strictly at `L23` (`54.8%`)** (`cov_res = 1.3e-16`) | **UNIVERSAL STRUCTURAL LAW** |
| **Factored Low-Rank Subspaces** | `12D` Quotient; `6D` Quantum modes; `5D P_perp` | `12D r_proc = 0.774`, `u7..12 = 0.761 > u1..6 = 0.751`, `5D P_perp = 0.661` (`46%` var) | `303` MP bio spikes; `128×4D` `GrassmannianBSF` (`2.16×` tighter than SAE); **`L23 ↔ BSF r_proc = 0.496, p = 9.99e-4`** | **UNIVERSAL STRUCTURAL LAW** |
| **Rotational Counter-Torque (`M_post` Skew vs. $\sqrt{11/24} = 67.7\%$ Iso Null)** | **`66.07%` (NON-NULL: `perm p < 2e-4`, `87.5%` OPTIMA)** | `62.69%` (Real Pairs) / **`76.53%` (Placebo — iso-null warning!)** | **`67.40%` (`excess = -0.30%`, `askew 5k-p = 0.869` — ISOTROPIC NULL on static bags!)** | **REQUIRES NON-NULL PERM GATE (TRAP AUDITED)** |
| **`Intervention != Static Co-Expression`** | Static Ising $J_{ij}$ fails to predict backfire flux (`p > 0.35`) | Empirical wild `M_post` orthogonal to S5 static/curated orientation (`cos = 0.014–0.038`) | Wave 1 `128`-block `Block-Ising` $J_{gh}$ vs. live backfire flux: **`r = +0.022, p = 0.473`** | **UNIVERSAL STRUCTURAL LAW** |
| **Continuous Isotopes (`A2`, `A6`)** | `A2` verified (`r = 0.97`); `A6` rejected only on `G` entropy `0.69 < 0.75` | **`A2` (`r = 0.809, p = 7e-9`) & `A6` (`r = 0.748, p = 6.8e-12`)** both replicate strongly | `A2` LOO `6/8 (75%)`; **`A6` positive trend (`L23 |PC1 r| = 0.593`, `7/8` med-LOO, DEG `r = +0.546`)** | **CROSS-DOMAIN GEOMETRIC / MIXED SEMANTICS** |
| **Zero-Shot Remedy / `M_rem` & `T_ij` Weights** | Held-out OPTIMA `87.5%` on clean `stabilize vs. backfire` | **Clean falsification (`44.4%` Real / `50.0%` balanced / `55.9%` Placebo)** | `T_bio` vs. Prose `T_ij` null (`r = -0.119, p = 0.808`); `GPNMB` has `18.1%` cell×pert interaction (`11/20` flips) | **SUBSTRATE-CALIBRATED (NO ZERO-SHOT TRANSFER)** |
| **Discrete `8`-Box Boundaries vs. Continuous Space** | Clean `8`-element OPTIMA transfer (`93.8%`) | Modest `K=3` ARI (`0.173`), heavy `A5/A6` skew, continuous `5D` manifold | Coarse `8×8` centroids align (`+0.256, p = 0.013`), case-level continuous bridge null (`r_proc = 0.19–0.30`) | **SUBSTRATE-CALIBRATED** |
| **Trajectory Curl (`J_curl`)** | `J_curl / L = 27.9%`, `Q↔G = 0.746` (`9.6σ`), lifts OPTIMA $R^2$ | `Q↔G = 0.610` (`5.9σ`), half amplitude (`13–17%`); S5 curl hurts wild $R^2$ (`-1.4` to `-2.4 pp`) | Exact Helmholtz `J_curl / L = 58.3%` on synthetic `s2→s3→s4` escalation | **QUALITATIVE UNIVERSAL / ORIENTATION SUBSTRATE-BOUND** |

---

## 6. Reproducibility & Artifact Map

```bash
# 1. Stage A (isolated sidecar .venv_cellgemma, transformers 5.25.0, Apple Silicon MPS + CPU PLE):
.venv_cellgemma/bin/python scripts/harvest_cellgemma_wave2.py

# 2. Stage B (locked primary .venv, 100% offline, zero PyTorch, ~6.7 s, <= 1.7 GB RSS, 12/12 archives):
.venv/bin/python scripts/run_cellgemma_wave2.py

# 3. Launch Zero-GPU Observatory Hub (< 1.5 s boot) and explore /cellgemma Tab 4 ("Wave 2 Live Perturbation"):
.venv/bin/python scripts/serve_observatory.py

# 4. Run full verification gates:
.venv/bin/pytest -v tests/test_cellgemma_wave2.py
.venv/bin/pytest -q
.venv/bin/python scripts/verify_paper_provenance.py
.venv/bin/python scripts/verify_latex_preprint.py
```

- **Code:** [`src/neural_mri/cellgemma/wave2_prompts.py`](src/neural_mri/cellgemma/wave2_prompts.py), [`src/neural_mri/cellgemma/live_gpnmb_mri.py`](src/neural_mri/cellgemma/live_gpnmb_mri.py), [`src/neural_mri/cellgemma/cross_kingdom_atlas.py`](src/neural_mri/cellgemma/cross_kingdom_atlas.py), [`src/neural_mri/cellgemma/figures_wave2.py`](src/neural_mri/cellgemma/figures_wave2.py), [`scripts/harvest_cellgemma_wave2.py`](scripts/harvest_cellgemma_wave2.py), [`scripts/run_cellgemma_wave2.py`](scripts/run_cellgemma_wave2.py), [`src/neural_mri/cellgemma/api.py`](src/neural_mri/cellgemma/api.py), [`src/neural_mri/server/static/cellgemma.html`](src/neural_mri/server/static/cellgemma.html), [`tests/test_cellgemma_wave2.py`](tests/test_cellgemma_wave2.py).
- **Tracked Artifacts:** `artifacts/cellgemma_mri/wave2/archive_cellgemma_wave1.sha256` (12th manifest), `cellgemma_wave2_summary.json`, `live_gpnmb_mri_summary.json`, `cross_kingdom_summary.json`, `harvest_provenance.json`, `bio_perturbation_atlas_64.json`, `wave2_cell_contexts.json`, `artifacts/cellgemma_mri/figures/fig3_live_gpnmb_therapeutic_window.svg`, and `artifacts/cellgemma_mri/figures/fig4_cross_kingdom_periodic_table.svg`.
