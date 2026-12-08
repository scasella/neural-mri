# Wave 11 (`wave11_hyperdim_8d_12d`) — Discovering, Falsifying, and Describing Irreducible `8D–12D` Hyperdimensional Concepts in Pure Pre-Trained Base Models

> **Two-Tier Cross-Substrate Campaign (`0` SFT/RLHF chat models, `0` `.generate()` calls, `0` Top-K norm gating, `0` transductive leakage, `0` local-URI links).**

## 1. Executive Summary & Campaign Ledger

- **Stage B Offline Reproduction:** Zero-PyTorch (`torch` not in `sys.modules`, `transformers` not in `sys.modules`), deterministic `seed = 42`, wall-clock **`22.38 s`** (`< 25 s`: `True`), peak RSS **`0.588 GB`** (`<= 2.5 GB`: `True`).
- **Stage A Vault Footprint:** **`14.42 MB`** across all three pilots combined (`<= 40.0 MB` cap: `True`), harvested remotely on Google Colab GPU with strictly `Discovery-Train`-only orthonormal subspace compression and zero multi-GB shards on host SSD.
- **Two-Tier Promotion Outcome (`7` Candidates Evaluated Through Gates `#1–#9` + BH-FDR):**
  - **`TIER_1_UNIVERSAL_CROSS_SUBSTRATE`:** `0`
  - **`TIER_2_ATTENTION_SPECIFIC_CIRCUIT`:** `0`
  - **`REJECTED_REDUCIBLE_OR_NULL`:** `7`
- **5-Layer Xeno-Cards Synthesized:** `0` promoted + `3` diagnostic post-mortem/near-promotion cards (`3` total in [xenocards_8d_12d.json](artifacts/wave11_hyperdim_8d_12d/xenocards_8d_12d.json)); full ledger in [two_tier_hyperdim_ledger.json](artifacts/wave11_hyperdim_8d_12d/two_tier_hyperdim_ledger.json).

---

## 2. Master Two-Tier Hyperdimensional Promotion Table (`Gates #1–#9` + BH-FDR)

Every evaluated `8D` and `12D` candidate across Targets A, B, and C is reported transparently with exact Gate `#6`, Gate `#8` (`O(k)` Cayley irreducibility + `1,000` independent-brick shuffles), Gate `#9` (offline GBDT/RBF lower-order erasure + held-out lift), `Parkinson's` neutrality, and cross-substrate replication/dissociation metrics:

| ID | Dim | Candidate Structure | Classification | Primary Substrate | Blind `OPTIMA` Score (`p`) | Gate `#6` Max `R^2` | Gate `#8` `kappa_irred` / `z_shuf` | Gate `#9` `R^2_lower` / Lift (`p`) | BH-FDR `q` | Parkinson's / Control |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| `W11-A1` | `8D` | 8D Protein Triadic Epistasis & Bianchi Face-Twist | **`REJECTED_REDUCIBLE_OR_NULL`** | `ESM2_L16_Bidirectional` | `+0.0591` (`5.22e-01`) | `0.1429` (FAIL) | `0.315` / `+1.49` (FAIL) | `0.0000` / `+0.0042` (`9.99e-04`) | `1.00e+00` | Allele-disjoint + HIS7/GFP cross-protein holdout |
| `W11-A2` | `8D` | 8D Sign-Epistasis Rescue Flip (Long-Range beta-Sheet) | **`REJECTED_REDUCIBLE_OR_NULL`** | `ESM2_L16_Bidirectional` | `+0.4538` (`7.79e-01`) | `0.1429` (FAIL) | `0.315` / `+1.49` (FAIL) | `0.0000` / `+0.0198` (`1.15e-01`) | `1.00e+00` | Long-range x54 AUC=0.388 vs ProtGPT2=0.533 |
| `W11-A3` | `12D` | 12D 4th-Order Tesseract Epistasis (delta_ABCD) | **`REJECTED_REDUCIBLE_OR_NULL`** | `ESM2_L16_Bidirectional` | `+0.2237` (`2.35e-01`) | `0.1429` (FAIL) | `0.439` / `+8.25` (PASS) | `0.0133` / `+0.0035` (`3.12e-01`) | `1.00e+00` | Allele-disjoint 4th-order residual above 1st+2nd+3rd order |
| `W11-B1` | `8D` | 8D Semantic Non-Associative Tree Associator [x,y,z]_B | **`REJECTED_REDUCIBLE_OR_NULL`** | `Tier2_Attn_QG_CCA` | `+0.7585` (`9.99e-04`) | `0.0000` (PASS) | `0.347` / `-0.71` (FAIL) | `0.0000` / `-0.1811` (`1.00e+00`) | `1.00e+00` | Q4 Assoc AUROC=0.742 (raw=0.741, cos=+0.665) |
| `W11-B2` | `8D` | 8D Unconditional Quaternionic-Hopf SU(2) Loop Holonomy | **`REJECTED_REDUCIBLE_OR_NULL`** | `Tier2_Attn_QG_CCA` | `-2.1510` (`9.90e-01`) | `0.0000` (PASS) | `0.246` / `+7.18` (PASS) | `0.0000` / `+0.0000` (`9.90e-01`) | `1.00e+00` | 0 Top-K norm gating; exact marginal S^7 loop-order shuffle null |
| `W11-C1` | `12D` | 12D Broken Detailed Balance ({T_fwd, T_rev} vs T_eq) | **`REJECTED_REDUCIBLE_OR_NULL`** | `Tier1_3Species_CCA` | `+0.6019` (`9.99e-04`) | `0.0000` (PASS) | `0.335` / `-1.69` (FAIL) | `0.0000` / `+0.0000` (`1.00e+00`) | `1.00e+00` | Reg Neutrality=36.7% | Dry-Cyc vs Alarm-Eq=40.0% |
| `W11-C2` | `12D` | 12D Chiral Wilson 3-Cycle Orientation (T_fwd vs T_rev) | **`REJECTED_REDUCIBLE_OR_NULL`** | `Tier1_3Species_CCA` | `+0.7497` (`9.99e-04`) | `0.1584` (FAIL) | `0.335` / `+11.54` (PASS) | `0.0000` / `+0.1042` (`9.99e-04`) | `6.99e-03` | C2 Reg=50.0% (PASS) | OppSign=83.3% | O(4)^3=8.7e-18 |

### Cross-Substrate Replication vs. Architectural Dissociation Detail

| Candidate | Disjoint Substrate Metrics | Gate Verdict Summary |
|---|---|---|
| `W11-A1` (`REJECTED_REDUCIBLE_OR_NULL`) | `ESM2_L16_r=0.0591`, `ESM2_L16_p=0.52153`, `ProtGPT2_L18_r=-0.0841`, `ProtGPT2_L18_p=0.36109`, `CCA_r=-0.146` | `G6=FAIL, G8=FAIL, G9=PASS, Park=PASS` |
| `W11-A2` (`REJECTED_REDUCIBLE_OR_NULL`) | `ESM2_L16_auc=0.4538`, `ESM2_L16_p=0.77922`, `ProtGPT2_L18_auc=0.4795`, `ProtGPT2_L18_p=0.65235` | `G6=FAIL, G8=FAIL, G9=FAIL, Park=PASS` |
| `W11-A3` (`REJECTED_REDUCIBLE_OR_NULL`) | `ESM2_L16_r=0.2237`, `ProtGPT2_L18_r=-0.1746` | `G6=FAIL, G8=PASS, G9=FAIL, Park=PASS` |
| `W11-B1` (`REJECTED_REDUCIBLE_OR_NULL`) | `Qwen3_auc=0.6791`, `Granite_auc=0.5405`, `Mamba_auc=0.8245`, `Mamba_p=0.000999`, `Mamba_G9_pass=False` | `G6=PASS, G8=FAIL, G9=FAIL, Park=FAIL` |
| `W11-B2` (`REJECTED_REDUCIBLE_OR_NULL`) | `Qwen3_z=-2.621`, `Granite_z=0.088`, `Mamba_z=-2.882` | `G6=PASS, G8=PASS, G9=FAIL, Park=PASS` |
| `W11-C1` (`REJECTED_REDUCIBLE_OR_NULL`) | `Qwen3_auc=0.6635`, `Granite_auc=0.4409`, `Mamba_auc=0.5797`, `Mamba_p=0.010989`, `Mamba_G9_pass=False` | `G6=PASS, G8=FAIL, G9=FAIL, Park=FAIL` |
| `W11-C2` (`REJECTED_REDUCIBLE_OR_NULL`) | `All3_QGM_auc=0.7497`, `All3_G6_r2=0.1584`, `All3_G8_z=11.545`, `QG_noM_G8_z=6.089`, `GM_noQ_G8_z=5.849`, `Granite_auc=0.9403`, `Granite_G6_r2=0.0`, `Granite_G8_z=2.052`, `Granite_G9_pass=True`, `Mamba_auc=0.7038`, `Mamba_I_auc=0.741`, `Mamba_G8_z=-0.889`, `Mamba_G9_p=0.12887`, `Qwen3_auc=0.4767`, `Qwen3_G6_r2=0.0`, `Qwen3_G8_z=4.655` | `G6=FAIL, G8=PASS, G9=PASS, Park=PASS` |

---

## 3. Pilot A — `8D` & `12D` Biological Epistasis Hypercubes (`ESM-2` Bidirectional vs. `ProtGPT2` Causal)

![Wave 11 Pilot A Biological Epistasis Hypercubes](artifacts/wave11_hyperdim_8d_12d/figures/fig_wave11_pilotA_epistasis_hypercubes.svg)

- **Datasets:** Wu et al. (2016) `GB1` complete 4-site landscape (`150` allele-disjoint `2^4 = 16`-corner tesseracts -> `600` embedded `2^3` cubes under thermodynamic log-fitness `log(fitness + 1e-3)`; strictly disjoint `11` Train / `4` Val / `4` OPTIMA mutant alleles per site) + `OPTIMA-External` cross-protein holdout (`80` complete measured `2^3` cubes across `HIS7_YEAST_Pokusaeva_2019` with WT aligned to `1.0` and `GFP_AEQVI_Sarkisyan_2016`).
- **Strictly Causal `LEACE` Residuals (`Discovery-Train` GB1):** `ESM-2` max cov `2.56e-15`, `ProtGPT2` max cov `1.86e-14`; `ESM-2` internal split-half reliability on unseen-allele `OPTIMA` `||delta_ABC||`: `r = +0.9463` (`p = 1.05e-59`); unsupervised 8D Bianchi face-twist `r` on GB1 `OPTIMA`: `ESM-2 = +0.2093` (`p = 2.18e-02`) vs causal `ProtGPT2 = +0.0166` (`p = 8.57e-01`).

| Substrate | GB1 `OPTIMA-Allele` `|y_ABC|` `r` (`p`) | Gate `#9` `R^2_lower` / Lift (`p`) | External `HIS7+GFP` `r` (`p`) | Local `(39,40,41)` vs Long-Range `beta x 54` `r` | Sign-Epistasis Rescue AUC (Local / Long) | `12D` 4th-Order `|y_ABCD|` `r` (G9 `p`) |
|---|---:|---:|---:|---:|---:|---:|
| `ESM-2 L16` (Bidirectional) | `+0.0591` (`5.22e-01`) | `0.0000` / `+0.0042` (`9.99e-04`) | `-0.0515` (`6.50e-01`) | `+0.0783` / `+0.0576` | `0.714` / `0.388` | `+0.2237` (`3.12e-01`) |
| `ProtGPT2 L18` (Causal) | `-0.0841` (`3.61e-01`) | `0.0000` / `+0.0220` (`8.99e-03`) | `-0.0988` (`3.83e-01`) | `-0.0723` / `-0.0270` | `0.398` / `0.533` | `-0.1746` (`8.98e-01`) |
| `ESM-2 x ProtGPT2` CCA | `-0.1460` (`1.11e-01`) | `0.0000` / `-0.0061` (`8.85e-01`) | `+0.0507` (`6.55e-01`) | `-0.0158` / `-0.1935` | `0.652` / `0.649` | `-0.1014` (`2.30e-02`) |

---

## 4. Pilot B — `8D` Non-Associative Hierarchical Trees & Unconditional Quaternionic-Hopf `SU(2)` Holonomy (`Attention` vs. `Pure Mamba SSM`)

![Wave 11 Pilot B Non-Associative Tree Associator and Hopf SU(2) Tiers](artifacts/wave11_hyperdim_8d_12d/figures/fig_wave11_pilotB_octonionic_associator_tiers.svg)

- **Corpus:** `N = 480` minimal quartets (`1,920` forward passes across `6` lexically disjoint domains; `160` unseen `OPTIMA` quartets in `thermodynamic_chains` & `relational_logic`; `100.0%` exact `Q1==Q2==Q3` BPE token-count parity across `Qwen3`, `Granite`, and `Mamba`) + `144`-item (`12 x 12`) unconditional Hopf loop sweep (`0` Top-K norm cutoff).
- **Cross-Substrate CCA Correlations (`Discovery-Train`):** 3-species `Qwen3 x Granite x Mamba` mean pairwise `r = [0.9926, 0.9909, 0.9881, 0.9659]`; 2-species Attention `Qwen3 x Granite` `r = [0.9948, 0.9928, 0.9921, 0.9762]`.

| Substrate | Blind `OPTIMA` `Q1 vs Q2` AUROC (`p`) | Bilinear Associator Cos / Norm-Pres CV | `Parkinson's Q4` Erased AUROC (Raw / `cos(Q1-Q2, Q4)`) | Gate `#8` `kappa_irred` / `z_shuf` | Gate `#9` `R^2_lower` / Lift (`p`) | Gate `#7` Hopf `12x12` `z` (`p`) |
|---|---:|---:|---:|---:|---:|---:|
| `Tier 1: Qwen3 x Granite x Mamba` | `0.9973` (`9.99e-04`) | `-0.0034` / `0.3915` | `0.9916` (`raw=0.993`, `cos=+0.689`) | `0.371` / `-1.12` | `0.0000` / `+0.2280` (`9.99e-04`) | `-0.92` (`8.24e-01`) |
| `Tier 2: Qwen3 x Granite (Attn)` | `0.7585` (`9.99e-04`) | `+0.1134` / `0.3451` | `0.7423` (`raw=0.741`, `cos=+0.665`) | `0.347` / `-0.71` | `0.0000` / `-0.1811` (`1.00e+00`) | `-2.15` (`9.90e-01`) |
| `Qwen3-4B-Base L18` (GQA) | `0.6791` (`9.99e-04`) | `+0.0263` / `0.4017` | `0.6011` (`raw=0.645`, `cos=+0.745`) | `0.273` / `-0.78` | `0.0000` / `-0.1364` (`1.00e+00`) | `-2.62` (`1.00e+00`) |
| `Granite-3.1-2b-base L20` (MHA) | `0.5405` (`1.04e-01`) | `+0.1279` / `0.3261` | `0.4844` (`raw=0.565`, `cos=+0.069`) | `0.434` / `-0.64` | `0.0000` / `-0.0488` (`8.84e-01`) | `+0.09` (`4.37e-01`) |
| `Mamba-2.8b-hf L32` (Pure SSM) | `0.8245` (`9.99e-04`) | `+0.2815` / `0.3152` | `0.7916` (`raw=0.827`, `cos=+0.939`) | `0.393` / `-0.58` | `0.0000` / `-0.1692` (`1.00e+00`) | `-2.88` (`1.00e+00`) |

---

## 5. Pilot C — `12D` Chiral Wilson 3-Cycles & Broken-Detailed-Balance Universal Laws Across `6` Disjoint Sciences

![Wave 11 Pilot C 12D Chiral Wilson 3-Cycles and Unseen-Science OPTIMA](artifacts/wave11_hyperdim_8d_12d/figures/fig_wave11_pilotC_12d_wilson_3cycles_xenocards.svg)

- **Corpus:** `N = 360` length- and state-multiset-matched triads (`1080` 6-step trajectories across `6` disjoint sciences using strictly neutral transition verbs so `T_fwd`, `T_rev`, and `T_eq` share identical state multisets; `360` trajectories strictly held out in `2` unseen `OPTIMA` sciences `catalytic_reaction_networks` & `algebraic_proof_loops`) + `60` `Parkinson's` rhetoric/register control trajectories.
- **Within-Trajectory Centering & Study 4 / `8D` Sub-Block Erasure (`Gate #9`):** Because `T_fwd`, `T_rev`, and `T_eq` each visit `{S1, S2, S3}` exactly twice, within-trajectory centering `Z - mean_t(Z)` is 100% zero-leakage and removes static science/entity drift prior to `S^{11}` normalization. Every closing-state `12D` coordinate (`Step 6`), trajectory mean `12D` state, scalar step norm/surprisal/word-count, all `3` `4D` intra-room bivector norms, and all `3` `8D` (`2 x 4D`) pairwise bridge & wedge norms are erased strictly on `Discovery-Train`.
- **Leave-One-Substrate-Out Constructive Interference in Shared `3`-Species `Fl(4,8,12)` Space:** Removing Mamba (`Q+G no Mamba`) drops `Gate #8 z_shuf` from **`+11.54`** down to `+6.09`; `Granite + Mamba` (`G+M no Qwen3`) reaches `I_norm AUROC = 0.7793` and `Gate #8 z = +5.85`.

| Substrate | Unseen-Science `OPTIMA` BDB Raw `|I_cycle|` (G9 `lo -> cmb`) | Unseen-Science `OPTIMA` Chiral `I_norm` / `I_cycle` (`OppSign%`) | Gate `#9` Chiral `R^2_lo` / `lo -> hi -> cmb` (`p`) | Gate `#8` `kappa_irred` / `z_chir` | `Parkinson's` C2 Reg Neutrality / Raw `|I|` Dry-Cyc vs Alarm-Eq |
|---|---:|---:|---:|---:|---:|
| `Tier 1: Qwen3 x Granite x Mamba` | `0.7482` (`1.000 -> 1.000`) | `0.7497` / `0.7640` (`83.3%`) | `0.0000` / `0.582 -> 0.733 -> 0.686` (`9.99e-04`) | `0.335` / `+11.54` | `50.0%` / `80.0%` |
| `Tier 2: Qwen3 x Granite (Attn)` | `0.5374` (`1.000 -> 1.000`) | `0.5864` / `0.5769` (`25.0%`) | `0.0000` / `0.895 -> 0.544 -> 0.896` (`3.70e-02`) | `0.335` / `+12.25` | `30.0%` / `66.7%` |
| `Qwen3-4B-Base L18` (GQA in 3-Sp) | `0.5156` (`1.000 -> 1.000`) | `0.4767` / `0.4908` (`46.7%`) | `0.0000` / `0.506 -> 0.528 -> 0.576` (`1.60e-02`) | `0.355` / `+4.66` | `43.3%` / `60.0%` |
| `Granite-3.1-2b-base L20` (MHA in 3-Sp) | `0.5999` (`1.000 -> 1.000`) | `0.9403` / `0.9317` (`68.3%`) | `0.0000` / `0.661 -> 0.806 -> 0.779` (`9.99e-04`) | `0.376` / `+2.05` | `46.7%` / `46.7%` |
| `Mamba-2.8b-hf L32` (Pure SSM in 3-Sp) | `0.4687` (`1.000 -> 1.000`) | `0.7038` / `0.7410` (`39.2%`) | `0.0000` / `0.688 -> 0.501 -> 0.701` (`1.29e-01`) | `0.384` / `-0.89` | `50.0%` / `66.7%` |

---

## 6. 5-Layer Xeno-Card Catalog (Promoted Discoveries & Flagship Diagnostic Post-Mortem Cards)

### `XC-W11-A1` — 8D Protein Triadic Epistasis & Bianchi Face-Twist (`8D` · **`REJECTED_REDUCIBLE_OR_NULL`** · `DIAGNOSTIC_FALSIFICATION_POSTMORTEM`)

- **Promotion Gate Audit:** `promoted=False` | Blocking gate(s): Gate #6 nonlinear nuisance R^2=0.1429 >= 0.02; Gate #8 irreducibility kappa=0.315, z=+1.49; BH-FDR q=1.00e+00 >= 0.01.
- **Layer 1 (Algebraic Species):** Cartan eigenfrequencies `lambda = [9.16632, 3.016207, 0.0, 0.0]`, wedge ladder `||omega^m/m!|| = [9.75588, 30.003278, 0.0, 0.0]`, mean `|Pf| = 0.000000`, mean `|chi_Hodge| = 0.0000`, `Gate #8 kappa_irred = 0.3149`.
- **Layer 2 (Cross-Domain Isomorphism):** Normalized domain entropy **`H = 0.7862`**; resonant twins: _GB1 beta-sheet long-range rescue (V39, D40, V54) <-> HIS7 / GFP non-additive 3-site fold rescue_.
- **Layer 3 (Minimal Tuning-Fork / Contrastive Table):** `{"cube_label": "GB1(V39Y:G41L:V54Y)", "y_abc": -6.6802, "norm_dabc": 2.2316, "norm_bianchi": 4.2542, "chi_8d": 0.0, "rows": [{"bits": "000", "geno": "c000", "fitness": 0.001, "dist_8d": 0.0, "role": "WT"}, {"bits": "001", "geno": "c001", "fitness": -3.5225, "dist_8d": 3.817, "role": "+C"}, {"bits": "010", "geno": "c010", "fitness": -4.531, "dist_8d": 4.4204, "role": "+B"}, {"bi...` (complete table in [xenocards_8d_12d.json](artifacts/wave11_hyperdim_8d_12d/xenocards_8d_12d.json)).
- **Layer 4 (Lossless 2D Tomographic Visual — `0` UMAP/t-SNE):** [fig_wave11_pilotA_epistasis_hypercubes.svg](artifacts/wave11_hyperdim_8d_12d/figures/fig_wave11_pilotA_epistasis_hypercubes.svg) (Panel (a) Gate #9 Lift, Panel (b) Contact-Range Curve, Panel (c) 8D Cartan & Rescue Cube).
- **Layer 5 (`<= 12`-Weight White-Box Symbolic Law + Blind `OPTIMA` Score):**
  - Formula (`8` weights): `s(x) = +1.4262 -0.1018*delta_ABC_m1 +0.0390*bianchi_AB_C +0.0057*bianchi_sum +0.0249*bianchi_BC_A -0.0428*bianchi_AC_B -0.0106*wedge2_8d_norm +0.0477*norm_delta_ABC +0.0100*delta_ABC_m3`
  - Blind `OPTIMA` `pearson_r` = **`0.0591`** (95% CI `[-0.0881, 0.2496]`, `p = 5.22e-01`, `Val = 0.1871`).

### `XC-W11-B1` — 8D Semantic Non-Associative Tree Associator [x,y,z]_B (`8D` · **`REJECTED_REDUCIBLE_OR_NULL`** · `DIAGNOSTIC_FALSIFICATION_POSTMORTEM`)

- **Promotion Gate Audit:** `promoted=False` | Blocking gate(s): Gate #8 irreducibility kappa=0.347, z=-0.71; Gate #9 lower-order sufficiency R^2_lo=0.0000, lift=-0.1811, p=1.00e+00; Parkinson's neutrality fail (Q4 Assoc AUROC=0.742 (raw=0.741, cos=+0.665)); BH-FDR q=1.00e+00 >= 0.01.
- **Layer 1 (Algebraic Species):** Cartan eigenfrequencies `lambda = [1.167563, 0.0, 0.0, 0.0]`, wedge ladder `||omega^m/m!|| = [1.167563, 0.0, 0.0, 0.0]`, mean `|Pf| = 0.000000`, mean `|chi_Hodge| = 0.0000`, `Gate #8 kappa_irred = 0.3474`.
- **Layer 2 (Cross-Domain Isomorphism):** Normalized domain entropy **`H = 1.0000`**; resonant twins: _Thermodynamic irreversible process chains <-> Relational non-associative logical entailment <-> Lie bracket trees_.
- **Layer 3 (Minimal Tuning-Fork / Contrastive Table):** `[{"domain": "thermodynamic_chains", "Q1_left": "Thermodynamic process chain: ( ( plasma throttles coolant ) heats expander ) . Final entropy state:", "Q2_right": "Thermodynamic process chain: ( plasma throttles ( coolant heats expander ) ) . Final entropy state:", "Q3_swap_4D": "Thermodynamic process chain: ( ( coolant throttles plasma ) heats expander ) . Final entropy state:"...` (complete table in [xenocards_8d_12d.json](artifacts/wave11_hyperdim_8d_12d/xenocards_8d_12d.json)).
- **Layer 4 (Lossless 2D Tomographic Visual — `0` UMAP/t-SNE):** [fig_wave11_pilotB_octonionic_associator_tiers.svg](artifacts/wave11_hyperdim_8d_12d/figures/fig_wave11_pilotB_octonionic_associator_tiers.svg) (Panel (a) Attention vs Mamba Associator, Panel (b) 12x12 Hopf Curvature Map, Panel (c) Gate #8/#9 Scorecard).
- **Layer 5 (`<= 12`-Weight White-Box Symbolic Law + Blind `OPTIMA` Score):**
  - Formula (`1` weights): `s(x) = -0.5439 -8.9494*tree_8d_m1`
  - Blind `OPTIMA` `auroc` = **`0.7585`** (95% CI `[0.7024, 0.8074]`, `p = 9.99e-04`, `Val = 0.9906`).

### `XC-W11-C2` — 12D Chiral Wilson 3-Cycle Orientation (T_fwd vs T_rev) (`12D` · **`REJECTED_REDUCIBLE_OR_NULL`** · `DIAGNOSTIC_NEAR_PROMOTION_GATE6_HOLD`)

- **Promotion Gate Audit:** `promoted=False` | Blocking gate(s): Gate #6 nonlinear nuisance R^2=0.1584 >= 0.02.
- **Layer 1 (Algebraic Species):** Cartan eigenfrequencies `lambda = [0.508858, 0.186784, 0.054933, 0.0, 0.0, 0.0]`, wedge ladder `||omega^m/m!|| = [0.548542, 0.100226, 0.004765, 0.0, 0.0, 0.0]`, mean `|Pf| = 0.000000`, mean `|chi_Hodge| = 0.0000`, `Gate #8 kappa_irred = 0.3348`.
- **Layer 2 (Cross-Domain Isomorphism):** Normalized domain entropy **`H = 0.8738`**; resonant twins: _3-Bus power-grid SSR <-> Distributed lock deadlocks <-> Catalytic turnover <-> Deductive proof loops <-> Microbial RPS ecology (exact S_3 parity conjugate)_.
- **Layer 3 (Minimal Tuning-Fork / Contrastive Table):** `{"T_fwd": "S_a -> S_b -> S_c -> S_a -> S_b -> S_c (strictly neutral verbs, 2x each state, identical unigrams)", "T_rev": "S_a -> S_c -> S_b -> S_a -> S_c -> S_b (strictly neutral verbs, 2x each state, opposite Wilson sign)", "T_eq": "S_a -> S_b -> S_c -> S_c -> S_b -> S_a (strictly neutral verbs, 2x each state, vanishing net circulation)", "optima_120_triads_opposite_sign": "10...` (complete table in [xenocards_8d_12d.json](artifacts/wave11_hyperdim_8d_12d/xenocards_8d_12d.json)).
- **Layer 4 (Lossless 2D Tomographic Visual — `0` UMAP/t-SNE):** [fig_wave11_pilotC_12d_wilson_3cycles_xenocards.svg](artifacts/wave11_hyperdim_8d_12d/figures/fig_wave11_pilotC_12d_wilson_3cycles_xenocards.svg) (Panel (a) 12D Wilson 3-Room Flux Triangles, Panel (b) 6-Plane Cartan Phase Carpet, Panel (c) Unseen-Science OPTIMA ROC).
- **Layer 5 (`<= 12`-Weight White-Box Symbolic Law + Blind `OPTIMA` Score):**
  - Formula (`1` weights): `s(x) = +0.0000 -0.0241*I_cycle_norm_signed`
  - Blind `OPTIMA` `auroc` = **`0.7497`** (95% CI `[0.6759, 0.8091]`, `p = 9.99e-04`, `Val = 0.6331`).

---

## 7. Honest Falsification, Reducible Traps & Null Spotlight

In accordance with Wave 11 falsification-first discipline, every candidate caught by `Gate #6`, `Gate #7`, `Gate #8`, `Gate #9`, or `Parkinson's` controls is highlighted with equal prominence:

- **`W11-A1` (8D Protein Triadic Epistasis & Bianchi Face-Twist):** `REJECTED_REDUCIBLE_OR_NULL` — caught by Gate #6 nonlinear nuisance leak (`R^2=0.143 >= 0.02`); Gate #8 irreducibility/brick-shuffle fail (`kappa=0.315`, `z=+1.49`); BH-FDR `q=1.00e+00 >= 0.01`.
- **`W11-A2` (8D Sign-Epistasis Rescue Flip (Long-Range beta-Sheet)):** `REJECTED_REDUCIBLE_OR_NULL` — caught by Gate #6 nonlinear nuisance leak (`R^2=0.143 >= 0.02`); Gate #8 irreducibility/brick-shuffle fail (`kappa=0.315`, `z=+1.49`); Gate #9 lower-order 1D-4D sufficiency (`R^2_lo=0.000`, `lift=+0.0198`, `p=1.15e-01`); BH-FDR `q=1.00e+00 >= 0.01`.
- **`W11-A3` (12D 4th-Order Tesseract Epistasis (delta_ABCD)):** `REJECTED_REDUCIBLE_OR_NULL` — caught by Gate #6 nonlinear nuisance leak (`R^2=0.143 >= 0.02`); Gate #9 lower-order 1D-4D sufficiency (`R^2_lo=0.013`, `lift=+0.0035`, `p=3.12e-01`); BH-FDR `q=1.00e+00 >= 0.01`.
- **`W11-B1` (8D Semantic Non-Associative Tree Associator [x,y,z]_B):** `REJECTED_REDUCIBLE_OR_NULL` — caught by Gate #8 irreducibility/brick-shuffle fail (`kappa=0.347`, `z=-0.71`); Gate #9 lower-order 1D-4D sufficiency (`R^2_lo=0.000`, `lift=-0.1811`, `p=1.00e+00`); Parkinson's neutrality fail (Q4 Assoc AUROC=0.742 (raw=0.741, cos=+0.665)); BH-FDR `q=1.00e+00 >= 0.01`.
- **`W11-B2` (8D Unconditional Quaternionic-Hopf SU(2) Loop Holonomy):** `REJECTED_REDUCIBLE_OR_NULL` — caught by Gate #7 non-abelian Hopf loop holonomy null (`z=-2.15`, `p=9.90e-01`, sub-random commuting `U(1) x U(1)` factorization); BH-FDR `q=1.00e+00 >= 0.01`.
- **`W11-C1` (12D Broken Detailed Balance ({T_fwd, T_rev} vs T_eq)):** `REJECTED_REDUCIBLE_OR_NULL` — caught by Gate #8 irreducibility/brick-shuffle fail (`kappa=0.335`, `z=-1.69`); Gate #9 lower-order 1D-4D sufficiency (`R^2_lo=0.000`, `lift=+0.0000`, `p=1.00e+00`); Parkinson's neutrality fail (Reg Neutrality=36.7% | Dry-Cyc vs Alarm-Eq=40.0%); BH-FDR `q=1.00e+00 >= 0.01`.
- **`W11-C2` (12D Chiral Wilson 3-Cycle Orientation (T_fwd vs T_rev)):** `REJECTED_REDUCIBLE_OR_NULL` — caught by Gate #6 nonlinear nuisance leak (`R^2=0.158 >= 0.02`).

---

## 8. Final Verification Checklist & Cryptographic Provenance

- **Zero-PyTorch / Zero-HF Offline Reproduction:** Verified via `sys.modules` assertion (`'torch' not in sys.modules and 'transformers' not in sys.modules`); elapsed **`22.38 s`** (`< 25 s`), peak RSS **`0.588 GB`** (`<= 2.5 GB`).
- **Stage A Vault Footprint (`artifacts/wave11_hyperdim_8d_12d/vaults/`):** **`14.42 MB`** (`<= 40.0 MB`).
- **Manifest `#20`:** [archive_wave11_hyperdim.sha256](artifacts/wave11_hyperdim_8d_12d/archive_wave11_hyperdim.sha256) locking all tracked Wave 11 JSON ledgers, Xeno-Cards, publication SVGs, and this report.
- **Markdown Hygiene (`Gate 2`):** Verified `0` local-URI links in `RESULTS_WAVE11_HYPERDIM_8D_12D.md` (repo-relative links only).
- **Colab GPU Hygiene:** Stage A remote GPU session `wave11_gpu` disconnected and terminated immediately after vault download; zero multi-GB Hugging Face shards stored on local host SSD.
