# Wave 4 (`v4.0`) Unified Structural Discovery Report: Exterior Bivector Reasoning, 42-Layer `CellGemma` Phase Diagram & 3-Way Dark Proteome, and 3-Species Multiset Periodic Table Expansion

> **Reproducibility & Archive Lock:** Executed end-to-end on a single 24 GiB Apple Silicon M4 Pro laptop across frozen `Qwen/Qwen3-4B-Instruct-2507` (L20), `ibm-granite/granite-3.1-2b-instruct` (L22), and `google/cellgemma-e4b` (L0–L41 / L23). Every offline result below reproduces bitwise deterministically (`seed = 42`) in **`19.62 s` (`< 25 s`)**, **`2.48 GB` peak RSS (`<= 2.5 GB`)**, **zero PyTorch/transformers**, and **`16 / 16` SHA-256 archive manifests intact (`1,056` locked files)** via `.venv/bin/python scripts/run_wave4_offline_suite.py`.

---

## 0. New Reusable Geometric Primitives (`src/neural_mri/platonic_engine.py`)

Wave 4 adds two exact, zero-PyTorch algebraic primitives to the shared `PlatonicTransferEngine` library:

1. **`fit_multiset_symmetrized_cca(views_u, views_v, n_pca=64, ridge=5e-2, max_modes=16)`:** Generalizes symmetrized within-group CCA from $M = 2$ to arbitrary $M \ge 2$ model families via exact ridge-regularized MAXVAR SVD over canonically oriented pair differences, verified at literal **`0.00e+00`** bitwise invariance under arbitrary subsets of 3-way $u_i \leftrightarrow v_i$ swaps.
2. **`compute_spherical_levy_bivectors(paths, normalize_unit_sphere=True)`:** Computes gauge-invariant signed exterior bivectors $\Omega_{ij} = \frac{1}{2(T-1)} \sum_t (u_{t,i} u_{t+1,j} - u_{t,j} u_{t+1,i})$ across all $\binom{d}{2} = 28$ planes in $\Lambda^2(\mathbb{R}^8)$, verified at **`< 1e-15`** exact annihilation on 1D collinear curves and **`< 1e-15`** exact time-reversal antisymmetry ($\Omega(\gamma^{\mathrm{rev}}) = -\Omega(\gamma)$).

---

## 1. Campaign A — Exterior Bivector Geometry of Multi-Step Reasoning (`fig7_bivector_reasoning.svg`)

![Wave 4 Campaign A: Exterior Bivector Conservation and CoT Loop-Closure Transfer](artifacts/wave4_discovery/figures/fig7_bivector_reasoning.svg)

### Track A1: Spherical Lévy-Area Atlas on Multi-Turn CMV Discourse (`2,798` Trajectories, `21,805` Sentences)

After `22`-confound exact `LEACE` strictly on `Discovery-Train` (`Qwen3 max_cov = 2.89e-15`, `Granite max_cov = 7.33e-16`) and unlabeled symmetrized group CCA (`0.00e+00` swap error) into a shared 8D Platonic space, we evaluate all `28` signed Lévy-area bivector planes on held-out multi-turn trajectories ($T \ge 4$) against **two exact conditional 1,000-permutation nulls**:

| Measurement (Held-Out CMV $T \ge 4$ & All-418 Pairs) | Measured Value | Conditional Null / Baseline | Verdict |
|---|---:|---:|---|
| **`S^7` Spherical Lévy Area (`28` planes)** | Mean **`r_QG = 0.6676`** (top `0.7619`) | Sentence-order scramble **`z = +38.89`** (`28/28` $p < 0.001$) | **Strongly Conserved** |
| **`OP0` Fixed-Endpoint Lévy Area (`28` planes)** | Mean **`r_QG = 0.7248`** (top `0.8208`) | Increment scramble (**exact $q_0, q_T$ preserved**): **`z = +45.80`** (`28/28` $p < 0.001$) | **True Non-Abelian Path Ordering** |
| **Persuasion Dissociation (Uncond `S^7` 28D)** | `48.33%` All-418 | `50.00%` chance | Clean Dissociation |
| **OP-Conditioned Trilinear Torque (32D)** | `53.11%` All-418 | `59.57%` Closing 10-wt baseline | — |
| **Closing 10-wt + Trilinear Torque Combined** | `58.37%` All-418 (**`-1.20 pp`** vs. Closing) | McNemar **`p = 0.6305`** | **`CLEAN_NULL_CLOSING_STATE_SUFFICIENCY`** |

- **Scientific Interpretation:** Multi-turn arguments trace strongly conserved, non-abelian 2D orbital paths across completely distinct model families (`+38.89` to `+45.80` sigma above fixed-endpoint scrambles; Top-4 orbital debate cards saved in `artifacts/wave4_discovery/bivector_plane_cards.json`). Yet once the closing belief state is known (`59.57%`), adding OP-conditioned trilinear loop torque yields `-1.20 pp` (`p = 0.6305`) — a crisp **clean null** showing that bivectors track conserved rhetorical structure while Delta awards track closing integration.

### Track A2: Multi-Step Deductive & Agentic CoT Bivector Probe (`240` Main Traces + `60` Parkinson's Pairs)

Across `80` multi-step reasoning problems spanning `10` disjoint domains (`40` Train / `10` Val / `30` unseen OPTIMA; `3` word-count-matched modes per problem: `productive_pivot`, `circular_trap`, `unclosed_drift`; `8` steps each with neutral `"Step 1:".."Step 8:"` prefixes) plus `60` **`Parkinson's` verbose-polite-bulleted vs. terse circular control pairs**, we apply **zero-shot Study 4 CMV Peel-0 `LEACE`** (zero CoT labels, zero Parkinson's exposure) + CoT `Discovery-Train` `LEACE` and fit a **`7`-weight strictly scale-invariant Bivector + Loop-Closure Law**:

- **Unseen OPTIMA `S^7` Bivector Conservation:** Mean **`r_QG = 0.5133`** (top plane `0.8084`, **`z = +14.70`**, $p = 9.99 \times 10^{-4}$ vs. 1,000 step-order scrambles).
- **Unseen OPTIMA Generalization & Zero-Shot Transfer:** **`93.33%`** Consensus paired win-rate (`56/60`), **`90.00%`** 3-way winner accuracy (`27/30`), zero-shot **`Q -> G = 73.33%`**, zero-shot **`G -> Q = 93.33%`**, with **`6/7`** independent Qwen/Granite weight sign agreement (`cos = 0.5917`).
- **CoT `Parkinson's` Specificity Control (Verbose Polite Bulleted vs. Terse Circular):** **`48.33%`** (`|dev| = 0.0167`, **PASS** strictly within `50% +/- 8%`)!

---

## 2. Campaign B — Complete 42-Layer `CellGemma` Phase Diagram, Top-K Clifford Null & 3-Way Dark-Proteome Encyclopedia (`fig8_cellgemma_42layer_and_dark_genes.svg`)

![Wave 4 Campaign B: 42-Layer CellGemma Circuits and 3-Way Dark Proteome](artifacts/wave4_discovery/figures/fig8_cellgemma_42layer_and_dark_genes.svg)

### Track B1: Zero-Download 42-Layer Weight/PLE Phase Diagram & The Top-K Origin-Void Trap

Reading all `42` layers of `google/cellgemma-e4b` directly from local safetensors via a bit-exact zero-PyTorch BF16 extractor (`0.0` max diff vs. float32 reference; resolving Gemma-4's exact `18`-layer KV-sharing architecture `L24..L41` sharing K/V from `L22`/`L23`):

1. **PLE Relational Crystallization (`42 x 42` LEACE-cleaned `RSA_42`, `max_cov = 7.88e-16`):** Adjacent-layer relational similarity stays near-orthogonal through the coordinate layers (`L21 -> L22 = 0.0037`, `L22 -> L23 = 0.0055`), then undergoes a **`56.48x` crystallization jump** across the exact **`L23 -> L24` KV-sharing boundary (`0.2068`)**, with `L0 Z_sig` re-alignment peaking strictly at **`L35` (`0.1638`)** — coinciding with Wave 3's `DEG16` Forecast peak!
2. **42-Layer MHA `W_VO` vs. Wave 1 `128 x 128` `Block-Ising` Mantel Curve (`5,000` perms):** The #1 positive peak across all `42` layers sits at **`L22`** (**`r = +0.1206`**, `z = +3.16`, $p = 2.0 \times 10^{-4}$), before flipping strongly negative upon crossing `L23 -> L24` into the KV-shared forecast half (**`L40 r = -0.3053`**, `z = -6.92`, $p = 2.0 \times 10^{-4}$). `L23` exhibits the full-attention `W_VO` stable-rank jump (`21.01` vs. `6.75` at `L22`).
3. **Methodological Falsification — The Top-K Origin-Void Trap (`4D` Clifford Torus Audit):**

| 4D GrassmannianBSF Block Suite | Active Gate $k/G$ | Naive 4D Gaussian Null Void / $S_{\mathrm{ring}}$ | Top-K $\chi^2_4$-Tail Null Void / $S_{\mathrm{ring}}$ | Naive FDR $< 0.05$ | **Top-K Cond. FDR $< 0.05$** |
|---|---:|---:|---:|---:|---:|
| **`Qwen3-4B` `telescope_4b` (`16` blocks)** | `6 / 512` (`1.17%`) | `0.5646` / `0.4906` | **`0.9525` / `0.6545`** | `2 / 16` (`b_426`, `b_59`) | **`0 / 16`** ($\max z = -29.46$) |
| **`CellGemma-E4B` Gene Atlas (`128` blocks)** | `4 / 128` (`3.12%`) | `0.5644` / `0.4939` | **`0.9419` / `0.6551`** | `120/128` (`93.8%`) | **`0/128`** ($\max z = +0.17$) |

Top-K norm selection mechanically hollows out the 4D origin (`0.564 -> 0.942-0.953`) and concentrates planar radial CVs onto an $S^3$ shell (`0.494 -> 0.655`), making `122 / 144` ordinary 4D clouds falsely look toroidal under an unconditional Gaussian null; conditioning on the exact Top-K $\chi^2_4$ tail eliminates **`100%` (`0 / 144` survive)**!

### Track B2: Non-Circular 3-Way Human Dark-Proteome Encyclopedia (`120` Strictly De-Texted MPS Prompts)

Across `120` strictly de-texted live `CellGemma-E4B` prompts (`cell_name == ""`, `cell_description == ""`, `4` scRNA-calibrated contexts x `28` pathway perturbations + `2` vehicles; `7.65 MB` `.npz`, flat `9.39 GB` MPS), we score **`dark_broad` (`675` genes)** and **`C*orf*`-only (`218` genes)** independently in View 1 (`L0 Z_sig`), View 2 (`Deep PLE L30..L41`), and View 3 (`Live 112-Condition Shifts`, all LEACE `max_cov <= 1.88e-15`):

- **`dark_broad` (`675` genes):** **`22/675` (`3.26%`)** 3-way unanimous vs. `0.74%` 5,000-perm norm-strata null -> **`4.38x` enrichment, `z = +7.74`, `p = 2.0e-04`** (pairwise V1<->V2 `1.91x`, V1<->V3 `1.54x`, V2<->V3 `1.28x`).
- **`C*orf*`-only (`218` genes):** **`9/218` (`4.13%`)** 3-way unanimous vs. `1.15%` norm-strata null -> **`3.59x` enrichment, `z = +4.31`, `p = 6.0e-04`**.
- **Biological `Parkinson's` Controls:** Permuted reference-pathway labels collapse 3-way rate to `1.04%` (matched non-curated shuffled V3: `1.48%`).
- **Blind Literature Recovery + Wet-Lab Catalog:** Blindly recovers verified human functions (`TMEM14C`/`TMEM223` -> `OXPHOS`, `TMEM140` -> `Interferon_ISG`, `FAM72A` -> `Cell_Cycle_Mitosis`) alongside `9` uncharacterized `C*orf*` nominations (`C10ORF90`, `C19ORF53`, `C19ORF85`, `C17ORF58`, `C9ORF78`, `C5ORF60`, `C4ORF33`, `C19ORF33`, `C6ORF226`). Full catalog and assays: [`DARK_PROTEOME_ENCYCLOPEDIA.md`](DARK_PROTEOME_ENCYCLOPEDIA.md).

---

## 3. Campaign C — 3-Species Multiset Periodic Table Expansion (`Elements 09–12`) & Sequential Hysteresis Audit (`fig9_multiset_elements_09_12.svg`)

![Wave 4 Campaign C: 3-Species Multiset Elements 09-12 and Overdamped Recency Trap](artifacts/wave4_discovery/figures/fig9_multiset_elements_09_12.svg)

### Track C1 & C2: Expanded Authentic `wild_corpus_v2` (`N = 520`, `46.35%` Post-Cutoff) & 3-Species Multiset Factorization

Expanding strictly from verified official public APIs (`130` incidents/industry across Software SRE, openFDA Medical Devices, UK GOV.UK AAIB/RAIB/MAIB, and U.S. NRC; **`N = 520`**, **`241` strictly post-cutoff `>= 2025-08-01` = `46.35%`**, `9` public sub-datasets, `100%` `https://` URLs, zero mutation of Manifest #14's `wild_postmortem_atlas/`) and harvesting all three cached species (`Qwen3-4B L20`, `Granite-3.1-2B L22`, `Gemma4/CellGemma-E4B L23`, `38.02 MB` total float16 `.npz`):

- **Two-Stage Sub-Source Erasure:** Stage 1 Pre-Cutoff `LEACE` (`max_cov <= 6.77e-15`) + Stage 2 unlabeled per-sub-dataset zero-centering inside Pre and Post separately drives **`post_subsource_r2 <= 7.7e-32 << 1e-10`** on every candidate axis across all three species, completely closing Wave 3's `wild_v1` `R^2 = 0.25–0.36` sub-source leak.
- **Locked `5D P_{A1..A8}^perp` 3-Species Multiset CCA + Varimax (Fit Strictly Pre-Cutoff, `0.00e+00` 3-Way Swap Invariance; Zero-Shot Evaluated on `N = 241` Post-Cutoff, Masking `cos = 0.8943`):**

| Element Axis (`5D P_perp`) | Status | Post-Cutoff `Q <-> Gr` ($p$) | Post-Cutoff `Q <-> Ge` ($p$) | Post-Cutoff `Gr <-> Ge` ($p$) | 4-Ind. Entropy $H$ | Max Sub-Source $R^2$ |
|---|---|---:|---:|---:|---:|---:|
| **`E09`** | **2-Species General-LLM Axis** *(CellGemma Null)* | **`0.8297`** (`2.0e-4`) | `0.0529` (`0.214`) | `0.0516` (`0.210`) | **`0.9486`** (`4/4`) | `4.4e-32` |
| **`E10`** | **PROMOTED — 3-Species Continuous Element** | **`0.6598`** (`2.0e-4`) | **`0.4016`** (`2.0e-4`) | **`0.2707`** (`2.0e-4`) | **`0.7832`** (`4/4`) | `1.5e-32` |
| **`E11`** | **PROMOTED — 3-Species Continuous Element** | **`0.6367`** (`2.0e-4`) | **`0.1851`** (`3.4e-3`) | **`0.1958`** (`2.0e-3`) | **`0.8542`** (`4/4`) | `7.6e-32` |
| **`E12`** | **2-Species General-LLM Axis** *(CellGemma Null)* | **`0.6430`** (`2.0e-4`) | `-0.0214` (`0.632`) | `0.0705` (`0.141`) | **`0.9181`** (`4/4`) | `7.7e-32` |

- **Two Sharp Scientific Controls in Campaign C:**
  1. **Biological Fine-Tuning Boundary:** On short abstract 4-sentence Study 5 vignettes, transcriptomics-specialized `CellGemma-E4B` attenuates (`Study 5` 3-species OPTIMA Top-1 `49.22%` / Top-3 `74.22%`; `Q <-> Ge = 0.044`), whereas on rich industrial postmortems it recovers `80.9%` industry structure and **`2/4`** Meadows-orthogonal post-cutoff elements (`E10`, `E11`, $p \le 3.4 \times 10^{-3}$) while leaving `E09` and `E12` as generalist-LLM (`Qwen3 <-> Granite`) axes (`r = 0.830 / 0.643`, `H = 0.95 / 0.92`).
  2. **Why `5D P_perp` + `H >= 0.75` Is Essential (`Ambient` Control):** Unconstrained 3-species `Ambient Non-Meadows` CCA (`A09–A12`) achieves higher raw post-cutoff correlation (`mean r = 0.7451`, `Q <-> Ge` up to `0.824`, masking `cos = 0.9310`), yet **`0 / 4` pass promotion** because Varimax concentrates poles onto single-industry sub-domain splits (`H = 0.30–0.46 < 0.75`, e.g., NRC nuclear reactors vs. medical-isotope gauges).

### Track C2B: Overdamped Recency-Overwrite vs. Genuine Path-Dependent Hysteresis (`240` RK4 ODEs)

Evaluating all `1,200` ordered action pairs ($u \to v$ vs. $v \to u$, `25+25` RK4 substeps, `seed = 42`) per domain against single-action recency advantage $\Delta \mathcal{L}(v) - \Delta \mathcal{L}(u)$:

| Dynamical Domain (`80` Episodes, `1,200` Action Pairs) | Pearson $r$ vs. Recency | Recency Overwrite $R^2$ | **Genuine Path Hysteresis ($1 - R^2$)** | Regime Classification |
|---|---:|---:|---:|---|
| **`bio_ode`** *(Overdamped CAR-T Receptor-Trafficking)* | `-0.9702` | **`94.13%`** | `5.87%` | **`OVERDAMPED_RECENCY_OVERWRITE`** |
| **`grid_ode`** *(Underdamped 3-Bus Swing / VAR Cliff)* | `+0.5270` | `27.78%` | **`72.22%`** | **`GENUINE_PATH_DEPENDENT_HYSTERESIS`** |
| **`service_sim`** *(Microservice Queue / Lock Cliff)* | `-0.6584` | `43.35%` | **`56.65%`** | **`GENUINE_PATH_DEPENDENT_HYSTERESIS`** |

---

## 4. Verification & Observatory Commands

```bash
# Reproduce all 3 Wave 4 campaigns + 3 SVGs + 16/16 SHA-256 parity (< 20 s, <= 2.5 GB RSS, 0 PyTorch)
.venv/bin/python scripts/run_wave4_offline_suite.py

# Launch Unified Zero-GPU Observatory Hub (/bivector-reasoning, /dark-proteome, /periodic-table-v4)
.venv/bin/python scripts/serve_observatory.py --port 8000

# Run Wave 4 unit & integration tests
.venv/bin/pytest -q tests/test_wave4_discovery.py
```
