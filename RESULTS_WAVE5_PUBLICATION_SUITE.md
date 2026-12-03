# Wave 5 (`v5.0`) Publication Hardening, Wild Free-Form CoT, 16-Pathway Dark-Proteome v2 & Two-Paper Venue Suite

**Campaign:** `wave5_v5_0_publication_hardening_and_two_paper_suite` · **Immutable Archives:** `17 / 17` SHA-256 manifests (`1,064` verified locked files, including Manifest `#17` [`artifacts/wave5_publication/archive_wave5_publication.sha256`](artifacts/wave5_publication/archive_wave5_publication.sha256)) · **Zero-GPU Offline Reproduction:** `4.07 s` (`< 20 s`), `1.48 GB` peak RSS (`<= 2.5 GB`), `0` PyTorch / `transformers` imports, exact bitwise determinism verified on re-run via [`scripts/run_wave5_offline_suite.py`](scripts/run_wave5_offline_suite.py).

![Wave 5 Synthesis: Wild Free-Form CoT Bivectors, Signed 3-Regime ODE Triad, and 16-Pathway Dark-Proteome v2](artifacts/wave5_publication/figures/fig10_wild_cot_triad_and_dark_v2.svg)

---

## Executive Summary

Wave 5 hardens every scientific claim from Waves 1–4 against adversarial critiques, upgrades biological reference granularity without GPU cost, and splits the 42-page comprehensive monograph into two venue-targeted standalone arXiv manuscripts while preserving exact JSON-to-LaTeX macro parity across all three papers:

1. **Phase 1A (Publication Visual Hygiene):** Eliminated text-box and axis-label collisions in `fig7` Panel (b) and `fig8` Panel (b) inside [`scripts/build_paper_assets.py`](scripts/build_paper_assets.py) and visually inspected every PDF panel (`fig1`–`fig10`).
2. **Phase 1B (Signed 3-Regime ODE Order-Asymmetry Triad, 240 RK4 Episodes / 3,600 Action Pairs):** Corrects Wave 4's unsigned $R^2$ variance attribution by gating recency overwrite on $\operatorname{corr}(h, r_\Delta) < 0$ and cliff primacy on $\operatorname{corr}(h, r_\Delta) > 0$, cleanly resolving three distinct physical control regimes: **`bio_ode` `94.13%` recency** (`OVERDAMPED_RECENCY_OVERWRITE`), **`service_sim` `56.65%` queue interaction / `43.35%` recency** (`MIXED_QUEUE_HYSTERESIS`), and **`grid_ode` `0.00%` recency / `27.78%` first-action cliff primacy / `72.22%` cliff interaction = `100.00%` total non-recency** (`IRREVERSIBLE_CLIFF_PRIMACY`).
3. **Phase 2A & 2B (Wave 4 Steps 1–7 Truncation Proof & Authentic Template-Free Wild CoT Rollouts):** Proves that deleting Step 8 completely from Wave 4's controlled CoT traces still leaves pure 3-weight $S^7$ bivectors at `85.0%` OPTIMA (`46.67%` neutral Parkinson's vs. adversarial `TF-IDF` `100.0%` OPTIMA / `100.0%` biased Parkinson's). On a brand-new template-free Wild CoT rollout benchmark (`75` verified problems across `10` disjoint domains; `559` raw rollouts from `Qwen3-4B` and `Granite-3.1-2B` curated into `56` completed `(correct, incorrect)` main pairs + `58` Wild Parkinson's both-incorrect pairs, final `Answer:` spans stripped, `12.25 MB` float16 `.npz`), unsupervised exterior bivectors conserve strongly across model families on unseen OPTIMA rollouts (**$S^7$ `r_QG = 0.4493`, top `0.7678`, `z = +7.29`, `p = 9.99e-04`**; **fixed-endpoint `OP0` `r_QG = 0.5645`, top `0.8589`, `z = +6.32`, `25/28` planes `p < 0.05`**), while candidly exposing the free-form correctness boundary (`CONSERVED_BIVECTOR_GEOMETRY_OUTCOME_CLEAN_NULL`): `TF-IDF` (`76.2%`) and `Surface` (`71.4%`) exploit cross-generator style (both collapsing to **`44.4%`** on the `9` strictly same-generator OPTIMA pairs and failing Wild Parkinson's at **`27.6%`** and **`75.9%`**), whereas `Bivector-7` (`61.9%` OPTIMA, **`66.7%`** same-gen, **`53.4%`** neutral Parkinson's) and `Combined-8` (`61.9%` OPTIMA, `85.7%` G→Q zero-shot, `8/8` sign agreement, **`66.7%`** same-gen, **`43.1%`** Parkinson's) maintain Parkinson's neutrality without matching supervised answer verifiers on unconstrained errors.
4. **Phase 3 (16-Pathway Split Dark-Proteome Encyclopedia v2 & Bench-Ready Protocols):** Decoupling `Lysosome_Autophagy` from `Melanocyte_Pigmentation` and adding `Spliceosome_RNA_Processing` (`14 → 16` orthogonal non-dark pathways, `840` reference genes, `0` GPU minutes, `5,000` norm-strata permutations) strengthens strict `C*orf*` 3-way enrichment from `3.59x` to **`5.03x` (`9/218 = 4.13%`, `z = +5.55`, `p = 2.0e-04`)**, preserves broad dark convergence at **`3.97x` (`16/675 = 2.37%`, `z = +6.14`, `p = 2.0e-04`)** vs. **`1.04%`** permuted-label Parkinson's floor, immediately resolves **`TMEM106B`** View 2 (Deep PLE) into `Lysosome_Autophagy`, uncovers `3` new `Melanocyte_Pigmentation` `C*orf*` hits (`C20ORF203`, `C4ORF51`, `C2ORF15`), and locks two bench-ready pre-registered protocols in [`artifacts/wave5_publication/wetlab_assay_protocols.md`](artifacts/wave5_publication/wetlab_assay_protocols.md).
5. **Phase 4 (Venue-Targeted Two-Paper Suite & Updated Master Monograph):** Compiles and isolated-`/tmp` round-trip verifies three zero-error, zero-overfull (`> 8pt`) arXiv bundles sharing one single-source-of-truth [`paper/macros_metrics.tex`](paper/macros_metrics.tex) (`580` JSON-derived macros):
   - **Master Monograph (`42` pages):** [`paper/main.pdf`](paper/main.pdf) · [`paper/arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz)
   - **Paper 1 (ML & Representation Geometry, `15` pages):** [`paper/venue_ml_geometry/ml_geometry_main.pdf`](paper/venue_ml_geometry/ml_geometry_main.pdf) · [`paper/venue_ml_geometry/arxiv_ml_geometry.tar.gz`](paper/venue_ml_geometry/arxiv_ml_geometry.tar.gz)
   - **Paper 2 (CompBio & `CellGemma-E4B` Mechanistic MRI, `13` pages):** [`paper/venue_compbio_cellgemma/cellgemma_mri_main.pdf`](paper/venue_compbio_cellgemma/cellgemma_mri_main.pdf) · [`paper/venue_compbio_cellgemma/arxiv_cellgemma_mri.tar.gz`](paper/venue_compbio_cellgemma/arxiv_cellgemma_mri.tar.gz)

---

## 1. Phase 1B · Signed 3-Regime ODE Order-Asymmetry Triad (`ode_primacy_recency_triad.json`)

Across all `240` coupled 16D nonlinear RK4 episodes (`80` per domain, `15` unordered action pairs $\times 80 = 1,200$ pairs/domain, `3,600` pairs total), let $h(u,v) = \Delta \mathcal{L}(u\to v) - \Delta \mathcal{L}(v\to u)$ be sequential order asymmetry and $r_\Delta(u,v) = \Delta \mathcal{L}(v) - \Delta \mathcal{L}(u)$ be single-action benefit contrast. Pure last-action recency overwrite implies $h \approx -r_\Delta$ ($r < 0$), whereas first-action cliff primacy implies $h \approx +r_\Delta$ ($r > 0$). Partitioning $100\%$ of variance via signed correlation $r = \operatorname{corr}(h, r_\Delta)$ gives:

| Dynamical Domain | $r(h, r_\Delta)$ | Recency $\max(0,-r)^2$ | Cliff Primacy $\max(0,+r)^2$ | Interaction $(1-r^2)$ | Total Non-Recency | Physical Control Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`bio_ode`** (CAR-T trafficking) | `-0.9702` | **`94.13%`** | `0.00%` | `5.87%` | `5.87%` | `OVERDAMPED_RECENCY_OVERWRITE` |
| **`service_sim`** (retry-storm queue) | `-0.6584` | `43.35%` | `0.00%` | **`56.65%`** | `56.65%` | `MIXED_QUEUE_HYSTERESIS` |
| **`grid_ode`** (3-bus swing cliff) | **`+0.5270`** | **`0.00%`** | **`27.78%`** | **`72.22%`** | **`100.00%`** | `IRREVERSIBLE_CLIFF_PRIMACY` |

---

## 2. Phase 2 · Adversarial Template Audit & Authentic Wild Free-Form CoT (`wild_cot_bivectors_summary.json`)

### 2.1 Part 1: Wave 4 Steps 1–7 Prefix-Truncation Proof
Auditing Wave 4's controlled Step 1–8 CoT corpus reveals that surface `TF-IDF` (1–2 gram) hits `100.0%` on Wave 4 OPTIMA while exploding to **`100.0%` false-positive bias** on verbose-vs-terse Parkinson's pairs (`100.0%` / `100.0%` even on Steps 1–7). Deleting Step 8 completely and refitting `LEACE`, symmetrized CCA, and a **pure 3-weight $S^7$ bivector law** strictly on Steps 1–7 preserves:
- **Cross-species $S^7$ bivector conservation:** mean `r_QG = 0.4205`, top plane `0.7956`, `z = +12.77`, `p = 9.99e-04` (1,000 step-order scrambles).
- **Unseen OPTIMA & Parkinson's specificity:** **`85.0%`** OPTIMA Consensus (`Q→G 80.0%`, `G→Q 83.3%`) with strictly neutral **`46.67%`** Parkinson's bias (`|dev| = 3.33 pp`, $p = 0.741$).

### 2.2 Part 2: Authentic Template-Free Wild CoT Rollouts (`75` Problems, `10` Disjoint Domains)
Sampling authentic free-form rollouts directly from `Qwen/Qwen3-4B-Instruct-2507` (`221` draws) and `ibm-granite/granite-3.1-2b-instruct` (`338` draws) with zero Step-template scaffolding and strictly requiring completed numeric answers (`extracted_answer is not None`, subsequently stripped cleanly before harvesting) yielded **`56` main pairs** (`30` Discovery-Train, `5` Discovery-Val, `21` unseen OPTIMA; `37.5%` same-generator; word-count ratio `1.016`) plus **`58` Wild Parkinson's both-incorrect pairs** (`57/58 = 98.3%` same-generator; verbose/terse ratio `1.560x`; `228` traces, `1,603` steps, mean `7.03` steps/trace; `12.25 MB` combined float16 `.npz`).

| Model / Baseline (Fit Strictly on Discovery-Train, $N = 30$) | Unseen OPTIMA ($N = 21$) | Same-Gen OPTIMA ($N = 9$) | Q→G 0-Shot | G→Q 0-Shot | Wild Parkinson's ($N = 58$, Ideal `50%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Adversarial `TF-IDF` (1–2 gram linear) | `76.2%` | **`44.4%`** *(chance)* | — | — | **`27.6%`** *(`22.4 pp` bias, FAIL)* |
| Surface Confounds (`len/steps/ent/logprob`, 7-wt) | `71.4%` | **`44.4%`** *(chance)* | `57.1%` | `71.4%` | **`75.9%`** *(`+25.9 pp` bias, FAIL)* |
| Endpoint-Only Platonic ($q_T$, 8-wt) | `61.9%` | `55.6%` | `66.7%` | `71.4%` | **`46.6%`** *(neutral)* |
| **Bivector + Trajectory Loop (`7`-wt)** | **`61.9%`** | **`66.7%`** | `47.6%` | `66.7%` | **`53.4%`** *(`+3.4 pp`, neutral PASS)* |
| **Endpoint + Bivector/Loop Combined (`8`-wt)** | **`61.9%`** | **`66.7%`** | `61.9%` | **`85.7%`** | **`43.1%`** *(`-6.9 pp`, neutral PASS)* |

- **Unsupervised Wild Bivector Conservation (Zero Labels, Zero Generator Confound):** On unseen OPTIMA (`42` traces), **$S^7$ mean `r_QG = 0.4493`** (top `cca_1^cca_4 = 0.7678`, **`z = +7.29`**, `p = 9.99e-04`, `21/28` planes $p < 0.05$) and **fixed-endpoint `OP0` mean `r_QG = 0.5645`** (top `0.8589`, **`z = +6.32`**, `p = 9.99e-04`, `25/28` planes $p < 0.05$, max endpoint error `1.78e-15`). On pooled Held-out Val+OPTIMA (`52` traces), $S^7$ hits `r_QG = 0.4542` (`z = +8.38`) and `OP0` hits `0.5577` (`z = +7.58`, `27/28` planes $p < 0.05$).
- **Candid Verdict (`CONSERVED_BIVECTOR_GEOMETRY_OUTCOME_CLEAN_NULL`):** Unconstrained free-form reasoning errors across heterogeneous generators confirm **strong cross-architecture path-order conservation** and **Parkinson's verbosity immunity**, while candidly establishing a clean outcome null in consensus accuracy vs. adversarial `TF-IDF` (`-14.3 pp`, two-sided McNemar `p = 0.453`) once `TF-IDF`'s cross-generator style shortcut (`76.2%` overall $\to$ `44.4%` same-generator) is exposed.

---

## 3. Phase 3 · 16-Pathway Split Dark-Proteome Encyclopedia v2 (`dark_proteome_v2_summary.json`)

Full searchable gene cards and protocols live in [`DARK_PROTEOME_ENCYCLOPEDIA_V2.md`](DARK_PROTEOME_ENCYCLOPEDIA_V2.md) and [`artifacts/wave5_publication/wetlab_assay_protocols.md`](artifacts/wave5_publication/wetlab_assay_protocols.md).

| Atlas Version & Cohort | Reference Pathways | 3-Way Unanimous | Rate | Fold vs. 5k Strata Null | $z$-Score | Perm $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave 4 v1 `dark_broad` ($N = 675$) | 14 | `22/675` | `3.26%` | `4.38x` | `+8.23` | `2.0e-04` |
| Wave 4 v1 `C*orf*`-only ($N = 218$) | 14 | `9/218` | `4.13%` | `3.59x` | `+4.37` | `6.0e-04` |
| **Wave 5 v2 `dark_broad` ($N = 675$)** | **16** | **`16/675`** | **`2.37%`** | **`3.97x`** | **`+6.14`** | **`2.0e-04`** |
| **Wave 5 v2 `C*orf*`-only ($N = 218$)** | **16** | **`9/218`** | **`4.13%`** | **`5.03x`** | **`+5.55`** | **`2.0e-04`** |
| Wave 5 v2 Permuted-Label Parkinson's Control | 16 | — | **`1.04%`** | Null floor | — | — |

- **Non-dark LOO sanity (`840` reference genes, `6.25%` chance):** View 1 (L0 $Z_{\text{sig}}$) `55.00%`, View 2 (Deep PLE L30–L41) `29.40%`, View 3 (120 de-texted perturbations) `17.86%`.
- **Key biological resolutions:** Decoupling `Lysosome_Autophagy` from `Melanocyte_Pigmentation` immediately flips `TMEM106B`'s Deep PLE (View 2) from v1's false `BMP_SMAD` call directly into `Lysosome_Autophagy`; blind positive controls `TMEM14C` (`OXPHOS`), `TMEM258` (`OXPHOS`), `TMEM140` (`Interferon_ISG`), and `TMEM158` (`MMP_ADAM_ECM`) hold unanimous; `3` new `Melanocyte_Pigmentation` `C*orf*` frames emerge (`C20ORF203`, `C4ORF51`, `C2ORF15`); and candid boundary shifts (`C19ORF85` shifting to `Spliceosome_RNA_Processing` in View 3; `C9ORF78` co-clustering with `OXPHOS`) are explicitly documented for prospective CRISPRi falsification.

---

## 4. Phase 4 · Reproducibility, Observatory & Manifest `#17`

- **Observatory Hub (`/wave5-synthesis`, `17/17` badge):** `.venv/bin/python scripts/serve_observatory.py --port 8000` exposes `/wave5-synthesis`, `/api/wave5/summary`, and `/api/wave5/figure` with `0` PyTorch imports and `< 1.5 s` cold boot.
- **Locked Manifest `#17` (`artifacts/wave5_publication/archive_wave5_publication.sha256`, `8` files):** `ode_primacy_recency_triad.json`, `wild_cot_rollouts.jsonl`, `wild_cot_harvest_summary.json`, `wild_cot_bivectors_summary.json`, `dark_proteome_v2_summary.json`, `dark_proteome_encyclopedia_v2.json`, `wetlab_assay_protocols.md`, and `figures/fig10_wild_cot_triad_and_dark_v2.svg`.
