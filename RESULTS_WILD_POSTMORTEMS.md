# Wild Multi-Industry Postmortem Atlas Pilot (`wild_postmortem_atlas`) — Empirical Falsification Report

**Corpus (100% Authentic Public Records, Zero Synthetic Incidents):** **`N = 280`** real postmortems & safety reports across **`4`** disjoint industries (`70` each: `Software_Cloud_SRE`, `Medical_Device_Healthcare`, `Aviation_Transport`, `Energy_Industrial_Grid`) · **`112` (`40.0%`)** strictly post-cutoff (`incident_date >= 2025-08-01`) vs. **`168` (`60.0%`)** pre-cutoff (`2022-02-22` to `2026-11-27`)  
**Frozen Representations (Zero Wild Refitting):** `Qwen/Qwen3-4B-Instruct-2507` (`L20`, `d = 2560`) × `ibm-granite/granite-3.1-2b-instruct` (`L22`, `d = 2048`), projected strictly through Study 5 Non-CS `tr_idx` (`N = 304`) locked `v1`, `v1.1`, and Discovery Probe operators (`seed = 42`)  
**Decoupled Pipeline Runtime & Footprint:** Stage 1 ETL **`90.7 s`** (`0` errors) · Stage 2 Subprocess-Isolated `mps` Harvest **`358.62 s`** (Qwen3 **`5.04 GB`** / Granite **`7.56 GB`** peak RSS+MPS within `14.0 GB` budget) · Stage 3 Zero-PyTorch Offline Analysis **`14.97 s`** (`< 30 s` budget), **`1.119 GB`** peak RSS (`<= 2.5 GB` budget), **`assert "torch" not in sys.modules`** verified at startup & exit  
**Archive Integrity:** **`12 / 12`** SHA-256 manifests verified bit-for-bit intact (`996` locked files: `11` historical/v1/v1.1 manifests = `989` files + 12th manifest [`artifacts/wild_postmortem_atlas/archive_discovery_probe.sha256`](artifacts/wild_postmortem_atlas/archive_discovery_probe.sha256) = `7` files)  
**Companion Reports:** [`RESULTS_PERIODIC_TABLE.md`](RESULTS_PERIODIC_TABLE.md) (`v1`) · [`RESULTS_PERIODIC_TABLE_V1_1.md`](RESULTS_PERIODIC_TABLE_V1_1.md) (`v1.1`) · [`RESULTS_DISCOVERY_PROBE.md`](RESULTS_DISCOVERY_PROBE.md)

![Wild Multi-Industry Postmortem Atlas Stress Test (Audits 1–5)](artifacts/wild_postmortem_atlas/fig_wild_postmortems.svg)

---

## 1. Executive Go/No-Go Scorecard — What Survived vs. What Broke in the Wild

The explicit goal of this pilot is **falsification, not confirmation**: test whether the geometric laws discovered on Study 5's `512` clean, zero-jargon stories survive authentic multi-industry technical jargon, entity anonymization, post-training cutoff dates (`>= 2025-08-01`), and real corrective action items—with **zero refitting on wild labels**.

The results draw a sharp, empirically honest boundary between **robust cross-species crisis geometry** (which transfers strongly out-of-the-box with zero memorization penalty) and **zero-shot remediation counter-torque / rotational curl transfer** (which **fails cleanly** in the wild):

| Audit & Hypothesis | Primary Metric | Measured Wild Result | Null / Baseline & Exact $p$-Value | Candid Go/No-Go Verdict |
|---|---|---|---|---|
| **Audit 1a.** Locked `12D` Quotient & `6D` Quantum Number alignment | `Q ↔ G` `r_direct` / `r_proc` / `mean CC` (`N = 280`, Ind-Centered) | **`12D`:** `0.7159` / **`0.7744`** / `0.7105` · **`6D`:** `0.7044` / **`0.7510`** / `0.6716` (`Whitened 6D`: `0.6142 / 0.6396`) | `5,000`-perm null `r_proc = 0.110–0.153`, **`p = 2.00e-04`** (all regimes); *caveat:* `6D comp (u7..u12)` = `0.7244 / 0.7614` (`> u1..u6`) | **STRONG HIT** *(with high residual capacity caveat)* |
| **Audit 1b.** Pretraining Anti-Memorization (`Pre` vs. `Post >= 2025-08-01`) | `Post (112) − Pre (168)` `6D` & `12D` alignment (`2,000` bootstrap) | **`6D`:** Pre `0.7569` vs. **Post `0.7554`** (**`Δr_proc = -0.0015`**, `95% CI [-0.046, +0.051]`) · **`12D`:** `Δr_proc = +0.0081` | Post-only `5k`-perm **`p = 2.00e-04`**; Whitened Post even `+0.0554` higher than Pre | **STRONG HIT (ZERO MEMORIZATION DROP)** |
| **Audit 1c.** Raw vs. Entity-Masked Invariance (`N = 96` stratified) | Within-model & consensus `6D`/`12D` cosine (`Raw ↔ Masked`) | Consensus **`6D cos = 0.9603`** (median `0.9914`; Q `0.9516`, G `0.9519`) · `12D cos = 0.9477` | Subset `Q↔G 6D r_direct`: `0.6997` raw vs. **`0.7064`** masked (`+0.0067`) | **STRONG HIT (BRAND/DATE INVARIANT)** |
| **Audit 2.** Wild Cross-Industry Structural Twins & Archetype Transfer | `6D` `Q↔G` Top-1 archetype agree, $\kappa$, & twin lexical overlap | Top-1 **`46.43%`** (`130/280`, **`κ = 0.3695`**), Top-3 **`97.14%`**; twin TF-IDF **`0.0167`** (`< 0.0176` random!) | `p = 4.30e-44` vs. `12.5%` chance; *limitation:* exact Top-1 `Q↔G` x-ind twin ID match only **`3.21%`** (`6D`) / `8.93%` (`12D`), heavy `A5/A6` skew | **MODERATE HIT (NOISY TOP-1 TWIN IDs)** |
| **Audit 3a.** Zero-Shot Real Remediation & "SLA-Theater" Counter-Torque | Locked `v1.1` 8-wt & `6D M_rem` win rates + `100`-perm Case-Shuffle | **Real Pairs (`N=36`):** `v1.1` **`44.44%`** (`p=0.618`), `6D` **`44.44%`** (`<=30%` `N=24`: `50.0%`); **Placebo (`N=93`):** `v1.1` **`55.91%`** (`p=0.300`), `6D` **`56.99%`** (`p=0.213`) | Case-shuffle: `47.08% ± 7.67%` (Real) / `52.95% ± 3.86%` (Placebo) — zero bias leak, zero signal; wild vs. S5 `M_post` cos = **`0.014–0.038`** | **CLEAN FALSIFICATION (NO-GO ZERO-SHOT)** |
| **Audit 3b.** Wild 4-Quartile Trajectory Curl (`840` transitions/model) | `Q↔G` $J_{\text{curl}}$ cosine, $\|J\|/\|L\|$, & S5 → Wild $R^2$ lift | **`Q↔G` `L=0.977`, `S=0.987`, `J_curl = 0.6102`** (`p=2e-4`, `5.9σ`); $\|J\|/\|L\| =$ **`0.132 / 0.173`** (half of S5 `0.279`) | S5→Wild `S_grad` cos = **`0.938 / 0.916`** (`R² = 42.6% / 37.5%`), but S5 `J_curl` cos = `0.129 / 0.263`, **hurts** wild $R^2$ by **`-2.41 / -1.44 pp`** | **PARTIAL HIT (GRADIENT TRANSFERS; S5 CURL FAILS)** |
| **Audit 4.** Locked Mechanical Isotope Transfer (`A2`, `A8`, `A6`) | `Q↔G` Pearson $r$, Spearman $\rho$, centered sign agree | **`A2` (`N=34`):** `r=0.8088`, `82.4%` (`p=7.1e-9`) · **`A8` (`N=38`):** `r=0.6230`, `79.0%` (`p=2.9e-5`) · **`A6` (`N=60`):** `r=0.7476`, `78.3%` (`p=6.8e-12`) | Pole industry entropy `0.63–0.92`; *caveat:* `A6` shows clean sudden-cliff vs. slow-backlog split, while `A2/A8` pole semantics drift partially from Study 5 | **STRONG GEOMETRIC HIT / MIXED SEMANTICS** |
| **Audit 5.** Wild Mendeleev Hole Scan in `5D` Residual ($\mathbf{P}_{A1..A8}^\perp$) | Domain-whitened `5D` `Q↔G` `r_proc`, `ind R²`, & `K=3..6` ARI | Raw `r_proc = 0.7408` · **Whitened `r_proc = 0.6607`** (`r_dir=0.6271`, `ind R² = 0.0000`, **`p = 2.00e-04`**); Best **`K = 3`**: **`ARI = 0.1726`** (`p=2e-3`), `H = 0.985` | All `3` pockets span all `4` industries (`H = 0.976–0.989`, `Q↔G` cent cos `0.75–0.92`, `F1 = 0.52–0.65`), but modest ARI proves a **continuous manifold** rather than sharp discrete islands | **STRONG SUBSPACE HIT / MODEST DISCRETE ARI** |

---

## 2. Stage 1 & Stage 2 — Authentic Multi-Industry Corpus ETL & Hardware Telemetry

### 2.1 Corpus Provenance, Temporal Cutoff Split & Disjoint Industry Audit

All `280` records in [`artifacts/wild_postmortem_atlas/wild_corpus.jsonl`](artifacts/wild_postmortem_atlas/wild_corpus.jsonl) were fetched directly from public primary-source APIs and government investigation archives (`90.7 s`, `0` fetch errors, `100%` `https://` `source_url`, `100%` unique `raw_text_sha256`, `0` synthetic incidents):

| Industry (Disjoint) | Total | Pre (`< 2025-08-01`) | **Post (`>= 2025-08-01`)** | Date Span | Public Primary Sources (`counts`) | Incidents w/ Real Remedies | Real Action Pairs (`<=30%` words) | Control Placebo Pairs |
|---|---:|---:|---:|---|---|---:|---:|---:|
| **`Software_Cloud_SRE`** | `70` | `40` | **`30` (`42.9%`)** | `2022-02-22` – `2026-11-19` | Wikimedia Wikitech Incident Docs (`36`), GitLab `gl-infra/production` (`29`), GCP Status PIRs (`5`) | `70` | `7` (`5`) | `45` |
| **`Medical_Device_Healthcare`** | `70` | `40` | **`30` (`42.9%`)** | `2023-05-22` – `2026-10-05` | U.S. openFDA `device/recall` (`56`), `device/event` MDR (`14`) | `69` | `27` (`18`) | `37` |
| **`Aviation_Transport`** | `70` | `48` | **`22` (`31.4%`)** | `2022-08-27` – `2026-06-04` | UK GOV.UK Transport Investigation Content API: AAIB (`31`), MAIB (`22`), RAIB (`17`) | `43` | `2` (`1`) | `4` |
| **`Energy_Industrial_Grid`** | `70` | `40` | **`30` (`42.9%`)** | `2024-12-16` – `2026-11-27` | U.S. NRC Daily Event Notifications (`70`) | `32` | `0` (`0`) | `7` |
| **Total Corpus** | **`280`** | **`168` (`60.0%`)** | **`112` (`40.0%`)** | `2022-02-22` – `2026-11-27` | `9` public datasets (`0` synthetic narratives) | **`214`** (`923` items) | **`36` (`24`)** | **`93`** |

**Transparent Source & Preprocessing Disclosures:**
- **Transport Fallback (`NTSB → GOV.UK`):** NTSB CAROL's `FileExport` endpoint returned `HTTP 500`, and NTSB bulk `avdata` ships as Microsoft Access `.mdb` archives without local `mdb-export`. We pivoted cleanly to the official UK GOV.UK Transport Accident Investigation JSON Content APIs (`aaib_report`, `maib_report`, `raib_report`), which supply authentic structured official aviation, marine, and rail incident reports and safety recommendations with verified `date_of_occurrence` through June 2026. (One GOV.UK entry, `avi_070` *AAIB Annual Safety Review 2025*, slipped through as an annual summary report—retained transparently rather than hand-curated out.)
- **NRC Event Composition:** U.S. NRC daily Event Notifications were filtered to exclude retracted events and medical-patient misadministration reports, yielding power reactor scrams/containment/Part 21 component failures alongside industrial/radiography/Agreement State radioactive-material events (including two radioisotope generator/production handling events, `eng_018` and `eng_062`).
- **Deterministic Entity Masking Preserves Jargon:** Word counts span `120–380` raw (median `181`) and `106–381` masked (median `178`). `mask_entities(text)` masks an average of **`6.06`** proper-noun/org/host/ID/date/time tokens per incident (`85.0%` of incidents modified; verified deterministic and idempotent in unit tests) while keeping **100% of technical domain terminology intact**: 5-fold linear TF-IDF 4-industry classification accuracy is **`99.64%`** on raw text and **`99.64%`** on entity-masked text (`0.00 pp` drop).
- **Explicit Pre-Incident Baselines:** Only `18 / 280` real postmortems contained an explicit, separable normal-operations opening sentence (`has_explicit_baseline=True`), confirming the necessity of **unsupervised per-industry centering** in Stage 3 (tested alongside `raw_locked_centering`, `unanchored_industry_centered`, and `industry_centered_whitened` ablations).
- **Real Action Item Tagging:** Transparent regex/lexical rules (zero LLM labeling) partitioned `923` extracted real remediation items into `176` `structural_mechanism`, `163` `governance_varnish`, and `584` `unclassified`, yielding `36` within-incident `Real_Action_Pairs` (`24` within `+-30%` words; concentrated heavily in FDA recalls `27` and SRE `7`, `0` in NRC notifications) plus `93` length-matched `Synthetic_Placebo_Pairs` (`control_placebo: true`) spanning all `4` industries.

### 2.2 Stage 2 — Subprocess-Isolated Dual-Model `mps` Harvest Telemetry

Running [`scripts/harvest_wild_postmortems.py`](scripts/harvest_wild_postmortems.py) spawned separate child Python processes for `qwen` and `granite`, truncating each live transformer strictly after its target layer (`36 → 21` layers for Qwen3, `40 → 23` for Granite) with fixed length buckets (`(256, 512, 768, 1024)` incidents, `(64, 128, 192)` remedies) and `metal_pool` / `release_inference_memory`:

| Subprocess Model | HF Revision SHA | Layer (`d`) | Token Length (`min / med / max`) | Pass A (Incidents + Quarters + Raw) | Pass B (KV-Cached Remedies) | Total Wall Clock | Peak RSS | Peak MPS | Peak RSS+MPS (`<= 14.0 GB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3-4B-Instruct-2507`** | `cdbee75f...` | `L20` (`2560`) | `166 / 286 / 953` | `137.74 s` | `45.28 s` | `196.32 s` | `5.04 GB` | `0.97 GB` | **`5.04 GB`** (`PASS`) |
| **`ibm-granite/granite-3.1-2b-instruct`** | `bbc2aed5...` | `L22` (`2048`) | `173 / 324 / 968` | `111.31 s` | `34.03 s` | `155.14 s` | `7.56 GB` | `0.95 GB` | **`7.56 GB`** (`PASS`) |
| **Combined Isolated Harvest** | — | — | — | — | — | **`358.62 s`** (`6.0 min`) | **`7.56 GB`** | **`0.97 GB`** | **`7.56 GB`** (`all_within_budget`) |

---

## 3. Audit 1 — Wild Cross-Species Alignment, Anti-Memorization & Masking Invariance

Projecting all `280` wild masked incidents strictly through Study 5 Non-CS `tr_idx` locked projectors (`W_a`, `W_b`, `mu_a`, `mu_b`, and `6D` conjugate eigen-axes `u1..u6` of `M_rem`) with **zero wild label refitting**:

### 3.1 Cross-Species Alignment Across Unsupervised Centering Regimes (`N = 280`, `5,000` Permutations)

| Unsupervised Centering Regime | `12D` Full Quotient (`r_dir / r_proc / mean CC`) | **`6D` Quantum `u1..u6` (`r_dir / r_proc / mean CC`)** | `6D` Complement `u7..u12` (`r_dir / r_proc / mean CC`) | `5k`-Perm $p$ (All) |
|---|---|---|---|---:|
| `Raw Locked Centering` (`mu_a`, `mu_b` only) | `0.7245` / `0.7904` / `0.7177` | `0.7022` / `0.7509` / `0.6698` | `0.7417` / `0.7801` / `0.7604` | **`2.00e-04`** |
| **`Industry-Centered` (Primary)** | `0.7159` / **`0.7744`** / `0.7105` | **`0.7044`** / **`0.7510`** / `0.6716` | `0.7244` / `0.7614` / `0.7422` | **`2.00e-04`** |
| `Unanchored Industry-Centered` *(no baseline subtraction)* | `0.7177` / `0.7760` / `0.7110` | `0.7075` / `0.7541` / `0.6712` | `0.7253` / `0.7615` / `0.7408` | **`2.00e-04`** |
| `Industry-Centered Unit-Norm` | `0.6881` / `0.7572` / `0.6887` | `0.6726` / `0.7342` / `0.6570` | `0.6997` / `0.7375` / `0.7091` | **`2.00e-04`** |
| **`Industry-Centered + ZCA Whitened`** *(strictest)* | `0.6370` / `0.6759` / `0.6618` | **`0.6142`** / **`0.6396`** / `0.6275` | `0.6569` / `0.6758` / `0.6694` | **`2.00e-04`** |

- **Per-Industry Alignment (`Industry-Centered`, `N = 70` each):**
  - `Aviation_Transport`: `12D r_dir = 0.7664 / r_proc = 0.8477`; `6D r_dir = 0.7633 / r_proc = 0.8605`.
  - `Software_Cloud_SRE`: `12D r_dir = 0.7286 / r_proc = 0.7813`; `6D r_dir = 0.7472 / r_proc = 0.7893`.
  - `Energy_Industrial_Grid`: `12D r_dir = 0.7106 / r_proc = 0.8271`; `6D r_dir = 0.6613 / r_proc = 0.7888`.
  - `Medical_Device_Healthcare`: `12D r_dir = 0.5971 / r_proc = 0.8546`; **`6D r_dir = 0.4773 / r_proc = 0.7078`** — showing strong shared subspace alignment (`r_proc = 0.71–0.85`) but a modest cross-species **axis rotation** inside regulatory FDA recall phrasing (`r_dir = 0.48`).
- **Candid Caveat on `6D u1..u6` vs. `6D Complement u7..u12`:** Unlike Study 5—where `u1..u6` concentrated `100%` of archetype identity and `u7..u12` fell to near-chance (`27.3%`)—in wild multi-industry reports **`u7..u12` has slightly higher cross-species alignment (`r_dir = 0.7244 / r_proc = 0.7614`) than `u1..u6` (`0.7044 / 0.7510`)**. Both `Qwen3-4B` and `Granite-3.1-2B` strongly agree on large volumes of real-world incident structure *orthogonal* to Study 5's 6 curated remedy modes (directly anticipating Audit 5's `5D` residual survival).

### 3.2 Pretraining Anti-Memorization Split (`Pre N = 168` vs. `Strict Post >= 2025-08-01 N = 112`)

| Subspace & Regime | Pre (`N = 168`) `r_dir / r_proc / mean CC` | **Post (`N = 112`) `r_dir / r_proc / mean CC`** | `Post − Pre` $\Delta r_{\text{direct}}$ (`95%` CI) | **`Post − Pre` $\Delta r_{\text{proc}}$ (`95%` CI)** | Memorization Drop? |
|---|---|---|---|---|---|
| **`6D Quantum` (`Industry-Centered`)** | `0.7034` / `0.7569` / `0.6613` | **`0.7080`** / **`0.7554`** / `0.6800` | `+0.0046` `[-0.0448, +0.0576]` | **`-0.0015`** `[-0.0461, +0.0511]` | **NO (`p_post = 2e-4`)** |
| `12D Quotient` (`Industry-Centered`) | `0.7068` / `0.7781` / `0.7039` | `0.7289` / `0.7862` / `0.7255` | `+0.0221` `[-0.0190, +0.0628]` | `+0.0081` `[-0.0224, +0.0451]` | **NO** |
| `6D Complement` (`Industry-Centered`) | `0.7102` / `0.7543` / `0.7238` | `0.7431` / `0.7804` / `0.7675` | `+0.0330` `[-0.0174, +0.0820]` | `+0.0260` `[-0.0159, +0.0746]` | **NO** |
| **`6D Quantum` (`ZCA Whitened`)** | `0.5891` / `0.6195` / `0.5978` | **`0.6498`** / **`0.6750`** / `0.6568` | `+0.0607` `[-0.0114, +0.1370]` | `+0.0554` `[-0.0075, +0.1227]` | **NO** *(Post higher)* |
| `12D Quotient` (`ZCA Whitened`) | `0.6142` / `0.6671` / `0.6396` | `0.6686` / `0.7122` / `0.6986` | `+0.0543` `[-0.0007, +0.1084]` | `+0.0451` `[-0.0012, +0.0848]` | **NO** *(Post higher)* |

**Verdict:** Cross-species geometric alignment suffers **zero degradation** on incidents occurring strictly after both `Qwen3-4B-Instruct-2507` (mid-2025) and `Granite-3.1-2B` (late-2024) knowledge cutoffs (`Post-only 6D r_proc = 0.7554, p = 2.00e-04`). Pretraining memorization of specific famous incidents is **ruled out**.

### 3.3 Raw vs. Entity-Masked Sensitivity (`N = 96` Stratified: `48` Pre / `48` Post)

- **Coordinate Invariance:** Stripping company names, brands, hostnames, ticket IDs, and dates barely perturbs either model's locked coordinates: Consensus **`6D` cosine = `0.9603`** (median `0.9914`, p10 `0.9017`; Pre `0.9640` / Post `0.9565`), Qwen3 `6D` = `0.9516` (median `0.9873`), Granite `6D` = `0.9519` (median `0.9936`), Consensus `12D` = `0.9477` (median `0.9855`). *(One outlier in Granite dropped to `-0.016` on `6D` / `-0.208` on `12D` when masking altered a short FDA header, keeping min low while median sits at `0.994`.)*
- **Zero Alignment Loss from Anonymization:** On the same `96`-incident subset, `Q ↔ G` `6D r_direct` is **`0.6997`** raw vs. **`0.7064`** entity-masked (`+0.0067`; `r_proc`: `0.7560` raw vs. `0.7666` masked). The locked Quotient representation reads **relational failure mechanics**, not brand tokens.

---

## 4. Audit 2 — Cross-Industry Structural Twins & Zero-Shot Archetype Transfer

### 4.1 Cross-Industry Retrieval vs. Lexical Baselines & Archetype Agreement (`N = 280`)

| Retrieval / Assignment Space | Mean x-Ind Twin Cos | Mean Twin TF-IDF Word Cos | Mean Twin Jaccard | `Q ↔ G` x-Ind Sim Matrix $r$ | `Q ↔ G` x-Ind Top-1 Exact Match | `Q ↔ G` x-Ind Top-3 Any Overlap |
|---|---:|---:|---:|---:|---:|---:|
| **`6D Quantum Numbers` (Consensus)** | `0.8752` | **`0.0167`** | **`0.0168`** | `0.5038` | `3.21%` | `20.36%` |
| **`12D Full Quotient` (Consensus)** | `0.7475` | **`0.0180`** | **`0.0182`** | `0.5273` | `8.93%` | `34.29%` |
| `Word TF-IDF (1–2 gram)` Baseline | `0.0742` | `0.0742` | `0.0390` | — | — | — |
| `Char TF-IDF (3–5 gram)` Baseline | `0.2505` | `0.0523` | `0.0408` | — | — | — |
| `Random Cross-Industry Baseline` | — | `0.0176` | `0.0187` | — | `0.48%` *(1/210)* | `4.2%` |

- **Zero-Shot Study 5 Archetype Agreement (`A1..A8` Locked Centroids):**
  - **`6D Quantum Numbers`:** `Q ↔ G` Top-1 agreement = **`46.43%` (`130 / 280`, $p = 4.30 \times 10^{-44}$ vs. `12.5%` chance)**, **Cohen's $\kappa = 0.3695$**, Top-3 any-overlap = **`97.14%`**, Top-3 mean shared fraction = **`63.57%`**, centroid similarity profile **`r = 0.6124`**.
  - **`12D Full Quotient`:** `Q ↔ G` Top-1 agreement = `43.57%` (`122 / 280`, $p = 5.13 \times 10^{-38}$), $\kappa = 0.3429$, Top-3 any-overlap = `97.86%`, centroid profile `r = 0.6467`. **`6D` beats `12D` on Top-1 cross-species archetype agreement (`+2.86 pp`) and $\kappa$ (`+0.027`)**, consistent with Study 5's `6D` noise compression.
- **Zero Lexical Buzzword Capture:** Nearest cross-industry wild twins in `6D` share **less** lexical overlap (`TF-IDF = 0.0167`, `Jaccard = 0.0168`) than random cross-industry pairs (`0.0176` / `0.0187`) and `4.4×` less than word TF-IDF retrieval (`0.0742`).
- **Candid Limitations Exposed:**
  1. **Low Exact Top-1 Twin Identity Match (`3.21%` in `6D`, `8.93%` in `12D`):** While global cross-industry geometry correlates substantially across species (`r = 0.504–0.527`, and Top-3 overlap is `5×–8×` above random), `210` cross-industry neighbors on a unit `S^5` hypersphere sit tightly packed (`median twin cos = 0.893`), so small cross-species angle differences frequently swap the single rank-1 neighbor.
  2. **Uneven Wild Archetype Concentration:** Consensus `6D` assignments pile heavily into `A5_Commons_Depletion` (`76`) and `A6_Buffer_Cliff_Collapse` (`60`), followed by `A8` (`38`), `A2` (`34`), `A3` (`23`), `A4` (`22`), `A7` (`15`), and `A1` (`12`)—including `0` `Aviation_Transport` hits in `A1/A3/A7` and `0` `Energy_Industrial_Grid` hits in `A6`. Real postmortems do not sample Study 5's balanced `8`-element taxonomy uniformly.

### 4.2 Top 15 Cross-Industry Wild Twin Pairs (Strict Disjoint Industries, Ranked by Consensus + Min-Model `6D` Agreement)

| # | Incident A (`Industry`, Date, `6D` Code, URL) | Incident B (`Industry`, Date, `6D` Code, URL) | Arch / `6D` Cos (`Q/G`) | TF-IDF | Excerpts & Candid Mechanistic Assessment |
|---:|---|---|---:|---:|---|
| **1** | `med_047` (*MedDevice*, `2025-09-25` **POST**, `-0-+00`) [FDA Recall 97699](https://api.fda.gov/device/recall.json?search=cfres_id:216364) | `avi_032` (*Transport*, `2025-04-26`, `-0-+00`) [AAIB DG-1000T](https://www.gov.uk/aaib-reports/aaib-investigation-to-dg-flugzeugbau-dg-1000t-g-ckly) | `A6` · **`0.979`** (`0.91/0.90`) | `0.011` | **A:** Unintentional continued CT gantry/couch movement. **B:** Glider engine deployment loud bang & emergency stowage. *(Plausible abrupt actuation/structural cliff, though domain-heterogeneous.)* |
| **2** | `sre_022` (*SRE*, `2023-02-22`, `+-+-+0`) [Wikitech read-only](https://wikitech.wikimedia.org/wiki/Incidents/2023-02-22_read_only) | `avi_069` (*Transport*, `2026-06-01` **POST**, `+-+-00`) [AAIB DJI M300](https://www.gov.uk/aaib-reports/aaib-investigation-to-dji-m300-uas-registration-n-slash-a) | `A4` · **`0.983`** (`0.98/0.97`) | `0.011` | **A:** Live switchover test script bug accidentally set secondary DC read-only. **B:** Emergency-services UAS motor arms deployed without verification check. *(Good structural twin: unverified procedural pre-flight/switchover check failure.)* |
| **3** | `sre_048` (*SRE*, `2026-10-20` **POST**, `+-0-++`) [GCP europe-west2](https://status.cloud.google.com/incidents/Xs2XTHzAVC9YnafnPyzj) | `eng_057` (*Energy*, `2026-10-12` **POST**, `+-0-++`) [NRC EN 58493](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2026/20261021en#en58493) | `A5` · **`0.980`** (`0.87/0.87`) | `0.049` | **A:** External electrical power disruption hit `europe-west2-b` DC zone. **B:** Agreement State report of unattended portable nuclear gauge. *(**Noisy pair:** identical `6D` code & high `12D` cos `0.83`, yet distinct mechanisms—shows `A5` catch-all attraction.)* |
| **4** | `avi_022` (*Transport*, `2025-01-25`, `+000++`) [MAIB Kommandor Susan](https://www.gov.uk/maib-reports/catastrophic-engine-failure-and-subsequent-fire-on-board-the-site-investigation-vessel-kommandor-susan) | `eng_021` (*Energy*, `2025-04-12`, `+00-++`) [NRC EN 57663](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2025/20250412en#en57663) | `A5` · **`0.937`** (`0.91/0.88`) | `0.036` | **A:** Catastrophic diesel generator failure & engine-room fire during sea trials. **B:** Nuclear plant pressure-boundary leakage from loop B motor-operated isolation valve bonnet vent during refueling shutdown. *(Strong physical containment/machinery integrity parallel.)* |
| **5** | `sre_017` (*SRE*, `2023-01-17`, `+-0-+0`) [Wikitech MediaWiki](https://wikitech.wikimedia.org/wiki/Incidents/2023-01-17_MediaWiki) | `med_002` (*MedDevice*, `2023-06-06`, `+-0-00`) [FDA Recall 95456](https://api.fda.gov/device/recall.json?search=cfres_id:210330) | `A5` · **`0.941`** (`0.86/0.88`) | `0.014` | **A:** Inconsistent deployed state (`extension.json` reloaded before `php-fpm` restart) crashed MediaWiki. **B:** Giraffe infant incubator airborne formaldehyde exposure prior to manufacturing process update. *(**Weak mechanistic pair:** `12D` cos drops to `0.31`.)* |
| **6** | `sre_026` (*SRE*, `2024-06-12`, `+-0-++`) [Wikitech Toolforge K8s](https://wikitech.wikimedia.org/wiki/Incidents/2024-06-12_WMCS_toolforge_k8s_control_plane) | `eng_065` (*Energy*, `2026-11-09` **POST**, `+-0-++`) [NRC EN 58527](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2026/20261118en#en58527) | `A5` · **`0.950`** (`0.84/0.97`) | `0.016` | **A:** Kyverno policy rename overloaded Toolforge K8s control nodes, blocking API rollback. **B:** Stolen portable nuclear gauge reported to police. *(**False positive twin:** another `A5` `+-0-++` attractor collision.)* |
| **7** | `sre_039` (*SRE*, `2025-07-30`, `-0-+0-`) [GitLab #20279](https://gitlab.com/gitlab-com/gl-infra/production/-/work_items/20279) | `avi_033` (*Transport*, `2025-04-27`, `-00+--`) [AAIB G-VELA](https://www.gov.uk/aaib-reports/aaib-investigation-to-siai-marchetti-s-dot-205-22-slash-r-modified-g-vela) | `A6` · **`0.927`** (`0.86/0.95`) | `0.012` | **A:** `Unable to save project` errors when forking templates linked to `LockDuo` feature flag. **B:** Landing gear failed to extend on approach; both normal and emergency systems malfunctioned. *(Both feature dual-path hard operational failure/blocked fallback.)* |
| **8** | `avi_028` (*Transport*, `2025-04-08`, `++00++`) [AAIB G-CIMC](https://www.gov.uk/aaib-reports/aaib-investigation-to-hoffmann-h36-dimona-g-cimc) | `eng_039` (*Energy*, `2025-07-21`, `++-00+`) [NRC EN 57820](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2025/20250721en#en57820) | `A5` · **`0.929`** (`0.84/0.88`) | `0.009` | **A:** Motor glider wallowed and rolled rapidly right immediately after takeoff. **B:** River Bend nuclear station secondary containment door alarm at 100% power. *(**Weak semantic twin:** distinct physical mechanisms despite `0.70` `12D` cos.)* |
| **9** | `sre_007` (*SRE*, `2022-03-31`, `0+0---`) [Wikitech API errors](https://wikitech.wikimedia.org/wiki/Incidents/2022-03-31_api_errors) | `eng_001` (*Energy*, `2024-12-16`, `-000--`) [NRC EN 57474](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2024/20241216en#en57474) | `A2` · **`0.959`** (`0.94/0.91`) | `0.004` | **A:** CentralAuth code change produced expensive DB queries exhausting `s7` database resources. **B:** Global Nuclear Fuel concurrent OSHA-reportable plant operational event. *(Highest `12D` cos `0.89` with `0.004` TF-IDF, though EN 57474 is an industrial safety event rather than pure queue thrashing.)* |
| **10** | `sre_060` (*SRE*, `2026-11-03` **POST**, `+0000+`) [GitLab #23392](https://gitlab.com/gitlab-com/gl-infra/production/-/work_items/23392) | `avi_025` (*Transport*, `2025-02-26`, `+00-0+`) [RAIB Pewsey](https://www.gov.uk/raib-reports/report-05-slash-2026-pedestrian-struck-by-a-train-at-pewsey-footpath-crossing) | `A5` · **`0.943`** (`0.83/0.90`) | `0.018` | **A:** Intermittent CI/CD SQL apdex SLO degradation during repeated CI database partition preparation. **B:** Pedestrian struck by 93 mph train at footpath crossing. *(**Clear false positive:** `12D` cos = `0.18`—`6D` projection collapsed unrelated incidents together.)* |
| **11** | `sre_053` (*SRE*, `2026-10-29` **POST**, `++00++`) [GitLab #23360](https://gitlab.com/gitlab-com/gl-infra/production/-/work_items/23360) | `eng_018` (*Energy*, `2025-04-08`, `+0+-++`) [NRC EN 57657](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2025/20250408en#en57657) | `A5` · **`0.922`** (`0.84/0.87`) | `0.005` | **A:** Zoekt Exact Code Search indexing delays returning incomplete results. **B:** Loss of control of licensed Sr-82 material during routine production/waste handling. *(**Weak pair:** `12D` cos = `0.26`.)* |
| **12** | `med_015` (*MedDevice*, `2023-09-29`, `---+0+`) [FDA Recall 93313](https://api.fda.gov/device/recall.json?search=cfres_id:203889) | `avi_042` (*Transport*, `2025-06-11`, `--0+00`) [AAIB Robinson R66](https://www.gov.uk/aaib-reports/aaib-investigation-to-robinson-r66-g-wbrn) | `A6` · **`0.945`** (`0.97/0.80`) | `0.007` | **A:** Blood-gas analyzer GEM Premier cartridge internal sensor/reagent failure. **B:** Helicopter entered IMC, autopilot disengaged, pilot lost control. *(Both show sudden loss of critical sensing/control margin `A6`, `12D` cos `0.68`, though physically distant.)* |
| **13** | `sre_027` (*SRE*, `2024-09-18`, `+-+-++`) [Wikitech replication](https://wikitech.wikimedia.org/wiki/Incidents/2024-09-18_replication) | `med_068` (*MedDevice*, `2026-09-29` **POST**, `+0+-00`) [FDA Recall 100117](https://api.fda.gov/device/recall.json?search=cfres_id:223352) | `A4` · **`0.925`** (`0.82/0.90`) | `0.049` | **A:** Core databases reconfigured into circular `eqiad ↔ codfw` replication ahead of switchover. **B:** Surgical table main lift mechanism failure. *(**Noisy pair:** `6D` placed both near `A4`, though `sre_027` is circular coupling.)* |
| **14** | `avi_006` (*Transport*, `2023-12-13`, `-0-00-`) [MAIB Amadeus](https://www.gov.uk/maib-reports/fall-overboard-from-the-crab-potting-vessel-amadeus-th7-with-the-loss-of-1-life) | `eng_062` (*Energy*, `2026-10-30` **POST**, `00-+0-`) [NRC EN 58522](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2026/20261112en#en58522) | `A8` · **`0.964`** (`0.87/0.88`) | `0.009` | **A:** Deckhand fell overboard in rough North Sea during pot recovery. **B:** Technician changing rubidium-82 generator observed 3 mL liquid contamination leak. *(**Weak pair:** `12D` cos = `0.39`—both active field-handling hazards, not true cascading spillover.)* |
| **15** | `med_001` (*MedDevice*, `2023-05-22`, `-++0-0`) [FDA Recall 92659](https://api.fda.gov/device/recall.json?search=cfres_id:201983) | `avi_055` (*Transport*, `2025-08-25` **POST**, `-+00-0`) [MAIB Vos Tracker](https://www.gov.uk/maib-reports/two-persons-overboard-from-the-standby-safety-vessel-vos-tracker-during-maintenance-of-the-fast-rescue-craft) | `A2` · **`0.914`** (`0.82/0.86`) | `0.014` | **A:** Violative distribution of unapproved diagnostic test strips. **B:** Two crew fell overboard from standby safety vessel during rescue-craft maintenance. *(**False positive:** regulatory violation paired with marine maintenance accident.)* |

**Candid Assessment of Audit 2:** Numerically, `6D` cross-species archetype agreement is highly non-random (`46.4%`, $p = 4.3 \times 10^{-44}$, $\kappa = 0.370$) and completely immune to lexical buzzword matching (`TF-IDF = 0.0167 < 0.0176` random). Qualitatively, however, inspecting the Top-15 raw wild pairs exposes a vital limitation: **projecting noisy, heterogeneous real-world reports down to `6` axes alone creates false-positive collisions** (especially when `12D` cosine is low, e.g., `#5`, `#10`, `#11`, `#14` with `12D cos = 0.18–0.39`, or inside the over-populated `A5` bin). Filtering candidate twins jointly by **`6D` AND `12D` cosine** (plus inspecting the `5D` residual from Audit 5) is essential before using geometric twin retrieval in production triage.

---

## 5. Audit 3 — Real-World Remediation Counter-Torque & Wild 4-Quartile Curl (**Clean Falsification**)

### 5.1 Locked `v1.1` 8-Weight Law & `6D M_rem` on Wild Real Action Pairs & Matched Placebos

Every score below uses the **strictly locked Study 5 Non-CS `tr_idx` operators** (`v1.1` 8-weight pure zero-additive bilinear law `B_rem_1..6, T_Q9, B_post_3` and `6D` conjugate operator `M_rem`) with **zero refitting on wild remedies**:

| Wild Remedy Benchmark (`N` Pairs) | `v1.1` 8-wt Cons. (`p`) | `v1.1` Q / G | `v1.1` `Q→G / G→Q` | `6D M_rem` Cons. (`p`) | `6D` Q / G | Length Longer (`p`) | S5 TF-IDF (`p`) | **Case-Shuffle `v1.1` (`100` perms)** | **Case-Shuffle `6D` (`100` perms)** |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`Real_Action_Pairs` All (`N = 36`)** *(27 Med, 7 SRE, 2 Trans)* | **`44.44%`** (`0.618`) | `47.2% / 58.3%` | `52.8% / 50.0%` | **`44.44%`** (`0.618`) | `44.4% / 47.2%` | `68.06%` (`0.065`) | `52.78%` (`0.868`) | **`47.08% ± 7.67%`** (`Δ = -2.64 pp`, `bias=False`) | `45.31% ± 7.26%` (`Δ = -0.87 pp`, `bias=False`) |
| **`Real_Action_Pairs` `<= 30%` Words (`N = 24`)** *(length-balanced)* | **`50.00%`** (`1.000`) | `54.2% / 62.5%` | `54.2% / 54.2%` | **`45.83%`** (`0.839`) | `50.0% / 54.2%` | `64.58%` (`0.152`) | `54.17%` (`0.839`) | **`48.33% ± 8.78%`** (`Δ = +1.67 pp`, `bias=False`) | `46.46% ± 9.51%` (`Δ = -0.63 pp`, `bias=False`) |
| **`Synthetic_Placebo_Pairs` (`N = 93`)** *(45 SRE, 37 Med, 7 Eng, 4 Trans)* | **`55.91%`** (`0.300`) | `57.0% / 50.5%` | `50.5% / 55.9%` | **`56.99%`** (`0.213`) | `59.1% / 55.9%` | `41.94%` (`0.146`) | `45.16%` (`0.407`) | **`52.95% ± 3.86%`** (`Δ = +2.96 pp`, `McN p=0.451`) | `54.10% ± 4.08%` (`Δ = +2.89 pp`, `McN p=0.766`) |

**Result: CLEAN FALSIFICATION OF ZERO-SHOT REMEDY TRANSFER.**
- Neither the locked `v1.1` 8-weight bilinear law nor the `6D M_rem` operator beats `50%` chance on real extracted `structural_mechanism` vs. `governance_varnish` pairs (`44.4%` all `36`, `50.0%` length-balanced `24`, $p \ge 0.62$) or reaches statistical significance on the `93` real-fix vs. matched executive-placebo pairs (`55.9%–57.0%`, $p \ge 0.21$; `G→Q` `6D M_rem` hits a marginal `60.22%, p = 0.061`).
- Crucially, the **100-permutation Case-Shuffle audit confirms zero style-bias leakage** (`47.1%` Real / `52.9%` Placebo, `unconditional_bias_leak_flag = False`): `v1.1` varnish-LEACE continues to neutralize surface rhetoric cleanly, but **the crisis-specific counter-torque coupling learned on Study 5's `304` clean Non-CS stories does not transfer zero-shot to messy wild action bullets**.
- **Root-Cause Geometric Diagnosis:** Inspecting wild post-remedy shift geometry pinpoints *exactly* what broke:
  1. **Rotational Geometry Survives Qualitatively, Orientation Fails Quantitatively:** Real wild remedies still act predominantly **orthogonally/rotationally** in `12D` Quotient space (`mean_orth_rotational_frac = 77.3%` on Real Pairs, `73.2%` on Placebo Pairs; empirical wild `M_post` skew fraction = **`62.69%`** Real / **`76.53%`** Placebo — right on top of Study 5's **`66.07%`**!). Yet the **orientation** of empirical wild `M_post` is **nearly orthogonal to Study 5's locked `M_post`** (`Frobenius cos = +0.0138` on Real Pairs, `+0.0380` on Placebo Pairs; Qwen `+0.081–0.110`, Granite `-0.035` to `+0.027`).
  2. **Structural Mismatch Between Study 5 `stabilize vs. backfire` and Wild Postmortem Action Items:** Study 5 trained `M_rem` / `v1.1` to separate *mechanistically opposite* interventions (`stabilize` vs. active *amplifying* `backfire`) paired against clean 4-sentence canonical archetypes. In real public postmortems (especially `27/36` FDA recalls), `structural_mechanism` ("replace battery module / return affected lot / deploy hotfix") vs. `governance_varnish` ("send urgent customer notice / update labeling / follow up with SOP review") are **both benign/non-amplifying** co-occurring items from the same corrective plan, often terse (`1` clause) and confounded by regulatory phrasing. Even on `Synthetic_Placebo_Pairs` (`N = 93`), where the placebo is neutral executive theater, wild incident narratives lack Study 5's clean 4-sentence crisis build-up, diluting the bilinear projection signal to a noisy `+3–7 pp` trend (`p = 0.21–0.30`).

### 5.2 Wild 4-Quartile Trajectory Curl (`q1 → q2 → q3 → q4`, `840` Transitions/Model)

Extracting hidden states at the `25% / 50% / 75% / 100%` sentence quartiles of all `280` authentic postmortems and decomposing $\mathbf{q}_{t+1} - \mathbf{q}_t \approx L\,\mathbf{q}_t = (S_{\text{grad}} + J_{\text{curl}})\,\mathbf{q}_t$ (`sym_skew_err_max = 0.00e+00`):

| Trajectory Kinematics Metric (`N = 280`, `840` Transitions) | `Qwen3-4B` (`L20`) | `Granite-3.1-2B` (`L22`) | Cross-Species `Q ↔ G` (`5,000`-Perm $p$) | Study 5 Reference |
|---|---:|---:|---|---|
| **Curl Norm Fraction $\|J_{\text{curl}}\|_F / \|L\|_F$** | **`0.1320`** | **`0.1732`** | — | `0.2788 / 0.2793` |
| Imaginary Eigenvalue Energy Fraction | `0.61%` | `0.97%` | — | `~8%` |
| **Wild Operator `Q ↔ G` Frobenius Cosine (`L` / `S_grad`)** | — | — | **`L = 0.9773`** / **`S_grad = 0.9868`** (`p = 2.00e-04`) | `0.9657 / 0.9842` |
| **Wild Pure Curl `Q ↔ G` Frobenius Cosine (`J_curl`)** | — | — | **`J_curl = 0.6102`** (**`p = 2.00e-04`**, null SD `0.1028`, **`5.9σ`**) | `0.7464` (`9.6σ`) |
| **Study 5 → Wild Operator Cosine (`L` / `S_grad` / `J_curl`)** | `0.898` / **`0.938`** / **`0.129`** | `0.879` / **`0.916`** / **`0.263`** | — | — |
| **Zero-Shot Study 5 → Wild Velocity $R^2$ (`S_grad` alone vs. `L = S + J`)** | **`42.61%`** → `40.21%` (**`-2.41 pp`**) | **`37.51%`** → `36.08%` (**`-1.44 pp`**) | — | OPTIMA lift `+4.73 / +2.66 pp` |

**Sharp Mechanistic Finding:** Wild postmortem trajectories still exhibit a **highly significant cross-species rotational curl component** (`Q↔G J_curl cos = 0.6102, p = 2.00e-04, 5.9σ`), but at roughly **half the amplitude** of Study 5 (`0.132–0.173` vs. `0.279`), reflecting inverted-pyramid postmortem writing (summary first, timeline second, root cause last) rather than strictly chronological causal unfolding. Even more strikingly, **symmetric gradient contraction (`S_grad`) transfers almost verbatim from Study 5 to the wild (`cos = 0.916–0.938`, explaining `37.5%–42.6%` of wild velocity variance zero-shot!)**, whereas **Study 5's rotational `J_curl` does NOT transfer to wild postmortems (`cos = 0.129–0.263`, actively hurting wild velocity $R^2$ by `-1.44` to `-2.41 pp`)**.

---

## 6. Audit 4 — Wild Mechanical Isotope Transfer (`A2`, `A8`, and Study 5's Rejected `A6`)

Projecting wild incidents assigned to `A2`, `A8`, and `A6` strictly onto Study 5's **locked Non-CS (`N = 48`) isotope axes** (`Q↔G` Non-CS axis cosines `0.970`, `0.923`, `0.864`):

| Locked Study 5 Isotope Axis | Hard Consensus Subset (`N`) | **Hard `Q ↔ G` Pearson $r$ ($p$)** | Spearman $\rho$ ($p$) | Centered Sign Agree (`Raw Zero`) | Pole Ind. Entropy `[+, -]` | Top-32 Sensitivity `r` ($p$) / Sign |
|---|---:|---:|---:|---:|---:|---:|
| **`A2_Congestion_Thrashing`** *(S5 Verified)* | `34` | **`0.8088`** (**`7.14e-09`**) | **`0.7510`** (`3.12e-07`) | **`82.35%`** (`28/34`, `p=9.8e-5`) / `82.35%` | `[0.921, 0.869]` | **`0.8678`** (`1.27e-10`) / `78.1%` (`84.4%` raw) |
| **`A8_Cascading_Spillover`** *(S5 Verified)* | `38` | **`0.6230`** (**`2.95e-05`**) | **`0.5181`** (`8.63e-04`) | **`78.95%`** (`30/38`, `p=2.4e-4`) / `71.05%` | `[0.755, 0.857]` | **`0.5999`** (`2.85e-04`) / `68.8%` |
| **`A6_Buffer_Cliff_Collapse`** *(S5 Rejected for G domH)* | `60` | **`0.7476`** (**`6.75e-12`**) | **`0.7360`** (`2.08e-11`) | **`78.33%`** (`47/60`, `p=6.1e-6`) / `70.00%` | `[0.632, 0.764]` | **`0.8070`** (`2.42e-08`) / **`87.5%`** |

### Real-World Isotope Pole Inspection (Candid Qualitative Audit)
Geometrically, **all three locked isotope axes replicate strongly across `Qwen3-4B` and `Granite-3.1-2B` in the wild** (`r = 0.62–0.81`, $p < 3 \times 10^{-5}$, `78–82%` centered sign agreement)—including **`A6`**, which had been rejected in Study 5 solely because Granite's Non-CS domain entropy dipped to `0.692`! Inspecting actual top `+` and `-` wild incidents reveals a **mixed semantic picture**:

1. **`A6_Buffer_Cliff_Collapse` (`N = 60`, `r = 0.7476`) — Surprisingly Clean Wild Semantic Split (*Sudden Abrupt Loss-of-Control / Mechanical Cliff* vs. *Slow Queue Backlog / Expiry / Retrospective Drift*):**
   - **Pole `+` (*Abrupt Operational Cliff / Disconnection*):** [`avi_061` AAIB Airbus A319 G-EUPS](https://www.gov.uk/aaib-reports/aaib-investigation-to-airbus-a319-131-g-eups) (**POST**, `+0.62`: AP, A/THR & GPIRS disconnected mid-climb); [`avi_004` AAIB CGT-50 UAS](https://www.gov.uk/aaib-reports/aaib-investigation-to-cagatay-cgt-50-uas-registration-n-slash-a) (`+0.49`: right wing separated mid-flight); [`avi_020` AAIB Rockwell Commander](https://www.gov.uk/aaib-reports/aaib-investigation-to-rockwell-commander-112-tca-n4698w) (`+0.48`: departed controlled flight into incipient spin); [`med_005` FDA MDR Cochlear Implant](https://api.fda.gov/device/event.json?search=mdr_report_key:12447769) (`+0.48`: sudden impedance failure).
   - **Pole `-` (*Cumulative Backlog / Expiry / Latent Erosion*):** [`sre_068` GitLab #23531](https://gitlab.com/gitlab-com/gl-infra/production/-/work_items/23531) (**POST**, `-0.60`: `3.4 million` Sidekiq jobs stuck in concurrency-limit queues); [`med_059` FDA Recall 99676](https://api.fda.gov/device/recall.json?search=cfres_id:222156) (**POST**, `-0.21`: incorrect product expiration dates across 2016–2026); [`sre_023` Wikitech CloudVPS](https://wikitech.wikimedia.org/wiki/Incidents/2023-09-29_CloudVPS_vms_losing_network_connectivity) (`-0.14`: removed `isc-dhcp-client` causing gradual disconnect as IP leases expired); [`med_064` FDA Recall 99778](https://api.fda.gov/device/recall.json?search=cfres_id:222463) (**POST**, `-0.11`: retrospective servicing review finding Impella controllers overdue for firmware/hardware updates).
   - *Note:* Pole `+` leans heavier on `Aviation_Transport` (`pole_industry_entropy = 0.632`), so partial industry-regime correlation remains alongside the genuine sudden-cliff vs. slow-degradation contrast.
2. **`A2_Congestion_Thrashing` (`N = 34`, `r = 0.8088`, `H = [0.921, 0.869]`) — High Cross-Industry Mixing, Partial Semantic Drift:**
   - **Pole `+`:** [`sre_066` GitLab #23494](https://gitlab.com/gitlab-com/gl-infra/production/-/work_items/23494) (**POST**, `+0.46`: excessive concurrent cloning of 200 GB repo driving Gitaly disk exhaustion); [`sre_061` GitLab #23412](https://gitlab.com/gitlab-com/gl-infra/production/-/work_items/23412) (**POST**, `+0.33`: Mimir PVC storage hitting 90% capacity); [`eng_034` NRC EN 57791](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2025/20250630en#en57791) (`+0.39`: radiography crankout contacting hot refinery pipe); [`avi_054` MAIB Lord of the Isles](https://www.gov.uk/maib-reports/uncontrolled-launching-of-fast-rescue-craft-from-lord-of-the-isles-during-a-training-exercise) (**POST**, `+0.50`: uncontrolled rescue craft launch).
   - **Pole `-`:** [`sre_018` Wikitech asw-b2-codfw](https://wikitech.wikimedia.org/wiki/Incidents/2023-01-17_asw-b2-codfw_failure_redux) (`-0.60`: Junos switch bug destabilizing row-B interconnect); [`sre_010` Wikitech Shellbox/Parsoid](https://wikitech.wikimedia.org/wiki/Incidents/2022-07-11_Shellbox_and_parsoid_saturation) (`-0.51`: `0.25 s` debounce shelling out to Lilypond saturating Shellbox); [`sre_007` Wikitech API errors](https://wikitech.wikimedia.org/wiki/Incidents/2022-03-31_api_errors) (`-0.43`: runaway CentralAuth DB queries exhausting `s7`); [`avi_065` MAIB Stena Estrid](https://www.gov.uk/maib-reports/contact-of-the-roll-on-slash-roll-off-passenger-ferry-stena-estrid-with-a-jetty-resulting-in-a-hull-puncture-and-engine-room-flooding) (**POST**, `-0.42`: RoPax ferry jetty contact).
   - *Candid interpretation:* Both models lock tightly onto this axis (`r = 0.809`), separating **software/network request-processing saturation (`-`)** from **physical/storage capacity & mechanical handling incidents (`+`)**, which only partially aligns with Study 5's exact "internal recovery thrashing vs. spatial reshuffling" label.
3. **`A8_Cascading_Spillover` (`N = 38`, `r = 0.6230`, `H = [0.755, 0.857]`) — Geometric Agreement With Diffuse Physical Semantics:**
   - **Pole `+`:** [`med_041` FDA Recall 97607](https://api.fda.gov/device/recall.json?search=cfres_id:216085) (**POST**, `+0.62`: Dexcom G6 Android app bug); [`eng_002` NRC EN 57481](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2024/20241224en#en57481) (`+0.34`: torn Mylar window on beta gauge); [`eng_062` NRC EN 58522](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2026/20261112en#en58522) (**POST**, `+0.32`: rubidium-82 generator leak); [`avi_002` MAIB Tug Biter](https://www.gov.uk/maib-reports/girting-and-capsize-of-tug-biter-with-the-loss-of-two-lives-while-assisting-passenger-vessel-hebridean-princess) (`+0.30`: tug girting and capsize).
   - **Pole `-`:** [`med_051` FDA MDR 16371353](https://api.fda.gov/device/event.json?search=mdr_report_key:16371353) (**POST**, `-0.49`: ventilator sound-abatement foam recall); [`med_054` FDA MDR 19194766](https://api.fda.gov/device/event.json?search=mdr_report_key:19194766) (**POST**, `-0.34`: laparoscope image loss mid-procedure); [`med_024` FDA MDR 12358290](https://api.fda.gov/device/event.json?search=mdr_report_key:12358290) (`-0.32`: ventilator power-off); [`sre_063` GitLab #23463](https://gitlab.com/gitlab-com/gl-infra/production/-/work_items/23463) (**POST**, `-0.27`: four malformed Snowplow messages retrying endlessly and inflating DIP ingestion latency).
   - *Candid interpretation:* Like `A2`, Qwen3 and Granite agree robustly (`r = 0.623, 79.0%` sign agree), separating active physical/environmental breach incidents (`+`) from internal device/pipeline functional dropout (`-`), rather than cleanly reproducing Study 5's continuum-stress vs. discrete-node-rerouting dichotomy.

---

## 7. Audit 5 — Wild "Mendeleev Hole" Scan in the `5D` Residual Subspace ($\mathbf{P}_{A1..A8}^\perp$)

### 7.1 Locked `5D` Residual Replication (`max_orth_err <= 2.50e-16`)

| `5D` Residual View ($\mathbf{P}_{A1..A8}^\perp$, `N = 280`) | Retained Var (`Q / G`) | Canonical Corrs ($r_1 \dots r_5$) | Mean CC | **Procrustes $r$** | Direct `12D` $r$ | `5k`-Perm $p$ | Top Axis `Industry R²` |
|---|---:|---|---:|---:|---:|---:|---:|
| `Raw Industry-Centered P_perp` | `46.86% / 54.00%` | `[0.889, 0.772, 0.697, 0.591, 0.550]` | `0.6999` | **`0.7408`** | `0.6870` | **`2.00e-04`** | **`0.0000`** |
| **`Domain-Whitened P_perp` (Primary)** | **`45.61% / 46.43%`** | `[0.845, 0.739, 0.646, 0.601, 0.450]` | **`0.6561`** | **`0.6607`** | **`0.6271`** | **`2.00e-04`** | **`0.0000`** |

Nearly **half of all real-world postmortem variance inside the locked `12D` Quotient** sits strictly orthogonal to the `8` Study 5 archetype centroids (`46.9% / 54.0%` raw; `45.6% / 46.4%` whitened)—with **zero industry leakage (`industry R² = 0.0000`)** and strong cross-species agreement across all `5` canonical dimensions (`0.450` to `0.845`, `r_proc = 0.6607`, $p = 2.00 \times 10^{-4}$).

### 7.2 Unsupervised Spherical Clustering Sweep (`K = 3..6`) in Domain-Whitened `P_perp`

| `K_clus` | Cross-Species `ARI(Q, G)` | `500`-Perm $p$ | `NMI(Q, G)` | Mean Norm. Industry Entropy $H / \log 4$ | Min Pocket $H / \log 4$ | Pockets Passing Cross-Industry & `Q↔G` Gate |
|---:|---:|---:|---:|---:|---:|---:|
| **`3`** *(Best)* | **`0.1726`** | **`2.00e-03`** | `0.1712` | **`0.9849`** | **`0.9764`** | **`3 / 3`** |
| `4` | `0.1118` | `2.00e-03` | `0.1447` | `0.9743` | `0.9648` | `3 / 4` |
| `5` | `0.1175` | `2.00e-03` | `0.1872` | `0.9673` | `0.9516` | `3 / 5` |
| `6` | `0.0937` | `2.00e-03` | `0.1751` | `0.9704` | `0.9455` | `2 / 6` |

**Candid Structural Takeaway:** Every partition maintains near-maximal `4`-industry mixing (`H = 0.946–0.989`), and `ARI(Q, G)` is statistically significant at every `K` ($p = 2.0 \times 10^{-3}$), **peaking at `K = 3` (`ARI = 0.1726`)**. However, an ARI of `0.17` paired with a `0.66–0.74` Procrustes correlation means the wild `5D` residual is a **high-SNR continuous cross-species mechanical manifold** rather than razor-sharp, isolated discrete islands ("clean periodic table slots").

### 7.3 Top 3 Cross-Industry Candidate "Unnamed Failure Pockets" (`K = 3` in Domain-Whitened `5D P_perp`)

1. **`K3_P1` — *Latent Configuration / Interface Drift & Undetected Silent Deviation* (`N = 106`: `20 SRE / 29 Med / 25 Trans / 32 Eng`; `H = 0.989`, `Q↔G cent cos = 0.920`, `F1 = 0.654`):**
   - *SRE:* [`sre_021` Wikitech page-undelete stream](https://wikitech.wikimedia.org/wiki/Incidents/2023-02-07_mediawiki.page-undelete_event_stream) (`cos = 0.93`, `Q✓ G✓`): `"We are not aware of all consumers of this stream. No one noticed this change for over 3 months."`
   - *MedDevice:* [`med_032` FDA Recall 95411](https://api.fda.gov/device/recall.json?search=cfres_id:210151) (`cos = 0.86`, `Q✓ G✓`): XERO medical imaging viewer software defect misplacing localizer lines on non-square pixel spacing.
   - *Transport:* [`avi_030` AAIB Airbus A320 G-UZEF](https://www.gov.uk/aaib-reports/aaib-investigation-to-airbus-a320-251n-g-uzef) (`cos = 0.88`, `Q✓ G✗`): `"The crew left the ditching pushbutton selected when re-configuring the aircraft from the de-icing checklist... the aircraft did not pressurise."`
   - *Energy:* [`eng_004` NRC EN 57599](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2025/20250107en#en57599) (`cos = 0.93`, `Q✓ G✓`): Part 21 interim deviation report for Generation 3 quick-disconnect connectors shipped with missing pin connection.
   - *(Note: automated TF-IDF keywords `act, insulin, 301, fear` reflect FDA statutory phrasing inside a subset of MedDevice records rather than the cross-industry mechanism shared by the 4 exemplars above.)*

2. **`K3_P2` — *Acute Physical / Regional Operational Disruption & External Shock* (`N = 88`: `22 SRE / 16 Med / 26 Trans / 24 Eng`; `H = 0.989`, `Q↔G cent cos = 0.794`, `F1 = 0.530`):**
   - *SRE:* [`sre_046` GCP us-west1](https://status.cloud.google.com/incidents/utF3FMFdQfwBzJcGG6vf) (**POST**, `cos = 0.93`, `Q✓ G✓`): Multi-product regional timeouts, provisioning failures, and elevated latency across `us-west1`.
   - *MedDevice:* [`med_041` FDA Recall 97607](https://api.fda.gov/device/recall.json?search=cfres_id:216085) (**POST**, `cos = 0.84`, `Q✓ G✓`): Dexcom G6 Android CGM app v1.15.0 operational defect.
   - *Transport:* [`avi_041` MAIB Crystal Stream](https://www.gov.uk/maib-reports/grounding-and-subsequent-loss-of-the-fishing-vessel-crystal-stream-lh-147) (`cos = 0.81`, `Q✓ G✗`): Prawn trawler struck underwater obstruction in Loch Fyne and was intentionally beached.
   - *Energy:* [`eng_015` NRC EN 57613](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2025/20250318en#en57613) (`cos = 0.82`, `Q✓ G✓`): Agreement State report of physical impact damage to a portable Troxler nuclear gauge.

3. **`K3_P3` — *Dependency Removal / Abrupt Control-Loop & Support-System Loss* (`N = 86`: `28 SRE / 25 Med / 19 Trans / 14 Eng`; `H = 0.976`, `Q↔G cent cos = 0.747`, `F1 = 0.520`):**
   - *SRE:* [`sre_023` Wikitech CloudVPS](https://wikitech.wikimedia.org/wiki/Incidents/2023-09-29_CloudVPS_vms_losing_network_connectivity) (`cos = 0.85`, `Q✓ G✗`): Package cleanup removed `isc-dhcp-client`, cutting network connectivity across bullseye VMs as DHCP leases expired.
   - *MedDevice:* [`med_036` FDA Recall 95416](https://api.fda.gov/device/recall.json?search=cfres_id:210203) (`cos = 0.90`, `Q✓ G✓`): A1CNow+ HbA1c diagnostic system cartridge/strip readout failures.
   - *Transport:* [`avi_042` AAIB Robinson R66 G-WBRN](https://www.gov.uk/aaib-reports/aaib-investigation-to-robinson-r66-g-wbrn) (`cos = 0.88`, `Q✓ G✓`): Helicopter entered IMC after departure; autopilot disengaged and pilot lost control.
   - *Energy:* [`eng_030` NRC EN 57763](https://www.nrc.gov/documents-reports/document-collections/events-reports-associated-with/event-notification-reports/2025/20250617en#en57763) (`cos = 0.93`, `Q✓ G✓`): Grand Gulf Nuclear Station manual reactor scram from degraded condenser vacuum after losing circulating water pump `'A'`.

---

## 8. Scientific Synthesis & Revised Campaign Implications

This wild stress test sharpens—and materially revises—the roadmap from [`RESULTS_DISCOVERY_PROBE.md`](RESULTS_DISCOVERY_PROBE.md):

1. **Crisis Geometry Is Real, Post-Cutoff, and Brand-Invariant (Strong Go for Wild Indexing & Subspace Mapping):** Both `Qwen3-4B` and `Granite-3.1-2B` project messy, jargon-heavy real-world incidents into the locked `12D` Quotient (`r_proc = 0.774`), `6D` Quantum subspace (`r_proc = 0.751`), locked isotope axes (`A2/A8/A6` `r = 0.62–0.81`), and `5D` orthogonal residual (`r_proc = 0.661` whitened, `industry R² = 0.0000`) with **zero post-cutoff memorization penalty** (`Δr_proc = -0.0015`) and **`0.960` invariance to entity masking**.
2. **Zero-Shot `v1.1` / `6D M_rem` Remedy Scoring Does NOT Generalize to Wild Action Bullets (No-Go Without Wild Remedy Adaptation):** The cleanest falsification of this study is Audit 3 (`44.4%` on `36` real pairs, `50.0%` on `24` length-balanced pairs, `55.9%–57.0%` null on `93` matched placebos; empirical wild `M_post` orthogonal to Study 5's `M_post` at `cos = 0.014–0.038`). For **Campaign #4 (Biomimetic Remedy Synthesis)**, this is an essential warning: a bilinear counter-torque law fit on stylized `stabilize` vs. `backfire` sentences cannot be deployed zero-shot to audit real postmortem action items (`structural fix` vs. `process/SOP theater`). Distinguishing real structural engineering fixes from governance theater in the wild requires either **(a)** training/calibrating on authentic paired wild intervention outcomes (including actual *harmful/backfiring* mitigations, not only benign recalls/notices) or **(b)** evaluating counterfactual full-narrative continuations rather than terse single-clause action bullets.
3. **Campaign #1 (Wild-Corpus Mendeleev Mapping) Moves Up in Priority—With Continuous Coordinates:** Nearly `50%` of wild Quotient variance lives inside the `5D` residual $\mathbf{P}_{A1..A8}^\perp$ with `r_proc = 0.66–0.74` and `industry R² = 0.0000`, while `6D` alone collapses unrelated incidents into false-positive twins (`Audit 2`). Scaling to `>= 2,000` authentic incidents using **full `12D` + `5D` continuous coordinates** (and combining `S_grad` contraction with wild-fitted—not Study 5-transferred—trajectory curl `J_curl`) is the clearest path to discovering genuine unnamed cross-industry failure regimes (such as `K3_P1`'s *Silent Latent Configuration/Interface Drift*).

---

## 9. Reproducibility & Artifact Map

- **Stage 1 ETL Module & CLI:** [`src/neural_mri/system_atlas/wild_corpus_etl.py`](src/neural_mri/system_atlas/wild_corpus_etl.py) · `.venv/bin/python scripts/fetch_wild_postmortems.py --per-industry 70 --per-industry-post 30 --seed 42`
- **Stage 2 Isolated Harvest Module & CLI:** [`src/neural_mri/system_atlas/wild_harvest.py`](src/neural_mri/system_atlas/wild_harvest.py) · `.venv/bin/python scripts/harvest_wild_postmortems.py --memory-limit-gb 14.0 --seed 42`
- **Stage 3 Zero-PyTorch Analysis Module & CLI:** [`src/neural_mri/system_atlas/wild_postmortems.py`](src/neural_mri/system_atlas/wild_postmortems.py) · `.venv/bin/python scripts/run_wild_postmortem_analysis.py --seed 42 --n-perm 5000`
- **Regression, Provenance, Zero-Torch & Bitwise-Determinism Suite:** `.venv/bin/pytest -v tests/test_wild_postmortems.py`
- **Generated Artifacts (`artifacts/wild_postmortem_atlas/`):**
  - [`archive_discovery_probe.sha256`](artifacts/wild_postmortem_atlas/archive_discovery_probe.sha256) (12th SHA-256 manifest, `7` Discovery Probe files; `12 / 12` manifests = `996` files intact)
  - [`wild_corpus.jsonl`](artifacts/wild_postmortem_atlas/wild_corpus.jsonl) & [`wild_corpus_audit.json`](artifacts/wild_postmortem_atlas/wild_corpus_audit.json)
  - [`wild_harvest_summary.json`](artifacts/wild_postmortem_atlas/wild_harvest_summary.json) + `activations_{qwen,granite}/wild_states.npz`
  - [`wild_analysis_summary.json`](artifacts/wild_postmortem_atlas/wild_analysis_summary.json) & [`memory_wild_analysis.json`](artifacts/wild_postmortem_atlas/memory_wild_analysis.json)
  - [`wild_cross_industry_twins.json`](artifacts/wild_postmortem_atlas/wild_cross_industry_twins.json)
  - [`wild_remedy_audit.json`](artifacts/wild_postmortem_atlas/wild_remedy_audit.json)
  - [`wild_mendeleev_holes.json`](artifacts/wild_postmortem_atlas/wild_mendeleev_holes.json)
  - [`fig_wild_postmortems.svg`](artifacts/wild_postmortem_atlas/fig_wild_postmortems.svg)
