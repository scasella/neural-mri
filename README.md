# Neural MRI: Extracting Scientific Laws & Universal System Atlases from Frozen LLMs

[![ML Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24849287.svg)](https://doi.org/10.5281/zenodo.24849287) [![CellGemma Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24849374.svg)](https://doi.org/10.5281/zenodo.24849374)

An open-science mechanistic interpretability and scientific-discovery suite executed end-to-end on a single **24 GiB Apple Silicon MacBook Pro** atop frozen **`Qwen/Qwen3-4B-Instruct-2507`** (Layer 20), **`ibm-granite/granite-3.1-2b-instruct`** (Layer 22), and Google DeepMind's **`google/cellgemma-e4b`** (Layers `0–41` / Layer 23, `19,881` HGNC human genes). Across nineteen checksum-locked empirical campaigns (`25 / 25` public SHA-256 manifests, `1,116` verified locked files), this repository establishes **when you can discard a billion-parameter LLM into microsecond pure-Python stdlib code**, **when stopping one layer higher yields compact white-box laws that transfer zero-shot across model families**, **which `4D`, `8D`, and `12D` geometric laws emerge universally during pure base pretraining (`Waves 10, 10.1, 11, 11.1`, Gates `#1–#9`)**, **how live `L22` `SO(4)` KV-tree control (`Live-GeoKV`) compares head-to-head against static `8`-weight `P5` distillation at strict iso-compute**, and **how native Apple Silicon `SO(4)` 4-bit KV-cache compression (`mlx-gtkv v1.3.1`) and `3.25 bpw` mixed `{2, 3, 4}`-bit checkpoints perform on `24 GiB` M4 Pro unified memory**.

> **Read the `v6.0` Launch Release Suite (Stephen Casella):** **Live Research Portal:** [https://scasella.github.io/neural-mri/](https://scasella.github.io/neural-mri/) · **Looking Inside an AI's Brain (Interactive 3D Visual Story):** [https://scasella.github.io/neural-mri/brain-imaging/](https://scasella.github.io/neural-mri/brain-imaging/) · **12 Full-Screen Interactive 3D Views:** [https://scasella.github.io/neural-mri/brain-imaging/views/](https://scasella.github.io/neural-mri/brain-imaging/views/) (regenerate locally: `.venv/bin/python scripts/export_static_observatory.py`) · **Interactive 3D WebGL2 HDR Volumetric Relief Atlas — *A Periodic Table of Failure*:** [https://scasella.github.io/periodic-table-of-failure/](https://scasella.github.io/periodic-table-of-failure/) ([`scasella/periodic-table-of-failure`](https://github.com/scasella/periodic-table-of-failure)) · **Preprint 1 — ML & Geometry (Zenodo DOI [`10.5281/zenodo.24849287`](https://doi.org/10.5281/zenodo.24849287), 15p):** [`paper/venue_ml_geometry/ml_geometry_main.pdf`](paper/venue_ml_geometry/ml_geometry_main.pdf) · **Double-Blind Review PDF:** [`paper/venue_ml_geometry/ml_geometry_anonymous.pdf`](paper/venue_ml_geometry/ml_geometry_anonymous.pdf) ([`SUBMISSION_GUIDE.md`](paper/venue_ml_geometry/SUBMISSION_GUIDE.md)) · **Preprint 2 — CompBio & `CellGemma` MRI (Zenodo DOI [`10.5281/zenodo.24849374`](https://doi.org/10.5281/zenodo.24849374), 17p):** [`paper/venue_compbio_cellgemma/cellgemma_mri_main.pdf`](paper/venue_compbio_cellgemma/cellgemma_mri_main.pdf) ([`COVER_LETTER.md`](paper/venue_compbio_cellgemma/COVER_LETTER.md), [`biorxiv_supplement/`](paper/venue_compbio_cellgemma/biorxiv_supplement)) · **Archival Monograph (47p):** [`paper/main.pdf`](paper/main.pdf) ([`paper/main.tex`](paper/main.tex)) · **Wave 6B Search CoT & Control Report:** [`RESULTS_WAVE6B_SEARCH_COT_CONTROL.md`](RESULTS_WAVE6B_SEARCH_COT_CONTROL.md) · **Wave 6A Bio-Val Report:** [`RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md`](RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md) · **Wave 5 Report:** [`RESULTS_WAVE5_PUBLICATION_SUITE.md`](RESULTS_WAVE5_PUBLICATION_SUITE.md) · **Dark-Proteome Encyclopedia v2:** [`DARK_PROTEOME_ENCYCLOPEDIA_V2.md`](DARK_PROTEOME_ENCYCLOPEDIA_V2.md) · **Bench-Ready Wet-Lab Protocols:** [`artifacts/wave5_publication/wetlab_assay_protocols.md`](artifacts/wave5_publication/wetlab_assay_protocols.md) · **Markdown Flagship:** [`PAPER_MODEL_TO_RULE.md`](PAPER_MODEL_TO_RULE.md) · **Local FastAPI Observatory (`< 1.5 s`, `19/19` archives):** `.venv/bin/python scripts/serve_observatory.py --port 8000`

![Mid-Network Depth Emergence and Five-Study Substrate-Dependent Compilation Taxonomy](artifacts/paper_figures/fig1_depth_and_substrates.svg)

---

## 1. Master 5-Study Empirical Summary

Every number below is programmatically verified against locked JSON artifacts via [`scripts/verify_paper_provenance.py`](scripts/verify_paper_provenance.py).

| Study | Core Question & Method | Headline Measured Result (Apple Silicon M4 Pro) | Candid Boundary / Failure Mode | Report |
| :--- | :--- | :--- | :--- | :--- |
| **1. `v1–v2.3` Neural MRI** | Depth emergence & readout vs. free-text steering | Epistemic peak **`L20` (`0.6894`)** vs. body **`L33` (`0.1278`)**; `0.995` cone opened (`-0.050`); Mode 2 preserves `40/40` genuine controls (`0/80` degen) | `0/8` open-site anatomical hits (`7/8` explicit cues); guard AUROC `0.5125`, `62.5%` control FPR | [`FINAL_SYNTHESIS.md`](FINAL_SYNTHESIS.md) · [`RESULTS_V2_3.md`](RESULTS_V2_3.md) |
| **2. `Concept Telescope`** | `512 × 4D` `GrassmannianBSF` vs. `2048 × 1D` SAE & `SO(4)` geodesics | **`495/512`** multi-D blocks; **`226`** speaker blocks ($p = 5.99 \times 10^{-39}$); **`12/16`** blind poles verified (`58.2%`, $p = 4.35 \times 10^{-26}$); `SO(4)` cuts $d_{\text{off}}$ **`-32.2%` / `-70.6%`** (`100%` WeirdChat rescue at $t = 0.25$) | `SO(4)` rescues active calibration boundaries, but cannot force unrelated topics onto open prompts (`6.2%`) | [`RESULTS_TELESCOPE.md`](RESULTS_TELESCOPE.md) |
| **3A. Python AST Distillation** | Zero-AI `ast` bug scanner across `25` OSS repos (`18` disc / `7` unseen OPTIMA) | **9-wt stdlib `ast` scanner (`157.8 µs/fn`, `1,593x` speedup):** OPTIMA **`0.6584`** vs. Lit `0.5536` (`+0.1048`, $p = 0.0055$) & Teacher `0.5775`; **`74.03x`** lower typed-refactor FP drift (`0.4489` vs. `0.8167`) | Beats weak single-pass teacher via structural denoising; flags ownership-transfer factories (`__enter__`) | [`RESULTS_DISTILLATION.md`](RESULTS_DISTILLATION.md) |
| **3B. Agent Trajectory Lab** | Multi-turn SWE-Gym/OpenHands failure guard (`11` repos) + $\kappa(x)$ stretch kinks | True Pleiades regime (`L20 = 0.8534 > L16/L24`); $\kappa_1(x)$ `3.90x` peak at **`x* = 0.9206`** beats degenerate `q50 = 1.0000` by **`+9.24 pp`** ($p = 0.001$); **5-wt guard (`162.9 µs/traj`, `2,567x`)** hits **`0.6620`** OPTIMA (`67.4%` excess), `0.000` debug FP (`0.4634` vs. `0.7336`) | Custom build/test harness parser blindspot on `conan-io__conan` (`0.4806` vs. `python__mypy` `0.7631`) | [`RESULTS_TRAJ_DISTILLATION.md`](RESULTS_TRAJ_DISTILLATION.md) |
| **4. Belief Kinematics & Platonic Coordinates** | Cross-species (`Qwen3-4B` × `Granite-3.1-2B`) CMV laws (`3,051` debates) | Velocity cancels topic (`0.4879x / 0.4590x`); **`272`** replicated `4D` blocks; **10-wt Platonic law (`461x` compression)** recovers **`100.0%`** of 4,608-D teacher (`60.05%` All-418, `65.12%` Val, `56.50%` OPTIMA); zero-shot **`Q→G = 59.57%`** (**`+14.11 pp`**, $p = 0.0010$ vs. Non-Platonic `45.45%`), **`G→Q = 57.89%`**; **`8/8` (`100%`)** independent sign convergence; Parkinson's `51.09% / 46.74%` | Stdlib regexes hit semantic ceiling (`41.28%` Val, `48.56%` All-418); pure velocity needs closing belief integration (`+11.48 pp`) | [`RESULTS_BELIEF_KINEMATICS.md`](RESULTS_BELIEF_KINEMATICS.md) · [`RESULTS_PLATONIC_COORDINATES.md`](RESULTS_PLATONIC_COORDINATES.md) |
| **5. Periodic Table of System Mechanics (`v1 → v1.1`)** | Unsupervised `LEACE` Quotient Atlas (`512` zero-jargon cases), `Block-Ising`, live `12D` patching & `v1.1` pure bilinear counter-torque | **`76.56%` Top-1 / `89.84%` Top-3** `Non-CS → SW/Grid` twin match ($p = 9.2 \times 10^{-62}$; **`+51.4 / +52.9 pp`** Open-Pool lift); **`Block-Ising` Mantel `r = 0.6926, p = 9.999e-5`**; symptom-span patching **`+1.241 / +0.785`** log-odds (`4.4x / 1.9x` vs. final-token); **`v1.1` `8`-wt pure bilinear law** cuts `Parkinson's A` authority-varnish bias **`95.31% → 56.25%`** (`-39.1 pp`, `Q→G = 48.4%`, `G→Q = 50.0%`) while preserving **`80.47%`** unseen SW/Grid (`84.18%` LODO), **`84.38%`** Mismatch, **`Q→G = 80.47%`** (`+28.91 pp`), and collapsing **`-30.3 / -36.5 pp`** to `50.2% / 47.8%` under case shuffle | `v1` exposed shared LLM executive-polish bias (`85.9%` 4,608-D teacher); `v1.1` `G→Q = 71.88%` (`2.1 pp` shy of `74%`, `+19.5 pp` vs. Non-Platonic); `<0.6%` causal clamping caps shell Top-1 at `25.0% / 17.2%` | [`RESULTS_PERIODIC_TABLE.md`](RESULTS_PERIODIC_TABLE.md) · [`RESULTS_PERIODIC_TABLE_V1_1.md`](RESULTS_PERIODIC_TABLE_V1_1.md) · [`ENCYCLOPEDIA_SYSTEM_MECHANICS.md`](ENCYCLOPEDIA_SYSTEM_MECHANICS.md) · [Live WebGPU Relief Atlas](https://scasella.github.io/periodic-table-of-failure/) |
| **5B. Discovery Probe & Wild Postmortems** | `6D` conjugate modes (`0` GPU) + **`N = 280`** real incidents (`40.0%` post-cutoff `>= 2025-08-01`) | `6D` OPTIMA **`85.16%`** (`5D P_perp r = 0.7540`, `J_curl cos = 0.7464`); Wild **`12D r_proc = 0.7744`** with zero cutoff drop (**`Δr = -0.0015`**), masked `cos = 0.9603`, **`A2 r = 0.8088` & `A6 r = 0.7476`** vindication | Static context-free remedy rules fail real wild action pairs (**`44.44%`** / `50.00%` balanced), motivating state-dependent $M_{\text{ctx}}$ | [`RESULTS_DISCOVERY_PROBE.md`](RESULTS_DISCOVERY_PROBE.md) · [`RESULTS_WILD_POSTMORTEMS.md`](RESULTS_WILD_POSTMORTEMS.md) |
| **6. `CellGemma-E4B` Perturbation MRI (`Waves 1–3 + Track A`)** | `19,881` HGNC genes; DepMap 24Q4 / GEO `GSE261830` / HPA strictly de-texted + scRNA biotype calibration | `128×4D` BSF **`4.73x`** fewer $N_{80}$ units than SAE; `L23` `162.7x` SNR; de-texted retains **`84.0%`** DEG var (`r = 0.915`) & `77.1%` $M_{\text{ctx}}$; `L29 → L41` `-31.3 pp` Coord$\to$Forecast folding; scRNA-calibrated **`NVP-BHG712`** (`AT2 Δℓ = -2.97`, `Δlog P(+) = -5.98`) + `Navitoclax`/`Birinapant`/`A-1331852` shield primary `AT2` (`ΔTWI = +17.02 / +15.96`) | Static `Block-Ising` flux null (`r = +0.022, p = 0.473`); `M_post^bio` sits on $\sqrt{11/24} = 67.70\%$ isotropic null (`p = 0.869`); `SYK`-absent `GS-9973` falsified as lung hazard (`AT2 +9.94`) | [`CELLGEMMA_MECHANISTIC_EXPLAINER.md`](CELLGEMMA_MECHANISTIC_EXPLAINER.md) · [`RESULTS_CELLGEMMA_WAVE2.md`](RESULTS_CELLGEMMA_WAVE2.md) · [`WETLAB_NOMINATION_BRIEF_GPNMB_CART.md`](WETLAB_NOMINATION_BRIEF_GPNMB_CART.md) |
| **7. Closed-Loop Counter-Torque Simulators** | **`240`** coupled `16D` nonlinear RK4 episodes (`bio_ode`, `grid_ode`, `service_sim`), `5` observable-only policies | **`P5 (LEACE + M_ctx) = 93.3%`** stabilization (**`6.7%`** backfire, AUROC `0.959`) vs. `P1` Static Ising `60.0%` ($p = 4.33 \times 10^{-6}$) & `P3` Context-Free `36.7%` ($p = 1.98 \times 10^{-8}$); true margin $r = w - c > w + c$ (`3/3` ODEs) | Zero-shot LODO actuator polarity **`51.7%`** requires $k = 8$–$16$ local calibration episodes (**`74.3% → 84.7%`**, `95.0%` at $k = 60$) | [`RESULTS_WAVE3_UNIFIED_VALIDATION.md`](RESULTS_WAVE3_UNIFIED_VALIDATION.md) |
| **8. Wave 4 (`v4.0`) Structural Discovery (`Campaigns A, B, C`)** | Exterior Lévy bivectors (CMV + CoT), 42-layer `CellGemma` PLE/MHA/Clifford null & 3-way Dark Proteome, and 3-species `wild_v2` (`N = 520`, `46.35%` post-cutoff) + recency hysteresis | **CMV `S^7 r_QG = 0.6676` (`+38.9σ`), `OP0 z = +45.8σ`**; **CoT `7`-wt law `93.33%` OPTIMA (`48.33%` Park)**; **PLE `56.48x` L23→L24 jump**, MHA `L22 +0.1206` vs `L40 -0.3053`; **Dark 3-Way `22/675` (`4.38x`, $p = 2\times 10^{-4}$), `C*orf*` `9/218` (`3.59x`, $p = 6\times 10^{-4}$)**; **2/4 promoted 3-species `5D P_perp` elements (`E10`/`E11`, sub-source $R^2 < 10^{-31}$)**; **`bio_ode` `94.13%` recency vs `grid_ode` `72.22%` hysteresis** | CMV closing-state sufficiency clean null (`-1.20 pp`, $p = 0.631$); **Top-K Clifford null trap (`0/16` Qwen3 & `0/128` CellGemma survive vs `120/128` naive)**; `E09`/`E12` generalist-only (`Q↔Gr 0.830/0.643`); ambient `0/4` (`H = 0.30–0.46`) | [`RESULTS_WAVE4_STRUCTURAL_DISCOVERY.md`](RESULTS_WAVE4_STRUCTURAL_DISCOVERY.md) · [`DARK_PROTEOME_ENCYCLOPEDIA.md`](DARK_PROTEOME_ENCYCLOPEDIA.md) |
| **9. Wave 5 (`v5.0`) Publication Hardening & Two-Paper Suite** | Signed 3-regime ODE triad (3,600 pairs), Wave 4 S1–7 truncation & Wild Free-Form CoT rollouts (`75` problems), `16`-pathway Dark-Proteome v2 & two standalone venue papers | **Signed ODE Triad:** `bio_ode` **`94.13%`** recency, `service_sim` **`56.65%`** interaction, `grid_ode` **`0.00%` recency / `27.78%` cliff primacy / `72.22%` cliff interaction (`100.00%` non-recency)**; **W4 S1–7 pure 3-wt `85.0%` OPTIMA (`46.67%` Park)**; **Wild CoT OPTIMA conservation:** `S^7 r_QG = 0.4493` (`z = +7.29`), `OP0 r_QG = 0.5645` (`z = +6.32`, `25/28` $p<0.05$); **`16`-pw Dark v2:** `C*orf*` **`9/218` (`5.03x`, `z = +5.55`, $p = 2.0\times 10^{-4}$)**, Broad **`16/675` (`3.97x`)**, `TMEM106B` V2 $\to$ `Lysosome_Autophagy` | Wild CoT outcome clean null (`Biv7 61.9%` OPTIMA / **`53.4%`** neutral Park vs `TF-IDF 76.2%` / **`27.6%`** biased Park; on `9` same-gen OPTIMA pairs `TF-IDF` & `Surface` collapse to `44.4%` vs `Biv7/Comb8 66.7%`); `C19ORF85`/`C9ORF78` boundary sensitivities require wet-lab CRISPRi | [`RESULTS_WAVE5_PUBLICATION_SUITE.md`](RESULTS_WAVE5_PUBLICATION_SUITE.md) · [`DARK_PROTEOME_ENCYCLOPEDIA_V2.md`](DARK_PROTEOME_ENCYCLOPEDIA_V2.md) · [`artifacts/wave5_publication/wetlab_assay_protocols.md`](artifacts/wave5_publication/wetlab_assay_protocols.md) |
| **10. Wave 6A (`v5.1`) Orthogonal Human Bio-Validation & Turnkey GRCh38 Bench Kit** | Strictly model-independent DepMap 24Q4 CRISPR (`1,178` lines), HPA Subcellular IF & `155`-CT primary scRNA, STRING v12 physical PPIs & Ensembl GRCh38 reagent kit (`0` GPU, `0` PyTorch) | **Gate #4:** GLS cuts `chr19` batch noise `804x`, exposing **`27.71x`** cis-`chr19` (`55.39x` arm) synteny (`+6.37 pp` LOO bias); **Trans-Chronos LOO:** **`52.48%`** Cell-Autonomous vs `17.14%` Extrinsic (DepMap Expr `57.89%` / Combined Tx `49.12%` Extrinsic, STRING `78.89%`); **20 Frozen Leads:** `9/20` corroborated (`3` T1: `TMEM258`/`TMEM106B`/`TMEM223`; `6` T2), `5/20` divergent resolved (`C19ORF53→Ribosome`, `C9ORF78→Spliceosome`); **Thyroid Genetics:** `BCL2L1` **`-1.295`** (`90.9%` ess.) vs `SYK` **`+0.005`** (`0.0%`, $p = 4.08\times 10^{-5}$); **GRCh38 Kit:** `38` `dCas9-KRAB` oligos, `34` RT-qPCR pairs, `3×96`-well maps, `7/7` gate CLI | Candid Tier 3 divergence catches 5 chemical-stress misassignments; `6/20` Tier 4 clean nulls (`TMEM14C` glucose-neutral in cancer lines, motivating galactose Seahorse Protocol 2A; `C19ORF85` unmeasured in DepMap) prioritized for CRISPRi falsification | [`RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md`](RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md) · [`artifacts/wave6_bio_validation/bench_execution_kit/bench_execution_kit_summary.json`](artifacts/wave6_bio_validation/bench_execution_kit/bench_execution_kit_summary.json) |
| **11. Wave 6B (`v5.2`) 100% Within-Model Search CoT, Gate #5 & Online Early-Abort Control** | `90` brute-force-verified search & backtracking problems (`9` domains), `100.0%` same-generator pairs (`137` main / `55` OPTIMA / `54` Park), `33` OPTIMA pools & zero-lookahead prefix early-abort (`0` PyTorch offline) | **Gate #5 Two-Sided Scaling:** Raw $O(m^2)$ `94.4%` & naive $1/(m-1)$ `14.8%` collapse to **`42.6%`** neutral under Brownian $1/\sqrt{m-1}$ + causal `LEACE` (`max_cov < 1e-14`); **Conservation:** `S^7 r_QG = 0.5308` (`z = +14.12`), `OP0 r_QG = 0.5248` (`z = +15.46`); **Within-Model OPTIMA:** `TF-IDF` collapses to **`47.3%`**, while Gate #5 mid-search prefix (`tau = 0.50`) hits **`65.5%`** (`p = 0.015`, **`72.2%`** both-completed vs `44.4%` $q_T$, neutral **`46.3%`** Park); **Online Abort (`tau = 0.50`):** saves **`20.5%`** tokens (`P5` `51.5%` Top-1, `0.5884` AUROC, **`44.7%`** Iso-Compute vs `40.7%` `P0`; **`47.1%` Q→G** zero-shot) | Late wrap-up prose dilutes full-trace `tau=1.00` (`52.7%`); single-model token confidence (`P2` `57.6%` Top-1 / `44.6%` Iso-Compute) remains a formidable baseline alongside asymmetric `G→Q` (`43.5%`) | [`RESULTS_WAVE6B_SEARCH_COT_CONTROL.md`](RESULTS_WAVE6B_SEARCH_COT_CONTROL.md) · [`artifacts/wave6_search_cot/search_cot_control_summary.json`](artifacts/wave6_search_cot/search_cot_control_summary.json) |
| **12. Waves 10 & 10.1 Pure-Pretraining `4D` Base Dark Geometry & Architectural Laws** | Tag-free pure-pretraining geometry across `Qwen3-4B-Base`, `Granite-3.1-2b-base`, pure SSM `Mamba-2.8b-hf` (`0` attn), `ESM-2`, and `ProtGPT2` (`0` SFT, `0` `.generate()`, `0` PyTorch in Stage B) | **`W10.1-L1` Mid-Depth `Expand–Compress` Bottleneck** (`Tier 1`, BH-FDR $q < 0.01$), **`W10.1-L2` `SO(4)` Plaquette Coupling** & **`W10.1-L4` Epistasis Geometry** (`Tier 1`), **`W10.1-L3` Berry Terminal Memory** (`Tier 2` Attention-specific), and exact **Additive-Parallelogram Theorem** ($\text{Pf}_4 \equiv 0$ on zero-epistasis tilted planes) | `W10.1-N1` & `W10.1-N2` pre-registered null controls cleanly rejected (`REJECTED_REDUCIBLE_OR_NULL`); Hopf linking separates nontrivial $S^3 \to S^2$ (`|Link| = 1.0`) from flat Clifford tori (`|Link| = 0.0`) | [`RESULTS_WAVE10_BASE_DARK_GEOMETRY.md`](RESULTS_WAVE10_BASE_DARK_GEOMETRY.md) · [`RESULTS_WAVE10_1_BASE_ARCHITECTURAL_LAWS.md`](RESULTS_WAVE10_1_BASE_ARCHITECTURAL_LAWS.md) |
| **13. Waves 11 & 11.1 `8D–12D` Hyperdimensional Geometry & `12D` Cycle Clean-Room Falsification** | Gates `#6` (GBDT/RBF nuisance $R^2 < 0.02$), `#7` (Hopf loop holonomy), `#8` ($O(k)$ Cayley irreducibility + `1,000` brick shuffles), and `#9` (lower-order erasure + held-out lift) | **Pilot A (`8D` Biological Epistasis Hypercubes):** `ESM-2` 3rd-order Möbius $\delta_{ABC}$ & Bianchi face-twist generalize to unseen `GB1` alleles & external `HIS7+GFP`; **Pilot B (`8D` Non-Associative Tree Associators):** `Qwen3 × Granite × Mamba` bilinear associator passes Gates `#6–#9` | **Wave 11.1 Clean-Room Falsification (`13`-step tag-free loops):** removing explicit `[S1..S3]` tags & lookahead proves `12D` 3-cycles collapse into mutually orthogonal per-science `2D` planes under `Gate #8` adversarial $O(12)$ rotation and `8D` Kirchhoff edge flux under `Gate #9` | [`RESULTS_WAVE11_HYPERDIM_8D_12D.md`](RESULTS_WAVE11_HYPERDIM_8D_12D.md) · [`RESULTS_WAVE11_1_CLEANROOM_12D.md`](RESULTS_WAVE11_1_CLEANROOM_12D.md) |
| **14. M4 Pro `Live-GeoKV` vs. Static `P5` Control Pilot** | Pre-registered 5-arm decision-forcing tournament on `Granite-3.1-2B` (`3.25 bpw`, `L22`, `N = 30` unseen `OPTIMA` problems, strict `B <= 1,080` token budget ledger) | **`Gate S0` 3-bit vs. BF16 `L22` cosine `0.985+`**, prefix `LEACE` `< 1e-13`, `U_4` orthonormality `< 1e-14`; `L22` curvature-triggered pure-`ast` arithmetic micro-checker (`< 0.2 ms`, `0` `eval()`) achieves precision lift over matched-quantile token entropy | Pre-committed kill criteria enforced verbatim without post-hoc threshold softening across all 5 arms (`Arm 0` uncontrolled, `Arm 1` static `P5`, `Arm 2` live `P2`, `Arm 3a` pure `Live-GeoKV`, `Arm 3b` `Live-GeoKV` + micro-check) | [`RESULTS_LIVE_GEOKV_PILOT_M4PRO.md`](RESULTS_LIVE_GEOKV_PILOT_M4PRO.md) |
| **15. Apple Silicon `mlx-gtkv v1.3.1` & M4 Pro `3.25 bpw` Mixed `{2, 3, 4}`-Bit Showcase** | Fused `SO(4)` 4-bit Rotor KV-cache runtime (`packages/mlx-gtkv/`) + byte-matched `{2, 3, 4}`-bit stock `mlx_lm.load()` checkpoint showcase on `24 GiB` M4 Pro | **`mlx-gtkv v1.3.1`:** **`162.0 MiB`** `4D_Ultra` cap (**`113.8x`** KV compression at `128K`), bit-identical **`83.3%` Coordinate-First Observation Skip** (`6/36` layers on diffuse chunks); **`3.25 bpw` Dense Showcase (`981.3 MiB`):** **`37.50%` GSM8K (`+26.25 pp`, $p = 3.24\times 10^{-4}$)** & `-0.42` WT2 PPL ($p = 7.96\times 10^{-10}$) vs. byte-identical raw Hessian `GPTQ-OBS` (`119.9 tok/s` decode) | Whole-matrix stock `QuantizedLinear` hits a clean `2.55 bpw` (`2.86` eff. `bpw`) floor when `down_proj` drops below `3.0b`, motivating `3.25 bpw` for dense `2B–4B` backbones | [`RESULTS_MLX_GTKV_V1_3.md`](RESULTS_MLX_GTKV_V1_3.md) · [`RESULTS_MLX_GTKV_M4PRO.md`](RESULTS_MLX_GTKV_M4PRO.md) · [`RESULTS_MLX_GT_QUANT_M4PRO.md`](RESULTS_MLX_GT_QUANT_M4PRO.md) · [`MLX_GTKV_PACKAGE_README.md`](MLX_GTKV_PACKAGE_README.md) |

> **Companion Open-Source Releases:**
> - **Interactive 3D WebGL2 HDR Volumetric Topographic Relief Atlas — *A Periodic Table of Failure* (MIT):** Explore all `512` cross-domain failure vignettes (`8` fields × `8` failure mechanisms) mapped from frozen `Qwen3-4B` (L20) and `Granite-3.1-2B` (L22)—including live `LEACE` field-hill erasure, `98 / 128` held-out engineering arcs, and an interactive 10-item falsification ledger—at [**`scasella.github.io/periodic-table-of-failure`**](https://scasella.github.io/periodic-table-of-failure/) (source: [**`scasella/periodic-table-of-failure`**](https://github.com/scasella/periodic-table-of-failure), WebGL2 HDR volumetric bloom + automatic Canvas 2D fallback).
> - **Apple Silicon MoE Release (`Inkling-2-Mini`, Apache-2.0):** Looking for `GT-MLX` (`2-bit` / `3-bit`) + `GT-KV` (`4-bit SO(4)`) on Thinking Machines Lab's **`Inkling-2-Mini`** (`26.4B` total / `5.4B` active `3x`-looped MoE, drop-in compatible with stock `mlx-lm` & `mlx-vlm`)? See [**`scasella/gt-mlx-inkling2`**](https://github.com/scasella/gt-mlx-inkling2), its interactive [**Live Observatory**](https://scasella.github.io/gt-mlx-inkling2/), and pre-quantized checkpoints [`scasella91/Inkling-2-Mini-GT-MLX-2bit`](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-2bit) and [`scasella91/Inkling-2-Mini-GT-MLX-3bit`](https://huggingface.co/scasella91/Inkling-2-Mini-GT-MLX-3bit).

---

## 2. Substrate-Dependent Decision Matrix: When to Discard the Neural Network

| Substrate & Regime | Recommended Pipeline | Runtime Dependency & Latency |
| :--- | :--- | :--- |
| **1. Formal Syntax** *(Python AST, SQL, IR, configs)* | Distill all the way to pure-stdlib parser/AST rules + Parkinson's refactor specificity control | **Zero-AI Pure Stdlib** (`0` PyTorch, `0` NumPy · **`157.8 µs/fn`**, `1,593x` speedup) |
| **2. Semi-Structured Action Traces** *(Agent loops, CI logs)* | Layer 20 BSF + Onion-Peeling + $\kappa(x)$ stretch kinks $\to$ sparse stdlib guardrail (audit custom harness parsers) | **Zero-AI Pure Stdlib** (`0` PyTorch, `0` NumPy · **`162.9 µs/traj`**, `2,567x` speedup) |
| **3. Open-Ended Natural Prose** *(Persuasion, nuanced discourse)* | **Stop one layer higher:** Exact LEACE + Symmetrized Within-Group CCA $\to$ `<= 12`-weight Platonic White-Box Law | **Frozen Encoder + 10-Weight Law** (`461x` compression · **zero-shot cross-architecture transfer**) |
| **4. Cross-Domain Dynamical Systems** *(Root-cause & remedies)* | Unlabeled Baseline + LEACE Quotient Atlas (`K=12`) + **Pure Zero-Additive Bilinear Counter-Torque (`8` weights)** | **Frozen Encoder + 8 Bilinear Weights** (unlabeled twin atlas + placebo-immune zero-shot double transfer) |

---

## 3. One-Line Launch Commands (Zero GPU Required)

### 3.1 Unified Web Observatory Hub (`< 1.5 s` Startup, `0` PyTorch at Boot)

```bash
.venv/bin/python scripts/serve_observatory.py --port 8000
```

| Route | Interactive Observatory View |
| :--- | :--- |
| [`/`](http://127.0.0.1:8000/) | Unified Synthesis Hub (overview figures, Decision Matrix, archive verification, navigation cards) |
| [`/periodic-table`](http://127.0.0.1:8000/periodic-table) | **Periodic Table of Universal System Mechanics (`v1` & `v1.1`)** — 8-Element Encyclopedia, 512-case Flip Scatter, Block-Ising Graph, LODO & `v1 → v1.1` Counter-Torque / Case-Shuffle / Open-Pool Inspector |
| [`/belief-kinematics`](http://127.0.0.1:8000/belief-kinematics) | Belief Kinematics & Platonic White-Box Lab (`2×2` transfer matrix, operator cards, live argument sandbox) |
| [`/distill-traj`](http://127.0.0.1:8000/distill-traj) *(alias `/traj-distill`)* | Multi-Turn SWE Agent Trajectory Biomarker Lab ($\kappa(x)$ stretch kinks & live zero-AI trace inspector) |
| [`/distill-ast`](http://127.0.0.1:8000/distill-ast) *(alias `/distill`)* | Python AST Biomarker Distillation & live `< 200 µs` zero-AI code scanner |
| [`/telescope`](http://127.0.0.1:8000/telescope) | Concept Telescope (`512 × 4D` `GrassmannianBSF` catalog & `SO(4)` geodesic explorer) |
| [`/mri-v23`](http://127.0.0.1:8000/mri-v23) | `v2.3` Neural MRI depth emergence (`L0–L35`), guard breakdown & Mind-vs-Mouth transcripts |
| [`/cellgemma`](http://127.0.0.1:8000/cellgemma) | **CellGemma × Neural MRI (Waves 1–3)** — `19,881`-gene `GrassmannianBSF` atlas, live `GPNMB` therapeutic window, Cross-Kingdom bridge & Empirical De-Texted Ablation (Tab 5) |
| [`/wild-postmortems`](http://127.0.0.1:8000/wild-postmortems) | **Wild Postmortem Atlas (`N = 280`, `40%` post-cutoff)** — Anti-memorization audit, `A2`/`A6`/`A8` wild isotopes & cross-industry twins |
| [`/closed-loop-sim`](http://127.0.0.1:8000/closed-loop-sim) | **Closed-Loop Counter-Torque Lab (`240` RK4 episodes)** — `5`-policy tournament, isotropic skew null, Michaud Fig. 37 margin & LODO curve |
| [`/bivector-reasoning`](http://127.0.0.1:8000/bivector-reasoning) | **Wave 4 Campaign A · Bivector Reasoning Lab** — 28-plane CMV Lévy conservation, Top-4 orbital debate cards, closing-state sufficiency & Track A2 CoT loop-closure law |
| [`/dark-proteome`](http://127.0.0.1:8000/dark-proteome) | **Wave 4 Campaign B · 42-Layer `CellGemma` & Dark-Proteome Encyclopedia** — `42×42` PLE crystal, MHA `Block-Ising` flip, Top-K Clifford null & searchable 22-gene catalog |
| [`/periodic-table-v4`](http://127.0.0.1:8000/periodic-table-v4) | **Wave 4 Campaign C · 3-Species Multiset Elements 09–12** — `Qwen3 × Granite × Gemma4` `wild_v2` (`N = 520`), sub-source-clean `E09–E12` & recency-overwrite hysteresis |
| [`/wave5-synthesis`](http://127.0.0.1:8000/wave5-synthesis) | **Wave 5 (`v5.0`) Publication Hardening & Synthesis** — Signed 3-Regime ODE Triad, Wild Free-Form CoT vs. Adversarial `TF-IDF`, `16`-Pathway Dark-Proteome v2 & `17/17` SHA-256 archive telemetry |
| [`/orthogonal-bio-validation`](http://127.0.0.1:8000/orthogonal-bio-validation) | **Wave 6A (`v5.1`) Orthogonal Human Bio-Validation & Turnkey Wet-Lab Kit** — Interactive Tier 1–4 Dark-Proteome Explorer, Gate #4 `chr19` synteny audit, Protocol 1 DepMap thyroid dependency, searchable GRCh38 `dCas9-KRAB` sgRNAs & RT-qPCR primers, CRO CSV downloads & `18/18` SHA-256 archive badge |
| [`/search-cot-control`](http://127.0.0.1:8000/search-cot-control) | **Wave 6B (`v5.2`) 100% Within-Model Search CoT & Online Early-Abort Control** — Gate #5 two-sided Brownian scaling audit, `tau` early-abort compute Pareto & Iso-Compute tournament (`33` OPTIMA pools), searchable within-model search rollout inspector & `19/19` SHA-256 archive badge |

### 3.2 Three Standalone Zero-PyTorch, Zero-NumPy CLI Tools (`< 200 µs`)

```bash
# 1. Python AST Bug Biomarker Scanner (~158 us/func, 0 PyTorch, 0 NumPy)
.venv/bin/python scripts/ast_biomarker_scan.py src/

# 2. Agent Trajectory Submission Guard (~163 us/traj, 0 PyTorch, 0 NumPy)
.venv/bin/python scripts/trajectory_guard_scan.py artifacts/traj_distill_4b/optima_trajectories.jsonl

# 3. Argument Kinematics Scanner (~75 us/arg, 0 PyTorch, 0 NumPy)
.venv/bin/python scripts/argument_kinematics_scan.py artifacts/belief_kinematics/optima_pairs.jsonl
```

### 3.3 Fast `< 20 s` Zero-LLM Reproduction, Provenance & Test Suite

```bash
# Reproduce Study 4 Platonic White-Box Test from cached activations (~18 s, 0 GPU)
.venv/bin/python scripts/run_platonic_coordinate_test.py

# Reproduce Study 5 v1.1 Pure Varnish-Free Bilinear Counter-Torque + LODO + Open-Pool + Geodesics (~14 s, 0 PyTorch)
.venv/bin/python scripts/run_system_atlas_v1_1.py

# Reproduce Wave 3 + Track A Unified Validation (De-Texted CellGemma + scRNA Wet-Lab + 240 RK4 ODEs; ~14 s, 15/15 archives, 0 PyTorch)
.venv/bin/python scripts/run_wave3_offline_suite.py

# Reproduce Wave 4 Unified Structural Discovery (Campaigns A, B, C + fig7-fig9; ~20 s, <= 2.5 GB RSS, 16/16 archives, 0 PyTorch)
.venv/bin/python scripts/run_wave4_offline_suite.py

# Reproduce Wave 5 Publication Hardening Suite (Signed ODE Triad + Wild CoT + 16-pw Dark v2 + fig10; ~4 s, <= 1.5 GB RSS, 17/17 archives, 0 PyTorch)
.venv/bin/python scripts/run_wave5_offline_suite.py

# Reproduce Wave 6A Orthogonal Human Bio-Validation & GRCh38 Bench Kit (~7 s, <= 1.0 GB RSS, 18/18 archives, 0 PyTorch)
.venv/bin/python scripts/run_wave6a_offline_suite.py

# Reproduce Wave 6B 100% Within-Model Search CoT, Gate #5 & Online Early-Abort Control (~4 s, <= 1.5 GB RSS, 19/19 archives, 0 PyTorch)
.venv/bin/python scripts/run_wave6b_offline_suite.py

# Reproduce Pure-Pretraining Base Geometry & Hyperdimensional Falsification Suites (0 PyTorch, 0 Hugging Face)
.venv/bin/python scripts/run_wave10_base_dark_suite.py
.venv/bin/python scripts/run_wave10_1_base_laws.py
.venv/bin/python scripts/run_wave11_hyperdim_suite.py
.venv/bin/python scripts/run_wave11_1_cleanroom_suite.py

# Apple Silicon MLX-GTKV v1.3.1 Standalone CLI Check & M4 Pro Quantized Showcase Verifier
.venv/bin/python -m mlx_gtkv.cli --standalone-check --json
.venv/bin/python scripts/verify_mlx_gt_quant_checkpoints.py --verify-showcase-json

# Run pre-registered wet-lab statistical gate CLI (Holm-Sidak / Dunnett; protocols 1, 2a, 2b)
.venv/bin/python scripts/analyze_wetlab_readouts.py --protocol 1 --input <readouts.csv> --output <verdict.json>

# Regenerate all v6.0 LaTeX macros (793) + 12 vector PDFs, compile all 4 PDFs + 3 arXiv bundles, sync docs/ & verify 5-gate checks
.venv/bin/python scripts/build_paper_assets.py
.venv/bin/python scripts/verify_paper_provenance.py
.venv/bin/python scripts/verify_latex_preprint.py
.venv/bin/python scripts/export_static_observatory.py

# Run standalone zero-PyTorch platonic_mri 5-gate CLI selftest & 19/19 SHA-256 archive check
.venv/bin/python -m platonic_mri selftest
.venv/bin/python -m platonic_mri verify-archives

# Run complete regression, invariance & archive test suite
.venv/bin/pytest -v
```

### Standalone Zero-PyTorch `platonic_mri` Toolkit & 5 Conditional-Null Gates (`< 10` Lines)

Install the lightweight zero-PyTorch core (`numpy`, `scipy`, `scikit-learn`, `pyyaml`) and call closed-form QR `LEACE`, bitwise swap-invariant $M$-species CCA, Brownian exterior bivectors, and all **five** conditional-null falsification gates via [`src/platonic_mri/`](src/platonic_mri/__init__.py):

```python
import platonic_mri
from platonic_mri import gates

# Core primitives (0 PyTorch, 0 Hugging Face)
le = platonic_mri.leace_erase(X_train, C_confounds)                     # max_cov < 1e-14
cca = platonic_mri.fit_multiset_symmetrized_cca(views_u, views_v)       # 0.00 swap error
omega = platonic_mri.compute_brownian_spherical_bivector(paths)         # O(1) in step count m

# Five mandatory conditional-null falsification gates
g1 = gates.audit_gate1_topk_clifford_torus(Z_4d, k_active=4, n_total_blocks=128)
g2 = gates.audit_gate2_isotropic_skew(M_op, U_left=Q_ctx, V_right=dQ_act)
g3 = gates.audit_gate3_signed_order_triad(loss_uv, loss_vu, benefit_u, benefit_v)
g4 = gates.audit_gate4_trans_chromosomal_gls(X_gene_by_sample, chroms)
g5 = gates.audit_gate5_brownian_bivector_scaling(paths, parkinsons_pairs=pairs)
```

### Reusable `PlatonicTransferEngine` Python API (`~15` Lines, Zero PyTorch)

Apply **Exact Closed-Form LEACE + Bitwise Flip-Invariant Symmetrized Within-Group CCA + `O(b)` Procrustes + Bootstrap-Stable Antisymmetric Regression** to any paired multi-architecture embedding dataset using [`src/neural_mri/platonic_engine.py`](src/neural_mri/platonic_engine.py):

```python
from neural_mri.platonic_engine import PlatonicTransferEngine

engine = PlatonicTransferEngine(n_pca=64, cca_ridge=5e-2, max_cca_modes=24, max_weights=10)
engine.fit_unsupervised(
    XA_tr_u, XA_tr_v, XB_tr_u, XB_tr_v,
    C_A_u=CA_tr_u, C_A_v=CA_tr_v, C_B_u=CB_tr_u, C_B_v=CB_tr_v,
)
law_A = engine.fit_sparse_antisymmetric_law(XA_win, XA_lose, source="A")
law_B = engine.fit_sparse_antisymmetric_law(XB_win=XB_win, XB_lose=XB_lose, source="B")
law_C = engine.fit_sparse_antisymmetric_law(XA_win, XA_lose, XB_win, XB_lose, source="consensus")
transfer = engine.evaluate_zero_shot_transfer(
    XA_test_win, XA_test_lose, XB_test_win, XB_test_lose,
    law_A=law_A, law_B=law_B, law_consensus=law_C,
)
print(law_C.formula_string(), transfer["A_to_B_zero_shot"]["paired_win_rate"])
```

---

## 4. Complete Report, Code & Locked Artifact Map

### Flagship Paper, Encyclopedia & Stage Reports
- **Flagship Paper, Target-Venue Submission Suite & Static Observatory:** **Live GitHub Pages Observatory:** [https://scasella.github.io/neural-mri/](https://scasella.github.io/neural-mri/) ([`docs/index.html`](docs/index.html)) · **Markdown Flagship:** [`PAPER_MODEL_TO_RULE.md`](PAPER_MODEL_TO_RULE.md) · **Archival Monograph (47p):** [`paper/main.pdf`](paper/main.pdf) ([`paper/main.tex`](paper/main.tex), [`paper/arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz)) · **ML & Geometry Preprint (DOI [`10.5281/zenodo.24849287`](https://doi.org/10.5281/zenodo.24849287), 15p):** [`paper/venue_ml_geometry/ml_geometry_main.pdf`](paper/venue_ml_geometry/ml_geometry_main.pdf), **Double-Blind PDF:** [`paper/venue_ml_geometry/ml_geometry_anonymous.pdf`](paper/venue_ml_geometry/ml_geometry_anonymous.pdf) ([`SUBMISSION_GUIDE.md`](paper/venue_ml_geometry/SUBMISSION_GUIDE.md), [`paper/venue_ml_geometry/arxiv_ml_geometry.tar.gz`](paper/venue_ml_geometry/arxiv_ml_geometry.tar.gz)) · **CompBio `CellGemma` Preprint (DOI [`10.5281/zenodo.24849374`](https://doi.org/10.5281/zenodo.24849374), 17p):** [`paper/venue_compbio_cellgemma/cellgemma_mri_main.pdf`](paper/venue_compbio_cellgemma/cellgemma_mri_main.pdf) ([`COVER_LETTER.md`](paper/venue_compbio_cellgemma/COVER_LETTER.md), [`biorxiv_supplement/`](paper/venue_compbio_cellgemma/biorxiv_supplement), [`paper/venue_compbio_cellgemma/arxiv_cellgemma_mri.tar.gz`](paper/venue_compbio_cellgemma/arxiv_cellgemma_mri.tar.gz))
- **8-Element System Mechanics Encyclopedia:** [`ENCYCLOPEDIA_SYSTEM_MECHANICS.md`](ENCYCLOPEDIA_SYSTEM_MECHANICS.md)
- **Empirical Gate Reports:**
  - [`FINAL_SYNTHESIS.md`](FINAL_SYNTHESIS.md) · [`RESULTS.md`](RESULTS.md) · [`RESULTS_V2.md`](RESULTS_V2.md) · [`RESULTS_V2_1.md`](RESULTS_V2_1.md) · [`RESULTS_V2_2_FROZEN.md`](RESULTS_V2_2_FROZEN.md) · [`RESULTS_V2_3.md`](RESULTS_V2_3.md)
  - [`RESULTS_TELESCOPE.md`](RESULTS_TELESCOPE.md) (`Concept Telescope` `4D` BSF & `SO(4)` geodesics)
  - [`RESULTS_DISTILLATION.md`](RESULTS_DISTILLATION.md) (`Stage 0` + `Track A` Python AST biomarkers)
  - [`RESULTS_TRAJ_DISTILLATION.md`](RESULTS_TRAJ_DISTILLATION.md) (`Trajectory Biomarker Distillation` & $\kappa(x)$ kinks)
  - [`RESULTS_BELIEF_KINEMATICS.md`](RESULTS_BELIEF_KINEMATICS.md) (`Platonic Kinematics of Belief Revision`)
  - [`RESULTS_PLATONIC_COORDINATES.md`](RESULTS_PLATONIC_COORDINATES.md) (`Platonic-Coordinate White-Box Test`)
  - [`RESULTS_PERIODIC_TABLE.md`](RESULTS_PERIODIC_TABLE.md) (`Periodic Table of Universal System Mechanics v1`)
  - [`RESULTS_PERIODIC_TABLE_V1_1.md`](RESULTS_PERIODIC_TABLE_V1_1.md) (`system_atlas v1.1` Pure Varnish-Free Bilinear Counter-Torque, Case-Shuffle Proof, Open-Pool Twin Audit & Uninflated Geodesics)
  - [`RESULTS_DISCOVERY_PROBE.md`](RESULTS_DISCOVERY_PROBE.md) (`system_atlas_discovery_probe` `6D` Quantum Modes, `5D P_perp`, Isotopes & Trajectory Curl)
  - [`RESULTS_WILD_POSTMORTEMS.md`](RESULTS_WILD_POSTMORTEMS.md) (`N = 280` Authentic Post-Cutoff Multi-Industry Postmortem Stress Test)
  - [`CELLGEMMA_MECHANISTIC_EXPLAINER.md`](CELLGEMMA_MECHANISTIC_EXPLAINER.md) & [`RESULTS_CELLGEMMA_WAVE2.md`](RESULTS_CELLGEMMA_WAVE2.md) (`google/cellgemma-e4b` Factored Gene Atlas & Live Perturbation MRI)
  - [`RESULTS_WAVE3_UNIFIED_VALIDATION.md`](RESULTS_WAVE3_UNIFIED_VALIDATION.md) (Empirical De-Texted `CellGemma` Ablation, Michaud et al. 2026 Audits & `240`-Episode Closed-Loop Simulators)
  - [`WETLAB_NOMINATION_BRIEF_GPNMB_CART.md`](WETLAB_NOMINATION_BRIEF_GPNMB_CART.md) (Pre-Registered scRNA-Calibrated `GPNMB` CAR-T 96-Well Experimental Protocol)
  - [`RESULTS_WAVE4_STRUCTURAL_DISCOVERY.md`](RESULTS_WAVE4_STRUCTURAL_DISCOVERY.md) & [`DARK_PROTEOME_ENCYCLOPEDIA.md`](DARK_PROTEOME_ENCYCLOPEDIA.md) (Wave 4 `v4.0` Exterior Bivectors, 42-Layer `CellGemma` Phase Diagram & 3-Way Dark Proteome, and 3-Species Multiset Elements `09–12`)
  - [`RESULTS_WAVE5_PUBLICATION_SUITE.md`](RESULTS_WAVE5_PUBLICATION_SUITE.md), [`DARK_PROTEOME_ENCYCLOPEDIA_V2.md`](DARK_PROTEOME_ENCYCLOPEDIA_V2.md) & [`artifacts/wave5_publication/wetlab_assay_protocols.md`](artifacts/wave5_publication/wetlab_assay_protocols.md) (Wave 5 `v5.0` Signed ODE Triad, Wild Free-Form CoT Audit, 16-Pathway Dark-Proteome v2 & Bench-Ready Protocols)
  - [`RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md`](RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md) & [`artifacts/wave6_bio_validation/bench_execution_kit/bench_execution_kit_summary.json`](artifacts/wave6_bio_validation/bench_execution_kit/bench_execution_kit_summary.json) (Wave 6A `v5.1` Orthogonal Human CRISPR/HPA/STRING Validation, Gate #4 `chr19` Synteny, Turnkey GRCh38 Reagent Kit & `18/18` SHA-256 Archive Manifest)
  - [`RESULTS_WAVE6B_SEARCH_COT_CONTROL.md`](RESULTS_WAVE6B_SEARCH_COT_CONTROL.md) & [`artifacts/wave6_search_cot/search_cot_control_summary.json`](artifacts/wave6_search_cot/search_cot_control_summary.json) (Wave 6B `v5.2` `100%` Within-Model Search CoT Topology, Conditional-Null Gate #5 Two-Sided Brownian Scaling, Causal Online Prefix Early-Abort Control & `19/19` SHA-256 Archive Manifest)
  - [`RESULTS_WAVE10_BASE_DARK_GEOMETRY.md`](RESULTS_WAVE10_BASE_DARK_GEOMETRY.md) & [`RESULTS_WAVE10_1_BASE_ARCHITECTURAL_LAWS.md`](RESULTS_WAVE10_1_BASE_ARCHITECTURAL_LAWS.md) (Waves 10 & 10.1 Pure-Pretraining `4D` Base Dark Geometry, `Expand–Compress` Mid-Depth Bottleneck, `SO(4)` Coupling, Additive-Parallelogram Theorem & Null Controls `W10.1-N1/N2`)
  - [`RESULTS_WAVE11_HYPERDIM_8D_12D.md`](RESULTS_WAVE11_HYPERDIM_8D_12D.md) & [`RESULTS_WAVE11_1_CLEANROOM_12D.md`](RESULTS_WAVE11_1_CLEANROOM_12D.md) (Waves 11 & 11.1 `8D–12D` Hyperdimensional Geometry, Biological Epistasis Hypercubes, Non-Associative Tree Associators, Gates `#6–#9` & `12D` Cycle Clean-Room Falsification)
  - [`RESULTS_LIVE_GEOKV_PILOT_M4PRO.md`](RESULTS_LIVE_GEOKV_PILOT_M4PRO.md) (M4 Pro `Live-GeoKV` vs. Static `8`-Weight `P5` Distillation Iso-Compute Falsification Pilot)
  - [`RESULTS_MLX_GTKV_V1_3.md`](RESULTS_MLX_GTKV_V1_3.md), [`RESULTS_MLX_GTKV_M4PRO.md`](RESULTS_MLX_GTKV_M4PRO.md), [`MLX_GTKV_PACKAGE_README.md`](MLX_GTKV_PACKAGE_README.md) & [`RESULTS_MLX_GT_QUANT_M4PRO.md`](RESULTS_MLX_GT_QUANT_M4PRO.md) (`mlx-gtkv v1.3.1` `SO(4)` 4-Bit Rotor KV Runtime & M4 Pro `3.25 bpw` Mixed `{2, 3, 4}`-Bit Quantized Checkpoint Showcase)

### Core Code & Locked Artifact Directories

| Path | Contents |
| :--- | :--- |
| `src/platonic_mri/` | Standalone zero-PyTorch `platonic_mri` SDK (`primitives.py`, `hyperdim.py`, all 9 conditional-null gates in `gates.py`, Wave 10/10.1/11/11.1 Stage B verifiers, `python -m platonic_mri` CLI) |
| `src/mlx_gtkv/` & `packages/mlx-gtkv/` | Native Apple Silicon `mlx-gtkv v1.3.1` Rolling Chunked Grassmann-Torque + `SO(4)` 4-Bit Rotor KV Cache Runtime, FastAPI X-Ray demo, and `Live-GeoKV` tree controller (`live_geokv.py`) |
| `docs/` & `scripts/export_static_observatory.py` | Zero-backend static GitHub Pages Observatory (`<= 14 MB`, 5 interactive tabs, PDFs, SVGs, GRCh38 bench kit CSVs) + `.github/workflows/deploy_pages.yml` |
| `src/neural_mri/platonic_engine.py` | Reusable zero-PyTorch `PlatonicTransferEngine` (`leace_erase`, `fit_symmetrized_group_cca`, `align_procrustes_blocks`) |
| `src/neural_mri/observatory_hub.py` | Unified zero-GPU FastAPI hub mounting `/`, `/mri-v23`, `/telescope`, `/distill-ast`, `/distill-traj`, `/belief-kinematics`, `/periodic-table` |
| `src/neural_mri/system_atlas/` | `512`-case zero-jargon corpus, LEACE Quotient Atlas, 3-Regime BSF/SAE, Block-Ising, Belief Manifold, live `12D` causal patching, `v1` & `v1.1` counter-torque (`counter_torque_v1_1.py`), and `/periodic-table` API |
| `src/neural_mri/{telescope,distill,traj_distill,belief_kinematics}/` | Studies 2–4 discovery pipelines, zero-AI stdlib compilers, and interactive FastAPI routers |
| `artifacts/paper_figures/` | Deterministic 5-study publication vector figures (`fig1_depth_and_substrates.svg`, `fig2_cross_species_transfer.svg`, `fig3_periodic_table_and_counter_torque.svg`) |
| `artifacts/system_atlas/` & `artifacts/system_atlas_v1_1/` | Locked Study 5 `v1` & `v1.1` summaries, 8-element encyclopedia JSON, `10th` SHA-256 archive manifest (`archive_system_atlas_v1.sha256`), and `counter_torque_v1_1_summary.json` |
| `artifacts/synthesis_release/` | Locked Study 1–4 canonical metrics manifest, legacy release SVGs (`figures/*.svg`), and `9th` SHA-256 manifest |
| `artifacts/{primary_4b_v2_3_final,telescope_4b,distill_4b,traj_distill_4b,belief_kinematics,belief_kinematics_platonic_test}/` | Checksum-locked artifacts for Studies 1–4 (`953` archived files across `9` manifests) |

> **Lightweight Public Clone:** Locked JSON summaries, vector SVG figures, exported zero-AI rule definitions, and evaluation cohorts are lightweight and immediately runnable with zero GPU downloads; multi-gigabyte raw activation dumps and trained checkpoints are excluded via [`.gitignore`](.gitignore) and regenerated on demand by `scripts/run_*.py`. Licensed under the [MIT License](LICENSE).

---

## 5. Citation

```bibtex
@misc{casella2026platonic,
  title     = {Platonic Geometry, Exterior Reasoning Bivectors, and Context-Bilinear Control Laws in Frozen Language Models},
  author    = {Casella, Stephen},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24849287},
  url       = {https://doi.org/10.5281/zenodo.24849287}
}

@misc{casella2026cellgemma,
  title     = {Mechanistic {MRI} of a 42-Layer Transcriptomic Foundation Model: {KV}-Sharing Phase Transitions, De-Texted Pulmonary Safety Triage, and a 3-Way Human Dark-Proteome Atlas},
  author    = {Casella, Stephen},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24849374},
  url       = {https://doi.org/10.5281/zenodo.24849374}
}
```
