# Neural MRI: Extracting Scientific Laws & Universal System Atlases from Frozen LLMs

An open-science mechanistic interpretability and scientific-discovery suite executed end-to-end on a single **24 GiB Apple Silicon MacBook Pro** atop frozen **`Qwen/Qwen3-4B-Instruct-2507`** (Layer 20), **`ibm-granite/granite-3.1-2b-instruct`** (Layer 22), and Google DeepMind's **`google/cellgemma-e4b`** (Layer 23, `19,881` HGNC human genes). Across seven checksum-locked empirical campaigns (`15 / 15` SHA-256 manifests, `1,040` verified locked files), this repository establishes **when you can discard a billion-parameter LLM into microsecond pure-Python stdlib code**, **when stopping one layer higher yields compact white-box laws that transfer zero-shot across model families**, and **how closed-form `LEACE` + `GrassmannianBSF` + context-bilinear counter-torque ($M_{\text{ctx}}$) generalize from curated prose to `N = 280` post-cutoff wild postmortems, strictly de-texted empirical human transcriptomes, and `240`-episode executable nonlinear ODE simulators**.

> **Read the `v3.0` Flagship Paper:** [`PAPER_MODEL_TO_RULE.md`](PAPER_MODEL_TO_RULE.md) · **LaTeX Preprint:** [`paper/main.pdf`](paper/main.pdf) ([`paper/main.tex`](paper/main.tex)) · **Pre-Registered Wet-Lab Protocol:** [`WETLAB_NOMINATION_BRIEF_GPNMB_CART.md`](WETLAB_NOMINATION_BRIEF_GPNMB_CART.md) · **Browse the 8-Element Encyclopedia:** [`ENCYCLOPEDIA_SYSTEM_MECHANICS.md`](ENCYCLOPEDIA_SYSTEM_MECHANICS.md) · **Launch the Unified Zero-GPU Observatory (`< 1.5 s`, `15/15` archives):** `.venv/bin/python scripts/serve_observatory.py --port 8000`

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
| **5. Periodic Table of System Mechanics (`v1 → v1.1`)** | Unsupervised `LEACE` Quotient Atlas (`512` zero-jargon cases), `Block-Ising`, live `12D` patching & `v1.1` pure bilinear counter-torque | **`76.56%` Top-1 / `89.84%` Top-3** `Non-CS → SW/Grid` twin match ($p = 9.2 \times 10^{-62}$; **`+51.4 / +52.9 pp`** Open-Pool lift); **`Block-Ising` Mantel `r = 0.6926, p = 9.999e-5`**; symptom-span patching **`+1.241 / +0.785`** log-odds (`4.4x / 1.9x` vs. final-token); **`v1.1` `8`-wt pure bilinear law** cuts `Parkinson's A` authority-varnish bias **`95.31% → 56.25%`** (`-39.1 pp`, `Q→G = 48.4%`, `G→Q = 50.0%`) while preserving **`80.47%`** unseen SW/Grid (`84.18%` LODO), **`84.38%`** Mismatch, **`Q→G = 80.47%`** (`+28.91 pp`), and collapsing **`-30.3 / -36.5 pp`** to `50.2% / 47.8%` under case shuffle | `v1` exposed shared LLM executive-polish bias (`85.9%` 4,608-D teacher); `v1.1` `G→Q = 71.88%` (`2.1 pp` shy of `74%`, `+19.5 pp` vs. Non-Platonic); `<0.6%` causal clamping caps shell Top-1 at `25.0% / 17.2%` | [`RESULTS_PERIODIC_TABLE.md`](RESULTS_PERIODIC_TABLE.md) · [`RESULTS_PERIODIC_TABLE_V1_1.md`](RESULTS_PERIODIC_TABLE_V1_1.md) · [`ENCYCLOPEDIA_SYSTEM_MECHANICS.md`](ENCYCLOPEDIA_SYSTEM_MECHANICS.md) |
| **5B. Discovery Probe & Wild Postmortems** | `6D` conjugate modes (`0` GPU) + **`N = 280`** real incidents (`40.0%` post-cutoff `>= 2025-08-01`) | `6D` OPTIMA **`85.16%`** (`5D P_perp r = 0.7540`, `J_curl cos = 0.7464`); Wild **`12D r_proc = 0.7744`** with zero cutoff drop (**`Δr = -0.0015`**), masked `cos = 0.9603`, **`A2 r = 0.8088` & `A6 r = 0.7476`** vindication | Static context-free remedy rules fail real wild action pairs (**`44.44%`** / `50.00%` balanced), motivating state-dependent $M_{\text{ctx}}$ | [`RESULTS_DISCOVERY_PROBE.md`](RESULTS_DISCOVERY_PROBE.md) · [`RESULTS_WILD_POSTMORTEMS.md`](RESULTS_WILD_POSTMORTEMS.md) |
| **6. `CellGemma-E4B` Perturbation MRI (`Waves 1–3 + Track A`)** | `19,881` HGNC genes; DepMap 24Q4 / GEO `GSE261830` / HPA strictly de-texted + scRNA biotype calibration | `128×4D` BSF **`4.73x`** fewer $N_{80}$ units than SAE; `L23` `162.7x` SNR; de-texted retains **`84.0%`** DEG var (`r = 0.915`) & `77.1%` $M_{\text{ctx}}$; `L29 → L41` `-31.3 pp` Coord$\to$Forecast folding; scRNA-calibrated **`NVP-BHG712`** (`AT2 Δℓ = -2.97`, `Δlog P(+) = -5.98`) + `Navitoclax`/`Birinapant`/`A-1331852` shield primary `AT2` (`ΔTWI = +17.02 / +15.96`) | Static `Block-Ising` flux null (`r = +0.022, p = 0.473`); `M_post^bio` sits on $\sqrt{11/24} = 67.70\%$ isotropic null (`p = 0.869`); `SYK`-absent `GS-9973` falsified as lung hazard (`AT2 +9.94`) | [`CELLGEMMA_MECHANISTIC_EXPLAINER.md`](CELLGEMMA_MECHANISTIC_EXPLAINER.md) · [`RESULTS_CELLGEMMA_WAVE2.md`](RESULTS_CELLGEMMA_WAVE2.md) · [`WETLAB_NOMINATION_BRIEF_GPNMB_CART.md`](WETLAB_NOMINATION_BRIEF_GPNMB_CART.md) |
| **7. Closed-Loop Counter-Torque Simulators** | **`240`** coupled `16D` nonlinear RK4 episodes (`bio_ode`, `grid_ode`, `service_sim`), `5` observable-only policies | **`P5 (LEACE + M_ctx) = 93.3%`** stabilization (**`6.7%`** backfire, AUROC `0.959`) vs. `P1` Static Ising `60.0%` ($p = 4.33 \times 10^{-6}$) & `P3` Context-Free `36.7%` ($p = 1.98 \times 10^{-8}$); true margin $r = w - c > w + c$ (`3/3` ODEs) | Zero-shot LODO actuator polarity **`51.7%`** requires $k = 8$–$16$ local calibration episodes (**`74.3% → 84.7%`**, `95.0%` at $k = 60$) | [`RESULTS_WAVE3_UNIFIED_VALIDATION.md`](RESULTS_WAVE3_UNIFIED_VALIDATION.md) |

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

# Regenerate all v3.0 LaTeX macros + 6 vector PDFs & run full provenance + 5-gate LaTeX verification
.venv/bin/python scripts/build_paper_assets.py
.venv/bin/python scripts/verify_paper_provenance.py
.venv/bin/python scripts/verify_latex_preprint.py

# Run complete regression, invariance & archive test suite
.venv/bin/pytest -v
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
- **Flagship 5-Study Paper:** [`PAPER_MODEL_TO_RULE.md`](PAPER_MODEL_TO_RULE.md) (embedded figures in `artifacts/paper_figures/*.svg`) · **Publication LaTeX Preprint:** [`paper/main.pdf`](paper/main.pdf) ([`paper/main.tex`](paper/main.tex), arXiv bundle [`paper/arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz))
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

### Core Code & Locked Artifact Directories

| Path | Contents |
| :--- | :--- |
| `src/neural_mri/platonic_engine.py` | Reusable zero-PyTorch `PlatonicTransferEngine` (`leace_erase`, `fit_symmetrized_group_cca`, `align_procrustes_blocks`) |
| `src/neural_mri/observatory_hub.py` | Unified zero-GPU FastAPI hub mounting `/`, `/mri-v23`, `/telescope`, `/distill-ast`, `/distill-traj`, `/belief-kinematics`, `/periodic-table` |
| `src/neural_mri/system_atlas/` | `512`-case zero-jargon corpus, LEACE Quotient Atlas, 3-Regime BSF/SAE, Block-Ising, Belief Manifold, live `12D` causal patching, `v1` & `v1.1` counter-torque (`counter_torque_v1_1.py`), and `/periodic-table` API |
| `src/neural_mri/{telescope,distill,traj_distill,belief_kinematics}/` | Studies 2–4 discovery pipelines, zero-AI stdlib compilers, and interactive FastAPI routers |
| `artifacts/paper_figures/` | Deterministic 5-study publication vector figures (`fig1_depth_and_substrates.svg`, `fig2_cross_species_transfer.svg`, `fig3_periodic_table_and_counter_torque.svg`) |
| `artifacts/system_atlas/` & `artifacts/system_atlas_v1_1/` | Locked Study 5 `v1` & `v1.1` summaries, 8-element encyclopedia JSON, `10th` SHA-256 archive manifest (`archive_system_atlas_v1.sha256`), and `counter_torque_v1_1_summary.json` |
| `artifacts/synthesis_release/` | Locked Study 1–4 canonical metrics manifest, legacy release SVGs (`figures/*.svg`), and `9th` SHA-256 manifest |
| `artifacts/{primary_4b_v2_3_final,telescope_4b,distill_4b,traj_distill_4b,belief_kinematics,belief_kinematics_platonic_test}/` | Checksum-locked artifacts for Studies 1–4 (`953` archived files across `9` manifests) |

> **Lightweight Public Clone:** Locked JSON summaries, vector SVG figures, exported zero-AI rule definitions, and evaluation cohorts are lightweight and immediately runnable with zero GPU downloads; multi-gigabyte raw activation dumps and trained checkpoints are excluded via [`.gitignore`](.gitignore) and regenerated on demand by `scripts/run_*.py`. Licensed under the [MIT License](LICENSE).
