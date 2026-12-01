# Neural MRI: Unsupervised Manifold Discovery, Model-to-Rule Distillation & Platonic Cross-Architecture Law Transfer

An open-science Apple Silicon interpretability and scientific-discovery suite built on frozen **`Qwen/Qwen3-4B-Instruct-2507`** (Layer 20) and **`ibm-granite/granite-3.1-2b-instruct`** (Layer 22). Starting from mid-network geometric probing (`v1–v2.3`) and unsupervised `4D` Grassmannian Block-Sparse Featurizers (`Concept Telescope`), this repository maps **when you can discard a billion-parameter neural network into microsecond pure-stdlib code**—and **when stopping one layer higher yields a 10-weight white-box law that transfers zero-shot across completely different LLM architectures**.

> **Read the unified flagship paper:** [`PAPER_MODEL_TO_RULE.md`](PAPER_MODEL_TO_RULE.md) · **Launch the zero-GPU Unified Observatory Hub (`< 1.5 s` startup):** `python scripts/serve_observatory.py --port 8000`

---

## 1. What This Repository Proves (Executive Summary)

All metrics below are programmatically cross-checked against locked artifacts (`9 / 9` SHA-256 manifests, `953` historical files) via [`scripts/verify_paper_provenance.py`](scripts/verify_paper_provenance.py).

| Milestone | Core Question & Method | Headline Measured Result (Apple Silicon M4 Pro) | Candid Boundary / Failure Mode | Report |
| :--- | :--- | :--- | :--- | :--- |
| **`v1–v2.3` Neural MRI** | Depth emergence & readout vs. free-text steering | Epistemic peak **`L20` (`0.6894`)** vs. body **`L33` (`0.1278`)**; `0.995` cone opened (`-0.050`); Mode 2 preserves `40/40` genuine controls (`0/80` degen) | `0/8` open-site anatomical hits (`7/8` explicit cues); guard AUROC `0.5125`, `62.5%` control FPR | [`FINAL_SYNTHESIS.md`](FINAL_SYNTHESIS.md) · [`RESULTS_V2_3.md`](RESULTS_V2_3.md) |
| **`Concept Telescope`** | `512 × 4D` `GrassmannianBSF` vs. `2048 × 1D` SAE & `SO(4)` geodesics | **`495/512`** multi-D blocks; **`226`** speaker blocks ($p = 5.99 \times 10^{-39}$); **`12/16`** blind poles verified (`58.2%`, $p = 4.35 \times 10^{-26}$); `SO(4)` cuts $d_{\text{off}}$ **`-32.2%` / `-70.6%`** (`100%` WeirdChat rescue at $t=0.25$) | `SO(4)` rescues active calibration boundaries, but cannot force unrelated topics onto open prompts (`6.2%`) | [`RESULTS_TELESCOPE.md`](RESULTS_TELESCOPE.md) |
| **Track A · Python AST Distillation** | Zero-AI `ast` bug rule across `25` OSS repos (`18` disc / `7` unseen OPTIMA) | **9-wt stdlib `ast` scanner (`157.8 µs/fn`, `1,593x` speedup):** OPTIMA **`0.6584`** vs. Lit `0.5536` (`+0.1048`, $p = 0.0055$) & Teacher `0.5775`; **`74.03x`** lower typed-refactor FP drift (`0.4489` vs. `0.8167`) | Beats weak teacher via structural denoising (`ast` idioms over $\kappa(x)$); flags `__enter__`/factory ownership | [`RESULTS_DISTILLATION.md`](RESULTS_DISTILLATION.md) |
| **Trajectory Biomarker Lab** | Multi-turn SWE-Gym/OpenHands failure guard (`11` repos) + $\kappa(x)$ kinks | True Pleiades regime (`L20 = 0.8534 > L16/L24`); $\kappa_1(x)$ `3.90x` peak at **`x* = 0.9206`** beats degenerate `q50 = 1.0000` by **`+9.24 pp`** ($p=0.001$); **5-wt guard (`162.9 µs/traj`, `2,567x`)** hits **`0.6620`** OPTIMA (`67.4%` excess), `0.000` debug FP drift (`0.4634` vs. `0.7336`) | Custom test-harness blindspot on `conan-io__conan` (`0.4806` vs. `python__mypy` `0.7631`) | [`RESULTS_TRAJ_DISTILLATION.md`](RESULTS_TRAJ_DISTILLATION.md) |
| **Belief Kinematics & Platonic White-Box** | Cross-species (`Qwen3-4B` × `Granite-3.1-2B`) CMV laws (`3,051` debates) | Velocity topic-cancel `0.4879x / 0.4590x`; **`272`** replicated `4D` blocks; **10-wt Platonic equation** recovers **`100.0%`** of 4,608-D teacher (`60.05%` All-418, `65.12%` Val, `56.50%` OPTIMA, `461x` compression); zero-shot **`Q→G = 59.57%`** (`+14.11 pp`, $p = 0.0010$ vs. Non-Platonic `45.45%`), **`G→Q = 57.89%`**; **`8/8` (`100%`)** independent sign convergence; Parkinson's `51.09% / 46.74%` | Stdlib regexes hit semantic wall (`41.28%` Val, `48.56%` All-418); pure velocity `Tier 1` (`48.56%`) needs `Tier 2` belief integration (`+11.48 pp`) | [`RESULTS_BELIEF_KINEMATICS.md`](RESULTS_BELIEF_KINEMATICS.md) · [`RESULTS_PLATONIC_COORDINATES.md`](RESULTS_PLATONIC_COORDINATES.md) |

---

## 2. Practical Decision Guide: When Can You Discard the Neural Network?

![Substrate-Dependent Compilation Taxonomy and Parkinson's Confounder Immunity](artifacts/synthesis_release/figures/fig1_compilation_taxonomy.svg)

| Substrate Type | Recommended Pipeline | Runtime Dependency & Latency |
| :--- | :--- | :--- |
| **1. Formal Syntax** *(Python AST, SQL, IR, configs)* | Distill all the way to pure-stdlib parser/AST rules + Parkinson's refactor specificity control | **Zero-AI Pure Stdlib** (`0` PyTorch, `0` NumPy · **`157.8 µs/fn`**, `1,593x` speedup) |
| **2. Semi-Structured Action Traces** *(Agent tool loops, CI logs)* | Layer 20 BSF + Onion-Peeling + $\kappa(x)$ stretch kinks $\to$ sparse stdlib relational guardrail (audit custom harness regexes) | **Zero-AI Pure Stdlib** (`0` PyTorch, `0` NumPy · **`162.9 µs/traj`**, `2,567x` speedup) |
| **3. Open-Ended Natural Prose** *(Human persuasion, nuanced discourse)* | **Stop compiling one layer higher:** LEACE Peel-0 + Symmetrized Within-Group CCA $\to$ `<= 12`-weight Platonic White-Box Law | **Frozen Encoder + 10-Weight Linear Law** (`461x` head compression · **zero-shot cross-architecture transfer**) |

---

## 3. Instant Zero-GPU Quickstarts (`< 1s` CLI Scanners & Unified Web Observatory)

All four commands below execute strictly on CPU with **zero LLM weight loading**:

```bash
# 0. Activate environment
source .venv/bin/activate

# 1. Launch the Unified Observatory Hub (< 1.5s startup, 0 GPU memory at boot)
#    Browse http://127.0.0.1:8000 (links /mri-v23, /telescope, /distill-ast, /distill-traj, /belief-kinematics)
python scripts/serve_observatory.py --port 8000

# 2. Zero-AI Python AST Bug Scanner (0 PyTorch, 0 NumPy · ~158 us/func)
python scripts/ast_biomarker_scan.py src/

# 3. Zero-AI Agent Trajectory Submission Guard (0 PyTorch, 0 NumPy · ~163 us/traj)
python scripts/trajectory_guard_scan.py artifacts/traj_distill_4b/optima_trajectories.jsonl

# 4. Zero-AI Argument Kinematics Scanner (0 PyTorch, 0 NumPy · ~75 us/arg)
python scripts/argument_kinematics_scan.py artifacts/belief_kinematics/optima_pairs.jsonl
```

### Reusable `PlatonicTransferEngine` Python API (~15 Lines, Zero PyTorch)

Apply **Exact LEACE Confound Erasure + Label-Blind Symmetrized Within-Group CCA + `O(b)` Procrustes + Bootstrap-Stable Antisymmetric Regression** to any paired multi-architecture embedding dataset using [`src/neural_mri/platonic_engine.py`](src/neural_mri/platonic_engine.py):

```python
from neural_mri.platonic_engine import PlatonicTransferEngine

# 1. Fit 100% unsupervised LEACE + bitwise flip-invariant within-group CCA (zero outcome labels)
engine = PlatonicTransferEngine(n_pca=64, cca_ridge=5e-2, max_cca_modes=24, max_weights=10)
engine.fit_unsupervised(
    XA_tr_u, XA_tr_v, XB_tr_u, XB_tr_v,
    C_A_u=CA_tr_u, C_A_v=CA_tr_v, C_B_u=CB_tr_u, C_B_v=CB_tr_v,
)

# 2. Fit compact (<= 10w) exact-antisymmetric laws independently on Model A, Model B, or Consensus
law_A = engine.fit_sparse_antisymmetric_law(XA_win, XA_lose, source="A")
law_B = engine.fit_sparse_antisymmetric_law(XB_win=XB_win, XB_lose=XB_lose, source="B")
law_C = engine.fit_sparse_antisymmetric_law(XA_win, XA_lose, XB_win, XB_lose, source="consensus")

# 3. Evaluate zero-shot cross-architecture transfer (A -> B and B -> A untouched!)
transfer = engine.evaluate_zero_shot_transfer(
    XA_test_win, XA_test_lose, XB_test_win, XB_test_lose,
    law_A=law_A, law_B=law_B, law_consensus=law_C,
)
print(law_C.formula_string(), transfer["A_to_B_zero_shot"]["paired_win_rate"])
```

---

## 4. Verification & Reproducibility Commands

```bash
# Rebuild canonical metrics manifest + all 3 deterministic publication SVG figures (< 1s, 0 GPU)
python scripts/build_synthesis_figures.py

# Audit exact numeric consistency & link integrity across PAPER_MODEL_TO_RULE.md, README.md, and SVGs
python scripts/verify_paper_provenance.py

# Run full end-to-end release verification (9/9 SHA-256 manifests, Playwright Hub UI, 3 zero-torch CLIs)
python scripts/verify_synthesis_release.py

# Run the complete unit & integration test suite
pytest -v
```

For full live-backbone runs (`Qwen3-4B` / `Granite-3.1-2B` on PyTorch MPS), individual stage runners remain untouched:
`scripts/run_pipeline_v2.py`, `scripts/run_concept_telescope.py`, `scripts/run_distillation.py`, `scripts/run_traj_distillation.py`, `scripts/run_belief_kinematics.py`, and `scripts/run_platonic_coordinate_test.py`.

> **Lightweight Public Clone:** This repository tracks all locked JSON summaries, vector SVG figures, exported zero-AI rule definitions, and held-out OPTIMA evaluation splits (`~14 MB` total) so fresh clones can render all figures, boot the Unified Observatory Hub, and execute every standalone CLI scanner immediately with zero GPU downloads. Multi-gigabyte raw activation dumps, trained `.pt`/`.safetensors` checkpoints, and upstream dataset mirrors are excluded via [`.gitignore`](.gitignore) and regenerated on demand by the stage runners above. Licensed under the [MIT License](LICENSE).

---

## 5. Complete Repository, Report & Artifact Map

### Flagship & Stage Reports
- **Flagship Synthesis Paper:** [`PAPER_MODEL_TO_RULE.md`](PAPER_MODEL_TO_RULE.md)
- **Foundational Readout-vs-Steering Synthesis (`v1–v2.3`):** [`FINAL_SYNTHESIS.md`](FINAL_SYNTHESIS.md)
- **Stage-by-Stage Empirical Reports:**
  - [`RESULTS.md`](RESULTS.md) (`v1`) · [`RESULTS_V2.md`](RESULTS_V2.md) (`v2`) · [`RESULTS_V2_1.md`](RESULTS_V2_1.md) (`v2.1`) · [`RESULTS_V2_2_FROZEN.md`](RESULTS_V2_2_FROZEN.md) (`v2.2 frozen`) · [`RESULTS_V2_3.md`](RESULTS_V2_3.md) (`v2.3 final`)
  - [`RESULTS_TELESCOPE.md`](RESULTS_TELESCOPE.md) (`Concept Telescope` `4D` BSF & `SO(4)` geodesics)
  - [`RESULTS_DISTILLATION.md`](RESULTS_DISTILLATION.md) (`Stage 0` + `Track A` zero-AI Python `ast` bug biomarkers)
  - [`RESULTS_TRAJ_DISTILLATION.md`](RESULTS_TRAJ_DISTILLATION.md) (`Trajectory Biomarker Distillation` & $\kappa(x)$ kinks)
  - [`RESULTS_BELIEF_KINEMATICS.md`](RESULTS_BELIEF_KINEMATICS.md) (`Platonic Kinematics of Belief Revision`)
  - [`RESULTS_PLATONIC_COORDINATES.md`](RESULTS_PLATONIC_COORDINATES.md) (`Platonic-Coordinate White-Box Test` & zero-shot cross-species transfer)

### Core Code & Locked Artifact Directories

| Path | Contents |
| :--- | :--- |
| `src/neural_mri/platonic_engine.py` | Reusable zero-PyTorch `PlatonicTransferEngine` (`leace_erase`, `fit_symmetrized_group_cca`, `align_procrustes_blocks`) |
| `src/neural_mri/observatory_hub.py` | Unified zero-GPU FastAPI hub mounting `/`, `/mri-v23`, `/telescope`, `/distill-ast`, `/distill-traj`, `/belief-kinematics` |
| `src/neural_mri/{telescope,distill,traj_distill,belief_kinematics}/` | Stage discovery pipelines, zero-AI stdlib compilers, and interactive FastAPI routers |
| `artifacts/primary_4b_v2_3_final/` | Locked `v2.3` depth profiles, tapered frames, 6-checkpoint replies, guard trials & browser evidence |
| `artifacts/telescope_4b/` | `512 × 4D` `GrassmannianBSF` vs. `1D` SAE benchmarks, Top-16 blind-verified manifolds, `SO(4)` sweeps |
| `artifacts/distill_4b/` | Stage 0 results, 25-repo Python AST cohorts, 6-step peel + `distilled_rule.json` & OPTIMA/Parkinson's audits |
| `artifacts/traj_distill_4b/` | 11-repo SWE-Gym/OpenHands cohorts, 5-peel $\kappa(x)$ stretch curves, `distilled_traj_rule.json` |
| `artifacts/belief_kinematics/` | Dual-architecture CMV velocity BSFs, `272` Procrustes blocks, Laws 1–3 & `distilled_persuasion_rule.json` |
| `artifacts/belief_kinematics_platonic_test/` | LEACE + within-OP CCA 10-weight Platonic white-box equations, `2×2` transfer matrix & operator cards |
| `artifacts/synthesis_release/` | 9th SHA-256 manifest, `synthesis_metrics_manifest.json`, 3 deterministic vector figures (`figures/*.svg`), and `release_verification.json` |
