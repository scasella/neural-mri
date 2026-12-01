# Model-to-Rule Distillation Results (`Stage 0` + `Track A` Zero-AI Python `ast` Bug Biomarkers)

All metrics below were produced strictly from authentic open-source Python git commits, real Apple Silicon Metal (`mps`) `Qwen/Qwen3-4B-Instruct-2507` forward passes, and verified zero-PyTorch/zero-NumPy subprocess executions.

## 1. Executive Gate Summary

| Gate | Requirement | Measured Result | Status |
| :--- | :--- | :--- | :--- |
| **Gate 1** | Unit tests + zero-torch/numpy isolation + invariance | Verified via `pytest -v` (`0` skips) & clean subprocesses | **PASS** |
| **Gate 2** | Stage 0 cached plumbing (`< 90s`, `<= 3.0 GB`, teacher `>= 0.78`, stretch `>= 1.35x`, retention `>= 75%`, conf `<= 0.12`) | `1.84s`, `0.521 GB`, teacher `0.9706`, stretch `2.081x`, ret `101.3%`, conf dev `0.0000` | **PASS** |
| **Gate 3** | Authentic deconfounded OSS cohorts (`>= 1200` disc / `>= 300` OPTIMA / `>= 200` Parkinson's, LOC train AUROC `[0.44, 0.57]`) | Disc `1268` (`18` repos, LOC AUROC `0.5082`), OPTIMA `312` (`7` unseen repos), Parkinson's `240` | **PASS** |
| **Gate 4** | Code `GrassmannianBSF` (`FVE >= 0.60`, `>= 90%` live) + 6-step peel (`>= 4` multi-D stretch blocks bound to AST) | Val FVE `0.6734`, live `100.0%`, `6/6` blocks pass all 3 criteria, max deflation resid `2.52e-08` | **PASS** |
| **Gate 5** | Unseen **OPTIMA** external victory (`>= +0.05` over Lit, `p < 0.01`, `>= 65%` Qwen3-4B excess retention) in zero-torch subprocess | Pure-AST `0.6584` vs Lit `0.5536` (`+0.1048`, `p=0.005497`), Qwen3-4B `0.5775` (retention **`204.4%`**) | **PASS** |
| **Gate 6** | **Parkinson's** benign typed-refactor specificity (`|AUROC - 0.50| <= 0.10`, `>= 2x` lower FP elevation vs Lit) | Pure-AST `0.4489` (`|dev|=0.0511`) vs Lit `0.8167` (**`74.03x`** lower FP elevation) | **PASS** |
| **Gate 7** | Speed & Memory (`>= 5,000 fn/s`, `> 1,000x` speedup, total `< 14 min`, peak `<= 10.8 GB`) | **`6,338 fn/s`** (`157.8 µs/fn`, **`1,593x`** vs Qwen3-4B), total `12.05 min`, peak **`9.178 GB`** | **PASS** |
| **Gate 8** | Self-dogfood `src/` scan + Live UI verification + intact `v1..telescope_4b` SHA-256 manifests | Scanned `422` funcs in `0.1963s`; UI HTTP 200 `True` (`0 errors`); `5` manifests verified | **PASS** |

## 2. Stage 0 — Cached Plumbing Verification (`artifacts/telescope_4b/`)

- **Runtime / Peak Memory:** `1.84s` / `0.521 GB` (zero LLM loaded)
- **Stream B Teacher Probe (`weirdchat_threshold`, assistant Layer 20):** Val AUROC = **`0.9706`** (Train `0.9812`, 5-fold CV `0.9553`)
- **Block Orthogonality & Exact Deflation:** `max ||D_g^T D_g - I_4||_inf = 2.09e-07`, `max ||D_g^T h^(p)||_inf = 3.45e-08 < 1e-5`
- **Manifold Capacity Stretch `kappa(x)` on Peel-1 Block `#362`:** Peak ratio **`2.081x`** at kink `x* = 0.8907`
- **Distilled 4-Feature Zero-AI White-Box Rule:** Val AUROC = **`0.9766`** (**`101.3%`** excess AUROC retention), Stream A/C confounder AUROC (Stream C vs A = `0.5000`, Length split = `0.5000`, max dev = **`0.0000`**)

| Peel Step | Block ID | Residual Val AUROC | Block Val AUROC | Stable Rank | Max Deflation Residual |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | — | 0.9706 | — | — | `0.00e+00` |
| 1 | #362 | 0.9770 | 0.8632 | 2.656 | `2.21e-08` |
| 2 | #360 | 0.9761 | 0.7732 | 2.195 | `3.45e-08` |
| 3 | #112 | 0.9761 | 0.5932 | 1.705 | `1.64e-08` |
| 4 | #195 | 0.9770 | 0.8090 | 2.127 | `1.57e-08` |

## 3. Track A — Authentic Open-Source Repository Provenance

Zero synthetic or LLM-generated functions were used. All comments and docstrings were stripped via canonical `ast.unparse`, non-structural constant/rename/typing-only diffs were discarded, and buggy functions were matched 50/50 against `fixed_after` counterparts and `<= 15%` LOC-matched untouched clean functions from the same repository.

| Role | Repository | HEAD SHA | Commits Scanned | Structural Bug Pairs | Selected Functions (Bug / Fix / Clean) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `discovery` | `pip` | `0d0a297457c2` | 4000 | 63 | 124 (62 / 31 / 31) |
| `discovery` | `pytest` | `83fd69e14459` | 4000 | 81 | 160 (80 / 40 / 40) |
| `discovery` | `aiohttp` | `c837217e6bc6` | 4000 | 69 | 136 (68 / 34 / 34) |
| `discovery` | `celery` | `5c67264064e1` | 4000 | 60 | 120 (60 / 30 / 30) |
| `discovery` | `scrapy` | `d2052b866c35` | 4000 | 57 | 112 (56 / 28 / 28) |
| `discovery` | `paramiko` | `0e9ccb91e0f9` | 4000 | 37 | 72 (36 / 18 / 18) |
| `discovery` | `black` | `573c81eb4628` | 4000 | 29 | 56 (28 / 14 / 14) |
| `discovery` | `httpie` | `5b604c37c6c6` | 4000 | 5 | 8 (4 / 2 / 2) |
| `discovery` | `flask` | `49943b5a9441` | 4000 | 22 | 44 (22 / 11 / 11) |
| `discovery` | `click` | `08b803cf32ce` | 4000 | 23 | 44 (22 / 11 / 11) |
| `discovery` | `requests` | `3c7baaa05ab4` | 4000 | 28 | 56 (28 / 14 / 14) |
| `discovery` | `rich` | `3a109ccdffe5` | 4000 | 17 | 32 (16 / 8 / 8) |
| `discovery` | `packaging` | `38b09627c236` | 4000 | 21 | 40 (20 / 10 / 10) |
| `discovery` | `urllib3` | `3db5970fcc56` | 4000 | 38 | 76 (38 / 19 / 19) |
| `discovery` | `tornado` | `dbaa6c5bc90b` | 4000 | 39 | 76 (38 / 19 / 19) |
| `discovery` | `starlette` | `f921737aae35` | 4000 | 15 | 28 (14 / 7 / 7) |
| `discovery` | `jinja` | `5ef70112a1ff` | 4000 | 39 | 76 (38 / 19 / 19) |
| `discovery` | `attrs` | `af29c2a4a6f6` | 4000 | 5 | 8 (4 / 2 / 2) |
| `optima_external` | `httpx` | `e347fb5e93b9` | 4000 | 11 | 20 (10 / 5 / 5) |
| `optima_external` | `werkzeug` | `0f43c6ebd426` | 4000 | 35 | 68 (34 / 17 / 17) |
| `optima_external` | `marshmallow` | `215681db7714` | 4000 | 32 | 64 (32 / 16 / 16) |
| `optima_external` | `uvicorn` | `20207aa454ab` | 4000 | 25 | 48 (24 / 12 / 12) |
| `optima_external` | `locust` | `e390185d51d8` | 4000 | 30 | 60 (30 / 15 / 15) |
| `optima_external` | `falcon` | `5fd985e8e468` | 4000 | 24 | 48 (24 / 12 / 12) |
| `optima_external` | `fabric` | `ded51893f02c` | 4000 | 3 | 4 (2 / 1 / 1) |

- **Discovery Cohort:** `1268` functions (`1013` train / `255` val, grouped by `(repo, file, qualname)` so no pair splits across train/val). Mean LOC: Buggy `23.9` vs Clean `23.98` (**LOC-only Train AUROC = `0.5082`**).
- **OPTIMA External Cohort (Strictly Unseen Repos):** `312` functions across `fabric, falcon, httpx, locust, marshmallow, uvicorn, werkzeug`. Mean LOC: Buggy `23.14` vs Clean `23.02` (**LOC-only AUROC = `0.5014`**).
- **Parkinson's Benign Typed-Refactor Confounder Cohort:** `240` verified clean functions (`120` from strictly zero-structural-diff typing/style commits; mean type-annotation AST nodes `101.13` vs `0.09`).

## 4. Phase 1 Preflight Teacher Signal & Phase 2 Code `GrassmannianBSF`

- **Single-Pass Code Harvest (`Qwen/Qwen3-4B-Instruct-2507`):** `457.5s`, peak RSS+MPS **`9.178 GB`**, `99,801` Layer 20 AST-mapped code tokens (`487.31 MB`).
- **Discovery Val Preflight Gate:** Literature Complexity Baseline = `0.4913`, Layer 20 Teacher = `0.5463`, Locked Teacher (`L20_reply`, layers `[20]`) = **`0.5463`** (margin **`+0.0550`**).
- **Code `GrassmannianBSF` (`512 × 4D`, `k=6`, 30 epochs on Discovery Train tokens):** Held-out Val FVE = **`0.6734`**, Live Blocks = **`100.0%`** (`512/512`), Peak RAM = `3.419 GB`, Time = `60.3s`.

## 5. 6-Step Orthogonal Onion-Peeling & Manifold Capacity Stretch `kappa(x)`

| Peel Step | Block ID | Residual Val AUROC | Block Val AUROC | Eff. Stable Rank | Stretch Axis & Kink `x*` | Peak Ratio `max/med κ` | Top Bound Pure-AST Motif (`Spearman r`, `p`) |
| :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| 1 | `#216` | 0.5444 | 0.5385 | 2.246 | `rel_guard_depth` (`x*=0.921`) | **2.44x** | `try_body_span_excess` (`r=+0.408`, `p=6.9e-42`) |
| 2 | `#20` | 0.5580 | 0.5195 | 2.150 | `defensive_guard_ratio` (`x*=3.343`) | **2.63x** | `try_body_span_excess` (`r=+0.456`, `p=4.4e-53`) |
| 3 | `#464` | 0.5363 | 0.5276 | 2.282 | `deref_to_guard_ratio` (`x*=0.816`) | **1.97x** | `else_completeness_ratio` (`r=-0.229`, `p=1.5e-13`) |
| 4 | `#432` | 0.5421 | 0.5051 | 2.173 | `if_without_else_ratio` (`x*=0.082`) | **2.28x** | `exec_complexity_per_guard` (`r=-0.252`, `p=4.5e-16`) |
| 5 | `#340` | 0.5594 | 0.4749 | 2.952 | `deref_to_guard_ratio` (`x*=0.816`) | **2.20x** | `exec_complexity_per_guard` (`r=-0.267`, `p=5.9e-18`) |
| 6 | `#102` | 0.5610 | 0.4995 | 2.914 | `if_without_else_ratio` (`x*=0.082`) | **2.00x** | `defensive_guard_ratio` (`r=+0.189`, `p=1.3e-09`) |

**Calibrated Manifold-Stretch Cutoffs (Locked on Discovery Train):** `{"tau_rel_depth": 0.9213, "tau_nesting": 1.2449, "tau_deref_guard": 0.8163, "tau_try_span": 0.4082, "tau_reuse_dist": 0.5986}`

## 6. Exported Zero-AI White-Box AST Biomarker Formula (`<= 10` Weights, `0` Neural Params)

Standardized logistic formula: `logit(x) = +0.0340 + sum_j w_j * (f_j(ast) - mu_j) / sigma_j`, `P(bug) = sigmoid(logit(x))` (`C = 1.0`, Discovery Train 5-fold grouped CV AUROC = `0.6662`).

| Rank | Pure-AST Biomarker | Weight `w_j` | Direction | Train Mean ± SD | Plain-English Structural Mechanism |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `eq_bool_or_none_flag` | `+0.6782` | HIGHER RISK (+) | `0.015 ± 0.121` | Uses `==`/`!=` against singleton `True`/`False`/`None` instead of `is` / direct boolean |
| 2 | `bare_except_flag` | `+0.4810` | HIGHER RISK (+) | `0.077 ± 0.267` | Bare `except:` clause catching BaseException/SystemExit/KeyboardInterrupt |
| 3 | `raise_from_chain_ratio` | `+0.3608` | HIGHER RISK (+) | `0.092 ± 0.288` | Re-raises inside `except:` omitting `from exc`/`from None` exception chaining |
| 4 | `bare_or_broad_except_flag` | `+0.2134` | HIGHER RISK (+) | `0.222 ± 0.416` | Bare `except:` or broad `except Exception:` / `BaseException:` handler present |
| 5 | `resource_outside_with_flag` | `+0.1930` | HIGHER RISK (+) | `0.066 ± 0.249` | Acquires file/socket/lock/tempfile resource outside a `with` context manager |
| 6 | `mutable_default_arg_flag` | `+0.1741` | HIGHER RISK (+) | `0.022 ± 0.146` | Mutable default argument (list/dict/set/call) shared across invocations |
| 7 | `with_context_ratio` | `-0.0795` | PROTECTIVE (-) | `0.023 ± 0.149` | Fraction of acquired resources properly scoped inside `with`/`async with` |
| 8 | `implicit_fallthrough_ratio` | `+0.0663` | HIGHER RISK (+) | `0.083 ± 0.276` | Returns a value on some branch yet can fall off the end returning implicit `None` |
| 9 | `unguarded_index_zero_or_neg_ratio` | `+0.0552` | HIGHER RISK (+) | `0.102 ± 0.294` | Direct literal indexing x[0]/x[-1] without dominating length or try/except guard |

## 7. Head-to-Head Cohort Benchmarks (`Discovery Val` vs. `OPTIMA External` vs. `Parkinson's Control`)

| Cohort | `n` | Literature Complexity Baseline | Frozen `Qwen3-4B` Teacher (`4B` params) | **Distilled Pure-AST Rule (`<= 10` weights, `0` GPU)** | Pure-AST vs. Lit | Retention / Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Discovery Val** | 255 | 0.4902 | 0.5463 | **0.6232** | `+0.1330` (`p=0.002999`) | `266.2%` excess retention |
| **OPTIMA External (Unseen Repos)** | 312 | 0.5536 | 0.5775 | **0.6584** | **`+0.1048`** (`p=0.005497`, 95% CI `[+0.0238, +0.1817]`) | **`204.4%`** excess retention |
| **Parkinson's Typed Refactor Control** *(target `0.50`)* | 240 | 0.8167 (`|dev|=0.3167`) | 0.6199 | **0.4489** (`|dev|=0.0511`) | FP shift `0.0083` vs Lit `0.6167` | **`74.03x`** lower FP elevation |

### Unseen OPTIMA Per-Repository Breakdown & Paired Bug-vs-Fix Win Rate

| Unseen OPTIMA Repo | `n` | Literature Baseline | Frozen `Qwen3-4B` | **Distilled Pure-AST Rule** |
| :--- | :---: | :---: | :---: | :---: |
| `fabric` | 4 | 0.7500 | 0.2500 | **0.7500** |
| `falcon` | 48 | 0.5642 | 0.6163 | **0.6016** |
| `httpx` | 20 | 0.6200 | 0.6500 | **0.6850** |
| `locust` | 60 | 0.4828 | 0.5783 | **0.6722** |
| `marshmallow` | 64 | 0.6211 | 0.5000 | **0.6289** |
| `uvicorn` | 48 | 0.4635 | 0.6554 | **0.6562** |
| `werkzeug` | 68 | 0.6047 | 0.6060 | **0.7085** |

- **Paired `(buggy_before > fixed_after)` Win Rate on OPTIMA (`n = 78` exact pairs):** Distilled Pure-AST = **`64.7%`** vs. Literature Complexity = `56.4%` vs. Frozen `Qwen3-4B` = `52.6%`.

## 8. CPU Microsecond Throughput, Memory & Self-Dogfood Scan (`src/`)

| Engine | Hardware / Dependencies | Throughput | Latency / Function | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **Distilled Pure-AST Scanner** (`standalone_rule.py`) | CPU only · Pure Python stdlib (`0` PyTorch, `0` NumPy) | **`6,338.1 funcs/sec`** | **`157.8 µs`** | **`1,593x`** |
| **Frozen `Qwen3-4B-Instruct-2507`** (`4B` params) | Apple M4 Pro Metal `mps` (`bfloat16`) | `3.98 funcs/sec` | `251,368.1 µs` | `1x` |

### Self-Dogfood Scan of This Repository (`python scripts/ast_biomarker_scan.py src/`)

Scanned `91` Python files (`422` functions) in `0.1963s` (`2,150 funcs/sec`) in an isolated zero-PyTorch subprocess. Top 8 highest-risk functions flagged honestly in our own codebase:

| Rank | File & Lines | Function | Risk Prob | Top Contributing Biomarkers |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `src/neural_mri/server/verify.py:13-68` | `verify` | `0.819` | `raise_from_chain_ratio` (`+1.14`), `resource_outside_with_flag` (`+0.73`) |
| 2 | `src/neural_mri/distill/api.py:304-330` | `create_distill_app` | `0.683` | `resource_outside_with_flag` (`+0.73`), `bare_or_broad_except_flag` (`+0.40`) |
| 3 | `src/neural_mri/models/loader.py:98-116` | `MemoryGuard.__enter__` | `0.683` | `resource_outside_with_flag` (`+0.73`), `bare_or_broad_except_flag` (`+0.40`) |
| 4 | `src/neural_mri/server/app_v2.py:17-252` | `app_for` | `0.683` | `resource_outside_with_flag` (`+0.73`), `bare_or_broad_except_flag` (`+0.40`) |
| 5 | `src/neural_mri/telescope/api.py:535-551` | `create_telescope_app` | `0.683` | `resource_outside_with_flag` (`+0.73`), `bare_or_broad_except_flag` (`+0.40`) |
| 6 | `src/neural_mri/server/app.py:33-172` | `app_for` | `0.609` | `resource_outside_with_flag` (`+0.73`), `unguarded_index_zero_or_neg_ratio` (`+0.17`) |
| 7 | `src/neural_mri/distill/cohort_builder.py:199-239` | `_git_batch_read` | `0.586` | `resource_outside_with_flag` (`+0.73`), `unguarded_index_zero_or_neg_ratio` (`+0.07`) |
| 8 | `src/neural_mri/distill/code_harvest.py:117-318` | `_extract_cohort_features` | `0.563` | `resource_outside_with_flag` (`+0.73`) |

## 9. Archive Integrity & Launch Commands

- **Verified SHA-256 Archive Manifests (`100%` intact):** `{"artifacts/primary_4b_v2_1/archive_before.sha256": 56, "artifacts/primary_4b_v2_2_frozen/archive_v2_1.sha256": 70, "artifacts/primary_4b_v2_3_final/archive_v2_2_frozen.sha256": 51, "artifacts/telescope_4b/archive_v2_3_final.sha256": 59, "artifacts/distill_4b/archive_telescope_4b.sha256": 24}`

### Launch Commands

- **Live UI (`Biomarker Distillation` Observatory):**
  ```bash
  python scripts/run_distillation.py serve --config configs/distill_primary_4b.yaml
  ```
- **Standalone Zero-AI Pure-AST Scanner (`0` PyTorch, `0` GPU):**
  ```bash
  python scripts/ast_biomarker_scan.py src/
  ```
