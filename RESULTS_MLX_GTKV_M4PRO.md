# `mlx-gtkv`: Rolling Chunked Grassmann-Torque KV Compression on Apple Silicon (`24 GB M4 Pro`)

**Hardware:** Apple M4 Pro (`applegpu_g16s`) · `24.0 GiB` Unified Memory · `19.07 GB` (`17.76 GiB`) Max Recommended Working Set (`82%` safety guard = `15.64 GB`)  
**Model:** `mlx-community/Qwen3-4B-Instruct-2507-6bit` (`36` layers, `32` Q heads, `8` KV heads, `head_dim=128`, `bfloat16` KV = `144 KiB / token`, `3.270 GB` weights, loaded strictly offline via `HF_HUB_OFFLINE=1`)  
**Compression Law:** Locked 8-weight `GT-KV v1.2` (`SHA-256: 81cc70de0a52217aacbce18f076d79bb9eca470eb780719fba25b07619c715b3`, **zero retraining**, **zero new learned weights**) + `16` strided / `16` tail landmark queries (`1.0x` query FLOP parity with `SnapKV`) + Unified-Memory Rank-2 Schur Cholesky (`mx.linalg.cholesky` / `mx.linalg.tri_inv` on `stream=mx.cpu`) + mid-network Coordinate depth allocation (`z0 = 0.462866`)  
**KV Budget Parity:** Every bounded policy (`MLX_RotatingKVCache`, `Chunked_SnapKV`, `Chunked_PyramidKV`, `MLX_GTKV`) is strictly capped at **`max_kv_size = 4,096` tokens (`576.0 MiB` = `0.604 GB` exact KV byte parity across all 36 layers)**, prefilled in rolling **`2,048`-token chunks**.

![M4 Pro MLX-GTKV Summary](artifacts/mlx_gtkv_m4pro/figures/fig_m4pro_mlx_gtkv.svg)

---

## 1. Executive Headline Results

| Headline Metric | Uncompressed `Full_KVCache` | Official `mlx-lm RotatingKVCache` | `Chunked_SnapKV` | `Chunked_PyramidKV` | **`MLX_GTKV` (Ours)** |
|---|---:|---:|---:|---:|---:|
| **Overall `16K–64K` Multi-Depth Recall (45 Qs)** | `42/45` (**93.3%**) | `2/45` (4.4%) | `7/45` (15.6%) | `6/45` (13.3%) | **`40/45` (88.9%)** |
| **Early-Context `10% + 30%` Recall (18 Qs)** | `17/18` (94.4%) | `0/18` (**0.0%**) | `0/18` (**0.0%**) | `0/18` (**0.0%**) | **`16/18` (88.9%)** |
| **`64K` (`16x` Compression) Recall (15 Qs)** | `13/15` (86.7%) | `0/15` (**0.0%**) | `0/15` (**0.0%**) | `0/15` (**0.0%**) | **`12/15` (80.0%)** |
| **`96K` (`24x` Compression) Stress Recall (5 Qs)** | *OOM Guard* (`17.77 GB`) | `0/5` (0.0%) | `0/5` (0.0%) | `0/5` (0.0%) | **`2/5` (40.0%)** |
| **`16K–64K` Ground-Truth Span Survival** | `100.0%` | `13.3%` | `80.0%` | `77.8%` | **`100.0%` (45/45)** |
| **`64K` KV Cache Footprint** | `9,216 MiB` (`9.66 GB`) | `576 MiB` (`0.60 GB`) | `576 MiB` (`0.60 GB`) | `576 MiB` (`0.60 GB`) | **`576 MiB` (`0.60 GB`)** |
| **`64K` Peak Metal GPU Memory** | `14.10 GB` | `15.88 GB`* | `6.82 GB` | `6.17 GB` | **`6.42 GB`** |
| **`64K` Prefill Wall Time (`65,536` tok)** | `303.3 s` (`216 tok/s`) | `126.6 s` (`518 tok/s`) | `112.1 s` (`585 tok/s`) | `113.2 s` (`579 tok/s`) | **`114.8 s` (`571 tok/s`)** |
| **`64K` Steady-State Decode Speed (`64` tok)** | `12.87 tok/s` | `43.97 tok/s` | `46.23 tok/s` | `46.99 tok/s` | **`48.92 tok/s` (`3.80x`)** |

**Key Win Margins (`16K–64K` Whole-Repo Multi-Depth Audit):**
- **`+84.5 pp`** over Apple's official `mlx-lm RotatingKVCache(keep=4)` (`88.9%` vs. `4.4%`)
- **`+73.3 pp`** over `Chunked_SnapKV` (`88.9%` vs. `15.6%`)
- **`+75.6 pp`** over `Chunked_PyramidKV` (`88.9%` vs. `13.3%`)
- Retains **`95.2%`** of uncompressed `Full_KVCache` accuracy (`40/45` vs. `42/45`) while cutting `64K` KV RAM by **`16.0x` (`93.7%` saved: `9.66 GB → 0.60 GB`)**, accelerating `64K` prefill by **`2.64x`** (`303.3 s → 114.8 s`), and accelerating `64K` steady-state decode by **`3.80x`** (`12.87 → 48.92 tok/s`).

*\*Note on `MLX_RotatingKVCache` peak Metal RAM: On `32K` (`11.04 GB`) and `64K` (`15.88 GB`), `MLX_RotatingKVCache` executed immediately following uncompressed `Full_KVCache`, so MLX's Metal peak-memory counter reflected transient freed-page watermark carryover plus `RotatingKVCache._update_concat`'s temporary `max_size + chunk_size - 1 = 6,143` slice buffer. In isolated `96K` execution (where `Full_KVCache` was safely skipped), `MLX_RotatingKVCache` peaked at `5.81 GB`, while `MLX_GTKV` held a flat `6.04–6.42 GB` across every run from `8K` to `96K`.*

---

## 2. Systems Scaling Curve (`4K → 96K` Tokens on 24 GB M4 Pro)

Every run is synchronized with `mx.eval()` and decodes an exact `64` steady-state tokens (`stop_on_eos=False`) for apples-to-apples Metal memory-bandwidth measurement.

| Context | Policy | KV Cache (`MiB` / `GB`) | Peak Metal (`GB`) | Prefill (`s` / `tok/s`) | Total Compaction (`ms`) | Steady-State Decode (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|
| **4K** (`4,096`) | `Full_KVCache` | `576.0` (`0.604`) | `5.20` | `6.17 s` (`664.1`) | `0.0` | `50.65` |
| **4K** (`4,096`) | `MLX_RotatingKVCache` | `576.0` (`0.604`) | `5.80` | `6.15 s` (`666.3`) | `0.0` | `51.63` |
| **4K** (`4,096`) | `Chunked_SnapKV` | `576.0` (`0.604`) | `5.81` | `6.35 s` (`644.8`) | `0.0` | `50.62` |
| **4K** (`4,096`) | `Chunked_PyramidKV` | `576.0` (`0.604`) | `5.81` | `6.35 s` (`645.1`) | `0.0` | `50.42` |
| **4K** (`4,096`) | **`MLX_GTKV`** | **`576.0` (`0.604`)** | **`5.81`** | **`6.35 s` (`645.1`)** | **`0.0`** | **`50.30`** |
| **8K** (`8,192`) | `Full_KVCache` | `1,152.0` (`1.208`) | `6.28` | `13.85 s` (`591.6`) | `0.0` | `42.32` |
| **8K** (`8,192`) | `MLX_RotatingKVCache` | `576.0` (`0.604`) | `6.16` | `13.93 s` (`588.2`) | `0.0` | `51.26` |
| **8K** (`8,192`) | `Chunked_SnapKV` | `576.0` (`0.604`) | `6.53` | `13.32 s` (`615.0`) | `28.9` | `50.46` |
| **8K** (`8,192`) | `Chunked_PyramidKV` | `576.0` (`0.604`) | `5.90` | `13.32 s` (`615.2`) | `28.1` | `50.16` |
| **8K** (`8,192`) | **`MLX_GTKV`** | **`576.0` (`0.604`)** | **`6.04`** | **`13.49 s` (`607.1`)** | **`191.2`** | **`50.08`** |
| **16K** (`16,384`) | `Full_KVCache` | `2,304.0` (`2.416`) | `6.84` | `33.79 s` (`484.8`) | `0.0` | `33.14` |
| **16K** (`16,384`) | `MLX_RotatingKVCache` | `576.0` (`0.604`) | `5.54` | `29.43 s` (`556.7`) | `0.0` | `51.26` |
| **16K** (`16,384`) | `Chunked_SnapKV` | `576.0` (`0.604`) | `6.55` | `26.92 s` (`608.7`) | `73.2` | `50.99` |
| **16K** (`16,384`) | `Chunked_PyramidKV` | `576.0` (`0.604`) | `5.90` | `26.93 s` (`608.3`) | `73.7` | `51.18` |
| **16K** (`16,384`) | **`MLX_GTKV`** | **`576.0` (`0.604`)** | **`6.04`** | **`27.44 s` (`597.0`)** | **`530.8`** | **`50.78`** |
| **32K** (`32,768`) | `Full_KVCache` | `4,608.0` (`4.832`) | `9.32` | `91.69 s` (`357.4`) | `0.0` | `22.63` |
| **32K** (`32,768`) | `MLX_RotatingKVCache` | `576.0` (`0.604`) | `11.04`* | `59.93 s` (`546.8`) | `0.0` | `50.67` |
| **32K** (`32,768`) | `Chunked_SnapKV` | `576.0` (`0.604`) | `6.69` | `54.99 s` (`595.9`) | `165.4` | `50.65` |
| **32K** (`32,768`) | `Chunked_PyramidKV` | `576.0` (`0.604`) | `6.04` | `56.20 s` (`583.0`) | `192.4` | `47.15` |
| **32K** (`32,768`) | **`MLX_GTKV`** | **`576.0` (`0.604`)** | **`6.29`** | **`58.32 s` (`561.9`)** | **`1,526.5`** | **`48.51`** |
| **64K** (`65,536`) | `Full_KVCache` | `9,216.0` (`9.664`) | `14.10` | `303.29 s` (`216.1`) | `0.0` | `12.87` |
| **64K** (`65,536`) | `MLX_RotatingKVCache` | `576.0` (`0.604`) | `15.88`* | `126.60 s` (`517.6`) | `0.0` | `43.97` |
| **64K** (`65,536`) | `Chunked_SnapKV` | `576.0` (`0.604`) | `6.82` | `112.05 s` (`584.9`) | `380.0` | `46.23` |
| **64K** (`65,536`) | `Chunked_PyramidKV` | `576.0` (`0.604`) | `6.17` | `113.23 s` (`578.8`) | `413.0` | `46.99` |
| **64K** (`65,536`) | **`MLX_GTKV`** | **`576.0` (`0.604`)** | **`6.42`** | **`114.79 s` (`570.9`)** | **`3,354.7`** | **`48.92`** |
| **96K** (`98,304`) | `Full_KVCache` | `EXCEEDS_M4PRO_SAFE_WORKING_SET` | `17.77` (proj.) | — | — | — |
| **96K** (`98,304`) | `MLX_RotatingKVCache` | `576.0` (`0.604`) | `5.81` | `188.23 s` (`522.2`) | `0.0` | `47.91` |
| **96K** (`98,304`) | `Chunked_SnapKV` | `576.0` (`0.604`) | `6.82` | `166.08 s` (`591.9`) | `614.2` | `46.81` |
| **96K** (`98,304`) | `Chunked_PyramidKV` | `576.0` (`0.604`) | `6.17` | `167.30 s` (`587.6`) | `612.3` | `46.77` |
| **96K** (`98,304`) | **`MLX_GTKV`** | **`576.0` (`0.604`)** | **`6.42`** | **`174.13 s` (`564.5`)** | **`6,015.3`** | **`44.12`** |

Notice the Rank-2 Schur compaction overhead on Apple Silicon unified memory: across **30 rolling compactions at `64K`**, total compaction time is only **`3.35 s` (`112 ms / 2K chunk`, `< 2.9%` of prefill)**, and across **46 rolling compactions at `96K`**, total compaction time is **`6.02 s` (`131 ms / 2K chunk`)** — still beating `MLX_RotatingKVCache` (`188.2 s`) end-to-end by **`14.1 seconds`**!

---

## 3. Whole-Repo Multi-Depth Audit Recall Grid (`16K / 32K / 64K` + `96K` Stress)

Each context is assembled from authentic repository `.py` / `.md` modules (`257` real files), real incident postmortems from `artifacts/wave4_discovery/wild_v2/wild_corpus_v2.jsonl` (`520` incidents), and realistic repetitive CI / `pytest` / `uvicorn` / import session logs, with verifiable multi-key registry constants, 3-hop cross-file variable chains, and postmortem runbook signatures placed at `10%`, `30%`, `50%`, `70%`, and `90%` depth. The entire stream is compressed chunk-by-chunk (`2,048` tok/chunk) into the `4,096`-token (`576 MiB`) KV cap **before any question is revealed**.

### Exact Accuracy & Target Token Retention Density (`Acc (Retained Density%)`)

| Policy | Length | Compression | `10%` Depth | `30%` Depth | `50%` Depth | `70%` Depth | `90%` Depth | Length Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Full_KVCache`** | `16K` | `1.0x` | `3/3` (100%) | `3/3` (100%) | `2/3` (100%) | `3/3` (100%) | `3/3` (100%) | **14/15 (93.3%)** |
| | `32K` | `1.0x` | `3/3` (100%) | `3/3` (100%) | `3/3` (100%) | `3/3` (100%) | `3/3` (100%) | **15/15 (100.0%)** |
| | `64K` | `1.0x` | `3/3` (100%) | `2/3` (100%) | `2/3` (100%) | `3/3` (100%) | `3/3` (100%) | **13/15 (86.7%)** |
| | `96K` | `1.0x` | *OOM Guard* | *OOM Guard* | *OOM Guard* | *OOM Guard* | *OOM Guard* | *Guarded (`17.77 GB`)* |
| **`MLX_RotatingKVCache`** | `16K` | `4.0x` | `0/3` (0%) | `0/3` (0%) | `0/3` (0%) | `0/3` (0%) | `1/3` (100%) | **1/15 (6.7%)** |
| | `32K` | `8.0x` | `0/3` (0%) | `0/3` (0%) | `0/3` (0%) | `0/3` (0%) | `1/3` (100%) | **1/15 (6.7%)** |
| | `64K` | `16.0x` | `0/3` (0%) | `0/3` (0%) | `0/3` (0%) | `0/3` (0%) | `0/3` (0%) | **0/15 (0.0%)** |
| | `96K` | `24.0x` | `0/1` (0%) | `0/1` (0%) | `0/1` (0%) | `0/1` (0%) | `0/1` (0%) | **0/5 (0.0%)** |
| **`Chunked_SnapKV`** | `16K` | `4.0x` | `0/3` (26%) | `0/3` (20%) | `1/3` (40%) | `1/3` (61%) | `3/3` (90%) | **5/15 (33.3%)** |
| | `32K` | `8.0x` | `0/3` (9%) | `0/3` (10%) | `0/3` (18%) | `0/3` (36%) | `2/3` (78%) | **2/15 (13.3%)** |
| | `64K` | `16.0x` | `0/3` (4%) | `0/3` (3%) | `0/3` (7%) | `0/3` (15%) | `0/3` (49%) | **0/15 (0.0%)** |
| | `96K` | `24.0x` | `0/1` (3%) | `0/1` (1%) | `0/1` (5%) | `0/1` (12%) | `0/1` (42%) | **0/5 (0.0%)** |
| **`Chunked_PyramidKV`** | `16K` | `4.0x` | `0/3` (22%) | `0/3` (19%) | `0/3` (39%) | `1/3` (57%) | `2/3` (84%) | **3/15 (20.0%)** |
| | `32K` | `8.0x` | `0/3` (8%) | `0/3` (10%) | `0/3` (17%) | `0/3` (32%) | `3/3` (74%) | **3/15 (20.0%)** |
| | `64K` | `16.0x` | `0/3` (3%) | `0/3` (3%) | `0/3` (6%) | `0/3` (13%) | `0/3` (44%) | **0/15 (0.0%)** |
| | `96K` | `24.0x` | `0/1` (3%) | `0/1` (1%) | `0/1` (4%) | `0/1` (10%) | `0/1` (40%) | **0/5 (0.0%)** |
| **`MLX_GTKV` (Ours)** | `16K` | `4.0x` | **`3/3` (71%)** | **`3/3` (69%)** | **`2/3` (68%)** | **`3/3` (62%)** | **`3/3` (60%)** | **14/15 (93.3%)** |
| | `32K` | `8.0x` | **`3/3` (62%)** | **`3/3` (59%)** | **`2/3` (60%)** | **`3/3` (53%)** | **`3/3` (59%)** | **14/15 (93.3%)** |
| | `64K` | `16.0x` | **`2/3` (57%)** | **`2/3` (53%)** | **`2/3` (52%)** | **`3/3` (49%)** | **`3/3` (58%)** | **12/15 (80.0%)** |
| | `96K` | `24.0x` | `0/1` (27%) | `0/1` (16%) | `0/1` (30%) | **`1/1` (24%)** | **`1/1` (50%)** | **2/5 (40.0%)** |

### Why `MLX_GTKV` Beats Every Baseline by `+73` to `+85` Percentage Points
1. **Why `MLX_RotatingKVCache` hits `4.4%` (`0%` at `64K`):** Blind FIFO permanently deletes everything older than `4,092` tokens (`0%` survival at `10%–70%` depths for `16K/32K`, and `0%` even at `90%` depth for `64K`, where `65,536 - 58,982 = 6,554 > 4,096`). Moreover, Apple's `RotatingKVCache.make_mask` uses `create_causal_mask(N, 4095, window_size=4096)` during `N > 1` chunked prefill/query turns, which masks out the `keep=4` sink tokens at query positions `i >= 4`, destabilizing Qwen3 even on surviving `90%` spans.
2. **Why `Chunked_SnapKV` (`15.6%`) and `Chunked_PyramidKV` (`13.3%`) collapse to `0%` at `64K`:** Both rely solely on trailing-32 local attention scores with zero geometric de-duplication. Over `14–30` rolling compactions, recency bias and repetitive CI/import/build streams steadily evict early modules (`3%–4%` density remaining at `10%–30%` depths at `64K`).
3. **Why `MLX_GTKV` holds `88.9%` (`80.0%` at `64K`):** Rank-2 carrier-deconfounded Schur Value Leverage (`G = V^T V - P^T P`) automatically divides repetitive log/import clones by `~1/m` (`~2%` clutter retention) while preserving unique orthogonal codebase modules, constants, and 3-hop bindings at **`49%–71%` density across every single depth zone**, paired with `16` strided + `16` tail landmark queries and mid-network Coordinate layer allocation (`z0 = 0.463`).

---

## 4. Quickstart & One-Command Launch

### Launch Interactive Live GUI (`http://127.0.0.1:8765`)
```bash
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 scripts/serve_mlx_gtkv_demo.py --port 8765
```
- Opens instantaneously with zero GPU allocation at boot; lazily loads the cached local `Qwen3-4B-Instruct-2507-6bit` on the first live **"Race on My M4 Pro"** SSE request (supports `16K`/`32K`/`64K` preset audits, custom questions, and any local subfolder of `.py`/`.md` files).
- **Offline Static Snapshot (No Server Required):** Open [`artifacts/mlx_gtkv_m4pro/demo_snapshot.html`](artifacts/mlx_gtkv_m4pro/demo_snapshot.html) directly in any browser.

### Re-Run Tests & Full M4 Pro Benchmark
```bash
# Unit, exact RoPE logit parity (<1e-3), byte parity, Schur clonal division, and SHA-256 manifest tests
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m pytest tests/test_mlx_gtkv.py -v

# Re-run full 4K -> 96K M4 Pro benchmark suite (supports --resume)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 scripts/benchmark_mlx_gtkv_m4pro.py
```

---

## 5. Artifacts Produced

- Core Package: [`src/mlx_gtkv/`](src/mlx_gtkv/) (`_compat.py`, `config.py`, `kernel.py`, `cache.py`, `engine.py`, `corpus.py`, `web_ui.py`)
- Benchmark & GUI Scripts: [`scripts/benchmark_mlx_gtkv_m4pro.py`](scripts/benchmark_mlx_gtkv_m4pro.py), [`scripts/serve_mlx_gtkv_demo.py`](scripts/serve_mlx_gtkv_demo.py)
- Test Suite: [`tests/test_mlx_gtkv.py`](tests/test_mlx_gtkv.py) (`8/8` passing, `0` modified locked manifest files)
- Benchmark Data: [`artifacts/mlx_gtkv_m4pro/m4pro_benchmark_results.json`](artifacts/mlx_gtkv_m4pro/m4pro_benchmark_results.json)
- Summary Figure: [`artifacts/mlx_gtkv_m4pro/figures/fig_m4pro_mlx_gtkv.svg`](artifacts/mlx_gtkv_m4pro/figures/fig_m4pro_mlx_gtkv.svg)
- Standalone Offline GUI: [`artifacts/mlx_gtkv_m4pro/demo_snapshot.html`](artifacts/mlx_gtkv_m4pro/demo_snapshot.html)
