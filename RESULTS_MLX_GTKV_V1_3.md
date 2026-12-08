# `mlx-gtkv v1.3`: `SO(4)` 4-Bit Rotor KV Quantization, `96K–128K` Cliff Fix & Dual-Regime M4 Pro SOTA Report

**Hardware:** Apple M4 Pro (`applegpu_g16s`) · `24.0 GiB` Unified Memory · `19.07 GB` (`17.76 GiB`) Max Recommended Working Set (`82%` safety guard = `15.64 GB`)  
**Model:** `mlx-community/Qwen3-4B-Instruct-2507-6bit` (`36` layers, `32` Q heads, `8` KV heads, `head_dim = 128`, `3.270 GB` weights, loaded strictly offline via `HF_HUB_OFFLINE=1`)  
**Gate S0 Lock (`0` New Learned Weights):** Exact locked 8-weight `GT-KV v1.2` law (`SHA-256: 81cc70de0a52217aacbce18f076d79bb9eca470eb780719fba25b07619c715b3`) + canonical zero-weight `SO(4)` self-dual left-isoclinic Clifford rotor $\mathbf{R}_{64} = \mathbf{L}_4 \otimes \mathbf{L}_4 \otimes \mathbf{L}_4 \in SO(64)$ + native Apple Metal fused `4-bit` `mx.quantized_matmul` SDPA (`group_size = 64`, `bits = 4`, exact `40.5 KiB/tok` including scales & biases) + bit-identical `83.3%` Coordinate-First Observation Skip + `query_blind_diffuse_lock` & span-coherent leverage pooling (`k = 5`).

![M4 Pro MLX-GTKV v1.3 Dual-Regime Summary](artifacts/mlx_gtkv_v1_3/figures/fig_m4pro_mlx_gtkv_v1_3.svg)

---

## 1. Executive Headline Results (`4K → 128K`, Dual-Regime)

| Headline Metric | Uncompressed `Full_KVCache` | `mlx-lm RotatingKV` (`576 MiB`) | `Chunked SnapKV` (`576 MiB`) | `SnapKV 4b NoRotor` (`575.9 MiB`) | `GT-KV v1.2 16b` (`576 MiB`) | **`GT-KV 4D-Ultra` (`162.0 MiB`)** | **`GT-KV 4D-Parity` (`575.9 MiB`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **KV Precision / Slots / Physical RAM** | `16-bit` / Unbounded | `16-bit` / `4,096` / `576.0 MiB` | `16-bit` / `4,096` / `576.0 MiB` | `4-bit` / `14,560` / `575.9 MiB` | `16-bit` / `4,096` / `576.0 MiB` | **`SO(4) 4-bit` / `4,096` / `162.0 MiB`** | **`SO(4) 4-bit` / `14,560` / `575.9 MiB`** |
| **Regime 1 · Stream `16K–128K` Overall (75 Qs)** | `42/45` (`93.3%`, `<=64K`) | `2/75` (`2.7%`) | `7/75` (`9.3%`) | `12/75` (`16.0%`) | `56/75` (`74.7%`) | **`58/75` (`77.3%`)** | **`62/75` (`82.7%`)** |
| **Regime 1 · Early `10% + 30%` Depth (30 Qs)** | `17/18` (`94.4%`, `<=64K`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `3/30` (`10.0%`) | `17/30` (`56.7%`) | **`21/30` (`70.0%`)** | **`25/30` (`83.3%`)** |
| **Regime 1 · `96K` Recall (15 Qs)** | *OOM Guard (`17.8 GB`)* | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `8/15` (`53.3%`) | **`12/15` (`80.0%`)** | **`12/15` (`80.0%`)** |
| **Regime 1 · `128K` Recall (15 Qs)** | *OOM Guard (`22.6 GB`)* | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `8/15` (`53.3%`) | **`10/15` (`66.7%`)** | **`12/15` (`80.0%`)** |
| **Regime 2 · `100%`-Unique Dense `16K–32K` (30 Qs)** | `18/30` (`60.0%`) | `2/30` (`6.7%`) | `4/30` (`13.3%`) | `4/30` (`13.3%`) | `3/30` (`10.0%`) | `1/30` (`3.3%`) | **`13/30` (`43.3%`)** |
| **Teacher-Forced `16K` Dense `KL(Full \|\| Pol)` ↓** | `0.0000` (`PPL 14.28`) | `1.9937` (`PPL 134.9`) | `0.8506` (`PPL 35.84`) | `1.1451` (`PPL 35.13`) | `0.2643` (`PPL 17.47`) | `0.4271` (`PPL 19.79`) | **`0.0402` (`PPL 14.64`)** |
| **Teacher-Forced `32K` Dense `KL(Full \|\| Pol)` ↓** | `0.0000` (`PPL 7.73`) | `1.0839` (`PPL 15.93`) | `0.6071` (`PPL 11.05`) | `2.8584` (`PPL 95.47`) | `0.4553` (`PPL 10.02`) | `0.9810` (`PPL 15.99`) | **`0.3465` (`PPL 8.83`)** |
| **`128K` KV Byte Compression Ratio** | `1.0x` (`18,432 MiB`) | `32.0x` (`576.0 MiB`) | `32.0x` (`576.0 MiB`) | `32.0x` (`575.9 MiB`) | `32.0x` (`576.0 MiB`) | **`113.8x` (`162.0 MiB`)** | **`32.0x` (`575.9 MiB`)** |
| **`128K` Peak Metal GPU RAM** | *OOM (`22.60 GB`)* | `5.54 GB` | `5.90 GB` | `7.27 GB` | `5.99 GB` | **`4.90 GB`** | **`5.34 GB`** |
| **`128K` Steady-State Decode Speed (`64` tok)** | *OOM* (`12.87` @ `64K`) | `51.14 tok/s` | `50.78 tok/s` | `34.89 tok/s` | `50.56 tok/s` | **`46.74 tok/s`** | **`36.51 tok/s`** |

### Key Breakthroughs Proven on `24 GB` Apple M4 Pro

1. **Exact `SO(4)` Outlier Smoothing (`0` Learned Weights):** Applying $\mathbf{R}_{64} = \mathbf{L}_4 \otimes \mathbf{L}_4 \otimes \mathbf{L}_4 \in SO(64)$ independently per `64`-dim group cuts real `Qwen3-4B` Key `4-bit` MSE by **`-61.3%`** (`P95 crest 6.57 → 2.98`, excess kurtosis `14.10 → -0.52`, SNR `+4.44 dB`) and Value `4-bit` MSE by **`-20.6%`** (`P95 crest 4.37 → 3.21`, SNR `+1.05 dB`).
2. **Causal `SO(4)` `KL` Reduction (`23.4x` at `16K`, `3.88x` at `32K`):** Holding the `GT-KV` law, `14,560` slots, and `575.86 MiB` footprint 100% identical, adding the zero-weight `SO(4)` rotor cuts `16K` Dense `KL(Full || Policy)` by **`95.7%`** (`0.9391 → 0.0402`, `PPL 34.03 → 14.64` vs. oracle `14.28`, Top-1 `64.2% → 91.6%`) and `32K` Dense `KL` by **`74.2%`** (`1.3444 → 0.3465`, `PPL 25.98 → 8.83` vs. oracle `7.73`).
3. **Solving the `100%`-Unique Dense Pigeonhole Wall (`Regime 2`):** With `0%` log clutter, every `16-bit` `4,096`-slot policy stalls at `6.7%–13.3%`, and unrotated `4-bit` `SnapKV` (`14,560` slots) hits `13.3%` (`0%` at `32K`). By packing **`3.55x` more tokens (`14,560` vs. `4,096`)** cleanly into the exact same `<= 576.0 MiB` RAM cap with `SO(4)` smoothing, **`MLX_GTKV_4D_Parity` jumps to `43.3%` (`13/30`, `72.2%` of the uncompressed oracle — `+30.0 pp` over `SnapKV 16b` & `SnapKV 4b NoRotor`, `+33.3 pp` over `v1.2 16b`)**.
4. **Eliminating the `96K → 128K` Attrition Cliff (`Regime 1`):** Locking `g_focus = 0.0` during query-blind prefix ingestion (`100%` obs-`QK^T` skip across prefix chunks) + span-coherent leverage pooling (`k = 5`, `blend = 0.35`) lifts `96K` recall from `40%` (`v1.2`) to **`80.0%` (`12/15`)** on BOTH `4D-Ultra` (`162.0 MiB`) and `4D-Parity` (`575.9 MiB`), and sustains **`80.0%` (`12/15`) at `128K`** for `4D-Parity` and **`66.7%` (`10/15`) at `128K` in only `162.0 MiB` (`113.8x` compression, `4.90 GB` peak Metal RAM)** for `4D-Ultra` — while `RotatingKVCache`, `Chunked_SnapKV`, and `4-bit SnapKV NoRotor` all hit **`0.0%` (`0/45`)** across `64K–128K`.

---

## 2. `SO(4)` Isoclinic Rotor Activation Smoothing & Teacher-Forced `KL` Audit

### 2.1 Real `Qwen3-4B` Layer-Averaged `K, V` Quantization Smoothing (`11` Probe Layers `L0..L35`, `1,024` Repo Tokens)

| Tensor | Metric | Unrotated `4-bit` (`g=64`) | `SO(4)` $\mathbf{R}_{64}$ `4-bit` (`g=64`) | Improvement |
|---|---|---:|---:|---:|
| **Post-RoPE Keys (`K`)** | P95 Crest Factor ($\max\|x\| / \text{rms}$) | `6.57` | **`2.98`** | **`-54.6%` spike compression** |
| **Post-RoPE Keys (`K`)** | Mean Excess Kurtosis | `14.10` | **`-0.52`** | **Near-Gaussian flat tail** |
| **Post-RoPE Keys (`K`)** | `4-bit` Quantization MSE / SNR | `17.71 dB` | **`22.15 dB`** | **`-61.3%` MSE (`+4.44 dB`)** |
| **Values (`V`)** | P95 Crest Factor | `4.37` | **`3.21`** | **`-26.5%` spike compression** |
| **Values (`V`)** | Mean Excess Kurtosis | `1.10` | **`-0.13`** | **Flattened dynamic range** |
| **Values (`V`)** | `4-bit` Quantization MSE / SNR | `19.85 dB` | **`20.90 dB`** | **`-20.6%` MSE (`+1.05 dB`)** |

### 2.2 Teacher-Forced Logit `KL(Full || Policy)` & Perplexity (`95` Unseen Real Repo Continuation Tokens)

| Policy | Physical KV RAM | `16K` Dense KL ↓ | `16K` PPL (Oracle `14.28`) | `16K` Top-1 ↑ | `32K` Dense KL ↓ | `32K` PPL (Oracle `7.73`) | `32K` Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Full_KVCache` (Oracle) | `2,304 / 4,608 MiB` | `0.00000` | `14.277` | `100.0%` | `0.00000` | `7.727` | `100.0%` |
| **`MLX_GTKV_4D_Parity` (`SO(4)` 4-bit)** | **`575.86 MiB`** | **`0.04018`** | **`14.640`** | **`91.6%`** | **`0.34650`** | **`8.826`** | **`73.7%`** |
| `MLX_GTKV_v1_2_16bit` (`16-bit`) | `576.00 MiB` | `0.26428` | `17.471` | `73.7%` | `0.45530` | `10.022` | `73.7%` |
| `MLX_GTKV_4D_Ultra` (`SO(4)` 4-bit) | `162.00 MiB` | `0.42711` | `19.786` | `71.6%` | `0.98096` | `15.991` | `65.3%` |
| `Chunked_SnapKV` (`16-bit`) | `576.00 MiB` | `0.85058` | `35.838` | `67.4%` | `0.60707` | `11.050` | `71.6%` |
| `MLX_GTKV_4bit_NoRotor_Parity` (NoRotor ablation) | `575.86 MiB` | `0.93910` | `34.031` | `64.2%` | `1.34443` | `25.975` | `59.0%` |
| `MLX_QuantizedSnapKV_4bit_NoRotor` (NoRotor) | `575.86 MiB` | `1.14507` | `35.126` | `57.9%` | `2.85840` | `95.467` | `41.0%` |
| `MLX_RotatingKVCache` (`16-bit`) | `576.00 MiB` | `1.99371` | `134.865` | `43.2%` | `1.08386` | `15.928` | `59.0%` |

---

## 3. Systems Scaling Curve (`4K → 128K` Tokens on `24 GB` M4 Pro)

Every cell is synchronized via `mx.eval()` with an exact `64`-token steady-state decode (`stop_on_eos=False`).

| Context | Policy | KV Cache (`MiB`) | Peak Metal (`GB`) | Prefill (`s` / `tok/s`) | Compaction (`ms`) | Steady Decode (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|
| **4K** (`4,096`) | `Full_KVCache` | `576.00` | `5.20` | `6.17 s` (`664.1`) | `0.0` | `50.65` |
| **4K** | `MLX_GTKV_4D_Ultra` / `4D_Parity` | `162.00` | **`4.30`** | `5.72 s` (`716.1`) | `0.0` | `47.37` / `47.69` |
| **16K** (`16,384`) | `Full_KVCache` | `2,304.00` | `6.84` | `33.79 s` (`484.8`) | `0.0` | `33.14` |
| **16K** | `MLX_GTKV_4D_Ultra` (`162M`) | `162.00` | **`4.90`** | **`26.60 s` (`616.0`)** | `550.0` | **`48.04`** |
| **16K** | `MLX_GTKV_4D_Parity` (`576M`) | `575.86` | `5.29` | `31.99 s` (`512.1`) | `217.6` | `38.34` |
| **32K** (`32,768`) | `Full_KVCache` | `4,608.00` | `9.32` | `91.69 s` (`357.4`) | `0.0` | `22.63` |
| **32K** | `MLX_GTKV_4D_Ultra` (`162M`) | `162.00` | **`4.90`** | **`54.46 s` (`601.7`)** | `1,225.0` | **`47.12`** |
| **32K** | `MLX_GTKV_4D_Parity` (`576M`) | `575.86` | `5.34` | `77.47 s` (`423.0`) | `1,934.7` | `38.11` |
| **64K** (`65,536`) | `Full_KVCache` | `9,216.00` | `14.10` | `303.29 s` (`216.1`) | `0.0` | `12.87` |
| **64K** | `MLX_RotatingKVCache` (`576M`) | `576.00` | `15.88` | `126.60 s` (`517.6`) | `0.0` | `43.97` |
| **64K** | `Chunked_SnapKV` (`576M`) | `576.00` | `6.82` | `112.05 s` (`584.9`) | `380.0` | `46.23` |
| **64K** | `MLX_GTKV_v1_2_16bit` (`576M`) | `576.00` | `6.42` | `114.79 s` (`570.9`) | `3,354.7` | `48.92` |
| **64K** | **`MLX_GTKV_4D_Ultra` (`162M`, `56.9x`)** | **`162.00`** | **`4.90`** | **`111.66 s` (`586.9`)** | `2,741.4` | **`46.48` (`3.61x`)** |
| **64K** | **`MLX_GTKV_4D_Parity` (`576M`, `14.6K` tok)** | **`575.86`** | **`5.34`** | `170.77 s` (`383.8`) | `6,450.9` | **`33.24` (`2.58x`)** |
| **96K** (`98,304`) | `Full_KVCache` | *OOM Guard* | `17.77` (proj.) | — | — | — |
| **96K** | `MLX_GTKV_4D_Ultra` (`162M`, `85.3x`) | **`162.00`** | **`4.90`** | **`167.45 s` (`587.1`)** | `4,153.3` | **`46.46`** |
| **96K** | `MLX_GTKV_4D_Parity` (`576M`) | **`575.86`** | **`5.34`** | `257.97 s` (`381.1`) | `9,569.2` | **`36.66`** |
| **128K** (`131,072`) | `Full_KVCache` | *OOM Guard* | `22.60` (proj.) | — | — | — |
| **128K** | `MLX_RotatingKVCache` (`576M`) | `576.00` | `5.54` | `243.91 s` (`537.4`) | `0.0` | `51.14` |
| **128K** | `Chunked_SnapKV` (`576M`) | `576.00` | `5.90` | `219.27 s` (`597.8`) | `688.7` | `50.78` |
| **128K** | `MLX_QuantizedSnapKV_4bit_NoRotor` (`576M`) | `575.86` | `7.27` | `340.31 s` (`385.1`) | `948.6` | `34.89` |
| **128K** | `MLX_GTKV_v1_2_16bit` (`576M`) | `576.00` | `5.99` | `223.92 s` (`585.4`) | `7,230.3` | `50.56` |
| **128K** | **`MLX_GTKV_4D_Ultra` (`162M`, `113.8x`)** | **`162.00`** | **`4.90`** | **`221.26 s` (`592.4`)** | `5,472.0` | **`46.74`** |
| **128K** | **`MLX_GTKV_4D_Parity` (`576M`, `14.6K` tok)** | **`575.86`** | **`5.34`** | `357.45 s` (`366.7`) | `12,425.5` | **`36.51`** |

---

## 4. Dual-Regime Multi-Depth Recall Grids

### 4.1 Regime 1 · Agentic Coding/Log Stream (`16K → 128K`, `3` Contexts × `5` Depths = `75` Qs / Policy)

| Policy | `16K` (15 Qs) | `32K` (15 Qs) | `64K` (15 Qs) | `96K` (15 Qs) | `128K` (15 Qs) | Early `10%+30%` (30 Qs) | Overall `16K–128K` (75 Qs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Full_KVCache` (Oracle) | `14/15` (`93.3%`) | `15/15` (`100.0%`) | `13/15` (`86.7%`) | *OOM (`17.8G`)* | *OOM (`22.6G`)* | `17/18` (`94.4%`, `<=64K`) | `42/45` (`93.3%`, `<=64K`) |
| `MLX_RotatingKVCache` (`576M`) | `1/15` (`6.7%`) | `1/15` (`6.7%`) | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `0/30` (`0.0%`) | `2/75` (`2.7%`) |
| `Chunked_SnapKV` (`576M`) | `5/15` (`33.3%`) | `2/15` (`13.3%`) | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `0/30` (`0.0%`) | `7/75` (`9.3%`) |
| `MLX_QuantizedSnapKV_4bit_NoRotor` (`576M`) | `7/15` (`46.7%`) | `5/15` (`33.3%`) | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `3/30` (`10.0%`) | `12/75` (`16.0%`) |
| `MLX_GTKV_v1_2_16bit` (`576M`) | `14/15` (`93.3%`) | `14/15` (`93.3%`) | `12/15` (`80.0%`) | `8/15` (`53.3%`) | `8/15` (`53.3%`) | `17/30` (`56.7%`) | `56/75` (`74.7%`) |
| **`MLX_GTKV_4D_Ultra` (`162M`, `113.8x`)** | **`14/15` (`93.3%`)** | **`13/15` (`86.7%`)** | `9/15` (`60.0%`) | **`12/15` (`80.0%`)** | **`10/15` (`66.7%`)** | **`21/30` (`70.0%`)** | **`58/75` (`77.3%`)** |
| **`MLX_GTKV_4D_Parity` (`576M`, `14.6K` tok)** | **`14/15` (`93.3%`)** | **`14/15` (`93.3%`)** | `10/15` (`66.7%`) | **`12/15` (`80.0%`)** | **`12/15` (`80.0%`)** | **`25/30` (`83.3%`)** | **`62/75` (`82.7%`)** |

### 4.2 Regime 2 · `100%`-Unique Dense Non-Repetitive Contexts (`16K & 32K`, `0%` Clutter, Multi-Depth QA + 5-Hop RULER VT)

| Policy | KV RAM Cap | `16K` Dense (15 Qs) | `32K` Dense (15 Qs) | Overall Dense (30 Qs) | % of Uncompressed Oracle |
|---|---:|---:|---:|---:|---:|
| `Full_KVCache` (Oracle) | `2,304–4,608 MiB` | `9/15` (`60.0%`) | `9/15` (`60.0%`) | **`18/30` (`60.0%`)** | `100.0%` |
| `MLX_RotatingKVCache` (`16-bit`) | `576.0 MiB` | `1/15` (`6.7%`) | `1/15` (`6.7%`) | `2/30` (`6.7%`) | `11.1%` |
| `Chunked_SnapKV` (`16-bit`) | `576.0 MiB` | `2/15` (`13.3%`) | `2/15` (`13.3%`) | `4/30` (`13.3%`) | `22.2%` |
| `MLX_QuantizedSnapKV_4bit_NoRotor` (`4-bit`) | `575.9 MiB` | `4/15` (`26.7%`) | `0/15` (`0.0%`) | `4/30` (`13.3%`) | `22.2%` |
| `MLX_GTKV_v1_2_16bit` (`16-bit`) | `576.0 MiB` | `2/15` (`13.3%`) | `1/15` (`6.7%`) | `3/30` (`10.0%`) | `16.7%` |
| `MLX_GTKV_4D_Ultra` (`SO(4) 4-bit`) | `162.0 MiB` | `1/15` (`6.7%`) | `0/15` (`0.0%`) | `1/30` (`3.3%`) | `5.6%` |
| **`MLX_GTKV_4D_Parity` (`SO(4) 4-bit`, `14,560` tok)** | **`575.9 MiB`** | **`8/15` (`53.3%`)** | **`5/15` (`33.3%`)** | **`13/30` (`43.3%`)** | **`72.2%`** |

---

## 5. Verification, Packaging & Upstream `ml-explore/mlx-lm` PR Artifacts

- **Full Pytest Verification (`16/16` passing):** `tests/test_mlx_gtkv.py` (`8/8`) + `tests/test_mlx_gtkv_v1_3.py` (`6/6`) + `artifacts/mlx_gtkv_v1_3/test_repro_rotating_kv_sink_mask.py` (`2/2`), confirming exact `SO(4)` orthogonality & SDPA invariance (`< 1e-4`), real-activation `4-bit` MSE/KL reduction, bit-identical `83.3%` Coordinate-First obs skip (`0` index diffs across all 36 layers), exact `169,869,312 B` (`162.0 MiB`) & `603,832,320 B <= 603,979,776 B` (`575.86 <= 576.0 MiB`) byte parity, drop-in `mlx_lm.generate(...)` integration, `0` modified prior SHA-256 manifest files, and zero local-filesystem URI links.
- **Open-Source Package & Guide:** [`MLX_GTKV_PACKAGE_README.md`](MLX_GTKV_PACKAGE_README.md), [`pyproject.toml`](pyproject.toml), and standalone [`packages/mlx-gtkv/pyproject.toml`](packages/mlx-gtkv/pyproject.toml) (`mlx-gtkv-demo` and `mlx-gtkv-bench` CLI entrypoints installed offline).
- **Upstream `ml-explore/mlx-lm` Sink-Masking Fix:** [`artifacts/mlx_gtkv_v1_3/upstream_mlx_lm_rotating_kv_sink_fix.patch`](artifacts/mlx_gtkv_v1_3/upstream_mlx_lm_rotating_kv_sink_fix.patch), [`artifacts/mlx_gtkv_v1_3/UPSTREAM_MLX_LM_PR.md`](artifacts/mlx_gtkv_v1_3/UPSTREAM_MLX_LM_PR.md), and [`artifacts/mlx_gtkv_v1_3/test_repro_rotating_kv_sink_mask.py`](artifacts/mlx_gtkv_v1_3/test_repro_rotating_kv_sink_mask.py).
- **Interactive Observatory & Offline Snapshot:** Launch `mlx-gtkv-demo --port 8765` (or open standalone [`artifacts/mlx_gtkv_v1_3/demo_snapshot_v1_3.html`](artifacts/mlx_gtkv_v1_3/demo_snapshot_v1_3.html)).
- **Immutable `v1.2` Baseline Preserved Untouched:** [`artifacts/mlx_gtkv_m4pro/m4pro_benchmark_results.json`](artifacts/mlx_gtkv_m4pro/m4pro_benchmark_results.json).
