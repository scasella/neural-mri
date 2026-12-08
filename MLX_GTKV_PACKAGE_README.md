# `mlx-gtkv` (`v1.3.0`) — Grassmann-Torque + `SO(4)` 4-Bit Rotor KV Compression for Apple Silicon (`MLX`)

Drop-in long-context KV-cache compressor for Apple Silicon `mlx-lm` combining:

1. **Locked 8-Weight Grassmann-Torque Law (`GT-KV v1.2`)** (`0` new learned weights, zero retraining) with Apple Silicon unified-memory Rank-2 Schur Cholesky (`stream=mx.cpu` Accelerate AMX) and mid-network Coordinate depth allocation (`z_0 = 0.462866`).
2. **Canonical `SO(4)` Self-Dual Clifford Rotor ($\mathbf{R}_{64} = \mathbf{L}_4 \otimes \mathbf{L}_4 \otimes \mathbf{L}_4 \in SO(64)$)** aligned to `group_size = 64` native Metal `4-bit` fused `mx.quantized_matmul` attention — flattening channel spikes (`-61.3%` Key 4-bit MSE, `23.4x` lower 16K logit `KL` vs. unrotated 4-bit) with **zero per-step KV dequantization during decode**.
3. **Bit-Identical `83.3%` Coordinate-First Observation Skip** & **`96K–128K` Cliff Fix** (`query_blind_diffuse_lock` + span-coherent leverage pooling).

---

## 5-Line Quickstart (Drop-In `mlx-lm`)

```python
import mlx_lm
from mlx_gtkv import make_gtkv_prompt_cache, patch_mlx_lm_model

model, tokenizer = mlx_lm.load("mlx-community/Qwen3-4B-Instruct-2507-6bit")
patch_mlx_lm_model(model)
cache = make_gtkv_prompt_cache(model, max_kv_bytes_mb=576.0, quantize_4bit_so4=True)
print(mlx_lm.generate(model, tokenizer, prompt=long_prompt, prompt_cache=cache, max_tokens=64))
```

- Set `max_kv_bytes_mb=576.0, quantize_4bit_so4=True` for **`4D-Parity`** (`14,560` tokens in `575.9 MiB` — **`3.55x` more KV slots at identical `576 MiB` RAM**).
- Set `max_kv_bytes_mb=162.0, quantize_4bit_so4=True` (or `max_kv_size=4096`) for **`4D-Ultra`** (`162.0 MiB` — **`56.9x` @ `64K`, `85.3x` @ `96K`, `113.8x` @ `128K`** at `< 5.0 GB` peak Metal GPU RAM).

---

## Architecture Overview

```text
Incoming Post-RoPE Q, K, V (bfloat16)
   │
   ├─► Canonical SO(4) Clifford Rotor R_64 = L_4 ⊗ L_4 ⊗ L_4  (0 learned weights; |R_ab| = 1/8)
   │      q_rot = q R_head,  k_rot = k R_head,  v_rot = v R_head
   │
   ├─► Native Metal 4-bit Group Quantization (group_size=64, bits=4 -> 40.5 KiB/tok across 36L)
   │      Stored contiguously as (packed_uint32, scales_bf16, biases_bf16) + monotonic RoPE offset
   │
   ├─► Rolling Compaction (when K_cur > max_kv_size):
   │      • Query-blind prefix chunks: 100% obs-QK^T skip -> pure Rank-2 Schur V-leverage (SO(128)-invariant!)
   │      • Query turns: 83.3% Coordinate-First Obs Skip (L16..L21 gate; bit-identical 0-diff!)
   │      • Unified-memory GPU Gram + Accelerate AMX Cholesky (<= 280 MB scratch RAM)
   │
   └─► Autoregressive L == 1 Decode:
          Fused mx.quantized_matmul SDPA directly over uint32 4-bit memory (0 KV dequant!)
          -> single inverse rotor out = out_rot R_head^T -> o_proj
```

---

## Verified `24 GB` Apple M4 Pro Benchmarks (`Qwen3-4B-Instruct-2507-6bit`)

| Policy (`<= 576 MiB` Cap) | Physical KV RAM | Stream `16K–128K` (75 Qs) | Stream `128K` (15 Qs) | `100%`-Unique Dense `16K–32K` (30 Qs) | `16K` Dense `KL` ↓ | `128K` Peak Metal | `128K` Decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Full_KVCache` (Oracle) | `2.3–18.4 GiB` | `93.3%` (`<=64K`) | *OOM (`22.6 GB`)* | `60.0%` | `0.0000` | *OOM* | `12.87 t/s` (`64K`) |
| `mlx-lm RotatingKVCache` | `576.0 MiB` | `2.7%` | `0.0%` | `6.7%` | `1.9937` | `5.54 GB` | `51.14 tok/s` |
| `Chunked_SnapKV` (`16-bit`) | `576.0 MiB` | `9.3%` | `0.0%` | `13.3%` | `0.8506` | `5.90 GB` | `50.78 tok/s` |
| `SnapKV 4-bit NoRotor` | `575.9 MiB` | `16.0%` | `0.0%` | `13.3%` | `1.1451` | `7.27 GB` | `34.89 tok/s` |
| `MLX-GTKV v1.2` (`16-bit`) | `576.0 MiB` | `74.7%` | `53.3%` | `10.0%` | `0.2643` | `5.99 GB` | `50.56 tok/s` |
| **`MLX-GTKV 4D-Ultra` (`SO(4)` 4-bit)** | **`162.0 MiB`** | **`77.3%`** | **`66.7%`** | `3.3%` | `0.4271` | **`4.90 GB`** | **`46.74 tok/s`** |
| **`MLX-GTKV 4D-Parity` (`SO(4)` 4-bit)** | **`575.9 MiB`** | **`82.7%`** | **`80.0%`** | **`43.3%`** | **`0.0402`** | **`5.34 GB`** | **`36.51 tok/s`** |

---

## Installation & CLI

```bash
# Offline editable install from repo root or standalone package directory:
pip install -e packages/mlx-gtkv --no-build-isolation --no-deps
# or:
pip install -e . --no-build-isolation --no-deps

# Launch the Interactive Observatory GUI & Live M4 Pro SSE Race Arena:
mlx-gtkv-demo --host 127.0.0.1 --port 8765

# Run the Dual-Regime M4 Pro Benchmark Suite (supports --resume):
mlx-gtkv-bench

# Run full verification test suite (16 tests):
pytest -v tests/test_mlx_gtkv.py tests/test_mlx_gtkv_v1_3.py artifacts/mlx_gtkv_v1_3/test_repro_rotating_kv_sink_mask.py
```

See [`RESULTS_MLX_GTKV_V1_3.md`](RESULTS_MLX_GTKV_V1_3.md) for full depth-by-length tables and [`artifacts/mlx_gtkv_v1_3/UPSTREAM_MLX_LM_PR.md`](artifacts/mlx_gtkv_v1_3/UPSTREAM_MLX_LM_PR.md) for the upstream `ml-explore/mlx-lm` `RotatingKVCache` sink-masking bugfix patch.
