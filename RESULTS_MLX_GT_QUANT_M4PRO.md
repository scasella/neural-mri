# Apple Silicon M4 Pro MLX Mixed `{2, 3, 4}`-Bit Quantized Checkpoint Benchmark Showcase

## 1. Executive Summary & Hardware Environment

- **Hardware:** `Apple M4 Pro` (`applegpu_g16s`, `24.0 GiB` unified memory, `100%` offline zero-network execution).
- **Cross-Species Zero-Shot Transfer:** Mid-depth + output-bottleneck Grassmannian-Torque mixed `{2, 3, 4}`-bit sensitivity allocation transferred **100% zero-shot** from `Qwen3-4B` to `ibm-granite/granite-3.1-2b-instruct` (pure unquantized `16.000 bpw` `bfloat16` source).
- **Stock `mlx_lm.load()` Checkpoints:** Exported using standard `mlx.nn.QuantizedLinear(group_size=128, bits in {2, 3, 4}, mode='affine')` per-layer `config['quantization']` dictionaries with `0.00e+00` reload logit drift, verifiable via [`scripts/verify_mlx_gt_quant_checkpoints.py`](scripts/verify_mlx_gt_quant_checkpoints.py).

## 2. Model 1 — `ibm-granite/granite-3.1-2b-instruct` (Pure 16-Bit Source, 100% Zero-Shot Transfer)

| Variant | Effective `bpw` | Packed Size (`MiB`) | WikiText-2 PPL | Continuation `KL` (nats) | `GSM8K` Greedy EM (`N=80`) | Prefill (`tok/s`) | Decode (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BF16_Oracle` | `16.000` | `4832.33` | `7.8648` | `0.0000` | `62.50%` (`50/80`) | `1344.0` | `42.3` |
| `MLX_Uniform_3bit_RTN` | `3.251` | `981.82` | `13.5704` | `0.8357` | `12.50%` (`10/80`) | `1212.9` | `122.2` |
| `MLX_Stock_Mixed_3_4` | `3.392` | `1024.32` | `12.3291` | `0.5842` | `11.25%` (`9/80`) | `1185.1` | `124.6` |
| `MLX_GPTQ_OBS_3bit` | `3.249` | `981.32` | `10.0945` | `0.5140` | `11.25%` (`9/80`) | `1181.8` | `124.7` |
| `MLX_GT_Full_3bit` | `3.249` | `981.32` | `9.6753` | `0.4327` | `37.50%` (`30/80`) | `1103.3` | `119.9` |
| `MLX_RTN_Mixed234_2p5bit` | `2.858` | `863.32` | `89.7182` | `2.4011` | `1.25%` (`1/80`) | `1218.2` | `138.4` |
| `MLX_GPTQ_OBS_2p5bit` | `2.858` | `863.32` | `12.4040` | `0.8323` | `3.75%` (`3/80`) | `1216.5` | `140.5` |
| `MLX_GT_Full_2p5bit` | `2.858` | `863.32` | `47.0888` | `2.6436` | `1.25%` (`1/80`) | `1218.5` | `138.5` |
| `MLX_GPTQ_OBS_Sink_2p5bit` | `2.858` | `863.32` | `12.7714` | `0.9352` | `2.50%` (`2/80`) | `1216.3` | `141.0` |
| `MLX_GT_Full_Sink_2p5bit` | `2.858` | `863.32` | `12.3622` | `0.7647` | `5.00%` (`4/80`) | `1231.5` | `138.4` |

### Granite-3.1-2B Paired Duels (`GT_Full` Strictly `<= Baseline` Packed Bytes)

- **Clean 3.0-Bit (`MLX_GT_Full_3bit` vs `MLX_Uniform_3bit_RTN`):** Byte delta `-523520` B, WikiText-2 PPL `-3.8951` (`95% CI [-4.3206, -3.4958]`, `p = 3.53e-12`), `KL` `-0.4030` nats (`p = 4.66e-10`), `GSM8K` **`+25.00 pp`** (`McNemar p = 3.59e-05`).
- **Clean 3.0-Bit (`MLX_GT_Full_3bit` vs `MLX_Stock_Mixed_3_4`):** Byte delta `-45088000` B (`43.0 MiB` smaller), WikiText-2 PPL `-2.6538` (`p = 3.53e-12`), `KL` `-0.1516` nats (`p = 1.33e-03`), `GSM8K` **`+26.25 pp`** (`McNemar p = 4.92e-05`).
- **Clean 3.0-Bit (`MLX_GT_Full_3bit` vs `MLX_GPTQ_OBS_3bit`):** Byte delta `0` B, WikiText-2 PPL `-0.4192` (`95% CI [-0.5112, -0.3268]`, `p = 7.96e-10`), `KL` `-0.0813` nats (`p = 1.06e-03`), `GSM8K` **`+26.25 pp`** (`27` vs `6` discordant wins, `McNemar p = 3.24e-04`).
- **Sink-Corrupted 2.55-Bit (`MLX_GT_Full_Sink_2p5bit` vs `MLX_GPTQ_OBS_Sink_2p5bit`):** Byte delta `0` B, WikiText-2 PPL `-0.4092` (`p = 3.94e-04`), `KL` `-0.1704` nats (`p = 1.14e-03`), `GSM8K` `+2.50 pp`.
- **Clean 2.55-Bit Whole-Matrix Boundary (`MLX_GT_Full_2p5bit` vs `MLX_GPTQ_OBS_2p5bit` & `MLX_RTN_Mixed234_2p5bit`):** Beats `RTN` by `-42.63` PPL (`47.09` vs `89.72`), while trailing `GPTQ_OBS_2p5bit` (`12.40` PPL) because stock `QuantizedLinear` assigns one bit-width per entire matrix (`down_proj` drops to `2.75b` on clean `2.55b` vs `2.95b` under sink guard and `3.05b` at `3.0b`).

## 3. Model 2 — `Qwen3-4B-Instruct-2507` Baselines & `16K` Dual-Stack `mlx-gtkv v1.3.1` Pairing

| Variant | Effective `bpw` | Packed Size (`MiB`) | WikiText-2 PPL | Continuation `KL` (nats) | `GSM8K` Greedy EM (`N=80`) | Prefill (`tok/s`) | Decode (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3_6bit_Anchor` | `16.000` | `7672.25` | `9.5924` | `0.0000` | `72.50%` (`58/80`) | `864.8` | `27.7` |
| `MLX_Uniform_3bit_RTN` | `3.251` | `1558.72` | `21.6955` | `0.7121` | `28.75%` (`23/80`) | `773.9` | `99.8` |
| `MLX_Stock_Mixed_3_4` | `3.374` | `1617.79` | `17.3926` | `0.5899` | `35.00%` (`28/80`) | `771.1` | `97.2` |

- **Clean `LEACE` Erasure & `16K–128K` Dual-Stack KV Compatibility:** Relative `LEACE` covariance residual `8.96e-15`. Every exported `mlx_lm` mixed `{2, 3, 4}`-bit checkpoint pairs drop-in with `mlx-gtkv v1.3.1` (`162.0 MiB` `4D SO(4)` KV cache at `16K–128K` context; see [`RESULTS_MLX_GTKV_V1_3.md`](RESULTS_MLX_GTKV_V1_3.md) and [`artifacts/mlx_gtkv_v1_3/m4pro_v1_3_benchmark_results.json`](artifacts/mlx_gtkv_v1_3/m4pro_v1_3_benchmark_results.json)).

## 4. Candid Scope & Standalone Checkpoint Verification

1. **Why Output-Bottleneck & Mid-Depth Protection Rescues Reasoning (`+26.25 pp` GSM8K):** Raw Hessian `OBS` allocates `4.00b` to `q_proj` and `3.15–3.20b` to `gate/up_proj` while starving residual-stream output bottlenecks (`o_proj = 2.08b`, `down_proj = 2.35b`). Protecting `W10.1-L1` mid-depth Coordinate layers and residual output projections keeps `o_proj = 4.00b`, `k/v_proj = 4.00b`, and `down_proj = 3.05b` at identical `981.3 MiB` (`3.249 bpw`).
2. **Standalone Loader & Benchmark Verifier (`0` Custom Quantizer Kernels Required):** Verify the locked showcase telemetry offline or load any exported `mlx_lm` mixed `{2, 3, 4}`-bit directory on Apple Silicon Metal:
   ```bash
   # Offline verification of locked M4 Pro showcase JSON & statistical duels (0 GPU required)
   .venv/bin/python scripts/verify_mlx_gt_quant_checkpoints.py --verify-showcase-json

   # Live Apple Silicon Metal verification on any exported mlx_lm mixed {2, 3, 4}-bit checkpoint directory
   .venv/bin/python scripts/verify_mlx_gt_quant_checkpoints.py --checkpoint-dir <path/to/mlx_checkpoint>
   ```

Figure: `artifacts/mlx_gt_quant_m4pro/figures/fig_m4pro_mlx_gt_quant.svg`
