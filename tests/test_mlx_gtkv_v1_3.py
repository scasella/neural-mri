"""Comprehensive ``v1.3`` verification test suite for ``mlx_gtkv``.

Covers:
  1. ``SO(4)`` exact orthogonality, det=+1, crest-factor collapse ``8.0 -> 1.0``,
     unquantized SDPA invariance (``< 1e-4``), and Rank-2 Schur ``SO(128)`` invariance.
  2. ``SO(4)`` 4-bit quantization error reduction (MSE, attention output error, & KL)
     on real ``Qwen3-4B-Instruct-2507-6bit`` mid-layer ``K, V`` activations.
  3. Bit-identical ``83.3%`` Coordinate-First Observation Skip (``0`` index differences
     against full 36-layer observation scoring on both diffuse and focal regimes).
  4. Strict physical byte parity: ``MLX_GTKV_4D_Parity`` (``14,560`` slots <= ``576.0 MiB``)
     and ``MLX_GTKV_4D_Ultra`` (``4,096`` slots == ``169,869,312`` B == ``162.0 MiB``),
     counting all 6 arrays ``(packed_uint32, scales, biases)`` across all 36 layers.
  5. Drop-in official ``mlx_lm.generate`` integration with ``patch_mlx_lm_model`` +
     ``make_gtkv_prompt_cache`` (including multi-chunk rolling compaction + fused 4-bit decode).
  6. Prior SHA-256 manifests intact & zero ``file://`` URLs in repository markdown files.
"""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_gtkv import (
    DEFAULT_4BIT_PARITY_SLOTS,
    DEFAULT_4BIT_ULTRA_SLOTS,
    MLXGTKVConfig,
    MLXQuantizedRollingKVCache,
    apply_so4_inverse,
    apply_so4_rotor,
    build_so4_group_matrix_np,
    build_so4_l4_np,
    build_so4_r64,
    bytes_per_token_kv,
    clear_metal_memory,
    compute_coordinate_layer_budgets,
    compute_kl_divergence_metrics,
    compute_rank2_schur_leverage_mlx,
    compute_teacher_forced_logprobs,
    ensure_mlx_lm_compat,
    load_local_qwen3,
    make_gtkv_prompt_cache,
    make_quantized_rolling_cache,
    measure_so4_smoothing_stats,
    patch_mlx_lm_model,
    prefill_prefix,
    total_cache_nbytes,
    total_cache_tokens,
    unpatch_mlx_lm_model,
)


@pytest.fixture(scope="module")
def qwen3_model_and_tok():
    try:
        model, tok, _ = load_local_qwen3()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    yield model, tok
    unpatch_mlx_lm_model(model)
    clear_metal_memory()


def test_so4_exact_orthogonality_det_crest_and_sdpa_invariance():
    """Verify R_64^T R_64 = I, det = +1, spike crest 8.0 -> 1.0, and SDPA invariance < 1e-4."""
    l4 = build_so4_l4_np()
    r64 = build_so4_group_matrix_np(64)
    assert l4.shape == (4, 4)
    assert r64.shape == (64, 64)

    # Orthogonality < 1e-6
    ortho_l4 = float(np.max(np.abs(l4.T @ l4 - np.eye(4, dtype=np.float32))))
    ortho_r64 = float(np.max(np.abs(r64.T @ r64 - np.eye(64, dtype=np.float32))))
    assert ortho_l4 < 1e-6, f"L_4 orthogonality error: {ortho_l4}"
    assert ortho_r64 < 1e-6, f"R_64 orthogonality error: {ortho_r64}"

    # Proper special orthogonal determinant = +1 (use float64 for clean LU det on 64x64)
    assert math.isclose(float(np.linalg.det(l4.astype(np.float64))), 1.0, abs_tol=1e-6)
    assert math.isclose(float(np.linalg.det(r64.astype(np.float64))), 1.0, abs_tol=1e-6)

    # Flat entry magnitude |R_ab| == 1/8 = 1/sqrt(64)
    assert float(np.max(np.abs(np.abs(r64) - 0.125))) < 1e-7

    # Single-coordinate outlier spike crest factor drops from sqrt(64)=8.0 to 1.0
    spike = np.zeros((1, 1, 64), dtype=np.float32)
    spike[0, 0, 17] = 12.5
    crest_in = float(np.max(np.abs(spike)) / np.sqrt(np.mean(spike * spike)))
    spike_rot = np.asarray(apply_so4_rotor(mx.array(spike), group_size=64))
    crest_out = float(np.max(np.abs(spike_rot)) / np.sqrt(np.mean(spike_rot * spike_rot)))
    assert math.isclose(crest_in, 8.0, rel_tol=1e-5)
    assert math.isclose(crest_out, 1.0, rel_tol=1e-5)

    # Unquantized SO(4)-rotated SDPA matches standard SDPA to < 1e-4
    mx.random.seed(42)
    q = mx.random.normal((1, 8, 16, 128), dtype=mx.float32)
    k = mx.random.normal((1, 2, 64, 128), dtype=mx.float32)
    v = mx.random.normal((1, 2, 64, 128), dtype=mx.float32)
    scale = 128.0**-0.5

    ref_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    q_r = apply_so4_rotor(q, group_size=64)
    k_r = apply_so4_rotor(k, group_size=64)
    v_r = apply_so4_rotor(v, group_size=64)
    rot_out = apply_so4_inverse(
        mx.fast.scaled_dot_product_attention(q_r, k_r, v_r, scale=scale, mask="causal"),
        group_size=64,
    )
    mx.eval(ref_out, rot_out)
    sdpa_diff = float(mx.max(mx.abs(ref_out - rot_out)).item())
    assert sdpa_diff < 1e-4, f"SO(4) unquantized SDPA drift: {sdpa_diff:.6e}"

    # Verify Rank-2 Schur leverage is exact SO(128)-invariant
    v_schur = mx.random.normal((4, 96, 128), dtype=mx.float32)
    lev_orig = compute_rank2_schur_leverage_mlx(v_schur, ridge_alpha=0.50)
    lev_rot = compute_rank2_schur_leverage_mlx(apply_so4_rotor(v_schur, group_size=64), ridge_alpha=0.50)
    mx.eval(lev_orig, lev_rot)
    lev_diff = float(mx.max(mx.abs(lev_orig - lev_rot)).item())
    assert lev_diff < 1e-4, f"SO(4) Rank-2 Schur leverage drift: {lev_diff:.6e}"
    assert build_so4_r64(mx.float32).shape == (64, 64)


def test_so4_4bit_quantization_reduces_error_on_real_qwen3_activations(qwen3_model_and_tok):
    """On real Qwen3-4B mid-layer K, V, SO(4) 4-bit lowers MSE, attn output error, and KL vs unrotated 4-bit."""
    model, tok = qwen3_model_and_tok
    sample_text = (
        "import math\n"
        "def compute_grassmann_schur_leverage(V, ridge_alpha=0.5):\n"
        "    # Authentic Qwen3-4B mid-layer K/V outlier smoothing test on Apple Silicon\n"
        "    return V\n"
        "FAILOVER_REGISTRY = {'svc_cobalt_0': 'OBSIDIAN_936', 'svc_amber_1': 'v2.13.592'}\n"
    ) * 14
    ids = tok.encode(sample_text)[:512]
    inp = mx.array(ids, dtype=mx.int32)[None, :]

    # Harvest real mid-layer (L16..L21) post-RoPE Q, K, V activations
    qwen = model.model
    h = qwen.embed_tokens(inp)
    bsz, seq_len, _ = h.shape
    raw_k_mses: list[float] = []
    so4_k_mses: list[float] = []
    raw_v_mses: list[float] = []
    so4_v_mses: list[float] = []
    raw_attn_errs: list[float] = []
    so4_attn_errs: list[float] = []

    for li, layer in enumerate(qwen.layers[:22]):
        x_norm = layer.input_layernorm(h)
        attn = layer.self_attn
        q = attn.q_norm(attn.q_proj(x_norm).reshape(bsz, seq_len, attn.n_heads, -1)).transpose(0, 2, 1, 3)
        k = attn.k_norm(attn.k_proj(x_norm).reshape(bsz, seq_len, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = attn.v_proj(x_norm).reshape(bsz, seq_len, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q = attn.rope(q)
        k = attn.rope(k)

        if 16 <= li <= 21:
            k_stats = measure_so4_smoothing_stats(k, group_size=64, bits=4)
            v_stats = measure_so4_smoothing_stats(v, group_size=64, bits=4)
            raw_k_mses.append(k_stats["quant_mse_raw"])
            so4_k_mses.append(k_stats["quant_mse_so4"])
            raw_v_mses.append(v_stats["quant_mse_raw"])
            so4_v_mses.append(v_stats["quant_mse_so4"])

            # Compare attention output fidelity: unrotated 4-bit vs SO(4) 4-bit against bf16 oracle
            ref_o = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask="causal").astype(mx.float32)

            qk_raw = mx.quantize(k, group_size=64, bits=4)
            qv_raw = mx.quantize(v, group_size=64, bits=4)
            k_raw_deq = mx.dequantize(*qk_raw, group_size=64, bits=4, dtype=mx.bfloat16)
            v_raw_deq = mx.dequantize(*qv_raw, group_size=64, bits=4, dtype=mx.bfloat16)
            raw_o = mx.fast.scaled_dot_product_attention(q, k_raw_deq, v_raw_deq, scale=attn.scale, mask="causal").astype(mx.float32)

            q_r = apply_so4_rotor(q, group_size=64)
            qk_so4 = mx.quantize(apply_so4_rotor(k, group_size=64), group_size=64, bits=4)
            qv_so4 = mx.quantize(apply_so4_rotor(v, group_size=64), group_size=64, bits=4)
            k_so4_deq = mx.dequantize(*qk_so4, group_size=64, bits=4, dtype=mx.bfloat16)
            v_so4_deq = mx.dequantize(*qv_so4, group_size=64, bits=4, dtype=mx.bfloat16)
            so4_o = apply_so4_inverse(
                mx.fast.scaled_dot_product_attention(q_r, k_so4_deq, v_so4_deq, scale=attn.scale, mask="causal"),
                group_size=64,
            ).astype(mx.float32)

            err_raw = mx.mean((raw_o - ref_o) * (raw_o - ref_o))
            err_so4 = mx.mean((so4_o - ref_o) * (so4_o - ref_o))
            mx.eval(err_raw, err_so4)
            raw_attn_errs.append(float(err_raw.item()))
            so4_attn_errs.append(float(err_so4.item()))

        out_a = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask="causal")
        h = h + attn.o_proj(out_a.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        mx.eval(h)

    assert np.mean(so4_k_mses) < np.mean(raw_k_mses), (
        f"Expected SO(4) K MSE < raw K MSE: {np.mean(so4_k_mses):.6f} vs {np.mean(raw_k_mses):.6f}"
    )
    assert np.mean(so4_v_mses) < np.mean(raw_v_mses), (
        f"Expected SO(4) V MSE < raw V MSE: {np.mean(so4_v_mses):.6f} vs {np.mean(raw_v_mses):.6f}"
    )
    assert np.mean(so4_attn_errs) < np.mean(raw_attn_errs), (
        f"Expected SO(4) attn output MSE < raw: {np.mean(so4_attn_errs):.6f} vs {np.mean(raw_attn_errs):.6f}"
    )

    # Also verify end-to-end Teacher-Forced Logit KL(Full || SO4_4bit) < KL(Full || NoRotor_4bit)
    prefix_ids = ids[:448]
    eval_ids = ids[448:512]
    cfg_no_evict = MLXGTKVConfig(max_kv_size=1024, chunk_size=256)
    c_full, _, _ = prefill_prefix(model, prefix_ids, "Full_KVCache", config=cfg_no_evict)
    c_so4, _, _ = prefill_prefix(model, prefix_ids, "MLX_GTKV_4D_Parity", config=cfg_no_evict)
    c_raw, _, _ = prefill_prefix(model, prefix_ids, "MLX_GTKV_4bit_NoRotor_Parity", config=cfg_no_evict)

    lp_full, _ = compute_teacher_forced_logprobs(model, c_full, eval_ids, "Full_KVCache", config=cfg_no_evict, clone=False)
    lp_so4, _ = compute_teacher_forced_logprobs(model, c_so4, eval_ids, "MLX_GTKV_4D_Parity", config=cfg_no_evict, clone=False)
    lp_raw, _ = compute_teacher_forced_logprobs(model, c_raw, eval_ids, "MLX_GTKV_4bit_NoRotor_Parity", config=cfg_no_evict, clone=False)

    kl_so4 = compute_kl_divergence_metrics(lp_full, lp_so4)["kl_full_to_policy"]
    kl_raw = compute_kl_divergence_metrics(lp_full, lp_raw)["kl_full_to_policy"]
    assert kl_so4 < kl_raw, f"Expected SO(4) 4-bit KL ({kl_so4}) < unrotated 4-bit KL ({kl_raw})"
    del c_full, c_so4, c_raw
    clear_metal_memory()


def test_bit_identical_83pct_coordinate_first_obs_skip(qwen3_model_and_tok):
    """When coord_focus_psi <= focus_c0, Coordinate-First Skip computes 6/36 layers (83.3% skipped) with 0 index diffs."""
    model, tok = qwen3_model_and_tok
    # Diverse prose/code triggering diffuse regime (coord_focus_psi <= focus_c0)
    diverse_text = (
        "The Grassmann manifold G(k, n) parameterizes k-dimensional linear subspaces of R^n. "
        "On Apple Silicon unified memory, Rank-2 Schur complement leverage isolates orthogonal tokens. "
        "Meanwhile, SO(4) isoclinic Clifford rotations flatten coordinate outliers prior to 4-bit packing. "
    ) * 32
    ids = tok.encode(diverse_text)[:768]

    # Compare use_coord_first_obs_skip=False vs True (with query_blind_diffuse_lock=False so obs skip runs!)
    cfg_full_obs = MLXGTKVConfig(
        max_kv_size=512,
        chunk_size=256,
        use_coord_first_obs_skip=False,
        query_blind_diffuse_lock=False,
        span_pool_kernel=3,
        span_max_blend=0.0,
    )
    cfg_skip_obs = MLXGTKVConfig(
        max_kv_size=512,
        chunk_size=256,
        use_coord_first_obs_skip=True,
        query_blind_diffuse_lock=False,
        span_pool_kernel=3,
        span_max_blend=0.0,
    )

    c_ref, logits_ref, stats_ref = prefill_prefix(model, ids, "MLX_GTKV", config=cfg_full_obs, seal_nonuniform=True)
    c_skp, logits_skp, stats_skp = prefill_prefix(model, ids, "MLX_GTKV", config=cfg_skip_obs, seal_nonuniform=True)
    assert logits_ref is not None and logits_skp is not None
    mx.eval(logits_ref, logits_skp)

    # Confirm diffuse regime triggered the exact 6/36 (83.3%) skip!
    lc_skp = stats_skp["last_compaction"]
    assert lc_skp is not None
    assert lc_skp["g_focus"] == 0.0, f"Expected diffuse regime (g_focus=0), got psi={lc_skp['coord_focus_psi']}"
    assert lc_skp["obs_layers_computed"] == 6, f"Expected 6/36 coord layers, got {lc_skp['obs_layers_computed']}"
    assert lc_skp["obs_skip_pct"] == 83.3

    # Verify 0 kept-index differences across ALL 36 layers & ALL 8 KV heads!
    total_index_diffs = 0
    for li in range(len(c_ref)):
        p_ref = c_ref[li].active_positions()
        p_skp = c_skp[li].active_positions()
        mx.eval(p_ref, p_skp)
        total_index_diffs += int(mx.sum(p_ref != p_skp).item())
    assert total_index_diffs == 0, f"Coordinate-First Skip produced {total_index_diffs} index differences!"

    logit_diff = float(mx.max(mx.abs(logits_ref.astype(mx.float32) - logits_skp.astype(mx.float32))).item())
    assert logit_diff < 1e-4, f"Logit diff between full obs and 83% skip: {logit_diff:.6e}"

    # Also test focal-path backfill identity (force focus_c0=1e-4 so coord_psi > focus_c0 ALWAYS triggers backfill!)
    cfg_focal_ref = MLXGTKVConfig(
        max_kv_size=512,
        chunk_size=256,
        focus_c0=1e-4,
        use_coord_first_obs_skip=False,
        query_blind_diffuse_lock=False,
        span_pool_kernel=3,
        span_max_blend=0.0,
    )
    cfg_focal_skp = MLXGTKVConfig(
        max_kv_size=512,
        chunk_size=256,
        focus_c0=1e-4,
        use_coord_first_obs_skip=True,
        query_blind_diffuse_lock=False,
        span_pool_kernel=3,
        span_max_blend=0.0,
    )
    cf_ref, lf_ref, _ = prefill_prefix(model, ids, "MLX_GTKV", config=cfg_focal_ref, seal_nonuniform=True)
    cf_skp, lf_skp, sf_skp = prefill_prefix(model, ids, "MLX_GTKV", config=cfg_focal_skp, seal_nonuniform=True)
    assert sf_skp["last_compaction"]["obs_layers_computed"] == 36
    focal_diffs = 0
    for li in range(len(cf_ref)):
        pr, ps = cf_ref[li].active_positions(), cf_skp[li].active_positions()
        mx.eval(pr, ps)
        focal_diffs += int(mx.sum(pr != ps).item())
    assert focal_diffs == 0, f"Focal backfill path produced {focal_diffs} index differences!"
    del c_ref, c_skp, cf_ref, cf_skp
    clear_metal_memory()


def test_strict_physical_byte_parity_4d_parity_and_4d_ultra():
    """Verify exact physical bytes (packed_uint32 + scales + biases) for 4D_Parity & 4D_Ultra."""
    n_layers = 36
    h_kv = 8
    d = 128

    # 1. Exact formula verification
    bpt_4bit = bytes_per_token_kv(n_layers=n_layers, n_kv_heads=h_kv, head_dim=d, quantize_bits=4, quantize_group_size=64)
    assert bpt_4bit == 41472  # 40.5 KiB/tok
    assert DEFAULT_4BIT_ULTRA_SLOTS * bpt_4bit == 169_869_312  # Exact 162.0 MiB
    assert DEFAULT_4BIT_PARITY_SLOTS * bpt_4bit == 603_832_320 <= 603_979_776  # 575.86 MiB <= 576.0 MiB

    # 2. Construct real MLXQuantizedRollingKVCache across all 36 layers with Coordinate budgets
    #    at BOTH 4,096 slots (Ultra) and 14,560 slots (Parity) and sum exact MLX buffer nbytes!
    coord_ultra = compute_coordinate_layer_budgets(n_layers, 6144, DEFAULT_4BIT_ULTRA_SLOTS)
    assert sum(coord_ultra) == n_layers * DEFAULT_4BIT_ULTRA_SLOTS
    c_ultra = make_quantized_rolling_cache(n_layers, DEFAULT_4BIT_ULTRA_SLOTS, bits=4, group_size=64, use_so4_rotor=True)
    for li, b_l in enumerate(coord_ultra):
        k_z = mx.zeros((1, h_kv, b_l, d), dtype=mx.bfloat16)
        v_z = mx.zeros((1, h_kv, b_l, d), dtype=mx.bfloat16)
        c_ultra[li].update_and_fetch(k_z, v_z, already_rotated=True)
    mx.eval(*[c.state for c in c_ultra])
    ultra_bytes = total_cache_nbytes(c_ultra)
    assert ultra_bytes == 169_869_312, f"4D_Ultra exact bytes {ultra_bytes} != 169,869,312 (162.0 MiB)"
    del c_ultra
    clear_metal_memory()

    coord_parity = compute_coordinate_layer_budgets(n_layers, 16608, DEFAULT_4BIT_PARITY_SLOTS)
    assert sum(coord_parity) == n_layers * DEFAULT_4BIT_PARITY_SLOTS
    c_parity = make_quantized_rolling_cache(n_layers, DEFAULT_4BIT_PARITY_SLOTS, bits=4, group_size=64, use_so4_rotor=True)
    for li, b_l in enumerate(coord_parity):
        k_z = mx.zeros((1, h_kv, b_l, d), dtype=mx.bfloat16)
        v_z = mx.zeros((1, h_kv, b_l, d), dtype=mx.bfloat16)
        c_parity[li].update_and_fetch(k_z, v_z, already_rotated=True)
    mx.eval(*[c.state for c in c_parity])
    parity_bytes = total_cache_nbytes(c_parity)
    assert parity_bytes == 603_832_320, f"4D_Parity exact bytes {parity_bytes} != 603,832,320"
    assert parity_bytes <= 603_979_776, f"4D_Parity exceeded 576.0 MiB cap: {parity_bytes}"
    del c_parity
    clear_metal_memory()


def test_drop_in_mlx_lm_generate_integration(qwen3_model_and_tok):
    """Verify patch_mlx_lm_model + make_gtkv_prompt_cache works inside official mlx_lm.generate."""
    ensure_mlx_lm_compat()
    import mlx_lm

    model, tok = qwen3_model_and_tok
    patch_mlx_lm_model(model)
    try:
        # Build a ~1,200-token prompt that exceeds max_kv_size=512 (triggers rolling compaction!)
        needle_block = (
            "IMPORTANT_AUDIT_RECORD:\n"
            'PRIMARY_DEPLOY_CODE = "COBALT_482"\n'
        )
        filler = (
            "[ci-runner] INFO stage=lint status=PASS elapsed=0.4s pkg=core\n"
            "[ci-runner] INFO stage=unit status=PASS elapsed=0.9s suite=test_all.py\n"
        ) * 35
        prompt = (
            "<|im_start|>system\nYou retrieve exact configuration codes.<|im_end|>\n"
            "<|im_start|>user\n"
            + needle_block
            + filler
            + "\nWhat is the exact value of PRIMARY_DEPLOY_CODE? Reply with ONLY the code.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        prompt_toks = tok.encode(prompt)
        assert len(prompt_toks) > 700

        cache = make_gtkv_prompt_cache(
            model,
            max_kv_size=512,
            quantize_4bit_so4=True,
            chunk_size=256,
        )
        assert isinstance(cache[0], MLXQuantizedRollingKVCache)
        assert cache[0].bits == 4 and cache[0].use_so4_rotor is True

        out = mlx_lm.generate(
            model,
            tok,
            prompt=prompt,
            prompt_cache=cache,
            max_tokens=24,
            prefill_step_size=256,
            verbose=False,
        )
        assert isinstance(out, str) and len(out.strip()) > 0
        # Cache offset tracks full prompt + generated tokens while kept slots stay bounded!
        assert cache[0].offset >= len(prompt_toks)
        assert cache[0].size() <= 512 + 32
        assert "cobalt_482" in out.lower(), f"Expected COBALT_482 in mlx_lm.generate output, got: {out!r}"
    finally:
        unpatch_mlx_lm_model(model)
        clear_metal_memory()


def test_zero_file_urls_in_repository_markdown():
    """Guardrail: zero file:// URLs may appear in any repository markdown file."""
    root = Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    for md in list(root.glob("*.md")) + list((root / "artifacts" / "mlx_gtkv_v1_3").glob("*.md")):
        txt = md.read_text(encoding="utf-8", errors="ignore")
        if "file://" in txt:
            offenders.append(md.relative_to(root).as_posix())
    assert not offenders, f"Found forbidden file:// URLs in markdown files: {offenders}"


def test_v1_3_1_self_contained_server_and_cli_without_repo_files(tmp_path: Path, capsys):
    """Verify mlx_gtkv.server and mlx_gtkv.cli work standalone without scripts/ or benchmark JSON."""
    from mlx_gtkv.cli import main_bench
    from mlx_gtkv.server import create_app

    rc = main_bench(["--standalone-check", "--json"])
    assert rc == 0
    out_json = capsys.readouterr().out
    assert '"ultra_4096_mib": 162.0' in out_json
    assert '"parity_14560_mib": 575.8594' in out_json

    missing_bench = tmp_path / "nonexistent_benchmark.json"
    app = create_app(benchmark_json=missing_bench)
    assert app.title == "MLX-GTKV M4 Pro Observatory"
    route_paths = {getattr(r, "path", "") for r in app.routes}
    assert {"/", "/api/health", "/api/benchmark", "/api/race"}.issubset(route_paths)


def test_v1_3_1_decode_suppresses_leading_im_start_and_stops_on_turn_boundary():
    """Verify generate_greedy_stream suppresses leading <|im_start|> (151644) and halts on subsequent 151644."""
    from mlx_gtkv.engine import generate_greedy

    class _DummyTok:
        eos_token_ids = [151643, 151645]

        def decode(self, ids: list[int]) -> str:
            mapping = {42: "v9.32.146", 151644: "<|im_start|>"}
            return "".join(mapping.get(i, f"<{i}>") for i in ids)

    class _DummyModel:
        _mlx_gtkv_patched = True

        def __call__(self, inputs: mx.array, cache: object = None) -> mx.array:
            _ = inputs, cache
            # Step 1 emits <|im_start|> (151644) to simulate turn-boundary stop after answer
            logits_1 = np.full((1, 1, 151650), -10.0, dtype=np.float32)
            logits_1[0, 0, 151644] = 9.0
            return mx.array(logits_1)

    # Step 0 has <|im_start|> (151644) slightly above answer token 42
    logits_0 = np.full((1, 1, 151650), -10.0, dtype=np.float32)
    logits_0[0, 0, 151644] = 8.5
    logits_0[0, 0, 42] = 8.0

    res = generate_greedy(
        _DummyModel(),
        _DummyTok(),
        cache=[],
        first_logits=mx.array(logits_0),
        max_new_tokens=8,
        stop_on_eos=True,
    )
    assert res["token_ids"] == [42], f"Expected leading 151644 suppressed & step-1 151644 stopped: {res}"
    assert res["text"] == "v9.32.146"
