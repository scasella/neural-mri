"""Unified Rolling Chunked Prefill, Compaction, Continuation, KL Audit & Streaming Decode Engine.

Supports ``v1.2`` (16-bit) and ``v1.3`` (``SO(4)`` 4-bit fused quantized KV, ``83%`` Coordinate-First
Observation Skip, and ``96K -> 128K`` cliff-fix) policies:
  1. ``Full_KVCache``                   — 100% uncompressed official ``mlx-lm`` ``KVCache``
  2. ``MLX_RotatingKVCache``            — official ``mlx-lm`` ``RotatingKVCache(keep=4)`` (StreamingLLM)
  3. ``Chunked_SnapKV``                 — rolling 2048 chunks + trailing-32 SnapKV scoring (16-bit)
  4. ``Chunked_PyramidKV``              — rolling 2048 chunks + trailing-32 SnapKV + Layer-0 pyramid (16-bit)
  5. ``MLX_GTKV``                       — locked 8-weight ``GT-KV`` respecting caller's ``MLXGTKVConfig``
  6. ``MLX_GTKV_v1_2_16bit``            — exact ``v1.2`` 16-bit ``4,096``-slot baseline (``576.0 MiB``)
  7. ``MLX_GTKV_4D_Ultra``              — ``SO(4)`` 4-bit ``4,096`` slots (``162.0 MiB``, ``56.9x-113.8x``)
  8. ``MLX_GTKV_4D_Parity``             — ``SO(4)`` 4-bit ``14,560`` slots (``575.86 MiB <= 576.0 MiB``)
  9. ``MLX_QuantizedSnapKV_4bit_NoRotor`` — unrotated 4-bit SnapKV ablation (``14,560`` slots, ``575.86 MiB``)
 10. ``MLX_GTKV_4bit_NoRotor_Parity``   — unrotated 4-bit GT-KV ablation (``14,560`` slots, ``575.86 MiB``)
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any, Callable, Generator, Literal, Optional, Sequence

import mlx.core as mx

from mlx_gtkv._compat import (
    clear_metal_memory,
    ensure_mlx_lm_compat,
    get_active_metal_bytes,
    get_peak_metal_bytes,
    reset_peak_metal_memory,
)
from mlx_gtkv.cache import (
    MLXQuantizedRollingKVCache,
    MLXRollingKVCache,
    TrackedFullKVCache,
    TrackedRotatingKVCache,
    clone_prompt_cache,
    make_quantized_rolling_cache,
    make_rolling_cache,
    total_cache_nbytes,
    total_cache_tokens,
)
from mlx_gtkv.config import (
    DEFAULT_4BIT_PARITY_SLOTS,
    DEFAULT_4BIT_ULTRA_SLOTS,
    MLXGTKVConfig,
)
from mlx_gtkv.kernel import (
    avg_pool_1d_replicate,
    compute_coord_focus_psi,
    compute_coordinate_layer_budgets,
    compute_focus_c_v1_2,
    compute_gt_kv_scores_per_layer,
    compute_pyramid_layer_budgets,
    coord_band_indices,
    select_topk_keep_indices,
)
from mlx_gtkv.rotor import apply_so4_inverse, apply_so4_rotor

PolicyName = Literal[
    "Full_KVCache",
    "MLX_RotatingKVCache",
    "Chunked_SnapKV",
    "Chunked_PyramidKV",
    "MLX_GTKV",
    "MLX_GTKV_v1_2_16bit",
    "MLX_GTKV_4D_Ultra",
    "MLX_GTKV_4D_Parity",
    "MLX_QuantizedSnapKV_4bit_NoRotor",
    "MLX_GTKV_4bit_NoRotor_Parity",
]

ALL_POLICIES: tuple[PolicyName, ...] = (
    "Full_KVCache",
    "MLX_RotatingKVCache",
    "Chunked_SnapKV",
    "Chunked_PyramidKV",
    "MLX_GTKV",
)

BOUNDED_POLICIES: tuple[PolicyName, ...] = (
    "MLX_RotatingKVCache",
    "Chunked_SnapKV",
    "Chunked_PyramidKV",
    "MLX_GTKV",
)

V1_3_POLICIES: tuple[PolicyName, ...] = (
    "Full_KVCache",
    "MLX_RotatingKVCache",
    "Chunked_SnapKV",
    "MLX_QuantizedSnapKV_4bit_NoRotor",
    "MLX_GTKV_v1_2_16bit",
    "MLX_GTKV_4D_Ultra",
    "MLX_GTKV_4D_Parity",
)


def is_gtkv_policy(policy: str) -> bool:
    return policy in (
        "MLX_GTKV",
        "MLX_GTKV_v1_2_16bit",
        "MLX_GTKV_4D_Ultra",
        "MLX_GTKV_4D_Parity",
        "MLX_GTKV_4bit_NoRotor_Parity",
    )


def resolve_policy_config(policy: PolicyName, config: MLXGTKVConfig | None = None) -> MLXGTKVConfig:
    """Resolve effective ``MLXGTKVConfig`` for a named policy while honoring explicit overrides."""
    if config is None:
        if policy == "MLX_GTKV_v1_2_16bit":
            return MLXGTKVConfig.v1_2_16bit()
        if policy == "MLX_GTKV_4D_Ultra":
            return MLXGTKVConfig.v1_3_4d_ultra(max_kv_size=DEFAULT_4BIT_ULTRA_SLOTS)
        if policy == "MLX_GTKV_4D_Parity":
            return MLXGTKVConfig.v1_3_4d_parity(max_kv_size=DEFAULT_4BIT_PARITY_SLOTS)
        if policy == "MLX_QuantizedSnapKV_4bit_NoRotor":
            return MLXGTKVConfig(
                max_kv_size=DEFAULT_4BIT_PARITY_SLOTS,
                quantize_bits=4,
                quantize_group_size=64,
                use_so4_rotor=False,
                use_coord_first_obs_skip=False,
                query_blind_diffuse_lock=False,
            )
        if policy == "MLX_GTKV_4bit_NoRotor_Parity":
            return MLXGTKVConfig.v1_3_4d_parity(max_kv_size=DEFAULT_4BIT_PARITY_SLOTS, use_so4_rotor=False)
        return MLXGTKVConfig()

    # Honor explicit config, ensuring named 4-bit policies enable quantization/rotor as named
    if policy == "MLX_GTKV_v1_2_16bit":
        return dataclasses.replace(
            config,
            quantize_bits=None,
            use_so4_rotor=False,
            query_blind_diffuse_lock=False,
            span_pool_kernel=3,
            span_max_blend=0.0,
        )
    if policy in ("MLX_GTKV_4D_Ultra", "MLX_GTKV_4D_Parity"):
        bits = config.quantize_bits if config.quantize_bits is not None else 4
        return dataclasses.replace(config, quantize_bits=bits, use_so4_rotor=True)
    if policy in ("MLX_QuantizedSnapKV_4bit_NoRotor", "MLX_GTKV_4bit_NoRotor_Parity"):
        bits = config.quantize_bits if config.quantize_bits is not None else 4
        return dataclasses.replace(config, quantize_bits=bits, use_so4_rotor=False)
    return config


def make_policy_cache(
    model: Any,
    policy: PolicyName,
    *,
    config: MLXGTKVConfig | None = None,
    full_prealloc_tokens: int | None = None,
) -> list[Any]:
    cfg = resolve_policy_config(policy, config)
    n_layers = len(model.layers)
    if policy == "Full_KVCache":
        step = max(256, int(full_prealloc_tokens)) if full_prealloc_tokens else 256
        return [TrackedFullKVCache(step=step) for _ in range(n_layers)]
    if policy == "MLX_RotatingKVCache":
        return [TrackedRotatingKVCache(max_size=cfg.max_kv_size, keep=cfg.k_sink) for _ in range(n_layers)]
    if policy in (
        "Chunked_SnapKV",
        "Chunked_PyramidKV",
        "MLX_GTKV",
        "MLX_GTKV_v1_2_16bit",
        "MLX_GTKV_4D_Ultra",
        "MLX_GTKV_4D_Parity",
        "MLX_QuantizedSnapKV_4bit_NoRotor",
        "MLX_GTKV_4bit_NoRotor_Parity",
    ):
        if cfg.quantize_bits is not None:
            return make_quantized_rolling_cache(
                n_layers=n_layers,
                max_kv_size=cfg.max_kv_size,
                bits=int(cfg.quantize_bits),
                group_size=int(cfg.quantize_group_size),
                use_so4_rotor=bool(cfg.use_so4_rotor),
                gtkv_config=cfg if is_gtkv_policy(policy) else None,
            )
        return make_rolling_cache(
            n_layers=n_layers,
            max_kv_size=cfg.max_kv_size,
            gtkv_config=cfg if is_gtkv_policy(policy) else None,
        )
    raise ValueError(f"Unknown policy: {policy!r}")


def _build_obs_query_indices(
    chunk_len: int,
    *,
    policy: PolicyName,
    is_query_turn: bool,
    config: MLXGTKVConfig,
) -> mx.array:
    """Select ``<= 32`` query indices inside the current chunk ``[0 .. chunk_len - 1]``."""
    w_eff = min(int(config.w_obs), int(chunk_len))
    if (not is_gtkv_policy(policy)) or is_query_turn or chunk_len <= w_eff:
        return mx.arange(chunk_len - w_eff, chunk_len, dtype=mx.int32)

    n_tail = min(int(config.tail_landmarks), chunk_len)
    n_stride = min(int(config.strided_landmarks), max(0, chunk_len - n_tail))
    if n_stride <= 0:
        return mx.arange(chunk_len - w_eff, chunk_len, dtype=mx.int32)

    prefix_end = chunk_len - n_tail
    if n_stride == 1:
        stride_list = [prefix_end // 2]
    else:
        stride_list = [
            int(round(i * (prefix_end - 1) / float(n_stride - 1)))
            for i in range(n_stride)
        ]
    seen: set[int] = set()
    clean_stride: list[int] = []
    for idx in stride_list:
        c = max(0, min(prefix_end - 1, idx))
        if c not in seen:
            seen.add(c)
            clean_stride.append(c)
    tail_list = list(range(chunk_len - n_tail, chunk_len))
    return mx.array(clean_stride + tail_list, dtype=mx.int32)


def _compute_layer_obs_stats_from_q_obs(
    q_obs: mx.array,
    keys_all_dense: mx.array,
    *,
    k_kept_before: int,
    q_rel_idx: mx.array,
    scale: float,
    k_sink: int,
    keep_tail: int,
    pool_kernel: int,
    n_ref_mid: int,
    need_gtkv_channels: bool,
) -> tuple[mx.array, Optional[mx.array], Optional[mx.array], Optional[mx.array]]:
    """Compute exact causal-masked observation stats from pre-sliced ``q_obs: (H_q, W, d)``."""
    n_q_heads = int(q_obs.shape[0])
    w_q = int(q_obs.shape[1])
    h_kv = int(keys_all_dense.shape[1])
    k_cur = int(keys_all_dense.shape[2])
    head_dim = int(keys_all_dense.shape[3])
    g = n_q_heads // h_kv
    mid_end = k_cur - int(keep_tail)

    q_g = q_obs.reshape(h_kv, g, w_q, head_dim).astype(mx.float32)
    k_t = keys_all_dense[0].astype(mx.float32).swapaxes(-1, -2)[:, None, :, :]

    logits = mx.matmul(q_g, k_t) * float(scale)

    q_slots = int(k_kept_before) + q_rel_idx
    k_slots = mx.arange(k_cur, dtype=mx.int32)
    allowed = k_slots[None, :] <= q_slots[:, None]
    logits = mx.where(allowed[None, None, :, :], logits, -1e9)
    probs = mx.softmax(logits, axis=-1)

    probs_mid = probs[:, :, :, k_sink:mid_end]
    allowed_mid = allowed[:, k_sink:mid_end].astype(mx.float32)
    denom = mx.maximum(allowed_mid.sum(axis=0), 1.0)
    obs_mean_per_qh = probs_mid.sum(axis=2) / denom[None, None, :]

    snap_raw = obs_mean_per_qh.mean(axis=1)
    snap_pooled = avg_pool_1d_replicate(snap_raw, pool_kernel)

    if not need_gtkv_channels:
        return snap_pooled, None, None, None

    gqa_max = obs_mean_per_qh.max(axis=1)
    gqa_disp = (gqa_max - snap_raw) / mx.maximum(snap_raw, 1e-8)
    gqa_max_pooled = avg_pool_1d_replicate(gqa_max, pool_kernel)
    gqa_disp_pooled = avg_pool_1d_replicate(gqa_disp, pool_kernel)
    focus_c = compute_focus_c_v1_2(snap_raw, gqa_max_pooled, n_ref_mid=n_ref_mid)
    return snap_pooled, gqa_max_pooled, gqa_disp_pooled, focus_c


def _compute_layer_obs_stats(
    queries_rot: mx.array,
    keys_all: mx.array,
    *,
    k_kept_before: int,
    q_rel_idx: mx.array,
    scale: float,
    k_sink: int,
    keep_tail: int,
    pool_kernel: int,
    n_ref_mid: int,
    need_gtkv_channels: bool,
) -> tuple[mx.array, Optional[mx.array], Optional[mx.array], Optional[mx.array]]:
    q_obs = mx.take(queries_rot[0], q_rel_idx, axis=1)
    return _compute_layer_obs_stats_from_q_obs(
        q_obs,
        keys_all,
        k_kept_before=k_kept_before,
        q_rel_idx=q_rel_idx,
        scale=scale,
        k_sink=k_sink,
        keep_tail=keep_tail,
        pool_kernel=pool_kernel,
        n_ref_mid=n_ref_mid,
        need_gtkv_channels=need_gtkv_channels,
    )


def _quantized_or_fast_sdpa(
    queries: mx.array,
    keys_all: Any,
    values_all: Any,
    cache_layer: Any,
    *,
    scale: float,
    mask: Any,
    seq_len: int,
) -> tuple[mx.array, Optional[mx.array]]:
    """Run Metal fused 4-bit SDPA for decode/queries (<=64 tok) or FlashAttention for chunks.

    Returns ``(attn_out, keys_deq_if_computed)`` so observation stats can reuse ``keys_deq``
    without double-dequantizing on chunk prefill.
    """
    if hasattr(cache_layer, "bits"):
        if seq_len <= 64:
            ensure_mlx_lm_compat()
            from mlx_lm.models.base import quantized_scaled_dot_product_attention

            out = quantized_scaled_dot_product_attention(
                queries,
                keys_all,
                values_all,
                scale=scale,
                mask=("causal" if seq_len > 1 else mask),
                group_size=int(cache_layer.group_size),
                bits=int(cache_layer.bits),
            )
            return out, None
        # Chunk prefill (seq_len > 64, e.g. 2048): dequantize ONE layer at a time (<= 68 MB)
        # into FlashAttention to avoid materializing a 2-4 GB (2048 x 16608) softmax matrix!
        k_deq = mx.dequantize(
            *keys_all,
            group_size=int(cache_layer.group_size),
            bits=int(cache_layer.bits),
            dtype=queries.dtype,
        )
        v_deq = mx.dequantize(
            *values_all,
            group_size=int(cache_layer.group_size),
            bits=int(cache_layer.bits),
            dtype=queries.dtype,
        )
        out = mx.fast.scaled_dot_product_attention(
            queries,
            k_deq,
            v_deq,
            scale=scale,
            mask="causal",
        )
        return out, k_deq

    out = mx.fast.scaled_dot_product_attention(
        queries,
        keys_all,
        values_all,
        scale=scale,
        mask=("causal" if seq_len > 1 else mask),
    )
    return out, keys_all


def _forward_chunk_with_obs(
    model: Any,
    chunk_ids: mx.array,
    cache: list[Any],
    *,
    policy: PolicyName,
    is_query_turn: bool,
    keep_tail: int,
    config: MLXGTKVConfig,
    compute_obs: bool,
    compute_logits: bool = False,
    return_all_logits: bool = False,
) -> tuple[
    Optional[mx.array],
    list[mx.array],
    Optional[list[mx.array]],
    Optional[list[mx.array]],
    Optional[list[mx.array]],
    dict[str, Any],
]:
    """Execute exact ``Qwen3`` chunk forward pass with ``SO(4)`` 4-bit support & Upgrade B/C obs skip.

    Observation modes:
      - ``skip_all`` (0 / 36 layers): ``not compute_obs`` OR (``is_gtkv`` & ``not is_query_turn``
        & ``config.query_blind_diffuse_lock``) -> locks ``coord_focus_psi = 0.0`` (``g_focus = 0``).
      - ``coord_first`` (6 / 36 layers on diffuse -> 83.3% skip; 36 / 36 on focal -> bit-identical!):
        defers layers ``0..c_lo-1`` (saving tiny 256 KiB ``q_obs``), evaluates ``coord_focus_psi``
        right after layer ``c_hi-1``, and skips ``L0..L15`` + ``L22..L35`` whenever ``psi <= focus_c0``.
      - ``full`` (36 / 36 layers): SnapKV, PyramidKV, or ``use_coord_first_obs_skip=False``.
    """
    qwen = model.model
    h = qwen.embed_tokens(chunk_ids)
    bsz, seq_len, _ = h.shape
    n_layers = len(qwen.layers)
    c_lo, c_hi = coord_band_indices(n_layers)

    need_gtkv = is_gtkv_policy(policy)
    c0_safe = max(float(config.focus_c0), 1e-4)

    if (not compute_obs) or (need_gtkv and (not is_query_turn) and bool(config.query_blind_diffuse_lock)):
        obs_mode = "skip_all"
    elif need_gtkv and bool(config.use_coord_first_obs_skip):
        obs_mode = "coord_first"
    else:
        obs_mode = "full"

    q_rel_idx = (
        _build_obs_query_indices(seq_len, policy=policy, is_query_turn=is_query_turn, config=config)
        if obs_mode != "skip_all"
        else None
    )

    snap_by_layer: list[Optional[mx.array]] = [None] * n_layers
    gmax_by_layer: list[Optional[mx.array]] = [None] * n_layers
    gdisp_by_layer: list[Optional[mx.array]] = [None] * n_layers
    fc_by_layer: list[Optional[mx.array]] = [None] * n_layers

    # Temporary 256 KiB/layer q_obs buffer for layers 0..c_lo-1 under coord_first skip
    deferred_obs: list[tuple[int, mx.array, int, float]] = []
    coord_fc_list: list[mx.array] = []
    obs_focal_triggered: Optional[bool] = None
    coord_psi_override: Optional[float] = 0.0 if (compute_obs and obs_mode == "skip_all" and need_gtkv) else None
    obs_layers_computed = 0

    mask_cache: dict[int, Any] = {}

    for li, (layer, c) in enumerate(zip(qwen.layers, cache)):
        k_kept_before = c.size()
        if k_kept_before not in mask_cache:
            mask_cache[k_kept_before] = c.make_mask(seq_len)
        mask_l = mask_cache[k_kept_before]

        x_norm = layer.input_layernorm(h)
        attn = layer.self_attn
        queries = attn.q_proj(x_norm)
        keys = attn.k_proj(x_norm)
        values = attn.v_proj(x_norm)

        queries = attn.q_norm(queries.reshape(bsz, seq_len, attn.n_heads, -1)).transpose(0, 2, 1, 3)
        keys = attn.k_norm(keys.reshape(bsz, seq_len, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        values = values.reshape(bsz, seq_len, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        queries = attn.rope(queries, offset=c.offset)
        keys = attn.rope(keys, offset=c.offset)

        is_quant = hasattr(c, "bits")
        use_rotor = bool(getattr(c, "use_so4_rotor", False))
        if use_rotor:
            g_sz = int(c.group_size)
            q_work = apply_so4_rotor(queries, group_size=g_sz)
            k_work = apply_so4_rotor(keys, group_size=g_sz)
            v_work = apply_so4_rotor(values, group_size=g_sz)
        else:
            q_work, k_work, v_work = queries, keys, values

        if is_quant:
            keys_all, values_all = c.update_and_fetch(k_work, v_work, already_rotated=use_rotor)
        else:
            keys_all, values_all = c.update_and_fetch(k_work, v_work)

        out_attn, keys_deq = _quantized_or_fast_sdpa(
            q_work,
            keys_all,
            values_all,
            c,
            scale=attn.scale,
            mask=mask_l,
            seq_len=seq_len,
        )
        if use_rotor:
            out_attn = apply_so4_inverse(out_attn, group_size=int(c.group_size))

        # Observation stats extraction (Upgrade B: Coordinate-First Skip!)
        if q_rel_idx is not None:
            if obs_mode == "full":
                k_for_obs = keys_deq if keys_deq is not None else c.dequantize_keys(dtype=q_work.dtype)
                sp, gm, gd, fc = _compute_layer_obs_stats(
                    q_work,
                    k_for_obs,
                    k_kept_before=k_kept_before,
                    q_rel_idx=q_rel_idx,
                    scale=attn.scale,
                    k_sink=config.k_sink,
                    keep_tail=keep_tail,
                    pool_kernel=config.pool_kernel,
                    n_ref_mid=config.n_ref_mid,
                    need_gtkv_channels=need_gtkv,
                )
                snap_by_layer[li] = sp
                gmax_by_layer[li] = gm
                gdisp_by_layer[li] = gd
                fc_by_layer[li] = fc
                obs_layers_computed += 1
            elif obs_mode == "coord_first":
                if li < c_lo:
                    # Defer QK^T obs stats: save only tiny (32, <=32, 128) = 256 KiB q_obs
                    q_obs_tiny = mx.take(q_work[0], q_rel_idx, axis=1)
                    deferred_obs.append((li, q_obs_tiny, k_kept_before, float(attn.scale)))
                elif c_lo <= li < c_hi:
                    k_for_obs = keys_deq if keys_deq is not None else c.dequantize_keys(dtype=q_work.dtype)
                    sp, gm, gd, fc = _compute_layer_obs_stats(
                        q_work,
                        k_for_obs,
                        k_kept_before=k_kept_before,
                        q_rel_idx=q_rel_idx,
                        scale=attn.scale,
                        k_sink=config.k_sink,
                        keep_tail=keep_tail,
                        pool_kernel=config.pool_kernel,
                        n_ref_mid=config.n_ref_mid,
                        need_gtkv_channels=True,
                    )
                    assert fc is not None
                    snap_by_layer[li] = sp
                    gmax_by_layer[li] = gm
                    gdisp_by_layer[li] = gd
                    fc_by_layer[li] = fc
                    coord_fc_list.append(fc)
                    obs_layers_computed += 1
                    if li == c_hi - 1:
                        coord_fc_arr = mx.stack(coord_fc_list, axis=0)
                        mx.eval(coord_fc_arr)
                        psi_val = float(coord_fc_arr.mean().item())
                        coord_psi_override = psi_val
                        if psi_val <= c0_safe:
                            # FAST PATH: g_focus == 0 -> discard deferred L0..L15 and skip L22..L35!
                            obs_focal_triggered = False
                            deferred_obs.clear()
                        else:
                            # FOCAL PATH: backfill L0..L15 from tiny q_obs for exact mathematical identity!
                            obs_focal_triggered = True
                            for li_def, q_obs_def, k_kept_def, sc_def in deferred_obs:
                                c_def = cache[li_def]
                                k_def = (
                                    c_def.dequantize_keys(dtype=q_obs_def.dtype)
                                    if hasattr(c_def, "bits")
                                    else c_def.active_kv()[0]
                                )
                                sp_d, gm_d, gd_d, fc_d = _compute_layer_obs_stats_from_q_obs(
                                    q_obs_def,
                                    k_def,
                                    k_kept_before=k_kept_def,
                                    q_rel_idx=q_rel_idx,
                                    scale=sc_def,
                                    k_sink=config.k_sink,
                                    keep_tail=keep_tail,
                                    pool_kernel=config.pool_kernel,
                                    n_ref_mid=config.n_ref_mid,
                                    need_gtkv_channels=True,
                                )
                                snap_by_layer[li_def] = sp_d
                                gmax_by_layer[li_def] = gm_d
                                gdisp_by_layer[li_def] = gd_d
                                fc_by_layer[li_def] = fc_d
                                obs_layers_computed += 1
                            deferred_obs.clear()
                else:
                    # Layers c_hi .. n_layers - 1: only compute if focal regime triggered!
                    if obs_focal_triggered:
                        k_for_obs = keys_deq if keys_deq is not None else c.dequantize_keys(dtype=q_work.dtype)
                        sp, gm, gd, fc = _compute_layer_obs_stats(
                            q_work,
                            k_for_obs,
                            k_kept_before=k_kept_before,
                            q_rel_idx=q_rel_idx,
                            scale=attn.scale,
                            k_sink=config.k_sink,
                            keep_tail=keep_tail,
                            pool_kernel=config.pool_kernel,
                            n_ref_mid=config.n_ref_mid,
                            need_gtkv_channels=True,
                        )
                        snap_by_layer[li] = sp
                        gmax_by_layer[li] = gm
                        gdisp_by_layer[li] = gd
                        fc_by_layer[li] = fc
                        obs_layers_computed += 1

        out_attn = out_attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1)
        h = h + attn.o_proj(out_attn)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

        # Materialize every 12 layers so Metal reuses activation scratch and keeps peak RAM flat
        if ((li + 1) % 12 == 0) or (li + 1 == n_layers):
            to_eval: list[Any] = [h, c.state]
            if snap_by_layer[li] is not None:
                to_eval.append(snap_by_layer[li])
            if gmax_by_layer[li] is not None:
                to_eval.extend([gmax_by_layer[li], gdisp_by_layer[li], fc_by_layer[li]])
            mx.eval(*to_eval)

    h = qwen.norm(h)
    logits: Optional[mx.array] = None
    if compute_logits or return_all_logits:
        h_out = h if return_all_logits else h[:, -1:, :]
        if model.args.tie_word_embeddings:
            logits = qwen.embed_tokens.as_linear(h_out)
        else:
            logits = model.lm_head(h_out)
        mx.eval(logits)
    else:
        mx.eval(h)

    snap_out = [x for x in snap_by_layer if x is not None]
    has_full_gtkv_obs = all(x is not None for x in gmax_by_layer)
    gmax_out: Optional[list[mx.array]] = (
        [x for x in gmax_by_layer if x is not None] if has_full_gtkv_obs else None
    )
    gdisp_out: Optional[list[mx.array]] = (
        [x for x in gdisp_by_layer if x is not None] if has_full_gtkv_obs else None
    )
    fc_out: Optional[list[mx.array]] = (
        [x for x in fc_by_layer if x is not None] if all(x is not None for x in fc_by_layer) else None
    )

    obs_eval: list[mx.array] = list(snap_out)
    if gmax_out is not None:
        obs_eval.extend(gmax_out)
    if gdisp_out is not None:
        obs_eval.extend(gdisp_out)
    if fc_out is not None:
        obs_eval.extend(fc_out)
    if obs_eval:
        mx.eval(*obs_eval)

    obs_meta = {
        "obs_mode": obs_mode,
        "obs_layers_computed": obs_layers_computed,
        "obs_layers_total": n_layers,
        "obs_skip_pct": round(100.0 * (1.0 - float(obs_layers_computed) / float(max(1, n_layers))), 1),
        "coord_psi_override": coord_psi_override,
        "obs_focal_triggered": obs_focal_triggered,
    }
    return logits, snap_out, gmax_out, gdisp_out, fc_out, obs_meta


def _compact_rolling_cache(
    cache: list[Any],
    *,
    policy: PolicyName,
    target_budgets: list[int],
    keep_tail: int,
    snap_list: list[mx.array],
    gmax_list: Optional[list[mx.array]],
    gdisp_list: Optional[list[mx.array]],
    fc_list: Optional[list[mx.array]],
    config: MLXGTKVConfig,
    obs_meta: Optional[dict[str, Any]] = None,
    prev_kept_before_chunk: Optional[list[int]] = None,
    chunk_tokens: int = 0,
    is_query_turn: bool = False,
) -> dict[str, Any]:
    """Run scoring + compaction across all layers and evaluate compacted buffers."""
    t0 = time.perf_counter()
    k_sink = int(config.k_sink)
    coord_psi = 0.0
    g_focus = 0.0
    is_quant = hasattr(cache[0], "bits")
    q_bits = int(cache[0].bits) if is_quant else None
    q_gs = int(cache[0].group_size) if is_quant else 64

    if is_gtkv_policy(policy):
        override_psi = obs_meta.get("coord_psi_override") if obs_meta else None
        if override_psi is not None:
            coord_psi = float(override_psi)
        elif fc_list is not None and len(fc_list) > 0:
            fc_st = mx.stack(fc_list, axis=0)
            mx.eval(fc_st)
            coord_psi = compute_coord_focus_psi(fc_st)
        else:
            coord_psi = 0.0

        c0_safe = max(float(config.focus_c0), 1e-4)
        g_focus = max(0.0, min(1.0, (coord_psi - c0_safe) / c0_safe))
        k_layers = [c.active_kv()[0] for c in cache]
        v_layers = [c.active_kv()[1] for c in cache]
        scores_per_layer = compute_gt_kv_scores_per_layer(
            k_layers,
            v_layers,
            gmax_list,
            gdisp_list,
            coord_psi,
            k_sink=k_sink,
            keep_tail=keep_tail,
            config=config,
            quant_bits=q_bits,
            quant_group_size=q_gs,
        )
    else:
        scores_per_layer = snap_list

    for li, c in enumerate(cache):
        k_cur = c.size()
        b_l = int(target_budgets[li])
        if k_cur <= b_l:
            continue
        split_old_mid: int | None = None
        new_quota: int | None = None
        if (
            is_gtkv_policy(policy)
            and config.use_streaming_reservoir
            and (not is_query_turn)
            and prev_kept_before_chunk is not None
            and chunk_tokens > 0
        ):
            k_prev = int(prev_kept_before_chunk[li])
            n_old_mid = k_prev - k_sink
            n_mid = k_cur - k_sink - keep_tail
            if 0 < n_old_mid < n_mid:
                b_mid = max(0, b_l - k_sink - keep_tail)
                frac_new = float(chunk_tokens) / max(float(c.offset), 1.0)
                split_old_mid = n_old_mid
                new_quota = max(1, int(round(float(b_mid) * frac_new)))
        idx_l = select_topk_keep_indices(
            scores_per_layer[li],
            k_cur=k_cur,
            budget=b_l,
            k_sink=k_sink,
            keep_tail=keep_tail,
            split_old_mid=split_old_mid,
            new_chunk_quota=new_quota,
        )
        c.compact(idx_l)

    mx.eval(*[c.state for c in cache], *[c.kept_positions for c in cache])
    comp_ms = (time.perf_counter() - t0) * 1000.0
    out_ev: dict[str, Any] = {
        "compaction_ms": round(comp_ms, 3),
        "coord_focus_psi": round(coord_psi, 6),
        "g_focus": round(g_focus, 6),
        "g_diffuse": round(1.0 - g_focus, 6),
        "per_layer_budgets": [c.size() for c in cache],
    }
    if obs_meta is not None:
        out_ev["obs_mode"] = obs_meta["obs_mode"]
        out_ev["obs_layers_computed"] = obs_meta["obs_layers_computed"]
        out_ev["obs_skip_pct"] = obs_meta["obs_skip_pct"]
    return out_ev


def forward_decode_one_token(
    model: Any,
    token_id_2d: mx.array,
    cache: list[Any],
) -> mx.array:
    """Native ``L == 1`` autoregressive decode step supporting ``SO(4)`` 4-bit fused Metal SDPA.

    When ``model`` is patched via ``patch_mlx_lm_model`` or when the cache does not use
    ``SO(4)`` rotation, calls ``model(token_id_2d, cache=cache)`` directly. Otherwise
    applies the exact ``SO(4)`` query/output rotation around Apple's fused
    ``quantized_scaled_dot_product_attention`` (zero KV dequantization to ``bfloat16``!).
    """
    use_so4 = bool(cache) and bool(getattr(cache[0], "use_so4_rotor", False))
    if (not use_so4) or bool(getattr(model, "_mlx_gtkv_patched", False)):
        return model(token_id_2d, cache=cache)

    ensure_mlx_lm_compat()
    from mlx_lm.models.base import quantized_scaled_dot_product_attention

    qwen = model.model
    h = qwen.embed_tokens(token_id_2d)
    bsz, seq_len, _ = h.shape
    for layer, c in zip(qwen.layers, cache):
        x_norm = layer.input_layernorm(h)
        attn = layer.self_attn
        queries = attn.q_proj(x_norm)
        keys = attn.k_proj(x_norm)
        values = attn.v_proj(x_norm)

        queries = attn.q_norm(queries.reshape(bsz, seq_len, attn.n_heads, -1)).transpose(0, 2, 1, 3)
        keys = attn.k_norm(keys.reshape(bsz, seq_len, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        values = values.reshape(bsz, seq_len, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        queries = attn.rope(queries, offset=c.offset)
        keys = attn.rope(keys, offset=c.offset)

        g_sz = int(c.group_size)
        q_rot = apply_so4_rotor(queries, group_size=g_sz)
        keys_q, values_q = c.update_and_fetch(keys, values, already_rotated=False)
        out_rot = quantized_scaled_dot_product_attention(
            q_rot,
            keys_q,
            values_q,
            scale=attn.scale,
            mask=None,
            group_size=g_sz,
            bits=int(c.bits),
        )
        out_attn = apply_so4_inverse(out_rot, group_size=g_sz)
        out_attn = out_attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1)
        h = h + attn.o_proj(out_attn)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    h = qwen.norm(h)
    if model.args.tie_word_embeddings:
        return qwen.embed_tokens.as_linear(h)
    return model.lm_head(h)


def prefill_prefix(
    model: Any,
    token_ids: Sequence[int] | mx.array,
    policy: PolicyName,
    *,
    config: MLXGTKVConfig | None = None,
    seal_nonuniform: bool = True,
    reset_peak: bool = False,
    on_chunk: Optional[Callable[[dict[str, Any]], None]] = None,
) -> tuple[list[Any], Optional[mx.array], dict[str, Any]]:
    """Prefill a long prompt/repository in rolling ``chunk_size`` chunks under ``policy``."""
    cfg = resolve_policy_config(policy, config)
    if isinstance(token_ids, mx.array):
        ids_1d = token_ids.reshape(-1).astype(mx.int32)
    else:
        ids_1d = mx.array(list(token_ids), dtype=mx.int32)
    total_len = int(ids_1d.shape[0])
    n_layers = len(model.layers)
    chunk_size = int(cfg.chunk_size)
    max_kv = int(cfg.max_kv_size)

    if reset_peak:
        clear_metal_memory()
        reset_peak_metal_memory()

    prealloc = (total_len + 160) if (policy == "Full_KVCache" and total_len >= 16384) else None
    cache = make_policy_cache(model, policy, config=cfg, full_prealloc_tokens=prealloc)
    is_quant = hasattr(cache[0], "bits")
    t_start = time.perf_counter()
    last_logits: Optional[mx.array] = None
    total_compaction_ms = 0.0
    compaction_events: list[dict[str, Any]] = []

    n_chunks = max(1, (total_len + chunk_size - 1) // chunk_size)
    for ci in range(n_chunks):
        s = ci * chunk_size
        e = min(total_len, s + chunk_size)
        is_last = ci == (n_chunks - 1)
        chunk = ids_1d[s:e][None, :]
        n_tok = int(e - s)

        if policy in ("Full_KVCache", "MLX_RotatingKVCache"):
            out = model(chunk, cache=cache)
            if is_last:
                last_logits = out[:, -1:, :]
                mx.eval(last_logits)
            else:
                mx.eval(out)
            del out
            if is_last and policy == "MLX_RotatingKVCache":
                for c in cache:
                    c.finalize_trim()
                mx.eval(*[c.keys for c in cache if c.keys is not None])
        else:
            k_cur_after = cache[0].size() + n_tok
            will_compact = k_cur_after > max_kv
            keep_tail = min(int(cfg.w_obs), max(1, k_cur_after - int(cfg.k_sink) - 2))

            if (not will_compact) and (not is_quant):
                out = model(chunk, cache=cache)
                if is_last:
                    last_logits = out[:, -1:, :]
                    mx.eval(last_logits)
                else:
                    mx.eval(out)
                del out
            else:
                prev_kept = [c.size() for c in cache]
                logits, snap_l, gmax_l, gdisp_l, fc_l, obs_meta = _forward_chunk_with_obs(
                    model,
                    chunk,
                    cache,
                    policy=policy,
                    is_query_turn=False,
                    keep_tail=keep_tail,
                    config=cfg,
                    compute_obs=will_compact,
                    compute_logits=is_last,
                )
                if is_last and logits is not None:
                    last_logits = logits
                    mx.eval(last_logits)

                if will_compact:
                    if is_last and seal_nonuniform and is_gtkv_policy(policy):
                        budgets = compute_coordinate_layer_budgets(
                            n_layers,
                            k_cur_after,
                            max_kv,
                            config=cfg,
                            keep_tail=keep_tail,
                        )
                    elif is_last and seal_nonuniform and policy == "Chunked_PyramidKV":
                        budgets = compute_pyramid_layer_budgets(
                            n_layers,
                            k_cur_after,
                            max_kv,
                            k_sink=cfg.k_sink,
                            keep_tail=keep_tail,
                        )
                    else:
                        budgets = [max_kv] * n_layers

                    ev = _compact_rolling_cache(
                        cache,
                        policy=policy,
                        target_budgets=budgets,
                        keep_tail=keep_tail,
                        snap_list=snap_l,
                        gmax_list=gmax_l,
                        gdisp_list=gdisp_l,
                        fc_list=fc_l,
                        config=cfg,
                        obs_meta=obs_meta,
                        prev_kept_before_chunk=prev_kept,
                        chunk_tokens=n_tok,
                        is_query_turn=False,
                    )
                    total_compaction_ms += ev["compaction_ms"]
                    ev["chunk_idx"] = ci
                    ev["tokens_seen"] = e
                    compaction_events.append(ev)

        if on_chunk is not None:
            on_chunk(
                {
                    "policy": policy,
                    "chunk_idx": ci + 1,
                    "n_chunks": n_chunks,
                    "tokens_seen": e,
                    "total_tokens": total_len,
                    "progress": round(float(e) / float(max(1, total_len)), 4),
                    "active_metal_gb": round(get_active_metal_bytes() / 1e9, 3),
                    "peak_metal_gb": round(get_peak_metal_bytes() / 1e9, 3),
                    "kv_cache_mb": round(total_cache_nbytes(cache) / (1024**2), 2),
                }
            )

    prefill_sec = time.perf_counter() - t_start
    kv_bytes = total_cache_nbytes(cache)
    per_layer_sizes = [c.size() for c in cache]
    mean_obs_skip_pct = (
        round(sum(ev.get("obs_skip_pct", 0.0) for ev in compaction_events) / float(len(compaction_events)), 1)
        if compaction_events
        else 0.0
    )
    stats: dict[str, Any] = {
        "policy": policy,
        "prompt_tokens": total_len,
        "max_kv_size": max_kv if policy != "Full_KVCache" else total_len,
        "quantize_bits": cfg.quantize_bits if is_quant else 16,
        "use_so4_rotor": bool(getattr(cache[0], "use_so4_rotor", False)),
        "chunk_size": chunk_size,
        "n_chunks": n_chunks,
        "n_compactions": len(compaction_events),
        "mean_obs_skip_pct": mean_obs_skip_pct,
        "prefill_sec": round(prefill_sec, 4),
        "prefill_tok_per_sec": round(float(total_len) / max(prefill_sec, 1e-6), 2),
        "total_compaction_ms": round(total_compaction_ms, 2),
        "kv_cache_bytes": kv_bytes,
        "kv_cache_mb": round(kv_bytes / (1024**2), 2),
        "kv_cache_gb": round(kv_bytes / 1e9, 4),
        "active_metal_gb": round(get_active_metal_bytes() / 1e9, 3),
        "peak_metal_gb": round(get_peak_metal_bytes() / 1e9, 3),
        "total_kept_kv_slots": total_cache_tokens(cache),
        "avg_kept_per_layer": round(sum(per_layer_sizes) / float(max(1, n_layers)), 2),
        "per_layer_budgets": per_layer_sizes,
        "final_offset": int(cache[0].offset),
        "last_compaction": compaction_events[-1] if compaction_events else None,
    }
    return cache, last_logits, stats


def prefill_query_turn(
    model: Any,
    cache: list[Any],
    query_ids: Sequence[int] | mx.array,
    policy: PolicyName,
    *,
    config: MLXGTKVConfig | None = None,
    clone: bool = True,
    recompact_to_sealed_budget: bool = True,
) -> tuple[list[Any], mx.array, dict[str, Any]]:
    """Prefill a user question on top of an already-compressed prefix cache."""
    cfg = resolve_policy_config(policy, config)
    work_cache = clone_prompt_cache(cache) if clone else cache
    if isinstance(query_ids, mx.array):
        q_1d = query_ids.reshape(-1).astype(mx.int32)
    else:
        q_1d = mx.array(list(query_ids), dtype=mx.int32)
    q_len = int(q_1d.shape[0])
    if q_len == 0:
        raise ValueError("query_ids must be non-empty")
    q_2d = q_1d[None, :]

    t0 = time.perf_counter()
    sealed_budgets = [c.size() for c in work_cache]
    query_comp_info: dict[str, Any] = {}

    if policy in ("Full_KVCache", "MLX_RotatingKVCache"):
        out = model(q_2d, cache=work_cache)
        last_logits = out[:, -1:, :]
        mx.eval(last_logits)
        if policy == "MLX_RotatingKVCache":
            for c in work_cache:
                c.finalize_trim()
            mx.eval(*[c.keys for c in work_cache if c.keys is not None])
    else:
        at_cap = sum(sealed_budgets) >= len(work_cache) * int(cfg.max_kv_size)
        do_compact = recompact_to_sealed_budget and at_cap
        keep_tail = max(int(cfg.w_obs), q_len)
        min_k_after = min(c.size() + q_len for c in work_cache)
        if keep_tail >= min_k_after - int(cfg.k_sink) - 2:
            do_compact = False

        logits, snap_l, gmax_l, gdisp_l, fc_l, obs_meta = _forward_chunk_with_obs(
            model,
            q_2d,
            work_cache,
            policy=policy,
            is_query_turn=True,
            keep_tail=keep_tail,
            config=cfg,
            compute_obs=do_compact,
            compute_logits=True,
        )
        assert logits is not None
        last_logits = logits
        mx.eval(last_logits)
        if do_compact:
            query_comp_info = _compact_rolling_cache(
                work_cache,
                policy=policy,
                target_budgets=sealed_budgets,
                keep_tail=keep_tail,
                snap_list=snap_l,
                gmax_list=gmax_l,
                gdisp_list=gdisp_l,
                fc_list=fc_l,
                config=cfg,
                obs_meta=obs_meta,
                is_query_turn=True,
            )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    info = {
        "query_tokens": q_len,
        "query_prefill_ms": round(dt_ms, 2),
        "kv_cache_mb": round(total_cache_nbytes(work_cache) / (1024**2), 2),
        "final_offset": int(work_cache[0].offset),
        **query_comp_info,
    }
    return work_cache, last_logits, info


def compute_teacher_forced_logprobs(
    model: Any,
    cache: list[Any],
    eval_ids: Sequence[int] | mx.array,
    policy: PolicyName,
    *,
    config: MLXGTKVConfig | None = None,
    clone: bool = True,
) -> tuple[mx.array, float]:
    """Compute teacher-forced next-token log-probabilities ``(T-1, V)`` and perplexity on ``eval_ids``."""
    cfg = resolve_policy_config(policy, config)
    work_cache = clone_prompt_cache(cache) if clone else cache
    if isinstance(eval_ids, mx.array):
        e_1d = eval_ids.reshape(-1).astype(mx.int32)
    else:
        e_1d = mx.array(list(eval_ids), dtype=mx.int32)
    t_len = int(e_1d.shape[0])
    if t_len < 2:
        raise ValueError("eval_ids must contain at least 2 tokens")

    inp = e_1d[:-1][None, :]  # (1, T-1)
    targets = e_1d[1:]  # (T-1,)

    if policy in ("Full_KVCache", "MLX_RotatingKVCache"):
        logits = model(inp, cache=work_cache)
    else:
        logits, _, _, _, _, _ = _forward_chunk_with_obs(
            model,
            inp,
            work_cache,
            policy=policy,
            is_query_turn=True,
            keep_tail=t_len,
            config=cfg,
            compute_obs=False,
            compute_logits=True,
            return_all_logits=True,
        )
    assert logits is not None
    # Compute exact float32 log-softmax in small token slices to keep scratch memory tiny
    logits_2d = logits[0]  # (T-1, V)
    n_pred = int(logits_2d.shape[0])
    lp_chunks: list[mx.array] = []
    nll_sum = 0.0
    step = 16
    for s in range(0, n_pred, step):
        e = min(n_pred, s + step)
        sl = logits_2d[s:e].astype(mx.float32)
        lse = mx.logsumexp(sl, axis=-1, keepdims=True)
        lp = sl - lse
        tgt = targets[s:e]
        picked = mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
        mx.eval(lp, picked)
        nll_sum += float((-picked).sum().item())
        lp_chunks.append(lp)

    log_probs = mx.concatenate(lp_chunks, axis=0) if len(lp_chunks) > 1 else lp_chunks[0]
    mx.eval(log_probs)
    ppl = float(math.exp(min(30.0, nll_sum / float(max(1, n_pred)))))
    return log_probs, ppl


def compute_kl_divergence_metrics(
    ref_log_probs: mx.array,
    pol_log_probs: mx.array,
) -> dict[str, float]:
    """Compute exact token-averaged ``KL(Full || Policy)``, JS divergence, and Top-1 match."""
    n_tok = int(ref_log_probs.shape[0])
    kl_vals: list[float] = []
    top1_hits = 0
    step = 16
    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        lp_r = ref_log_probs[s:e].astype(mx.float32)
        lp_p = pol_log_probs[s:e].astype(mx.float32)
        p_r = mx.exp(lp_r)
        kl_tok = mx.maximum(mx.sum(p_r * (lp_r - lp_p), axis=-1), 0.0)
        hits = mx.sum(mx.argmax(lp_r, axis=-1) == mx.argmax(lp_p, axis=-1))
        mx.eval(kl_tok, hits)
        kl_vals.extend(float(x) for x in kl_tok.tolist())
        top1_hits += int(hits.item())

    mean_kl = sum(kl_vals) / float(max(1, len(kl_vals)))
    max_kl = max(kl_vals) if kl_vals else 0.0
    return {
        "kl_full_to_policy": round(mean_kl, 6),
        "kl_max_token": round(max_kl, 6),
        "top1_agreement": round(float(top1_hits) / float(max(1, n_tok)), 4),
        "n_eval_tokens": n_tok,
    }


def generate_greedy_stream(
    model: Any,
    tokenizer: Any,
    cache: list[Any],
    first_logits: mx.array,
    *,
    max_new_tokens: int = 64,
    stop_on_eos: bool = True,
) -> Generator[dict[str, Any], None, dict[str, Any]]:
    """Stream greedy ``L == 1`` autoregressive decode using native unmasked Metal SDPA."""
    eos_ids: set[int] = set()
    if hasattr(tokenizer, "eos_token_ids") and tokenizer.eos_token_ids:
        eos_ids.update(int(x) for x in tokenizer.eos_token_ids)
    elif getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    eos_ids.update({151643, 151645})
    if stop_on_eos:
        # Also treat chat-turn boundary <|im_start|> (151644) as a clean turn stop
        eos_ids.add(151644)

    generated_ids: list[int] = []
    prev_text = ""

    t_gen_start = time.perf_counter()
    step0_logits = first_logits[:, -1, :]
    if stop_on_eos and int(step0_logits.shape[-1]) > 151644:
        # Prevent 4-bit quantization noise from echoing <|im_start|> as the leading assistant token
        lead_idx = mx.arange(int(step0_logits.shape[-1]))
        step0_logits = mx.where(lead_idx[None, :] == 151644, -1e9, step0_logits)
    next_tok = mx.argmax(step0_logits, axis=-1).astype(mx.int32)
    mx.eval(next_tok)
    tok_id = int(next_tok.item())
    t_first_ms = (time.perf_counter() - t_gen_start) * 1000.0

    t_steady_start = time.perf_counter()
    steady_tokens = 0

    for step in range(max_new_tokens):
        if stop_on_eos and tok_id in eos_ids:
            break
        generated_ids.append(tok_id)
        full_text = tokenizer.decode(generated_ids)
        delta = full_text[len(prev_text) :]
        prev_text = full_text
        now = time.perf_counter()
        elapsed = max(now - t_gen_start, 1e-6)
        steady_elapsed = max(now - t_steady_start, 1e-6)
        tps = (steady_tokens / steady_elapsed) if steady_tokens > 0 else (1.0 / elapsed)

        yield {
            "step": step + 1,
            "token_id": tok_id,
            "text_delta": delta,
            "text": full_text,
            "elapsed_sec": round(elapsed, 4),
            "tok_per_sec": round(tps, 2),
        }

        if step + 1 >= max_new_tokens:
            break

        logits = forward_decode_one_token(model, next_tok.reshape(1, 1), cache)
        next_tok = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
        mx.eval(next_tok)
        tok_id = int(next_tok.item())
        steady_tokens += 1

    total_gen_sec = max(time.perf_counter() - t_gen_start, 1e-6)
    steady_sec = max(time.perf_counter() - t_steady_start, 1e-6)
    steady_tps = (steady_tokens / steady_sec) if steady_tokens > 0 else (len(generated_ids) / total_gen_sec)
    return {
        "text": prev_text,
        "token_ids": generated_ids,
        "n_generated": len(generated_ids),
        "t_first_token_ms": round(t_first_ms, 2),
        "decode_sec": round(total_gen_sec, 4),
        "decode_tok_per_sec": round(steady_tps, 2),
        "overall_tok_per_sec": round(len(generated_ids) / total_gen_sec, 2),
    }


def generate_greedy(
    model: Any,
    tokenizer: Any,
    cache: list[Any],
    first_logits: mx.array,
    *,
    max_new_tokens: int = 64,
    stop_on_eos: bool = True,
) -> dict[str, Any]:
    """Run greedy decode to completion and return final text + timing telemetry."""
    gen = generate_greedy_stream(
        model,
        tokenizer,
        cache,
        first_logits,
        max_new_tokens=max_new_tokens,
        stop_on_eos=stop_on_eos,
    )
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return dict(stop.value)


def extract_xray_telemetry(
    cache: list[Any],
    *,
    total_prefix_tokens: int,
    file_spans: Sequence[dict[str, Any]],
    target_spans: Optional[Sequence[dict[str, Any]]] = None,
    n_bins: int = 64,
) -> dict[str, Any]:
    """Compute per-file retention density, 36-layer depth profile, and target span survival."""
    import numpy as np

    n_layers = len(cache)
    c_lo = max(0, int(math.floor(0.38 * n_layers)))
    c_hi = min(n_layers, max(c_lo + 1, int(math.ceil(0.62 * n_layers))))

    all_counts = np.zeros(max(1, total_prefix_tokens), dtype=np.float32)
    coord_counts = np.zeros(max(1, total_prefix_tokens), dtype=np.float32)
    layer_budgets: list[int] = []
    total_lh = 0
    coord_lh = 0

    for li, c in enumerate(cache):
        pos_mx = c.active_positions()
        mx.eval(pos_mx)
        pos_np = np.asarray(pos_mx, dtype=np.int32)
        h_kv, k_l = pos_np.shape
        layer_budgets.append(int(k_l))
        total_lh += h_kv
        flat = pos_np.reshape(-1)
        valid = flat[(flat >= 0) & (flat < total_prefix_tokens)]
        if valid.size > 0:
            np.add.at(all_counts, valid, 1.0)
            if c_lo <= li < c_hi:
                np.add.at(coord_counts, valid, 1.0)
        if c_lo <= li < c_hi:
            coord_lh += h_kv

    all_density = all_counts / float(max(1, total_lh))
    coord_density = coord_counts / float(max(1, coord_lh))

    bins: list[dict[str, Any]] = []
    n_b = max(4, min(int(n_bins), max(4, total_prefix_tokens)))
    for bi in range(n_b):
        s = int(bi * total_prefix_tokens // n_b)
        e = max(s + 1, int((bi + 1) * total_prefix_tokens // n_b))
        e = min(total_prefix_tokens, e)
        bins.append(
            {
                "bin": bi,
                "start_tok": s,
                "end_tok": e,
                "depth_pct": round(100.0 * (0.5 * (s + e)) / float(max(1, total_prefix_tokens)), 1),
                "density": round(float(all_density[s:e].mean()), 4),
                "coord_density": round(float(coord_density[s:e].mean()), 4),
            }
        )

    per_file: list[dict[str, Any]] = []
    for fs in file_spans:
        s = max(0, int(fs["start_tok"]))
        e = min(total_prefix_tokens, int(fs["end_tok"]))
        if e <= s:
            continue
        per_file.append(
            {
                "name": str(fs["name"]),
                "kind": str(fs.get("kind", "file")),
                "start_tok": s,
                "end_tok": e,
                "length_tok": e - s,
                "depth_pct": round(100.0 * (0.5 * (s + e)) / float(max(1, total_prefix_tokens)), 1),
                "retained_density": round(float(all_density[s:e].mean()), 4),
                "coord_density": round(float(coord_density[s:e].mean()), 4),
                "any_token_kept": bool(all_counts[s:e].max() > 0.0),
            }
        )

    target_reports: list[dict[str, Any]] = []
    if target_spans:
        for ts in target_spans:
            s = max(0, int(ts["start_tok"]))
            e = min(total_prefix_tokens, int(ts["end_tok"]))
            if e <= s:
                continue
            max_cnt = float(all_counts[s:e].max())
            target_reports.append(
                {
                    "id": str(ts.get("id", "")),
                    "depth_label": str(ts.get("depth_label", "")),
                    "file_name": str(ts.get("file_name", "")),
                    "start_tok": s,
                    "end_tok": e,
                    "retained_density": round(float(all_density[s:e].mean()), 4),
                    "coord_density": round(float(coord_density[s:e].mean()), 4),
                    "survived": bool(max_cnt > 0.0),
                }
            )

    return {
        "total_prefix_tokens": int(total_prefix_tokens),
        "layer_budgets": layer_budgets,
        "coord_layer_range": [c_lo, c_hi],
        "bins": bins,
        "per_file": per_file,
        "target_spans": target_reports,
    }
