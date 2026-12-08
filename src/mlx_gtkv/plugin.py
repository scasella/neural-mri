"""Drop-in ``mlx-lm`` plugin enabling ``mlx_lm.generate`` & ``stream_generate`` with ``MLX-GTKV``.

3-line quickstart::

    import mlx_lm
    from mlx_gtkv import make_gtkv_prompt_cache, patch_mlx_lm_model

    model, tokenizer = mlx_lm.load("mlx-community/Qwen3-4B-Instruct-2507-6bit")
    patch_mlx_lm_model(model)
    cache = make_gtkv_prompt_cache(model, max_kv_bytes_mb=576.0, quantize_4bit_so4=True)
    text = mlx_lm.generate(model, tokenizer, prompt=long_prompt, prompt_cache=cache, max_tokens=64)
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx

from mlx_gtkv.cache import (
    MLXQuantizedRollingKVCache,
    MLXRollingKVCache,
    make_quantized_rolling_cache,
    make_rolling_cache,
)
from mlx_gtkv.config import MLXGTKVConfig, max_slots_for_kv_mib
from mlx_gtkv.engine import (
    _compact_rolling_cache,
    _forward_chunk_with_obs,
    forward_decode_one_token,
)
from mlx_gtkv.kernel import compute_coordinate_layer_budgets


def _infer_model_kv_geometry(model: Any) -> tuple[int, int, int]:
    """Infer ``(n_layers, n_kv_heads, head_dim)`` from an ``mlx_lm`` transformer model."""
    layers = getattr(model, "layers", None)
    if layers is None and hasattr(model, "model"):
        layers = getattr(model.model, "layers", None)
    if not layers:
        raise ValueError("Unable to locate transformer layers on model.")
    n_layers = len(layers)

    args = getattr(model, "args", None)
    if args is None and hasattr(model, "model"):
        args = getattr(model.model, "args", None)
    if args is not None:
        n_kv_heads = int(getattr(args, "num_key_value_heads", getattr(args, "num_attention_heads", 8)))
        head_dim = int(
            getattr(
                args,
                "head_dim",
                int(getattr(args, "hidden_size", 2560)) // max(1, int(getattr(args, "num_attention_heads", 32))),
            )
        )
        return n_layers, n_kv_heads, head_dim

    attn0 = layers[0].self_attn
    n_kv_heads = int(getattr(attn0, "n_kv_heads", 8))
    head_dim = int(round(1.0 / max(float(getattr(attn0, "scale", 128**-0.5)) ** 2, 1e-9)))
    return n_layers, n_kv_heads, head_dim


def make_gtkv_prompt_cache(
    model: Any,
    *,
    max_kv_bytes_mb: float = 576.0,
    max_kv_size: Optional[int] = None,
    quantize_4bit_so4: bool = True,
    use_so4_rotor: bool = True,
    bits: int = 4,
    group_size: int = 64,
    chunk_size: int = 2048,
    config: Optional[MLXGTKVConfig] = None,
) -> list[Any]:
    """Create a drop-in ``MLX-GTKV`` prompt cache sized to ``max_kv_bytes_mb`` MiB or ``max_kv_size``.

    Args:
        model: Loaded ``mlx_lm`` model (e.g., ``Qwen3-4B-Instruct-2507-6bit``).
        max_kv_bytes_mb: Hard physical KV-cache RAM ceiling in MiB (default ``576.0 MiB``,
            which packs ``14,560`` tokens in ``SO(4)`` 4-bit mode or ``4,096`` tokens in 16-bit).
        max_kv_size: Optional explicit per-layer token budget overriding ``max_kv_bytes_mb``.
        quantize_4bit_so4: Enable native Metal 4-bit quantized KV with ``SO(4)`` Clifford rotor.
        use_so4_rotor: Whether to apply the canonical ``SO(4)`` rotor when quantized (default ``True``).
        bits: Quantization bit-width when ``quantize_4bit_so4=True`` (default ``4``).
        group_size: Quantization group size aligned to ``R_64 in SO(64)`` (default ``64``).
        chunk_size: Rolling prefill chunk size (default ``2048``).
        config: Optional explicit ``MLXGTKVConfig`` overriding defaults.
    """
    n_layers, n_kv_heads, head_dim = _infer_model_kv_geometry(model)

    if config is not None:
        cfg = config
        slots = int(max_kv_size) if max_kv_size is not None else int(cfg.max_kv_size)
        is_q = cfg.quantize_bits is not None
        q_bits = int(cfg.quantize_bits) if is_q else int(bits)
        q_gs = int(cfg.quantize_group_size)
        rotor = bool(cfg.use_so4_rotor)
    else:
        is_q = bool(quantize_4bit_so4)
        q_bits = int(bits) if is_q else 16
        q_gs = int(group_size)
        rotor = bool(use_so4_rotor) if is_q else False
        if max_kv_size is not None:
            slots = int(max_kv_size)
        else:
            slots = max_slots_for_kv_mib(
                max_kv_bytes_mb,
                n_layers=n_layers,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                quantize_bits=(q_bits if is_q else None),
                quantize_group_size=q_gs,
                align=16,
            )
        if is_q:
            cfg = MLXGTKVConfig.v1_3_4d_parity(
                max_kv_size=slots,
                chunk_size=int(chunk_size),
                quantize_bits=q_bits,
                quantize_group_size=q_gs,
                use_so4_rotor=rotor,
            )
        else:
            cfg = MLXGTKVConfig(
                max_kv_size=slots,
                chunk_size=int(chunk_size),
                quantize_bits=None,
                use_so4_rotor=False,
            )

    if is_q:
        return make_quantized_rolling_cache(
            n_layers=n_layers,
            max_kv_size=slots,
            bits=q_bits,
            group_size=q_gs,
            use_so4_rotor=rotor,
            gtkv_config=cfg,
        )
    return make_rolling_cache(n_layers=n_layers, max_kv_size=slots, gtkv_config=cfg)


def _is_gtkv_cache_list(cache: Any) -> bool:
    return (
        isinstance(cache, list)
        and len(cache) > 0
        and isinstance(cache[0], (MLXRollingKVCache, MLXQuantizedRollingKVCache))
    )


def patch_mlx_lm_model(model: Any) -> Any:
    """Reversibly enable ``SO(4)`` 4-bit fused decode and automatic rolling ``GT-KV`` compaction.

    Once patched, standard ``mlx_lm.generate(model, tokenizer, prompt=..., prompt_cache=cache)``
    and ``mlx_lm.stream_generate(...)`` transparently execute:
      - Automatic rolling chunked ``GT-KV`` compaction whenever prefill exceeds ``max_kv_size``.
      - Native Metal fused 4-bit ``quantized_scaled_dot_product_attention`` with ``SO(4)``
        query/key/value/output rotations during ``L == 1`` decode (zero KV dequantization!).
      - Exact zero-overhead passthrough when called with standard ``KVCache`` or ``cache=None``.

    Call ``unpatch_mlx_lm_model(model)`` to disable on this instance at any time.
    """
    cls = type(model)
    if not getattr(cls, "_mlx_gtkv_class_hooked", False):
        orig_call = cls.__call__

        def _gtkv_wrapped_call(
            self: Any,
            inputs: mx.array,
            cache: Any = None,
            input_embeddings: Optional[mx.array] = None,
            **kwargs: Any,
        ) -> mx.array:
            if (
                (not getattr(self, "_mlx_gtkv_patched", False))
                or input_embeddings is not None
                or (not _is_gtkv_cache_list(cache))
            ):
                if input_embeddings is not None:
                    return orig_call(self, inputs, cache=cache, input_embeddings=input_embeddings, **kwargs)
                return orig_call(self, inputs, cache=cache, **kwargs)

            seq_len = int(inputs.shape[1])
            c0 = cache[0]

            # Fast path: L == 1 autoregressive decode
            if seq_len == 1:
                if getattr(c0, "use_so4_rotor", False):
                    # Temporarily bypass recursion guard inside forward_decode_one_token
                    self._mlx_gtkv_patched = False
                    try:
                        return forward_decode_one_token(self, inputs, cache)
                    finally:
                        self._mlx_gtkv_patched = True
                return orig_call(self, inputs, cache=cache, **kwargs)

            # Chunk prefill (seq_len > 1) on MLXRollingKVCache / MLXQuantizedRollingKVCache
            cfg: MLXGTKVConfig = getattr(c0, "gtkv_config", None) or MLXGTKVConfig(
                max_kv_size=int(c0.max_size),
                quantize_bits=(int(c0.bits) if hasattr(c0, "bits") else None),
                quantize_group_size=int(getattr(c0, "group_size", 64)),
                use_so4_rotor=bool(getattr(c0, "use_so4_rotor", False)),
            )
            max_kv = int(c0.max_size)
            k_cur_after = c0.size() + seq_len
            will_compact = k_cur_after > max_kv
            is_quant = hasattr(c0, "bits")

            if (not will_compact) and (not is_quant):
                return orig_call(self, inputs, cache=cache, **kwargs)

            keep_tail = min(int(cfg.w_obs), max(1, k_cur_after - int(cfg.k_sink) - 2))
            is_query_like = seq_len <= 128 and c0.size() >= max_kv
            policy_name = (
                "MLX_GTKV_4D_Parity"
                if (is_quant and getattr(c0, "use_so4_rotor", False))
                else ("MLX_GTKV_4bit_NoRotor_Parity" if is_quant else "MLX_GTKV")
            )
            prev_kept = [c.size() for c in cache]
            logits, snap_l, gmax_l, gdisp_l, fc_l, obs_meta = _forward_chunk_with_obs(
                self,
                inputs,
                cache,
                policy=policy_name,  # type: ignore[arg-type]
                is_query_turn=is_query_like,
                keep_tail=keep_tail,
                config=cfg,
                compute_obs=will_compact,
                compute_logits=True,
                return_all_logits=(seq_len <= 64),
            )
            if will_compact:
                if is_query_like:
                    budgets = [min(c.size(), b) if b > 0 else max_kv for c, b in zip(cache, prev_kept)]
                    if sum(budgets) > len(cache) * max_kv:
                        budgets = compute_coordinate_layer_budgets(
                            len(cache), k_cur_after, max_kv, config=cfg, keep_tail=keep_tail
                        )
                else:
                    budgets = [max_kv] * len(cache)
                _compact_rolling_cache(
                    cache,
                    policy=policy_name,  # type: ignore[arg-type]
                    target_budgets=budgets,
                    keep_tail=keep_tail,
                    snap_list=snap_l,
                    gmax_list=gmax_l,
                    gdisp_list=gdisp_l,
                    fc_list=fc_l,
                    config=cfg,
                    obs_meta=obs_meta,
                    prev_kept_before_chunk=prev_kept,
                    chunk_tokens=seq_len,
                    is_query_turn=is_query_like,
                )
            assert logits is not None
            return logits

        cls._mlx_gtkv_orig_call = orig_call
        cls.__call__ = _gtkv_wrapped_call
        cls._mlx_gtkv_class_hooked = True

    model._mlx_gtkv_patched = True
    return model


def unpatch_mlx_lm_model(model: Any) -> Any:
    """Disable ``MLX-GTKV`` hooks on ``model`` without affecting other instances."""
    model._mlx_gtkv_patched = False
    return model
