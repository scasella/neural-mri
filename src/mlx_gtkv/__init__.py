"""``mlx_gtkv``: Native Apple Silicon MLX Rolling Chunked Grassmann-Torque + ``SO(4)`` 4-Bit KV Compression."""

from __future__ import annotations

import importlib
from typing import Any

from mlx_gtkv.config import (
    DEFAULT_4BIT_PARITY_SLOTS,
    DEFAULT_4BIT_ULTRA_SLOTS,
    K_NEEDLE_CAP,
    LOCKED_DEPTH_BETA_MID,
    LOCKED_DEPTH_SIGMA,
    LOCKED_DEPTH_Z0,
    LOCKED_FEATURE_NAMES,
    LOCKED_FOCUS_C0,
    LOCKED_K_SINK,
    LOCKED_LAW_SHA256,
    LOCKED_POOL_KERNEL,
    LOCKED_RIDGE_ALPHA,
    LOCKED_TORQUE_LAMBDA,
    LOCKED_W_OBS,
    LOCKED_W_WITHIN,
    MLXGTKVConfig,
    N_REF_MID,
    bytes_per_token_kv,
    max_slots_for_kv_mib,
)

__version__ = "1.3.1"

_LAZY_EXPORTS: dict[str, str] = {
    # _compat
    "DEFAULT_MODEL_REPO": "mlx_gtkv._compat",
    "check_safe_working_set": "mlx_gtkv._compat",
    "clear_metal_memory": "mlx_gtkv._compat",
    "ensure_mlx_lm_compat": "mlx_gtkv._compat",
    "get_active_metal_bytes": "mlx_gtkv._compat",
    "get_metal_device_info": "mlx_gtkv._compat",
    "get_peak_metal_bytes": "mlx_gtkv._compat",
    "load_local_qwen3": "mlx_gtkv._compat",
    "projected_kv_bytes": "mlx_gtkv._compat",
    "reset_peak_metal_memory": "mlx_gtkv._compat",
    "resolve_local_model_path": "mlx_gtkv._compat",
    # rotor
    "apply_so4_inverse": "mlx_gtkv.rotor",
    "apply_so4_rotor": "mlx_gtkv.rotor",
    "build_so4_group_matrix_np": "mlx_gtkv.rotor",
    "build_so4_l4_np": "mlx_gtkv.rotor",
    "build_so4_r64": "mlx_gtkv.rotor",
    "get_so4_rotor_pair": "mlx_gtkv.rotor",
    "measure_so4_smoothing_stats": "mlx_gtkv.rotor",
    # cache
    "MLXQuantizedRollingKVCache": "mlx_gtkv.cache",
    "MLXRollingKVCache": "mlx_gtkv.cache",
    "TrackedFullKVCache": "mlx_gtkv.cache",
    "TrackedRotatingKVCache": "mlx_gtkv.cache",
    "clone_prompt_cache": "mlx_gtkv.cache",
    "make_quantized_rolling_cache": "mlx_gtkv.cache",
    "make_rolling_cache": "mlx_gtkv.cache",
    "total_cache_nbytes": "mlx_gtkv.cache",
    "total_cache_tokens": "mlx_gtkv.cache",
    # engine
    "ALL_POLICIES": "mlx_gtkv.engine",
    "BOUNDED_POLICIES": "mlx_gtkv.engine",
    "V1_3_POLICIES": "mlx_gtkv.engine",
    "PolicyName": "mlx_gtkv.engine",
    "compute_kl_divergence_metrics": "mlx_gtkv.engine",
    "compute_teacher_forced_logprobs": "mlx_gtkv.engine",
    "extract_xray_telemetry": "mlx_gtkv.engine",
    "forward_decode_one_token": "mlx_gtkv.engine",
    "generate_greedy": "mlx_gtkv.engine",
    "generate_greedy_stream": "mlx_gtkv.engine",
    "is_gtkv_policy": "mlx_gtkv.engine",
    "make_policy_cache": "mlx_gtkv.engine",
    "prefill_prefix": "mlx_gtkv.engine",
    "prefill_query_turn": "mlx_gtkv.engine",
    "resolve_policy_config": "mlx_gtkv.engine",
    # plugin
    "make_gtkv_prompt_cache": "mlx_gtkv.plugin",
    "patch_mlx_lm_model": "mlx_gtkv.plugin",
    "unpatch_mlx_lm_model": "mlx_gtkv.plugin",
    # server & cli
    "create_app": "mlx_gtkv.server",
    "main_bench": "mlx_gtkv.cli",
    "main_demo": "mlx_gtkv.cli",
    # kernel
    "avg_pool_1d_replicate": "mlx_gtkv.kernel",
    "compute_coord_focus_psi": "mlx_gtkv.kernel",
    "compute_coordinate_layer_budgets": "mlx_gtkv.kernel",
    "compute_focus_c_v1_1": "mlx_gtkv.kernel",
    "compute_focus_c_v1_2": "mlx_gtkv.kernel",
    "compute_gt_kv_scores_mlx": "mlx_gtkv.kernel",
    "compute_gt_kv_scores_per_layer": "mlx_gtkv.kernel",
    "compute_pyramid_layer_budgets": "mlx_gtkv.kernel",
    "compute_rank2_schur_leverage_mlx": "mlx_gtkv.kernel",
    "coord_band_indices": "mlx_gtkv.kernel",
    "max_pool_1d_replicate": "mlx_gtkv.kernel",
    "select_topk_keep_indices": "mlx_gtkv.kernel",
}


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'mlx_gtkv' has no attribute {name!r}")


__all__ = [
    "__version__",
    "DEFAULT_4BIT_PARITY_SLOTS",
    "DEFAULT_4BIT_ULTRA_SLOTS",
    "K_NEEDLE_CAP",
    "LOCKED_DEPTH_BETA_MID",
    "LOCKED_DEPTH_SIGMA",
    "LOCKED_DEPTH_Z0",
    "LOCKED_FEATURE_NAMES",
    "LOCKED_FOCUS_C0",
    "LOCKED_K_SINK",
    "LOCKED_LAW_SHA256",
    "LOCKED_POOL_KERNEL",
    "LOCKED_RIDGE_ALPHA",
    "LOCKED_TORQUE_LAMBDA",
    "LOCKED_W_OBS",
    "LOCKED_W_WITHIN",
    "MLXGTKVConfig",
    "N_REF_MID",
    "bytes_per_token_kv",
    "max_slots_for_kv_mib",
    *_LAZY_EXPORTS.keys(),
]
