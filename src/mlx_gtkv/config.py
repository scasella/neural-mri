"""Locked 8-weight Grassmann-Torque ``GT-KV v1.2 / v1.3`` configuration for Apple Silicon MLX.

Exact weights from ``artifacts/wave8_kv_compression/gt_kv_whitebox_law.json``
(SHA-256 ``81cc70de0a52217aacbce18f076d79bb9eca470eb780719fba25b07619c715b3``).
Zero retraining; zero additional learned parameters (Gate S0 Lock).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOCKED_LAW_SHA256: str = "81cc70de0a52217aacbce18f076d79bb9eca470eb780719fba25b07619c715b3"

LOCKED_FEATURE_NAMES: tuple[str, ...] = (
    "focus_x_log1p_torque_v",
    "diffuse_x_log1p_lev_v",
    "diffuse_x_log1p_lev_k",
    "focus_x_log1p_gqa_max",
    "focus_x_log1p_gqa_disp",
)
LOCKED_W_WITHIN: tuple[float, float, float, float, float] = (
    0.765607,
    0.314496,
    0.0,
    0.550404,
    0.109515,
)
LOCKED_FOCUS_C0: float = 0.022998
LOCKED_DEPTH_Z0: float = 0.462866
LOCKED_DEPTH_BETA_MID: float = 0.65
LOCKED_DEPTH_SIGMA: float = 0.20

# Analytical hyperparameters (0 learned weights)
LOCKED_RIDGE_ALPHA: float = 0.50
LOCKED_TORQUE_LAMBDA: float = 0.50
LOCKED_POOL_KERNEL: int = 5
LOCKED_K_SINK: int = 4
LOCKED_W_OBS: int = 32
N_REF_MID: int = 864
K_NEEDLE_CAP: int = 17

# Exact physical 4-bit (group_size=64) byte parity slots for Qwen3-4B (36L, 8 KV heads, d=128)
# 14,560 slots * 41,472 B/tok = 603,832,320 B = 575.86 MiB <= 576.0 MiB (603,979,776 B)
DEFAULT_4BIT_PARITY_SLOTS: int = 14560
DEFAULT_4BIT_ULTRA_SLOTS: int = 4096


def bytes_per_token_kv(
    *,
    n_layers: int = 36,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    quantize_bits: int | None = None,
    quantize_group_size: int = 64,
    dtype_bytes: int = 2,
) -> int:
    """Exact physical bytes per KV token across all layers (including scales & biases)."""
    if quantize_bits is None:
        return int(n_layers) * 2 * int(n_kv_heads) * int(head_dim) * int(dtype_bytes)
    el_per_u32 = 32 // int(quantize_bits)
    packed_bytes = (int(head_dim) // el_per_u32) * 4
    n_groups = int(head_dim) // int(quantize_group_size)
    meta_bytes = 2 * n_groups * int(dtype_bytes)  # scales + biases
    per_vec = packed_bytes + meta_bytes
    return int(n_layers) * 2 * int(n_kv_heads) * per_vec


def max_slots_for_kv_mib(
    max_kv_mib: float,
    *,
    n_layers: int = 36,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    quantize_bits: int | None = 4,
    quantize_group_size: int = 64,
    dtype_bytes: int = 2,
    align: int = 16,
) -> int:
    """Largest aligned ``max_kv_size`` whose exact physical footprint is ``<= max_kv_mib`` MiB."""
    budget_bytes = int(math.floor(float(max_kv_mib) * (1024.0**2)))
    bpt = bytes_per_token_kv(
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        quantize_bits=quantize_bits,
        quantize_group_size=quantize_group_size,
        dtype_bytes=dtype_bytes,
    )
    raw = max(64, budget_bytes // max(1, bpt))
    if align > 1:
        raw = (raw // align) * align
    return max(64, int(raw))


@dataclass(frozen=True)
class MLXGTKVConfig:
    """Configuration for rolling chunked Apple Silicon ``MLX-GTKV v1.2 / v1.3``."""

    # Locked 8-weight GT-KV v1.2 law (Gate S0: zero learned parameter changes)
    w_within: tuple[float, float, float, float, float] = LOCKED_W_WITHIN
    focus_c0: float = LOCKED_FOCUS_C0
    depth_z0: float = LOCKED_DEPTH_Z0
    depth_beta_mid: float = LOCKED_DEPTH_BETA_MID
    depth_sigma: float = LOCKED_DEPTH_SIGMA
    ridge_alpha: float = LOCKED_RIDGE_ALPHA
    torque_lambda: float = LOCKED_TORQUE_LAMBDA
    pool_kernel: int = LOCKED_POOL_KERNEL
    k_sink: int = LOCKED_K_SINK
    w_obs: int = LOCKED_W_OBS
    n_ref_mid: int = N_REF_MID
    k_needle_cap: int = K_NEEDLE_CAP
    prune_zero_weights: bool = True

    # Rolling chunked engine parameters
    max_kv_size: int = 4096
    chunk_size: int = 2048
    strided_landmarks: int = 16
    tail_landmarks: int = 16
    uniform_layers: bool = False
    use_streaming_reservoir: bool = False
    layer_batch_size: int = 12  # Auto-capped dynamically by N_mid so scratch RAM <= ~280 MB

    # v1.3 Upgrade A: SO(4) isoclinic Clifford rotor + native Metal 4-bit quantized KV
    quantize_bits: int | None = None  # None = 16-bit bfloat16; 4 = native Metal 4-bit KV
    quantize_group_size: int = 64
    use_so4_rotor: bool = True  # Only active when quantize_bits is not None

    # v1.3 Upgrade B: 83.3% Coordinate-First Observation Skip (mathematically bit-identical!)
    use_coord_first_obs_skip: bool = True

    # v1.3 Upgrade C: 96K -> 128K rolling compaction cliff fixes (0 learned weights)
    query_blind_diffuse_lock: bool = True  # Lock g_focus=0 on query-blind prefix chunks
    span_pool_kernel: int = 5  # Local span-coherent leverage pooling (3 = exact v1.2)
    span_max_blend: float = 0.35  # Max-preserving blend for intact multi-token identifiers (0.0 = exact v1.2)

    @property
    def n_learned_weights(self) -> int:
        return len(self.w_within) + 3

    @property
    def is_quantized(self) -> bool:
        return self.quantize_bits is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "locked_law_sha256": LOCKED_LAW_SHA256,
            "feature_names": list(LOCKED_FEATURE_NAMES),
            "w_within": [float(x) for x in self.w_within],
            "focus_c0": float(self.focus_c0),
            "depth_z0": float(self.depth_z0),
            "depth_beta_mid": float(self.depth_beta_mid),
            "depth_sigma": float(self.depth_sigma),
            "ridge_alpha": float(self.ridge_alpha),
            "torque_lambda": float(self.torque_lambda),
            "pool_kernel": int(self.pool_kernel),
            "k_sink": int(self.k_sink),
            "w_obs": int(self.w_obs),
            "n_ref_mid": int(self.n_ref_mid),
            "max_kv_size": int(self.max_kv_size),
            "chunk_size": int(self.chunk_size),
            "strided_landmarks": int(self.strided_landmarks),
            "tail_landmarks": int(self.tail_landmarks),
            "uniform_layers": bool(self.uniform_layers),
            "use_streaming_reservoir": bool(self.use_streaming_reservoir),
            "layer_batch_size": int(self.layer_batch_size),
            "quantize_bits": self.quantize_bits,
            "quantize_group_size": int(self.quantize_group_size),
            "use_so4_rotor": bool(self.use_so4_rotor),
            "use_coord_first_obs_skip": bool(self.use_coord_first_obs_skip),
            "query_blind_diffuse_lock": bool(self.query_blind_diffuse_lock),
            "span_pool_kernel": int(self.span_pool_kernel),
            "span_max_blend": float(self.span_max_blend),
            "n_learned_weights": self.n_learned_weights,
        }

    @classmethod
    def v1_2_16bit(cls, max_kv_size: int = 4096, **overrides: Any) -> "MLXGTKVConfig":
        """Exact ``v1.2`` 16-bit baseline configuration (576.0 MiB at 4,096 slots)."""
        params: dict[str, Any] = dict(
            max_kv_size=int(max_kv_size),
            quantize_bits=None,
            use_so4_rotor=False,
            use_coord_first_obs_skip=True,
            query_blind_diffuse_lock=False,
            span_pool_kernel=3,
            span_max_blend=0.0,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def v1_3_4d_ultra(cls, max_kv_size: int = DEFAULT_4BIT_ULTRA_SLOTS, **overrides: Any) -> "MLXGTKVConfig":
        """``MLX_GTKV_4D_Ultra``: ``SO(4)`` 4-bit @ 4,096 slots = 162.0 MiB (56.9x-113.8x compression)."""
        params: dict[str, Any] = dict(
            max_kv_size=int(max_kv_size),
            quantize_bits=4,
            quantize_group_size=64,
            use_so4_rotor=True,
            use_coord_first_obs_skip=True,
            query_blind_diffuse_lock=True,
            span_pool_kernel=5,
            span_max_blend=0.35,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def v1_3_4d_parity(cls, max_kv_size: int = DEFAULT_4BIT_PARITY_SLOTS, **overrides: Any) -> "MLXGTKVConfig":
        """``MLX_GTKV_4D_Parity``: ``SO(4)`` 4-bit @ 14,560 slots = 575.86 MiB <= 576.0 MiB parity."""
        params: dict[str, Any] = dict(
            max_kv_size=int(max_kv_size),
            quantize_bits=4,
            quantize_group_size=64,
            use_so4_rotor=True,
            use_coord_first_obs_skip=True,
            query_blind_diffuse_lock=True,
            span_pool_kernel=5,
            span_max_blend=0.35,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def for_memory_budget_mb(
        cls,
        max_kv_bytes_mb: float = 576.0,
        *,
        n_layers: int = 36,
        n_kv_heads: int = 8,
        head_dim: int = 128,
        quantize_4bit_so4: bool = True,
        group_size: int = 64,
        **overrides: Any,
    ) -> "MLXGTKVConfig":
        """Compute exact ``max_kv_size`` fitting strictly within ``max_kv_bytes_mb`` MiB."""
        bits = 4 if quantize_4bit_so4 else None
        slots = max_slots_for_kv_mib(
            max_kv_bytes_mb,
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            quantize_bits=bits,
            quantize_group_size=group_size,
            align=16,
        )
        if quantize_4bit_so4:
            return cls.v1_3_4d_parity(max_kv_size=slots, quantize_group_size=group_size, **overrides)
        return cls(max_kv_size=slots, quantize_bits=None, use_so4_rotor=False, **overrides)

    @classmethod
    def from_law_json(cls, law_path: str | Path, **overrides: Any) -> "MLXGTKVConfig":
        """Load and SHA-256 verify the locked Wave 8 white-box law JSON."""
        p = Path(law_path)
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != LOCKED_LAW_SHA256:
            raise ValueError(f"Law JSON SHA-256 mismatch: {digest} != {LOCKED_LAW_SHA256}")
        data = json.loads(raw.decode("utf-8"))
        return cls(
            w_within=tuple(float(x) for x in data["w_within"]),
            focus_c0=float(data["focus_c0"]),
            depth_z0=float(data["depth_z0"]),
            depth_beta_mid=float(data["depth_beta_mid"]),
            depth_sigma=float(data["depth_sigma_fixed"]),
            ridge_alpha=float(data["ridge_alpha"]),
            torque_lambda=float(data["torque_lambda"]),
            pool_kernel=int(data["pool_kernel"]),
            k_sink=int(data["k_sink"]),
            w_obs=int(data["w_obs"]),
            **overrides,
        )
