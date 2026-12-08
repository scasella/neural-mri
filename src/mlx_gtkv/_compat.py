"""Compatibility helpers, offline model resolution, and Apple Silicon Metal telemetry."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

import mlx.core as mx

DEFAULT_MODEL_REPO = "mlx-community/Qwen3-4B-Instruct-2507-6bit"

_MLX_LM_PATCHED = False


def ensure_mlx_lm_compat() -> None:
    """Guard ``transformers`` 5.x ``AutoTokenizer.register`` for ``mlx_lm`` 0.31.x.

    ``mlx_lm.tokenizer_utils`` registers ``"NewlineTokenizer"`` by string name, which
    raises ``AttributeError: 'str' object has no attribute '__module__'`` under
    ``transformers>=5.x``. Patching ``_LazyAutoMapping.register`` in-process keeps
    system site-packages untouched while making ``import mlx_lm`` seamless.
    """
    global _MLX_LM_PATCHED
    if _MLX_LM_PATCHED:
        return
    from transformers.models.auto import auto_factory

    orig_register = auto_factory._LazyAutoMapping.register

    def _compat_register(self: Any, key: Any, value: Any, exist_ok: bool = False) -> Any:
        if isinstance(key, str):
            self._extra_content[key] = value
            return None
        return orig_register(self, key, value, exist_ok=exist_ok)

    auto_factory._LazyAutoMapping.register = _compat_register
    _MLX_LM_PATCHED = True


def resolve_local_model_path(repo_id: str = DEFAULT_MODEL_REPO) -> Path:
    """Resolve a locally cached HuggingFace MLX snapshot with zero network downloads."""
    direct = Path(repo_id).expanduser()
    if direct.is_dir() and (direct / "config.json").exists():
        return direct.resolve()

    hub_dir = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub"
    cache_key = "models--" + repo_id.replace("/", "--")
    snap_root = hub_dir / cache_key / "snapshots"
    if snap_root.is_dir():
        # Prefer refs/main if present
        ref_main = hub_dir / cache_key / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text().strip()
            cand = snap_root / rev
            if cand.is_dir() and (cand / "config.json").exists():
                return cand.resolve()
        snaps = sorted(
            [p for p in snap_root.iterdir() if p.is_dir() and (p / "config.json").exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if snaps:
            return snaps[0].resolve()

    raise FileNotFoundError(
        f"Local MLX snapshot for {repo_id!r} not found under {snap_root}. "
        "Zero-download guardrail prevents downloading weights."
    )


def load_local_qwen3(
    repo_or_path: str = DEFAULT_MODEL_REPO,
) -> tuple[Any, Any, Path]:
    """Load the cached MLX Qwen3 model and tokenizer strictly offline."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ensure_mlx_lm_compat()
    import mlx_lm

    snap_path = resolve_local_model_path(repo_or_path)
    model, tokenizer = mlx_lm.load(str(snap_path))
    mx.eval(model.parameters())
    return model, tokenizer, snap_path


def get_metal_device_info() -> dict[str, Any]:
    """Return Apple Silicon Metal device telemetry and 82% safe working-set ceiling."""
    if hasattr(mx, "device_info"):
        raw = dict(mx.device_info())
    else:
        raw = dict(mx.metal.device_info())
    max_rec = int(raw.get("max_recommended_working_set_size", 0))
    mem_size = int(raw.get("memory_size", 0))
    safe_bytes = int(0.82 * max_rec) if max_rec > 0 else 0
    return {
        "device_name": str(raw.get("device_name", "Apple Silicon")),
        "architecture": str(raw.get("architecture", "unknown")),
        "memory_size_bytes": mem_size,
        "memory_size_gb": round(mem_size / 1e9, 3),
        "memory_size_gib": round(mem_size / (1024**3), 2),
        "max_recommended_working_set_bytes": max_rec,
        "max_recommended_working_set_gb": round(max_rec / 1e9, 3),
        "max_recommended_working_set_gib": round(max_rec / (1024**3), 2),
        "safe_working_set_82pct_bytes": safe_bytes,
        "safe_working_set_82pct_gb": round(safe_bytes / 1e9, 3),
        "safe_working_set_82pct_gib": round(safe_bytes / (1024**3), 2),
    }


def clear_metal_memory() -> None:
    """Release MLX Metal allocator cache and Python references between runs."""
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


def reset_peak_metal_memory() -> None:
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
        mx.metal.reset_peak_memory()


def get_peak_metal_bytes() -> int:
    if hasattr(mx, "get_peak_memory"):
        return int(mx.get_peak_memory())
    return int(mx.metal.get_peak_memory())


def get_active_metal_bytes() -> int:
    if hasattr(mx, "get_active_memory"):
        return int(mx.get_active_memory())
    return int(mx.metal.get_active_memory())


def projected_kv_bytes(
    n_tokens: int,
    *,
    n_layers: int = 36,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    dtype_bytes: int = 2,
) -> int:
    """Exact uncompressed KV cache byte footprint for ``n_tokens`` tokens."""
    return int(n_layers) * 2 * int(n_kv_heads) * int(n_tokens) * int(head_dim) * int(dtype_bytes)


def check_safe_working_set(
    projected_extra_bytes: int,
    *,
    active_weights_bytes: int | None = None,
    safety_fraction: float = 0.82,
) -> tuple[bool, dict[str, float]]:
    """Verify ``active_weights + projected_extra <= safety_fraction * max_recommended``."""
    info = get_metal_device_info()
    active_b = int(active_weights_bytes) if active_weights_bytes is not None else get_active_metal_bytes()
    limit_b = int(safety_fraction * info["max_recommended_working_set_bytes"])
    total_b = active_b + int(projected_extra_bytes)
    ok = total_b <= limit_b
    return ok, {
        "active_weights_gb": round(active_b / 1e9, 3),
        "projected_kv_gb": round(projected_extra_bytes / 1e9, 3),
        "projected_total_gb": round(total_b / 1e9, 3),
        "safe_limit_gb": round(limit_b / 1e9, 3),
        "max_recommended_gb": round(info["max_recommended_working_set_bytes"] / 1e9, 3),
    }
