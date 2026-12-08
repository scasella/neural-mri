"""Compatibility alias module re-exporting ``mlx_lm`` model-patching helpers from ``mlx_gtkv.plugin``."""

from __future__ import annotations

from mlx_gtkv.plugin import (
    make_gtkv_prompt_cache,
    patch_mlx_lm_model,
    unpatch_mlx_lm_model,
)

__all__ = [
    "make_gtkv_prompt_cache",
    "patch_mlx_lm_model",
    "unpatch_mlx_lm_model",
]
