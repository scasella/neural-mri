"""Standalone reproducer verifying the ``mlx_lm`` ``RotatingKVCache.make_mask`` sink-masking bug & fix.

Does NOT mutate installed ``mlx_lm`` site-packages. Demonstrates:
  1. Unpatched ``RotatingKVCache(max_size=64, keep=4).make_mask(N=16)`` masks out all 4
     pinned sink columns ``0..3`` for query rows ``i >= 4`` once the cache is full.
  2. Applying the proposed ``(rinds < self.keep) & (linds >= rinds)`` mask union restores
     100% sink visibility for every query row while remaining strictly causal even when
     ``offset == 0`` and leaving hybrid sliding-window layers (``window_size < max_size``) untouched.
"""

from __future__ import annotations

import mlx.core as mx

from mlx_gtkv._compat import ensure_mlx_lm_compat


def _fixed_rotating_make_mask(
    cache,
    N: int,
    window_size: int | None = None,
    return_array: bool = False,
):
    from mlx_lm.models.base import create_causal_mask

    if N > 1:
        ws = window_size or cache.max_size
        offset = min(cache.max_size - 1, cache.offset)
        if offset + N > ws or return_array:
            mask = create_causal_mask(N, offset, window_size=ws)
            if cache.keep > 0 and ws >= cache.max_size:
                rinds = mx.arange(offset + N)[None]
                linds = mx.arange(offset, offset + N)[:, None]
                mask = mask | ((rinds < cache.keep) & (linds >= rinds))
            return mask
        return "causal"
    return cache.make_mask(N, window_size=window_size, return_array=return_array)


def test_repro_upstream_rotating_kv_cache_masks_out_sinks():
    ensure_mlx_lm_compat()
    from mlx_lm.models.cache import RotatingKVCache

    cache = RotatingKVCache(max_size=64, keep=4)
    # Fill cache to capacity (64 tokens)
    k = mx.zeros((1, 2, 64, 16), dtype=mx.bfloat16)
    v = mx.zeros((1, 2, 64, 16), dtype=mx.bfloat16)
    cache.update_and_fetch(k, v)
    assert cache.offset == 64

    # Next chunk / query turn of N = 16 tokens
    buggy_mask = cache.make_mask(16)
    fixed_mask = _fixed_rotating_make_mask(cache, 16)
    mx.eval(buggy_mask, fixed_mask)

    # Confirm upstream bug: rows 4..15 have 0 / 4 sink tokens visible!
    assert buggy_mask.shape == (16, 63 + 16)
    assert int(mx.sum(buggy_mask[4:, :4]).item()) == 0, "Expected upstream RotatingKVCache to mask out sinks"
    assert not bool(buggy_mask[1, 0].item()), "Row 1 masks out BOS sink 0 in upstream mlx-lm"

    # Confirm proposed fix: ALL 16 query rows see ALL 4 pinned sinks!
    assert fixed_mask.shape == (16, 63 + 16)
    assert bool(mx.all(fixed_mask[:, :4]).item()), "Fixed mask must keep all 4 sink columns visible"
    # Non-sink sliding window & causality remain identical
    assert bool(mx.all(fixed_mask[:, 4:] == buggy_mask[:, 4:]).item())


def test_fixed_mask_strictly_causal_at_offset_zero_and_respects_sliding_window():
    ensure_mlx_lm_compat()
    from mlx_lm.models.cache import RotatingKVCache

    # Case A: offset == 0, N = 80 > max_size = 64 -> must NOT attend to future sink columns!
    cache_empty = RotatingKVCache(max_size=64, keep=4)
    m0 = _fixed_rotating_make_mask(cache_empty, 80)
    mx.eval(m0)
    assert m0.shape == (80, 80)
    # Upper triangle of first 4x4 block must remain strictly False (causal)
    for i in range(4):
        for j in range(4):
            assert bool(m0[i, j].item()) == (i >= j)
    # Rows 4..79 see all 4 sinks
    assert bool(mx.all(m0[4:, :4]).item())

    # Case B: hybrid sliding-window layer (window_size = 16 < max_size = 64) stays untouched
    cache_full = RotatingKVCache(max_size=64, keep=4)
    cache_full.offset = 64
    m_sw_orig = cache_full.make_mask(16, window_size=16)
    m_sw_fixed = _fixed_rotating_make_mask(cache_full, 16, window_size=16)
    mx.eval(m_sw_orig, m_sw_fixed)
    assert bool(mx.all(m_sw_orig == m_sw_fixed).item())
