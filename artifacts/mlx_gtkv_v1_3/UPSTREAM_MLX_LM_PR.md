# Upstream PR Proposal (`ml-explore/mlx-lm`): Fix `RotatingKVCache.make_mask` Masking Out Pinned Sink Tokens (`0 .. keep - 1`) During Chunked Prefill & Multi-Token Query Turns

## Summary

In `mlx_lm/models/cache.py`, `RotatingKVCache(max_size=W, keep=4)` physically retains the first `keep` attention sink tokens at KV slots `0 .. keep - 1` (StreamingLLM), followed by the `max_size - 1 - keep` most recent prefix tokens and the `N` newly appended chunk/query tokens (`_update_concat`, lines `449-467`).

However, when `N > 1` and `offset + N > window_size` (which occurs on **every chunked prefill step after the cache fills**, and on **every multi-token follow-up query turn**), `RotatingKVCache.make_mask` (lines `554-563`) returns:

```python
return create_causal_mask(N, offset, window_size=window_size)
```

where `offset = min(self.max_size - 1, self.offset)`.

Because `create_causal_mask` applies the sliding-window inequality `linds < rinds + window_size` uniformly across all key columns `rinds = 0 .. offset + N - 1`, **query row `i` (`linds = max_size - 1 + i`) permanently masks out sink columns `rinds < min(i, keep)`**:

- Query row `i = 0`: sees all `4` sinks (`0, 1, 2, 3`)
- Query row `i = 1`: **masks out sink `0` (`<|im_start|>` / BOS)** (`W < 0 + W` is `False`)
- Query row `i = 2`: **masks out sinks `0, 1`**
- Query row `i = 3`: **masks out sinks `0, 1, 2`**
- Query rows `i >= 4` (i.e., `2,044 / 2,048` tokens of every chunk and nearly all follow-up prompt tokens!): **masks out 100% of the pinned `keep = 4` sink tokens!**

Then, on the very next single-token decode step (`N == 1`), `make_mask(1)` returns `None`, suddenly unmasking all `4` sink tokens again after the entire prompt/query turn was encoded without them.

## Impact Observed on `Qwen3-4B-Instruct-2507-6bit` (`M4 Pro`)

On `16K` and `32K` multi-depth retrieval benchmarks with `RotatingKVCache(max_size=4096, keep=4)`, even when the target fact sits inside the surviving `90%` depth window (`100%` of target tokens still physically present in the cache), `Qwen3-4B` suffers severe attention sink destabilization during multi-token query prefill (`1/3 = 33%` recall on surviving `90%` spans vs. `3/3 = 100%` when sinks remain visible).

## Minimal Fix

Patch file: [`upstream_mlx_lm_rotating_kv_sink_fix.patch`](upstream_mlx_lm_rotating_kv_sink_fix.patch)

```python
if N > 1:
    window_size = window_size or self.max_size
    offset = min(self.max_size - 1, self.offset)
    if offset + N > window_size or return_array:
        mask = create_causal_mask(N, offset, window_size=window_size)
        if self.keep > 0 and window_size >= self.max_size:
            rinds = mx.arange(offset + N)[None]
            linds = mx.arange(offset, offset + N)[:, None]
            mask = mask | ((rinds < self.keep) & (linds >= rinds))
        return mask
    else:
        return "causal"
```

### Edge-Case Safety Proof

1. **Causal Safety at `offset == 0`:** The `& (linds >= rinds)` guard ensures that even during single-shot prefill (`offset == 0, N > max_size`), query row `i < keep` can never attend to future sink columns `j > i`.
2. **Sliding-Window Layer Safety:** The `window_size >= self.max_size` guard leaves hybrid local sliding-window attention layers (`window_size < max_size`, e.g., Gemma 2/3) completely unchanged.
3. **Zero Overhead When `keep == 0` or Short Prefill:** Identical fast path when `self.keep == 0` or `offset + N <= window_size`.

## Standalone Verification Reproducer

Run the included standalone reproducer test (requires no weight downloads):

```bash
pytest -v artifacts/mlx_gtkv_v1_3/test_repro_rotating_kv_sink_mask.py
```
