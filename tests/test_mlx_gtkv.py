"""Unit, parity, byte-budget, Schur clonal-division, and manifest integrity tests for ``mlx_gtkv``."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_gtkv import (
    BOUNDED_POLICIES,
    LOCKED_DEPTH_BETA_MID,
    LOCKED_DEPTH_SIGMA,
    LOCKED_DEPTH_Z0,
    LOCKED_FOCUS_C0,
    LOCKED_W_WITHIN,
    MLXGTKVConfig,
    MLXRollingKVCache,
    avg_pool_1d_replicate,
    clear_metal_memory,
    compute_coord_focus_psi,
    compute_coordinate_layer_budgets,
    compute_focus_c_v1_1,
    compute_focus_c_v1_2,
    compute_gt_kv_scores_mlx,
    compute_pyramid_layer_budgets,
    compute_rank2_schur_leverage_mlx,
    load_local_qwen3,
    prefill_prefix,
    prefill_query_turn,
    select_topk_keep_indices,
    total_cache_nbytes,
    total_cache_tokens,
)


@pytest.fixture(scope="module")
def qwen3_model_and_tok():
    try:
        model, tok, _ = load_local_qwen3()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    yield model, tok
    clear_metal_memory()


def test_locked_weights_exact():
    cfg = MLXGTKVConfig()
    assert cfg.w_within == (0.765607, 0.314496, 0.0, 0.550404, 0.109515)
    assert math.isclose(cfg.focus_c0, 0.022998, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(cfg.depth_z0, 0.462866, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(cfg.depth_beta_mid, 0.65, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(cfg.depth_sigma, 0.20, rel_tol=0, abs_tol=1e-9)
    assert cfg.n_learned_weights == 8
    assert LOCKED_W_WITHIN == cfg.w_within
    assert LOCKED_FOCUS_C0 == cfg.focus_c0
    assert LOCKED_DEPTH_Z0 == cfg.depth_z0
    assert LOCKED_DEPTH_BETA_MID == cfg.depth_beta_mid
    assert LOCKED_DEPTH_SIGMA == cfg.depth_sigma


def test_coordinate_and_pyramid_budget_parity():
    n_layers = 36
    b_bar = 4096
    k_cur = 6144
    coord = compute_coordinate_layer_budgets(n_layers, k_cur, b_bar)
    pyr = compute_pyramid_layer_budgets(n_layers, k_cur, b_bar)

    assert len(coord) == n_layers and len(pyr) == n_layers
    assert sum(coord) == n_layers * b_bar
    assert sum(pyr) == n_layers * b_bar
    assert all(b <= k_cur for b in coord)
    assert all(b <= k_cur for b in pyr)
    # Coordinate peaks near mid-network z0 ~ 0.463 (layers ~15-17)
    peak_coord_layer = max(range(n_layers), key=lambda i: coord[i])
    assert 13 <= peak_coord_layer <= 19
    # Pyramid peaks at layer 0 and decreases monotonically
    assert pyr[0] > pyr[n_layers // 2] > pyr[-1]


def test_focus_v1_2_exact_1k_identity_and_long_renorm():
    mx.random.seed(7)
    # Below N_ref = 864 -> exact identity with v1.1
    snap_short = mx.abs(mx.random.normal((36, 8, 512))) + 1e-4
    gmax_short = avg_pool_1d_replicate(snap_short, 5)
    f11 = compute_focus_c_v1_1(snap_short, gmax_short)
    f12 = compute_focus_c_v1_2(snap_short, gmax_short)
    mx.eval(f11, f12)
    assert float(mx.max(mx.abs(f11 - f12)).item()) == 0.0

    # Above N_ref = 864 -> exact squared log-ratio renormalization
    snap_long = mx.abs(mx.random.normal((36, 8, 4096))) + 1e-4
    gmax_long = avg_pool_1d_replicate(snap_long, 5)
    f11_l = compute_focus_c_v1_1(snap_long, gmax_long)
    f12_l = compute_focus_c_v1_2(snap_long, gmax_long)
    mx.eval(f11_l, f12_l)
    ratio = (math.log(864.0) / math.log(4096.0)) ** 2
    assert float(mx.max(mx.abs(f12_l - f11_l * ratio)).item()) < 1e-6
    psi = compute_coord_focus_psi(f12_l)
    assert 0.0 <= psi <= 1.0


def test_rank2_schur_mlx_clonal_division():
    """20 clones must receive ~1/20 leverage relative to 1 orthogonal singleton vector."""
    d = 64
    n_clones = 20
    n_bg = 40
    n_total = n_bg + n_clones + 1

    # Construct orthogonal background vectors, 20 identical clones along e_0, and 1 singleton along e_1
    mx.random.seed(123)
    bg = mx.random.normal((1, n_bg, d), dtype=mx.float32) * 0.05
    e0 = mx.zeros((1, 1, d), dtype=mx.float32)
    e0 = mx.concatenate([mx.ones((1, 1, 1), dtype=mx.float32), mx.zeros((1, 1, d - 1), dtype=mx.float32)], axis=-1)
    e1 = mx.concatenate(
        [mx.zeros((1, 1, 1), dtype=mx.float32), mx.ones((1, 1, 1), dtype=mx.float32), mx.zeros((1, 1, d - 2), dtype=mx.float32)],
        axis=-1,
    )
    # Zero out dims 0 and 1 in background so e0 and e1 are cleanly orthogonal
    mask_bg = mx.concatenate([mx.zeros((1, 1, 2), dtype=mx.float32), mx.ones((1, 1, d - 2), dtype=mx.float32)], axis=-1)
    bg = bg * mask_bg
    clones = mx.repeat(e0 * 4.0, n_clones, axis=1)
    singleton = e1 * 4.0

    # Place clones spread out or contiguous; leverage divides clones regardless of position
    X = mx.concatenate([bg[:, :20, :], clones, bg[:, 20:, :], singleton], axis=1)
    assert X.shape == (1, n_total, d)

    # Small ridge_alpha highlights exact 1/m subspace projection division
    lev = compute_rank2_schur_leverage_mlx(X, ridge_alpha=0.05)
    mx.eval(lev)
    clone_mean = float(lev[0, 20 : 20 + n_clones].mean().item())
    single_val = float(lev[0, -1].item())

    ratio = clone_mean / max(single_val, 1e-9)
    # Expected ~1/20 = 0.05 (bounded cleanly well under 0.12 even with Rank-2 detrending & ridge)
    assert single_val > 8.0 * clone_mean, f"Expected singleton >> clones, got single={single_val:.4f}, clone={clone_mean:.4f}"
    assert 0.02 <= ratio <= 0.12, f"Unexpected clonal ratio {ratio:.4f} (expected ~1/{n_clones}=0.05)"


def test_rolling_cache_mask_and_offset_contract():
    cache = MLXRollingKVCache(max_size=16)
    k1 = mx.zeros((1, 8, 12, 16), dtype=mx.bfloat16)
    v1 = mx.zeros((1, 8, 12, 16), dtype=mx.bfloat16)
    assert cache.make_mask(12) == "causal"
    cache.update_and_fetch(k1, v1)
    assert cache.offset == 12
    assert cache.size() == 12

    # Next chunk of N=8 on top of K_kept=12 -> boolean mask (8, 20)
    m = cache.make_mask(8)
    mx.eval(m)
    assert m.shape == (8, 20)
    assert m.dtype == mx.bool_
    assert bool(mx.all(m[:, :12]).item())
    assert bool(m[0, 12].item()) and not bool(m[0, 13].item())
    assert bool(mx.all(m[7, :]).item())

    k2 = mx.zeros((1, 8, 8, 16), dtype=mx.bfloat16)
    v2 = mx.zeros((1, 8, 8, 16), dtype=mx.bfloat16)
    cache.update_and_fetch(k2, v2)
    assert cache.offset == 20
    assert cache.size() == 20

    # Compact to 16 -> offset MUST stay 20!
    idx = select_topk_keep_indices(
        mx.repeat(mx.arange(12, dtype=mx.float32)[None, :], 8, axis=0),
        k_cur=20,
        budget=16,
        k_sink=4,
        keep_tail=4,
    )
    cache.compact(idx)
    mx.eval(cache.keys, cache.values, cache.kept_positions)
    assert cache.offset == 20
    assert cache.size() == 16
    assert cache.make_mask(1) is None
    assert cache.kept_positions.shape == (8, 16)


def test_exact_rope_logit_parity_below_max_kv_size(qwen3_model_and_tok):
    """Below ``max_kv_size``, ``MLX_GTKV`` logits must match standard ``mlx_lm`` ``KVCache`` to ``< 1e-3``."""
    model, tok = qwen3_model_and_tok
    text = (
        "def compute_grassmann_torque(v_mat, attn_weights, ridge_alpha=0.5):\n"
        "    # Verify exact multi-chunk RoPE parity on Apple Silicon MLX\n"
        "    return v_mat, attn_weights, ridge_alpha\n"
    ) * 18
    ids = tok.encode(text)[:320]
    cfg = MLXGTKVConfig(max_kv_size=1024, chunk_size=128)

    full_cache, full_logits, _ = prefill_prefix(model, ids, "Full_KVCache", config=cfg)
    gtkv_cache, gtkv_logits, _ = prefill_prefix(model, ids, "MLX_GTKV", config=cfg)
    assert full_logits is not None and gtkv_logits is not None
    mx.eval(full_logits, gtkv_logits)

    max_diff = float(mx.max(mx.abs(full_logits.astype(mx.float32) - gtkv_logits.astype(mx.float32))).item())
    assert max_diff < 1e-3, f"Prefill logit drift below max_kv_size: {max_diff:.6f}"
    assert full_cache[0].offset == gtkv_cache[0].offset == len(ids)

    # Also check continuation step parity (RoPE offset continuity across decode steps)
    q_ids = tok.encode("\n# Next token test:")[:16]
    full_c2, full_q_logits, _ = prefill_query_turn(model, full_cache, q_ids, "Full_KVCache", config=cfg, clone=False)
    gtkv_c2, gtkv_q_logits, _ = prefill_query_turn(model, gtkv_cache, q_ids, "MLX_GTKV", config=cfg, clone=False)
    mx.eval(full_q_logits, gtkv_q_logits)
    q_diff = float(mx.max(mx.abs(full_q_logits.astype(mx.float32) - gtkv_q_logits.astype(mx.float32))).item())
    assert q_diff < 1e-3, f"Continuation logit drift below max_kv_size: {q_diff:.6f}"
    assert full_c2[0].offset == gtkv_c2[0].offset == len(ids) + len(q_ids)

    # One L==1 decode step
    tok_id = mx.argmax(full_q_logits[:, -1, :], axis=-1).reshape(1, 1)
    l_full = model(tok_id, cache=full_c2)
    l_gtkv = model(tok_id, cache=gtkv_c2)
    mx.eval(l_full, l_gtkv)
    dec_diff = float(mx.max(mx.abs(l_full.astype(mx.float32) - l_gtkv.astype(mx.float32))).item())
    assert dec_diff < 1e-3, f"L==1 decode logit drift below max_kv_size: {dec_diff:.6f}"


def test_strict_byte_parity_after_five_plus_rolling_chunks(qwen3_model_and_tok):
    """After 6 rolling chunks, all 4 bounded policies must have exact byte parity ``L * max_kv_size``."""
    model, tok = qwen3_model_and_tok
    n_layers = len(model.layers)
    cfg = MLXGTKVConfig(max_kv_size=512, chunk_size=256)
    # 6 chunks * 256 = 1536 tokens -> triggers 4 rolling compactions!
    prompt = ("Apple Silicon unified memory enables Rank-2 Schur Grassmann-Torque KV compression. " * 140)
    ids = tok.encode(prompt)[:1536]
    assert len(ids) == 1536

    results = {}
    for policy in BOUNDED_POLICIES:
        cache, _, stats = prefill_prefix(model, ids, policy, config=cfg, seal_nonuniform=True)
        results[policy] = (total_cache_nbytes(cache), total_cache_tokens(cache), stats["final_offset"])
        assert stats["final_offset"] == 1536, f"{policy} offset mismatch: {stats['final_offset']}"
        assert total_cache_tokens(cache) == n_layers * cfg.max_kv_size, (
            f"{policy} kept slots mismatch: {total_cache_tokens(cache)} != {n_layers * cfg.max_kv_size}"
        )
        del cache
        clear_metal_memory()

    snap_bytes = results["Chunked_SnapKV"][0]
    for policy in BOUNDED_POLICIES:
        pol_bytes = results[policy][0]
        assert pol_bytes <= snap_bytes, f"{policy} bytes {pol_bytes} > SnapKV {snap_bytes}"
        assert pol_bytes == snap_bytes, f"{policy} bytes {pol_bytes} != exact parity {snap_bytes}"


def test_prior_sha256_manifests_unmodified():
    """Verify every tracked file listed in prior repository SHA-256 manifests remains intact."""
    root = Path(__file__).resolve().parents[1]
    manifests = sorted(root.glob("artifacts/**/*.sha256"))
    assert len(manifests) >= 10
    checked_present = 0
    mismatches: list[str] = []
    for m in manifests:
        for line in m.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected_hash, rel_path = line.split(None, 1)
            target = root / rel_path.strip()
            if not target.exists():
                # Gitignored large binary .npz/.pt artifacts not checked into worktree
                continue
            checked_present += 1
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual != expected_hash:
                mismatches.append(f"{rel_path}: {actual} != {expected_hash}")
    assert checked_present >= 100
    assert not mismatches, f"Modified locked manifest files: {mismatches}"
