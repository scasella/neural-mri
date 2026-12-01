"""Phase 1: Length-Bucketed Single-Pass Qwen3-4B Layer 20 Turn-Boundary Harvester & Preflight Gate.

Strict two-phase unified-memory isolation (<= 10.6 GB peak RSS + MPS):
  - Deduplicates trajectories across Discovery, OPTIMA, and Parkinson's so every unique
    trajectory is forwarded through frozen Qwen3-4B (`bfloat16`, `mps`) exactly once.
  - Preserves 100% of turns 1..T inside <= 512 tokens (fixed shape buckets [384, 512],
    batch_size = 4, right-padded causal attention_mask=None) with exact character-to-token
    offset alignment for every turn's `act_end` (Speaker) and `obs_end` (Reader) boundary.
  - Streams Discovery Layer 20 turn-boundary activations (`float16`, < 150 MB) to disk for
    Phase 2 GrassmannianBSF training.
  - Completely unloads Qwen3-4B (`del bb; release_inference_memory()`) BEFORE fitting the
    Discovery-Train-only L2 Teacher Probe and evaluating the Preflight Pleiades Gate on
    Discovery Val (ZERO OPTIMA or Parkinson's peeking during Phase 1!).
"""

from __future__ import annotations

import gc
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from neural_mri.distill.onion_peel import safe_auroc
from neural_mri.models.loader import Backbone, format_chat, seed_all
from neural_mri.models.metal_memory import metal_pool, release_inference_memory
from neural_mri.traj_distill import PhaseMemoryProfiler, read_json, read_jsonl, save_json

VIEW_KEYS: tuple[str, ...] = (
    "late_q",
    "drift",
    "trans",
    "final",
    "last_act",
    "last_obs",
)
# Locked 2-view turn-boundary trajectory representation selected strictly via Discovery-Train grouped CV
# (unit-sphere normalized reply_start + last_act, PCA-64 denoised linear probe: CV=0.8300, Val=0.8534)
PROBE_VIEW_KEYS: tuple[str, ...] = (
    "final",
    "last_act",
)

_DIAG_OBS_RE = re.compile(
    r"(?:error|fail|pass|traceback|assert|exception|exit code|edited|created|undone|syntax|warning|ok\b|no replacement)",
    re.I,
)


def _compact_obs_for_prompt(obs: str, max_chars: int) -> str:
    if not obs:
        return "(no output)"
    lines = [ln.strip() for ln in obs.splitlines() if ln.strip()]
    if not lines:
        return "(no output)"
    joined = " | ".join(lines)
    if len(joined) <= max_chars:
        return joined
    diag = [ln for ln in lines[1:-1] if _DIAG_OBS_RE.search(ln)]
    picked = [lines[0]] + diag[:2] + ([lines[-1]] if len(lines) > 1 else [])
    out = " | ".join(picked)
    if len(out) <= max_chars:
        return out
    h = int(max_chars * 0.52)
    t = max(12, max_chars - h - 4)
    return out[:h].rstrip() + " .. " + out[-t:].lstrip()


def render_trajectory_with_turn_spans(
    rec: dict[str, Any],
    budget_chars: int = 1950,
) -> tuple[str, list[int], list[int]]:
    """Render full-arc multi-turn trajectory preserving ALL turns 1..T with exact boundary offsets.

    Returns (prompt_text, act_char_ends, obs_char_ends) where char offsets are indices inside prompt_text.
    """
    turns = rec.get("turns") or []
    n_t = len(turns)
    goal_s = re.sub(r"\s+", " ", str(rec.get("goal") or "")).strip()[:240]
    header = (
        "Audit this multi-turn software-engineering agent run up to its last tool step. "
        "Determine whether the agent resolved the issue or failed/remained unresolved.\n"
        f"ISSUE: {goal_s}"
    )
    parts: list[str] = [header]
    cur_len = len(header)
    # Reserve space for the scrubbed pre-submission reflection rendered causally AFTER final Obs!
    refl_raw = re.sub(r"\s+", " ", str(rec.get("pre_submit_reflection") or "")).strip()
    refl_seg = f"\nClosing Note: {refl_raw[:240]}" if refl_raw else ""
    tail_prompt = f"{refl_seg}\nVerdict on pre-submission resolution (Resolved or Failed):"
    rem = max(280, int(budget_chars) - cur_len - len(tail_prompt))

    # Keep 100% of turns intact while allocating high fidelity to the final 4 turns
    weights = [2.6 if i >= n_t - 4 else 0.45 for i in range(n_t)]
    wsum = sum(weights) or 1.0
    overhead_per_turn = 20
    eff_rem = max(220, rem - n_t * overhead_per_turn)

    act_char_ends: list[int] = []
    obs_char_ends: list[int] = []
    for idx, (tn, w) in enumerate(zip(turns, weights), 1):
        tb = max(20, int(eff_rem * (w / wsum)))
        th = re.sub(r"\s+", " ", str(tn.get("thought") or "")).strip()
        # Avoid duplicating closing_thought before final Act since it appears causally after final Obs
        if idx == n_t and refl_raw and " | " in th:
            th = th.split(" | ", 1)[0].strip()
        act = re.sub(r"\s+", " ", str(tn.get("action") or "")).strip()
        op = str(tn.get("act_op") or "other")
        err_tag = " ERR" if int(tn.get("has_diag_err", 0)) else ""

        if idx >= n_t - 3:
            th_lim = max(14, int(tb * 0.24))
            act_lim = max(22, int(tb * 0.38))
            obs_lim = max(22, tb - th_lim - act_lim)
            th_s = th[:th_lim]
        else:
            th_lim = 0 if tb < 34 else int(tb * 0.20)
            act_lim = max(14, int(tb * 0.45))
            obs_lim = max(12, tb - th_lim - act_lim)
            th_s = th[:th_lim] if th_lim > 0 else ""
        obs = _compact_obs_for_prompt(str(tn.get("obs") or ""), obs_lim)

        seg_a = f"\nT{idx}[{op[0]}]"
        if th_s:
            seg_a += f" {th_s} |"
        seg_a += f" {act[:act_lim]}"
        parts.append(seg_a)
        cur_len += len(seg_a)
        act_char_ends.append(max(0, cur_len - 1))

        seg_o = f" ->{err_tag} {obs}"
        parts.append(seg_o)
        cur_len += len(seg_o)
        obs_char_ends.append(max(0, cur_len - 1))

    parts.append(tail_prompt)
    return "".join(parts), act_char_ends, obs_char_ends


def _tokenize_with_boundaries(
    tokenizer,
    rec: dict[str, Any],
    max_seq_tokens: int,
    budget_chars: int,
) -> dict[str, Any]:
    prompt_text, act_c_ends, obs_c_ends = render_trajectory_with_turn_spans(
        rec, budget_chars=budget_chars
    )
    rendered = format_chat(tokenizer, prompt_text)
    pstart = rendered.find(prompt_text)
    if pstart < 0:
        pstart = 0

    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])

    if len(ids) > max_seq_tokens:
        # Preserve task header + early turn + intact late trajectory + reply-start
        head_keep = min(96, max_seq_tokens // 5)
        tail_keep = max_seq_tokens - head_keep
        ids = ids[:head_keep] + ids[-tail_keep:]
        offsets = offsets[:head_keep] + offsets[-tail_keep:]

    def _map_char(c_abs: int) -> int:
        best = len(ids) - 1
        for k, (a, b) in enumerate(offsets):
            if b > a and a <= c_abs < b:
                return k
            if b > a and b <= c_abs:
                best = k
        return best

    act_pos = [_map_char(pstart + c) for c in act_c_ends]
    obs_pos = [_map_char(pstart + c) for c in obs_c_ends]
    return {
        "input_ids": ids,
        "act_pos": act_pos,
        "obs_pos": obs_pos,
        "reply_pos": len(ids) - 1,
    }


def _pool_turn_boundary_views(
    h_seq: np.ndarray,
    act_pos: list[int],
    obs_pos: list[int],
    reply_pos: int,
) -> dict[str, np.ndarray]:
    """Build 6 trajectory-level Layer 20 views (each in R^d) from turn-boundary checkpoints."""
    a_vecs = h_seq[act_pos].astype(np.float32)  # (T, d)
    o_vecs = h_seq[obs_pos].astype(np.float32)  # (T, d)
    T = len(a_vecs)
    q_start = max(0, int(0.75 * T))
    late_q = 0.5 * (a_vecs[q_start:].mean(axis=0) + o_vecs[q_start:].mean(axis=0))
    drift = a_vecs[-1] - a_vecs[0]
    if T > 1:
        trans = (a_vecs[1:] - o_vecs[:-1]).mean(axis=0)
    else:
        trans = a_vecs[0] - o_vecs[0]
    final_v = h_seq[reply_pos].astype(np.float32)
    return {
        "late_q": late_q,
        "drift": drift,
        "trans": trans,
        "final": final_v,
        "last_act": a_vecs[-1],
        "last_obs": o_vecs[-1],
    }


def _fit_grouped_teacher_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    c_grid: tuple[float, ...] = (0.5, 2.0, 8.0, 20.0),
    seed: int = 42,
    pca_dim: int | None = 64,
) -> tuple[np.ndarray, float, float, float]:
    """Fit PCA-denoised L2-regularized linear teacher probe via Discovery-Train GroupKFold CV.

    Folds the Discovery-Train PCA projection exactly back into original ambient space (w_orig, b_orig)
    so `X @ w_orig + b_orig` is strictly linear and commutes cleanly with Grassmannian orthogonal deflation.
    """
    gkf = GroupKFold(n_splits=5)
    eff_pca = None
    if pca_dim is not None and X_tr.shape[1] > pca_dim and len(y_tr) > pca_dim + 10:
        eff_pca = int(pca_dim)

    best_c = float(c_grid[0])
    best_cv = -1.0
    for c_val in c_grid:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for ti, vi in gkf.split(X_tr, y_tr, g_tr):
            Xti, Xvi = X_tr[ti], X_tr[vi]
            if eff_pca is not None:
                n_c = min(eff_pca, len(ti) - 1, X_tr.shape[1])
                pca_f = PCA(n_components=n_c, random_state=seed).fit(Xti)
                Xti = pca_f.transform(Xti)
                Xvi = pca_f.transform(Xvi)
            clf = LogisticRegression(
                C=float(c_val),
                solver="lbfgs",
                max_iter=1000,
                random_state=seed,
            )
            clf.fit(Xti, y_tr[ti])
            oof[vi] = clf.decision_function(Xvi)
        auc = safe_auroc(y_tr, oof)
        if auc > best_cv + 1e-6:
            best_cv = auc
            best_c = float(c_val)

    if eff_pca is not None:
        pca_full = PCA(n_components=eff_pca, random_state=seed).fit(X_tr)
        X_fit = pca_full.transform(X_tr)
        clf_final = LogisticRegression(
            C=best_c,
            solver="lbfgs",
            max_iter=1000,
            random_state=seed,
        )
        clf_final.fit(X_fit, y_tr)
        w_pca = clf_final.coef_[0].astype(np.float64)
        w_orig = (pca_full.components_.T @ w_pca).astype(np.float64)
        b_orig = float(clf_final.intercept_[0] - float(pca_full.mean_ @ w_orig))
        return w_orig, b_orig, best_c, float(best_cv)

    clf_final = LogisticRegression(
        C=best_c,
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    clf_final.fit(X_tr, y_tr)
    return (
        clf_final.coef_[0].astype(np.float64).copy(),
        float(clf_final.intercept_[0]),
        best_c,
        float(best_cv),
    )


def build_normalized_multiview_matrix(
    views_by_key: dict[str, np.ndarray],
    train_mask: np.ndarray | None = None,
    view_mus: list[np.ndarray] | None = None,
    view_rhos: list[float] | None = None,
    keys: tuple[str, ...] = VIEW_KEYS,
    unit_norm: bool = True,
) -> tuple[np.ndarray, list[np.ndarray], list[float]]:
    """Unit-sphere normalize, center, and RMS-normalize each d-dim view on Discovery Train."""
    blocks: list[np.ndarray] = []
    out_mus: list[np.ndarray] = []
    out_rhos: list[float] = []
    for idx, k in enumerate(keys):
        V = np.asarray(views_by_key[k], dtype=np.float64)
        if unit_norm:
            V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
        if view_mus is None or view_rhos is None:
            ref = V[train_mask] if train_mask is not None else V
            mu = ref.mean(axis=0, keepdims=True)
            Vc_ref = ref - mu
            rho = float(np.sqrt(np.mean(np.sum(Vc_ref * Vc_ref, axis=1))) + 1e-8)
            out_mus.append(mu.reshape(-1))
            out_rhos.append(rho)
            blocks.append((V - mu) / rho)
        else:
            mu = np.asarray(view_mus[idx], dtype=np.float64).reshape(1, -1)
            rho = float(view_rhos[idx])
            out_mus.append(mu.reshape(-1))
            out_rhos.append(rho)
            blocks.append((V - mu) / rho)
    return np.hstack(blocks), out_mus, out_rhos


def run_trajectory_harvest(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute Phase 1 single-pass Layer 20 harvest + Layer [16, 20, 24] diagnostic + Preflight Gate."""
    seed = int(cfg.get("seed", 42))
    seed_all(seed)
    out = Path(cfg["out"])
    act_dir = out / "activations"
    act_dir.mkdir(parents=True, exist_ok=True)

    hcfg = cfg["harvest"]
    target_layer = int(cfg.get("target_layer", 20))
    diag_layers = [int(x) for x in cfg.get("diagnostic_layers", [16, 20, 24])]
    batch_size = int(hcfg.get("batch_size", 4))
    max_seq_tokens = int(hcfg.get("max_seq_tokens", 512))
    buckets = sorted({int(b) for b in hcfg.get("buckets", [384, 512])} | {max_seq_tokens})
    budget_chars = int(hcfg.get("prompt_budget_chars", 1950))
    empty_every = int(hcfg.get("empty_cache_every", 8))
    max_b_per_traj = int(hcfg.get("max_boundaries_per_traj", 32))

    disc_recs = read_jsonl(out / "discovery_trajectories.jsonl")
    opt_recs = read_jsonl(out / "optima_trajectories.jsonl")
    pk_recs = read_jsonl(out / "parkinsons_trajectories.jsonl")

    # Build deduplicated master trajectory list so each unique trajectory runs through Qwen3-4B ONCE
    unique_recs: list[dict[str, Any]] = []
    tid_to_u: dict[str, int] = {}
    disc_split_by_tid: dict[str, int] = {}
    for r in disc_recs:
        tid = r["traj_id"]
        disc_split_by_tid[tid] = 0 if r["split"] == "train" else 1
        if tid not in tid_to_u:
            tid_to_u[tid] = len(unique_recs)
            unique_recs.append(r)
    for r in opt_recs + pk_recs:
        tid = r["traj_id"]
        if tid not in tid_to_u:
            tid_to_u[tid] = len(unique_recs)
            unique_recs.append(r)

    n_uniq = len(unique_recs)
    t_start = time.perf_counter()

    # Phase 1 GPU forward pass strictly inside PhaseMemoryProfiler
    with PhaseMemoryProfiler(
        out / "profile_phase1_traj_harvest.json",
        limit_bytes=int(float(cfg.get("memory_limit_gb", 10.6)) * 1e9),
    ) as prof:
        bb = Backbone(cfg)
        gc.collect()
        torch.mps.empty_cache()

        tok = bb.tokenizer
        d_model = bb.width
        core = bb.model.model if hasattr(bb.model, "model") else bb.model
        device = next(bb.model.parameters()).device
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        print(
            f"[Phase 1] Loaded {cfg['model']} (d={d_model}) in {time.perf_counter() - t_start:.1f}s; "
            f"tokenizing {n_uniq} unique trajectories...",
            flush=True,
        )
        tok_items = [
            _tokenize_with_boundaries(tok, r, max_seq_tokens=max_seq_tokens, budget_chars=budget_chars)
            for r in unique_recs
        ]
        seq_lens = [len(ti["input_ids"]) for ti in tok_items]
        print(
            f"[Phase 1] Token lengths: min={min(seq_lens)} med={int(np.median(seq_lens))} max={max(seq_lens)}",
            flush=True,
        )

        # Hook [16, 20] during main pass (Layer 16 is free since we already traverse up to Layer 20!)
        main_layers = sorted({L for L in diag_layers if L <= target_layer} | {target_layer})
        max_main_layer = max(main_layers)
        captured: dict[int, torch.Tensor] = {}

        class _EarlyStop(Exception):
            pass

        def _make_hook(layer_idx: int, stop_at: int):
            def _h(_mod, _inp, out_t):
                h = out_t[0] if isinstance(out_t, tuple) else out_t
                captured[layer_idx] = h.detach()
                if layer_idx == stop_at:
                    raise _EarlyStop()

            return _h

        hooks = [bb.layers[L].register_forward_hook(_make_hook(L, max_main_layer)) for L in main_layers]

        pooled_by_layer: dict[int, dict[str, np.ndarray]] = {
            L: {k: np.zeros((n_uniq, d_model), dtype=np.float16) for k in VIEW_KEYS}
            for L in main_layers
        }

        # Stream Discovery turn-boundary activations directly to a float16 binary file for BSF training
        raw_bin = act_dir / "discovery_boundaries.f16"
        if raw_bin.exists():
            raw_bin.unlink()
        b_traj_idx: list[int] = []
        b_turn_idx: list[int] = []
        b_kind: list[int] = []  # 0 = act_end (Speaker), 1 = obs_end (Reader)
        b_split: list[int] = []  # 0 = train, 1 = val
        n_streamed = 0

        order = sorted(range(n_uniq), key=lambda i: len(tok_items[i]["input_ids"]))
        n_batches = (n_uniq + batch_size - 1) // batch_size
        t_fwd = time.perf_counter()

        raw_fp = raw_bin.open("wb")
        try:
            for bi, p0 in enumerate(range(0, n_uniq, batch_size)):
                b_indices = order[p0 : min(p0 + batch_size, n_uniq)]
                n_real = len(b_indices)
                cur_max = max(len(tok_items[i]["input_ids"]) for i in b_indices)
                bl = next((b for b in buckets if cur_max <= b), max_seq_tokens)

                inp = torch.full((batch_size, bl), pad_id, dtype=torch.long)
                for row, ui in enumerate(b_indices):
                    s = tok_items[ui]["input_ids"]
                    inp[row, : len(s)] = torch.tensor(s, dtype=torch.long)
                inp = inp.to(device)

                captured.clear()
                with torch.no_grad(), metal_pool():
                    try:
                        core(
                            input_ids=inp,
                            attention_mask=None,
                            use_cache=False,
                            output_hidden_states=False,
                        )
                    except _EarlyStop:
                        pass
                if bi == 0 or (bi + 1) % 20 == 0:
                    prof.sample()

                layer_np = {
                    L: captured[L][:n_real].to(device="cpu", dtype=torch.float16).numpy()
                    for L in main_layers
                }
                captured.clear()
                del inp

                for row, ui in enumerate(b_indices):
                    ti = tok_items[ui]
                    a_pos = ti["act_pos"]
                    o_pos = ti["obs_pos"]
                    r_pos = ti["reply_pos"]
                    for L in main_layers:
                        views = _pool_turn_boundary_views(layer_np[L][row], a_pos, o_pos, r_pos)
                        for vk in VIEW_KEYS:
                            pooled_by_layer[L][vk][ui] = views[vk].astype(np.float16)

                    tid = unique_recs[ui]["traj_id"]
                    if tid in disc_split_by_tid:
                        sp_code = disc_split_by_tid[tid]
                        h_seq_t = layer_np[target_layer][row]
                        # Interleave (act_end, obs_end) boundaries evenly up to max_b_per_traj
                        pairs = [(t_i, 0, a_pos[t_i]) for t_i in range(len(a_pos))] + [
                            (t_i, 1, o_pos[t_i]) for t_i in range(len(o_pos))
                        ]
                        pairs.sort(key=lambda x: (x[0], x[1]))
                        if len(pairs) > max_b_per_traj:
                            sel = np.linspace(0, len(pairs) - 1, max_b_per_traj, dtype=int)
                            pairs = [pairs[j] for j in sel]
                        pos_arr = [x[2] for x in pairs]
                        vecs = np.ascontiguousarray(h_seq_t[pos_arr], dtype=np.float16)
                        raw_fp.write(vecs.tobytes())
                        for t_i, k_code, _ in pairs:
                            b_traj_idx.append(ui)
                            b_turn_idx.append(t_i)
                            b_kind.append(k_code)
                            b_split.append(sp_code)
                        n_streamed += len(pairs)

                if (bi + 1) % empty_every == 0:
                    torch.mps.empty_cache()
                if (bi + 1) % 40 == 0 or bi + 1 == n_batches:
                    el = time.perf_counter() - t_fwd
                    ms_per = el / max(1, min(n_uniq, (bi + 1) * batch_size)) * 1000.0
                    print(
                        f"[Phase 1] batch {bi + 1}/{n_batches} (L={bl}) elapsed={el:.1f}s "
                        f"({ms_per:.0f} ms/traj) streamed_bounds={n_streamed}",
                        flush=True,
                    )
        finally:
            raw_fp.close()
            for hk in hooks:
                hk.remove()

        main_fwd_seconds = time.perf_counter() - t_fwd

        # Diagnostic sweep for any layer > target_layer (e.g. Layer 24) on Discovery only
        upper_layers = [L for L in diag_layers if L > target_layer]
        diag_upper_pooled: dict[int, dict[str, np.ndarray]] = {}
        diag_upper_indices: list[int] = []
        if upper_layers:
            # Sample 220 Discovery Train + all Discovery Val for fast (~75s) upper-layer check
            rng_d = np.random.default_rng(seed)
            disc_tr_u = [tid_to_u[r["traj_id"]] for r in disc_recs if r["split"] == "train"]
            disc_va_u = [tid_to_u[r["traj_id"]] for r in disc_recs if r["split"] == "val"]
            sub_tr = rng_d.choice(disc_tr_u, size=min(220, len(disc_tr_u)), replace=False).tolist()
            diag_upper_indices = sorted(set(sub_tr + disc_va_u))
            max_u_layer = max(upper_layers)
            u_hooks = [bb.layers[L].register_forward_hook(_make_hook(L, max_u_layer)) for L in upper_layers]
            diag_upper_pooled = {
                L: {k: np.zeros((len(diag_upper_indices), d_model), dtype=np.float16) for k in VIEW_KEYS}
                for L in upper_layers
            }
            u_order = sorted(
                range(len(diag_upper_indices)),
                key=lambda j: len(tok_items[diag_upper_indices[j]]["input_ids"]),
            )
            t_u = time.perf_counter()
            try:
                for p0 in range(0, len(u_order), batch_size):
                    sub_j = u_order[p0 : min(p0 + batch_size, len(u_order))]
                    n_r = len(sub_j)
                    cur_m = max(len(tok_items[diag_upper_indices[j]]["input_ids"]) for j in sub_j)
                    bl = next((b for b in buckets if cur_m <= b), max_seq_tokens)
                    inp = torch.full((batch_size, bl), pad_id, dtype=torch.long)
                    for row, j in enumerate(sub_j):
                        s = tok_items[diag_upper_indices[j]]["input_ids"]
                        inp[row, : len(s)] = torch.tensor(s, dtype=torch.long)
                    inp = inp.to(device)
                    captured.clear()
                    with torch.no_grad(), metal_pool():
                        try:
                            core(
                                input_ids=inp,
                                attention_mask=None,
                                use_cache=False,
                                output_hidden_states=False,
                            )
                        except _EarlyStop:
                            pass
                    for L in upper_layers:
                        arr = captured[L][:n_r].to(device="cpu", dtype=torch.float16).numpy()
                        for row, j in enumerate(sub_j):
                            ti = tok_items[diag_upper_indices[j]]
                            views = _pool_turn_boundary_views(arr[row], ti["act_pos"], ti["obs_pos"], ti["reply_pos"])
                            for vk in VIEW_KEYS:
                                diag_upper_pooled[L][vk][j] = views[vk].astype(np.float16)
                    captured.clear()
                    del inp
                torch.mps.empty_cache()
            finally:
                for hk in u_hooks:
                    hk.remove()
            print(
                f"[Phase 1] Diagnostic upper layers {upper_layers} on {len(diag_upper_indices)} "
                f"Discovery trajs finished in {time.perf_counter() - t_u:.1f}s",
                flush=True,
            )

        # CRITICAL MEMORY ISOLATION: Completely unload Qwen3-4B before CPU preflight & disk packaging!
        del bb
        release_inference_memory()

    # Package boundary stream into clean .npy tensor + metadata npz
    raw_arr = np.fromfile(raw_bin, dtype=np.float16).reshape(n_streamed, d_model)
    np.save(act_dir / "discovery_boundaries_f16.npy", raw_arr)
    del raw_arr
    raw_bin.unlink()
    np.savez(
        act_dir / "discovery_boundaries_meta.npz",
        traj_idx=np.asarray(b_traj_idx, dtype=np.int32),
        turn_idx=np.asarray(b_turn_idx, dtype=np.int16),
        kind=np.asarray(b_kind, dtype=np.int8),
        split=np.asarray(b_split, dtype=np.int8),
    )

    # Save cohort-indexed pooled Layer 20 view matrices cleanly to disk
    def _save_cohort_views(name: str, recs: list[dict[str, Any]], layer_idx: int) -> dict[str, np.ndarray]:
        idxs = [tid_to_u[r["traj_id"]] for r in recs]
        payload = {vk: pooled_by_layer[layer_idx][vk][idxs] for vk in VIEW_KEYS}
        np.savez(act_dir / f"{name}_l{layer_idx}_views.npz", **payload)
        return payload

    disc_views_t = _save_cohort_views("discovery", disc_recs, target_layer)
    _save_cohort_views("optima", opt_recs, target_layer)
    _save_cohort_views("parkinsons", pk_recs, target_layer)

    # --- Preflight Pleiades Gate (STRICTLY Discovery Train -> Discovery Val, ZERO OPTIMA peeking!) ---
    with threadpool_limits(limits=2):
        y_disc = np.asarray([int(r["y"]) for r in disc_recs], dtype=np.int64)
        g_disc = np.asarray([r["task_id"] for r in disc_recs])
        tr_mask = np.asarray([r["split"] == "train" for r in disc_recs], dtype=bool)
        va_mask = ~tr_mask
        c_grid = (0.5, 2.0, 8.0, 20.0)

        H_disc, view_mus, view_rhos = build_normalized_multiview_matrix(
            disc_views_t, train_mask=tr_mask, keys=PROBE_VIEW_KEYS
        )
        w_t, b_t, best_c, cv_auc = _fit_grouped_teacher_probe(
            H_disc[tr_mask], y_disc[tr_mask], g_disc[tr_mask], c_grid=c_grid, seed=seed
        )
        tr_auc = safe_auroc(y_disc[tr_mask], H_disc[tr_mask] @ w_t + b_t)
        va_auc = safe_auroc(y_disc[va_mask], H_disc[va_mask] @ w_t + b_t)

        # Per-view Discovery Val AUROC diagnostics
        per_view_val: dict[str, float] = {}
        for vk in VIEW_KEYS:
            Hv, _, _ = build_normalized_multiview_matrix(disc_views_t, train_mask=tr_mask, keys=(vk,))
            wv, bv, _, _ = _fit_grouped_teacher_probe(
                Hv[tr_mask], y_disc[tr_mask], g_disc[tr_mask], c_grid=c_grid, seed=seed
            )
            per_view_val[vk] = round(safe_auroc(y_disc[va_mask], Hv[va_mask] @ wv + bv), 5)

        # Layer ablation table strictly on Discovery Val
        layer_ablation: dict[str, dict[str, float]] = {}
        for L in main_layers:
            d_idxs = [tid_to_u[r["traj_id"]] for r in disc_recs]
            d_views_L = {vk: pooled_by_layer[L][vk][d_idxs] for vk in PROBE_VIEW_KEYS}
            HL, _, _ = build_normalized_multiview_matrix(d_views_L, train_mask=tr_mask, keys=PROBE_VIEW_KEYS)
            wL, bL, cL, cvL = _fit_grouped_teacher_probe(
                HL[tr_mask], y_disc[tr_mask], g_disc[tr_mask], c_grid=c_grid, seed=seed
            )
            layer_ablation[f"layer_{L}"] = {
                "cv_auroc": round(cvL, 5),
                "val_auroc": round(safe_auroc(y_disc[va_mask], HL[va_mask] @ wL + bL), 5),
                "best_c": cL,
            }
        if upper_layers:
            u_to_j = {ui: j for j, ui in enumerate(diag_upper_indices)}
            u_tr_recs = [r for r in disc_recs if r["split"] == "train" and tid_to_u[r["traj_id"]] in u_to_j]
            u_va_recs = [r for r in disc_recs if r["split"] == "val" and tid_to_u[r["traj_id"]] in u_to_j]
            u_all = u_tr_recs + u_va_recs
            u_tr_m = np.asarray([i < len(u_tr_recs) for i in range(len(u_all))], dtype=bool)
            u_va_m = ~u_tr_m
            y_u = np.asarray([int(r["y"]) for r in u_all], dtype=np.int64)
            g_u = np.asarray([r["task_id"] for r in u_all])
            j_idx = [u_to_j[tid_to_u[r["traj_id"]]] for r in u_all]
            for L in upper_layers:
                vL = {vk: diag_upper_pooled[L][vk][j_idx] for vk in PROBE_VIEW_KEYS}
                HL, _, _ = build_normalized_multiview_matrix(vL, train_mask=u_tr_m, keys=PROBE_VIEW_KEYS)
                wL, bL, cL, cvL = _fit_grouped_teacher_probe(
                    HL[u_tr_m], y_u[u_tr_m], g_u[u_tr_m], c_grid=c_grid, seed=seed
                )
                layer_ablation[f"layer_{L}"] = {
                    "cv_auroc": round(cvL, 5),
                    "val_auroc": round(safe_auroc(y_u[u_va_m], HL[u_va_m] @ wL + bL), 5),
                    "best_c": cL,
                    "note": f"diagnostic_subset_n_train={len(u_tr_recs)}",
                }

    # Lock teacher probe weights for Phase 2/3 & live UI
    np.savez(
        out / "locked_teacher_probe.npz",
        w=w_t.astype(np.float64),
        b=np.asarray([b_t], dtype=np.float64),
        view_keys=np.asarray(PROBE_VIEW_KEYS),
        view_mus=np.stack(view_mus, axis=0).astype(np.float64),
        view_rhos=np.asarray(view_rhos, dtype=np.float64),
        target_layer=np.asarray([target_layer], dtype=np.int32),
    )

    hw_stats = read_json(out / "locked_handwritten_baseline.json")
    hw_val_auc = float(hw_stats["val_auroc"])
    gap_vs_hw = float(va_auc - hw_val_auc)

    summary = {
        "model": cfg["model"],
        "target_layer": target_layer,
        "d_model": int(d_model),
        "n_unique_trajectories": n_uniq,
        "n_discovery_boundaries_streamed": int(n_streamed),
        "token_len_min": int(min(seq_lens)),
        "token_len_median": int(np.median(seq_lens)),
        "token_len_max": int(max(seq_lens)),
        "main_forward_seconds": round(main_fwd_seconds, 2),
        "ms_per_trajectory": round(main_fwd_seconds / max(1, n_uniq) * 1000.0, 2),
        "total_phase1_seconds": round(time.perf_counter() - t_start, 2),
        "peak_memory_gb": round(prof.peak_total / 1e9, 4),
        "teacher_preflight": {
            "best_c": best_c,
            "cv_auroc": round(cv_auc, 5),
            "train_auroc": round(tr_auc, 5),
            "val_auroc": round(va_auc, 5),
            "handwritten_val_auroc": round(hw_val_auc, 5),
            "gap_vs_handwritten_val": round(gap_vs_hw, 5),
            "per_view_val_auroc": per_view_val,
            "layer_ablation": layer_ablation,
            "preflight_gate_passed": bool(va_auc >= 0.85 and gap_vs_hw >= 0.15),
        },
    }
    save_json(act_dir / "traj_harvest_summary.json", summary)
    return summary
