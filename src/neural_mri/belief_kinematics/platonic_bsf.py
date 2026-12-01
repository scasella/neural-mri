"""Phase 2A: Velocity Topic-Cancellation Audit, Dual Velocity GrassmannianBSF & Platonic Procrustes Filter.

All fitting (velocity standardization, BSF training, Procrustes Q_gh rotation, co-active quantiles)
runs strictly on UNLABELED Discovery-Train sentences (ZERO Delta labels used!).
Held-out Platonic alignment is verified on UNLABELED Discovery-Val sentences via Spearman activation
correlation + 10,000-permutation Orthogonal Procrustes subspace cosine test (p < 1e-4).
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from neural_mri.belief_kinematics import (
    PhaseMemoryProfiler,
    load_config,
    read_json,
    read_jsonl,
    save_json,
)
from neural_mri.models.loader import seed_all
from neural_mri.models.metal_memory import release_inference_memory
from neural_mri.telescope.featurizers import GrassmannianBSF


def compute_velocities_from_states(
    H0: np.ndarray,
    H_sents: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """Compute exact step-to-step velocity v_t = h_t - h_{t-1} in float32 for all packed sentences."""
    n_items = len(H0)
    V = np.empty(H_sents.shape, dtype=np.float32)
    H0_f = H0.astype(np.float32, copy=False)
    Hs_f = H_sents.astype(np.float32, copy=False)
    for tid in range(n_items):
        s0 = int(offsets[tid])
        s1 = int(offsets[tid + 1])
        if s1 <= s0:
            continue
        V[s0] = Hs_f[s0] - H0_f[tid]
        if s1 - s0 > 1:
            V[s0 + 1 : s1] = Hs_f[s0 + 1 : s1] - Hs_f[s0 : s1 - 1]
    return V


def get_split_trajectory_ids(cfg: dict[str, Any]) -> dict[str, list[int]]:
    """Map trajectory_index.json tids into Discovery Train, Discovery Val, OPTIMA, and Parkinson's."""
    out = Path(cfg["out"])
    idx_list = read_json(out / "trajectory_index.json")
    key_to_tid = {it["key"]: int(it["tid"]) for it in idx_list}

    disc = read_jsonl(out / "discovery_pairs.jsonl")
    train_tids: list[int] = []
    val_tids: list[int] = []
    train_domains: list[str] = []
    val_domains: list[str] = []
    for p in disc:
        cid = p["conversation_id"]
        t_w = key_to_tid[f"{cid}__{p['win']['reply_id']}"]
        t_l = key_to_tid[f"{cid}__{p['lose']['reply_id']}"]
        if p["split"] == "train":
            train_tids.extend([t_w, t_l])
            train_domains.extend([p["domain"], p["domain"]])
        else:
            val_tids.extend([t_w, t_l])
            val_domains.extend([p["domain"], p["domain"]])

    return {
        "key_to_tid": key_to_tid,
        "train_tids": train_tids,
        "val_tids": val_tids,
        "train_domains": train_domains,
        "val_domains": val_domains,
    }


def _collect_sentence_indices(tids: list[int], offsets: np.ndarray) -> np.ndarray:
    chunks = [np.arange(int(offsets[t]), int(offsets[t + 1]), dtype=np.int64) for t in tids]
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)


def audit_velocity_topic_cancellation(
    H0: np.ndarray,
    H_sents: np.ndarray,
    V_sents: np.ndarray,
    offsets: np.ndarray,
    train_tids: list[int],
    val_tids: list[int],
    train_domains: list[str],
    val_domains: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Verify quantitatively that macro-domain F1 on mean velocity v_bar drops to <= 0.55x static h_bar."""
    dom_list = sorted(set(train_domains))
    dom_to_id = {d: i for i, d in enumerate(dom_list)}
    y_tr = np.array([dom_to_id[d] for d in train_domains], dtype=np.int64)
    y_va = np.array([dom_to_id[d] for d in val_domains], dtype=np.int64)

    def _agg(tids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d = H_sents.shape[1]
        h_bar = np.zeros((len(tids), d), dtype=np.float32)
        v_bar = np.zeros((len(tids), d), dtype=np.float32)
        v_bar_all = np.zeros((len(tids), d), dtype=np.float32)
        h0_arr = np.zeros((len(tids), d), dtype=np.float32)
        for i, tid in enumerate(tids):
            s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
            h_bar[i] = H_sents[s0:s1].astype(np.float32).mean(axis=0)
            v_bar_all[i] = V_sents[s0:s1].mean(axis=0)
            # Pure reply-internal sentence-to-sentence velocity v_t = h_t - h_{t-1} (t>=2) cancels
            # both static OP topic AND the OP-to-reply header transition jump!
            v_bar[i] = V_sents[s0 + 1 : s1].mean(axis=0) if (s1 - s0) > 1 else V_sents[s0:s1].mean(axis=0)
            h0_arr[i] = H0[tid].astype(np.float32)
        return h_bar, v_bar, v_bar_all, h0_arr

    H_tr, V_tr, Vall_tr, H0_tr = _agg(train_tids)
    H_va, V_va, Vall_va, H0_va = _agg(val_tids)

    def _eval_dom_f1(X_tr: np.ndarray, X_va: np.ndarray) -> tuple[float, float]:
        # Center and RMS-normalize on Discovery-Train (preserves isotropic geometry without blowing up 0-var dims)
        mu = X_tr.mean(axis=0, keepdims=True)
        rho = float(np.sqrt(np.mean(np.sum((X_tr - mu) ** 2, axis=1))) + 1e-8)
        Z_tr = (X_tr - mu) / rho
        Z_va = (X_va - mu) / rho
        clf = LogisticRegression(C=2.0, max_iter=1000, random_state=seed)
        clf.fit(Z_tr, y_tr)
        pred = clf.predict(Z_va)
        return float(f1_score(y_va, pred, average="macro")), float((pred == y_va).mean())

    f1_h, acc_h = _eval_dom_f1(H_tr, H_va)
    f1_v, acc_v = _eval_dom_f1(V_tr, V_va)
    f1_vall, acc_vall = _eval_dom_f1(Vall_tr, Vall_va)
    f1_h0, acc_h0 = _eval_dom_f1(H0_tr, H0_va)
    ratio = f1_v / max(f1_h, 1e-8)

    return {
        "static_h_bar_macro_f1": round(f1_h, 4),
        "static_h_bar_acc": round(acc_h, 4),
        "static_h0_macro_f1": round(f1_h0, 4),
        "static_h0_acc": round(acc_h0, 4),
        "velocity_v_bar_macro_f1": round(f1_v, 4),
        "velocity_v_bar_acc": round(acc_v, 4),
        "velocity_v_bar_incl_v1_macro_f1": round(f1_vall, 4),
        "v_over_h_f1_ratio": round(ratio, 4),
        "passes_cancellation_gate": bool(ratio <= 0.55),
    }


def train_velocity_bsf(
    V_train_raw: np.ndarray,
    V_val_raw: np.ndarray,
    bsf_cfg: dict[str, Any],
    seed: int = 42,
    label: str = "qwen",
) -> tuple[GrassmannianBSF, dict[str, Any]]:
    """Standardize velocities on Discovery-Train and train an orthonormal Gx4 GrassmannianBSF."""
    seed_all(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    v_mean = V_train_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    V_tr_c = V_train_raw - v_mean
    v_scale = float(np.sqrt(np.mean(np.sum(V_tr_c * V_tr_c, axis=1, dtype=np.float64))))
    v_scale = max(v_scale, 1e-6)

    X_tr = (V_tr_c / v_scale).astype(np.float32)
    X_va = ((V_val_raw - v_mean) / v_scale).astype(np.float32)

    n_blocks = int(bsf_cfg["n_blocks"])
    block_dim = int(bsf_cfg["block_dim"])
    k_blocks = int(bsf_cfg["k_blocks"])
    epochs = int(bsf_cfg["epochs"])
    batch_size = int(bsf_cfg["batch_size"])
    lr = float(bsf_cfg["lr"])
    auxk_weight = float(bsf_cfg.get("auxk_weight", 0.0625))
    dead_window = int(bsf_cfg.get("dead_window", 1024))
    d_model = int(X_tr.shape[1])

    # Ensure sufficient optimizer steps even when dataset is ~13k sentences and batch_size is large
    steps_per_epoch = max(1, len(X_tr) // batch_size)
    eff_batch = batch_size
    if steps_per_epoch < 12:
        eff_batch = max(256, min(batch_size, len(X_tr) // 16))
        eff_batch = int(2 ** round(math.log2(eff_batch)))
    dead_win = min(dead_window, max(eff_batch * 2, len(X_tr) // 4))

    model = GrassmannianBSF(
        d_model=d_model,
        n_blocks=n_blocks,
        block_size=block_dim,
        k_blocks=k_blocks,
        k_aux=16,
        aux_alpha=auxk_weight,
        dead_window=dead_win,
    ).to(device)

    gen = torch.Generator().manual_seed(seed)
    x_tr_t = torch.from_numpy(X_tr).to(device)
    x_va_t = torch.from_numpy(X_va).to(device)
    model.init_from_data(x_tr_t, generator=gen)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    t0 = time.monotonic()
    n_tr = len(x_tr_t)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s0 in range(0, n_tr, eff_batch):
            idx = perm[s0 : s0 + eff_batch]
            if len(idx) < 32:
                continue
            opt.zero_grad(set_to_none=True)
            res = model(x_tr_t[idx], update_dead=True)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            model.retract_()
        sched.step()

    # Exact final QR retraction for numerical orthogonality < 1e-6
    with torch.no_grad():
        from neural_mri.telescope.featurizers import retract_grassmannian_qr

        model.D.data.copy_(retract_grassmannian_qr(model.D.data.cpu()).to(device))

    model.eval()
    with torch.no_grad():
        # Evaluate held-out Val FVE & live block counts across Train+Val
        def _eval_split(xt: torch.Tensor) -> tuple[float, np.ndarray]:
            sse = 0.0
            fired = np.zeros(n_blocks, dtype=np.int64)
            for s0 in range(0, len(xt), 1024):
                xb = xt[s0 : s0 + 1024]
                z, _, _, top_idx = model.encode(xb)
                x_hat = model.decode(z)
                sse += float((xb - x_hat).pow(2).sum().item())
                t_np = top_idx.cpu().numpy().ravel()
                np.add.at(fired, t_np, 1)
            mu = xt.mean(dim=0, keepdim=True)
            sst = float((xt - mu).pow(2).sum().item())
            fve = 1.0 - sse / max(sst, 1e-12)
            return fve, fired

        tr_fve, tr_fired = _eval_split(x_tr_t)
        va_fve, va_fired = _eval_split(x_va_t)
        D_cpu = model.D.detach().cpu().float()
        gram = torch.bmm(D_cpu.transpose(1, 2), D_cpu)
        eye = torch.eye(block_dim).unsqueeze(0)
        orth_err = float((gram - eye).abs().max().item())

    live_blocks = int((tr_fired > 0).sum())
    live_frac = live_blocks / n_blocks
    elapsed = time.monotonic() - t0
    print(
        f"[bsf:{label}] epochs={epochs} batch={eff_batch} train_fve={tr_fve:.4f} "
        f"val_fve={va_fve:.4f} live={live_blocks}/{n_blocks} ({live_frac:.1%}) "
        f"orth_err={orth_err:.2e} ({elapsed:.1f}s)"
    )

    stats = {
        "model_key": label,
        "d_model": d_model,
        "n_blocks": n_blocks,
        "block_dim": block_dim,
        "k_blocks": k_blocks,
        "epochs": epochs,
        "effective_batch_size": eff_batch,
        "train_fve": round(tr_fve, 4),
        "val_fve": round(va_fve, 4),
        "live_blocks": live_blocks,
        "live_frac": round(live_frac, 4),
        "val_live_blocks": int((va_fired > 0).sum()),
        "block_orth_error": float(orth_err),
        "train_seconds": round(elapsed, 2),
        "v_scale": float(v_scale),
        "v_mean": v_mean,
    }
    return model.cpu(), stats


def _compute_dense_block_projections(
    X: np.ndarray,
    D: np.ndarray,
    b_dec: np.ndarray,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact orthonormal projections Z[n, G, 4] = D_g^T (x_n - b_dec) and norms R[n, G]."""
    N, d = X.shape
    G, _, b = D.shape
    D_mat = D.transpose(0, 2, 1).reshape(G * b, d).T  # (d, G*b)
    Z = np.empty((N, G, b), dtype=np.float32)
    R = np.empty((N, G), dtype=np.float32)
    for s0 in range(0, N, batch_size):
        s1 = min(N, s0 + batch_size)
        xc = X[s0:s1] - b_dec[None, :]
        proj = (xc @ D_mat).reshape(s1 - s0, G, b)
        Z[s0:s1] = proj
        R[s0:s1] = np.sqrt(np.sum(proj * proj, axis=-1) + 1e-12)
    return Z, R


def _spearman_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Fast exact Spearman correlation matrix between columns of A (N, Ga) and B (N, Gb)."""
    Ra = np.apply_along_axis(rankdata, 0, A).astype(np.float64)
    Rb = np.apply_along_axis(rankdata, 0, B).astype(np.float64)
    Ra -= Ra.mean(axis=0, keepdims=True)
    Rb -= Rb.mean(axis=0, keepdims=True)
    Ra /= np.clip(np.linalg.norm(Ra, axis=0, keepdims=True), 1e-12, None)
    Rb /= np.clip(np.linalg.norm(Rb, axis=0, keepdims=True), 1e-12, None)
    return (Ra.T @ Rb).astype(np.float64)


def run_platonic_procrustes_filter(
    X_tr_A: np.ndarray,
    X_va_A: np.ndarray,
    D_A: np.ndarray,
    b_dec_A: np.ndarray,
    X_tr_B: np.ndarray,
    X_va_B: np.ndarray,
    D_B: np.ndarray,
    b_dec_B: np.ndarray,
    plat_cfg: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Unsupervised cross-model Platonic velocity block discovery via O(4) Procrustes + permutation null."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)

    Z_tr_A, R_tr_A = _compute_dense_block_projections(X_tr_A, D_A, b_dec_A)
    Z_va_A, R_va_A = _compute_dense_block_projections(X_va_A, D_A, b_dec_A)
    Z_tr_B, R_tr_B = _compute_dense_block_projections(X_tr_B, D_B, b_dec_B)
    Z_va_B, R_va_B = _compute_dense_block_projections(X_va_B, D_B, b_dec_B)

    G_A = D_A.shape[0]
    G_B = D_B.shape[0]
    top_k = int(plat_cfg.get("top_k_candidates_per_a", 12))
    min_co_tr = int(plat_cfg.get("min_coactive_train", 25))
    min_co_va = int(plat_cfg.get("min_coactive_val", 12))
    min_val_rho = float(plat_cfg.get("min_val_act_corr", 0.20))
    max_val_p = float(plat_cfg.get("max_val_p", 1e-4))
    n_perm = max(10000, int(plat_cfg.get("n_permutations", 1000)))

    # 1. Unlabeled Discovery-Train Spearman correlation matrix across all 384 x 384 block norms
    rho_tr = _spearman_matrix(R_tr_A, R_tr_B)
    rho_va = _spearman_matrix(R_va_A, R_va_B)

    # Co-active thresholds fixed strictly on Discovery-Train (top 15% activation norm per block)
    q_tr_A = np.quantile(R_tr_A, 0.85, axis=0)
    q_tr_B = np.quantile(R_tr_B, 0.85, axis=0)
    act_tr_A = R_tr_A >= q_tr_A[None, :]
    act_tr_B = R_tr_B >= q_tr_B[None, :]
    act_va_A = R_va_A >= q_tr_A[None, :]
    act_va_B = R_va_B >= q_tr_B[None, :]

    # Screen top candidate pairs (g, h) strictly by Discovery-Train activation correlation
    candidates: list[tuple[int, int, float]] = []
    for g in range(G_A):
        top_h = np.argsort(-rho_tr[g])[:top_k]
        for h in top_h:
            if rho_tr[g, h] >= 0.15:
                candidates.append((int(g), int(h), float(rho_tr[g, h])))

    # Evaluate O(4) Orthogonal Procrustes fit on Train -> held-out Val subspace cosine + exact permutation p
    n_va_tot = len(R_va_A)
    verified_pairs: list[dict[str, Any]] = []
    best_per_a: dict[int, float] = {g: float(rho_va[g].max()) for g in range(G_A)}

    for g, h, r_tr in candidates:
        co_tr = act_tr_A[:, g] & act_tr_B[:, h]
        n_co_tr = int(co_tr.sum())
        if n_co_tr < min_co_tr:
            continue
        co_va = act_va_A[:, g] & act_va_B[:, h]
        n_co_va = int(co_va.sum())
        if n_co_va < min_co_va:
            continue

        # Held-out activation correlation p-value (exact t-test on Spearman rank correlation)
        r_va = float(rho_va[g, h])
        if r_va < min_val_rho:
            continue
        t_stat = r_va * math.sqrt((n_va_tot - 2) / max(1e-12, 1.0 - r_va * r_va))
        p_act_va = float(2.0 * norm.sf(abs(t_stat)))
        if p_act_va >= max_val_p:
            continue

        # Fit O(4) Orthogonal Procrustes strictly on Discovery-Train co-active 4D projections
        za_tr = Z_tr_A[co_tr, g].astype(np.float64)
        zb_tr = Z_tr_B[co_tr, h].astype(np.float64)
        mu_a = za_tr.mean(axis=0, keepdims=True)
        mu_b = zb_tr.mean(axis=0, keepdims=True)
        za_tr_c = za_tr - mu_a
        zb_tr_c = zb_tr - mu_b
        za_tr_u = za_tr_c / np.clip(np.linalg.norm(za_tr_c, axis=1, keepdims=True), 1e-8, None)
        zb_tr_u = zb_tr_c / np.clip(np.linalg.norm(zb_tr_c, axis=1, keepdims=True), 1e-8, None)
        Q, _ = orthogonal_procrustes(za_tr_u, zb_tr_u)  # (4, 4), Q^T Q = I

        # Held-out Val Procrustes-aligned subspace cosine similarity (centered by Train mean!)
        za_va = Z_va_A[co_va, g].astype(np.float64) - mu_a
        zb_va = Z_va_B[co_va, h].astype(np.float64) - mu_b
        za_va_u = za_va / np.clip(np.linalg.norm(za_va, axis=1, keepdims=True), 1e-8, None)
        zb_va_u = zb_va / np.clip(np.linalg.norm(zb_va, axis=1, keepdims=True), 1e-8, None)
        za_rot = za_va_u @ Q  # (m, 4)

        obs_cos = float(np.mean(np.sum(za_rot * zb_va_u, axis=1)))
        if obs_cos <= 0.05:
            continue

        # Fast exact 10,000-permutation null via Gram matrix trace sampling!
        # Let M = za_rot @ zb_va_u.T (m x m); mean_i M[i, perm[i]] is exact permuted cosine!
        M = za_rot @ zb_va_u.T  # (m, m)
        m = len(za_rot)
        # Generate n_perm random permutations efficiently in chunks
        exceed = 0
        null_vals = np.empty(n_perm, dtype=np.float64)
        row_idx = np.arange(m)
        for p_i in range(n_perm):
            perm_j = rng.permutation(m)
            val = float(M[row_idx, perm_j].mean())
            null_vals[p_i] = val
            if val >= obs_cos:
                exceed += 1
        p_sub_va = (exceed + 1.0) / (n_perm + 1.0)
        null_mean = float(null_vals.mean())
        null_std = float(null_vals.std() + 1e-12)
        z_sub = (obs_cos - null_mean) / null_std

        if p_sub_va < max_val_p:
            # Train-side subspace cosine for reference
            tr_cos = float(np.mean(np.sum((za_tr_u @ Q) * zb_tr_u, axis=1)))
            verified_pairs.append(
                {
                    "block_a": g,
                    "block_b": h,
                    "rho_act_train": round(r_tr, 4),
                    "rho_act_val": round(r_va, 4),
                    "p_act_val": float(p_act_va),
                    "subspace_cos_train": round(tr_cos, 4),
                    "subspace_cos_val": round(obs_cos, 4),
                    "subspace_null_mean": round(null_mean, 4),
                    "subspace_z_val": round(z_sub, 2),
                    "p_sub_val": float(p_sub_va),
                    "n_coactive_train": n_co_tr,
                    "n_coactive_val": n_co_va,
                    "Q_procrustes": Q.tolist(),
                    "mu_a_train": mu_a[0].tolist(),
                    "mu_b_train": mu_b[0].tolist(),
                    "combined_score": round(r_va * obs_cos, 4),
                }
            )

    # Greedy 1-to-1 matching by Discovery-Train correlation * Train Procrustes cosine (zero Val peeking in ranking!)
    verified_pairs.sort(
        key=lambda d: -(d["rho_act_train"] * max(0.0, d["subspace_cos_train"]))
    )
    used_a: set[int] = set()
    used_b: set[int] = set()
    platonic_1to1: list[dict[str, Any]] = []
    for rec in verified_pairs:
        if rec["block_a"] in used_a or rec["block_b"] in used_b:
            continue
        used_a.add(rec["block_a"])
        used_b.add(rec["block_b"])
        platonic_1to1.append(rec)

    # Identify Non-Platonic Qwen3 blocks (bottom cross-model alignment on Discovery-Train) for Gate 6 ablation
    max_rho_tr_per_a = rho_tr.max(axis=1)
    non_platonic_blocks_a = [
        int(g)
        for g in np.argsort(max_rho_tr_per_a)
        if int(g) not in used_a
    ]

    elapsed = time.monotonic() - t0
    print(
        f"[platonic] Verified {len(platonic_1to1)} 1-to-1 Platonic velocity blocks "
        f"({len(verified_pairs)} total candidate pairs passing p < {max_val_p}) in {elapsed:.1f}s"
    )
    if platonic_1to1:
        top3 = platonic_1to1[:5]
        for r in top3:
            print(
                f"  (A={r['block_a']:3d}, B={r['block_b']:3d}) "
                f"rho_va={r['rho_act_val']:.3f} cos_va={r['subspace_cos_val']:.3f} "
                f"z={r['subspace_z_val']:.1f} p_sub={r['p_sub_val']:.1e} n_co={r['n_coactive_val']}"
            )

    return {
        "n_candidates_screened": len(candidates),
        "n_pairs_passing_all": len(verified_pairs),
        "n_platonic_1to1": len(platonic_1to1),
        "n_permutations": n_perm,
        "min_val_act_corr": min_val_rho,
        "max_val_p": max_val_p,
        "mean_rho_act_val": round(
            float(np.mean([r["rho_act_val"] for r in platonic_1to1])) if platonic_1to1 else 0.0,
            4,
        ),
        "mean_subspace_cos_val": round(
            float(np.mean([r["subspace_cos_val"] for r in platonic_1to1])) if platonic_1to1 else 0.0,
            4,
        ),
        "platonic_pairs": platonic_1to1,
        "non_platonic_blocks_a": non_platonic_blocks_a,
        "elapsed_seconds": round(elapsed, 2),
    }


def run_phase2_platonic_bsf(cfg: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Execute velocity topic-cancellation audit, dual BSF training, and Platonic Procrustes filtering."""
    out = Path(cfg["out"])
    summary_path = out / "platonic_bsf_summary.json"
    if not force and summary_path.is_file() and (out / "bsf_qwen.pt").is_file() and (out / "bsf_granite.pt").is_file():
        return read_json(summary_path)

    seed = int(cfg.get("seed", 42))
    limit_bytes = int(float(cfg.get("memory_limit_gb", 10.2)) * 1e9)
    splits = get_split_trajectory_ids(cfg)
    train_tids = splits["train_tids"]
    val_tids = splits["val_tids"]

    mem_path = out / "memory_phase2_bsf.json"
    with PhaseMemoryProfiler(mem_path, limit_bytes=limit_bytes):
        # Load Qwen3-4B & Granite-3.1-2B harvested sentence states
        data_a = np.load(out / "activations_qwen" / "trajectory_states.npz")
        data_b = np.load(out / "activations_granite" / "trajectory_states.npz")
        offsets_a = data_a["offsets"]
        offsets_b = data_b["offsets"]
        assert np.array_equal(offsets_a, offsets_b), "Sentence offset mismatch between Qwen3 and Granite!"

        V_a = compute_velocities_from_states(data_a["H0"], data_a["H_sents"], offsets_a)
        V_b = compute_velocities_from_states(data_b["H0"], data_b["H_sents"], offsets_b)

        # 1. Verify velocity topic cancellation on BOTH model families
        print("[phase2] Auditing velocity topic cancellation on Qwen3-4B and Granite-3.1-2B ...")
        tc_a = audit_velocity_topic_cancellation(
            data_a["H0"], data_a["H_sents"], V_a, offsets_a,
            train_tids, val_tids, splits["train_domains"], splits["val_domains"], seed=seed,
        )
        tc_b = audit_velocity_topic_cancellation(
            data_b["H0"], data_b["H_sents"], V_b, offsets_b,
            train_tids, val_tids, splits["train_domains"], splits["val_domains"], seed=seed,
        )
        print(
            f"[phase2] Topic Cancellation — Qwen3: h_bar F1={tc_a['static_h_bar_macro_f1']:.3f} -> "
            f"v_bar F1={tc_a['velocity_v_bar_macro_f1']:.3f} (ratio={tc_a['v_over_h_f1_ratio']:.3f}x)"
        )
        print(
            f"[phase2] Topic Cancellation — Granite: h_bar F1={tc_b['static_h_bar_macro_f1']:.3f} -> "
            f"v_bar F1={tc_b['velocity_v_bar_macro_f1']:.3f} (ratio={tc_b['v_over_h_f1_ratio']:.3f}x)"
        )

        tr_sent_idx = _collect_sentence_indices(train_tids, offsets_a)
        va_sent_idx = _collect_sentence_indices(val_tids, offsets_a)

        # 2. Train Dual Velocity GrassmannianBSFs independently on Discovery-Train
        bsf_a, stats_a = train_velocity_bsf(
            V_a[tr_sent_idx], V_a[va_sent_idx], cfg["bsf"], seed=seed, label="qwen"
        )
        bsf_b, stats_b = train_velocity_bsf(
            V_b[tr_sent_idx], V_b[va_sent_idx], cfg["bsf"], seed=seed + 1, label="granite"
        )

        # Save BSF checkpoints cleanly
        for mkey, bsf, st in [("qwen", bsf_a, stats_a), ("granite", bsf_b, stats_b)]:
            torch.save(
                {
                    "state_dict": bsf.state_dict(),
                    "d_model": st["d_model"],
                    "n_blocks": st["n_blocks"],
                    "block_dim": st["block_dim"],
                    "k_blocks": st["k_blocks"],
                    "v_mean": st["v_mean"],
                    "v_scale": st["v_scale"],
                },
                out / f"bsf_{mkey}.pt",
            )

        # Standardized Discovery-Train & Discovery-Val velocity arrays for Platonic filtering
        X_tr_A = ((V_a[tr_sent_idx] - stats_a["v_mean"]) / stats_a["v_scale"]).astype(np.float32)
        X_va_A = ((V_a[va_sent_idx] - stats_a["v_mean"]) / stats_a["v_scale"]).astype(np.float32)
        X_tr_B = ((V_b[tr_sent_idx] - stats_b["v_mean"]) / stats_b["v_scale"]).astype(np.float32)
        X_va_B = ((V_b[va_sent_idx] - stats_b["v_mean"]) / stats_b["v_scale"]).astype(np.float32)

        D_A = bsf_a.D.detach().numpy().astype(np.float32)
        b_dec_A = bsf_a.b_dec.detach().numpy().astype(np.float32)
        D_B = bsf_b.D.detach().numpy().astype(np.float32)
        b_dec_B = bsf_b.b_dec.detach().numpy().astype(np.float32)

        # 3. Run Out-of-Sample Unsupervised Platonic Procrustes Filter
        platonic = run_platonic_procrustes_filter(
            X_tr_A, X_va_A, D_A, b_dec_A,
            X_tr_B, X_va_B, D_B, b_dec_B,
            cfg["platonic"],
            seed=seed,
        )

        del data_a, data_b, V_a, V_b, X_tr_A, X_va_A, X_tr_B, X_va_B
        gc.collect()
        release_inference_memory()

    mem_rep = read_json(mem_path)
    stats_a_clean = {k: v for k, v in stats_a.items() if k != "v_mean"}
    stats_b_clean = {k: v for k, v in stats_b.items() if k != "v_mean"}
    summary = {
        "topic_cancellation": {"qwen": tc_a, "granite": tc_b},
        "bsf_qwen": stats_a_clean,
        "bsf_granite": stats_b_clean,
        "platonic": platonic,
        "peak_gb": mem_rep["peak_gb"],
        "within_memory_limit": mem_rep["within_limit"],
    }
    save_json(summary_path, summary)
    return summary


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_phase2_platonic_bsf(cfg, force=args.force)


if __name__ == "__main__":
    _main()
