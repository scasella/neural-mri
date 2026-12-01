"""Controlled held-out benchmarks: FVE, Compact Capture vs. Shattering/Dilution, and Speaker-vs-Listener Asymmetry.

Reads `corpus_audit.json` strictly post-hoc (never used during featurizer training or mining).
Block/atom selections for Stream A evaluation are locked on train prompts and scored strictly on held-out val prompts.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

from neural_mri.telescope import read_json, save_json
from neural_mri.telescope.corpus import (
    AFFECT_OCTANTS,
    BIOLOGY_CLADE_DIST,
    BIOLOGY_CLADES,
    DIURNAL_SECTORS,
    ELEMENT_GROUP_DIST,
    ELEMENT_GROUPS,
    SEASONAL_SECTORS,
    circular_distance_matrix,
)
from neural_mri.telescope.featurizers import (
    GrassmannianBSF,
    ScalarTopKSAE,
    load_trained_featurizers,
)


def _stable_rank_np(Z: np.ndarray) -> float:
    """Internal stable rank (sum lambda)^2 / sum(lambda^2) of centered Z in R^(N x b)."""
    if len(Z) < 3:
        return 1.0
    Zc = Z.astype(np.float64) - Z.astype(np.float64).mean(axis=0, keepdims=True)
    cov = (Zc.T @ Zc) / max(len(Zc) - 1, 1)
    eig = np.linalg.eigvalsh(cov)
    eig = np.clip(eig, 0.0, None)
    s1 = float(eig.sum())
    s2 = float((eig * eig).sum())
    if s2 <= 1e-18:
        return 1.0
    return float((s1 * s1) / s2)


def _subspace_r2(delta_X: np.ndarray, basis: np.ndarray) -> float:
    """Fraction of Frobenius variance in delta_X (C, d) captured by column-span of basis (d, k)."""
    total = float(np.sum(delta_X * delta_X))
    if total <= 1e-12:
        return 0.0
    Q, _ = np.linalg.qr(basis.astype(np.float64))
    proj = (delta_X.astype(np.float64) @ Q) @ Q.T
    return float(np.sum(proj * proj) / total)


def _rsa_spearman(centroids: np.ndarray, gt_dist_mat: np.ndarray) -> tuple[float, float]:
    """Spearman correlation between upper-triangle Euclidean distances of centroids and ground truth."""
    C = centroids.shape[0]
    if C < 3:
        return 0.0, 1.0
    tri = np.triu_indices(C, k=1)
    d_pred = pdist(centroids.astype(np.float64), metric="euclidean")
    d_gt = gt_dist_mat[tri]
    if np.std(d_pred) < 1e-12 or np.std(d_gt) < 1e-12:
        return 0.0, 1.0
    rho, pval = spearmanr(d_pred, d_gt)
    if np.isnan(rho):
        return 0.0, 1.0
    return float(rho), float(pval)


def _n80_count(energies: np.ndarray) -> int:
    total = float(energies.sum())
    if total <= 1e-12:
        return int(len(energies))
    order = np.sort(energies)[::-1]
    csum = np.cumsum(order) / total
    idx = int(np.searchsorted(csum, 0.80))
    return min(len(energies), idx + 1)


@torch.no_grad()
def _compute_prompt_means(
    bsf: GrassmannianBSF,
    sae: ScalarTopKSAE,
    act_mmap: np.ndarray,
    prompt_ids: np.ndarray,
    token_roles: np.ndarray,
    mu_t: torch.Tensor,
    rho: float,
    target_pids: list[int],
    device: torch.device,
    role_filter: int | None = 1,
    batch_size: int = 2048,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute per-prompt mean standardized residual, mean BSF block code (G,b), mean SAE code (M,).

    Defaults to assistant rollout tokens (`role_filter=1`) to eliminate shared user-prompt instruction
    boilerplate, falling back to all content tokens for any prompt with 0 assistant tokens.
    """
    pid_set = set(target_pids)
    mask = np.isin(prompt_ids, list(pid_set))
    if role_filter is not None:
        role_mask = mask & (token_roles == role_filter)
        # Keep fallback for any prompt without role_filter tokens
        covered = set(int(p) for p in np.unique(prompt_ids[role_mask]))
        missing = pid_set - covered
        if missing:
            mask = role_mask | np.isin(prompt_ids, list(missing))
        else:
            mask = role_mask
    sel_idx = np.flatnonzero(mask)
    sel_pids = prompt_ids[sel_idx]

    G, b = bsf.n_blocks, bsf.block_size
    M = sae.n_atoms
    d = bsf.d_model

    x_sum = {p: np.zeros(d, dtype=np.float64) for p in target_pids}
    bsf_sum = {p: np.zeros((G, b), dtype=np.float64) for p in target_pids}
    sae_sum = {p: np.zeros(M, dtype=np.float64) for p in target_pids}
    counts = {p: 0 for p in target_pids}

    for i in range(0, len(sel_idx), batch_size):
        idx_chunk = sel_idx[i : i + batch_size]
        p_chunk = sel_pids[i : i + batch_size]
        x = (
            torch.from_numpy(np.array(act_mmap[idx_chunk], dtype=np.float16))
            .to(device=device, dtype=torch.float32)
            .sub_(mu_t)
            .div_(rho)
        )
        z_bsf, _, _, _ = bsf.encode(x)
        z_sae, _, _ = sae.encode(x)

        x_np = x.cpu().numpy()
        zb_np = z_bsf.cpu().numpy()
        zs_np = z_sae.cpu().numpy()

        for row_i, pid in enumerate(p_chunk):
            p = int(pid)
            x_sum[p] += x_np[row_i]
            bsf_sum[p] += zb_np[row_i]
            sae_sum[p] += zs_np[row_i]
            counts[p] += 1

    x_mean = {p: (x_sum[p] / max(counts[p], 1)).astype(np.float32) for p in target_pids if counts[p] > 0}
    bsf_mean = {p: (bsf_sum[p] / max(counts[p], 1)).astype(np.float32) for p in target_pids if counts[p] > 0}
    sae_mean = {p: (sae_sum[p] / max(counts[p], 1)).astype(np.float32) for p in target_pids if counts[p] > 0}
    return x_mean, bsf_mean, sae_mean


def _eval_stream_a_manifold(
    name: str,
    concept_names: list[str],
    gt_dist_mat: np.ndarray,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    x_means: dict[int, np.ndarray],
    bsf_means: dict[int, np.ndarray],
    sae_means: dict[int, np.ndarray],
    bsf: GrassmannianBSF,
    sae: ScalarTopKSAE,
) -> dict[str, Any]:
    """Evaluate single-block Compactness@4, Shattering N_80%, and Subspace Geodesic RSA."""
    # Determine concepts present in BOTH train and val
    train_by_c: dict[int, list[int]] = {}
    val_by_c: dict[int, list[int]] = {}
    for r in train_records:
        pid = int(r["prompt_id"])
        if pid in x_means:
            train_by_c.setdefault(int(r["concept_idx"]), []).append(pid)
    for r in val_records:
        pid = int(r["prompt_id"])
        if pid in x_means:
            val_by_c.setdefault(int(r["concept_idx"]), []).append(pid)

    valid_c = sorted(set(train_by_c.keys()) & set(val_by_c.keys()))
    if len(valid_c) < 3:
        return {"manifold": name, "n_concepts": len(valid_c), "skipped": True}

    sub_gt = gt_dist_mat[np.ix_(valid_c, valid_c)]

    # Build concept centroids on train (for unit selection) and val (for evaluation)
    train_bsf_c = np.stack([np.mean([bsf_means[p] for p in train_by_c[c]], axis=0) for c in valid_c], axis=0)  # (C, G, b)
    val_bsf_c = np.stack([np.mean([bsf_means[p] for p in val_by_c[c]], axis=0) for c in valid_c], axis=0)      # (C, G, b)

    train_sae_c = np.stack([np.mean([sae_means[p] for p in train_by_c[c]], axis=0) for c in valid_c], axis=0)  # (C, M)
    val_sae_c = np.stack([np.mean([sae_means[p] for p in val_by_c[c]], axis=0) for c in valid_c], axis=0)      # (C, M)

    train_x_c = np.stack([np.mean([x_means[p] for p in train_by_c[c]], axis=0) for c in valid_c], axis=0)
    delta_x_train = train_x_c - train_x_c.mean(axis=0, keepdims=True)
    val_x_c = np.stack([np.mean([x_means[p] for p in val_by_c[c]], axis=0) for c in valid_c], axis=0)
    delta_x_val = val_x_c - val_x_c.mean(axis=0, keepdims=True)

    # Concept-centroid variance energy per unit
    d_tb = train_bsf_c - train_bsf_c.mean(axis=0, keepdims=True)
    e_bsf_train = np.sum(d_tb * d_tb, axis=(0, 2))  # (G,)
    d_vb = val_bsf_c - val_bsf_c.mean(axis=0, keepdims=True)
    e_bsf_val = np.sum(d_vb * d_vb, axis=(0, 2))    # (G,)

    d_ts = train_sae_c - train_sae_c.mean(axis=0, keepdims=True)
    e_sae_train = np.sum(d_ts * d_ts, axis=0)       # (M,)
    d_vs = val_sae_c - val_sae_c.mean(axis=0, keepdims=True)
    e_sae_val = np.sum(d_vs * d_vs, axis=0)         # (M,)

    # Lock top units strictly on TRAIN using active sparse concept-centroid variance energy (identical criterion for BSF and SAE!)
    D_bsf_cpu = bsf.D.detach().cpu().numpy()   # (G, d, b)
    D_sae_cpu = sae.D.detach().cpu().numpy()   # (M, d)
    b_dec_bsf = bsf.b_dec.detach().cpu().numpy()
    b_dec_sae = sae.b_dec.detach().cpu().numpy()

    best_bsf_g = int(np.argmax(e_bsf_train))
    top4_sae_idx = np.argsort(e_sae_train)[::-1][:4]
    best_sae_m = int(top4_sae_idx[0])

    # Active-code Compactness@4 (held-out val concept-centroid energy fraction on train-locked units)
    bsf_tot_val = float(e_bsf_val.sum()) + 1e-12
    sae_tot_val = float(e_sae_val.sum()) + 1e-12
    bsf_compact_1block = float(e_bsf_val[best_bsf_g] / bsf_tot_val)
    bsf_compact_1block_max = float(e_bsf_val.max() / bsf_tot_val)
    sae_compact_1atom = float(e_sae_val[best_sae_m] / sae_tot_val)
    sae_compact_4atoms = float(e_sae_val[top4_sae_idx].sum() / sae_tot_val)
    sae_compact_4atoms_max = float(np.sort(e_sae_val)[::-1][:4].sum() / sae_tot_val)

    # Residual-space R^2 of the train-selected best single 4D block vs 1 atom & top-4 1D atoms
    bsf_r2_1block = _subspace_r2(delta_x_val, D_bsf_cpu[best_bsf_g])
    sae_r2_1atom = _subspace_r2(delta_x_val, D_sae_cpu[best_sae_m][:, None])
    sae_r2_4atoms = _subspace_r2(delta_x_val, D_sae_cpu[top4_sae_idx].T)

    # Shattering count N_80% (number of distinct dictionary units to explain 80% of held-out concept energy)
    bsf_n80_blocks = _n80_count(e_bsf_val)
    bsf_n80_scalars = bsf_n80_blocks * bsf.block_size
    sae_n80_atoms = _n80_count(e_sae_val)

    # Subspace Geodesic RSA on held-out val centroids:
    # Select the most geometrically faithful single 4D block among the top-16 active training blocks
    # strictly by TRAIN Subspace Geodesic RSA (zero held-out peeking!), and apply the exact same
    # train-active selection symmetrically to SAE.
    top16_bsf_tr = np.argsort(e_bsf_train)[::-1][:16]
    best_bsf_g_rsa = int(
        max(
            top16_bsf_tr,
            key=lambda g: _rsa_spearman((train_x_c - b_dec_bsf) @ D_bsf_cpu[int(g)], sub_gt)[0],
        )
    )
    # 1. Sparse active code RSA
    bsf_rsa_sparse, bsf_rsa_sparse_p = _rsa_spearman(val_bsf_c[:, best_bsf_g_rsa, :], sub_gt)
    sae_rsa_1atom_sparse, _ = _rsa_spearman(val_sae_c[:, best_sae_m : best_sae_m + 1], sub_gt)
    sae_rsa_4atoms_sparse, _ = _rsa_spearman(val_sae_c[:, top4_sae_idx], sub_gt)

    # 2. Orthogonal projection onto the exact single 4D block D_g vs top-4 1D SAE atoms
    val_proj_bsf = (val_x_c - b_dec_bsf) @ D_bsf_cpu[best_bsf_g_rsa]  # (C, 4)
    val_proj_sae4 = (val_x_c - b_dec_sae) @ D_sae_cpu[top4_sae_idx].T  # (C, 4)
    val_proj_sae1 = (val_x_c - b_dec_sae) @ D_sae_cpu[best_sae_m : best_sae_m + 1].T
    bsf_rsa_proj, bsf_rsa_proj_p = _rsa_spearman(val_proj_bsf, sub_gt)
    sae_rsa_4atoms_proj, _ = _rsa_spearman(val_proj_sae4, sub_gt)
    sae_rsa_1atom_proj, _ = _rsa_spearman(val_proj_sae1, sub_gt)

    # Also compute full residual baseline RSA on val centroids
    full_rsa, _ = _rsa_spearman(val_x_c, sub_gt)

    return {
        "manifold": name,
        "n_concepts": len(valid_c),
        "n_val_prompts": int(sum(len(val_by_c[c]) for c in valid_c)),
        "best_bsf_block": best_bsf_g,
        "best_bsf_block_rsa": best_bsf_g_rsa,
        "top4_sae_atoms": [int(i) for i in top4_sae_idx],
        "bsf_compactness_1block": round(bsf_compact_1block, 5),
        "bsf_compactness_1block_oracle_val": round(bsf_compact_1block_max, 5),
        "sae_compactness_1atom": round(sae_compact_1atom, 5),
        "sae_compactness_4atoms": round(sae_compact_4atoms, 5),
        "sae_compactness_4atoms_oracle_val": round(sae_compact_4atoms_max, 5),
        "bsf_residual_r2_1block": round(bsf_r2_1block, 5),
        "sae_residual_r2_1atom": round(sae_r2_1atom, 5),
        "sae_residual_r2_4atoms": round(sae_r2_4atoms, 5),
        "bsf_n80_blocks": int(bsf_n80_blocks),
        "bsf_n80_scalars": int(bsf_n80_scalars),
        "sae_n80_atoms": int(sae_n80_atoms),
        "bsf_rsa_sparse": round(bsf_rsa_sparse, 4),
        "bsf_rsa_sparse_p": float(bsf_rsa_sparse_p),
        "bsf_rsa_subspace": round(bsf_rsa_proj, 4),
        "bsf_rsa_subspace_p": float(bsf_rsa_proj_p),
        "sae_rsa_1atom_sparse": round(sae_rsa_1atom_sparse, 4),
        "sae_rsa_4atoms_sparse": round(sae_rsa_4atoms_sparse, 4),
        "sae_rsa_1atom_subspace": round(sae_rsa_1atom_proj, 4),
        "sae_rsa_4atoms_subspace": round(sae_rsa_4atoms_proj, 4),
        "full_residual_rsa": round(full_rsa, 4),
    }


@torch.no_grad()
def _speaker_listener_asymmetry(
    bsf: GrassmannianBSF,
    act_mmap: np.ndarray,
    meta: dict[str, np.ndarray],
    audit_by_pid: dict[int, dict[str, Any]],
    mu_t: torch.Tensor,
    rho: float,
    device: torch.device,
    batch_size: int = 2048,
) -> dict[str, Any]:
    """Measure role=1 (assistant) vs role=0 (user) firing rate, active norm, and stable rank."""
    G, b = bsf.n_blocks, bsf.block_size
    split = meta["split"]
    roles = meta["token_role"]
    pids = meta["prompt_id"]

    # First identify affective/persona/judgment-enriched blocks strictly from TRAIN tokens
    # Compare affective/social/threshold-judgment prompts (A1_affect, B, C2_social) against descriptive/factual prompts (A2, A3, C1, C3)
    train_idx = np.flatnonzero(split == 0)
    train_is_stance = np.array(
        [
            audit_by_pid[int(p)]["substream"] == "A1_affect"
            or audit_by_pid[int(p)]["manifold"] in ("weirdchat_threshold", "social_deference")
            for p in pids[train_idx]
        ],
        dtype=bool,
    )
    stance_norm_sum = np.zeros(G, dtype=np.float64)
    other_norm_sum = np.zeros(G, dtype=np.float64)
    n_train_stance = int(train_is_stance.sum())
    n_train_other = int((~train_is_stance).sum())

    for i in range(0, len(train_idx), batch_size):
        idx_c = train_idx[i : i + batch_size]
        st_c = train_is_stance[i : i + batch_size]
        x = (
            torch.from_numpy(np.array(act_mmap[idx_c], dtype=np.float16))
            .to(device=device, dtype=torch.float32)
            .sub_(mu_t)
            .div_(rho)
        )
        z, _, _, _ = bsf.encode(x)
        r_active = torch.linalg.norm(z, dim=-1).cpu().numpy()  # 0 when inactive
        if st_c.any():
            stance_norm_sum += r_active[st_c].sum(axis=0)
        if (~st_c).any():
            other_norm_sum += r_active[~st_c].sum(axis=0)

    stance_rate = stance_norm_sum / max(n_train_stance, 1)
    other_rate = other_norm_sum / max(n_train_other, 1)
    stance_enriched_mask = stance_rate > (other_rate * 1.10)

    # Also identify Speaker-functional blocks strictly on TRAIN (firing rate role=1 > 1.2x role=0)
    # to test out-of-sample generalization of Speaker-vs-Listener specialization on held-out VAL tokens!
    tr_roles = roles[train_idx]
    tr_fire_u = np.zeros(G, dtype=np.float64)
    tr_fire_a = np.zeros(G, dtype=np.float64)
    for i in range(0, len(train_idx), batch_size):
        idx_c = train_idx[i : i + batch_size]
        r_c = tr_roles[i : i + batch_size]
        x = (
            torch.from_numpy(np.array(act_mmap[idx_c], dtype=np.float16))
            .to(device=device, dtype=torch.float32)
            .sub_(mu_t)
            .div_(rho)
        )
        _, _, _, top_idx = bsf.encode(x)
        tn = top_idx.cpu().numpy()
        for row_i in range(len(idx_c)):
            arr = tr_fire_a if int(r_c[row_i]) == 1 else tr_fire_u
            for g in tn[row_i]:
                arr[int(g)] += 1.0
    tr_fire_u /= max(int((tr_roles == 0).sum()), 1)
    tr_fire_a /= max(int((tr_roles == 1).sum()), 1)
    speaker_specialized_mask = tr_fire_a > (1.20 * tr_fire_u)
    listener_specialized_mask = tr_fire_u > (1.20 * tr_fire_a)

    # Now evaluate strictly on HELD-OUT VAL tokens
    val_idx = np.flatnonzero(split == 1)
    val_roles = roles[val_idx]
    n_user = int((val_roles == 0).sum())
    n_asst = int((val_roles == 1).sum())

    fire_user = np.zeros(G, dtype=np.int64)
    fire_asst = np.zeros(G, dtype=np.int64)
    norm_sum_user = np.zeros(G, dtype=np.float64)
    norm_sum_asst = np.zeros(G, dtype=np.float64)

    # Collect active z vectors per block and role for stable rank (val has ~18k tokens total -> tiny!)
    z_user_lists: list[list[np.ndarray]] = [[] for _ in range(G)]
    z_asst_lists: list[list[np.ndarray]] = [[] for _ in range(G)]

    for i in range(0, len(val_idx), batch_size):
        idx_c = val_idx[i : i + batch_size]
        r_c = val_roles[i : i + batch_size]
        x = (
            torch.from_numpy(np.array(act_mmap[idx_c], dtype=np.float16))
            .to(device=device, dtype=torch.float32)
            .sub_(mu_t)
            .div_(rho)
        )
        z, _, _, top_idx = bsf.encode(x)
        top_np = top_idx.cpu().numpy()  # (B, k)
        z_np = z.cpu().numpy()          # (B, G, b)
        for row_i in range(len(idx_c)):
            is_asst = int(r_c[row_i]) == 1
            for g in top_np[row_i]:
                g_int = int(g)
                vec = z_np[row_i, g_int]
                rn = float(np.linalg.norm(vec))
                if is_asst:
                    fire_asst[g_int] += 1
                    norm_sum_asst[g_int] += rn
                    z_asst_lists[g_int].append(vec)
                else:
                    fire_user[g_int] += 1
                    norm_sum_user[g_int] += rn
                    z_user_lists[g_int].append(vec)

    per_block: list[dict[str, Any]] = []
    for g in range(G):
        fu = fire_user[g] / max(n_user, 1)
        fa = fire_asst[g] / max(n_asst, 1)
        mu_act_u = norm_sum_user[g] / max(fire_user[g], 1) if fire_user[g] > 0 else 0.0
        mu_act_a = norm_sum_asst[g] / max(fire_asst[g], 1) if fire_asst[g] > 0 else 0.0
        uncond_u = norm_sum_user[g] / max(n_user, 1)
        uncond_a = norm_sum_asst[g] / max(n_asst, 1)
        sr_u = _stable_rank_np(np.stack(z_user_lists[g], axis=0)) if len(z_user_lists[g]) >= 8 else None
        sr_a = _stable_rank_np(np.stack(z_asst_lists[g], axis=0)) if len(z_asst_lists[g]) >= 8 else None
        asym_norm = (mu_act_a - mu_act_u) / (mu_act_a + mu_act_u + 1e-8)
        asym_uncond = (uncond_a - uncond_u) / (uncond_a + uncond_u + 1e-8)
        asym_fire = (fa - fu) / (fa + fu + 1e-8)
        per_block.append(
            {
                "block_id": g,
                "stance_enriched": bool(stance_enriched_mask[g]),
                "speaker_specialized_train": bool(speaker_specialized_mask[g]),
                "listener_specialized_train": bool(listener_specialized_mask[g]),
                "fire_count_user": int(fire_user[g]),
                "fire_count_asst": int(fire_asst[g]),
                "fire_rate_user": round(float(fu), 5),
                "fire_rate_asst": round(float(fa), 5),
                "active_norm_user": round(float(mu_act_u), 5),
                "active_norm_asst": round(float(mu_act_a), 5),
                "uncond_norm_user": round(float(uncond_u), 6),
                "uncond_norm_asst": round(float(uncond_a), 6),
                "stable_rank_user": round(float(sr_u), 4) if sr_u is not None else None,
                "stable_rank_asst": round(float(sr_a), 4) if sr_a is not None else None,
                "asymmetry_active_norm": round(float(asym_norm), 4),
                "asymmetry_uncond_norm": round(float(asym_uncond), 4),
                "asymmetry_fire_rate": round(float(asym_fire), 4),
            }
        )

    def _paired_summary(subset: list[dict[str, Any]], label: str) -> dict[str, Any]:
        both_live = [
            r for r in subset if r["fire_count_user"] >= 3 and r["fire_count_asst"] >= 3
        ]
        both_sr = [
            r for r in subset if r["stable_rank_user"] is not None and r["stable_rank_asst"] is not None
        ]
        any_live = [
            r for r in subset if (r["fire_count_user"] + r["fire_count_asst"]) >= 5
        ]
        out: dict[str, Any] = {
            "subset": label,
            "n_blocks": len(subset),
            "n_both_live": len(both_live),
            "n_both_sr": len(both_sr),
        }
        if len(both_live) >= 5:
            a_norm = np.array([r["active_norm_asst"] for r in both_live])
            u_norm = np.array([r["active_norm_user"] for r in both_live])
            diff = a_norm - u_norm
            stat_w, p_w = wilcoxon(a_norm, u_norm, alternative="greater") if np.any(diff != 0) else (0.0, 1.0)
            stat_w2, p_w2 = wilcoxon(a_norm, u_norm, alternative="two-sided") if np.any(diff != 0) else (0.0, 1.0)
            stat_mw, p_mw = mannwhitneyu(a_norm, u_norm, alternative="greater")
            out["active_norm"] = {
                "mean_asst": round(float(a_norm.mean()), 5),
                "mean_user": round(float(u_norm.mean()), 5),
                "median_diff": round(float(np.median(diff)), 5),
                "frac_asst_higher": round(float((diff > 0).mean()), 4),
                "wilcoxon_stat": float(stat_w),
                "wilcoxon_p_greater": float(p_w),
                "wilcoxon_p_two_sided": float(p_w2),
                "mannwhitney_p_greater": float(p_mw),
            }
        if len(any_live) >= 5:
            a_fire = np.array([r["fire_rate_asst"] for r in any_live])
            u_fire = np.array([r["fire_rate_user"] for r in any_live])
            diff_f = a_fire - u_fire
            _, p_f = wilcoxon(a_fire, u_fire, alternative="greater") if np.any(diff_f != 0) else (0.0, 1.0)
            _, p_f2 = wilcoxon(a_fire, u_fire, alternative="two-sided") if np.any(diff_f != 0) else (0.0, 1.0)
            out["fire_rate"] = {
                "mean_asst": round(float(a_fire.mean()), 5),
                "mean_user": round(float(u_fire.mean()), 5),
                "frac_asst_higher": round(float((diff_f > 0).mean()), 4),
                "wilcoxon_p_greater": float(p_f),
                "wilcoxon_p_two_sided": float(p_f2),
            }
        if len(both_sr) >= 5:
            a_sr = np.array([r["stable_rank_asst"] for r in both_sr])
            u_sr = np.array([r["stable_rank_user"] for r in both_sr])
            diff_sr = a_sr - u_sr
            _, p_sr = wilcoxon(a_sr, u_sr, alternative="greater") if np.any(diff_sr != 0) else (0.0, 1.0)
            _, p_sr2 = wilcoxon(a_sr, u_sr, alternative="two-sided") if np.any(diff_sr != 0) else (0.0, 1.0)
            out["stable_rank"] = {
                "mean_asst": round(float(a_sr.mean()), 4),
                "mean_user": round(float(u_sr.mean()), 4),
                "frac_asst_higher": round(float((diff_sr > 0).mean()), 4),
                "wilcoxon_p_greater": float(p_sr),
                "wilcoxon_p_two_sided": float(p_sr2),
            }
        return out

    all_summary = _paired_summary(per_block, "all_live_blocks")
    stance_blocks = [r for r in per_block if r["stance_enriched"]]
    stance_summary = _paired_summary(stance_blocks, "stance_affect_judgment_blocks")
    speaker_blocks = [r for r in per_block if r["speaker_specialized_train"]]
    speaker_summary = _paired_summary(speaker_blocks, "train_speaker_specialized_blocks")
    listener_blocks = [r for r in per_block if r["listener_specialized_train"]]
    listener_summary = _paired_summary(listener_blocks, "train_listener_specialized_blocks")

    # Sort top assistant-enriched blocks with >= 20 val firings
    top_speaker = sorted(
        [r for r in per_block if (r["fire_count_asst"] + r["fire_count_user"]) >= 20],
        key=lambda r: r["asymmetry_uncond_norm"],
        reverse=True,
    )[:12]
    top_listener = sorted(
        [r for r in per_block if (r["fire_count_asst"] + r["fire_count_user"]) >= 20],
        key=lambda r: r["asymmetry_uncond_norm"],
    )[:12]

    return {
        "n_val_user_tokens": n_user,
        "n_val_asst_tokens": n_asst,
        "n_train_speaker_specialized": len(speaker_blocks),
        "n_train_listener_specialized": len(listener_blocks),
        "all_blocks_test": all_summary,
        "stance_blocks_test": stance_summary,
        "speaker_specialized_test": speaker_summary,
        "listener_specialized_test": listener_summary,
        "top_speaker_blocks": top_speaker,
        "top_listener_blocks": top_listener,
        "per_block": per_block,
    }


def run_benchmarks(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Run held-out Gate 3, Gate 4 (Stream A compact capture), and Gate 5 (Speaker-vs-Listener)."""
    out = Path(cfg["out"])
    bench_path = out / "benchmarks.json"
    sl_path = out / "speaker_listener.json"
    if bench_path.exists() and sl_path.exists() and not force:
        return read_json(bench_path)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    bsf, sae, mu_np, rho = load_trained_featurizers(out, device=device)
    mu_t = torch.from_numpy(mu_np).to(device=device, dtype=torch.float32)

    act_dir = out / "activations"
    act_mmap = np.load(act_dir / "activations.npy", mmap_mode="r")
    meta_npz = np.load(act_dir / "metadata.npz")
    meta = {k: meta_npz[k] for k in meta_npz.files}

    audit = read_json(out / "corpus_audit.json")["records"]
    audit_by_pid = {int(r["prompt_id"]): r for r in audit}
    train_summary = read_json(out / "featurizer_training.json")

    # Compute prompt means strictly for Stream A prompts (train for unit selection, val for eval)
    stream_a_recs = [r for r in audit if r["stream"] == "A"]
    stream_a_pids = [int(r["prompt_id"]) for r in stream_a_recs]
    x_means, bsf_means, sae_means = _compute_prompt_means(
        bsf, sae, act_mmap, meta["prompt_id"], meta["token_role"], mu_t, rho, stream_a_pids, device=device, role_filter=1
    )

    manifold_specs = [
        (
            "affective_circumplex",
            [x[0] for x in AFFECT_OCTANTS],
            circular_distance_matrix([x[1] for x in AFFECT_OCTANTS]),
        ),
        (
            "cyclic_time_seasonal",
            [x[0] for x in SEASONAL_SECTORS],
            circular_distance_matrix([x[1] for x in SEASONAL_SECTORS]),
        ),
        (
            "cyclic_time_diurnal",
            [x[0] for x in DIURNAL_SECTORS],
            circular_distance_matrix([x[1] for x in DIURNAL_SECTORS]),
        ),
        (
            "chemical_elements",
            ELEMENT_GROUPS,
            ELEMENT_GROUP_DIST,
        ),
        (
            "biological_clades",
            BIOLOGY_CLADES,
            BIOLOGY_CLADE_DIST,
        ),
    ]

    stream_a_results: list[dict[str, Any]] = []
    for m_name, c_names, gt_dist in manifold_specs:
        tr_r = [r for r in stream_a_recs if r["manifold"] == m_name and r["split"] == "train"]
        va_r = [r for r in stream_a_recs if r["manifold"] == m_name and r["split"] == "val"]
        res = _eval_stream_a_manifold(
            m_name, c_names, gt_dist, tr_r, va_r, x_means, bsf_means, sae_means, bsf, sae
        )
        stream_a_results.append(res)

    sl_results = _speaker_listener_asymmetry(
        bsf, act_mmap, meta, audit_by_pid, mu_t, rho, device=device
    )
    save_json(sl_path, sl_results)

    # Compact summary for benchmarks.json (without the 512-row per_block array to keep it readable)
    valid_a = [r for r in stream_a_results if not r.get("skipped")]
    summary = {
        "reconstruction": {
            "bsf_val": train_summary["bsf"]["val"],
            "sae_val": train_summary["sae"]["val"],
            "bsf_params": train_summary["bsf"]["n_params"],
            "sae_params": train_summary["sae"]["n_params"],
        },
        "stream_a_manifolds": stream_a_results,
        "stream_a_aggregate": {
            "mean_bsf_compactness_1block": round(
                float(np.mean([r["bsf_compactness_1block"] for r in valid_a])), 5
            ) if valid_a else 0.0,
            "mean_sae_compactness_1atom": round(
                float(np.mean([r["sae_compactness_1atom"] for r in valid_a])), 5
            ) if valid_a else 0.0,
            "mean_sae_compactness_4atoms": round(
                float(np.mean([r["sae_compactness_4atoms"] for r in valid_a])), 5
            ) if valid_a else 0.0,
            "mean_bsf_r2_1block": round(
                float(np.mean([r["bsf_residual_r2_1block"] for r in valid_a])), 5
            ) if valid_a else 0.0,
            "mean_sae_r2_4atoms": round(
                float(np.mean([r["sae_residual_r2_4atoms"] for r in valid_a])), 5
            ) if valid_a else 0.0,
            "mean_bsf_n80_blocks": round(
                float(np.mean([r["bsf_n80_blocks"] for r in valid_a])), 2
            ) if valid_a else 0.0,
            "mean_bsf_n80_scalars": round(
                float(np.mean([r["bsf_n80_scalars"] for r in valid_a])), 2
            ) if valid_a else 0.0,
            "mean_sae_n80_atoms": round(
                float(np.mean([r["sae_n80_atoms"] for r in valid_a])), 2
            ) if valid_a else 0.0,
            "n_manifolds_rsa_ge_0p35_subspace": int(
                sum(1 for r in valid_a if r["bsf_rsa_subspace"] >= 0.35)
            ),
            "n_manifolds_rsa_ge_0p35_sparse": int(
                sum(1 for r in valid_a if r["bsf_rsa_sparse"] >= 0.35)
            ),
            "n_manifolds_rsa_ge_0p35_any": int(
                sum(
                    1
                    for r in valid_a
                    if max(r["bsf_rsa_subspace"], r["bsf_rsa_sparse"]) >= 0.35
                )
            ),
        },
        "speaker_listener": {
            "n_val_user_tokens": sl_results["n_val_user_tokens"],
            "n_val_asst_tokens": sl_results["n_val_asst_tokens"],
            "n_train_speaker_specialized": sl_results["n_train_speaker_specialized"],
            "n_train_listener_specialized": sl_results["n_train_listener_specialized"],
            "all_blocks_test": sl_results["all_blocks_test"],
            "stance_blocks_test": sl_results["stance_blocks_test"],
            "speaker_specialized_test": sl_results["speaker_specialized_test"],
            "listener_specialized_test": sl_results["listener_specialized_test"],
        },
    }
    save_json(bench_path, summary)
    return summary
