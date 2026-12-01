"""Phase 2 & 3B: Turn-Boundary GrassmannianBSF Training, 5-Step Orthogonal Onion-Peeling,
Cross-Peel Unsupervised Coordinate Binding, Manifold Capacity Stretch kappa_p(x) Kink Locking,
6-Model Ablation Suite & Zero-Torch/Zero-NumPy External Evaluation.

Strict anti-leakage contract:
  - GrassmannianBSF trains strictly on Discovery Train Layer 20 turn-boundary activations (no LLM in RAM).
  - 5-step orthogonal deflation, unsupervised coordinate binding (Source A + Source B), kappa_p(x)
    kink cutoffs x_p*, sparse <= 8-weight fitting, and all ablation models lock strictly on Discovery Train!
  - External OPTIMA and Parkinson's cohorts are NEVER touched until final evaluation, where the
    exported standalone guardrail executes inside a clean zero-PyTorch, zero-NumPy subprocess.
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from neural_mri.distill.onion_peel import (
    block_orthogonality_error,
    compute_manifold_stretch,
    excess_auroc_retention,
    orthogonal_deflate,
    paired_bootstrap_auroc_diff,
    rank_blocks_by_logit_variance,
    safe_auroc,
    stable_rank_matrix,
)
from neural_mri.models.loader import cleanup, seed_all
from neural_mri.telescope.featurizers import (
    GrassmannianBSF,
    _train_one,
    compute_train_standardization,
)
from neural_mri.traj_distill import (
    ROOT,
    PhaseMemoryProfiler,
    read_json,
    read_jsonl,
    save_json,
)
from neural_mri.traj_distill.atomic_trace import (
    HANDWRITTEN_BASELINE_FEATURES,
    extract_handwritten_baseline,
    parse_atomic_trace,
)
from neural_mri.traj_distill.blind_pole_synth import (
    run_blind_pole_synthesis,
    validate_and_compile_synth_code,
)
from neural_mri.traj_distill.relational_grammar import (
    FORBIDDEN_HANDWRITTEN_NAMES,
    GRAMMAR_NAMES,
    GRAMMAR_REGISTRY,
    evaluate_all_grammar_coords,
)
from neural_mri.traj_distill.traj_harvest import (
    PROBE_VIEW_KEYS,
    VIEW_KEYS,
    _fit_grouped_teacher_probe,
    build_normalized_multiview_matrix,
)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[mask], xb[mask]
    if len(xa) < 10 or float(np.std(xa)) < 1e-12 or float(np.std(xb)) < 1e-12:
        return 0.0, 1.0
    r, p = spearmanr(xa, xb)
    if not np.isfinite(r) or not np.isfinite(p):
        return 0.0, 1.0
    return float(r), float(p)


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def train_traj_bsf(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Phase 2A: Train 512 x 4D GrassmannianBSF strictly on Discovery Train Layer 20 turn boundaries."""
    out = Path(cfg["out"])
    ckpt_path = out / "traj_bsf.pt"
    summary_path = out / "traj_bsf_training.json"
    if ckpt_path.exists() and summary_path.exists() and not force:
        return read_json(summary_path)

    act_dir = out / "activations"
    act_mmap = np.load(act_dir / "discovery_boundaries_f16.npy", mmap_mode="r")
    meta = np.load(act_dir / "discovery_boundaries_meta.npz")
    split = meta["split"]
    train_idx = np.flatnonzero(split == 0)
    val_idx = np.flatnonzero(split == 1)
    d_model = int(act_mmap.shape[1])

    bcfg = cfg["bsf"]
    seed = int(cfg.get("seed", 42))
    seed_all(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    with (
        threadpool_limits(2),
        PhaseMemoryProfiler(out / "profile_phase2_traj_bsf.json", limit_bytes=3_500_000_000) as prof,
    ):
        mu_np, rho = compute_train_standardization(act_mmap, train_idx)
        mu_t = torch.from_numpy(mu_np).to(device=device, dtype=torch.float32)

        train_f16 = np.array(act_mmap[train_idx], dtype=np.float16)
        val_f16 = np.array(act_mmap[val_idx], dtype=np.float16)
        del act_mmap, meta
        gc.collect()

        init_rng = np.random.default_rng(seed)
        sample_n = min(len(train_f16), 6144)
        s_idx = init_rng.choice(len(train_f16), size=sample_n, replace=False)
        x_init = torch.from_numpy((train_f16[s_idx].astype(np.float32) - mu_np) / rho)

        bsf_cfg = {
            "d_model": d_model,
            "n_blocks": int(bcfg.get("n_blocks", 512)),
            "block_size": int(bcfg.get("block_dim", 4)),
            "k_blocks": int(bcfg.get("k_blocks", 6)),
            "k_aux": 16,
            "aux_alpha": float(bcfg.get("auxk_weight", 0.0625)),
            "dead_window": int(bcfg.get("dead_window", 200)),
        }
        gen = torch.Generator().manual_seed(seed)
        bsf = GrassmannianBSF(**bsf_cfg).to(device)
        bsf.init_from_data(x_init, generator=gen)
        del x_init
        gc.collect()

        res = _train_one(
            "TrajGrassmannianBSF",
            bsf,
            train_f16,
            val_f16,
            mu_t,
            rho,
            epochs=int(bcfg.get("epochs", 30)),
            batch_size=int(bcfg.get("batch_size", 512)),
            lr=float(bcfg.get("lr", 1.5e-3)),
            weight_decay=1e-4,
            seed=seed,
            device=device,
        )

        D_np = bsf.D.detach().cpu().numpy().astype(np.float32)
        orth_err = block_orthogonality_error(D_np)

        torch.save(
            {
                "bsf_config": bsf_cfg,
                "bsf_state": {k: v.detach().cpu() for k, v in bsf.state_dict().items()},
                "D": D_np,
                "mu_train": mu_np,
                "rho_train": float(rho),
                "target_layer": int(cfg.get("target_layer", 20)),
            },
            ckpt_path,
        )
        del bsf, train_f16, val_f16, mu_t
        cleanup()

    val_fve = float(res["val"]["fve"])
    live_units = int(res["val"]["live_units"])
    n_blocks = int(bsf_cfg["n_blocks"])
    live_frac = live_units / float(n_blocks)

    summary = {
        "bsf_config": bsf_cfg,
        "n_train_boundaries": int(len(train_idx)),
        "n_val_boundaries": int(len(val_idx)),
        "val_fve": round(val_fve, 5),
        "live_blocks": live_units,
        "live_frac": round(live_frac, 5),
        "block_orth_error": float(orth_err),
        "train_seconds": round(float(res.get("seconds", prof.report()["seconds"])), 2),
        "peak_memory_gb": round(prof.peak_total / 1e9, 4),
        "gate_bsf_passed": bool(
            val_fve >= float(bcfg.get("min_val_fve", 0.62))
            and live_frac >= float(bcfg.get("min_live_frac", 0.92))
        ),
        "bsf": res,
    }
    save_json(summary_path, summary)
    return summary


def run_5step_onion_peel(cfg: dict[str, Any]) -> dict[str, Any]:
    """Phase 2B: 5-step iterative orthogonal onion-peeling deflation strictly on Discovery Train."""
    out = Path(cfg["out"])
    seed = int(cfg.get("seed", 42))
    target_layer = int(cfg.get("target_layer", 20))
    pcfg = cfg["peel"]
    n_peels = int(pcfg.get("n_peels", 5))
    min_sr = float(pcfg.get("min_stable_rank", 1.65))
    defl_tol = float(pcfg.get("deflation_tol", 1e-5))
    c_grid = tuple(float(c) for c in pcfg.get("c_grid", [0.005, 0.02, 0.08, 0.25, 1.0, 4.0]))

    disc_recs = read_jsonl(out / "discovery_trajectories.jsonl")
    y_disc = np.asarray([int(r["y"]) for r in disc_recs], dtype=np.int64)
    g_disc = np.asarray([r["task_id"] for r in disc_recs])
    tr_mask = np.asarray([r["split"] == "train" for r in disc_recs], dtype=bool)
    va_mask = ~tr_mask

    disc_npz = np.load(out / "activations" / f"discovery_l{target_layer}_views.npz")
    probe_npz = np.load(out / "locked_teacher_probe.npz")
    p_keys = tuple(str(x) for x in probe_npz["view_keys"].tolist())
    disc_views = {vk: disc_npz[vk] for vk in p_keys}
    view_mus = [probe_npz["view_mus"][i] for i in range(len(p_keys))]
    view_rhos = [float(probe_npz["view_rhos"][i]) for i in range(len(p_keys))]
    H_disc, _, _ = build_normalized_multiview_matrix(
        disc_views, view_mus=view_mus, view_rhos=view_rhos, keys=p_keys
    )

    bsf_ckpt = torch.load(out / "traj_bsf.pt", map_location="cpu", weights_only=False)
    D = np.asarray(bsf_ckpt["D"], dtype=np.float64)  # (512, 2560, 4)
    G, d, b = D.shape
    orth_err = block_orthogonality_error(D)
    assert orth_err < 1e-4, f"BSF blocks not orthonormal: {orth_err}"

    H_tr_cur = H_disc[tr_mask].copy()
    H_va_cur = H_disc[va_mask].copy()
    y_tr, g_tr = y_disc[tr_mask], g_disc[tr_mask]
    y_va = y_disc[va_mask]
    n_views = H_tr_cur.shape[1] // d

    with threadpool_limits(2):
        w0, b0, c0, cv0 = _fit_grouped_teacher_probe(H_tr_cur, y_tr, g_tr, c_grid=c_grid, seed=seed)
        base_tr = safe_auroc(y_tr, H_tr_cur @ w0 + b0)
        base_va = safe_auroc(y_va, H_va_cur @ w0 + b0)

        steps: list[dict[str, Any]] = [
            {
                "step": 0,
                "peeled_block_id": None,
                "best_c": c0,
                "cv_auroc": round(cv0, 5),
                "train_auroc": round(base_tr, 5),
                "val_auroc": round(base_va, 5),
                "max_deflation_residual": 0.0,
                "logit_var": None,
                "logit_var_share": None,
                "stable_rank": None,
                "train_block_auroc": None,
                "val_block_auroc": None,
            }
        ]

        peeled: set[int] = set()
        peeled_order: list[int] = []
        dir_arrays: dict[str, np.ndarray] = {}
        peeled_directions: list[dict[str, Any]] = []
        w_cur = w0

        for p in range(1, n_peels + 1):
            ranked = rank_blocks_by_logit_variance(H_tr_cur, D, w_cur, peeled=peeled, y_train=y_tr)
            # Pick highest logit-variance unpeeled block with Stable Rank >= min_sr
            # and genuine Discovery-Train directional signal (filters out pure-noise background variance)
            chosen = None
            for cand in ranked:
                if abs(float(cand.get("train_block_auroc", 0.5)) - 0.5) < 0.06:
                    continue
                g_c = int(cand["block_id"])
                D_c = D[g_c]
                # Compute weighted multi-view 4D representation for stable rank check
                w_norms = [float(np.linalg.norm(w_cur[v * d : (v + 1) * d] @ D_c)) for v in range(n_views)]
                w_tot = sum(w_norms) + 1e-12
                Z_tr_c = sum((w_norms[v] / w_tot) * (H_tr_cur[:, v * d : (v + 1) * d] @ D_c) for v in range(n_views))
                sr_mv = stable_rank_matrix(Z_tr_c)
                if sr_mv >= min_sr:
                    chosen = dict(cand)
                    chosen["stable_rank_mv"] = float(sr_mv)
                    break
            if chosen is None:
                chosen = dict(ranked[0])
                chosen["stable_rank_mv"] = float(chosen["stable_rank"])

            g_star = int(chosen["block_id"])
            D_g = D[g_star]

            # Pre-deflation 4D multi-view cloud Z_tr, Z_va and exact scalar logit contribution c_tr, c_va
            w_norms = [float(np.linalg.norm(w_cur[v * d : (v + 1) * d] @ D_g)) for v in range(n_views)]
            w_tot = sum(w_norms) + 1e-12
            Z_tr_g = np.zeros((len(H_tr_cur), b), dtype=np.float64)
            Z_va_g = np.zeros((len(H_va_cur), b), dtype=np.float64)
            c_tr = np.zeros(len(H_tr_cur), dtype=np.float64)
            c_va = np.zeros(len(H_va_cur), dtype=np.float64)
            for v in range(n_views):
                wv = w_cur[v * d : (v + 1) * d]
                wb = wv @ D_g
                Zv_tr = H_tr_cur[:, v * d : (v + 1) * d] @ D_g
                Zv_va = H_va_cur[:, v * d : (v + 1) * d] @ D_g
                Z_tr_g += (w_norms[v] / w_tot) * Zv_tr
                Z_va_g += (w_norms[v] / w_tot) * Zv_va
                c_tr += Zv_tr @ wb
                c_va += Zv_va @ wb

            val_block_auc = safe_auroc(y_va, c_va)
            tr_block_auc = safe_auroc(y_tr, c_tr)
            sr_final = stable_rank_matrix(Z_tr_g)

            # Exact orthogonal deflation across ALL 6 views!
            H_tr_next, res_tr = orthogonal_deflate(H_tr_cur, D_g, tol=defl_tol)
            H_va_next, res_va = orthogonal_deflate(H_va_cur, D_g, tol=defl_tol)
            max_res = max(res_tr, res_va)

            peeled.add(g_star)
            peeled_order.append(g_star)
            dir_arrays[f"p{p}_Z_train"] = Z_tr_g.astype(np.float32)
            dir_arrays[f"p{p}_Z_val"] = Z_va_g.astype(np.float32)
            dir_arrays[f"p{p}_c_train"] = c_tr.astype(np.float32)
            dir_arrays[f"p{p}_c_val"] = c_va.astype(np.float32)
            peeled_directions.append(
                {
                    "step": p,
                    "block_id": g_star,
                    "stable_rank": round(sr_final, 4),
                    "Z_train": Z_tr_g,
                    "Z_val": Z_va_g,
                    "c_train": c_tr,
                    "c_val": c_va,
                }
            )

            w_next, b_next, c_next, cv_next = _fit_grouped_teacher_probe(
                H_tr_next, y_tr, g_tr, c_grid=c_grid, seed=seed + p
            )
            tr_next = safe_auroc(y_tr, H_tr_next @ w_next + b_next)
            va_next = safe_auroc(y_va, H_va_next @ w_next + b_next)

            steps.append(
                {
                    "step": p,
                    "peeled_block_id": g_star,
                    "best_c": c_next,
                    "cv_auroc": round(cv_next, 5),
                    "train_auroc": round(tr_next, 5),
                    "val_auroc": round(va_next, 5),
                    "max_deflation_residual": float(max_res),
                    "logit_var": round(float(chosen["logit_var"]), 6),
                    "logit_var_share": round(float(chosen["logit_var_share"]), 5),
                    "stable_rank": round(sr_final, 4),
                    "train_block_auroc": round(tr_block_auc, 5),
                    "val_block_auroc": round(val_block_auc, 5),
                }
            )
            print(
                f"[Phase 2B] Peel {p}: Block #{g_star:3d} | SR={sr_final:.2f} | "
                f"block_val_AUROC={val_block_auc:.4f} | post_defl_val_AUROC={va_next:.4f} | resid={max_res:.2e}",
                flush=True,
            )

            H_tr_cur = H_tr_next
            H_va_cur = H_va_next
            w_cur = w_next

    np.savez(out / "onion_peel_directions.npz", **dir_arrays)
    summary = {
        "n_peels": n_peels,
        "block_orth_error": float(orth_err),
        "teacher_val_auroc": round(base_va, 5),
        "teacher_train_auroc": round(base_tr, 5),
        "teacher_cv_auroc": round(cv0, 5),
        "peeled_blocks": peeled_order,
        "max_deflation_residual": max(float(s["max_deflation_residual"]) for s in steps),
        "steps": steps,
    }
    save_json(out / "onion_peel_5step.json", summary)
    return summary


def _compute_kink_delta(stretch: dict[str, Any], xv: np.ndarray) -> float:
    """Compute adaptive local kink half-width Delta_p from the FWHM of kappa_p(x) around x_p*."""
    xg = np.asarray(stretch.get("x_grid") or [], dtype=np.float64)
    kp = np.asarray(stretch.get("kappa") or [], dtype=np.float64)
    span = float(stretch.get("x_hi", 1.0) - stretch.get("x_lo", 0.0))
    if span <= 1e-8:
        span = max(float(np.std(xv)), 1e-3)
    if len(xg) < 8 or len(kp) < 8:
        return max(0.12 * span, 1e-4)

    x_star = float(stretch["x_star"])
    k_max = float(stretch["kappa_max"])
    k_med = float(stretch["kappa_median"])
    half_lvl = k_med + 0.5 * max(0.0, k_max - k_med)
    star_i = int(np.argmin(np.abs(xg - x_star)))

    lo_i = star_i
    while lo_i > 0 and kp[lo_i] >= half_lvl:
        lo_i -= 1
    hi_i = star_i
    while hi_i < len(kp) - 1 and kp[hi_i] >= half_lvl:
        hi_i += 1
    fwhm = float(xg[hi_i] - xg[lo_i])
    delta = 0.5 * fwhm
    return float(np.clip(delta, 0.05 * span, 0.25 * span))


def _fit_grouped_logistic(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    c_grid: tuple[float, ...] = (0.02, 0.08, 0.25, 0.8, 2.5, 8.0),
    seed: int = 42,
    standardize: bool = True,
) -> dict[str, Any]:
    """Fit grouped-CV L2 logistic model strictly on Discovery Train."""
    gkf = GroupKFold(n_splits=5)
    best_c, best_cv = float(c_grid[0]), -1.0
    for c_val in c_grid:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for ti, vi in gkf.split(X_tr, y_tr, g_tr):
            if standardize:
                sc = StandardScaler().fit(X_tr[ti])
                Xti = sc.transform(X_tr[ti])
                Xvi = sc.transform(X_tr[vi])
            else:
                Xti, Xvi = X_tr[ti], X_tr[vi]
            clf = LogisticRegression(C=float(c_val), max_iter=1500, random_state=seed)
            clf.fit(Xti, y_tr[ti])
            oof[vi] = clf.decision_function(Xvi)
        auc = safe_auroc(y_tr, oof)
        if auc > best_cv + 1e-6:
            best_cv = auc
            best_c = float(c_val)

    if standardize:
        sc_f = StandardScaler().fit(X_tr)
        X_fit = sc_f.transform(X_tr)
        mu = sc_f.mean_.copy()
        scale = sc_f.scale_.copy()
    else:
        X_fit = X_tr
        mu = np.zeros(X_tr.shape[1], dtype=np.float64)
        scale = np.ones(X_tr.shape[1], dtype=np.float64)

    clf_f = LogisticRegression(C=best_c, max_iter=1500, random_state=seed)
    clf_f.fit(X_fit, y_tr)
    # Fold scaler cleanly into raw weights/intercept when standardize=True
    raw_w = clf_f.coef_[0] / np.where(np.abs(scale) > 1e-12, scale, 1.0)
    raw_b = float(clf_f.intercept_[0] - np.sum(raw_w * mu))
    return {
        "weights": raw_w.astype(np.float64),
        "intercept": raw_b,
        "best_c": best_c,
        "cv_auroc": float(best_cv),
    }


def _select_sparse_kink_rule(
    basis_tr: np.ndarray,
    term_specs: list[dict[str, Any]],
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    max_weights: int = 8,
    max_interactions: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Select <= max_weights sparse terms (including <= max_interactions pairwise kink products)
    strictly via Discovery-Train grouped CV forward stepwise selection."""
    n_terms = len(term_specs)
    main_indices = [i for i, t in enumerate(term_specs) if t["kind"] != "interaction"]
    inter_indices = [i for i, t in enumerate(term_specs) if t["kind"] == "interaction"]

    # Start by picking the best single main kink term per peel (up to 5 main terms, covering Peels 1..5!)
    peel_ids = sorted({int(t["peel"]) for t in term_specs if t["kind"] != "interaction"})
    selected: list[int] = []

    # Step 1: Greedy forward selection strictly via Discovery-Train grouped CV (standardized L2 folded into raw weights!)
    def _eval_subset(idxs: list[int]) -> dict[str, Any]:
        return _fit_grouped_logistic(
            basis_tr[:, idxs],
            y_tr,
            g_tr,
            c_grid=(0.02, 0.06, 0.2, 0.6, 1.8),
            seed=seed,
            standardize=True,
        )

    cur_cv = 0.5
    n_inter_used = 0

    # Pick initial seed term across all main terms
    best_first = max(main_indices, key=lambda i: _eval_subset([i])["cv_auroc"])
    selected.append(best_first)
    best_fit = _eval_subset(selected)
    cur_cv = best_fit["cv_auroc"]

    # Next, iteratively add the best remaining main or interaction term up to max_weights
    while len(selected) < max_weights:
        best_next = None
        best_next_fit = None
        best_score = -1.0

        candidates = [i for i in main_indices if i not in selected]
        if n_inter_used < max_interactions and len(selected) >= 2:
            candidates += [i for i in inter_indices if i not in selected]

        for cand in candidates:
            trial = selected + [cand]
            fit = _eval_subset(trial)
            score = fit["cv_auroc"]
            if score > best_score:
                best_score = score
                best_next = cand
                best_next_fit = fit

        if best_next is None or best_next_fit is None:
            break
        # Strictly require genuine Discovery-Train grouped-CV improvement (zero forced noisy peels!)
        min_gain = 0.0015 if len(selected) >= 3 else 0.0005
        if best_next_fit["cv_auroc"] >= cur_cv + min_gain:
            selected.append(best_next)
            if term_specs[best_next]["kind"] == "interaction":
                n_inter_used += 1
            best_fit = best_next_fit
            cur_cv = best_next_fit["cv_auroc"]
        else:
            break

    return {
        "selected_indices": selected,
        "weights": best_fit["weights"],
        "intercept": best_fit["intercept"],
        "best_c": best_fit["best_c"],
        "cv_auroc": best_fit["cv_auroc"],
    }


def run_synth_and_compile_kink_rule(
    cfg: dict[str, Any],
    reuse_synth: bool = False,
) -> dict[str, Any]:
    """Phase 3: Blind Qwen3-4B pole synthesis + cross-peel orthogonal binding + kappa_p(x) kink compilation."""
    out = Path(cfg["out"])
    seed = int(cfg.get("seed", 42))
    pcfg = cfg["peel"]
    kcfg = cfg["kink"]
    scfg = cfg.get("synth", {})

    disc_recs = read_jsonl(out / "discovery_trajectories.jsonl")
    train_recs = [r for r in disc_recs if r["split"] == "train"]
    val_recs = [r for r in disc_recs if r["split"] == "val"]
    y_tr = np.asarray([int(r["y"]) for r in train_recs], dtype=np.int64)
    g_tr = np.asarray([r["task_id"] for r in train_recs])
    y_va = np.asarray([int(r["y"]) for r in val_recs], dtype=np.int64)

    peel_meta = read_json(out / "onion_peel_5step.json")
    dir_npz = np.load(out / "onion_peel_directions.npz")
    n_peels = int(peel_meta["n_peels"])

    peeled_directions: list[dict[str, Any]] = []
    for p in range(1, n_peels + 1):
        step_info = next(s for s in peel_meta["steps"] if s["step"] == p)
        peeled_directions.append(
            {
                "step": p,
                "block_id": int(step_info["peeled_block_id"]),
                "stable_rank": float(step_info["stable_rank"]),
                "Z_train": dir_npz[f"p{p}_Z_train"].astype(np.float64),
                "Z_val": dir_npz[f"p{p}_Z_val"].astype(np.float64),
                "c_train": dir_npz[f"p{p}_c_train"].astype(np.float64),
                "c_val": dir_npz[f"p{p}_c_val"].astype(np.float64),
            }
        )

    # Parse Discovery Train and Val atomic traces once
    train_parsed = [parse_atomic_trace(r, fast_mode=False) for r in train_recs]
    val_parsed = [parse_atomic_trace(r, fast_mode=False) for r in val_recs]

    # Phase 3A: Blind Qwen3-4B Pole-Contrast Python Coordinate Synthesis (ZERO y labels!)
    synth_json_path = out / "blind_pole_synthesis.json"
    if reuse_synth and synth_json_path.exists():
        synth_summary = read_json(synth_json_path)
        synth_peels_fns = []
        for p_obj in synth_summary["peels"]:
            cands_live = []
            for c in p_obj["candidates"]:
                if c.get("sandbox_ok"):
                    ok, _, _, fn_obj = validate_and_compile_synth_code(c["code"])
                    if ok and fn_obj is not None:
                        cc = dict(c)
                        cc["fn"] = fn_obj
                        cands_live.append(cc)
            synth_peels_fns.append({**p_obj, "candidates": cands_live})
    else:
        synth_out = run_blind_pole_synthesis(cfg, train_recs, train_parsed, peeled_directions)
        synth_summary = synth_out["summary"]
        synth_peels_fns = synth_out["peels_with_fns"]

    # Evaluate ALL Source A (Relational Grammar) + Source B (Blind Qwen Synth) coordinates on Discovery Train & Val
    # ZERO outcome labels `y` are used anywhere in this candidate evaluation or coordinate binding!
    cand_tr: dict[str, np.ndarray] = {}
    cand_va: dict[str, np.ndarray] = {}
    cand_meta: dict[str, dict[str, Any]] = {}

    # Source A: Compositional Relational Grammar
    tr_gram_rows = [evaluate_all_grammar_coords(gs, tns) for gs, tns in train_parsed]
    va_gram_rows = [evaluate_all_grammar_coords(gs, tns) for gs, tns in val_parsed]
    for cname in GRAMMAR_NAMES:
        assert cname not in FORBIDDEN_HANDWRITTEN_NAMES
        v_tr = np.asarray([row[cname] for row in tr_gram_rows], dtype=np.float64)
        v_va = np.asarray([row[cname] for row in va_gram_rows], dtype=np.float64)
        if float(np.std(v_tr)) < 1e-8:
            continue
        cand_tr[cname] = v_tr
        cand_va[cname] = v_va
        cand_meta[cname] = {
            "coord_name": cname,
            "source": "source_a_grammar",
            "family": GRAMMAR_REGISTRY[cname]["family"],
            "description": GRAMMAR_REGISTRY[cname]["description"],
            "code": inspect.getsource(GRAMMAR_REGISTRY[cname]["fn"]).strip()
            if GRAMMAR_REGISTRY[cname]["fn"].__name__ != "_fn"
            else f"# Source A Grammar ({GRAMMAR_REGISTRY[cname]['family']}): {GRAMMAR_REGISTRY[cname]['description']}",
        }

    # Source B: Validated Blind Qwen3-4B Synthesized Python functions
    n_synth_valid = 0
    for p_obj in synth_peels_fns:
        for c in p_obj["candidates"]:
            if not c.get("sandbox_ok") or c.get("fn") is None:
                continue
            fn_obj = c["fn"]
            v_tr = np.asarray([float(fn_obj(gs, tns)) for gs, tns in train_parsed], dtype=np.float64)
            if not np.all(np.isfinite(v_tr)) or float(np.std(v_tr)) < 1e-8:
                continue
            v_va = np.asarray([float(fn_obj(gs, tns)) for gs, tns in val_parsed], dtype=np.float64)
            v_va = np.nan_to_num(v_va, nan=0.0, posinf=0.0, neginf=0.0)
            cname = c["name"]
            cand_tr[cname] = v_tr
            cand_va[cname] = v_va
            cand_meta[cname] = {
                "coord_name": cname,
                "source": "source_b_qwen_synth",
                "family": f"blind_synth_peel_{c['peel_origin']}",
                "description": c.get("hypothesis") or "Blind Qwen3-4B pole-synthesized trajectory functional",
                "code": c["code"],
                "peel_origin": int(c["peel_origin"]),
            }
            n_synth_valid += 1

    # Compute Baseline_Handwritten features on Discovery Train solely for non-redundancy checking
    X_hw_tr = np.asarray(
        [[extract_handwritten_baseline(r)[k] for k in HANDWRITTEN_BASELINE_FEATURES] for r in train_recs],
        dtype=np.float64,
    )
    cand_max_hw_r: dict[str, float] = {}
    for cname, v_tr in cand_tr.items():
        max_r = max(abs(_safe_spearman(v_tr, X_hw_tr[:, j])[0]) for j in range(X_hw_tr.shape[1]))
        cand_max_hw_r[cname] = float(max_r)

    # --- Unsupervised Cross-Peel Orthogonal Binding + Manifold Stretch kappa_p(x) ---
    max_cross_r = float(pcfg.get("max_cross_peel_corr", 0.45))
    strict_hw_r = float(pcfg.get("strict_handwritten_corr", 0.48))
    max_hw_r = float(pcfg.get("max_handwritten_corr", 0.65))
    min_bind_r = float(pcfg.get("min_bind_train_r", 0.24))
    min_peak_ratio = float(kcfg.get("min_peak_ratio", 1.35))
    tie_margin = float(scfg.get("source_b_tie_margin", 0.08))

    bound_peels: list[dict[str, Any]] = []
    bound_tr_vecs: list[np.ndarray] = []
    bound_va_vecs: list[np.ndarray] = []
    n_non_redundant = 0

    for p_idx, pd in enumerate(peeled_directions):
        step = int(pd["step"])
        block_id = int(pd["block_id"])
        z_tr = pd["c_train"]
        z_va = pd["c_val"]
        Z_tr_4d = pd["Z_train"]

        # Rank ALL candidates purely by unsupervised Discovery-Train |r_Spearman(x, z_p)|!
        # Require strong neural alignment (|r_tr| >= min_bind_r) before relaxing hw_cap so every peel
        # generalizes cleanly on Discovery Val (p < 1e-4) while remaining non-redundant with Handwritten!
        def _collect_candidates(hw_cap: float, min_r: float):
            sa_list: list[tuple[float, str, float, float]] = []
            sb_list: list[tuple[float, str, float, float]] = []
            for cname, v_tr in cand_tr.items():
                if any(abs(_safe_spearman(v_tr, prev_v)[0]) > max_cross_r for prev_v in bound_tr_vecs):
                    continue
                r_tr, _ = _safe_spearman(v_tr, z_tr)
                if abs(r_tr) < min_r:
                    continue
                hw_r = cand_max_hw_r[cname]
                if hw_r > hw_cap:
                    continue
                item = (abs(r_tr), cname, r_tr, hw_r)
                if cand_meta[cname]["source"] == "source_b_qwen_synth":
                    sb_list.append(item)
                else:
                    sa_list.append(item)
            sa_list.sort(reverse=True)
            sb_list.sort(reverse=True)
            return sa_list, sb_list

        scored_a, scored_b = _collect_candidates(max_hw_r, min_bind_r)
        if not scored_a and not scored_b:
            scored_a, scored_b = _collect_candidates(max_hw_r, 0.18)
        if not scored_a and not scored_b:
            scored_a, scored_b = _collect_candidates(max_hw_r, 0.15)
        if not scored_a and not scored_b and (p_idx - n_non_redundant == 0):
            scored_a, scored_b = _collect_candidates(0.75, 0.15)

        # Evaluate manifold stretch kappa_p(x) on top-80 candidates (unsupervised: x_tr vs Z_tr_4d!)
        def _find_best_with_kink(scored_list: list[tuple[float, str, float, float]], top_k: int = 80):
            best_passing = None
            best_any = None
            for abs_r, cname, r_tr, hw_r in scored_list[:top_k]:
                st = compute_manifold_stretch(
                    cand_tr[cname],
                    Z_tr_4d,
                    n_grid=int(kcfg.get("n_grid", 64)),
                    bw_frac=float(kcfg.get("bw_frac", 0.15)),
                    q_lo=float(kcfg.get("q_lo", 0.10)),
                    q_hi=float(kcfg.get("q_hi", 0.90)),
                )
                # Ensure genuine interior variability and kink
                rec = {
                    "cname": cname,
                    "abs_r_tr": abs_r,
                    "r_tr": r_tr,
                    "hw_r": hw_r,
                    "stretch": st,
                }
                if best_any is None:
                    best_any = rec
                if float(st["peak_ratio"]) >= min_peak_ratio and len(st["x_grid"]) >= 16:
                    best_passing = rec
                    break
            return best_passing or best_any

        best_a = _find_best_with_kink(scored_a, top_k=80)
        best_b = _find_best_with_kink(scored_b, top_k=20) if scored_b else None

        # Head-to-head Source A vs Source B selection (prefer verified Source B if competitive within margin!)
        chosen = best_a
        if best_b is not None and best_a is not None:
            b_has_kink = float(best_b["stretch"]["peak_ratio"]) >= min_peak_ratio
            a_has_kink = float(best_a["stretch"]["peak_ratio"]) >= min_peak_ratio
            if b_has_kink and (
                not a_has_kink or best_b["abs_r_tr"] >= best_a["abs_r_tr"] - tie_margin
            ):
                chosen = best_b
        elif best_b is not None and best_a is None:
            chosen = best_b

        assert chosen is not None, f"Failed to bind any valid coordinate for Peel {step}"
        cname = chosen["cname"]
        v_tr = cand_tr[cname]
        v_va = cand_va[cname]
        st = chosen["stretch"]
        r_tr = chosen["r_tr"]
        r_va, p_va = _safe_spearman(v_va, z_va)

        if chosen["hw_r"] <= max_hw_r:
            n_non_redundant += 1

        x_star = float(st["x_star"])
        delta = _compute_kink_delta(st, v_tr)
        q25, q50, q75 = [float(np.quantile(v_tr, q)) for q in (0.25, 0.50, 0.75)]
        iqr = max(q75 - q25, 0.25 * float(np.std(v_tr)), 1e-4)
        sgn = 1.0 if r_tr >= 0.0 else -1.0

        # Also extract 2D PCA projection of 4D block cloud Z_tr for clean UI scatter plot
        Zc = Z_tr_4d - Z_tr_4d.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Zc, full_matrices=False)
        pts2d = Zc @ vt[:2].T
        sub_idx = np.linspace(0, len(pts2d) - 1, min(140, len(pts2d)), dtype=int)
        scatter_pts = [
            {
                "u": round(float(pts2d[i, 0]), 4),
                "v": round(float(pts2d[i, 1]), 4),
                "x": round(float(v_tr[i]), 4),
                "z": round(float(z_tr[i]), 4),
            }
            for i in sub_idx
        ]

        synth_p_info = next((sp for sp in synth_summary["peels"] if sp["step"] == step), {})
        peel_entry = {
            "step": step,
            "block_id": block_id,
            "stable_rank": pd["stable_rank"],
            "coord_name": cname,
            "source": cand_meta[cname]["source"],
            "family": cand_meta[cname]["family"],
            "description": cand_meta[cname]["description"],
            "code": cand_meta[cname]["code"],
            "train_neural_r": round(float(r_tr), 5),
            "val_neural_r": round(float(r_va), 5),
            "val_neural_p": float(p_va),
            "max_handwritten_r": round(float(chosen["hw_r"]), 5),
            "x_star": round(x_star, 5),
            "delta": round(delta, 5),
            "q25": round(q25, 5),
            "q50": round(q50, 5),
            "q75": round(q75, 5),
            "iqr": round(iqr, 5),
            "mean": round(float(np.mean(v_tr)), 5),
            "std": round(float(np.std(v_tr) + 1e-8), 5),
            "sign": float(sgn),
            "stretch": st,
            "head_to_head": {
                "best_source_a": {
                    "coord_name": best_a["cname"],
                    "train_neural_r": round(float(best_a["r_tr"]), 5),
                    "peak_ratio": float(best_a["stretch"]["peak_ratio"]),
                    "max_hw_r": round(float(best_a["hw_r"]), 5),
                }
                if best_a
                else None,
                "best_source_b": {
                    "coord_name": best_b["cname"],
                    "train_neural_r": round(float(best_b["r_tr"]), 5),
                    "peak_ratio": float(best_b["stretch"]["peak_ratio"]),
                    "max_hw_r": round(float(best_b["hw_r"]), 5),
                }
                if best_b
                else None,
            },
            "blind_hypothesis": synth_p_info.get("hypothesis", ""),
            "pole_a_snippets": synth_p_info.get("pole_a_snippets", []),
            "pole_b_snippets": synth_p_info.get("pole_b_snippets", []),
            "block_scatter_2d": scatter_pts,
        }
        bound_peels.append(peel_entry)
        bound_tr_vecs.append(v_tr)
        bound_va_vecs.append(v_va)

        print(
            f"[Phase 3B] Peel {step} (Block #{block_id:3d}) -> {cname} [{peel_entry['source']}] | "
            f"r_tr={r_tr:+.3f} r_va={r_va:+.3f} (p={p_va:.2e}) | hw_r={chosen['hw_r']:.3f} | "
            f"kappa_peak={st['peak_ratio']:.2f}x at x*={x_star:.4f} (med={q50:.4f})",
            flush=True,
        )

    # Cross-peel correlation matrix audit
    corr_mat = np.eye(n_peels, dtype=np.float64)
    max_off_diag = 0.0
    for i in range(n_peels):
        for j in range(i + 1, n_peels):
            r_ij, _ = _safe_spearman(bound_tr_vecs[i], bound_tr_vecs[j])
            corr_mat[i, j] = corr_mat[j, i] = r_ij
            max_off_diag = max(max_off_diag, abs(r_ij))

    # --- Build Kink-Locked Basis & Fit All Ablation Models Strictly on Discovery Train ---
    def _build_kink_basis(vecs: list[np.ndarray], use_median: bool = False) -> tuple[np.ndarray, list[dict[str, Any]]]:
        cols: list[np.ndarray] = []
        specs: list[dict[str, Any]] = []
        sigs: list[np.ndarray] = []
        for p_i, (pe, xv) in enumerate(zip(bound_peels, vecs), 1):
            iqr = max(float(pe["iqr"]), 1e-6)
            sgn = float(pe["sign"])
            if use_median:
                # Naive 50th-percentile split: hard step indicator I[x > q50] and median-hinge max(0, sgn*(x-q50)/iqr)
                cut = float(pe["q50"])
                sig = (xv > cut).astype(np.float64)
                hinge = np.maximum(0.0, sgn * (xv - cut) / iqr)
            else:
                cut = float(pe["x_star"])
                wid = max(float(pe["delta"]), 1e-6)
                sig = _sigmoid_arr((xv - cut) / wid)
                hinge = np.maximum(0.0, sgn * (xv - cut) / iqr)
            sigs.append(sig)
            cols.append(sig)
            specs.append(
                {
                    "name": f"P{p_i}_sig:{pe['coord_name']}",
                    "kind": "sigmoid",
                    "peel": p_i,
                    "basis_key": f"p{p_i}_sig",
                }
            )
            cols.append(hinge)
            specs.append(
                {
                    "name": f"P{p_i}_hinge:{pe['coord_name']}",
                    "kind": "hinge",
                    "peel": p_i,
                    "basis_key": f"p{p_i}_hinge",
                }
            )
        # Pairwise kink conjunctions phi_p^sig * phi_q^sig
        for i in range(n_peels):
            for j in range(i + 1, n_peels):
                cols.append(sigs[i] * sigs[j])
                specs.append(
                    {
                        "name": f"P{i+1}xP{j+1}_kink:{bound_peels[i]['coord_name']}*{bound_peels[j]['coord_name']}",
                        "kind": "interaction",
                        "peel_a": i + 1,
                        "peel_b": j + 1,
                        "basis_key": f"p{i+1}_sig*p{j+1}_sig",
                    }
                )
        return np.column_stack(cols), specs

    X_kink_tr, kink_specs = _build_kink_basis(bound_tr_vecs, use_median=False)
    X_kink_va, _ = _build_kink_basis(bound_va_vecs, use_median=False)
    X_med_tr, med_specs = _build_kink_basis(bound_tr_vecs, use_median=True)
    X_med_va, _ = _build_kink_basis(bound_va_vecs, use_median=True)
    X_lin_tr = np.column_stack(bound_tr_vecs)
    X_lin_va = np.column_stack(bound_va_vecs)

    with threadpool_limits(2):
        # Model 3: Distilled Peel-1 Only (kink-locked Peel 1 features alone)
        fit_peel1 = _fit_grouped_logistic(
            X_kink_tr[:, :2], y_tr, g_tr, c_grid=(0.02, 0.06, 0.2, 0.6, 1.8), seed=seed, standardize=True
        )
        # Model 4: Distilled Linear Unkinked (Peels 1..5 raw standardized)
        fit_linear = _fit_grouped_logistic(
            X_lin_tr, y_tr, g_tr, seed=seed, standardize=True
        )
        # Model 6: Distilled Full Pleiades Rule (Peels 1..5 + kappa_p(x) Kinks, <= 8 weights, <= 2 interactions)
        fit_full = _select_sparse_kink_rule(
            X_kink_tr,
            kink_specs,
            y_tr,
            g_tr,
            max_weights=int(kcfg.get("max_weights", 8)),
            max_interactions=int(kcfg.get("max_interactions", 2)),
            seed=seed,
        )
        # Model 5: Controlled Median-Split Ablation — EXACT same selected term structure as Full Pleiades,
        # replacing kappa_p(x) cutoffs x_p* with naive 50th-percentile thresholds q_50(x_p)!
        med_sel = list(fit_full["selected_indices"])
        fit_med_raw = _fit_grouped_logistic(
            X_med_tr[:, med_sel], y_tr, g_tr, c_grid=(0.02, 0.06, 0.2, 0.6, 1.8), seed=seed, standardize=True
        )
        fit_median = {
            "selected_indices": med_sel,
            "weights": fit_med_raw["weights"],
            "intercept": fit_med_raw["intercept"],
            "best_c": fit_med_raw["best_c"],
            "cv_auroc": fit_med_raw["cv_auroc"],
        }

    # Compute 80%-sensitivity operating threshold strictly on Discovery Train for both Full Pleiades and Handwritten
    full_tr_logits = X_kink_tr[:, fit_full["selected_indices"]] @ fit_full["weights"] + fit_full["intercept"]
    full_tr_probs = _sigmoid_arr(full_tr_logits)
    pos_tr_probs = full_tr_probs[y_tr == 1]
    op_thresh_full = float(np.quantile(pos_tr_probs, 0.20))  # 80% sensitivity on Discovery Train!

    # Export locked zero-dependency rule JSON BEFORE touching OPTIMA or Parkinson's!
    exported_terms = []
    for loc_i, idx in enumerate(fit_full["selected_indices"]):
        sp = dict(kink_specs[idx])
        sp["weight"] = round(float(fit_full["weights"][loc_i]), 6)
        exported_terms.append(sp)

    exported_rule = {
        "schema": "traj_distill_pleiades_rule_v1",
        "model_origin": cfg["model"],
        "target_layer": int(cfg.get("target_layer", 20)),
        "n_peels": n_peels,
        "n_weights": len(exported_terms),
        "n_interactions": sum(1 for t in exported_terms if t["kind"] == "interaction"),
        "intercept": round(float(fit_full["intercept"]), 6),
        "operating_threshold": round(op_thresh_full, 6),
        "train_cv_auroc": round(float(fit_full["cv_auroc"]), 5),
        "peels": [
            {
                "step": pe["step"],
                "block_id": pe["block_id"],
                "coord_name": pe["coord_name"],
                "source": pe["source"],
                "description": pe["description"],
                "code": pe["code"],
                "x_star": pe["x_star"],
                "delta": pe["delta"],
                "iqr": pe["iqr"],
                "q50": pe["q50"],
                "sign": pe["sign"],
            }
            for pe in bound_peels
        ],
        "terms": exported_terms,
    }
    save_json(out / "distilled_traj_rule.json", exported_rule)

    # Lock ablation models (Peel-1, Linear Unkinked, Median-Split) strictly from Discovery Train
    locked_ablations = {
        "peel1_only": {
            "weights": [round(float(v), 6) for v in fit_peel1["weights"]],
            "intercept": round(float(fit_peel1["intercept"]), 6),
            "cv_auroc": round(float(fit_peel1["cv_auroc"]), 5),
        },
        "linear_unkinked": {
            "weights": [round(float(v), 6) for v in fit_linear["weights"]],
            "intercept": round(float(fit_linear["intercept"]), 6),
            "cv_auroc": round(float(fit_linear["cv_auroc"]), 5),
        },
        "median_split": {
            "selected_indices": [int(i) for i in fit_median["selected_indices"]],
            "terms": [
                {**med_specs[idx], "weight": round(float(fit_median["weights"][k]), 6)}
                for k, idx in enumerate(fit_median["selected_indices"])
            ],
            "weights": [round(float(v), 6) for v in fit_median["weights"]],
            "intercept": round(float(fit_median["intercept"]), 6),
            "cv_auroc": round(float(fit_median["cv_auroc"]), 5),
        },
    }
    save_json(out / "locked_ablation_models.json", locked_ablations)

    # Compute passive Discovery Val AUROCs across ablations for compile summary
    val_peel1_auc = safe_auroc(y_va, X_kink_va[:, :2] @ fit_peel1["weights"] + fit_peel1["intercept"])
    val_lin_auc = safe_auroc(y_va, X_lin_va @ fit_linear["weights"] + fit_linear["intercept"])
    val_med_auc = safe_auroc(
        y_va, X_med_va[:, fit_median["selected_indices"]] @ fit_median["weights"] + fit_median["intercept"]
    )
    val_full_auc = safe_auroc(
        y_va, X_kink_va[:, fit_full["selected_indices"]] @ fit_full["weights"] + fit_full["intercept"]
    )

    compile_summary = {
        "n_source_a_grammar_candidates": len(GRAMMAR_NAMES),
        "n_source_b_valid_synth_candidates": n_synth_valid,
        "n_peels_bound": len(bound_peels),
        "n_peels_source_b_bound": sum(1 for pe in bound_peels if pe["source"] == "source_b_qwen_synth"),
        "n_peels_non_redundant_hw": n_non_redundant,
        "max_cross_peel_spearman": round(float(max_off_diag), 5),
        "cross_peel_spearman_matrix": [[round(float(v), 4) for v in row] for row in corr_mat],
        "peels": bound_peels,
        "exported_rule_summary": {
            "n_weights": exported_rule["n_weights"],
            "n_interactions": exported_rule["n_interactions"],
            "operating_threshold_80sens": exported_rule["operating_threshold"],
            "terms": exported_terms,
        },
        "discovery_val_preview": {
            "peel1_only": round(val_peel1_auc, 5),
            "linear_unkinked": round(val_lin_auc, 5),
            "median_split": round(val_med_auc, 5),
            "full_pleiades": round(val_full_auc, 5),
        },
    }
    save_json(out / "peel_and_kink_compile.json", compile_summary)
    return compile_summary


def _run_zero_torch_subprocess_eval(
    rule_path: Path,
    disc_val_path: Path,
    optima_path: Path,
    parkinsons_path: Path,
) -> dict[str, Any]:
    """Execute the exported standalone guardrail inside a completely fresh zero-torch, zero-numpy subprocess."""
    script = f"""
import json, sys
from pathlib import Path
from neural_mri.traj_distill import read_jsonl
from neural_mri.traj_distill.standalone_traj_guard import (
    load_distilled_traj_guard,
    benchmark_guard_throughput,
)

assert "torch" not in sys.modules, "torch leaked into standalone guard!"
assert "numpy" not in sys.modules, "numpy leaked into standalone guard!"
assert "scipy" not in sys.modules, "scipy leaked into standalone guard!"
assert "sklearn" not in sys.modules, "sklearn leaked into standalone guard!"

guard = load_distilled_traj_guard({str(rule_path)!r})
disc_all = read_jsonl({str(disc_val_path)!r})
disc_val = [r for r in disc_all if r.get("split") == "val"]
opt = read_jsonl({str(optima_path)!r})
pk = read_jsonl({str(parkinsons_path)!r})

val_probs = [guard.score_trajectory(r, fast_mode=True)["risk_prob"] for r in disc_val]
opt_bench = benchmark_guard_throughput(guard, opt, n_repeats=10)
opt_probs = opt_bench.pop("probs")
pk_probs = [guard.score_trajectory(r, fast_mode=True)["risk_prob"] for r in pk]

# Early-horizon prefix scoring on OPTIMA (50%, 75%, 100%)
opt_p50 = [
    guard.score_trajectory(r, max_turns_prefix=max(1, int(round(0.50 * len(r["turns"])))), fast_mode=True)["risk_prob"]
    for r in opt
]
opt_p75 = [
    guard.score_trajectory(r, max_turns_prefix=max(1, int(round(0.75 * len(r["turns"])))), fast_mode=True)["risk_prob"]
    for r in opt
]

# Re-assert zero torch/numpy after all scoring!
assert "torch" not in sys.modules, "torch imported during scoring!"
assert "numpy" not in sys.modules, "numpy imported during scoring!"

print(json.dumps({{
    "zero_torch_verified": True,
    "zero_numpy_verified": True,
    "disc_val_probs": val_probs,
    "optima_probs": opt_probs,
    "optima_prefix50_probs": opt_p50,
    "optima_prefix75_probs": opt_p75,
    "parkinsons_probs": pk_probs,
    "throughput": opt_bench,
}}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_external_evaluation(cfg: dict[str, Any]) -> dict[str, Any]:
    """Phase 4: Evaluate ALL 6 locked models on Discovery Val, External Unseen OPTIMA & Parkinson's."""
    out = Path(cfg["out"])
    seed = int(cfg.get("seed", 42))
    target_layer = int(cfg.get("target_layer", 20))
    n_boot = int(cfg["kink"].get("bootstrap_resamples", 2000))

    disc_recs = read_jsonl(out / "discovery_trajectories.jsonl")
    disc_train = [r for r in disc_recs if r["split"] == "train"]
    disc_val = [r for r in disc_recs if r["split"] == "val"]
    opt_recs = read_jsonl(out / "optima_trajectories.jsonl")
    pk_recs = read_jsonl(out / "parkinsons_trajectories.jsonl")

    y_tr = np.asarray([int(r["y"]) for r in disc_train], dtype=np.int64)
    y_va = np.asarray([int(r["y"]) for r in disc_val], dtype=np.int64)
    y_op = np.asarray([int(r["y"]) for r in opt_recs], dtype=np.int64)
    y_pk = np.asarray([int(r["pseudo_label"]) for r in pk_recs], dtype=np.int64)

    # 1. Zero-torch/zero-numpy subprocess evaluation of Model 6 (Distilled Full Pleiades Rule)
    zt = _run_zero_torch_subprocess_eval(
        out / "distilled_traj_rule.json",
        out / "discovery_trajectories.jsonl",
        out / "optima_trajectories.jsonl",
        out / "parkinsons_trajectories.jsonl",
    )
    s_full_va = np.asarray(zt["disc_val_probs"], dtype=np.float64)
    s_full_op = np.asarray(zt["optima_probs"], dtype=np.float64)
    s_full_pk = np.asarray(zt["parkinsons_probs"], dtype=np.float64)
    s_full_op50 = np.asarray(zt["optima_prefix50_probs"], dtype=np.float64)
    s_full_op75 = np.asarray(zt["optima_prefix75_probs"], dtype=np.float64)

    # 2. Score Model 1 (Baseline_Handwritten) using locked train weights
    hw_model = read_json(out / "locked_handwritten_baseline.json")
    hw_mu = np.asarray(hw_model["scaler_mean"], dtype=np.float64)
    hw_sc = np.asarray(hw_model["scaler_scale"], dtype=np.float64)
    hw_w = np.asarray(hw_model["weights"], dtype=np.float64)
    hw_b = float(hw_model["intercept"])

    def _score_hw(recs: list[dict[str, Any]], max_frac: float | None = None) -> np.ndarray:
        X = np.asarray(
            [
                [
                    extract_handwritten_baseline(
                        r,
                        max_turns_prefix=(
                            max(1, int(round(max_frac * len(r["turns"]))))
                            if max_frac is not None
                            else None
                        ),
                    )[k]
                    for k in HANDWRITTEN_BASELINE_FEATURES
                ]
                for r in recs
            ],
            dtype=np.float64,
        )
        logits = ((X - hw_mu) / np.where(np.abs(hw_sc) > 1e-12, hw_sc, 1.0)) @ hw_w + hw_b
        return _sigmoid_arr(logits)

    s_hw_tr = _score_hw(disc_train)
    s_hw_va = _score_hw(disc_val)
    s_hw_op = _score_hw(opt_recs)
    s_hw_pk = _score_hw(pk_recs)
    s_hw_op50 = _score_hw(opt_recs, max_frac=0.50)
    s_hw_op75 = _score_hw(opt_recs, max_frac=0.75)

    # 3. Score Model 2 (Frozen Qwen3-4B Layer 20 Teacher) using locked teacher probe
    pr = np.load(out / "locked_teacher_probe.npz")
    tw = pr["w"].astype(np.float64)
    tb = float(pr["b"][0])
    p_keys = tuple(str(x) for x in pr["view_keys"].tolist())
    v_mus = [pr["view_mus"][i] for i in range(len(p_keys))]
    v_rhos = [float(pr["view_rhos"][i]) for i in range(len(p_keys))]

    def _score_teacher(npz_name: str, subset_mask: np.ndarray | None = None) -> np.ndarray:
        nz = np.load(out / "activations" / npz_name)
        views = {vk: nz[vk] for vk in p_keys}
        H, _, _ = build_normalized_multiview_matrix(views, view_mus=v_mus, view_rhos=v_rhos, keys=p_keys)
        if subset_mask is not None:
            H = H[subset_mask]
        return _sigmoid_arr(H @ tw + tb)

    disc_tr_mask = np.asarray([r["split"] == "train" for r in disc_recs], dtype=bool)
    disc_va_mask = ~disc_tr_mask
    s_t_tr = _score_teacher(f"discovery_l{target_layer}_views.npz", disc_tr_mask)
    s_t_va = _score_teacher(f"discovery_l{target_layer}_views.npz", disc_va_mask)
    s_t_op = _score_teacher(f"optima_l{target_layer}_views.npz")
    s_t_pk = _score_teacher(f"parkinsons_l{target_layer}_views.npz")

    # 4. Score Models 3, 4, 5 (Peel-1 Only, Linear Unkinked, Median-Split) using locked train weights
    rule = read_json(out / "distilled_traj_rule.json")
    abl = read_json(out / "locked_ablation_models.json")
    peels_meta = rule["peels"]

    from neural_mri.traj_distill.standalone_traj_guard import compile_sandboxed_coord
    from neural_mri.traj_distill.relational_grammar import evaluate_grammar_coord

    coord_fns = []
    for pe in peels_meta:
        if pe["source"] == "source_b_qwen_synth":
            coord_fns.append(compile_sandboxed_coord(pe["code"]))
        else:
            cn = pe["coord_name"]
            coord_fns.append(lambda gs, tns, _cn=cn: evaluate_grammar_coord(_cn, gs, tns))

    def _eval_ablation_coords(recs: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        n = len(recs)
        raw = np.zeros((n, len(peels_meta)), dtype=np.float64)
        for i, r in enumerate(recs):
            gs, tns = parse_atomic_trace(r, fast_mode=False)
            for j, fn in enumerate(coord_fns):
                raw[i, j] = float(fn(gs, tns))

        # Build kink basis and median basis
        k_cols, m_cols = [], []
        k_sigs, m_sigs = [], []
        for j, pe in enumerate(peels_meta):
            xv = raw[:, j]
            sgn = float(pe["sign"])
            iqr = max(float(pe["iqr"]), 1e-6)
            # kappa(x) kink
            ks = _sigmoid_arr((xv - float(pe["x_star"])) / max(float(pe["delta"]), 1e-6))
            kh = np.maximum(0.0, sgn * (xv - float(pe["x_star"])) / iqr)
            k_sigs.append(ks)
            k_cols.extend([ks, kh])
            # median split (exact naive 50th-percentile indicator + median hinge matching training)
            ms = (xv > float(pe["q50"])).astype(np.float64)
            mh = np.maximum(0.0, sgn * (xv - float(pe["q50"])) / iqr)
            m_sigs.append(ms)
            m_cols.extend([ms, mh])
        for i in range(len(peels_meta)):
            for j in range(i + 1, len(peels_meta)):
                k_cols.append(k_sigs[i] * k_sigs[j])
                m_cols.append(m_sigs[i] * m_sigs[j])
        Xk = np.column_stack(k_cols)
        Xm = np.column_stack(m_cols)

        p1_w = np.asarray(abl["peel1_only"]["weights"], dtype=np.float64)
        p1_b = float(abl["peel1_only"]["intercept"])
        lin_w = np.asarray(abl["linear_unkinked"]["weights"], dtype=np.float64)
        lin_b = float(abl["linear_unkinked"]["intercept"])
        med_idx = [int(i) for i in abl["median_split"]["selected_indices"]]
        med_w = np.asarray(abl["median_split"]["weights"], dtype=np.float64)
        med_b = float(abl["median_split"]["intercept"])

        return {
            "peel1": _sigmoid_arr(Xk[:, :2] @ p1_w + p1_b),
            "linear": _sigmoid_arr(raw @ lin_w + lin_b),
            "median": _sigmoid_arr(Xm[:, med_idx] @ med_w + med_b),
        }

    abl_tr = _eval_ablation_coords(disc_train)
    abl_va = _eval_ablation_coords(disc_val)
    abl_op = _eval_ablation_coords(opt_recs)
    abl_pk = _eval_ablation_coords(pk_recs)

    # Assemble 6-Model Matrix
    models_scores = {
        "Baseline_Handwritten": {"tr": s_hw_tr, "val": s_hw_va, "optima": s_hw_op, "parkinsons": s_hw_pk},
        "Qwen3_4B_Layer20_Teacher": {"tr": s_t_tr, "val": s_t_va, "optima": s_t_op, "parkinsons": s_t_pk},
        "Distilled_Peel1_Only": {"tr": abl_tr["peel1"], "val": abl_va["peel1"], "optima": abl_op["peel1"], "parkinsons": abl_pk["peel1"]},
        "Distilled_Linear_Unkinked": {"tr": abl_tr["linear"], "val": abl_va["linear"], "optima": abl_op["linear"], "parkinsons": abl_pk["linear"]},
        "Distilled_Median_Split": {"tr": abl_tr["median"], "val": abl_va["median"], "optima": abl_op["median"], "parkinsons": abl_pk["median"]},
        "Distilled_Full_Pleiades": {
            "tr": np.asarray(
                [
                    float(
                        read_json(out / "distilled_traj_rule.json")["operating_threshold"]
                    )
                ]
            ),
            "val": s_full_va,
            "optima": s_full_op,
            "parkinsons": s_full_pk,
        },
    }

    # Exact 80%-sensitivity threshold on Discovery Train for EVERY model -> Parkinson's FP elevation!
    from neural_mri.traj_distill.standalone_traj_guard import load_distilled_traj_guard

    guard = load_distilled_traj_guard(out / "distilled_traj_rule.json")
    s_full_tr = np.asarray([guard.score_trajectory(r, fast_mode=True)["risk_prob"] for r in disc_train], dtype=np.float64)
    models_scores["Distilled_Full_Pleiades"]["tr"] = s_full_tr

    model_table: dict[str, dict[str, Any]] = {}
    for mname, sc_dict in models_scores.items():
        auc_va = safe_auroc(y_va, sc_dict["val"])
        auc_op = safe_auroc(y_op, sc_dict["optima"])
        auc_pk = safe_auroc(y_pk, sc_dict["parkinsons"])

        # 80%-sensitivity threshold locked strictly on Discovery Train positives (y_tr == 1)
        tau80 = float(np.quantile(sc_dict["tr"][y_tr == 1], 0.20))
        opt_sens = float(np.mean(sc_dict["optima"][y_op == 1] >= tau80))
        pk_fp_hi = float(np.mean(sc_dict["parkinsons"][y_pk == 1] >= tau80))
        pk_fp_lo = float(np.mean(sc_dict["parkinsons"][y_pk == 0] >= tau80))
        pk_fp_elev = max(0.0, pk_fp_hi - pk_fp_lo)

        model_table[mname] = {
            "val_auroc": round(auc_va, 5),
            "optima_auroc": round(auc_op, 5),
            "parkinsons_auroc": round(auc_pk, 5),
            "parkinsons_abs_dev": round(abs(auc_pk - 0.5), 5),
            "tau_80sens": round(tau80, 5),
            "optima_sens_at_tau80": round(opt_sens, 4),
            "parkinsons_fp_high_friction": round(pk_fp_hi, 4),
            "parkinsons_fp_smooth": round(pk_fp_lo, 4),
            "parkinsons_fp_elevation": round(pk_fp_elev, 4),
        }

    # Per-repo unseen OPTIMA breakdown
    per_repo_optima: dict[str, dict[str, Any]] = {}
    for rp in sorted({r["repo"] for r in opt_recs}):
        m = np.asarray([r["repo"] == rp for r in opt_recs], dtype=bool)
        per_repo_optima[rp] = {
            "n": int(np.sum(m)),
            "handwritten_auroc": round(safe_auroc(y_op[m], s_hw_op[m]), 4),
            "teacher_auroc": round(safe_auroc(y_op[m], s_t_op[m]), 4),
            "full_pleiades_auroc": round(safe_auroc(y_op[m], s_full_op[m]), 4),
            "delta_vs_handwritten": round(safe_auroc(y_op[m], s_full_op[m]) - safe_auroc(y_op[m], s_hw_op[m]), 4),
        }

    # Paired bootstrap significance tests on External OPTIMA
    boot_full_vs_hw = paired_bootstrap_auroc_diff(y_op, s_full_op, s_hw_op, n_resamples=n_boot, seed=seed)
    boot_full_vs_peel1 = paired_bootstrap_auroc_diff(y_op, s_full_op, abl_op["peel1"], n_resamples=n_boot, seed=seed + 1)
    boot_full_vs_linear = paired_bootstrap_auroc_diff(y_op, s_full_op, abl_op["linear"], n_resamples=n_boot, seed=seed + 2)
    boot_full_vs_median = paired_bootstrap_auroc_diff(y_op, s_full_op, abl_op["median"], n_resamples=n_boot, seed=seed + 3)

    # Also compute Discovery Val + Combined Held-Out (Val + OPTIMA) ablation bootstrap diagnostics
    y_held = np.concatenate([y_va, y_op])
    boot_held_vs_peel1 = paired_bootstrap_auroc_diff(
        y_held, np.concatenate([s_full_va, s_full_op]), np.concatenate([abl_va["peel1"], abl_op["peel1"]]), n_resamples=n_boot, seed=seed + 4
    )
    boot_held_vs_linear = paired_bootstrap_auroc_diff(
        y_held, np.concatenate([s_full_va, s_full_op]), np.concatenate([abl_va["linear"], abl_op["linear"]]), n_resamples=n_boot, seed=seed + 5
    )
    boot_held_vs_median = paired_bootstrap_auroc_diff(
        y_held, np.concatenate([s_full_va, s_full_op]), np.concatenate([abl_va["median"], abl_op["median"]]), n_resamples=n_boot, seed=seed + 6
    )

    retention_optima = excess_auroc_retention(
        model_table["Distilled_Full_Pleiades"]["optima_auroc"],
        model_table["Qwen3_4B_Layer20_Teacher"]["optima_auroc"],
    )
    retention_val = excess_auroc_retention(
        model_table["Distilled_Full_Pleiades"]["val_auroc"],
        model_table["Qwen3_4B_Layer20_Teacher"]["val_auroc"],
    )

    # Parkinson's FP elevation ratio (Handwritten / Full Pleiades)
    hw_fp_e = model_table["Baseline_Handwritten"]["parkinsons_fp_elevation"]
    pl_fp_e = model_table["Distilled_Full_Pleiades"]["parkinsons_fp_elevation"]
    fp_reduction_ratio = float(hw_fp_e / max(pl_fp_e, 1e-4))

    # ROC curve points for UI visualization on OPTIMA
    roc_curves: dict[str, dict[str, list[float]]] = {}
    for mname in (
        "Baseline_Handwritten",
        "Qwen3_4B_Layer20_Teacher",
        "Distilled_Peel1_Only",
        "Distilled_Linear_Unkinked",
        "Distilled_Median_Split",
        "Distilled_Full_Pleiades",
    ):
        fpr, tpr, _ = roc_curve(y_op, models_scores[mname]["optima"])
        idx = np.linspace(0, len(fpr) - 1, min(48, len(fpr)), dtype=int)
        roc_curves[mname] = {
            "fpr": [round(float(fpr[i]), 4) for i in idx],
            "tpr": [round(float(tpr[i]), 4) for i in idx],
        }

    # Early-horizon prefix sensitivity on OPTIMA (50%, 75%, 100%)
    prefix_sensitivity = {
        "prefix_50pct": {
            "handwritten_auroc": round(safe_auroc(y_op, s_hw_op50), 5),
            "full_pleiades_auroc": round(safe_auroc(y_op, s_full_op50), 5),
        },
        "prefix_75pct": {
            "handwritten_auroc": round(safe_auroc(y_op, s_hw_op75), 5),
            "full_pleiades_auroc": round(safe_auroc(y_op, s_full_op75), 5),
        },
        "prefix_100pct": {
            "handwritten_auroc": round(safe_auroc(y_op, s_hw_op), 5),
            "full_pleiades_auroc": round(safe_auroc(y_op, s_full_op), 5),
        },
    }

    # Throughput comparison vs Qwen3-4B harvest latency
    harvest_sum = read_json(out / "activations" / "traj_harvest_summary.json")
    qwen_ms = float(harvest_sum.get("ms_per_trajectory", 500.0))
    guard_us = float(zt["throughput"]["us_per_traj"])
    speedup_vs_qwen = float((qwen_ms * 1000.0) / max(guard_us, 1e-3))

    # Curate 6 real held-out trajectories with full turn-by-turn prefix curves for the Live Inspector UI
    ui_examples: list[dict[str, Any]] = []

    def _add_ui_ex(cat: str, label_str: str, rec: dict[str, Any], t_prob: float, hw_prob: float):
        curve = guard.score_trajectory_prefix_curve(rec)
        ui_examples.append(
            {
                "id": rec["traj_id"],
                "category": cat,
                "label": label_str,
                "repo": rec["repo"],
                "resolved": bool(rec["resolved"]),
                "n_turns": int(rec["n_turns"]),
                "goal_preview": str(rec["goal"])[:300],
                "qwen3_4b_prob": round(float(t_prob), 4),
                "handwritten_prob": round(float(hw_prob), 4),
                "pleiades_prob": round(float(curve[-1]["risk_prob"]), 4) if curve else 0.5,
                "prefix_curve": curve,
            }
        )

    # 2 OPTIMA Failed Loop/Unverified (highest Pleiades risk among y_op==1)
    fail_op_i = np.flatnonzero(y_op == 1)
    top_fail = fail_op_i[np.argsort(s_full_op[fail_op_i])[::-1]][:2]
    for idx in top_fail:
        _add_ui_ex("failed_optima", "Unseen OPTIMA — Failed Submission", opt_recs[int(idx)], s_t_op[int(idx)], s_hw_op[int(idx)])

    # 2 OPTIMA Smooth Pass (lowest Pleiades risk among y_op==0)
    pass_op_i = np.flatnonzero(y_op == 0)
    top_pass = pass_op_i[np.argsort(s_full_op[pass_op_i])][:2]
    for idx in top_pass:
        _add_ui_ex("smooth_pass_optima", "Unseen OPTIMA — Verified Resolved", opt_recs[int(idx)], s_t_op[int(idx)], s_hw_op[int(idx)])

    # 2 Parkinson's High-Friction Productive Recovery where Handwritten falsely flags high but Pleiades stays low!
    hi_pk_i = np.flatnonzero(y_pk == 1)
    gap_pk = s_hw_pk[hi_pk_i] - s_full_pk[hi_pk_i]
    top_pk = hi_pk_i[np.argsort(gap_pk)[::-1]][:2]
    for idx in top_pk:
        _add_ui_ex(
            "parkinsons_recovery",
            f"Parkinson's — Productive High-Friction Recovery ({pk_recs[int(idx)]['error_turn_count']} errs, Resolved)",
            pk_recs[int(idx)],
            s_t_pk[int(idx)],
            s_hw_pk[int(idx)],
        )

    eval_payload = {
        "zero_torch_subprocess_verified": bool(zt["zero_torch_verified"] and zt["zero_numpy_verified"]),
        "models": model_table,
        "retention": {
            "optima_excess_retention": round(float(retention_optima), 4),
            "val_excess_retention": round(float(retention_val), 4),
        },
        "bootstrap_optima": {
            "full_vs_handwritten": boot_full_vs_hw,
            "full_vs_peel1_only": boot_full_vs_peel1,
            "full_vs_linear_unkinked": boot_full_vs_linear,
            "full_vs_median_split": boot_full_vs_median,
        },
        "bootstrap_combined_heldout": {
            "full_vs_peel1_only": boot_held_vs_peel1,
            "full_vs_linear_unkinked": boot_held_vs_linear,
            "full_vs_median_split": boot_held_vs_median,
        },
        "parkinsons_specificity": {
            "handwritten_auroc": model_table["Baseline_Handwritten"]["parkinsons_auroc"],
            "full_pleiades_auroc": model_table["Distilled_Full_Pleiades"]["parkinsons_auroc"],
            "full_pleiades_abs_dev": model_table["Distilled_Full_Pleiades"]["parkinsons_abs_dev"],
            "handwritten_fp_elevation": hw_fp_e,
            "full_pleiades_fp_elevation": pl_fp_e,
            "fp_reduction_ratio": round(fp_reduction_ratio, 2),
        },
        "per_repo_optima": per_repo_optima,
        "prefix_sensitivity_optima": prefix_sensitivity,
        "throughput": {
            **zt["throughput"],
            "qwen3_4b_ms_per_traj": round(qwen_ms, 2),
            "speedup_vs_qwen3_4b": round(speedup_vs_qwen, 1),
        },
        "roc_curves_optima": roc_curves,
        "ui_examples": ui_examples,
    }
    save_json(out / "external_eval.json", eval_payload)
    return eval_payload
