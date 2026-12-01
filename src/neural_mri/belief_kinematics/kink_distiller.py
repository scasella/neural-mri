"""Phase 3: Unsupervised Cross-Model Coordinate Binding, kappa_p(x) Kink Locking & Zero-AI Compilation.

Strict anti-leakage protocol:
  - Coordinate binding (Peels 1..5 -> Discourse-Kinematic Grammar) uses ZERO Delta labels
    (strictly unlabeled Discovery-Train consensus block scores & 4D projections).
  - kappa_p(x) Manifold Capacity Stretch kinks x_p* are locked strictly on unlabeled Discovery-Train.
  - Sparse <= 8-weight pairwise rule compilation + all ablation models are fit strictly via
    5-fold CV on Discovery-Train Same-OP pairs (zero Val, OPTIMA, or Parkinson's peeking!).
  - External evaluation on Discovery Val, strictly unseen OPTIMA, and Parkinson's A/B runs
    inside an isolated ZERO-PyTorch, ZERO-NumPy subprocess verifying `standalone_persuasion_rule.py`.
"""

from __future__ import annotations

import argparse
import gc
import itertools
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
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from neural_mri.belief_kinematics import (
    PhaseMemoryProfiler,
    load_config,
    read_json,
    read_jsonl,
    save_json,
)
from neural_mri.belief_kinematics.kinematic_grammar import (
    KINEMATIC_FEATURE_NAMES,
    TAN2016_BASELINE_FEATURES,
    extract_kinematic_features,
    extract_peel0_confounds,
    extract_tan2016_baseline,
)
from neural_mri.belief_kinematics.peel_and_laws import paired_win_rate, unpaired_auroc
from neural_mri.belief_kinematics.platonic_bsf import get_split_trajectory_ids


def _paired_diff_bootstrap_p(
    wins_a: np.ndarray,
    wins_b: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> tuple[float, float, list[float]]:
    """Paired bootstrap test for delta_wr = WR(model_a) - WR(model_b) on identical Same-OP pairs."""
    wa = np.asarray(wins_a, dtype=np.float64)
    wb = np.asarray(wins_b, dtype=np.float64)
    diff = wa - wb
    obs = float(np.mean(diff))
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = np.mean(diff[idx], axis=1)
    # One-sided / two-sided exact bootstrap p-value
    p_one = float((np.sum(boot <= 0.0) + 1.0) / (n_boot + 1.0)) if obs >= 0 else float((np.sum(boot >= 0.0) + 1.0) / (n_boot + 1.0))
    p_two = min(1.0, 2.0 * p_one)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return obs, p_two, [round(float(lo), 4), round(float(hi), 4)]


def _pair_win_indicators(scores: np.ndarray, pair_idx: np.ndarray) -> np.ndarray:
    d = scores[pair_idx[:, 0]] - scores[pair_idx[:, 1]]
    return np.where(d > 0.0, 1.0, np.where(d == 0.0, 0.5, 0.0))


def compute_manifold_stretch_kappa(
    x_train: np.ndarray,
    Z_a_train: np.ndarray,
    Z_b_train: np.ndarray | None = None,
    *,
    n_grid: int = 64,
    bw_frac: float = 0.20,
    q_lo: float = 0.10,
    q_hi: float = 0.90,
) -> dict[str, Any]:
    """Compute zero-boundary-bias local-linear Manifold Capacity Stretch kappa_p(x) across both models."""
    x = np.asarray(x_train, dtype=np.float64)
    lo = float(np.quantile(x, q_lo))
    hi = float(np.quantile(x, q_hi))
    span = hi - lo
    if span <= 1e-9:
        lo = float(np.min(x))
        hi = float(np.max(x))
        span = max(hi - lo, 1e-6)

    grid = np.linspace(lo, hi, n_grid)
    bw = max(bw_frac * span, 1e-6)

    # Local-linear regression weights (eliminates Nadaraya-Watson boundary slope artifacts!)
    dx = x[None, :] - grid[:, None]  # (G, N)
    W = np.exp(-0.5 * np.clip((dx / bw) ** 2, 0.0, 80.0))  # (G, N)
    sw = np.clip(W.sum(axis=1, keepdims=True), 1e-12, None)  # (G, 1)
    mx = (W * dx).sum(axis=1, keepdims=True) / sw  # (G, 1)
    xc = dx - mx  # (G, N)
    denom = np.clip((W * xc * xc).sum(axis=1, keepdims=True), 1e-12, None)  # (G, 1)
    # Exact local-linear slope operator L[g, i] so slope(g) = L[g] @ Zn
    L = (W * xc) / denom  # (G, N)

    def _stretch_one(Z: np.ndarray) -> np.ndarray:
        Zf = np.asarray(Z, dtype=np.float64)
        mu = Zf.mean(axis=0, keepdims=True)
        sd = np.clip(Zf.std(axis=0, keepdims=True), 1e-6, None)
        Zn = (Zf - mu) / sd
        slopes = L @ Zn  # (G, D)
        return np.linalg.norm(slopes * span, axis=1)

    kappa_a = _stretch_one(Z_a_train)
    if Z_b_train is not None:
        kappa_b = _stretch_one(Z_b_train)
        kappa = 0.5 * (kappa_a + kappa_b)
    else:
        kappa_b = kappa_a.copy()
        kappa = kappa_a.copy()

    # Restrict peak search strictly to the dense interior core [q20, q80] so kinks never collapse to tail edges
    i0 = max(6, int(0.16 * n_grid))
    i1 = min(n_grid - 6, int(0.84 * n_grid))
    if i1 <= i0:
        i0, i1 = 2, max(3, n_grid - 2)
    inner = slice(i0, i1)
    best_rel = int(np.argmax(kappa[inner]))
    best_idx = i0 + best_rel
    kink_x = float(grid[best_idx])
    med_k = float(np.median(kappa[inner]))
    max_k = float(kappa[best_idx])
    peak_ratio = max_k / max(med_k, 1e-12)

    iqr = float(np.quantile(x, 0.75) - np.quantile(x, 0.25))
    std = float(np.std(x))
    scale = max(0.35 * iqr, 0.25 * std, 0.12 * span, 1e-4)

    return {
        "kink_x": kink_x,
        "scale": scale,
        "median_x": float(np.median(x)),
        "peak_ratio": float(peak_ratio),
        "kappa_max": max_k,
        "kappa_median": med_k,
        "grid": [round(float(v), 5) for v in grid],
        "kappa_a": [round(float(v), 4) for v in kappa_a],
        "kappa_b": [round(float(v), 4) for v in kappa_b],
        "kappa_consensus": [round(float(v), 4) for v in kappa],
        "q10": lo,
        "q90": hi,
    }


def _bind_peels_unsupervised(
    X_kin: np.ndarray,
    C_p0: np.ndarray,
    train_tids: np.ndarray,
    idx_tr: np.ndarray,
    idx_va: np.ndarray,
    peel_scores_oof: np.ndarray,
    peel_scores_full: np.ndarray,
    P_a_all: np.ndarray,
    P_b_all: np.ndarray | None,
    *,
    max_cross_corr: float = 0.45,
    max_p0_corr: float = 0.16,
    min_peak_ratio: float = 1.35,
    kink_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Bind each peeled velocity block p=1..5 to a distinct Peel-0-invariant pure-stdlib kinematic functional.

    Enforces strict Peel-0 confound invariance (max |r(x, c_k)| <= max_p0_corr across word_count,
    sentence_count, politeness, hedging, quote/bullet formatting, and OP lexical overlap) strictly
    on unlabeled Discovery-Train, and aligns each block strictly to its Same-OP out-of-fold neural
    block teacher score differences (zero Val/OPTIMA/Parkinson's peeking, zero direct Delta fitting!).
    """
    n_peels = peel_scores_oof.shape[1]
    n_feats = X_kin.shape[1]
    X_tr = X_kin[train_tids]
    C_tr = C_p0[train_tids]

    wc_corrs = np.zeros(n_feats, dtype=np.float64)
    max_p0_corrs = np.zeros(n_feats, dtype=np.float64)
    admissible = np.ones(n_feats, dtype=bool)
    for j in range(n_feats):
        col = X_tr[:, j]
        q10, q25, q75, q90 = np.quantile(col, [0.10, 0.25, 0.75, 0.90])
        if (
            len(np.unique(col)) < 15
            or float(np.std(col)) < 1e-8
            or float(q75 - q25) <= 1e-6
            or float(q90 - q10) <= 1e-6
        ):
            admissible[j] = False
            continue
        p0_rs = []
        for k in range(C_tr.shape[1]):
            rk = float(spearmanr(col, C_tr[:, k]).statistic)
            p0_rs.append(abs(rk) if np.isfinite(rk) else 1.0)
        wc_corrs[j] = float(spearmanr(col, C_tr[:, 0]).statistic) if np.isfinite(spearmanr(col, C_tr[:, 0]).statistic) else 0.0
        max_p0_corrs[j] = max(p0_rs)
        if max_p0_corrs[j] > max_p0_corr:
            admissible[j] = False

    bw_ll = float(kink_cfg["bw_frac"])
    chosen_idx: list[int] = []
    bound: list[dict[str, Any]] = []

    for p in range(n_peels):
        sd_oof = peel_scores_oof[idx_tr[:, 0], p] - peel_scores_oof[idx_tr[:, 1], p]
        sd_va = peel_scores_full[idx_va[:, 0], p] - peel_scores_full[idx_va[:, 1], p]
        Pa_p_tr = P_a_all[train_tids, p, :]
        Pb_p_tr = P_b_all[train_tids, p, :] if P_b_all is not None else None
        Pa_c = Pa_p_tr - Pa_p_tr.mean(axis=0, keepdims=True)
        Pa_ss = float(np.sum(Pa_c * Pa_c) + 1e-12)
        if Pb_p_tr is not None:
            Pb_c = Pb_p_tr - Pb_p_tr.mean(axis=0, keepdims=True)
            Pb_ss = float(np.sum(Pb_c * Pb_c) + 1e-12)
        else:
            Pb_c = None
            Pb_ss = 1.0

        valid_j: list[int] = []
        for j in range(n_feats):
            if not admissible[j] or j in chosen_idx:
                continue
            ok = True
            for q_idx in chosen_idx:
                rq = float(spearmanr(X_tr[:, j], X_tr[:, q_idx]).statistic)
                if not np.isfinite(rq) or abs(rq) > max_cross_corr:
                    ok = False
                    break
            if ok:
                valid_j.append(j)

        raw_scored: list[tuple[float, int, float, float]] = []
        for j in valid_j:
            xd_tr = X_kin[idx_tr[:, 0], j] - X_kin[idx_tr[:, 1], j]
            r_tr = float(spearmanr(xd_tr, sd_oof).statistic)
            if not np.isfinite(r_tr):
                continue
            xc = X_tr[:, j] - float(np.mean(X_tr[:, j]))
            x_ss = float(np.dot(xc, xc) + 1e-12)
            r2_a = float(np.sum((xc @ Pa_c) ** 2) / (x_ss * Pa_ss))
            r2_4d = 0.5 * (r2_a + float(np.sum((xc @ Pb_c) ** 2) / (x_ss * Pb_ss))) if Pb_c is not None else r2_a
            raw_scored.append((abs(r_tr), j, r_tr, r2_4d))

        raw_scored.sort(key=lambda t: -t[0])
        picked = None
        fallback_125 = None
        fallback_best = None
        for align_score, j, r_tr, r2_4d in raw_scored[:20]:
            k_info = compute_manifold_stretch_kappa(
                X_tr[:, j],
                Pa_p_tr,
                Pb_p_tr,
                n_grid=int(kink_cfg["n_grid"]),
                bw_frac=bw_ll,
                q_lo=float(kink_cfg["q_lo"]),
                q_hi=float(kink_cfg["q_hi"]),
            )
            if fallback_best is None or (k_info["peak_ratio"] > fallback_best[4]["peak_ratio"]):
                fallback_best = (align_score, j, r_tr, r2_4d, k_info)
            if fallback_125 is None and k_info["peak_ratio"] >= 1.25:
                fallback_125 = (align_score, j, r_tr, r2_4d, k_info)
            if k_info["peak_ratio"] >= min_peak_ratio:
                picked = (align_score, j, r_tr, r2_4d, k_info)
                break

        if picked is None:
            picked = fallback_125 if fallback_125 is not None else fallback_best
        assert picked is not None

        align_score, j, r_tr, r2_4d, k_info = picked
        chosen_idx.append(j)
        xd_va = X_kin[idx_va[:, 0], j] - X_kin[idx_va[:, 1], j]
        val_res = spearmanr(xd_va, sd_va)
        r_va = float(val_res.statistic) if np.isfinite(val_res.statistic) else 0.0
        p_va = float(val_res.pvalue) if np.isfinite(val_res.pvalue) else 1.0

        bound.append(
            {
                "peel": p + 1,
                "feature_idx": int(j),
                "feature": KINEMATIC_FEATURE_NAMES[j],
                "train_spearman_r": round(r_tr, 4),
                "val_spearman_r": round(r_va, 4),
                "val_spearman_p": float(p_va),
                "train_4d_r2": round(r2_4d, 5),
                "word_count_spearman_r": round(float(wc_corrs[j]), 4),
                "max_peel0_confound_r": round(float(max_p0_corrs[j]), 4),
                "kink": k_info,
            }
        )

    max_pair_r = 0.0
    for i in range(len(chosen_idx)):
        for j in range(i + 1, len(chosen_idx)):
            r = abs(float(spearmanr(X_tr[:, chosen_idx[i]], X_tr[:, chosen_idx[j]]).statistic))
            max_pair_r = max(max_pair_r, r)
    for b in bound:
        b["max_cross_peel_corr_train"] = round(max_pair_r, 4)
    return bound


def _eval_kink_matrix(X_kin: np.ndarray, bound: list[dict[str, Any]], mode: str = "sigmoid") -> np.ndarray:
    """Construct N x P feature matrix under kappa(x) sigmoid, linear, or naive median-split."""
    N = X_kin.shape[0]
    P = len(bound)
    Phi = np.zeros((N, P), dtype=np.float64)
    for p, b in enumerate(bound):
        x = X_kin[:, b["feature_idx"]]
        kx = float(b["kink"]["kink_x"])
        sc = float(b["kink"]["scale"])
        med = float(b["kink"]["median_x"])
        if mode == "sigmoid":
            z = np.clip((x - kx) / max(sc, 1e-9), -35.0, 35.0)
            Phi[:, p] = 1.0 / (1.0 + np.exp(-z))
        elif mode == "linear":
            Phi[:, p] = (x - med) / max(sc, 1e-9)
        elif mode == "median_split":
            Phi[:, p] = (x > med).astype(np.float64)
        else:
            raise ValueError(mode)
    return Phi


def _fit_balanced_pairwise_rule(
    Phi_all: np.ndarray,
    idx_tr: np.ndarray,
    *,
    allow_interactions: bool = True,
    max_interactions: int = 2,
    c_grid: tuple[float, ...] = (0.05, 0.15, 0.5, 1.5, 4.0),
    seed: int = 42,
) -> dict[str, Any]:
    """Fit sparse pairwise-ranking logistic rule strictly on Discovery-Train via 5-fold CV.

    Uses standardized feature scaling during L2 regularization (anti-dominance balancing across
    Peels 1..5), then folds exact raw weights back so `standalone_persuasion_rule.py` evaluates
    directly on raw phi_p(x_p) without external scalers!
    """
    N, P = Phi_all.shape
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(kf.split(idx_tr))

    # Candidate interaction subsets: none, 1 pair, or 2 pairs among the P peels
    all_pairs = list(itertools.combinations(range(P), 2))
    subsets: list[tuple[tuple[int, int], ...]] = [()]
    if allow_interactions and P >= 2:
        # Screen top-6 interactions strictly by Discovery-Train pairwise diff correlation
        int_scores: list[tuple[float, tuple[int, int]]] = []
        for a, b in all_pairs:
            prod = Phi_all[:, a] * Phi_all[:, b]
            d = prod[idx_tr[:, 0]] - prod[idx_tr[:, 1]]
            t = abs(float(np.mean(d) / max(np.std(d) / math.sqrt(len(d)), 1e-12)))
            int_scores.append((t, (a, b)))
        int_scores.sort(key=lambda x: -x[0])
        top_ints = [pair for _, pair in int_scores[:6]]
        for pair in top_ints:
            subsets.append((pair,))
        if max_interactions >= 2:
            for c2 in itertools.combinations(top_ints[:5], 2):
                subsets.append(c2)

    def _build_design(ints: tuple[tuple[int, int], ...]) -> np.ndarray:
        cols = [Phi_all]
        for a, b in ints:
            cols.append((Phi_all[:, a] * Phi_all[:, b])[:, None])
        return np.hstack(cols)

    best_cv = -1.0
    best_choice: tuple[tuple[tuple[int, int], ...], float] = ((), 0.5)

    for ints in subsets:
        if P + len(ints) > 8:
            continue
        M_all = _build_design(ints)
        D_tr = M_all[idx_tr[:, 0]] - M_all[idx_tr[:, 1]]
        for C in c_grid:
            f_wrs: list[float] = []
            for ti, vi in folds:
                Dt = D_tr[ti]
                Dv = D_tr[vi]
                sd = np.clip(np.std(Dt, axis=0, keepdims=True), 1e-6, None)
                Xt = np.vstack([Dt / sd, -Dt / sd])
                yt = np.concatenate([np.ones(len(Dt)), np.zeros(len(Dt))])
                clf = LogisticRegression(C=C, fit_intercept=False, max_iter=1000, random_state=seed)
                clf.fit(Xt, yt)
                w_raw = clf.coef_[0] / sd[0]
                sv = Dv @ w_raw
                f_wrs.append(float(np.mean(sv > 0.0) + 0.5 * np.mean(sv == 0.0)))
            cv = float(np.mean(f_wrs))
            # Mild parsimony tie-breaker favoring cleaner interactions only when genuinely improving CV
            adj_cv = cv - 0.0005 * len(ints)
            if adj_cv > best_cv:
                best_cv = adj_cv
                best_choice = (ints, C)

    chosen_ints, best_C = best_choice
    M_all = _build_design(chosen_ints)
    D_tr = M_all[idx_tr[:, 0]] - M_all[idx_tr[:, 1]]
    sd = np.clip(np.std(D_tr, axis=0, keepdims=True), 1e-6, None)
    X_sym = np.vstack([D_tr / sd, -D_tr / sd])
    y_sym = np.concatenate([np.ones(len(D_tr)), np.zeros(len(D_tr))])
    clf = LogisticRegression(C=best_C, fit_intercept=False, max_iter=1000, random_state=seed)
    clf.fit(X_sym, y_sym)
    w_raw = (clf.coef_[0] / sd[0]).astype(np.float64)

    # Center intercept on Discovery-Train trajectories so logit=0 sits at Discovery-Train mean
    tr_flat = idx_tr.ravel()
    raw_logits_tr = M_all[tr_flat] @ w_raw
    intercept = -float(np.mean(raw_logits_tr))
    scores_all = M_all @ w_raw + intercept

    # Weight norm share audit across peels
    w_lin_std = np.abs(clf.coef_[0][:P])
    peel1_share = float(w_lin_std[0] / max(float(w_lin_std.sum()), 1e-12)) if P > 0 else 1.0

    return {
        "cv_win_rate": round(best_cv + 0.0005 * len(chosen_ints), 4),
        "C": float(best_C),
        "interactions": [(int(a), int(b)) for a, b in chosen_ints],
        "weights_raw": [float(v) for v in w_raw],
        "weights_standardized": [float(v) for v in clf.coef_[0]],
        "intercept": float(intercept),
        "peel1_weight_share": round(peel1_share, 4),
        "scores_all": scores_all,
    }


def _name_peel_operators_blind_qwen(
    cfg: dict[str, Any],
    pole_prompts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Prompt frozen Qwen3-4B with unlabeled +95% vs -5% consensus pole debates (0 Delta labels!)."""
    out = Path(cfg["out"])
    names_path = out / "peel_operator_names.json"
    prompts_path = out / "peel_pole_prompts.json"
    save_json(prompts_path, pole_prompts)
    if names_path.is_file():
        cached = read_json(names_path)
        if len(cached) == len(pole_prompts) and all(
            c.get("bound_feature") == p.get("bound_feature") for c, p in zip(cached, pole_prompts)
        ):
            return cached

    # Run inside an isolated subprocess so Qwen3-4B memory is 100% reclaimed cleanly
    cmd = [
        sys.executable,
        "-m",
        "neural_mri.belief_kinematics.kink_distiller",
        "--config",
        str(cfg["config_path"]),
        "--blind-name-only",
    ]
    subprocess.run(cmd, check=True)
    return read_json(names_path)


def _run_blind_naming_worker(cfg: dict[str, Any]) -> None:
    """Subprocess worker: batch_size=1, greedy do_sample=False, logits_to_keep=1 blind naming."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neural_mri.belief_kinematics.sentence_aligner import format_chat_safe
    from neural_mri.models.metal_memory import metal_pool, release_inference_memory

    out = Path(cfg["out"])
    pole_prompts = read_json(out / "peel_pole_prompts.json")
    limit_bytes = int(float(cfg.get("memory_limit_gb", 10.2)) * 1e9)
    mem_path = out / "memory_phase3_blind_naming.json"

    with PhaseMemoryProfiler(mem_path, limit_bytes=limit_bytes):
        src = snapshot_download(cfg["models"]["qwen"]["name"], local_files_only=True)
        tok = AutoTokenizer.from_pretrained(src)
        model = AutoModelForCausalLM.from_pretrained(
            src,
            dtype=torch.bfloat16,
            device_map={"": "mps"},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        model.requires_grad_(False).eval()
        gc.collect()
        torch.mps.empty_cache()

        results: list[dict[str, Any]] = []
        try:
            with torch.no_grad():
                for item in pole_prompts:
                    pos_txt = "\n".join(f"  + {ex}" for ex in item["pos_examples"])
                    neg_txt = "\n".join(f"  - {ex}" for ex in item["neg_examples"])
                    user_prompt = (
                        "You are an expert computational social scientist naming a latent rhetorical "
                        "kinematic operator discovered from unlabeled human debate sentences. "
                        "NO outcome or persuasion labels exist for these debates.\n\n"
                        f"HIGH-POLE (+95%) debate replies:\n{pos_txt}\n\n"
                        f"LOW-POLE (-5%) debate replies:\n{neg_txt}\n\n"
                        f"Associated discourse-kinematic coordinate: {item['bound_feature']}\n\n"
                        "Return ONLY valid JSON with two keys:\n"
                        '{"operator_name": "2-5 word crisp mechanistic name", '
                        '"summary": "one concise sentence describing the rhetorical move distinguishing +95% from -5%"}'
                    )
                    rendered = format_chat_safe(tok, user_prompt)
                    ids = tok(rendered, add_special_tokens=False, return_tensors="pt").to("mps")
                    with metal_pool():
                        gen = model.generate(
                            **ids,
                            max_new_tokens=110,
                            do_sample=False,
                            logits_to_keep=1,
                            pad_token_id=tok.eos_token_id,
                        )
                    reply = tok.decode(gen[0, ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                    del ids, gen
                    gc.collect()
                    torch.mps.empty_cache()

                    op_name = f"Operator {item['peel']}: {item['bound_feature'].replace('_', ' ').title()}"
                    summary = reply[:220]
                    # Parse JSON if cleanly returned
                    try:
                        j0 = reply.find("{")
                        j1 = reply.rfind("}")
                        if j0 >= 0 and j1 > j0:
                            parsed = json.loads(reply[j0 : j1 + 1])
                            if parsed.get("operator_name"):
                                op_name = str(parsed["operator_name"]).strip()[:64]
                            if parsed.get("summary"):
                                summary = str(parsed["summary"]).strip()[:240]
                    except Exception:
                        pass

                    results.append(
                        {
                            "peel": item["peel"],
                            "bound_feature": item["bound_feature"],
                            "operator_name": op_name,
                            "summary": summary,
                            "raw_llm_output": reply,
                        }
                    )
        finally:
            del model, tok
            gc.collect()
            release_inference_memory()

    save_json(out / "peel_operator_names.json", results)


def _run_zero_torch_external_eval(rule_path: Path, out: Path) -> dict[str, Any]:
    """Run StandalonePersuasionRule in a STRICT zero-PyTorch, zero-NumPy subprocess."""
    code = r"""
import json, sys, time
from pathlib import Path

assert "torch" not in sys.modules, "torch leaked into zero-AI subprocess!"
assert "numpy" not in sys.modules, "numpy leaked into zero-AI subprocess!"
assert "scipy" not in sys.modules, "scipy leaked into zero-AI subprocess!"
assert "sklearn" not in sys.modules, "sklearn leaked into zero-AI subprocess!"

from neural_mri.belief_kinematics import read_jsonl
from neural_mri.belief_kinematics.standalone_persuasion_rule import load_standalone_persuasion_rule

assert "torch" not in sys.modules, "torch imported by standalone_persuasion_rule!"
assert "numpy" not in sys.modules, "numpy imported by standalone_persuasion_rule!"
assert "scipy" not in sys.modules, "scipy imported by standalone_persuasion_rule!"
assert "sklearn" not in sys.modules, "sklearn imported by standalone_persuasion_rule!"

rule_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
rule = load_standalone_persuasion_rule(rule_path)

def eval_pairs(fname, ka, kb, split_filter=None):
    rows = read_jsonl(out_dir / fname)
    if split_filter is not None:
        rows = [r for r in rows if r.get("split") == split_filter]
    scores_a, scores_b = [], []
    t0 = time.perf_counter()
    for p in rows:
        op_a = p[ka].get("op_text", p["op_text"])
        op_b = p[kb].get("op_text", p["op_text"])
        sa = rule.score_argument(op_a, sentences=p[ka]["sentences"], include_details=False)["logit"]
        sb = rule.score_argument(op_b, sentences=p[kb]["sentences"], include_details=False)["logit"]
        scores_a.append(sa)
        scores_b.append(sb)
    dt = time.perf_counter() - t0
    wins = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a, b in zip(scores_a, scores_b))
    wr = wins / max(1, len(rows))
    return {
        "n_pairs": len(rows),
        "paired_win_rate": round(wr, 4),
        "scores_a": scores_a,
        "scores_b": scores_b,
        "elapsed_s": dt,
        "n_args": 2 * len(rows),
    }

res = {
    "zero_torch_verified": True,
    "zero_numpy_verified": True,
    "formula": rule.formula_string(),
    "n_nonzero_weights": rule.n_nonzero_weights,
    "discovery_val": eval_pairs("discovery_pairs.jsonl", "win", "lose", split_filter="val"),
    "optima": eval_pairs("optima_pairs.jsonl", "win", "lose"),
    "parkinsons_a": eval_pairs("parkinsons_a_pairs.jsonl", "pseudo_pos", "pseudo_neg"),
    "parkinsons_b": eval_pairs("parkinsons_b_pairs.jsonl", "pseudo_pos", "pseudo_neg"),
}

# Pure-stdlib steady-state throughput benchmark on all OPTIMA arguments (5 repeats)
opt_rows = read_jsonl(out_dir / "optima_pairs.jsonl")
opt_args = [(p["op_text"], p["win"]["sentences"]) for p in opt_rows] + [
    (p["op_text"], p["lose"]["sentences"]) for p in opt_rows
]
t0 = time.perf_counter()
n_reps = 5
for _ in range(n_reps):
    for op_txt, sents in opt_args:
        rule.score_argument(op_txt, sentences=sents, include_details=False)
dt_bench = time.perf_counter() - t0
total_scored = len(opt_args) * n_reps
res["throughput"] = {
    "n_scored": total_scored,
    "elapsed_s": round(dt_bench, 4),
    "args_per_sec": round(total_scored / max(dt_bench, 1e-9), 1),
    "us_per_arg": round((dt_bench / max(total_scored, 1)) * 1e6, 2),
}

assert "torch" not in sys.modules and "numpy" not in sys.modules
print(json.dumps(res))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code, str(rule_path), str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def run_kink_distillation(
    cfg: dict[str, Any],
    *,
    force: bool = False,
    prepare_prompts_only: bool = False,
) -> dict[str, Any]:
    """Run Phase 3: Coordinate Binding, kappa(x) Kink Locking, Ablations & Zero-AI Subprocess Eval."""
    out = Path(cfg["out"])
    eval_path = out / "external_eval_summary.json"
    rule_path = out / "distilled_persuasion_rule.json"
    if not force and not prepare_prompts_only and eval_path.is_file() and rule_path.is_file():
        return read_json(eval_path)

    t0 = time.monotonic()
    seed = int(cfg.get("seed", 42))
    splits = get_split_trajectory_ids(cfg)
    key_to_tid = splits["key_to_tid"]
    train_tids = np.asarray(splits["train_tids"], dtype=np.int64)
    val_tids = np.asarray(splits["val_tids"], dtype=np.int64)

    disc = read_jsonl(out / "discovery_pairs.jsonl")
    optima = read_jsonl(out / "optima_pairs.jsonl")
    pa_pairs = read_jsonl(out / "parkinsons_a_pairs.jsonl")
    pb_pairs = read_jsonl(out / "parkinsons_b_pairs.jsonl")
    disc_tr = [p for p in disc if p["split"] == "train"]
    disc_va = [p for p in disc if p["split"] == "val"]

    def _pair_tids(pairs: list[dict[str, Any]], ka: str, kb: str) -> np.ndarray:
        rows = []
        for p in pairs:
            ca = p[ka].get("conversation_id", p["conversation_id"])
            cb = p[kb].get("conversation_id", p["conversation_id"])
            rows.append([key_to_tid[f"{ca}__{p[ka]['reply_id']}"], key_to_tid[f"{cb}__{p[kb]['reply_id']}"]])
        return np.asarray(rows, dtype=np.int64)

    idx_tr = _pair_tids(disc_tr, "win", "lose")
    idx_va = _pair_tids(disc_va, "win", "lose")
    idx_opt = _pair_tids(optima, "win", "lose")
    idx_pa = _pair_tids(pa_pairs, "pseudo_pos", "pseudo_neg")
    idx_pb = _pair_tids(pb_pairs, "pseudo_pos", "pseudo_neg")

    # Reconstruct text lookup for all unique trajectories
    idx_meta = read_json(out / "trajectory_index.json")
    N = len(idx_meta)
    text_by_tid: dict[int, tuple[str, str, list[str]]] = {}
    for plist, sides in [
        (disc, ("win", "lose")),
        (optima, ("win", "lose")),
        (pa_pairs, ("pseudo_pos", "pseudo_neg")),
        (pb_pairs, ("pseudo_pos", "pseudo_neg")),
    ]:
        for p in plist:
            for s in sides:
                sub = p[s]
                cid = sub.get("conversation_id", p["conversation_id"])
                tid = key_to_tid[f"{cid}__{sub['reply_id']}"]
                if tid not in text_by_tid:
                    text_by_tid[tid] = (sub.get("op_text", p["op_text"]), sub["text"], sub["sentences"])

    # 1. Extract Pure-Stdlib Kinematic Grammar & Tan2016 Baseline (12) for all N trajectories
    print(
        f"[distill] Extracting pure-stdlib Kinematic Grammar ({len(KINEMATIC_FEATURE_NAMES)}) "
        f"& Tan2016 Baseline ({len(TAN2016_BASELINE_FEATURES)}) for {N} trajectories ..."
    )
    X_kin = np.zeros((N, len(KINEMATIC_FEATURE_NAMES)), dtype=np.float64)
    X_tan = np.zeros((N, len(TAN2016_BASELINE_FEATURES)), dtype=np.float64)
    C_p0 = np.zeros((N, 6), dtype=np.float64)
    for tid in range(N):
        op_txt, rep_txt, sents = text_by_tid[tid]
        kf = extract_kinematic_features(op_txt, sents)
        tf = extract_tan2016_baseline(op_txt, rep_txt, sents)
        p0 = extract_peel0_confounds(op_txt, rep_txt, sents, mean_tok_entropy=0.0)
        X_kin[tid] = [kf[k] for k in KINEMATIC_FEATURE_NAMES]
        X_tan[tid] = [tf[k] for k in TAN2016_BASELINE_FEATURES]
        C_p0[tid] = [
            p0["log_word_count"],
            p0["sentence_count"],
            p0["politeness_deference_rate"],
            p0["hedging_rate"],
            p0["formatting_quote_bullet_density"],
            tf["op_content_jaccard_full"],
        ]

    # 2. Fit locked Baseline_Tan2016_Lexical strictly on Discovery-Train Same-OP pairs
    D_tan_tr = X_tan[idx_tr[:, 0]] - X_tan[idx_tr[:, 1]]
    kf5 = KFold(n_splits=5, shuffle=True, random_state=seed)
    best_tan_cv = -1.0
    best_tan_C = 0.5
    for C in (0.05, 0.2, 0.5, 1.0, 4.0):
        wrs = []
        for ti, vi in kf5.split(D_tan_tr):
            sc = StandardScaler().fit(np.vstack([D_tan_tr[ti], -D_tan_tr[ti]]))
            Xt = sc.transform(np.vstack([D_tan_tr[ti], -D_tan_tr[ti]]))
            yt = np.concatenate([np.ones(len(ti)), np.zeros(len(ti))])
            clf = LogisticRegression(C=C, fit_intercept=False, max_iter=500, random_state=seed).fit(Xt, yt)
            sv = sc.transform(D_tan_tr[vi]) @ clf.coef_[0]
            wrs.append(float(np.mean(sv > 0.0) + 0.5 * np.mean(sv == 0.0)))
        if float(np.mean(wrs)) > best_tan_cv:
            best_tan_cv = float(np.mean(wrs))
            best_tan_C = C

    sc_tan = StandardScaler().fit(X_tan[train_tids])
    D_tan_tr_z = sc_tan.transform(X_tan[idx_tr[:, 0]]) - sc_tan.transform(X_tan[idx_tr[:, 1]])
    clf_tan = LogisticRegression(C=best_tan_C, fit_intercept=False, max_iter=1000, random_state=seed).fit(
        np.vstack([D_tan_tr_z, -D_tan_tr_z]),
        np.concatenate([np.ones(len(idx_tr)), np.zeros(len(idx_tr))]),
    )
    scores_tan = sc_tan.transform(X_tan) @ clf_tan.coef_[0]
    save_json(
        out / "locked_tan2016_baseline.json",
        {
            "features": list(TAN2016_BASELINE_FEATURES),
            "C": best_tan_C,
            "cv_win_rate": round(best_tan_cv, 4),
            "scaler_mean": sc_tan.mean_.tolist(),
            "scaler_scale": sc_tan.scale_.tolist(),
            "weights": clf_tan.coef_[0].tolist(),
        },
    )

    # Classic Surface Tone/Formatting Heuristic (standardized polite + hedge + quote/bullet + OP cosine)
    tan_idx = {k: i for i, k in enumerate(TAN2016_BASELINE_FEATURES)}
    X_tan_z = sc_tan.transform(X_tan)
    scores_surface_heur = (
        X_tan_z[:, tan_idx["politeness_gratitude_rate"]]
        + X_tan_z[:, tan_idx["hedging_rate"]]
        + X_tan_z[:, tan_idx["bullet_or_quote_flag"]]
        + X_tan_z[:, tan_idx["op_all_words_cosine_full"]]
        + X_tan_z[:, tan_idx["op_content_jaccard_full"]]
    )

    # 3. Load Phase 2B peel tensors & bind Peels 1..5 UNSUPERVISED (ZERO Delta labels!)
    peel_summary = read_json(out / "peel_and_laws_summary.json")
    pt = np.load(out / "peel_tensors.npz")
    p_cfg = cfg["peel"]
    k_cfg = cfg["kink"]

    print("[distill] Binding 5 Platonic peels -> Peel-0-invariant Discourse-Kinematic Grammar ...")
    peel_oof = pt["peel_scores_oof"] if "peel_scores_oof" in pt else pt["peel_scores_consensus"]
    bound_plat = _bind_peels_unsupervised(
        X_kin,
        C_p0,
        train_tids,
        idx_tr,
        idx_va,
        peel_oof,
        pt["peel_scores_consensus"],
        pt["Z_plat_A_phases"],
        pt["Z_plat_B_phases"],
        max_cross_corr=float(p_cfg["max_cross_peel_corr"]),
        max_p0_corr=0.16,
        min_peak_ratio=float(k_cfg["min_peak_ratio"]),
        kink_cfg=k_cfg,
    )
    for b in bound_plat:
        print(
            f"  Platonic Peel {b['peel']}: {b['feature']:36s} "
            f"r_tr={b['train_spearman_r']:+.3f} r_va={b['val_spearman_r']:+.3f} (p={b['val_spearman_p']:.2e}) "
            f"max_p0={b['max_peel0_confound_r']:.2f} x*={b['kink']['kink_x']:.4f} "
            f"kappa_peak={b['kink']['peak_ratio']:.2f}x"
        )

    print("[distill] Binding 5 Non-Platonic single-model control peels (Gate 6 ablation) ...")
    Z_np_key = "Z_nonplat_A_phases" if "Z_nonplat_A_phases" in pt else "Z_nonplat_A"
    np_oof = pt["nonplat_scores_oof"] if "nonplat_scores_oof" in pt else pt["nonplat_scores_A"]
    bound_nonplat = _bind_peels_unsupervised(
        X_kin,
        C_p0,
        train_tids,
        idx_tr,
        idx_va,
        np_oof,
        pt["nonplat_scores_A"],
        pt[Z_np_key],
        None,
        max_cross_corr=float(p_cfg["max_cross_peel_corr"]),
        max_p0_corr=0.16,
        min_peak_ratio=float(k_cfg["min_peak_ratio"]),
        kink_cfg=k_cfg,
    )

    # 4. Blind Qwen3-4B pole-contrast operator naming (unlabeled Discovery-Train +95% vs -5% poles!)
    pole_prompts: list[dict[str, Any]] = []
    peel_oof_tr = peel_oof[train_tids]
    for p, b in enumerate(bound_plat):
        order_p = np.argsort(peel_oof_tr[:, p])
        lo_tids = [int(train_tids[i]) for i in order_p[:3]]
        hi_tids = [int(train_tids[i]) for i in order_p[-3:][::-1]]
        pos_ex = []
        neg_ex = []
        for tid in hi_tids:
            op_txt, rep_txt, _ = text_by_tid[tid]
            title = op_txt.split("\n", 1)[0][:110]
            pos_ex.append(f"[{title}] Reply: {rep_txt[:220].replace(chr(10), ' ')}")
        for tid in lo_tids:
            op_txt, rep_txt, _ = text_by_tid[tid]
            title = op_txt.split("\n", 1)[0][:110]
            neg_ex.append(f"[{title}] Reply: {rep_txt[:220].replace(chr(10), ' ')}")
        pole_prompts.append(
            {
                "peel": p + 1,
                "bound_feature": b["feature"],
                "pos_examples": pos_ex,
                "neg_examples": neg_ex,
            }
        )

    if prepare_prompts_only:
        save_json(out / "peel_pole_prompts.json", pole_prompts)
        print(f"[distill] Saved {len(pole_prompts)} blind pole prompts to {out / 'peel_pole_prompts.json'}")
        return {"pole_prompts": pole_prompts, "bound_platonic_peels": bound_plat}

    print("[distill] Generating blind Qwen3-4B cognitive operator names (0 Delta labels shown) ...")
    op_names = _name_peel_operators_blind_qwen(cfg, pole_prompts)
    for b, on in zip(bound_plat, op_names):
        b["operator_name"] = on["operator_name"]
        b["operator_summary"] = on["summary"]
        b["pole_examples_pos"] = pole_prompts[b["peel"] - 1]["pos_examples"]
        b["pole_examples_neg"] = pole_prompts[b["peel"] - 1]["neg_examples"]
        print(f"  Peel {b['peel']} Name: {on['operator_name']} — {on['summary'][:100]}")

    # 5. Compile Locked Sparse White-Box Rules Strictly on Discovery-Train Same-OP Pairs
    print("[distill] Compiling locked white-box rules & ablations strictly on Discovery-Train ...")
    Phi_plat_kink = _eval_kink_matrix(X_kin, bound_plat, mode="sigmoid")
    Phi_plat_lin = _eval_kink_matrix(X_kin, bound_plat, mode="linear")
    Phi_plat_med = _eval_kink_matrix(X_kin, bound_plat, mode="median_split")
    Phi_nonplat_kink = _eval_kink_matrix(X_kin, bound_nonplat, mode="sigmoid")

    fit_full = _fit_balanced_pairwise_rule(
        Phi_plat_kink, idx_tr, allow_interactions=True, max_interactions=int(k_cfg["max_interactions"]), seed=seed
    )
    fit_peel1 = _fit_balanced_pairwise_rule(
        Phi_plat_kink[:, :1], idx_tr, allow_interactions=False, seed=seed
    )
    fit_nonplat = _fit_balanced_pairwise_rule(
        Phi_nonplat_kink, idx_tr, allow_interactions=True, max_interactions=int(k_cfg["max_interactions"]), seed=seed
    )
    fit_linear = _fit_balanced_pairwise_rule(
        Phi_plat_lin, idx_tr, allow_interactions=False, seed=seed
    )
    fit_median = _fit_balanced_pairwise_rule(
        Phi_plat_med, idx_tr, allow_interactions=False, seed=seed
    )

    # Export locked standalone rule JSON BEFORE touching OPTIMA or Parkinson's!
    n_p = len(bound_plat)
    rule_spec = {
        "version": "belief_kinematics_v1",
        "intercept": round(fit_full["intercept"], 6),
        "cv_win_rate": fit_full["cv_win_rate"],
        "C": fit_full["C"],
        "peel1_weight_share": fit_full["peel1_weight_share"],
        "peel_terms": [
            {
                "peel": b["peel"],
                "block_a": peel_summary["platonic_peels"]["peels"][i]["block_a"],
                "block_b": peel_summary["platonic_peels"]["peels"][i]["block_b"],
                "operator_name": b["operator_name"],
                "operator_summary": b["operator_summary"],
                "feature": b["feature"],
                "basis": "sigmoid",
                "kink_x": round(float(b["kink"]["kink_x"]), 6),
                "scale": round(float(b["kink"]["scale"]), 6),
                "median_x": round(float(b["kink"]["median_x"]), 6),
                "kappa_peak_ratio": round(float(b["kink"]["peak_ratio"]), 4),
                "weight": round(float(fit_full["weights_raw"][i]), 6),
                "weight_std": round(float(fit_full["weights_standardized"][i]), 5),
            }
            for i, b in enumerate(bound_plat)
        ],
        "interactions": [
            {
                "peel_a": int(a) + 1,
                "peel_b": int(b_i) + 1,
                "weight": round(float(fit_full["weights_raw"][n_p + k]), 6),
                "weight_std": round(float(fit_full["weights_standardized"][n_p + k]), 5),
            }
            for k, (a, b_i) in enumerate(fit_full["interactions"])
        ],
    }
    save_json(rule_path, rule_spec)

    # 6. Execute LOCKED Standalone Rule in a Strictly Isolated ZERO-PyTorch, ZERO-NumPy Subprocess!
    print("[distill] Running verified ZERO-PyTorch, ZERO-NumPy subprocess evaluation on Val, OPTIMA & Parkinson's A/B ...")
    zt_res = _run_zero_torch_external_eval(rule_path, out)
    print(
        f"[distill] Zero-AI Subprocess: Val={zt_res['discovery_val']['paired_win_rate']:.4f} | "
        f"OPTIMA={zt_res['optima']['paired_win_rate']:.4f} | "
        f"ParkinsonA={zt_res['parkinsons_a']['paired_win_rate']:.4f} | "
        f"ParkinsonB={zt_res['parkinsons_b']['paired_win_rate']:.4f} | "
        f"Throughput={zt_res['throughput']['args_per_sec']:.1f} args/s ({zt_res['throughput']['us_per_arg']:.1f} us/arg)"
    )

    # Verify exact bit-level agreement between subprocess zero-AI logits and in-memory compiled rule
    opt_sub_a = np.asarray(zt_res["optima"]["scores_a"], dtype=np.float64)
    opt_sub_b = np.asarray(zt_res["optima"]["scores_b"], dtype=np.float64)
    inmem_opt_a = fit_full["scores_all"][idx_opt[:, 0]]
    inmem_opt_b = fit_full["scores_all"][idx_opt[:, 1]]
    max_sub_diff = float(
        max(np.max(np.abs(opt_sub_a - inmem_opt_a)), np.max(np.abs(opt_sub_b - inmem_opt_b)))
    )
    assert max_sub_diff < 1e-4, f"Zero-AI subprocess logit mismatch: {max_sub_diff:.2e}"

    # 7. Assemble Full 7-Model Benchmark + Kink Ablations + Statistical Significance Matrix
    models_scores: dict[str, np.ndarray] = {
        "Baseline_Tan2016_Lexical": scores_tan,
        "Surface_Tone_Formatting_Heuristic": scores_surface_heur,
        "Qwen3-4B_L20_Teacher": pt["teacher_qwen"],
        "Granite-3.1-2B_L22_Teacher": pt["teacher_granite"],
        "Consensus_CrossModel_Teacher": pt["teacher_consensus"],
        "Distilled_Peel1_Only": fit_peel1["scores_all"],
        "Distilled_SingleModel_NonPlatonic": fit_nonplat["scores_all"],
        "Distilled_Linear_Unkinked": fit_linear["scores_all"],
        "Distilled_Naive_MedianSplit": fit_median["scores_all"],
        "Distilled_Full_Platonic_Kinematics": fit_full["scores_all"],
    }

    benchmark_rows: dict[str, dict[str, Any]] = {}
    for mname, sc_arr in models_scores.items():
        row: dict[str, Any] = {}
        for split_name, pidx in [
            ("discovery_val", idx_va),
            ("optima", idx_opt),
            ("parkinsons_a", idx_pa),
            ("parkinsons_b", idx_pb),
        ]:
            sa = sc_arr[pidx[:, 0]]
            sb = sc_arr[pidx[:, 1]]
            wr = paired_win_rate(sa, sb)
            auc = unpaired_auroc(sa, sb)
            row[split_name] = {
                "paired_win_rate": round(wr, 4),
                "unpaired_auroc": round(auc, 4),
                "abs_dev_from_50": round(abs(wr - 0.5), 4),
            }
        # Per-domain breakdown on unseen OPTIMA
        opt_by_dom: dict[str, dict[str, float]] = {}
        for dom in sorted({p["domain"] for p in optima}):
            d_mask = np.array([p["domain"] == dom for p in optima])
            p_sub = idx_opt[d_mask]
            opt_by_dom[dom] = {
                "n_pairs": int(d_mask.sum()),
                "paired_win_rate": round(paired_win_rate(sc_arr[p_sub[:, 0]], sc_arr[p_sub[:, 1]]), 4),
                "unpaired_auroc": round(unpaired_auroc(sc_arr[p_sub[:, 0]], sc_arr[p_sub[:, 1]]), 4),
            }
        row["optima_by_domain"] = opt_by_dom
        benchmark_rows[mname] = row

    # Exact paired bootstrap significance tests (Gate 3 & Gate 6!)
    def _compare(ma: str, mb: str, pidx: np.ndarray) -> dict[str, Any]:
        wa = _pair_win_indicators(models_scores[ma], pidx)
        wb = _pair_win_indicators(models_scores[mb], pidx)
        delta, pval, ci = _paired_diff_bootstrap_p(wa, wb, n_boot=4000, seed=seed)
        return {"delta_wr": round(delta, 4), "p_value": float(pval), "ci95": ci}

    idx_heldout = np.vstack([idx_va, idx_opt])
    comparisons = {
        "consensus_vs_tan2016_val": _compare("Consensus_CrossModel_Teacher", "Baseline_Tan2016_Lexical", idx_va),
        "consensus_vs_tan2016_optima": _compare("Consensus_CrossModel_Teacher", "Baseline_Tan2016_Lexical", idx_opt),
        "full_vs_tan2016_val": _compare("Distilled_Full_Platonic_Kinematics", "Baseline_Tan2016_Lexical", idx_va),
        "full_vs_tan2016_optima": _compare("Distilled_Full_Platonic_Kinematics", "Baseline_Tan2016_Lexical", idx_opt),
        "full_vs_peel1_val": _compare("Distilled_Full_Platonic_Kinematics", "Distilled_Peel1_Only", idx_va),
        "full_vs_peel1_optima": _compare("Distilled_Full_Platonic_Kinematics", "Distilled_Peel1_Only", idx_opt),
        "full_vs_peel1_heldout": _compare("Distilled_Full_Platonic_Kinematics", "Distilled_Peel1_Only", idx_heldout),
        "full_vs_median_val": _compare("Distilled_Full_Platonic_Kinematics", "Distilled_Naive_MedianSplit", idx_va),
        "full_vs_median_optima": _compare("Distilled_Full_Platonic_Kinematics", "Distilled_Naive_MedianSplit", idx_opt),
        "full_vs_linear_val": _compare("Distilled_Full_Platonic_Kinematics", "Distilled_Linear_Unkinked", idx_va),
        "full_vs_linear_optima": _compare("Distilled_Full_Platonic_Kinematics", "Distilled_Linear_Unkinked", idx_opt),
        "full_vs_nonplat_val": _compare("Distilled_Full_Platonic_Kinematics", "Distilled_SingleModel_NonPlatonic", idx_va),
        "full_vs_nonplat_optima": _compare("Distilled_Full_Platonic_Kinematics", "Distilled_SingleModel_NonPlatonic", idx_opt),
    }

    # Retention of Consensus Teacher excess paired win-rate over 0.50
    cons_opt_ex = benchmark_rows["Consensus_CrossModel_Teacher"]["optima"]["paired_win_rate"] - 0.5
    full_opt_ex = benchmark_rows["Distilled_Full_Platonic_Kinematics"]["optima"]["paired_win_rate"] - 0.5
    cons_val_ex = benchmark_rows["Consensus_CrossModel_Teacher"]["discovery_val"]["paired_win_rate"] - 0.5
    full_val_ex = benchmark_rows["Distilled_Full_Platonic_Kinematics"]["discovery_val"]["paired_win_rate"] - 0.5

    # Curate sample held-out OPTIMA pairs for the interactive UI sandbox
    ui_optima_presets: list[dict[str, Any]] = []
    full_sc = fit_full["scores_all"]
    tan_sc = scores_tan
    order_opt = np.argsort(-(full_sc[idx_opt[:, 0]] - full_sc[idx_opt[:, 1]]))
    picked_i = list(order_opt[:5]) + list(order_opt[len(order_opt) // 2 : len(order_opt) // 2 + 3])
    for i in picked_i:
        p = optima[int(i)]
        tw, tl = int(idx_opt[int(i), 0]), int(idx_opt[int(i), 1])
        ui_optima_presets.append(
            {
                "pair_id": p["pair_id"],
                "domain": p["domain"],
                "op_title": p["op_title"],
                "op_text": p["op_text"],
                "win_text": p["win"]["text"],
                "win_sentences": p["win"]["sentences"],
                "lose_text": p["lose"]["text"],
                "lose_sentences": p["lose"]["sentences"],
                "distilled_margin": round(float(full_sc[tw] - full_sc[tl]), 4),
                "tan2016_margin": round(float(tan_sc[tw] - tan_sc[tl]), 4),
                "teacher_margin": round(float(pt["teacher_consensus"][tw] - pt["teacher_consensus"][tl]), 4),
            }
        )

    summary = {
        "bound_platonic_peels": bound_plat,
        "bound_nonplatonic_peels": bound_nonplat,
        "rule": rule_spec,
        "formula": zt_res["formula"],
        "benchmark": benchmark_rows,
        "comparisons": comparisons,
        "teacher_excess_retention": {
            "discovery_val": round(full_val_ex / max(cons_val_ex, 1e-8), 4),
            "optima": round(full_opt_ex / max(cons_opt_ex, 1e-8), 4),
        },
        "zero_torch_subprocess": {
            "zero_torch_verified": zt_res["zero_torch_verified"],
            "zero_numpy_verified": zt_res["zero_numpy_verified"],
            "max_logit_diff_vs_inmem": max_sub_diff,
            "throughput": zt_res["throughput"],
        },
        "ui_optima_presets": ui_optima_presets,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    save_json(eval_path, summary)
    return summary


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--blind-name-only", action="store_true")
    ap.add_argument("--prepare-prompts-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.blind_name_only:
        _run_blind_naming_worker(cfg)
    else:
        run_kink_distillation(cfg, force=args.force, prepare_prompts_only=args.prepare_prompts_only)


if __name__ == "__main__":
    _main()
