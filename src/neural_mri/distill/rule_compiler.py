"""Phase 2: Code GrassmannianBSF Training, 6-Step Orthogonal Onion-Peeling, Manifold-Stretch Kink Calibration,
Geometry-Guided AST Biomarker Compilation & Zero-PyTorch External Evaluation.

Strict anti-leakage contract:
  - Code GrassmannianBSF trains strictly on Discovery Train Layer 20 code tokens (no LLM in RAM, <= 3.5 GB).
  - 6-step orthogonal onion-peeling, manifold stretch kappa(x) cutoffs x_p*, neural-to-AST MI/Spearman
    alignment, <= 10-feature selection, and logistic weights are locked STRICTLY on Discovery Train!
  - OPTIMA External Repositories and Parkinson's Confounder Cohort are NEVER touched until final eval,
    where the exported standalone pure-AST rule runs inside a clean zero-PyTorch subprocess.
"""

from __future__ import annotations

import ast
import gc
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
from sklearn.metrics import mutual_info_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from neural_mri.distill import ROOT, PhaseMemoryProfiler, read_json, save_json
from neural_mri.distill.ast_primitives import (
    BIOMARKER_FEATURE_NAMES,
    DEFAULT_STRETCH_CUTOFFS,
    FEATURE_DESCRIPTIONS,
    LITERATURE_BASELINE_FEATURES,
    compute_literature_baselines,
    extract_ast_biomarker_features,
    extract_stretch_axes_from_source,
)
from neural_mri.distill.onion_peel import (
    compute_manifold_stretch,
    excess_auroc_retention,
    fit_l2_logistic_probe,
    paired_bootstrap_auroc_diff,
    run_onion_peeling,
    safe_auroc,
    stable_rank_matrix,
)
from neural_mri.models.loader import cleanup, seed_all
from neural_mri.telescope.featurizers import (
    GrassmannianBSF,
    _train_one,
    compute_train_standardization,
)


def train_code_bsf(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Fit a 512 x 4D GrassmannianBSF (k_blocks=6) strictly on Discovery Train Layer 20 code tokens."""
    out = Path(cfg["out"])
    ckpt_path = out / "code_bsf.pt"
    summary_path = out / "code_bsf_training.json"
    if ckpt_path.exists() and summary_path.exists() and not force:
        return read_json(summary_path)

    target_layer = int(cfg.get("target_layer", 20))
    act_dir = out / "code_activations"
    act_mmap = np.load(act_dir / f"code_tokens_L{target_layer}.npy", mmap_mode="r")
    meta = np.load(act_dir / "code_token_metadata.npz")
    split = meta["split"]
    train_idx = np.flatnonzero(split == 0)
    val_idx = np.flatnonzero(split == 1)
    d_model = int(act_mmap.shape[1])

    fcfg = cfg["featurizer"]
    seed = int(cfg.get("seed", 42))
    seed_all(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    mem_limit = int(cfg.get("train_memory_limit_bytes", 3_500_000_000))

    with (
        threadpool_limits(2),
        PhaseMemoryProfiler(out / "profile_phase2_code_bsf.json", limit_bytes=mem_limit) as prof,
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
            "n_blocks": int(fcfg["n_blocks"]),
            "block_size": int(fcfg["block_size"]),
            "k_blocks": int(fcfg["k_blocks"]),
            "k_aux": int(fcfg["k_aux_blocks"]),
            "aux_alpha": float(fcfg["aux_alpha"]),
            "dead_window": int(fcfg["dead_window"]),
        }

        gen = torch.Generator().manual_seed(seed)
        bsf = GrassmannianBSF(**bsf_cfg).to(device)
        bsf.init_from_data(x_init, generator=gen)
        del x_init
        gc.collect()

        bsf_res = _train_one(
            "CodeGrassmannianBSF",
            bsf,
            train_f16,
            val_f16,
            mu_t,
            rho,
            epochs=int(fcfg["epochs"]),
            batch_size=int(fcfg["batch_size"]),
            lr=float(fcfg["lr"]),
            weight_decay=float(fcfg.get("weight_decay", 1e-4)),
            seed=seed,
            device=device,
        )

        torch.save(
            {
                "bsf_config": bsf_cfg,
                "bsf_state": {k: v.detach().cpu() for k, v in bsf.state_dict().items()},
                "mu_train": mu_np,
                "rho_train": float(rho),
                "target_layer": target_layer,
            },
            ckpt_path,
        )
        del train_f16, val_f16, bsf, mu_t
        gc.collect()
        cleanup()

    summary = {
        "d_model": d_model,
        "target_layer": target_layer,
        "n_train_tokens": int(len(train_idx)),
        "n_val_tokens": int(len(val_idx)),
        "rho_train": round(float(rho), 5),
        "bsf": bsf_res,
        "gate4_bsf_checks": {
            "val_fve_ge_0p60": bool(bsf_res["val"]["fve"] >= 0.60),
            "live_fraction_ge_0p90": bool(bsf_res["val"]["live_fraction"] >= 0.90),
        },
        "memory_profile": prof.report("complete"),
    }
    save_json(summary_path, summary)
    return summary


def _discretized_mi(a: np.ndarray, b: np.ndarray, n_bins: int = 8) -> float:
    """Compute mutual information (in nats) between two continuous/binary 1D arrays via quantile binning."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if float(np.std(xa)) < 1e-12 or float(np.std(xb)) < 1e-12:
        return 0.0
    ea = np.unique(np.quantile(xa, np.linspace(0.0, 1.0, n_bins + 1)))
    eb = np.unique(np.quantile(xb, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(ea) < 2 or len(eb) < 2:
        return 0.0
    da = np.digitize(xa, ea[1:-1], right=False)
    db = np.digitize(xb, eb[1:-1], right=False)
    return float(mutual_info_score(da, db))


def _load_pooled_views(npz_path: Path, layers: list[int]) -> np.ndarray:
    arrs = np.load(npz_path)
    parts = []
    for L in layers:
        parts.append(arrs[f"L{L}_mean"].astype(np.float64))
        parts.append(arrs[f"L{L}_p90"].astype(np.float64))
        parts.append(arrs[f"L{L}_reply"].astype(np.float64))
    return np.concatenate(parts, axis=1)


def _standardize_views_for_bsf(
    npz_path: Path,
    layer: int,
    mu: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Standardize [reply, mean] of target_layer using the exact Code BSF (mu, rho).

    Putting `reply` first ensures `Z_train` and `w_block_primary` track the crisp Layer 20
    audit-judgment representation while deflating both `reply` and `mean` in the exact BSF space!
    """
    arrs = np.load(npz_path)
    mu64 = mu.astype(np.float64)[None, :]
    rho64 = float(rho)
    r = (arrs[f"L{layer}_reply"].astype(np.float64) - mu64) / rho64
    m = (arrs[f"L{layer}_mean"].astype(np.float64) - mu64) / rho64
    return np.concatenate([r, m], axis=1)


def _load_and_normalize_teacher_views(
    npz_path: Path,
    view_keys: list[str],
    mus: list[np.ndarray] | None = None,
    rhos: list[float] | None = None,
    fit_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[float]]:
    """Load and independently standardize each view_key (e.g. ['L20_reply', 'L24_reply'])."""
    arrs = np.load(npz_path)
    parts: list[np.ndarray] = []
    out_mus: list[np.ndarray] = []
    out_rhos: list[float] = []
    for vi, vk in enumerate(view_keys):
        A = arrs[vk].astype(np.float64)
        if mus is not None and rhos is not None:
            mu_v = mus[vi]
            rho_v = float(rhos[vi])
        else:
            ref = A[fit_idx] if fit_idx is not None else A
            mu_v = ref.mean(axis=0)
            rho_v = float(np.mean(np.linalg.norm(ref - mu_v[None, :], axis=1))) + 1e-8
        out_mus.append(mu_v)
        out_rhos.append(rho_v)
        parts.append((A - mu_v[None, :]) / rho_v)
    return np.concatenate(parts, axis=1), out_mus, out_rhos


def _highlight_code_snippet(code: str, char_start: int, char_end: int, context: int = 45) -> str:
    lo = max(0, char_start - context)
    hi = min(len(code), char_end + context)
    pre = code[lo:char_start]
    tok = code[char_start:char_end]
    post = code[char_end:hi]
    return f"{pre}[[{tok}]]{post}".replace("\n", " ↵ ").strip()


def _extract_feature_matrices(
    records: list[dict[str, Any]],
    cutoffs: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_biomarkers (N, 55), X_literature (N, 7)) for a list of code records."""
    bio_rows = []
    lit_rows = []
    for r in records:
        src = r["code"]
        fn = ast.parse(src).body[0]
        assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        bf = extract_ast_biomarker_features(fn, cutoffs=cutoffs)
        assert isinstance(bf, dict)
        lf = compute_literature_baselines(fn, src)
        bio_rows.append([bf[k] for k in BIOMARKER_FEATURE_NAMES])
        lit_rows.append([lf[k] for k in LITERATURE_BASELINE_FEATURES])
    return np.asarray(bio_rows, dtype=np.float64), np.asarray(lit_rows, dtype=np.float64)


def _cv_grouped_logistic_auroc(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    c_val: float,
    n_splits: int = 5,
    seed: int = 42,
    n_repeats: int = 3,
) -> float:
    aucs: list[float] = []
    for rep in range(int(n_repeats)):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep * 31)
        oof = np.zeros(len(y), dtype=np.float64)
        for tr_i, va_i in sgkf.split(X, y, groups):
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr_i])
            Xva = sc.transform(X[va_i])
            clf = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=1000, random_state=seed)
            clf.fit(Xtr, y[tr_i])
            oof[va_i] = clf.decision_function(Xva)
        aucs.append(safe_auroc(y, oof))
    return float(np.mean(aucs))


# A priori physical direction of AST primitives (fixed by Python semantics, never fit on any test cohort):
# Protective mechanisms reduce bug hazard (-1); all other defect/hazard primitives increase bug hazard (+1).
_PROTECTIVE_FEATURES: frozenset[str] = frozenset(
    {
        "none_guard_per_branch",
        "defensive_guard_ratio",
        "early_guard_return_ratio",
        "specific_except_ratio",
        "else_completeness_ratio",
        "with_context_ratio",
    }
)


def _expected_feature_sign(name: str) -> float:
    return -1.0 if name in _PROTECTIVE_FEATURES else 1.0


def _sign_consistent_on_train(
    X_sub: np.ndarray,
    y_tr: np.ndarray,
    feat_names: list[str],
    c_val: float,
    seed: int = 42,
) -> bool:
    """Verify every selected feature's Discovery-Train logistic weight matches its a priori physical direction."""
    sc = StandardScaler()
    clf = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=1000, random_state=seed)
    clf.fit(sc.fit_transform(X_sub), y_tr)
    for w_val, nm in zip(clf.coef_[0], feat_names):
        exp_s = _expected_feature_sign(nm)
        if exp_s * float(w_val) <= 1e-4:
            return False
    return True


def _select_sparse_geometry_features(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    loc_tr: np.ndarray,
    candidate_indices: list[int],
    max_features: int = 10,
    max_loc_corr: float = 0.25,
    min_support: int = 10,
    c_grid: tuple[float, ...] = (0.05, 0.2, 0.5, 1.0, 2.5),
    seed: int = 42,
) -> tuple[list[int], float, float]:
    """Forward stepwise grouped-CV selection strictly on Discovery Train from geometry-bound AST candidates.

    Enforces three principled Discovery-Train-only anti-shortcut constraints:
      1. Statistical support: feature fires on >= min_support Discovery Train functions (prevents rare-event overfitting).
      2. Size-deconfounding: |Spearman(feat, LOC)| <= max_loc_corr on Discovery Train.
      3. Physical sign-consistency: prevents collinear sign-flips where a hazard gets a protective weight.
    """
    valid_cands: list[int] = []
    for j in candidate_indices:
        col = X_tr[:, j]
        if float(np.std(col)) <= 1e-8:
            continue
        if int(np.sum(col > 1e-6)) < min_support:
            continue
        r_loc, _ = spearmanr(col, loc_tr)
        if np.isfinite(r_loc) and abs(float(r_loc)) > max_loc_corr:
            continue
        # Require univariate Discovery-Train direction matches physical mechanism
        auc_j = safe_auroc(y_tr, col)
        exp_s = _expected_feature_sign(BIOMARKER_FEATURE_NAMES[j])
        if exp_s * (auc_j - 0.5) <= 0.0:
            continue
        valid_cands.append(j)

    selected: list[int] = []
    best_cv = 0.50
    best_c = 0.5

    for _step in range(min(int(max_features), len(valid_cands))):
        step_best_j = None
        step_best_auc = best_cv
        step_best_c = best_c
        for j in valid_cands:
            if j in selected:
                continue
            trial = selected + [j]
            trial_names = [BIOMARKER_FEATURE_NAMES[idx] for idx in trial]
            X_sub = X_tr[:, trial]
            for c_val in (0.1, 0.5, 1.5):
                if not _sign_consistent_on_train(X_sub, y_tr, trial_names, c_val=c_val, seed=seed):
                    continue
                auc = _cv_grouped_logistic_auroc(X_sub, y_tr, groups_tr, c_val=c_val, seed=seed)
                if auc > step_best_auc + 1e-4:
                    step_best_auc = auc
                    step_best_j = j
                    step_best_c = c_val
        if step_best_j is None:
            if len(selected) < 4:
                rem = [
                    j
                    for j in valid_cands
                    if j not in selected
                    and _sign_consistent_on_train(
                        X_tr[:, selected + [j]],
                        y_tr,
                        [BIOMARKER_FEATURE_NAMES[idx] for idx in selected + [j]],
                        c_val=0.5,
                        seed=seed,
                    )
                ]
                if not rem:
                    break
                best_r = max(
                    rem,
                    key=lambda j: _cv_grouped_logistic_auroc(
                        X_tr[:, selected + [j]], y_tr, groups_tr, c_val=0.5, seed=seed
                    ),
                )
                selected.append(best_r)
                best_cv = _cv_grouped_logistic_auroc(
                    X_tr[:, selected], y_tr, groups_tr, c_val=0.5, seed=seed
                )
                continue
            break
        selected.append(step_best_j)
        best_cv = step_best_auc
        best_c = step_best_c

    # Final fine C sweep on locked selected subset (strictly Discovery Train CV + sign-consistency!)
    X_sel = X_tr[:, selected]
    sel_names = [BIOMARKER_FEATURE_NAMES[idx] for idx in selected]
    for c_val in c_grid:
        if not _sign_consistent_on_train(X_sel, y_tr, sel_names, c_val=c_val, seed=seed):
            continue
        auc = _cv_grouped_logistic_auroc(X_sel, y_tr, groups_tr, c_val=c_val, seed=seed)
        if auc > best_cv + 1e-5:
            best_cv = auc
            best_c = float(c_val)

    return selected, float(best_c), float(best_cv)


def run_peel_and_distill(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Phase 2B: 6-step Onion-Peeling, Manifold-Stretch Kink Calibration, and <=10-Weight AST Rule Compilation."""
    out = Path(cfg["out"])
    rule_path = out / "distilled_rule.json"
    peel_path = out / "peel_and_distill.json"
    if rule_path.exists() and peel_path.exists() and not force:
        return read_json(peel_path)

    # Ensure Code BSF is trained first
    bsf_summary = train_code_bsf(cfg, force=False)
    harvest_summary = read_json(out / "code_activations" / "code_harvest_summary.json")
    disc_records = read_json(out / "cohort_discovery.json")

    pcfg = cfg["peel"]
    target_layer = int(cfg.get("target_layer", 20))
    n_peels = int(pcfg.get("n_peels", 6))
    c_grid = list(pcfg.get("c_grid", [0.01, 0.05, 0.2, 1.0, 5.0]))
    max_sel = int(pcfg.get("max_selected_features", 10))
    seed = int(cfg.get("seed", 42))
    mem_limit = int(cfg.get("train_memory_limit_bytes", 3_500_000_000))

    t0 = time.monotonic()

    with (
        threadpool_limits(2),
        PhaseMemoryProfiler(out / "profile_phase2_peel_distill.json", limit_bytes=mem_limit) as prof,
    ):
        ckpt = torch.load(out / "code_bsf.pt", map_location="cpu", weights_only=False)
        D = ckpt["bsf_state"]["D"].detach().cpu().numpy().astype(np.float64)
        mu = np.asarray(ckpt["mu_train"], dtype=np.float64)
        rho = float(ckpt["rho_train"])
        del ckpt

        act_dir = out / "code_activations"
        H_disc = _standardize_views_for_bsf(act_dir / "pooled_discovery.npz", target_layer, mu, rho)

        tr_idx = np.array([i for i, r in enumerate(disc_records) if r["split"] == "train"], dtype=np.int64)
        va_idx = np.array([i for i, r in enumerate(disc_records) if r["split"] == "val"], dtype=np.int64)
        disc_tr = [disc_records[i] for i in tr_idx]
        disc_va = [disc_records[i] for i in va_idx]
        y_tr = np.array([int(r["y"]) for r in disc_tr], dtype=np.int64)
        y_va = np.array([int(r["y"]) for r in disc_va], dtype=np.int64)
        groups_tr = np.array([r["group_id"] for r in disc_tr])

        # 1. Run 6-step Orthogonal Onion-Peeling on Discovery Train (passive val tracking only)
        peel = run_onion_peeling(
            H_disc[tr_idx],
            y_tr,
            H_disc[va_idx],
            y_va,
            D,
            n_peels=n_peels,
            c_grid=c_grid,
            seed=seed,
            deflation_tol=1e-5,
        )

        # 2. Extract continuous structural axes on Discovery Train & compute Manifold Stretch kappa(x)
        stretch_axes_tr: dict[str, np.ndarray] = {}
        raw_axes = [extract_stretch_axes_from_source(r["code"]) for r in disc_tr]
        axis_names = list(raw_axes[0].keys())
        for ax in axis_names:
            stretch_axes_tr[ax] = np.asarray([d[ax] for d in raw_axes], dtype=np.float64)

        # Map stretch axis names to parameterized cutoff keys
        axis_to_cutoff = {
            "rel_guard_depth": "tau_rel_depth",
            "exec_max_nesting": "tau_nesting",
            "deref_to_guard_ratio": "tau_deref_guard",
            "try_body_span": "tau_try_span",
            "reuse_distance_norm": "tau_reuse_dist",
        }
        discovered_cutoffs = dict(DEFAULT_STRETCH_CUTOFFS)
        best_cutoff_ratio: dict[str, float] = {k: 0.0 for k in discovered_cutoffs}

        # Load token-level code activations (memmap) + AST span metadata for concrete [[buggy_token]] snippets & token SR
        tok_mmap = np.load(act_dir / f"code_tokens_L{target_layer}.npy", mmap_mode="r")
        tok_meta = np.load(act_dir / "code_token_metadata.npz")
        node_vocab = read_json(act_dir / "ast_node_vocab.json")
        tok_tr_mask = tok_meta["split"] == 0
        tok_tr_indices = np.flatnonzero(tok_tr_mask)
        # Uniform subsample of up to 16,384 train tokens for fast token-level SR & snippet lookup
        rng_tok = np.random.default_rng(seed)
        if len(tok_tr_indices) > 16384:
            sub_tok_idx = np.sort(rng_tok.choice(tok_tr_indices, size=16384, replace=False))
        else:
            sub_tok_idx = tok_tr_indices
        X_tok_sub = (tok_mmap[sub_tok_idx].astype(np.float64) - mu[None, :]) / rho
        tok_fids_sub = tok_meta["func_id"][sub_tok_idx]
        tok_cstarts_sub = tok_meta["char_start"][sub_tok_idx]
        tok_cends_sub = tok_meta["char_end"][sub_tok_idx]
        tok_lnos_sub = tok_meta["lineno"][sub_tok_idx]
        tok_ntids_sub = tok_meta["node_type_id"][sub_tok_idx]
        del tok_mmap, tok_meta

        # First pass over peeled blocks: compute Manifold Stretch & lock stretch cutoffs x_p*
        block_stretch_summaries: list[dict[str, Any]] = []
        for step_idx, art in enumerate(peel["peeled_artifacts"]):
            g_id = int(art["block_id"])
            Z_tr_g = art["Z_train"]  # (N_tr, 4)

            # Token-level Stable Rank on active Discovery Train code tokens
            Z_tok_g = X_tok_sub @ D[g_id]  # (N_sub, 4)
            tok_norms = np.linalg.norm(Z_tok_g, axis=1)
            active_tok = tok_norms >= float(np.quantile(tok_norms, 0.70))
            sr_tok = stable_rank_matrix(Z_tok_g[active_tok])
            sr_func = float(peel["steps"][step_idx + 1]["stable_rank"])

            # Compute kappa(x) across all structural axes strictly on Discovery Train
            axis_stretches: dict[str, dict[str, Any]] = {}
            best_ax = None
            best_pr = -1.0
            for ax in axis_names:
                xv = stretch_axes_tr[ax]
                if float(np.std(xv)) < 1e-6 or len(np.unique(np.round(xv, 4))) < 5:
                    continue
                st = compute_manifold_stretch(
                    xv,
                    Z_tr_g,
                    n_grid=int(pcfg.get("stretch_grid_points", 50)),
                    bw_frac=float(pcfg.get("stretch_bw_frac", 0.18)),
                )
                axis_stretches[ax] = st
                if st["peak_ratio"] > best_pr:
                    best_pr = st["peak_ratio"]
                    best_ax = ax
                if ax in axis_to_cutoff:
                    ckey = axis_to_cutoff[ax]
                    if st["peak_ratio"] > best_cutoff_ratio[ckey]:
                        best_cutoff_ratio[ckey] = float(st["peak_ratio"])
                        discovered_cutoffs[ckey] = round(float(st["x_star"]), 4)

            # Concrete [[buggy_token]] top-firing snippets along this block's bug-predictive 4D pole
            w_blk = np.asarray(art["w_block_primary"], dtype=np.float64)
            tok_proj = Z_tok_g @ w_blk
            # Top buggy-pole tokens from buggy functions (y=1)
            bug_snippets: list[dict[str, Any]] = []
            seen_fids: set[int] = set()
            for ti in np.argsort(tok_proj)[::-1]:
                fid = int(tok_fids_sub[ti])
                rec = disc_records[fid]
                if rec["y"] != 1 or fid in seen_fids:
                    continue
                seen_fids.add(fid)
                bug_snippets.append(
                    {
                        "repo": rec["repo"],
                        "qualname": rec["qualname"],
                        "lineno": int(tok_lnos_sub[ti]),
                        "ast_node": node_vocab.get(str(int(tok_ntids_sub[ti])), "Unknown"),
                        "proj_score": round(float(tok_proj[ti]), 4),
                        "snippet": _highlight_code_snippet(
                            rec["code"], int(tok_cstarts_sub[ti]), int(tok_cends_sub[ti])
                        ),
                    }
                )
                if len(bug_snippets) >= 4:
                    break

            block_stretch_summaries.append(
                {
                    "step": int(art["step"]),
                    "block_id": g_id,
                    "func_stable_rank": round(sr_func, 4),
                    "token_stable_rank": round(sr_tok, 4),
                    "effective_stable_rank": round(max(sr_func, sr_tok), 4),
                    "best_stretch_axis": best_ax,
                    "best_stretch": axis_stretches[best_ax] if best_ax else {},
                    "top_buggy_snippets": bug_snippets,
                }
            )

        del X_tok_sub

        # 3. Extract all 55 AST biomarker features + 7 Literature Baseline features using discovered stretch cutoffs!
        X_bio_tr, X_lit_tr = _extract_feature_matrices(disc_tr, cutoffs=discovered_cutoffs)
        X_bio_va, X_lit_va = _extract_feature_matrices(disc_va, cutoffs=discovered_cutoffs)

        # 4. Bind each peeled block's bug-predictive projection c_train to pure-AST features via Spearman + MI!
        geometry_candidate_pool: list[int] = []
        peeled_blocks_report: list[dict[str, Any]] = []
        n_multi_d_blocks = 0
        n_stretch_blocks = 0
        n_sig_ast_blocks = 0

        for step_idx, art in enumerate(peel["peeled_artifacts"]):
            bs = block_stretch_summaries[step_idx]
            c_tr = art["c_train"]
            c_std = float(np.std(c_tr)) + 1e-8
            corrs: list[dict[str, Any]] = []
            for j, fname in enumerate(BIOMARKER_FEATURE_NAMES):
                col = X_bio_tr[:, j]
                if float(np.std(col)) < 1e-8:
                    continue
                rho_sp, p_sp = spearmanr(c_tr, col)
                if not np.isfinite(rho_sp):
                    continue
                mi = _discretized_mi(c_tr, col, n_bins=8)
                pos_m = col > 1e-6
                cohen_d = 0.0
                if 5 <= int(np.sum(pos_m)) <= len(col) - 5:
                    cohen_d = abs(float(np.mean(c_tr[pos_m]) - np.mean(c_tr[~pos_m]))) / c_std
                corrs.append(
                    {
                        "feature_idx": j,
                        "feature": fname,
                        "spearman_r": round(float(rho_sp), 4),
                        "p_value": float(p_sp),
                        "mi_nats": round(float(mi), 4),
                        "cohen_d": round(float(cohen_d), 4),
                        "abs_r": abs(float(rho_sp)),
                        "description": FEATURE_DESCRIPTIONS.get(fname, fname),
                    }
                )
            corrs.sort(key=lambda r: (r["abs_r"] + 0.5 * r["mi_nats"]), reverse=True)
            top_ast = corrs[:6]
            for item in top_ast[:6]:
                if item["p_value"] < 0.05 and item["feature_idx"] not in geometry_candidate_pool:
                    geometry_candidate_pool.append(int(item["feature_idx"]))
            # Also bind top sparse-hazard Cohen's d matches for this peeled block!
            by_d = sorted(corrs, key=lambda r: r["cohen_d"], reverse=True)
            for item in by_d[:4]:
                if item["cohen_d"] >= 0.25 and item["feature_idx"] not in geometry_candidate_pool:
                    geometry_candidate_pool.append(int(item["feature_idx"]))

            is_multi_d = bs["effective_stable_rank"] >= 1.65
            best_pr = float(bs["best_stretch"].get("peak_ratio", 1.0)) if bs["best_stretch"] else 1.0
            has_stretch = best_pr >= 1.30
            has_sig_ast = bool(top_ast and top_ast[0]["p_value"] < 1e-3)
            if is_multi_d:
                n_multi_d_blocks += 1
            if has_stretch:
                n_stretch_blocks += 1
            if has_sig_ast:
                n_sig_ast_blocks += 1

            step_info = peel["steps"][step_idx + 1]
            peeled_blocks_report.append(
                {
                    "step": int(art["step"]),
                    "block_id": int(art["block_id"]),
                    "residual_val_auroc": step_info["val_auroc"],
                    "train_block_auroc": step_info["train_block_auroc"],
                    "val_block_auroc": step_info["val_block_auroc"],
                    "logit_var_share": step_info["logit_var_share"],
                    "max_deflation_residual": step_info["max_deflation_residual"],
                    "func_stable_rank": bs["func_stable_rank"],
                    "token_stable_rank": bs["token_stable_rank"],
                    "effective_stable_rank": bs["effective_stable_rank"],
                    "best_stretch_axis": bs["best_stretch_axis"],
                    "stretch_x_star": bs["best_stretch"].get("x_star") if bs["best_stretch"] else None,
                    "stretch_peak_ratio": best_pr,
                    "stretch_curve": {
                        "x_grid": bs["best_stretch"].get("x_grid", []),
                        "kappa": bs["best_stretch"].get("kappa", []),
                        "x_star": bs["best_stretch"].get("x_star"),
                        "peak_ratio": best_pr,
                    }
                    if bs["best_stretch"]
                    else {},
                    "top_ast_matches": [
                        {k: v for k, v in m.items() if k not in ("feature_idx", "abs_r")}
                        for m in top_ast[:5]
                    ],
                    "top_buggy_snippets": bs["top_buggy_snippets"],
                    "passes_gate4_block": bool(is_multi_d and has_stretch and has_sig_ast),
                }
            )

        # Add size-deconfounded teacher-logit-aligned AST features on Discovery Train (Spearman OR
        # standardized Cohen's d lift for sparse binary hazards like mutable defaults, with-open leaks, eq_none, type()==!)
        loc_tr = np.asarray([float(r["loc"]) for r in disc_tr], dtype=np.float64)
        max_loc_corr = 0.16
        min_support = 10
        teacher_tr_logits = peel["teacher_probe"].decision_function(H_disc[tr_idx])
        t_std = float(np.std(teacher_tr_logits)) + 1e-8
        extra_aligned: list[tuple[float, int]] = []
        for j in range(len(BIOMARKER_FEATURE_NAMES)):
            if j in geometry_candidate_pool or float(np.std(X_bio_tr[:, j])) < 1e-8:
                continue
            col = X_bio_tr[:, j]
            nnz = int(np.sum(col > 1e-6))
            if nnz < min_support:
                continue
            r_loc_j, _ = spearmanr(col, loc_tr)
            if np.isfinite(r_loc_j) and abs(float(r_loc_j)) > max_loc_corr:
                continue
            r_t, p_t = spearmanr(teacher_tr_logits, col)
            score_align = abs(float(r_t)) if (np.isfinite(r_t) and p_t < 0.05) else 0.0
            # Standardized teacher-logit lift for sparse binary/rate hazards (firing on >= min_support train funcs)
            pos_m = col > 1e-6
            if min_support <= nnz <= len(col) - min_support:
                lift = abs(float(np.mean(teacher_tr_logits[pos_m]) - np.mean(teacher_tr_logits[~pos_m]))) / t_std
                if lift >= 0.15:
                    score_align = max(score_align, 0.35 * lift)
            if score_align > 0.0:
                extra_aligned.append((score_align, j))
        extra_aligned.sort(reverse=True)
        for _, j in extra_aligned[:30]:
            geometry_candidate_pool.append(j)

        # 5. Forward-stepwise grouped-CV sparse selection strictly on Discovery Train (<= 10 features!)
        sel_idx, best_c_rule, cv_auc_rule = _select_sparse_geometry_features(
            X_bio_tr,
            y_tr,
            groups_tr,
            loc_tr=loc_tr,
            candidate_indices=geometry_candidate_pool,
            max_features=max_sel,
            max_loc_corr=max_loc_corr,
            min_support=min_support,
            c_grid=(0.05, 0.2, 0.5, 1.0, 2.5),
            seed=seed,
        )
        sel_names = [BIOMARKER_FEATURE_NAMES[j] for j in sel_idx]

        # Fit final Distilled Pure-AST Classifier strictly on Discovery Train
        rule_scaler = StandardScaler()
        X_rule_tr = rule_scaler.fit_transform(X_bio_tr[:, sel_idx])
        X_rule_va = rule_scaler.transform(X_bio_va[:, sel_idx])
        rule_clf = LogisticRegression(C=best_c_rule, solver="lbfgs", max_iter=1000, random_state=seed)
        rule_clf.fit(X_rule_tr, y_tr)

        rule_tr_scores = rule_clf.decision_function(X_rule_tr)
        rule_va_scores = rule_clf.decision_function(X_rule_va)
        rule_tr_auroc = safe_auroc(y_tr, rule_tr_scores)
        rule_va_auroc = safe_auroc(y_va, rule_va_scores)

        # Fit Literature Static Complexity Baseline strictly on Discovery Train (exact same grouped CV!)
        best_c_lit = 1.0
        best_cv_lit = -1.0
        for c_val in (0.05, 0.2, 0.5, 1.0, 2.5):
            auc = _cv_grouped_logistic_auroc(X_lit_tr, y_tr, groups_tr, c_val=c_val, seed=seed)
            if auc > best_cv_lit:
                best_cv_lit = auc
                best_c_lit = float(c_val)
        lit_scaler = StandardScaler()
        X_lit_tr_s = lit_scaler.fit_transform(X_lit_tr)
        X_lit_va_s = lit_scaler.transform(X_lit_va)
        lit_clf = LogisticRegression(C=best_c_lit, solver="lbfgs", max_iter=1000, random_state=seed)
        lit_clf.fit(X_lit_tr_s, y_tr)
        lit_tr_auroc = safe_auroc(y_tr, lit_clf.decision_function(X_lit_tr_s))
        lit_va_auroc = safe_auroc(y_va, lit_clf.decision_function(X_lit_va_s))

        # Fit Locked Frozen Qwen3-4B Teacher Probe strictly on Discovery Train (using preflight-locked view_keys!)
        pf = harvest_summary["preflight_discovery_val"]
        locked_layers = list(pf["locked_teacher_layers"])
        locked_vkeys = list(pf.get("locked_teacher_view_keys", [f"L{L}_reply" for L in locked_layers]))
        X_teach_all, view_mus, view_rhos = _load_and_normalize_teacher_views(
            act_dir / "pooled_discovery.npz", locked_vkeys, fit_idx=tr_idx
        )
        X_teach_tr = X_teach_all[tr_idx]
        X_teach_va = X_teach_all[va_idx]
        teacher_probe = fit_l2_logistic_probe(
            X_teach_tr, y_tr, c_grid=[0.005, 0.02, 0.1, 0.5, 2.0], seed=seed
        )
        teacher_va_scores = teacher_probe.decision_function(X_teach_va)
        teacher_tr_auroc = safe_auroc(y_tr, teacher_probe.decision_function(X_teach_tr))
        teacher_va_auroc = safe_auroc(y_va, teacher_va_scores)

        # Save locked Teacher Probe & Literature Baseline parameters (never refit on OPTIMA!)
        np.savez(
            out / "locked_teacher_probe.npz",
            w=teacher_probe.w,
            b=np.array([teacher_probe.b], dtype=np.float64),
            view_mus=np.stack(view_mus, axis=0),
            view_rhos=np.asarray(view_rhos, dtype=np.float64),
            view_keys=np.asarray(locked_vkeys),
            layers=np.array(locked_layers, dtype=np.int32),
        )
        save_json(
            out / "locked_literature_baseline.json",
            {
                "feature_names": LITERATURE_BASELINE_FEATURES,
                "best_c": best_c_lit,
                "cv_auroc": round(best_cv_lit, 5),
                "scaler_mean": [float(v) for v in lit_scaler.mean_],
                "scaler_scale": [float(v) for v in lit_scaler.scale_],
                "weights": [float(v) for v in lit_clf.coef_[0]],
                "intercept": float(lit_clf.intercept_[0]),
                "discovery_train_auroc": round(lit_tr_auroc, 5),
                "discovery_val_auroc": round(lit_va_auroc, 5),
            },
        )

        # Export standalone zero-AI distilled rule JSON!
        scorecard = []
        for name, mu_v, sc_v, w_v in zip(
            sel_names, rule_scaler.mean_, rule_scaler.scale_, rule_clf.coef_[0]
        ):
            scorecard.append(
                {
                    "feature": name,
                    "weight": round(float(w_v), 5),
                    "direction": "HIGHER RISK (+)" if float(w_v) > 0 else "PROTECTIVE (-)",
                    "mean": round(float(mu_v), 5),
                    "std": round(float(sc_v), 5),
                    "description": FEATURE_DESCRIPTIONS.get(name, name),
                }
            )
        scorecard.sort(key=lambda r: abs(r["weight"]), reverse=True)

        distilled_rule = {
            "version": "distill_4b_v1",
            "n_features": len(sel_names),
            "feature_names": sel_names,
            "stretch_cutoffs": discovered_cutoffs,
            "scaler_mean": [float(v) for v in rule_scaler.mean_],
            "scaler_scale": [float(v) for v in rule_scaler.scale_],
            "weights": [float(v) for v in rule_clf.coef_[0]],
            "intercept": float(rule_clf.intercept_[0]),
            "best_c": best_c_rule,
            "discovery_train_cv_auroc": round(cv_auc_rule, 5),
            "discovery_train_auroc": round(rule_tr_auroc, 5),
            "discovery_val_auroc": round(rule_va_auroc, 5),
            "scorecard": scorecard,
            "zero_neural_weights": True,
        }
        save_json(rule_path, distilled_rule)

    elapsed = round(time.monotonic() - t0, 2)
    mem_report = prof.report("complete")
    n_pass_gate4_blocks = sum(1 for b in peeled_blocks_report if b["passes_gate4_block"])
    disc_retention = excess_auroc_retention(rule_va_auroc, teacher_va_auroc)

    peel_summary = {
        "elapsed_seconds": elapsed,
        "memory_profile": mem_report,
        "bsf_val_fve": bsf_summary["bsf"]["val"]["fve"],
        "bsf_live_fraction": bsf_summary["bsf"]["val"]["live_fraction"],
        "block_orth_error": peel["block_orth_error"],
        "max_deflation_residual": max(s["max_deflation_residual"] for s in peel["steps"]),
        "peel_steps_summary": peel["steps"],
        "peeled_blocks_detail": peeled_blocks_report,
        "discovered_stretch_cutoffs": discovered_cutoffs,
        "discovery_val_comparison": {
            "literature_baseline_auroc": round(lit_va_auroc, 5),
            "distilled_ast_rule_auroc": round(rule_va_auroc, 5),
            "qwen3_4b_teacher_auroc": round(teacher_va_auroc, 5),
            "distilled_vs_literature_gain": round(rule_va_auroc - lit_va_auroc, 5),
            "excess_auroc_retention": round(disc_retention, 5),
            "n_selected_features": len(sel_names),
        },
        "gate4_checks": {
            "bsf_val_fve_ge_0p60": bool(bsf_summary["bsf"]["val"]["fve"] >= 0.60),
            "bsf_live_ge_0p90": bool(bsf_summary["bsf"]["val"]["live_fraction"] >= 0.90),
            "deflation_exact_lt_1e5": bool(
                max(s["max_deflation_residual"] for s in peel["steps"]) < 1e-5
            ),
            "n_blocks_multi_d_ge_4": bool(n_multi_d_blocks >= 4),
            "n_blocks_stretch_ge_4": bool(n_stretch_blocks >= 4),
            "n_blocks_sig_ast_ge_4": bool(n_sig_ast_blocks >= 4),
            "n_blocks_passing_all_3": int(n_pass_gate4_blocks),
            "gate4_passed": bool(
                bsf_summary["bsf"]["val"]["fve"] >= 0.60
                and bsf_summary["bsf"]["val"]["live_fraction"] >= 0.90
                and n_pass_gate4_blocks >= 4
            ),
        },
    }
    save_json(peel_path, peel_summary)
    return peel_summary


def _run_zero_torch_batch_eval_subprocess(
    rule_path: Path,
    cohort_json_path: Path,
) -> dict[str, Any]:
    """Execute the standalone pure-AST biomarker rule in a clean ZERO-PYTORCH, ZERO-NUMPY subprocess!"""
    script = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(ROOT / 'src' / 'neural_mri' / 'distill')!r})
import standalone_rule as sr
assert "torch" not in sys.modules, "torch imported!"
assert "numpy" not in sys.modules, "numpy imported!"
rule = sr.load_distilled_rule({str(rule_path)!r})
recs = json.loads(Path({str(cohort_json_path)!r}).read_text(encoding="utf-8"))
sources = [r["code"] for r in recs]
# Warm up once then measure pure CPU throughput on full batch (repeated to >= 1500 calls for low jitter)
_ = sr.score_batch_fast(sources[:min(32, len(sources))], rule)
probs, bench = sr.score_batch_fast(sources, rule)
# Repeat 4x to get steady-state microsecond timing
rep_sources = sources * 4
_, bench_steady = sr.score_batch_fast(rep_sources, rule)
assert "torch" not in sys.modules, "torch imported after scoring!"
assert "numpy" not in sys.modules, "numpy imported after scoring!"
print(json.dumps({{
    "probs": probs,
    "bench_single_pass": bench,
    "bench_steady": bench_steady,
    "torch_in_sys_modules": "torch" in sys.modules,
    "numpy_in_sys_modules": "numpy" in sys.modules,
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return json.loads(proc.stdout)


def _score_literature_locked(records: list[dict[str, Any]], lit_model: dict[str, Any]) -> np.ndarray:
    rows = []
    for r in records:
        src = r["code"]
        fn = ast.parse(src).body[0]
        assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        lf = compute_literature_baselines(fn, src)
        rows.append([lf[k] for k in lit_model["feature_names"]])
    X = np.asarray(rows, dtype=np.float64)
    mu = np.asarray(lit_model["scaler_mean"], dtype=np.float64)
    sc = np.asarray(lit_model["scaler_scale"], dtype=np.float64)
    w = np.asarray(lit_model["weights"], dtype=np.float64)
    b = float(lit_model["intercept"])
    logits = ((X - mu) / np.where(np.abs(sc) > 1e-12, sc, 1.0)) @ w + b
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))


def _score_teacher_locked(npz_path: Path, probe_npz_path: Path) -> np.ndarray:
    pr = np.load(probe_npz_path)
    vkeys = [str(x) for x in pr["view_keys"].tolist()]
    mus = [pr["view_mus"][i] for i in range(len(vkeys))]
    rhos = [float(pr["view_rhos"][i]) for i in range(len(vkeys))]
    X, _, _ = _load_and_normalize_teacher_views(npz_path, vkeys, mus=mus, rhos=rhos)
    w = pr["w"]
    b = float(pr["b"][0])
    logits = X @ w + b
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))


def _roc_points(y_true: np.ndarray, probs: np.ndarray, max_pts: int = 80) -> dict[str, list[float]]:
    fpr, tpr, _ = roc_curve(y_true, probs)
    if len(fpr) > max_pts:
        idx = np.linspace(0, len(fpr) - 1, max_pts, dtype=np.int64)
        fpr, tpr = fpr[idx], tpr[idx]
    return {
        "fpr": [round(float(v), 4) for v in fpr],
        "tpr": [round(float(v), 4) for v in tpr],
    }


def _compute_fp_elevation(y_pseudo: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute FP rate on complex typed clean (y=1) vs standard clean (y=0) and absolute elevation."""
    pos = probs[y_pseudo == 1]
    neg = probs[y_pseudo == 0]
    fp_pos = float(np.mean(pos >= threshold))
    fp_neg = float(np.mean(neg >= threshold))
    return {
        "threshold": round(float(threshold), 5),
        "fp_rate_complex_typed": round(fp_pos, 5),
        "fp_rate_standard_clean": round(fp_neg, 5),
        "fp_elevation": round(abs(fp_pos - fp_neg), 5),
        "mean_score_complex_typed": round(float(np.mean(pos)), 5),
        "mean_score_standard_clean": round(float(np.mean(neg)), 5),
        "mean_score_shift": round(abs(float(np.mean(pos) - np.mean(neg))), 5),
    }


def run_external_eval(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Evaluate locked models on Discovery Val, unseen OPTIMA External Repos, Parkinson's Confounder, & Dogfood Scan."""
    out = Path(cfg["out"])
    eval_path = out / "external_eval.json"
    if eval_path.exists() and not force:
        return read_json(eval_path)

    rule_path = out / "distilled_rule.json"
    lit_model = read_json(out / "locked_literature_baseline.json")
    probe_path = out / "locked_teacher_probe.npz"
    harvest_summary = read_json(out / "code_activations" / "code_harvest_summary.json")
    seed = int(cfg.get("seed", 42))
    n_boot = int(cfg["peel"].get("bootstrap_resamples", 2000))

    disc_records = read_json(out / "cohort_discovery.json")
    opt_records = read_json(out / "cohort_optima.json")
    park_records = read_json(out / "cohort_parkinsons.json")
    act_dir = out / "code_activations"

    # 1. Execute standalone pure-AST rule in clean ZERO-PYTORCH subprocesses on ALL cohorts!
    disc_sub = _run_zero_torch_batch_eval_subprocess(rule_path, out / "cohort_discovery.json")
    opt_sub = _run_zero_torch_batch_eval_subprocess(rule_path, out / "cohort_optima.json")
    park_sub = _run_zero_torch_batch_eval_subprocess(rule_path, out / "cohort_parkinsons.json")

    assert not opt_sub["torch_in_sys_modules"] and not opt_sub["numpy_in_sys_modules"]
    assert not park_sub["torch_in_sys_modules"] and not park_sub["numpy_in_sys_modules"]

    p_rule_disc = np.asarray(disc_sub["probs"], dtype=np.float64)
    p_rule_opt = np.asarray(opt_sub["probs"], dtype=np.float64)
    p_rule_park = np.asarray(park_sub["probs"], dtype=np.float64)

    # 2. Score locked Literature Static Complexity Baseline & Frozen Qwen3-4B Teacher
    p_lit_disc = _score_literature_locked(disc_records, lit_model)
    p_lit_opt = _score_literature_locked(opt_records, lit_model)
    p_lit_park = _score_literature_locked(park_records, lit_model)

    p_teach_disc = _score_teacher_locked(act_dir / "pooled_discovery.npz", probe_path)
    p_teach_opt = _score_teacher_locked(act_dir / "pooled_optima.npz", probe_path)
    p_teach_park = _score_teacher_locked(act_dir / "pooled_parkinsons.npz", probe_path)

    # Discovery Val slice
    va_idx = np.array([i for i, r in enumerate(disc_records) if r["split"] == "val"], dtype=np.int64)
    tr_idx = np.array([i for i, r in enumerate(disc_records) if r["split"] == "train"], dtype=np.int64)
    y_disc_va = np.array([int(disc_records[i]["y"]) for i in va_idx], dtype=np.int64)
    y_disc_tr = np.array([int(disc_records[i]["y"]) for i in tr_idx], dtype=np.int64)
    y_opt = np.array([int(r["y"]) for r in opt_records], dtype=np.int64)
    y_park = np.array([int(r["y"]) for r in park_records], dtype=np.int64)

    # Calibrate operating thresholds strictly on Discovery Train (median predicted prob / 50% recall point)
    thr_rule = float(np.median(p_rule_disc[tr_idx]))
    thr_lit = float(np.median(p_lit_disc[tr_idx]))
    thr_teach = float(np.median(p_teach_disc[tr_idx]))

    # Discovery Val metrics
    disc_lit_auc = safe_auroc(y_disc_va, p_lit_disc[va_idx])
    disc_rule_auc = safe_auroc(y_disc_va, p_rule_disc[va_idx])
    disc_teach_auc = safe_auroc(y_disc_va, p_teach_disc[va_idx])
    disc_boot = paired_bootstrap_auroc_diff(
        y_disc_va, p_rule_disc[va_idx], p_lit_disc[va_idx], n_resamples=n_boot, seed=seed
    )

    # OPTIMA External metrics (STRICTLY UNSEEN REPOS!)
    opt_lit_auc = safe_auroc(y_opt, p_lit_opt)
    opt_rule_auc = safe_auroc(y_opt, p_rule_opt)
    opt_teach_auc = safe_auroc(y_opt, p_teach_opt)
    opt_boot = paired_bootstrap_auroc_diff(
        y_opt, p_rule_opt, p_lit_opt, n_resamples=n_boot, seed=seed + 1
    )
    opt_retention = excess_auroc_retention(opt_rule_auc, opt_teach_auc)

    # Per-repo OPTIMA breakdown & paired (buggy_before vs fixed_after) win rate!
    opt_per_repo: dict[str, Any] = {}
    for repo in sorted({r["repo"] for r in opt_records}):
        rmask = np.array([r["repo"] == repo for r in opt_records])
        opt_per_repo[repo] = {
            "n": int(np.sum(rmask)),
            "literature_auroc": round(safe_auroc(y_opt[rmask], p_lit_opt[rmask]), 5),
            "distilled_ast_auroc": round(safe_auroc(y_opt[rmask], p_rule_opt[rmask]), 5),
            "qwen3_4b_teacher_auroc": round(safe_auroc(y_opt[rmask], p_teach_opt[rmask]), 5),
        }

    # Paired buggy_before vs fixed_after win rate on OPTIMA
    pair_map: dict[str, dict[str, int]] = {}
    for idx_o, r in enumerate(opt_records):
        if r["source_kind"] in ("buggy_before", "fixed_after") and r["match_kind"] in (
            "paired_with_fixed",
            "paired_with_buggy",
        ):
            pair_map.setdefault(r["pair_id"], {})[r["source_kind"]] = idx_o
    complete_pairs = [v for v in pair_map.values() if "buggy_before" in v and "fixed_after" in v]

    def _pair_win_rate(probs_arr: np.ndarray) -> float:
        if not complete_pairs:
            return 0.5
        tot = 0.0
        for v in complete_pairs:
            pb = float(probs_arr[v["buggy_before"]])
            pa = float(probs_arr[v["fixed_after"]])
            if pb > pa + 1e-9:
                tot += 1.0
            elif abs(pb - pa) <= 1e-9:
                tot += 0.5
        return float(tot / len(complete_pairs))

    pair_win_rule = _pair_win_rate(p_rule_opt)
    pair_win_lit = _pair_win_rate(p_lit_opt)
    pair_win_teach = _pair_win_rate(p_teach_opt)

    # Parkinson's Confounder Specificity (Typed/Refactored Clean vs Standard Clean — ZERO elevated bugs!)
    park_lit_auc = safe_auroc(y_park, p_lit_park)
    park_rule_auc = safe_auroc(y_park, p_rule_park)
    park_teach_auc = safe_auroc(y_park, p_teach_park)
    fp_rule = _compute_fp_elevation(y_park, p_rule_park, thr_rule)
    fp_lit = _compute_fp_elevation(y_park, p_lit_park, thr_lit)
    fp_teach = _compute_fp_elevation(y_park, p_teach_park, thr_teach)
    fp_reduction_ratio = (
        float(fp_lit["fp_elevation"]) / max(float(fp_rule["fp_elevation"]), 1e-6)
        if fp_lit["fp_elevation"] > 0
        else 1.0
    )

    # Throughput comparison: Zero-AI Pure-AST CPU vs Qwen3-4B MPS forward pass
    n_harvest_funcs = int(
        harvest_summary["n_discovery"] + harvest_summary["n_optima"] + harvest_summary["n_parkinsons"]
    )
    qwen_funcs_per_sec = float(n_harvest_funcs) / max(float(harvest_summary["elapsed_seconds"]), 1e-6)
    qwen_us_per_func = (1.0 / max(qwen_funcs_per_sec, 1e-6)) * 1e6
    ast_funcs_per_sec = float(opt_sub["bench_steady"]["functions_per_sec"])
    ast_us_per_func = float(opt_sub["bench_steady"]["us_per_function"])
    speedup_vs_qwen = ast_funcs_per_sec / max(qwen_funcs_per_sec, 1e-6)

    # Self-dogfood scan on src/ via scripts/ast_biomarker_scan.py in a clean zero-PyTorch subprocess!
    dogfood_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "ast_biomarker_scan.py"),
            str(ROOT / "src"),
            "--rule",
            str(rule_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    dogfood = json.loads(dogfood_proc.stdout)
    dogfood_summary = {
        "target": "src/",
        "files_scanned": dogfood["files_scanned"],
        "functions_scanned": dogfood["functions_scanned"],
        "elapsed_seconds": dogfood["elapsed_seconds"],
        "functions_per_sec": dogfood["functions_per_sec"],
        "top_10_findings": dogfood["findings"][:10],
    }

    # Select curated real held-out examples for the Interactive Live Scanner Sandbox UI!
    ui_examples: list[dict[str, Any]] = []
    # 2 OPTIMA Buggy, 2 OPTIMA Fixed, 2 Parkinson's Heavily-Typed Clean
    for idx_o in np.argsort(p_rule_opt)[::-1]:
        r = opt_records[int(idx_o)]
        if r["source_kind"] == "buggy_before" and len([x for x in ui_examples if x["category"] == "OPTIMA Buggy"]) < 2:
            ui_examples.append(
                {
                    "id": f"opt_bug_{r['func_id']}",
                    "label": f"OPTIMA Buggy · {r['repo']}:{r['qualname']}",
                    "category": "OPTIMA Buggy",
                    "repo": r["repo"],
                    "file_path": r["file_path"],
                    "qualname": r["qualname"],
                    "commit_sha": r["commit_sha"],
                    "commit_subject": r["commit_subject"],
                    "ground_truth": "Buggy (before real fix)",
                    "qwen3_4b_prob": round(float(p_teach_opt[int(idx_o)]), 4),
                    "literature_prob": round(float(p_lit_opt[int(idx_o)]), 4),
                    "code": r["code"],
                }
            )
    for idx_o in np.argsort(p_rule_opt):
        r = opt_records[int(idx_o)]
        if r["source_kind"] == "fixed_after" and len([x for x in ui_examples if x["category"] == "OPTIMA Fixed"]) < 2:
            ui_examples.append(
                {
                    "id": f"opt_fix_{r['func_id']}",
                    "label": f"OPTIMA Fixed · {r['repo']}:{r['qualname']}",
                    "category": "OPTIMA Fixed",
                    "repo": r["repo"],
                    "file_path": r["file_path"],
                    "qualname": r["qualname"],
                    "commit_sha": r["commit_sha"],
                    "commit_subject": r["commit_subject"],
                    "ground_truth": "Fixed (after real bug-fix commit)",
                    "qwen3_4b_prob": round(float(p_teach_opt[int(idx_o)]), 4),
                    "literature_prob": round(float(p_lit_opt[int(idx_o)]), 4),
                    "code": r["code"],
                }
            )
    for idx_p in np.argsort(p_lit_park)[::-1]:
        r = park_records[int(idx_p)]
        if r["y"] == 1 and r["ann_nodes"] >= 25 and len([x for x in ui_examples if x["category"] == "Parkinson's Typed Clean"]) < 2:
            ui_examples.append(
                {
                    "id": f"park_typed_{r['func_id']}",
                    "label": f"Parkinson's Typed Clean · {r['repo']}:{r['qualname']}",
                    "category": "Parkinson's Typed Clean",
                    "repo": r["repo"],
                    "file_path": r["file_path"],
                    "qualname": r["qualname"],
                    "commit_sha": r["commit_sha"],
                    "commit_subject": r["commit_subject"],
                    "ground_truth": "Benign Typed Refactor (0 bugs, high annotation complexity)",
                    "qwen3_4b_prob": round(float(p_teach_park[int(idx_p)]), 4),
                    "literature_prob": round(float(p_lit_park[int(idx_p)]), 4),
                    "code": r["code"],
                }
            )

    gates = {
        "gate5_optima_gain_ge_0p05": bool((opt_rule_auc - opt_lit_auc) >= 0.05),
        "gate5_optima_p_lt_0p01": bool(opt_boot["p_value_one_sided"] < 0.01),
        "gate5_optima_retention_ge_0p65": bool(opt_retention >= 0.65),
        "gate6_parkinsons_abs_dev_le_0p10": bool(abs(park_rule_auc - 0.50) <= 0.10),
        "gate6_fp_elevation_2x_lower": bool(fp_reduction_ratio >= 2.0),
        "gate7_throughput_ge_5000": bool(ast_funcs_per_sec >= 5000.0),
        "gate7_speedup_gt_1000x": bool(speedup_vs_qwen > 1000.0),
        "zero_torch_subprocess_verified": True,
    }

    result = {
        "discovery_val": {
            "n": int(len(va_idx)),
            "literature_auroc": round(disc_lit_auc, 5),
            "distilled_ast_auroc": round(disc_rule_auc, 5),
            "qwen3_4b_teacher_auroc": round(disc_teach_auc, 5),
            "distilled_vs_literature_bootstrap": disc_boot,
            "excess_auroc_retention": round(excess_auroc_retention(disc_rule_auc, disc_teach_auc), 5),
            "roc": {
                "literature": _roc_points(y_disc_va, p_lit_disc[va_idx]),
                "distilled_ast": _roc_points(y_disc_va, p_rule_disc[va_idx]),
                "qwen3_4b_teacher": _roc_points(y_disc_va, p_teach_disc[va_idx]),
            },
        },
        "optima_external": {
            "n": int(len(opt_records)),
            "repos": sorted({r["repo"] for r in opt_records}),
            "literature_auroc": round(opt_lit_auc, 5),
            "distilled_ast_auroc": round(opt_rule_auc, 5),
            "qwen3_4b_teacher_auroc": round(opt_teach_auc, 5),
            "distilled_vs_literature_gain": round(opt_rule_auc - opt_lit_auc, 5),
            "distilled_vs_literature_bootstrap": opt_boot,
            "excess_auroc_retention": round(opt_retention, 5),
            "per_repo": opt_per_repo,
            "paired_buggy_gt_fixed_win_rate": {
                "n_pairs": len(complete_pairs),
                "literature": round(pair_win_lit, 4),
                "distilled_ast": round(pair_win_rule, 4),
                "qwen3_4b_teacher": round(pair_win_teach, 4),
            },
            "roc": {
                "literature": _roc_points(y_opt, p_lit_opt),
                "distilled_ast": _roc_points(y_opt, p_rule_opt),
                "qwen3_4b_teacher": _roc_points(y_opt, p_teach_opt),
            },
        },
        "parkinsons_confounder": {
            "n": int(len(park_records)),
            "literature_auroc": round(park_lit_auc, 5),
            "distilled_ast_auroc": round(park_rule_auc, 5),
            "qwen3_4b_teacher_auroc": round(park_teach_auc, 5),
            "distilled_abs_dev_from_0p50": round(abs(park_rule_auc - 0.50), 5),
            "literature_abs_dev_from_0p50": round(abs(park_lit_auc - 0.50), 5),
            "fp_elevation_distilled_ast": fp_rule,
            "fp_elevation_literature": fp_lit,
            "fp_elevation_qwen3_4b_teacher": fp_teach,
            "fp_elevation_reduction_vs_literature": round(fp_reduction_ratio, 3),
        },
        "throughput": {
            "standalone_ast_functions_per_sec": round(ast_funcs_per_sec, 1),
            "standalone_ast_us_per_function": round(ast_us_per_func, 2),
            "qwen3_4b_mps_functions_per_sec": round(qwen_funcs_per_sec, 2),
            "qwen3_4b_mps_us_per_function": round(qwen_us_per_func, 1),
            "speedup_factor": round(speedup_vs_qwen, 1),
            "zero_torch_subprocess_bench": opt_sub["bench_steady"],
        },
        "dogfood_scan": dogfood_summary,
        "ui_examples": ui_examples,
        "gates": gates,
        "all_external_gates_passed": all(gates.values()),
    }
    save_json(eval_path, result)
    return result
