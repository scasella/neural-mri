"""Move 3 (Zero-GPU Stage B): Cross-Kingdom Periodic Table — CellGemma Transcriptome <->
Qwen3-4B / Granite-3.1-2B Prose System-Atlas & Dynamical Operator Synthesis.

ZERO-TORCH GUARANTEE:
  Pure NumPy / SciPy / scikit-learn / stdlib. Reads ONLY Stage A cached
  ``move3_live_harvest.npz`` + ``bio_perturbation_atlas_64.json``, locked
  ``system_atlas`` v1/v1.1 artifacts, locked ``system_atlas_discovery_probe``
  JSONs, and locked Wave 1 ``gene_atlas_cache.npz``.

STRICT SPLIT HYGIENE:
  - Lineage-LEACE, PCA bases, and Cross-Kingdom Procrustes/CCA bridges are fit
    strictly on ``bio_tr`` (48 cases: 6/archetype, 12/lineage) and evaluated
    zero-shot on held-out ``bio_te`` (16 cases: 2/archetype, 4/lineage), plus
    leakage-free 4-fold cross-validation across all 64 cases for 8x8 matrix power.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest, pearsonr, spearmanr, wilcoxon
from sklearn.decomposition import PCA

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR, DEFAULT_SEED, ROOT, read_json, save_json
from neural_mri.cellgemma.wave2_prompts import LINEAGES, WAVE2_DIR
from neural_mri.platonic_engine import PlatonicTransferEngine, leace_erase
from neural_mri.system_atlas.corpus_atlas import ALL_DOMAINS, ARCHETYPES, load_saved_corpus
from neural_mri.system_atlas.counter_torque_v1_1 import fit_v1_1_counter_torque_system
from neural_mri.system_atlas.discovery_probe import (
    _canonical_and_procrustes,
    _canonical_svd,
    _effective_rank,
    _exact_mantel_offdiag_perm,
    _exact_mantel_sym_28,
    _frob_cos,
    _row_normalize,
)


def _r4(x: float) -> float:
    return round(float(x), 4)


def _fmt_p(p: float) -> float:
    return float(f"{float(p):.3e}")


def _archetype_lineage_snr(X: np.ndarray, arch_y: np.ndarray, lin_y: np.ndarray) -> dict[str, float]:
    """Between-archetype vs between-lineage variance ratio (Shai-style factor SNR)."""
    mu = X.mean(axis=0, keepdims=True)
    tot_var = float(np.mean(np.sum((X - mu) ** 2, axis=1)))
    ba = 0.0
    for a in range(8):
        m = arch_y == a
        if np.any(m):
            ba += float(np.sum(m)) * float(np.sum((X[m].mean(axis=0) - mu.ravel()) ** 2))
    ba /= max(len(X), 1)
    bl = 0.0
    for l in range(len(LINEAGES)):
        m = lin_y == l
        if np.any(m):
            bl += float(np.sum(m)) * float(np.sum((X[m].mean(axis=0) - mu.ravel()) ** 2))
    bl /= max(len(X), 1)
    snr = ba / max(bl, 1e-12)
    return {
        "between_arch_var": _r4(ba),
        "between_lineage_var": _r4(bl),
        "total_var": _r4(tot_var),
        "arch_to_lineage_snr": _r4(snr),
    }


def _nearest_centroid_acc(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
) -> tuple[float, np.ndarray]:
    Xn_tr = _row_normalize(X_tr)
    Xn_te = _row_normalize(X_te)
    C = np.zeros((8, X_tr.shape[1]), dtype=np.float64)
    for a in range(8):
        m = y_tr == a
        if np.any(m):
            v = Xn_tr[m].mean(axis=0)
            C[a] = v / max(float(np.linalg.norm(v)), 1e-12)
    preds = np.argmax(Xn_te @ C.T, axis=1)
    return float(np.mean(preds == y_te)), preds


def _fit_lineage_leace_split(
    X_tr: np.ndarray,
    lin_tr: np.ndarray,
    *X_splits: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], dict[str, Any]]:
    """Exact Lineage-LEACE erasing 4-lineage one-hot carrier + representation norm strictly on train."""
    C = np.zeros((len(X_tr), len(LINEAGES) + 1), dtype=np.float64)
    for i, li in enumerate(lin_tr):
        C[i, int(li)] = 1.0
    C[:, -1] = np.linalg.norm(X_tr, axis=1)
    res = leace_erase(X_tr, C, *X_splits, tol=1e-9)
    twice = res.transform(res.X_train)
    idemp_err = float(np.max(np.abs(twice - res.X_train)))
    audit = {
        "rank": int(res.rank),
        "max_proj_residual": _fmt_p(res.max_proj_residual),
        "max_cov_residual": _fmt_p(res.max_cov_residual),
        "idempotence_error": _fmt_p(idemp_err),
    }
    return res.X_train, res.X_splits, audit


def _fit_ridge_procrustes_bridge(
    X_src_tr: np.ndarray,
    Y_dst_tr: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered Ridge -> Orthogonal Procrustes linear map from src (N, d1) to dst (N, d2)."""
    mu_x = X_src_tr.mean(axis=0, keepdims=True)
    mu_y = Y_dst_tr.mean(axis=0, keepdims=True)
    Xc = X_src_tr - mu_x
    Yc = Y_dst_tr - mu_y
    # Ridge map W = (Xc^T Xc + alpha I)^-1 Xc^T Yc
    d1 = Xc.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d1), Xc.T @ Yc)
    return W, mu_x, mu_y, Xc @ W


def _orthogonal_procrustes_map(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthogonal Procrustes R minimizing ||Xc R - Yc||_F on matched dimensions (d x d)."""
    mu_x = X_tr.mean(axis=0, keepdims=True)
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    Xc = _row_normalize(X_tr - mu_x)
    Yc = _row_normalize(Y_tr - mu_y)
    U, _, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R = U @ Vt
    return R, mu_x, mu_y


def _load_locked_prose_system() -> dict[str, Any]:
    """Reconstruct exact locked v1.1 prose Quotient Atlas (Qwen3-4B L20, Granite-3.1-2B L22)."""
    cases, _, _ = load_saved_corpus({"out": ROOT / "artifacts" / "system_atlas"})
    arr = np.load(ROOT / "artifacts/system_atlas/quotient_atlas_arrays.npz", allow_pickle=False)
    act_q = np.load(ROOT / "artifacts/system_atlas/activations_qwen/atlas_states.npz", allow_pickle=False)
    act_g = np.load(ROOT / "artifacts/system_atlas/activations_granite/atlas_states.npz", allow_pickle=False)
    try:
        tr_idx = arr["tr_idx"].astype(np.int64)
        va_idx = arr["va_idx"].astype(np.int64)
        opt_idx = arr["opt_idx"].astype(np.int64)
        sys_fit = fit_v1_1_counter_torque_system(
            cases=cases,
            st_q=dict(act_q),
            st_g=dict(act_g),
            qa=dict(arr),
            tr_idx=tr_idx,
            n_bootstrap=20,
            seed=DEFAULT_SEED,
        )
        # Reconstruct consensus M_rem full 12D singular basis Ur_c (u1..u6 quantum numbers + u7..u12 complement!)
        qcu_c = sys_fit["qcu_c"].astype(np.float64)
        dqru_c = sys_fit["dqru_c"].astype(np.float64)
        diff_c = dqru_c[tr_idx, 0, :] - 0.5 * (dqru_c[tr_idx, 1, :] + dqru_c[tr_idx, 2, :])
        Mr_c = (qcu_c[tr_idx].T @ diff_c) / float(len(tr_idx))
        Ur_c, sr_c, Vr_c = _canonical_svd(Mr_c)
        U6_c = Ur_c[:, :6]  # (12, 6) u1..u6
        U6_comp_c = Ur_c[:, 6:]  # (12, 6) u7..u12

        # Reconstruct exact 5D Mendeleev residual projector P_{A1..A8}^perp strictly on tr_idx consensus centroids
        arch_all = np.array([int(c["archetype_idx"]) for c in cases], dtype=np.int64)
        C_tr = np.stack([qcu_c[tr_idx][arch_all[tr_idx] == a].mean(axis=0) for a in range(8)], axis=0)
        M_tr = C_tr - C_tr.mean(axis=0, keepdims=True)
        U_cent, s_cent, _ = np.linalg.svd(M_tr.T, full_matrices=True)
        rank_cent = int(np.sum(s_cent > 1e-8))
        Q_arch_c = U_cent[:, :rank_cent]
        Q_perp_c = U_cent[:, rank_cent:]  # (12, 5)
        P_perp_c = Q_perp_c @ Q_perp_c.T
        perp5_audit = {
            "centroid_rank": rank_cent,
            "perp_dim": int(Q_perp_c.shape[1]),
            "max_orth_err": _fmt_p(float(np.max(np.abs(Q_arch_c.T @ Q_perp_c)))),
            "max_idempotence_err": _fmt_p(float(np.max(np.abs(P_perp_c @ P_perp_c - P_perp_c)))),
            "max_centroid_null_err": _fmt_p(float(np.max(np.abs(P_perp_c @ M_tr.T)))),
        }

        bio_idx = np.array([i for i, c in enumerate(cases) if c["domain"] == "Biology_Physiology"], dtype=np.int64)
        nonbio_disc_idx = np.array(
            [i for i, c in enumerate(cases) if c["domain"] != "Biology_Physiology" and i not in set(opt_idx.tolist())],
            dtype=np.int64,
        )
        return {
            "cases": cases,
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "opt_idx": opt_idx,
            "bio_idx": bio_idx,
            "nonbio_disc_idx": nonbio_disc_idx,
            "arch_all": arch_all,
            "qcu_q": sys_fit["qcu_q"].astype(np.float64),
            "qcu_g": sys_fit["qcu_g"].astype(np.float64),
            "qcu_c": qcu_c,
            "Ur_c": Ur_c.astype(np.float64),
            "U6_c": U6_c.astype(np.float64),
            "U6_comp_c": U6_comp_c.astype(np.float64),
            "z6_c": (qcu_c @ U6_c).astype(np.float64),
            "z6_comp_c": (qcu_c @ U6_comp_c).astype(np.float64),
            "z12_modes_c": (qcu_c @ Ur_c).astype(np.float64),
            "Q_perp_c": Q_perp_c.astype(np.float64),
            "z_perp5_c": (qcu_c @ Q_perp_c).astype(np.float64),
            "perp5_audit": perp5_audit,
            "dq_int_c": (dqru_c[:, 0, :] - dqru_c[:, 1, :]).astype(np.float64),
            "dqru_c": dqru_c,
        }
    finally:
        arr.close()
        act_q.close()
        act_g.close()


def run_cross_kingdom_atlas(
    wave2_dir: Path = WAVE2_DIR,
    out_dir: Path = WAVE2_DIR,
    seed: int = DEFAULT_SEED,
    n_perm: int = 5000,
    n_perm_mantel: int = 10000,
) -> dict[str, Any]:
    """Execute Move 3 Cross-Kingdom Periodic Table & Operator Synthesis (zero-torch, seed=42)."""
    assert "torch" not in sys.modules, "Move 3 Stage B analyzer must never import torch"
    t0 = time.perf_counter()

    bio_atlas = read_json(wave2_dir / "bio_perturbation_atlas_64.json")
    meta = read_json(wave2_dir / "move3_harvest_meta.json")
    arr = np.load(wave2_dir / "move3_live_harvest.npz", allow_pickle=False)
    try:
        layers = [int(x) for x in arr["layers"]]
        h_last = arr["h_last_f16"].astype(np.float64)  # (448, L, 2560)
        h_pool = arr["h_pool_f16"].astype(np.float64)  # (448, L, 2560)
        log_odds = arr["log_odds_f16"].astype(np.float64)  # (448, 19881)
    finally:
        arr.close()

    # Reshape into (64 cases, 7 slots, ...) where slot order is [s1, s2, s3, s4, stabilize, backfire, mismatch]
    slot_names = ("s1", "s2", "s3", "s4", "stabilize", "backfire", "mismatch")
    slot_to_i = {s: i for i, s in enumerate(slot_names)}
    n_cases = 64
    n_layers = len(layers)
    H_last = np.zeros((n_cases, 7, n_layers, 2560), dtype=np.float64)
    H_pool = np.zeros((n_cases, 7, n_layers, 2560), dtype=np.float64)
    LO_all = np.zeros((n_cases, 7, log_odds.shape[1]), dtype=np.float64)
    for r in meta["records"]:
        ci = int(r["case_index"])
        si = slot_to_i[r["slot"]]
        pi = int(r["index"])
        H_last[ci, si] = h_last[pi]
        H_pool[ci, si] = h_pool[pi]
        LO_all[ci, si] = log_odds[pi]

    arch_to_i = {a: i for i, a in enumerate(ARCHETYPES)}
    lin_to_i = {l: i for i, l in enumerate(LINEAGES)}
    arch_y = np.array([arch_to_i[c["archetype"]] for c in bio_atlas["cases"]], dtype=np.int64)
    lin_y = np.array([lin_to_i[c["lineage"]] for c in bio_atlas["cases"]], dtype=np.int64)
    bio_tr = np.array(bio_atlas["bio_tr_idx"], dtype=np.int64)
    bio_te = np.array(bio_atlas["bio_te_idx"], dtype=np.int64)
    cv_folds = np.array(bio_atlas["cv_folds"], dtype=np.int64)

    # Load locked prose system_atlas & discovery_probe references
    prose = _load_locked_prose_system()
    ep_ref = read_json(ROOT / "artifacts/system_atlas_discovery_probe/eigenpairs_quantum_numbers.json")
    tm_ref = read_json(ROOT / "artifacts/system_atlas_discovery_probe/transmutation_matrix.json")
    iso_ref = read_json(ROOT / "artifacts/system_atlas_discovery_probe/isotopes_audit.json")

    # -----------------------------------------------------------------------
    # Test 3.1: Lineage-LEACE Cone Opening & A1..A8 Depth Emergence (L17..L41)
    # -----------------------------------------------------------------------
    depth_rows: list[dict[str, Any]] = []
    best_layer_idx = layers.index(23)
    best_oof_acc = -1.0

    # We evaluate crisis delta x_crisis = h(s4) - h(s1) (matching system_atlas crisis escalation shift)
    # AND raw crisis state h(s4) across all 6 layers!
    layer_clean_crisis: dict[int, np.ndarray] = {}
    layer_clean_audit: dict[int, dict[str, Any]] = {}

    for li, lnum in enumerate(layers):
        X_s4 = H_last[:, 3, li, :]  # (64, 2560)
        X_delta = H_last[:, 3, li, :] - H_last[:, 0, li, :]  # s4 - s1 (64, 2560)

        # Raw cone & SNR on s4 and delta
        s4_u = _row_normalize(X_s4)
        raw_cos_s4 = float((np.sum(s4_u @ s4_u.T) - n_cases) / (n_cases * (n_cases - 1)))
        d_u = _row_normalize(X_delta)
        raw_cos_delta = float((np.sum(d_u @ d_u.T) - n_cases) / (n_cases * (n_cases - 1)))

        snr_s4_before = _archetype_lineage_snr(X_s4, arch_y, lin_y)
        snr_d_before = _archetype_lineage_snr(X_delta, arch_y, lin_y)

        # Strict bio_tr -> bio_te Lineage-LEACE on BOTH s4 and delta
        X_tr_c, (X_te_c, X_all_c), aud_d = _fit_lineage_leace_split(X_delta[bio_tr], lin_y[bio_tr], X_delta[bio_te], X_delta)
        Xs4_tr_c, (Xs4_te_c, Xs4_all_c), aud_s4 = _fit_lineage_leace_split(X_s4[bio_tr], lin_y[bio_tr], X_s4[bio_te], X_s4)

        snr_s4_after = _archetype_lineage_snr(Xs4_all_c, arch_y, lin_y)
        snr_d_after = _archetype_lineage_snr(X_all_c, arch_y, lin_y)

        acc_te_raw, _ = _nearest_centroid_acc(X_delta[bio_tr], arch_y[bio_tr], X_delta[bio_te], arch_y[bio_te])
        acc_te_leace, _ = _nearest_centroid_acc(X_tr_c, arch_y[bio_tr], X_te_c, arch_y[bio_te])
        acc_s4_te_leace, _ = _nearest_centroid_acc(Xs4_tr_c, arch_y[bio_tr], Xs4_te_c, arch_y[bio_te])

        # 4-fold leakage-free out-of-fold CV accuracy
        oof_preds_d = np.zeros(n_cases, dtype=np.int64)
        oof_preds_s4 = np.zeros(n_cases, dtype=np.int64)
        for fold in range(4):
            f_te = np.where(cv_folds == fold)[0]
            f_tr = np.where(cv_folds != fold)[0]
            ftr_c, (fte_c,), _ = _fit_lineage_leace_split(X_delta[f_tr], lin_y[f_tr], X_delta[f_te])
            _, p_d = _nearest_centroid_acc(ftr_c, arch_y[f_tr], fte_c, arch_y[f_te])
            oof_preds_d[f_te] = p_d

            ftr_s, (fte_s,), _ = _fit_lineage_leace_split(X_s4[f_tr], lin_y[f_tr], X_s4[f_te])
            _, p_s = _nearest_centroid_acc(ftr_s, arch_y[f_tr], fte_s, arch_y[f_te])
            oof_preds_s4[f_te] = p_s

        oof_acc_d = float(np.mean(oof_preds_d == arch_y))
        oof_acc_s4 = float(np.mean(oof_preds_s4 == arch_y))
        oof_p_d = float(binomtest(int(np.sum(oof_preds_d == arch_y)), n_cases, 0.125, alternative="greater").pvalue)
        te_p_d = float(binomtest(int(round(acc_te_leace * len(bio_te))), len(bio_te), 0.125, alternative="greater").pvalue)

        layer_clean_crisis[lnum] = X_all_c
        layer_clean_audit[lnum] = aud_d
        if oof_acc_d > best_oof_acc:
            best_oof_acc = oof_acc_d
            best_layer_idx = li

        depth_rows.append(
            {
                "layer": lnum,
                "depth_frac": round((lnum + 1) / 42.0, 4),
                "raw_cone_cos_s4": _r4(raw_cos_s4),
                "raw_cone_cos_delta_s4_s1": _r4(raw_cos_delta),
                "snr_s4_before_leace": snr_s4_before["arch_to_lineage_snr"],
                "snr_s4_after_leace": snr_s4_after["arch_to_lineage_snr"],
                "snr_delta_before_leace": snr_d_before["arch_to_lineage_snr"],
                "snr_delta_after_leace": snr_d_after["arch_to_lineage_snr"],
                "nc_acc_bio_te_raw_delta": _r4(acc_te_raw),
                "nc_acc_bio_te_leace_delta": _r4(acc_te_leace),
                "nc_acc_bio_te_leace_p": _fmt_p(te_p_d),
                "nc_acc_bio_te_leace_s4": _r4(acc_s4_te_leace),
                "nc_acc_oof64_leace_delta": _r4(oof_acc_d),
                "nc_acc_oof64_leace_p": _fmt_p(oof_p_d),
                "nc_acc_oof64_leace_s4": _r4(oof_acc_s4),
                "leace_audit_delta": aud_d,
                "leace_audit_s4": aud_s4,
            }
        )

    # Pick anchor layer L23 (54.8% PLE/KV transition) and also record best layer
    anchor_layer = 23
    anchor_li = layers.index(anchor_layer)
    best_layer = layers[best_layer_idx]

    # Build helper for locked continuous isotope axis evaluation (A2 & A6 from isotopes_audit.json!)
    def _eval_isotope_axis(
        short_code: str,
        arch_idx_val: int,
        custom_plus_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        mask = np.where(arch_y == arch_idx_val)[0]
        cids = [bio_atlas["cases"][i]["case_id"] for i in mask]

        # Pull exact locked consensus prose scores from isotopes_audit.json
        arch_entry = next(
            p for p in iso_ref["b2_within_archetype_isotopes"]["per_archetype"] if p["short"] == short_code
        )
        prose_score_map: dict[str, float] = {}
        prose_pole_map: dict[str, int] = {}
        for rec in arch_entry["pole_plus_subsystems"]:
            if rec["domain"] == "Biology_Physiology":
                prose_score_map[rec["case_id"]] = 0.5 * (float(rec["score_qwen"]) + float(rec["score_granite"]))
                prose_pole_map[rec["case_id"]] = 1
        for rec in arch_entry["pole_minus_subsystems"]:
            if rec["domain"] == "Biology_Physiology":
                prose_score_map[rec["case_id"]] = 0.5 * (float(rec["score_qwen"]) + float(rec["score_granite"]))
                prose_pole_map[rec["case_id"]] = 0

        y_cont = np.array([prose_score_map[cid] for cid in cids], dtype=np.float64)
        y_pole = np.array([prose_pole_map[cid] for cid in cids], dtype=np.int64)
        y_med = (y_cont >= float(np.median(y_cont))).astype(np.int64)
        y_bin = (
            np.array([1 if cid in custom_plus_ids else 0 for cid in cids], dtype=np.int64)
            if custom_plus_ids is not None
            else y_pole
        )

        # Evaluate on L23 clean crisis delta (s4 - s1), L23 clean s4 state, and 19,881-gene LO delta
        X_del = _row_normalize(layer_clean_crisis[anchor_layer][mask])
        X_s4_raw = H_last[mask, 3, anchor_li, :]
        _, (X_s4_c,), _ = _fit_lineage_leace_split(H_last[bio_tr, 3, anchor_li, :], lin_y[bio_tr], X_s4_raw)
        X_s4_n = _row_normalize(X_s4_c)
        X_lo_n = _row_normalize(LO_all[mask, 3, :] - LO_all[mask, 0, :])

        def _score_view(Xv: np.ndarray, p_seed: int) -> dict[str, Any]:
            Xc = Xv - Xv.mean(axis=0, keepdims=True)
            pc1 = np.linalg.svd(Xc, full_matrices=False)[0][:, 0]
            # Leakage-free LOO intercept-free continuous projection score s_j = <x_j - mu_{-j}, w_{-j}>
            # (omits the N=8 LOO mean offset y_bar_{-j} = (sum y - y_j)/(N-1), which is mechanically -1 correlated with y_j!)
            preds_cont = np.zeros(len(mask), dtype=np.float64)
            loo_hits_bin = 0
            loo_hits_med = 0
            for j in range(len(mask)):
                tr_m = np.arange(len(mask)) != j
                Xtr_j = Xv[tr_m]
                mu_j = Xtr_j.mean(axis=0, keepdims=True)
                Xtr_jc = Xtr_j - mu_j
                y_j = y_cont[tr_m] - float(np.mean(y_cont[tr_m]))
                # Unit-norm weighted direction w_{-j} from training-7 continuous prose scores
                w_j = Xtr_jc.T @ y_j
                w_j /= max(float(np.linalg.norm(w_j)), 1e-12)
                preds_cont[j] = float(np.dot((Xv[j] - mu_j.ravel()), w_j))

                # Binary LOO nearest centroid (locked binary pole)
                if np.any(y_bin[tr_m] == 1) and np.any(y_bin[tr_m] == 0):
                    c1 = Xv[tr_m][y_bin[tr_m] == 1].mean(axis=0)
                    c0 = Xv[tr_m][y_bin[tr_m] == 0].mean(axis=0)
                    p_b = 1 if np.dot(Xv[j], c1 / max(np.linalg.norm(c1), 1e-12)) > np.dot(Xv[j], c0 / max(np.linalg.norm(c0), 1e-12)) else 0
                    if p_b == y_bin[j]:
                        loo_hits_bin += 1
                # Balanced median-split LOO nearest centroid
                c1m = Xv[tr_m][y_med[tr_m] == 1].mean(axis=0)
                c0m = Xv[tr_m][y_med[tr_m] == 0].mean(axis=0)
                p_m = 1 if np.dot(Xv[j], c1m / max(np.linalg.norm(c1m), 1e-12)) > np.dot(Xv[j], c0m / max(np.linalg.norm(c0m), 1e-12)) else 0
                if p_m == y_med[j]:
                    loo_hits_med += 1

            r_loo, p_loo = pearsonr(preds_cont, y_cont)
            rho_loo, prho_loo = spearmanr(preds_cont, y_cont)
            r_pc1_cont = abs(float(pearsonr(pc1, y_cont)[0]))
            r_pc1_bin = abs(float(pearsonr(pc1, y_bin.astype(float))[0]))
            # Exact permutation p-value (5,000 perms) for |PC1 r| with continuous prose score
            rng_iso = np.random.default_rng(p_seed)
            pc1_c = pc1 - float(np.mean(pc1))
            pc1_n = max(float(np.linalg.norm(pc1_c)), 1e-12)
            yc_c = y_cont - float(np.mean(y_cont))
            yc_n = max(float(np.linalg.norm(yc_c)), 1e-12)
            n_pi = 5000
            perm_idx = np.argsort(rng_iso.random((n_pi, len(mask))), axis=1)
            null_pc1 = np.abs((yc_c[perm_idx] @ pc1_c) / (pc1_n * yc_n))
            p_pc1_cont = float((np.sum(null_pc1 >= r_pc1_cont - 1e-12) + 1) / (n_pi + 1))
            return {
                "loo_dir_r": _r4(float(r_loo) if np.isfinite(r_loo) else 0.0),
                "loo_dir_p": _fmt_p(float(p_loo) if np.isfinite(p_loo) else 1.0),
                "loo_dir_spearman": _r4(float(rho_loo) if np.isfinite(rho_loo) else 0.0),
                "loo_dir_spearman_p": _fmt_p(float(prho_loo) if np.isfinite(prho_loo) else 1.0),
                "abs_pc1_r_with_prose_score": _r4(r_pc1_cont),
                "abs_pc1_perm5k_p": _fmt_p(p_pc1_cont),
                "abs_pc1_r_with_binary_label": _r4(r_pc1_bin),
                "loo_binary_hits": int(loo_hits_bin),
                "loo_binary_acc": _r4(loo_hits_bin / float(len(mask))),
                "loo_median_split_hits": int(loo_hits_med),
                "loo_median_split_acc": _r4(loo_hits_med / float(len(mask))),
            }

        v_del = _score_view(X_del, seed + 900 + arch_idx_val * 10 + 1)
        v_s4 = _score_view(X_s4_n, seed + 900 + arch_idx_val * 10 + 2)
        v_lo = _score_view(X_lo_n, seed + 900 + arch_idx_val * 10 + 3)

        # Also preserve legacy prose PC1 correlation metric
        Q_prose = prose["qcu_c"][prose["bio_idx"][mask]]
        pc1_prose = np.linalg.svd(Q_prose - Q_prose.mean(axis=0, keepdims=True), full_matrices=False)[0][:, 0]
        pc1_cg = np.linalg.svd(X_del - X_del.mean(axis=0, keepdims=True), full_matrices=False)[0][:, 0]
        pc1_r_prose = abs(float(pearsonr(pc1_prose, pc1_cg)[0]))

        return {
            "archetype": short_code,
            "anchor_layer": anchor_layer,
            "n_cases": int(len(mask)),
            "prose_scores_by_case": {cid: _r4(float(prose_score_map[cid])) for cid in cids},
            "locked_pole_counts": {"plus": int(np.sum(y_pole == 1)), "minus": int(np.sum(y_pole == 0))},
            "cellgemma_loo_acc": v_del["loo_binary_acc"],
            "cellgemma_loo_hits": v_del["loo_binary_hits"],
            "abs_pc1_corr_with_prose_a2": _r4(pc1_r_prose),
            "abs_pc1_corr_with_prose_score": v_del["abs_pc1_r_with_prose_score"],
            "abs_pc1_corr_with_a2_isotope_label": v_del["abs_pc1_r_with_binary_label"],
            "l23_delta_s4_minus_s1": v_del,
            "l23_s4_state": v_s4,
            "deg_log_odds_19881": v_lo,
        }

    # Check Probe B's A2 Isotope (A2+ Proteostasis/Recovery: biol_A2_01,02,05,08 vs A2- Transport/Slot: 03,04,06,07)
    a2_plus_ids = {"biol_A2_01", "biol_A2_02", "biol_A2_05", "biol_A2_08"}
    a2_isotope_check = _eval_isotope_axis("A2", 1, custom_plus_ids=a2_plus_ids)
    a2_isotope_check["a2_plus_cases"] = sorted(a2_plus_ids)
    a2_isotope_check["a2_minus_cases"] = [
        bio_atlas["cases"][i]["case_id"]
        for i in np.where(arch_y == 1)[0]
        if bio_atlas["cases"][i]["case_id"] not in a2_plus_ids
    ]

    # Wild-Postmortem-Vindicated A6 Continuous Isotope Check ("Slow Cumulative Reserve Erosion vs. Abrupt Cliff")
    a6_isotope_check = _eval_isotope_axis("A6", 5, custom_plus_ids=None)

    # -----------------------------------------------------------------------
    # Test 3.2: Prose <-> Transcriptome Cross-Kingdom Bridge & 6D Quantum Numbers
    # -----------------------------------------------------------------------
    # Fit strictly on bio_tr (48 cases), evaluate zero-shot on bio_te (16 cases) AND 4-fold OOF (64 cases)!
    # Evaluate on both L23 (PLE transition anchor) and L29 (deep KV-shared global) — pick primary = L23
    def _eval_cross_kingdom_layer(lnum: int) -> dict[str, Any]:
        li = layers.index(lnum)
        X_raw = H_last[:, 3, li, :] - H_last[:, 0, li, :]  # (64, 2560)
        # Fit Lineage-LEACE + 12D PCA strictly on bio_tr
        X_tr_c, (X_te_c, X_all_c), leace_aud = _fit_lineage_leace_split(
            X_raw[bio_tr], lin_y[bio_tr], X_raw[bio_te], X_raw
        )
        pca12 = PCA(n_components=12, random_state=seed)
        Z_tr = pca12.fit_transform(X_tr_c)
        Z_te = pca12.transform(X_te_c)

        # Target prose representations on exact paired 64 Biology_Physiology cases
        bio_prose_idx = prose["bio_idx"]
        Q_q = prose["qcu_q"][bio_prose_idx]  # (64, 12)
        Q_g = prose["qcu_g"][bio_prose_idx]
        Q_c = prose["qcu_c"][bio_prose_idx]
        Z6_c = prose["z6_c"][bio_prose_idx]  # (64, 6) u1..u6
        Z6_comp_c = prose["z6_comp_c"][bio_prose_idx]  # (64, 6) u7..u12
        Z12_modes_c = prose["z12_modes_c"][bio_prose_idx]  # (64, 12) u1..u12
        Z_perp5_c = prose["z_perp5_c"][bio_prose_idx]  # (64, 5) P_{A1..A8}^perp

        def _bridge_eval(Y_all: np.ndarray, label: str) -> dict[str, Any]:
            # Ridge + Procrustes bridge strictly fit on bio_tr -> zero-shot bio_te
            W, mx, my, _ = _fit_ridge_procrustes_bridge(Z_tr, Y_all[bio_tr], alpha=2.5)
            Y_te_hat = (Z_te - mx) @ W + my
            Y_te_true = Y_all[bio_te]

            # Orthogonal Procrustes alignment on Z_tr -> Y_tr (if d matches)
            r_flat, p_flat = pearsonr(Y_te_hat.ravel(), Y_te_true.ravel())
            # Per-case cosine similarity on held-out bio_te
            cos_te = np.sum(_row_normalize(Y_te_hat) * _row_normalize(Y_te_true), axis=1)
            # Cross-kingdom twin retrieval on bio_te (16 candidates: chance Top-1 = 6.25%, Top-3 = 18.75%)
            sim_te = _row_normalize(Y_te_hat) @ _row_normalize(Y_te_true).T
            ranks_te = np.argsort(-sim_te, axis=1)
            top1_te = float(np.mean([ranks_te[k, 0] == k for k in range(len(bio_te))]))
            top3_te = float(np.mean([k in ranks_te[k, :3] for k in range(len(bio_te))]))

            # 4-fold leakage-free OOF predictions across all 64 cases for full 8x8 centroid Mantel power
            Y_oof = np.zeros_like(Y_all, dtype=np.float64)
            for fold in range(4):
                f_te = np.where(cv_folds == fold)[0]
                f_tr = np.where(cv_folds != fold)[0]
                ftr_c, (fte_c,), _ = _fit_lineage_leace_split(X_raw[f_tr], lin_y[f_tr], X_raw[f_te])
                p_f = PCA(n_components=12, random_state=seed)
                ztr_f = p_f.fit_transform(ftr_c)
                zte_f = p_f.transform(fte_c)
                Wf, mxf, myf, _ = _fit_ridge_procrustes_bridge(ztr_f, Y_all[f_tr], alpha=2.5)
                Y_oof[f_te] = (zte_f - mxf) @ Wf + myf

            r_oof, p_oof = pearsonr(Y_oof.ravel(), Y_all.ravel())
            # 8-element centroid cosine matrix (CellGemma OOF predicted vs Prose true)
            C_cg = np.zeros((8, Y_all.shape[1]), dtype=np.float64)
            C_pr = np.zeros((8, Y_all.shape[1]), dtype=np.float64)
            for a in range(8):
                m = arch_y == a
                C_cg[a] = Y_oof[m].mean(axis=0)
                C_pr[a] = Y_all[m].mean(axis=0)
            C_cg_n = _row_normalize(C_cg)
            C_pr_n = _row_normalize(C_pr)
            cent_cos_mat = C_cg_n @ C_pr_n.T  # (8, 8)
            diag_mean = float(np.mean(np.diag(cent_cos_mat)))
            off_mask = ~np.eye(8, dtype=bool)
            off_mean = float(np.mean(cent_cos_mat[off_mask]))

            # 5,000-perm Mantel test on diagonal trace of 8x8 centroid alignment
            rng_m = np.random.default_rng(seed)
            perms = np.argsort(rng_m.random((n_perm, 8)), axis=1)
            null_diag = np.mean(cent_cos_mat[np.arange(8)[None, :], perms], axis=1)
            p_cent = float((np.sum(null_diag >= diag_mean - 1e-12) + 1) / (n_perm + 1))

            # Canonical correlations (top-3 CCA on bio_tr -> evaluated on bio_te via SVD of whitened cross-cov)
            Zt_c = Z_tr - Z_tr.mean(axis=0, keepdims=True)
            Yt_c = Y_all[bio_tr] - Y_all[bio_tr].mean(axis=0, keepdims=True)
            Sx = (Zt_c.T @ Zt_c) / len(bio_tr) + 0.5 * np.eye(Zt_c.shape[1])
            Sy = (Yt_c.T @ Yt_c) / len(bio_tr) + 0.5 * np.eye(Yt_c.shape[1])
            Sxy = (Zt_c.T @ Yt_c) / len(bio_tr)
            # Symmetric inverse square roots
            ex, Vx = np.linalg.eigh(Sx)
            ey, Vy = np.linalg.eigh(Sy)
            Sx_m = Vx @ np.diag(1.0 / np.sqrt(np.clip(ex, 1e-9, None))) @ Vx.T
            Sy_m = Vy @ np.diag(1.0 / np.sqrt(np.clip(ey, 1e-9, None))) @ Vy.T
            Ucca, _, Vtcca = np.linalg.svd(Sx_m @ Sxy @ Sy_m, full_matrices=False)
            A_cca = Sx_m @ Ucca[:, :6]
            B_cca = Sy_m @ Vtcca[:6, :].T
            te_u = (Z_te - Z_tr.mean(axis=0, keepdims=True)) @ A_cca
            te_v = (Y_te_true - Y_all[bio_tr].mean(axis=0, keepdims=True)) @ B_cca
            cca_te_corrs = [
                round(float(pearsonr(te_u[:, k], te_v[:, k])[0]), 4)
                for k in range(min(6, te_u.shape[1], te_v.shape[1]))
            ]

            return {
                "target": label,
                "bio_te_procrustes_r": _r4(float(r_flat)),
                "bio_te_procrustes_p": _fmt_p(float(p_flat)),
                "bio_te_mean_cos": _r4(float(np.mean(cos_te))),
                "bio_te_twin_top1": _r4(top1_te),
                "bio_te_twin_top3": _r4(top3_te),
                "bio_te_cca_top6_corrs": cca_te_corrs,
                "bio_te_cca_mean_top3": _r4(float(np.mean(cca_te_corrs[:3]))),
                "oof64_procrustes_r": _r4(float(r_oof)),
                "oof64_procrustes_p": _fmt_p(float(p_oof)),
                "centroid_8x8_diag_mean_cos": _r4(diag_mean),
                "centroid_8x8_offdiag_mean_cos": _r4(off_mean),
                "centroid_8x8_perm5k_p": _fmt_p(p_cent),
                "centroid_8x8_cos_matrix": [[_r4(v) for v in row] for row in cent_cos_mat],
                "Y_te_hat": Y_te_hat,
                "Y_oof": Y_oof,
            }

        res_q = _bridge_eval(Q_q, "Qwen3-4B_L20_12D")
        res_g = _bridge_eval(Q_g, "Granite-3.1-2B_L22_12D")
        res_c = _bridge_eval(Q_c, "Consensus_12D")

        # Full 12D continuous modes (u1..u6 quantum numbers vs. u7..u12 complement) + 5D P_{A1..A8}^perp!
        Z12_te_hat = res_c["Y_te_hat"] @ prose["Ur_c"]
        Z12_oof_hat = res_c["Y_oof"] @ prose["Ur_c"]
        Z6_te_hat = Z12_te_hat[:, :6]
        Z6_oof_hat = Z12_oof_hat[:, :6]
        Z6_comp_te_hat = Z12_te_hat[:, 6:]
        Z6_comp_oof_hat = Z12_oof_hat[:, 6:]
        Z_perp5_te_hat = res_c["Y_te_hat"] @ prose["Q_perp_c"]
        Z_perp5_oof_hat = res_c["Y_oof"] @ prose["Q_perp_c"]

        qn12_rows = []
        for k in range(12):
            r_te_k, p_te_k = pearsonr(Z12_te_hat[:, k], Z12_modes_c[bio_te, k])
            r_oof_k, p_oof_k = pearsonr(Z12_oof_hat[:, k], Z12_modes_c[:, k])
            qn12_rows.append(
                {
                    "quantum_mode": f"u{k+1}",
                    "block": "u1_to_u6" if k < 6 else "u7_to_u12",
                    "bio_te_r": _r4(float(r_te_k)),
                    "bio_te_p": _fmt_p(float(p_te_k)),
                    "oof64_r": _r4(float(r_oof_k)),
                    "oof64_p": _fmt_p(float(p_oof_k)),
                }
            )
        qn_rows = qn12_rows[:6]

        def _audit_continuous_subspace(
            Y_hat_oof: np.ndarray,
            Y_true_all: np.ndarray,
            Y_hat_te: np.ndarray,
            Y_true_te: np.ndarray,
            perm_seed: int,
        ) -> dict[str, Any]:
            r_dir_oof, p_dir_oof = pearsonr(Y_hat_oof.ravel(), Y_true_all.ravel())
            r_dir_te, p_dir_te = pearsonr(Y_hat_te.ravel(), Y_true_te.ravel())
            cc_oof, r_proc_oof, _ = _canonical_and_procrustes(Y_hat_oof, Y_true_all)
            # 1,000-perm Procrustes null on OOF predictions
            rng_s = np.random.default_rng(perm_seed)
            n_p_sub = 1000
            null_rp = np.zeros(n_p_sub, dtype=np.float64)
            A0 = Y_hat_oof - Y_hat_oof.mean(axis=0, keepdims=True)
            B0 = Y_true_all - Y_true_all.mean(axis=0, keepdims=True)
            denom = max(float(np.linalg.norm(A0) * np.linalg.norm(B0)), 1e-12)
            for pi in range(n_p_sub):
                perm = rng_s.permutation(len(A0))
                null_rp[pi] = float(np.sum(np.linalg.svd(A0.T @ B0[perm], compute_uv=False)) / denom)
            p_proc = float((np.sum(null_rp >= r_proc_oof - 1e-12) + 1) / (n_p_sub + 1))
            var_frac = float(np.sum(Y_true_all ** 2) / max(float(np.sum(Q_c ** 2)), 1e-12))
            return {
                "dim": int(Y_true_all.shape[1]),
                "prose_bio_var_frac": _r4(var_frac),
                "bio_te_direct_r": _r4(float(r_dir_te)),
                "bio_te_direct_p": _fmt_p(float(p_dir_te)),
                "oof64_direct_r": _r4(float(r_dir_oof)),
                "oof64_direct_p": _fmt_p(float(p_dir_oof)),
                "oof64_procrustes_r": _r4(float(r_proc_oof)),
                "oof64_procrustes_perm1k_p": _fmt_p(p_proc),
                "oof64_procrustes_null_mean": _r4(float(np.mean(null_rp))),
                "oof64_cca_corrs": [_r4(float(x)) for x in cc_oof],
                "oof64_mean_cca": _r4(float(np.mean(cc_oof))),
            }

        subspace_comp = {
            "u1_to_u6_6d": _audit_continuous_subspace(
                Z6_oof_hat, Z6_c, Z6_te_hat, Z6_c[bio_te], seed + 101 + lnum
            ),
            "u7_to_u12_6d_complement": _audit_continuous_subspace(
                Z6_comp_oof_hat, Z6_comp_c, Z6_comp_te_hat, Z6_comp_c[bio_te], seed + 202 + lnum
            ),
            "perp5d_orthogonal_to_A1_A8": _audit_continuous_subspace(
                Z_perp5_oof_hat, Z_perp5_c, Z_perp5_te_hat, Z_perp5_c[bio_te], seed + 303 + lnum
            ),
            "full_12d_quotient": _audit_continuous_subspace(
                res_c["Y_oof"], Q_c, res_c["Y_te_hat"], Q_c[bio_te], seed + 404 + lnum
            ),
            "perp5_projector_audit": prose["perp5_audit"],
        }
        # Also evaluate a direct dedicated Ridge bridge trained straight onto 5D P_perp (without 12D bottleneck)
        Z_perp5_direct_oof = np.zeros_like(Z_perp5_c)
        for fold in range(4):
            f_te = np.where(cv_folds == fold)[0]
            f_tr = np.where(cv_folds != fold)[0]
            ftr_c, (fte_c,), _ = _fit_lineage_leace_split(X_raw[f_tr], lin_y[f_tr], X_raw[f_te])
            pf = PCA(n_components=12, random_state=seed)
            Wf, mxf, myf, _ = _fit_ridge_procrustes_bridge(pf.fit_transform(ftr_c), Z_perp5_c[f_tr], alpha=2.5)
            Z_perp5_direct_oof[f_te] = (pf.transform(fte_c) - mxf) @ Wf + myf
        W_p5, mx_p5, my_p5, _ = _fit_ridge_procrustes_bridge(Z_tr, Z_perp5_c[bio_tr], alpha=2.5)
        Z_perp5_direct_te = (Z_te - mx_p5) @ W_p5 + my_p5
        subspace_comp["perp5d_dedicated_direct_bridge"] = _audit_continuous_subspace(
            Z_perp5_direct_oof, Z_perp5_c, Z_perp5_direct_te, Z_perp5_c[bio_te], seed + 505 + lnum
        )

        # Out-of-Kingdom Zero-Shot Transfer: CellGemma Bio -> Non-Biology Prose & Unseen OPTIMA Engineering!
        def _ook_transfer(target_pool_idx: np.ndarray, pool_name: str) -> dict[str, Any]:
            # Compute 8 centroids strictly from NON-BIOLOGICAL prose domains (zero biology cases!)
            Q_pool = _row_normalize(prose["qcu_c"][target_pool_idx])
            y_pool = prose["arch_all"][target_pool_idx]
            C_ext = np.zeros((8, 12), dtype=np.float64)
            for a in range(8):
                v = Q_pool[y_pool == a].mean(axis=0)
                C_ext[a] = v / max(float(np.linalg.norm(v)), 1e-12)
            # Decode held-out bio_te and OOF-64 against external non-biological centroids
            pred_te = np.argmax(_row_normalize(res_c["Y_te_hat"]) @ C_ext.T, axis=1)
            pred_oof = np.argmax(_row_normalize(res_c["Y_oof"]) @ C_ext.T, axis=1)
            acc_te = float(np.mean(pred_te == arch_y[bio_te]))
            acc_oof = float(np.mean(pred_oof == arch_y))
            p_te = float(binomtest(int(np.sum(pred_te == arch_y[bio_te])), len(bio_te), 0.125, alternative="greater").pvalue)
            p_oof = float(binomtest(int(np.sum(pred_oof == arch_y)), n_cases, 0.125, alternative="greater").pvalue)
            # Also in locked 6D Quantum Number subspace
            Q6_pool = _row_normalize(prose["z6_c"][target_pool_idx])
            C6_ext = np.zeros((8, 6), dtype=np.float64)
            for a in range(8):
                v = Q6_pool[y_pool == a].mean(axis=0)
                C6_ext[a] = v / max(float(np.linalg.norm(v)), 1e-12)
            acc_oof_6d = float(np.mean(np.argmax(_row_normalize(Z6_oof_hat) @ C6_ext.T, axis=1) == arch_y))
            return {
                "external_target_pool": pool_name,
                "n_external_cases": int(len(target_pool_idx)),
                "bio_te_8way_acc": _r4(acc_te),
                "bio_te_binom_p": _fmt_p(p_te),
                "oof64_8way_acc": _r4(acc_oof),
                "oof64_binom_p": _fmt_p(p_oof),
                "oof64_6d_quantum_acc": _r4(acc_oof_6d),
                "chance": 0.125,
            }

        ook_nonbio = _ook_transfer(prose["nonbio_disc_idx"], "NonBiology_5_Discovery_Domains")
        ook_optima = _ook_transfer(prose["opt_idx"], "Unseen_OPTIMA_Software_and_PowerGrid")

        # Strip numpy arrays before JSON output
        for d in (res_q, res_g, res_c):
            d.pop("Y_te_hat", None)
            d.pop("Y_oof", None)

        return {
            "layer": lnum,
            "leace_audit": leace_aud,
            "qwen3_bridge": res_q,
            "granite_bridge": res_g,
            "consensus_bridge": res_c,
            "quantum_numbers_6d": qn_rows,
            "quantum_numbers_12d": qn12_rows,
            "quantum_numbers_mean_oof_r": _r4(float(np.mean([r["oof64_r"] for r in qn_rows]))),
            "quantum_numbers_u7_to_u12_mean_oof_r": _r4(float(np.mean([r["oof64_r"] for r in qn12_rows[6:]]))),
            "subspace_comparison_6d_vs_comp6d_vs_perp5d": subspace_comp,
            "out_of_kingdom_transfer": {
                "to_nonbio_discovery": ook_nonbio,
                "to_unseen_optima_engineering": ook_optima,
            },
        }

    bridge_l23 = _eval_cross_kingdom_layer(23)
    bridge_l29 = _eval_cross_kingdom_layer(29)

    # -----------------------------------------------------------------------
    # Test 3.3: Biological Counter-Torque (M_rem^bio, M_post^bio) & Curl (J_curl^bio)
    # -----------------------------------------------------------------------
    # Construct LEACE-cleaned 12D biological crisis quotient space on L23 (fit strictly on bio_tr!)
    H23 = H_last[:, :, anchor_li, :]  # (64, 7, 2560): s1,s2,s3,s4,stab,back,mis
    X_s1 = H23[:, 0, :]
    X_s2 = H23[:, 1, :]
    X_s3 = H23[:, 2, :]
    X_s4 = H23[:, 3, :]
    X_stab = H23[:, 4, :]
    X_back = H23[:, 5, :]
    X_mis = H23[:, 6, :]

    # Crisis escalation vectors relative to healthy lineage steady state s1
    D_s2 = X_s2 - X_s1
    D_s3 = X_s3 - X_s1
    D_s4 = X_s4 - X_s1  # crisis peak
    # Intervention shifts relative to crisis peak s4
    Rem_stab = X_stab - X_s4
    Rem_back = X_back - X_s4
    Rem_mis = X_mis - X_s4
    # Post-intervention state relative to healthy s1 (so origin = healthy steady state!)
    Post_stab = X_stab - X_s1
    Post_back = X_back - X_s1
    Post_mis = X_mis - X_s1

    # Fit Lineage-LEACE strictly on bio_tr crisis states D_s4 and apply identical projector to all steps & interventions
    C_tr_lin = np.zeros((len(bio_tr), len(LINEAGES) + 1), dtype=np.float64)
    for k, idx in enumerate(bio_tr):
        C_tr_lin[k, int(lin_y[idx])] = 1.0
    C_tr_lin[:, -1] = np.linalg.norm(D_s4[bio_tr], axis=1)
    leace_dyn = leace_erase(
        D_s4[bio_tr],
        C_tr_lin,
        D_s2,
        D_s3,
        D_s4,
        Rem_stab,
        Rem_back,
        Rem_mis,
        Post_stab,
        Post_back,
        Post_mis,
        tol=1e-9,
    )
    D2_c, D3_c, D4_c, Rs_c, Rb_c, Rm_c, Ps_c, Pb_c, Pm_c = leace_dyn.X_splits

    # Fit 12D crisis PCA basis strictly on bio_tr (matching K=12 in system_atlas)
    pca_dyn = PCA(n_components=12, random_state=seed)
    pca_dyn.fit(D4_c[bio_tr])
    mu_dyn = pca_dyn.mean_
    W_dyn = pca_dyn.components_.T  # (2560, 12)

    def _proj_q(X: np.ndarray) -> np.ndarray:
        return (X - mu_dyn) @ W_dyn

    def _proj_dq(dX: np.ndarray) -> np.ndarray:
        return dX @ W_dyn

    Q_s2 = _proj_q(D2_c)
    Q_s3 = _proj_q(D3_c)
    Q_s4 = _proj_q(D4_c)
    Q_crisis_u = _row_normalize(Q_s4)  # (64, 12)

    # Extended 20D remedy shift basis (matching M_rem shape 12 x 20 in discovery_probe!)
    R_stack_tr = np.vstack([Rs_c[bio_tr], Rb_c[bio_tr], Rm_c[bio_tr]])
    pca_rem20 = PCA(n_components=20, random_state=seed)
    pca_rem20.fit(R_stack_tr)
    dQ_rem_s = _row_normalize(pca_rem20.transform(Rs_c))
    dQ_rem_b = _row_normalize(pca_rem20.transform(Rb_c))
    dQ_rem_m = _row_normalize(pca_rem20.transform(Rm_c))

    # Post-intervention shifts projected into the SAME 12D crisis basis (for 12 x 12 M_post^bio sym/skew!)
    dQ_post_s = _row_normalize(_proj_dq(Rs_c))
    dQ_post_b = _row_normalize(_proj_dq(Rb_c))
    dQ_post_m = _row_normalize(_proj_dq(Rm_c))

    # Fit M_rem^bio (12x20) and M_post^bio (12x12) on bio_tr (and also report all64 for stability)
    diff_rem_tr = dQ_rem_s[bio_tr] - 0.5 * (dQ_rem_b[bio_tr] + dQ_rem_m[bio_tr])
    M_rem_bio = (Q_crisis_u[bio_tr].T @ diff_rem_tr) / float(len(bio_tr))
    _, s_rem_bio, _ = _canonical_svd(M_rem_bio)
    e_rem_bio = s_rem_bio ** 2
    cum_rem_bio = np.cumsum(e_rem_bio) / max(float(np.sum(e_rem_bio)), 1e-18)

    diff_post_tr = dQ_post_s[bio_tr] - 0.5 * (dQ_post_b[bio_tr] + dQ_post_m[bio_tr])
    M_post_bio = (Q_crisis_u[bio_tr].T @ diff_post_tr) / float(len(bio_tr))
    _, s_post_bio, _ = _canonical_svd(M_post_bio)
    e_post_bio = s_post_bio ** 2
    cum_post_bio = np.cumsum(e_post_bio) / max(float(np.sum(e_post_bio)), 1e-18)

    # Symmetric vs. Rotational Counter-Torque on M_post^bio (12 x 12) + analytical isotropic Gaussian null
    d_post = int(M_post_bio.shape[0])
    iso_skew_exp = math.sqrt((d_post - 1) / (2.0 * d_post))
    iso_sym_exp = math.sqrt((d_post + 1) / (2.0 * d_post))
    S_sym_bio = 0.5 * (M_post_bio + M_post_bio.T)
    A_skew_bio = 0.5 * (M_post_bio - M_post_bio.T)
    m_post_norm = max(float(np.linalg.norm(M_post_bio)), 1e-12)
    skew_frac_bio = float(np.linalg.norm(A_skew_bio) / m_post_norm)
    sym_frac_bio = float(np.linalg.norm(S_sym_bio) / m_post_norm)

    # Out-of-sample bilinear counter-torque verification on held-out bio_te (16 cases)!
    # Score(case, slot) = q_crisis^T M_rem_bio dq_rem_slot (strictly fit on bio_tr!)
    score_te_stab = np.sum((Q_crisis_u[bio_te] @ M_rem_bio) * dQ_rem_s[bio_te], axis=1)
    score_te_back = np.sum((Q_crisis_u[bio_te] @ M_rem_bio) * dQ_rem_b[bio_te], axis=1)
    score_te_mis = np.sum((Q_crisis_u[bio_te] @ M_rem_bio) * dQ_rem_m[bio_te], axis=1)
    wr_te_s_vs_b = float(np.mean(score_te_stab > score_te_back))
    wr_te_s_vs_m = float(np.mean(score_te_stab > score_te_mis))
    p_te_s_vs_b = float(binomtest(int(np.sum(score_te_stab > score_te_back)), len(bio_te), 0.5, alternative="greater").pvalue)
    p_te_s_vs_m = float(binomtest(int(np.sum(score_te_stab > score_te_mis)), len(bio_te), 0.5, alternative="greater").pvalue)

    # 5,000-permutation case-shuffle null on ||M_rem^bio||_F and ||A_skew^bio||_F
    rng_op = np.random.default_rng(seed)
    n_tr = len(bio_tr)
    frob_mrem_obs = float(np.linalg.norm(M_rem_bio))
    frob_askew_obs = float(np.linalg.norm(A_skew_bio))
    null_mrem = np.zeros(n_perm, dtype=np.float64)
    null_askew = np.zeros(n_perm, dtype=np.float64)
    Qtr = Q_crisis_u[bio_tr]
    for p_i in range(n_perm):
        perm = rng_op.permutation(n_tr)
        Mp_r = (Qtr.T @ diff_rem_tr[perm]) / float(n_tr)
        Mp_p = (Qtr.T @ diff_post_tr[perm]) / float(n_tr)
        null_mrem[p_i] = float(np.linalg.norm(Mp_r))
        null_askew[p_i] = float(np.linalg.norm(0.5 * (Mp_p - Mp_p.T)))
    p_mrem_norm = float((np.sum(null_mrem >= frob_mrem_obs - 1e-12) + 1) / (n_perm + 1))
    p_askew_norm = float((np.sum(null_askew >= frob_askew_obs - 1e-12) + 1) / (n_perm + 1))

    # Within-Crisis Escalation Helmholtz Decomposition: L^bio = S_grad^bio + J_curl^bio (s2 -> s3 -> s4)
    X_flow = np.vstack([Q_s2[bio_tr], Q_s3[bio_tr]])  # (2*48, 12)
    V_flow = np.vstack([Q_s3[bio_tr] - Q_s2[bio_tr], Q_s4[bio_tr] - Q_s3[bio_tr]])
    L_bio = np.linalg.solve(X_flow.T @ X_flow + 1.0 * np.eye(12), X_flow.T @ V_flow)  # (12, 12)
    S_grad_bio = 0.5 * (L_bio + L_bio.T)
    J_curl_bio = 0.5 * (L_bio - L_bio.T)
    helmholtz_sym_err = float(np.max(np.abs(S_grad_bio - S_grad_bio.T)))
    helmholtz_skew_err = float(np.max(np.abs(J_curl_bio + J_curl_bio.T)))
    helmholtz_recon_err = float(np.max(np.abs((S_grad_bio + J_curl_bio) - L_bio)))
    curl_frac_bio = float(np.linalg.norm(J_curl_bio) / max(float(np.linalg.norm(L_bio)), 1e-12))

    # Radial action rho = ||q_post|| / ||q_crisis|| (stabilize vs backfire vs mismatch across all 64 cases)
    # Note: in CellGemma, intervention prompt replaces "Unperturbed observation" with "Gene knockdown/activation",
    # so we measure radial norm of post-intervention state projected into crisis space relative to crisis peak!
    Q_post_s = _proj_q(Ps_c)
    Q_post_b = _proj_q(Pb_c)
    Q_post_m = _proj_q(Pm_c)
    q_norm = np.clip(np.linalg.norm(Q_s4, axis=1), 1e-9, None)
    rho_stab = np.linalg.norm(Q_post_s, axis=1) / q_norm
    rho_back = np.linalg.norm(Q_post_b, axis=1) / q_norm
    rho_mis = np.linalg.norm(Q_post_m, axis=1) / q_norm
    w_stat, w_p = wilcoxon(rho_stab, rho_back)
    # Also check directional pullback cosine: cos(q_post - q_crisis, -q_crisis) (higher = pulls back toward healthy!)
    pull_stab = np.sum(_row_normalize(Q_post_s - Q_s4) * (-Q_crisis_u), axis=1)
    pull_back = np.sum(_row_normalize(Q_post_b - Q_s4) * (-Q_crisis_u), axis=1)
    pull_mis = np.sum(_row_normalize(Q_post_m - Q_s4) * (-Q_crisis_u), axis=1)
    _, pull_p = wilcoxon(pull_stab, pull_back)

    prose_top6_mrem = ep_ref["a1_spectral_audit"]["M_rem"]["consensus"]["top6_energy_frac"]
    prose_skew_mpost = ep_ref["a1_spectral_audit"]["M_post"]["sym_vs_skew"]["skew_norm_frac_consensus"]
    od = tm_ref["c2_trajectory_curl"]["operator_decomposition"]
    prose_curl_frac = _r4(0.5 * (float(od["qwen_curl_norm_frac"]) + float(od["granite_curl_norm_frac"])))

    operators_report = {
        "anchor_layer": anchor_layer,
        "leace_dyn_audit": {
            "rank": int(leace_dyn.rank),
            "max_proj_residual": _fmt_p(leace_dyn.max_proj_residual),
            "max_cov_residual": _fmt_p(leace_dyn.max_cov_residual),
        },
        "M_rem_bio": {
            "shape": [12, 20],
            "singular_values": [_r4(x) for x in s_rem_bio],
            "effective_rank": _r4(_effective_rank(s_rem_bio)),
            "top6_energy_frac": _r4(float(cum_rem_bio[5])),
            "prose_reference_top6_energy_frac": prose_top6_mrem,
            "frob_norm": _r4(frob_mrem_obs),
            "perm_5k_p": _fmt_p(p_mrem_norm),
            "bio_te_stab_vs_back_win_rate": _r4(wr_te_s_vs_b),
            "bio_te_stab_vs_back_p": _fmt_p(p_te_s_vs_b),
            "bio_te_stab_vs_mis_win_rate": _r4(wr_te_s_vs_m),
            "bio_te_stab_vs_mis_p": _fmt_p(p_te_s_vs_m),
        },
        "M_post_bio": {
            "shape": [d_post, d_post],
            "singular_values": [_r4(x) for x in s_post_bio],
            "effective_rank": _r4(_effective_rank(s_post_bio)),
            "top6_energy_frac": _r4(float(cum_post_bio[5])),
            "sym_norm_frac": _r4(sym_frac_bio),
            "skew_norm_frac": _r4(skew_frac_bio),
            "isotropic_random_skew_norm_expectation": _r4(iso_skew_exp),
            "isotropic_random_sym_norm_expectation": _r4(iso_sym_exp),
            "skew_excess_over_isotropic_null": _r4(skew_frac_bio - iso_skew_exp),
            "operator_nonnull_verified": bool(p_askew_norm < 0.05),
            "prose_reference_skew_norm_frac": prose_skew_mpost,
            "askew_perm_5k_p": _fmt_p(p_askew_norm),
        },
        "helmholtz_escalation_curl": {
            "curl_norm_frac_J_over_L": _r4(curl_frac_bio),
            "prose_reference_curl_frac": prose_curl_frac,
            "sym_err": _fmt_p(helmholtz_sym_err),
            "skew_err": _fmt_p(helmholtz_skew_err),
            "recon_err": _fmt_p(helmholtz_recon_err),
        },
        "radial_action_and_pullback": {
            "rho_stabilize_mean": _r4(float(np.mean(rho_stab))),
            "rho_backfire_mean": _r4(float(np.mean(rho_back))),
            "rho_mismatch_mean": _r4(float(np.mean(rho_mis))),
            "rho_stab_minus_back": _r4(float(np.mean(rho_stab - rho_back))),
            "wilcoxon_rho_p": _fmt_p(float(w_p)),
            "pullback_cos_stabilize_mean": _r4(float(np.mean(pull_stab))),
            "pullback_cos_backfire_mean": _r4(float(np.mean(pull_back))),
            "pullback_cos_mismatch_mean": _r4(float(np.mean(pull_mis))),
            "wilcoxon_pullback_p": _fmt_p(float(pull_p)),
        },
    }

    # -----------------------------------------------------------------------
    # Test 3.4: Biological Backfire Transmutation T_ij^bio vs Prose T_ij & Static Block-Ising J_gh
    # -----------------------------------------------------------------------
    # Leakage-free 4-fold OOF decoding of post-intervention trajectories into the 8 archetypes!
    # We evaluate post-intervention shifted states q_after = q_crisis_u + alpha * dq_post (alpha=0.8 matching
    # discovery_probe's gamma trajectory consistency, AND direct q_post_u) against OOF-fit archetype centroids!
    tau = 0.20
    T_hard = {s: np.zeros((8, 8), dtype=np.float64) for s in ("stabilize", "backfire", "mismatch")}
    T_soft = {s: np.zeros((8, 8), dtype=np.float64) for s in ("stabilize", "backfire", "mismatch")}
    slot_raw_post = {"stabilize": Ps_c, "backfire": Pb_c, "mismatch": Pm_c}
    slot_raw_rem = {"stabilize": Rs_c, "backfire": Rb_c, "mismatch": Rm_c}

    for fold in range(4):
        f_te = np.where(cv_folds == fold)[0]
        f_tr = np.where(cv_folds != fold)[0]
        # Fit Lineage-LEACE + 12D PCA strictly on f_tr
        C_f = np.zeros((len(f_tr), len(LINEAGES) + 1), dtype=np.float64)
        for k, idx in enumerate(f_tr):
            C_f[k, int(lin_y[idx])] = 1.0
        C_f[:, -1] = np.linalg.norm(D_s4[f_tr], axis=1)
        l_f = leace_erase(
            D_s4[f_tr],
            C_f,
            D_s4[f_te],
            (X_stab - X_s1)[f_te],
            (X_back - X_s1)[f_te],
            (X_mis - X_s1)[f_te],
            tol=1e-9,
        )
        Xtr_f = l_f.X_train
        Xte_cr, Xte_s, Xte_b, Xte_m = l_f.X_splits
        p_f = PCA(n_components=12, random_state=seed)
        Qtr_f = _row_normalize(p_f.fit_transform(Xtr_f))
        C_arch = np.zeros((8, 12), dtype=np.float64)
        for a in range(8):
            v = Qtr_f[arch_y[f_tr] == a].mean(axis=0)
            C_arch[a] = v / max(float(np.linalg.norm(v)), 1e-12)

        for sname, Xte_post in (("stabilize", Xte_s), ("backfire", Xte_b), ("mismatch", Xte_m)):
            # Use post-intervention shift relative to fold mean of that slot (canceling intervention template offset)
            # Note: evaluate shift-perturbed state q_post = (Xte_post - Xte_cr) projected into crisis basis!
            dQ_f = _row_normalize(p_f.transform(Xte_post) - p_f.transform(Xte_cr))
            sims = dQ_f @ C_arch.T  # (16, 8)
            # Soft Boltzmann probabilities (tau = 0.20)
            logits = sims / tau
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            preds = np.argmax(sims, axis=1)
            for local_i, global_i in enumerate(f_te):
                a_src = int(arch_y[global_i])
                T_hard[sname][a_src, int(preds[local_i])] += 1.0
                T_soft[sname][a_src] += probs[local_i]

    # Row-normalize strictly to valid Markov matrices (each archetype has 8 cases)
    for sname in ("stabilize", "backfire", "mismatch"):
        T_hard[sname] /= np.clip(T_hard[sname].sum(axis=1, keepdims=True), 1e-12, None)
        T_soft[sname] /= np.clip(T_soft[sname].sum(axis=1, keepdims=True), 1e-12, None)

    # Compare CellGemma T_ij^bio (backfire) vs Consensus Prose T_ij (all512, soft & hard) via 10,000-perm Mantel!
    T_prose_soft_back = np.array(
        tm_ref["c1_transmutation_matrix"]["matrices"]["consensus_soft_all512"]["backfire"],
        dtype=np.float64,
    )
    T_prose_hard_back = np.array(
        tm_ref["c1_transmutation_matrix"]["matrices"]["consensus_hard_all512"]["backfire"],
        dtype=np.float64,
    )
    mantel_soft = _exact_mantel_offdiag_perm(T_soft["backfire"], T_prose_soft_back, n_perm=n_perm_mantel, seed=seed)
    mantel_hard = _exact_mantel_offdiag_perm(T_hard["backfire"], T_prose_hard_back, n_perm=n_perm_mantel, seed=seed + 1)

    # Check the 3 flagship prose backfire transitions (A5<->A6, A7->A2, A1->A5)
    Tb_s = T_soft["backfire"]
    Tb_h = T_hard["backfire"]
    flagship_transitions = {
        "A5_to_A6_soft": _r4(float(Tb_s[4, 5])),
        "A6_to_A5_soft": _r4(float(Tb_s[5, 4])),
        "A7_to_A2_soft": _r4(float(Tb_s[6, 1])),
        "A1_to_A5_soft": _r4(float(Tb_s[0, 4])),
        "A5_to_A6_hard": _r4(float(Tb_h[4, 5])),
        "A6_to_A5_hard": _r4(float(Tb_h[5, 4])),
        "A7_to_A2_hard": _r4(float(Tb_h[6, 1])),
        "A1_to_A5_hard": _r4(float(Tb_h[0, 4])),
        "uniform_offdiag_baseline": _r4(1.0 / 8.0),
    }

    # Test 3.4b: Intervention != Co-Expression Replication (Static Wave 1 Block-Ising J_gh vs T_ij^bio + T_ji^bio)
    w1_cache = np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False)
    try:
        w1_genes = [str(s) for s in w1_cache["gene_symbols"]]
        w1_top_idx = w1_cache["bsf_top_idx"].astype(np.int64)  # (19881, 4)
        w1_top_r = w1_cache["bsf_top_r_f16"].astype(np.float64)  # (19881, 4)
        J_ising_128 = w1_cache["ising_J"].astype(np.float64)  # (128, 128)
    finally:
        w1_cache.close()
    w1_g2i = {g: i for i, g in enumerate(w1_genes)}

    # Build sparse 128-block loading vector r_case in R^128 for each of the 64 biological cases from its crisis genes
    R_case_128 = np.zeros((n_cases, 128), dtype=np.float64)
    for ci, cdict in enumerate(bio_atlas["cases"]):
        genes_c = cdict["up_crisis_genes"] + cdict["down_crisis_genes"]
        for g in genes_c:
            if g in w1_g2i:
                gi = w1_g2i[g]
                for slot_k in range(4):
                    R_case_128[ci, w1_top_idx[gi, slot_k]] += w1_top_r[gi, slot_k]
        R_case_128[ci] /= max(float(np.linalg.norm(R_case_128[ci])), 1e-12)

    R_arch_128 = np.zeros((8, 128), dtype=np.float64)
    for a in range(8):
        v = R_case_128[arch_y == a].mean(axis=0)
        R_arch_128[a] = v / max(float(np.linalg.norm(v)), 1e-12)

    # Zero-diagonal static Block-Ising precision coupling between the 8 biological archetypes
    J_off = J_ising_128.copy()
    np.fill_diagonal(J_off, 0.0)
    J_arch_8x8 = R_arch_128 @ J_off @ R_arch_128.T
    Flux_bio_sym = 0.5 * (T_soft["backfire"] + T_soft["backfire"].T)
    mantel_ising_vs_flux = _exact_mantel_sym_28(Flux_bio_sym, J_arch_8x8, n_perm=n_perm_mantel, seed=seed + 2)

    transmutation_report = {
        "archetypes": list(ARCHETYPES),
        "boltzmann_tau": tau,
        "T_bio_soft_backfire": [[_r4(v) for v in row] for row in T_soft["backfire"]],
        "T_bio_hard_backfire": [[_r4(v) for v in row] for row in T_hard["backfire"]],
        "T_bio_soft_stabilize": [[_r4(v) for v in row] for row in T_soft["stabilize"]],
        "T_bio_soft_mismatch": [[_r4(v) for v in row] for row in T_soft["mismatch"]],
        "row_sums_max_err": _fmt_p(float(np.max(np.abs(T_soft["backfire"].sum(axis=1) - 1.0)))),
        "cross_kingdom_mantel_soft_vs_prose": mantel_soft,
        "cross_kingdom_mantel_hard_vs_prose": mantel_hard,
        "flagship_transitions": flagship_transitions,
        "static_block_ising_vs_interventional_flux": {
            "J_arch_8x8": [[_r4(v) for v in row] for row in J_arch_8x8],
            "mantel_28pairs": mantel_ising_vs_flux,
            "intervention_ne_coexpression_replicated": bool(mantel_ising_vs_flux["mantel_10k_p"] > 0.05),
        },
    }

    # -----------------------------------------------------------------------
    # Test 3.5: Interventional Shift Alignment (Source vs. Stab-Back & L23 <-> 128-Block BSF)
    # -----------------------------------------------------------------------
    # Build sparse 19,881 x 128 GrassmannianBSF pathway projection matrix B from Wave 1 locked cache
    B_bsf = np.zeros((len(w1_genes), 128), dtype=np.float64)
    for gi in range(len(w1_genes)):
        for slot_k in range(4):
            B_bsf[gi, int(w1_top_idx[gi, slot_k])] += float(w1_top_r[gi, slot_k])
    col_norms = np.clip(np.linalg.norm(B_bsf, axis=0, keepdims=True), 1e-12, None)
    B_bsf /= col_norms

    # Project CellGemma's decoded 19,881-gene interventional shifts into Wave 1's 128-block BSF pathway space
    dLO_stab = LO_all[:, 4, :] - LO_all[:, 3, :]  # (64, 19881)
    dLO_back = LO_all[:, 5, :] - LO_all[:, 3, :]
    dLO_mis = LO_all[:, 6, :] - LO_all[:, 3, :]
    B_stab = dLO_stab @ B_bsf  # (64, 128)
    B_back = dLO_back @ B_bsf  # (64, 128)
    B_mis = dLO_mis @ B_bsf  # (64, 128)
    B_int = B_stab - B_back  # (64, 128) stabilize - backfire differential shift

    # Internal L23 Lineage-LEACE interventional differential shift: Delta_h_stab - Delta_h_back
    H_int_l23 = Rs_c - Rb_c  # (64, 2560)

    # 3.5a: Source crisis state (s4-s1) vs. Interventional contrast (stab-back) cross-kingdom alignment to Prose!
    Y_prose_int_raw = prose["dq_int_c"][prose["bio_idx"]]  # (64, 20)
    pca_pi = PCA(n_components=12, random_state=seed)
    pca_pi.fit(Y_prose_int_raw[bio_tr])
    Y_prose_int12 = pca_pi.transform(Y_prose_int_raw)

    def _eval_int_to_prose(X_feat: np.ndarray, Y_target: np.ndarray, perm_seed: int) -> dict[str, Any]:
        Y_oof = np.zeros_like(Y_target, dtype=np.float64)
        for fold in range(4):
            f_te = np.where(cv_folds == fold)[0]
            f_tr = np.where(cv_folds != fold)[0]
            pf = PCA(n_components=min(12, len(f_tr) - 2, X_feat.shape[1]), random_state=seed)
            Wf, mxf, myf, _ = _fit_ridge_procrustes_bridge(pf.fit_transform(X_feat[f_tr]), Y_target[f_tr], alpha=2.5)
            Y_oof[f_te] = (pf.transform(X_feat[f_te]) - mxf) @ Wf + myf
        p0 = PCA(n_components=min(12, len(bio_tr) - 2, X_feat.shape[1]), random_state=seed)
        W0, mx0, my0, _ = _fit_ridge_procrustes_bridge(p0.fit_transform(X_feat[bio_tr]), Y_target[bio_tr], alpha=2.5)
        Y_te_hat = (p0.transform(X_feat[bio_te]) - mx0) @ W0 + my0
        r_te, p_te = pearsonr(Y_te_hat.ravel(), Y_target[bio_te].ravel())
        r_oof, p_oof = pearsonr(Y_oof.ravel(), Y_target.ravel())
        cc_oof, r_proc_oof, _ = _canonical_and_procrustes(Y_oof, Y_target)
        # 1,000-perm Procrustes null
        rng_p = np.random.default_rng(perm_seed)
        A0 = Y_oof - Y_oof.mean(axis=0, keepdims=True)
        B0 = Y_target - Y_target.mean(axis=0, keepdims=True)
        denom = max(float(np.linalg.norm(A0) * np.linalg.norm(B0)), 1e-12)
        null_rp = np.array(
            [
                float(np.sum(np.linalg.svd(A0.T @ B0[rng_p.permutation(len(A0))], compute_uv=False)) / denom)
                for _ in range(1000)
            ],
            dtype=np.float64,
        )
        p_proc = float((np.sum(null_rp >= r_proc_oof - 1e-12) + 1) / 1001.0)
        # 8x8 archetype centroid alignment on OOF interventional shifts
        C1 = _row_normalize(np.stack([Y_oof[arch_y == a].mean(axis=0) for a in range(8)], axis=0))
        C2 = _row_normalize(np.stack([Y_target[arch_y == a].mean(axis=0) for a in range(8)], axis=0))
        cmat = C1 @ C2.T
        diag_c = float(np.mean(np.diag(cmat)))
        rng_m = np.random.default_rng(perm_seed + 7)
        perms = np.argsort(rng_m.random((2000, 8)), axis=1)
        p_cent = float((np.sum(np.mean(cmat[np.arange(8)[None, :], perms], axis=1) >= diag_c - 1e-12) + 1) / 2001.0)
        return {
            "bio_te_direct_r": _r4(float(r_te)),
            "bio_te_direct_p": _fmt_p(float(p_te)),
            "oof64_direct_r": _r4(float(r_oof)),
            "oof64_direct_p": _fmt_p(float(p_oof)),
            "oof64_procrustes_r": _r4(float(r_proc_oof)),
            "oof64_procrustes_perm1k_p": _fmt_p(p_proc),
            "oof64_mean_cca": _r4(float(np.mean(cc_oof))),
            "centroid_8x8_diag_cos": _r4(diag_c),
            "centroid_8x8_perm2k_p": _fmt_p(p_cent),
        }

    int_l23_to_prose = _eval_int_to_prose(H_int_l23, Y_prose_int12, seed + 701)
    int_bsf_to_prose = _eval_int_to_prose(B_int, Y_prose_int12, seed + 702)
    # Also check Source crisis in 128-block BSF (s4 - s1) -> Prose 12D crisis for fair comparison
    B_crisis = (LO_all[:, 3, :] - LO_all[:, 0, :]) @ B_bsf
    source_bsf_to_prose = _eval_int_to_prose(B_crisis, prose["qcu_c"][prose["bio_idx"]], seed + 703)

    # 3.5b: Internal L23 Hidden Shifts <-> Decoded 128-Block GrassmannianBSF Shifts via PlatonicTransferEngine!
    # Strict case-level split: bio_tr (48 cases x 3 interventions = 144) -> bio_te (16 cases x 3 = 48 held-out)
    # 1) PlatonicTransferEngine unsupervised symmetrized CCA on paired (stabilize, backfire) shifts + all 3 slot pairs
    XA_u_tr = np.vstack([Rs_c[bio_tr], Rs_c[bio_tr], Rb_c[bio_tr]])  # (144, 2560)
    XA_v_tr = np.vstack([Rb_c[bio_tr], Rm_c[bio_tr], Rm_c[bio_tr]])
    XB_u_tr = np.vstack([B_stab[bio_tr], B_stab[bio_tr], B_back[bio_tr]])  # (144, 128)
    XB_v_tr = np.vstack([B_back[bio_tr], B_mis[bio_tr], B_mis[bio_tr]])

    XA_u_te = np.vstack([Rs_c[bio_te], Rs_c[bio_te], Rb_c[bio_te]])  # (48, 2560)
    XA_v_te = np.vstack([Rb_c[bio_te], Rm_c[bio_te], Rm_c[bio_te]])
    XB_u_te = np.vstack([B_stab[bio_te], B_stab[bio_te], B_back[bio_te]])  # (48, 128)
    XB_v_te = np.vstack([B_back[bio_te], B_mis[bio_te], B_mis[bio_te]])

    pte = PlatonicTransferEngine(
        n_pca=24,
        cca_ridge=0.10,
        max_cca_modes=12,
        min_r_ab=0.0,
        max_weights=8,
        n_boot=100,
        seed=seed,
    )
    pte.fit_unsupervised(XA_u_tr, XA_v_tr, XB_u_tr, XB_v_tr)
    # Transform held-out bio_te pair differences into the shared Platonic CCA manifold!
    ZA_diff_te = pte.transform_model("A", XA_u_te) - pte.transform_model("A", XA_v_te)  # (48, 12)
    ZB_diff_te = pte.transform_model("B", XB_u_te) - pte.transform_model("B", XB_v_te)  # (48, 12)
    # Stabilize - Backfire subset alone on held-out bio_te (first 16 pairs)
    ZA_sb_te = ZA_diff_te[: len(bio_te)]
    ZB_sb_te = ZB_diff_te[: len(bio_te)]

    r_pte_all48, p_pte_all48 = pearsonr(ZA_diff_te.ravel(), ZB_diff_te.ravel())
    cos_pte_all48 = float(np.mean(np.sum(_row_normalize(ZA_diff_te) * _row_normalize(ZB_diff_te), axis=1)))
    cc_pte_48, rproc_pte_48, _ = _canonical_and_procrustes(ZA_diff_te, ZB_diff_te)
    # Exact 1,000-perm Procrustes null on held-out 48 pairs
    rng_pte = np.random.default_rng(seed + 801)
    A_te0 = ZA_diff_te - ZA_diff_te.mean(axis=0, keepdims=True)
    B_te0 = ZB_diff_te - ZB_diff_te.mean(axis=0, keepdims=True)
    d_pte = max(float(np.linalg.norm(A_te0) * np.linalg.norm(B_te0)), 1e-12)
    null_pte = np.array(
        [
            float(np.sum(np.linalg.svd(A_te0.T @ B_te0[rng_pte.permutation(len(A_te0))], compute_uv=False)) / d_pte)
            for _ in range(1000)
        ],
        dtype=np.float64,
    )
    p_pte_proc = float((np.sum(null_pte >= rproc_pte_48 - 1e-12) + 1) / 1001.0)
    # Held-out twin retrieval across 48 pairs (chance Top-1 = 2.08%, Top-3 = 6.25%)
    sim_pte_48 = _row_normalize(ZA_diff_te) @ _row_normalize(ZB_diff_te).T
    rnk_pte_48 = np.argsort(-sim_pte_48, axis=1)
    pte_top1_48 = float(np.mean([rnk_pte_48[k, 0] == k for k in range(len(ZA_diff_te))]))
    pte_top3_48 = float(np.mean([k in rnk_pte_48[k, :3] for k in range(len(ZA_diff_te))]))
    mode_corrs_48 = [
        _r4(float(pearsonr(ZA_diff_te[:, k], ZB_diff_te[:, k])[0]))
        for k in range(min(6, ZA_diff_te.shape[1]))
    ]

    # Zero-shot L23 -> 128-Block BSF antisymmetric law transfer on stabilize vs. backfire (fit on bio_tr -> eval bio_te)
    law_l23 = pte.fit_sparse_antisymmetric_law(
        XA_win=Rs_c[bio_tr],
        XA_lose=Rb_c[bio_tr],
        source="A",
        max_weights=6,
    )
    law_bsf = pte.fit_sparse_antisymmetric_law(
        XB_win=B_stab[bio_tr],
        XB_lose=B_back[bio_tr],
        source="B",
        max_weights=6,
    )
    pte_zs = pte.evaluate_zero_shot_transfer(
        Rs_c[bio_te],
        Rb_c[bio_te],
        B_stab[bio_te],
        B_back[bio_te],
        law_A=law_l23,
        law_B=law_bsf,
        n_boot=200,
    )

    # Also direct Ridge decoding L23 single-intervention shift -> 128-block BSF shift on 48 held-out interventions!
    X_int_tr = np.vstack([Rs_c[bio_tr], Rb_c[bio_tr], Rm_c[bio_tr]])  # (144, 2560)
    Y_int_tr = np.vstack([B_stab[bio_tr], B_back[bio_tr], B_mis[bio_tr]])  # (144, 128)
    X_int_te = np.vstack([Rs_c[bio_te], Rb_c[bio_te], Rm_c[bio_te]])  # (48, 2560)
    Y_int_te = np.vstack([B_stab[bio_te], B_back[bio_te], B_mis[bio_te]])  # (48, 128)
    pca_l23_24 = PCA(n_components=24, random_state=seed)
    W_lb, mx_lb, my_lb, _ = _fit_ridge_procrustes_bridge(pca_l23_24.fit_transform(X_int_tr), Y_int_tr, alpha=50.0)
    Y_int_te_hat = (pca_l23_24.transform(X_int_te) - mx_lb) @ W_lb + my_lb
    r_lb_te, p_lb_te = pearsonr(Y_int_te_hat.ravel(), Y_int_te.ravel())
    ss_res_lb = float(np.sum((Y_int_te - Y_int_te_hat) ** 2))
    ss_tot_lb = float(np.sum((Y_int_te - Y_int_te.mean(axis=0, keepdims=True)) ** 2))
    r2_lb_te = 1.0 - ss_res_lb / max(ss_tot_lb, 1e-12)
    cos_lb_te = float(np.mean(np.sum(_row_normalize(Y_int_te_hat) * _row_normalize(Y_int_te), axis=1)))
    sim_lb = _row_normalize(Y_int_te_hat) @ _row_normalize(Y_int_te).T
    rnk_lb = np.argsort(-sim_lb, axis=1)
    lb_top1 = float(np.mean([rnk_lb[k, 0] == k for k in range(len(X_int_te))]))
    lb_top3 = float(np.mean([k in rnk_lb[k, :3] for k in range(len(X_int_te))]))

    interventional_alignment_report = {
        "anchor_layer": anchor_layer,
        "bsf_n_blocks": 128,
        "source_vs_interventional_to_prose": {
            "source_l23_crisis_to_prose_12d": {
                "oof64_direct_r": bridge_l23["consensus_bridge"]["oof64_procrustes_r"],
                "oof64_procrustes_r": bridge_l23["subspace_comparison_6d_vs_comp6d_vs_perp5d"]["full_12d_quotient"]["oof64_procrustes_r"],
                "oof64_procrustes_perm1k_p": bridge_l23["subspace_comparison_6d_vs_comp6d_vs_perp5d"]["full_12d_quotient"]["oof64_procrustes_perm1k_p"],
                "centroid_8x8_diag_cos": bridge_l23["consensus_bridge"]["centroid_8x8_diag_mean_cos"],
                "centroid_8x8_perm_p": bridge_l23["consensus_bridge"]["centroid_8x8_perm5k_p"],
            },
            "source_128block_bsf_to_prose_12d": source_bsf_to_prose,
            "interventional_l23_stab_minus_back_to_prose_dq": int_l23_to_prose,
            "interventional_128block_bsf_stab_minus_back_to_prose_dq": int_bsf_to_prose,
        },
        "platonic_engine_l23_to_128block_bsf": {
            "train_pairs_bio_tr": int(len(XA_u_tr)),
            "test_pairs_bio_te": int(len(XA_u_te)),
            "train_canon_corrs_top6": [_r4(float(x)) for x in pte.cca.canon_corrs[:6]],
            "bio_te_48pairs_direct_r": _r4(float(r_pte_all48)),
            "bio_te_48pairs_direct_p": _fmt_p(float(p_pte_all48)),
            "bio_te_48pairs_mean_cos": _r4(cos_pte_all48),
            "bio_te_48pairs_procrustes_r": _r4(float(rproc_pte_48)),
            "bio_te_48pairs_procrustes_perm1k_p": _fmt_p(p_pte_proc),
            "bio_te_48pairs_mode_corrs_top6": mode_corrs_48,
            "bio_te_48pairs_twin_top1": _r4(pte_top1_48),
            "bio_te_48pairs_twin_top3": _r4(pte_top3_48),
            "bio_te_stab_vs_back_16pairs_r": _r4(float(pearsonr(ZA_sb_te.ravel(), ZB_sb_te.ravel())[0])),
            "bio_te_stab_vs_back_16pairs_cos": _r4(float(np.mean(np.sum(_row_normalize(ZA_sb_te) * _row_normalize(ZB_sb_te), axis=1)))),
            "zero_shot_transfer_l23_to_bsf_win_rate": _r4(float(pte_zs["A_to_B_zero_shot"]["paired_win_rate"])),
            "zero_shot_transfer_l23_to_bsf_p": _fmt_p(float(pte_zs["A_to_B_zero_shot"]["p_binom"])),
            "zero_shot_transfer_bsf_to_l23_win_rate": _r4(float(pte_zs["B_to_A_zero_shot"]["paired_win_rate"])),
            "zero_shot_transfer_bsf_to_l23_p": _fmt_p(float(pte_zs["B_to_A_zero_shot"]["p_binom"])),
            "zero_shot_max_antisym_error": _fmt_p(max(float(pte_zs["A_to_B_zero_shot"]["max_antisym_error"]), float(pte_zs["B_to_A_zero_shot"]["max_antisym_error"]))),
            "within_l23_win_rate": _r4(float(pte_zs["A_to_A"]["paired_win_rate"])),
            "within_bsf_win_rate": _r4(float(pte_zs["B_to_B"]["paired_win_rate"])),
        },
        "direct_ridge_l23_to_128block_bsf_48_heldout": {
            "n_train_interventions": int(len(X_int_tr)),
            "n_test_interventions": int(len(X_int_te)),
            "bio_te_pearson_r": _r4(float(r_lb_te)),
            "bio_te_pearson_p": _fmt_p(float(p_lb_te)),
            "bio_te_r2": _r4(float(r2_lb_te)),
            "bio_te_mean_cos": _r4(cos_lb_te),
            "bio_te_retrieval_top1": _r4(lb_top1),
            "bio_te_retrieval_top3": _r4(lb_top3),
            "chance_top1": _r4(1.0 / len(X_int_te)),
            "chance_top3": _r4(3.0 / len(X_int_te)),
        },
    }

    summary = {
        "module": "cross_kingdom_periodic_table_move3",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "n_cases": n_cases,
        "n_train": int(len(bio_tr)),
        "n_test": int(len(bio_te)),
        "anchor_layer": anchor_layer,
        "best_oof_layer": best_layer,
        "test3_1_depth_emergence_and_a2_isotope": {
            "layers": depth_rows,
            "a2_isotope_check": a2_isotope_check,
            "a6_isotope_check": a6_isotope_check,
        },
        "test3_2_cross_kingdom_bridge": {
            "L23": bridge_l23,
            "L29": bridge_l29,
        },
        "test3_3_biological_counter_torque_and_curl": operators_report,
        "test3_4_backfire_transmutation_and_ising_null": transmutation_report,
        "test3_5_interventional_shift_and_bsf_alignment": interventional_alignment_report,
    }
    save_json(out_dir / "cross_kingdom_summary.json", summary)
    return summary


__all__ = ["run_cross_kingdom_atlas"]
