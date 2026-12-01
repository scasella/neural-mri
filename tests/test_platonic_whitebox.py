"""Unit tests for Platonic-Coordinate White-Box Test & Zero-Shot Cross-Architecture Transfer."""

from __future__ import annotations

import numpy as np
import pytest

from neural_mri.belief_kinematics.platonic_whitebox import (
    _apply_whitebox_model,
    compute_family1_kinematic_invariants,
    fit_and_apply_peel0,
    fit_platonic_whitebox_rule,
    fit_unsupervised_regularized_cca,
    verify_all_8_archives,
)


def test_peel0_exact_annihilation_velocity_displacement_and_eval():
    rng = np.random.default_rng(7)
    N, T, d = 120, 5, 32
    N_sent = N * T
    offsets = np.arange(0, N_sent + 1, T, dtype=np.int32)
    train_tids = np.arange(0, 90, dtype=np.int64)
    tr_sent_idx = np.arange(0, 90 * T, dtype=np.int64)

    C_traj = rng.normal(size=(N, 6))
    C_sent = np.repeat(C_traj, T, axis=0)
    C_sent[:, -1] = rng.normal(size=N_sent)

    W_c = rng.normal(size=(6, d))
    H0 = rng.normal(size=(N, d)).astype(np.float32)
    H_sents = (np.repeat(H0, T, axis=0) + (C_sent @ W_c) + 0.5 * rng.normal(size=(N_sent, d))).astype(np.float32)
    H_eval = (H0 + (C_traj @ W_c) + 0.5 * rng.normal(size=(N, d))).astype(np.float32)

    res = fit_and_apply_peel0(H0, H_eval, H_sents, offsets, C_sent, C_traj, tr_sent_idx, train_tids)
    assert res["residuals"]["vel_max_resid"] < 1e-5
    assert res["residuals"]["disp_max_resid"] < 1e-5
    assert res["residuals"]["eval_max_resid"] < 1e-5

    # Check held-out slice (tids >= 90) ALSO annihilated to < 1e-5!
    held_s = np.arange(90 * T, N_sent)
    assert float(np.max(np.abs(res["V_def0"][held_s].astype(np.float64) @ res["P_vel"]))) < 1e-5
    assert float(np.max(np.abs(res["D_def0"][held_s].astype(np.float64) @ res["P_disp"]))) < 1e-5
    assert float(np.max(np.abs(res["dHe_def0"][90:].astype(np.float64) @ res["P_eval"]))) < 1e-5

    # Verify exact LEACE zero-covariance on Discovery-Train: Cov(X_def0, C) == 0 (< 1e-5)!
    for X_def, C_mat, idx_tr_sub in (
        (res["V_def0"], C_sent, tr_sent_idx),
        (res["D_def0"], C_sent, tr_sent_idx),
        (res["dHe_def0"], C_traj, train_tids),
    ):
        Xm = X_def[idx_tr_sub].astype(np.float64)
        Xm -= Xm.mean(axis=0, keepdims=True)
        Cm = C_mat[idx_tr_sub].astype(np.float64)
        Cm -= Cm.mean(axis=0, keepdims=True)
        corr = np.abs(Cm.T @ Xm) / np.clip(np.outer(np.linalg.norm(Cm, axis=0), np.linalg.norm(Xm, axis=0)), 1e-12, None)
        assert float(np.max(corr)) < 1e-5


def test_unsupervised_cca_zero_label_recovery_and_zero_shot_transfer():
    rng = np.random.default_rng(123)
    n_tr_pairs, n_va_pairs, n_te_pairs = 240, 80, 120
    n_pairs = n_tr_pairs + n_va_pairs + n_te_pairs
    N = 2 * n_pairs
    d_A, d_B = 48, 36

    # Shared 4D Platonic latent factor Z_shared (win > lose along latent axes 0..2)
    Z_shared = rng.normal(size=(N, 4))
    idx_all = np.arange(N).reshape(n_pairs, 2)
    # Plant clear shared persuasion signal along latent axes 0 and 1
    Z_shared[idx_all[:, 0], 0] += 1.35
    Z_shared[idx_all[:, 0], 1] -= 1.05

    # Independent architecture-specific rotations Q_A, Q_B + model-specific orthogonal noise
    Q_A, _ = np.linalg.qr(rng.normal(size=(d_A, 4)), mode="reduced")
    Q_B, _ = np.linalg.qr(rng.normal(size=(d_B, 4)), mode="reduced")
    # Model-specific nuisance (predictive within A ONLY, orthogonal to B!)
    u_priv_A = rng.normal(size=d_A)
    u_priv_A -= Q_A @ (Q_A.T @ u_priv_A)
    u_priv_A /= np.linalg.norm(u_priv_A)
    priv_signal = rng.normal(size=N)
    priv_signal[idx_all[:, 0]] += 0.5

    Y_A = (Z_shared @ Q_A.T + 0.5 * np.outer(priv_signal, u_priv_A) + 0.35 * rng.normal(size=(N, d_A))).astype(np.float32)
    Y_B = (Z_shared @ Q_B.T + 0.35 * rng.normal(size=(N, d_B))).astype(np.float32)

    train_tids = idx_all[:n_tr_pairs].ravel()
    val_tids = idx_all[n_tr_pairs : n_tr_pairs + n_va_pairs].ravel()
    test_pairs = idx_all[n_tr_pairs + n_va_pairs :]

    # Fit CCA strictly UNSUPERVISED (takes ZERO labels!)
    cca = fit_unsupervised_regularized_cca(
        Y_A, Y_B, train_tids, val_tids, pca_dim=24, ridge=1e-2, max_modes=8, min_val_r=0.25, max_val_p=1e-4
    )
    assert cca["n_kept"] >= 3
    # Standardize per model strictly on Discovery-Train
    Za = cca["Z_A"]
    Zb = cca["Z_B"]
    Za = (Za - Za[train_tids].mean(0)) / np.clip(Za[train_tids].std(0), 1e-8, None)
    Zb = (Zb - Zb[train_tids].mean(0)) / np.clip(Zb[train_tids].std(0), 1e-8, None)

    feat_names = [f"eval_cca_{i + 1:02d}" for i in range(cca["n_kept"])]
    feat_meta = {n: {"family": "tier2_eval_cca", "tier": 2} for n in feat_names}
    name_to_j = {n: i for i, n in enumerate(feat_names)}

    # Fit white-box law 100% on Model A (Qwen) ONLY!
    idx_tr = idx_all[:n_tr_pairs]
    conv_tr = np.arange(n_tr_pairs)
    spec_A = fit_platonic_whitebox_rule(
        Za, idx_tr, conv_tr, train_tids, feat_names, feat_meta, list(range(len(feat_names))),
        source_model="qwen", max_main=4, max_total_weights=6, max_corr=0.50,
        n_boot=60, allow_interactions=False, basis_mode="linear", seed=42,
    )
    assert spec_A["n_weights"] <= 12

    # Exact antisymmetry check: score(A, B) == -score(B, A)
    sc_A_on_A = _apply_whitebox_model(Za, spec_A, name_to_j)
    sc_A_on_B = _apply_whitebox_model(Zb, spec_A, name_to_j)  # ZERO-SHOT TRANSFER A -> B!
    d_ab = sc_A_on_B[test_pairs[:, 0]] - sc_A_on_B[test_pairs[:, 1]]
    d_ba = sc_A_on_B[test_pairs[:, 1]] - sc_A_on_B[test_pairs[:, 0]]
    assert float(np.max(np.abs(d_ab + d_ba))) < 1e-12

    wr_within = float(np.mean(sc_A_on_A[test_pairs[:, 0]] > sc_A_on_A[test_pairs[:, 1]]))
    wr_zeroshot = float(np.mean(sc_A_on_B[test_pairs[:, 0]] > sc_A_on_B[test_pairs[:, 1]]))
    assert wr_within > 0.80
    assert wr_zeroshot > 0.78, f"Zero-shot cross-architecture transfer failed: {wr_zeroshot:.3f}"


def test_family1_kinematic_invariants_shapes_and_finiteness():
    rng = np.random.default_rng(19)
    N, T, d = 30, 6, 16
    offsets = np.arange(0, N * T + 1, T, dtype=np.int32)
    H0 = rng.normal(size=(N, d)).astype(np.float32)
    V = rng.normal(size=(N * T, d)).astype(np.float32)
    D = rng.normal(size=(N * T, d)).astype(np.float32)
    K = compute_family1_kinematic_invariants(H0, V, D, offsets, np.arange(20))
    assert K.shape == (N, 4)
    assert np.all(np.isfinite(K))
    # K1 (E_perp) in [0, 1], K3 (pivot diversity) in [0, 1]
    assert float(K[:, 0].min()) >= -1e-9 and float(K[:, 0].max()) <= 1.0 + 1e-9
    assert float(K[:, 2].min()) >= -1e-9 and float(K[:, 2].max()) <= 1.0 + 1e-9


def test_within_op_cca_bitwise_invariant_to_win_lose_flips():
    """Verify within-OP topic-cancelled CCA uses LITERALLY ZERO Delta label information."""
    rng = np.random.default_rng(999)
    n_tr, n_va = 120, 40
    n_pairs = n_tr + n_va
    N = 2 * n_pairs
    d_A, d_B = 32, 24

    # Add huge OP-topic shared component + smaller within-OP persuasion latent
    Z_topic = np.repeat(rng.normal(scale=4.0, size=(n_pairs, 3)), 2, axis=0)
    Z_pers = rng.normal(scale=1.0, size=(N, 3))
    pairs_all = np.arange(N).reshape(n_pairs, 2)
    Z_pers[pairs_all[:, 0], 0] += 1.2

    Qa_t, _ = np.linalg.qr(rng.normal(size=(d_A, 6)), mode="reduced")
    Qb_t, _ = np.linalg.qr(rng.normal(size=(d_B, 6)), mode="reduced")
    Y_A = (np.hstack([Z_topic, Z_pers]) @ Qa_t.T + 0.25 * rng.normal(size=(N, d_A))).astype(np.float32)
    Y_B = (np.hstack([Z_topic, Z_pers]) @ Qb_t.T + 0.25 * rng.normal(size=(N, d_B))).astype(np.float32)

    tr_pairs = pairs_all[:n_tr]
    va_pairs = pairs_all[n_tr:]
    train_tids = tr_pairs.ravel()
    val_tids = va_pairs.ravel()

    # Randomly flip win <-> lose on ~50% of all pairs!
    flip_tr = rng.random(n_tr) < 0.5
    flip_va = rng.random(n_va) < 0.5
    tr_pairs_flipped = np.where(flip_tr[:, None], tr_pairs[:, ::-1], tr_pairs)
    va_pairs_flipped = np.where(flip_va[:, None], va_pairs[:, ::-1], va_pairs)

    cca1 = fit_unsupervised_regularized_cca(
        Y_A, Y_B, train_tids, val_tids,
        unlabeled_pairs_tr=tr_pairs, unlabeled_pairs_va=va_pairs,
        pca_dim=16, ridge=5e-2, max_modes=6, min_val_r=0.25, max_val_p=1e-4,
    )
    cca2 = fit_unsupervised_regularized_cca(
        Y_A, Y_B, train_tids, val_tids,
        unlabeled_pairs_tr=tr_pairs_flipped, unlabeled_pairs_va=va_pairs_flipped,
        pca_dim=16, ridge=5e-2, max_modes=6, min_val_r=0.25, max_val_p=1e-4,
    )
    assert cca1["n_kept"] >= 2
    assert cca1["n_kept"] == cca2["n_kept"]
    assert float(np.max(np.abs(cca1["Z_A"] - cca2["Z_A"]))) == 0.0
    assert float(np.max(np.abs(cca1["Z_B"] - cca2["Z_B"]))) == 0.0


def test_all_8_sha256_archive_manifests_intact():
    counts = verify_all_8_archives()
    assert len(counts) == 8
    assert sum(counts.values()) >= 940
