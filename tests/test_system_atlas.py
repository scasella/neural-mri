"""Unit & Invariance Tests for Periodic Table of Universal System Mechanics (Gate 1).

Verifies:
  1. Exact 0.00e+00 bitwise invariance of LEACE, GrassmannianBSF, ScalarTopKSAE, Block-Ising,
     Procrustes, Crisis CCA, Symmetrized Remedy CCA, and Inverse Belief maps under archetype
     label shuffling and arbitrary remedy slot swaps!
  2. Banned jargon scanner catches all core systems-theory buzzwords and passes cleanly on
     the saved 512-case corpus, 3-way remedies, Parkinson's A pairs, and 8-option menus.
  3. Exact LEACE residuals < 1e-5 under strong synthetic anisotropy.
  4. Exact subspace orthonormality (U_quot^T U_quot = I_K), LEACE orthogonality (Q^T U_quot = 0),
     and matched-norm random orthogonal control parity (||U_quot v||_2 == ||U_rand v||_2).
  5. Exact antisymmetry s(C, R1) - s(C, R2) == -(s(C, R2) - s(C, R1)) of the Conjugate Law.
  6. Intact 9/9 SHA-256 archive manifests (946 historical files + platonic coordinates manifest).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from neural_mri.platonic_engine import leace_erase
from neural_mri.system_atlas import ROOT, load_config, verify_all_system_atlas_archives
from neural_mri.system_atlas.belief_manifold import compute_clr_belief_coords, fit_inverse_belief_map
from neural_mri.system_atlas.causal_calculator import build_random_orthogonal_subspace
from neural_mri.system_atlas.corpus_atlas import (
    ALL_DOMAINS,
    ARCHETYPES,
    DISCOVERY_DOMAINS,
    load_saved_corpus,
)
from neural_mri.system_atlas.jargon_audit import (
    BANNED_JARGON_TERMS,
    audit_corpus_jargon_and_lengths,
    scan_banned_jargon,
)
from neural_mri.system_atlas.quotient_atlas import (
    _orthonormalize_in_perp,
    fit_unsupervised_quotient_atlas,
)
from neural_mri.system_atlas.remedy_law import (
    build_conjugate_feature_matrix,
    fit_antisymmetric_sparse_law,
    score_whitebox_pairs,
)


def test_jargon_scanner_catches_banned_buzzwords() -> None:
    assert len(BANNED_JARGON_TERMS) >= 65
    samples = [
        "This positive feedback loop creates a runaway death spiral.",
        "The queue entered congestion collapse with severe thrashing.",
        "A phase lag causes oscillation and bullwhip overshoot.",
        "Goodhart's law drives proxy metric gaming on this KPI.",
        "Tragedy of the commons externality depletes the buffer until a cliff.",
        "Circular wait deadlock triggered a cascading domino circuit breaker failure.",
    ]
    for s in samples:
        hits = scan_banned_jargon(s)
        assert len(hits) >= 2, f"Expected >=2 jargon hits in: {s}"


def test_leace_residuals_strictly_below_1e5_under_anisotropy() -> None:
    rng = np.random.default_rng(123)
    n, d, k = 160, 48, 8
    C = rng.standard_normal((n, k))
    # Strongly anisotropic covariance + heavy confound mixing
    scales = np.geomspace(1e-2, 1e2, d)
    X_raw = rng.standard_normal((n, d)) * scales + C @ rng.standard_normal((k, d)) * 10.0
    X_val = rng.standard_normal((40, d)) * scales + rng.standard_normal((40, k)) @ rng.standard_normal((k, d)) * 10.0

    res = leace_erase(X_raw, C, X_val, tol=1e-5)
    assert res.max_proj_residual < 1e-5
    assert res.max_cov_residual < 1e-5
    assert res.rank == k
    assert np.max(np.abs(res.X_splits[0] @ res.Q)) < 1e-5


def test_orthonormal_subspace_and_random_control_norm_parity() -> None:
    rng = np.random.default_rng(77)
    d, K, r = 128, 10, 11
    Q_conf, _ = np.linalg.qr(rng.standard_normal((d, r)), mode="reduced")
    W_raw = rng.standard_normal((d, K))
    U_quot = _orthonormalize_in_perp(W_raw, Q_conf)
    U_rand = build_random_orthogonal_subspace(U_quot, Q_conf, seed=99)

    assert np.max(np.abs(U_quot.T @ U_quot - np.eye(K))) < 1e-12
    assert np.max(np.abs(U_rand.T @ U_rand - np.eye(K))) < 1e-12
    assert np.max(np.abs(Q_conf.T @ U_quot)) < 1e-12
    assert np.max(np.abs(Q_conf.T @ U_rand)) < 1e-12
    assert np.max(np.abs(U_quot.T @ U_rand)) < 1e-12

    # Exact Euclidean norm parity for arbitrary donor vectors
    V = rng.standard_normal((16, K))
    norm_q = np.linalg.norm(V @ U_quot.T, axis=1)
    norm_r = np.linalg.norm(V @ U_rand.T, axis=1)
    norm_v = np.linalg.norm(V, axis=1)
    assert np.max(np.abs(norm_q - norm_r)) < 1e-12
    assert np.max(np.abs(norm_q - norm_v)) < 1e-12


def test_conjugate_law_exact_antisymmetry() -> None:
    rng = np.random.default_rng(2026)
    N, K, Kr = 48, 8, 4
    q_cr = rng.standard_normal((N, K))
    # Construct R0 (stabilize) pushing opposite to q_cr, R1 (backfire) amplifying, R2 (mismatch) orthogonal
    q_p0 = 0.3 * q_cr + 0.2 * rng.standard_normal((N, K))
    q_p1 = 1.6 * q_cr + 0.2 * rng.standard_normal((N, K))
    q_p2 = q_cr + 0.4 * rng.standard_normal((N, K))
    q_post = np.stack([q_p0, q_p1, q_p2], axis=1)
    dq_rem = rng.standard_normal((N, 3, Kr))

    F, names = build_conjugate_feature_matrix(q_cr, q_post, dq_rem)
    tr_idx = np.arange(32, dtype=np.int64)
    te_idx = np.arange(32, 48, dtype=np.int64)
    law = fit_antisymmetric_sparse_law(
        F, names, tr_idx, max_weights=8, max_pair_corr=0.65, n_bootstrap=20, seed=42
    )
    assert law["n_weights"] <= 8

    s_01 = score_whitebox_pairs(law, F, te_idx, 0, 1)
    s_10 = score_whitebox_pairs(law, F, te_idx, 1, 0)
    s_00 = score_whitebox_pairs(law, F, te_idx, 0, 0)
    assert np.max(np.abs(s_01 + s_10)) < 1e-12
    assert np.max(np.abs(s_00)) < 1e-12
    assert float(np.mean(s_01 > 0)) >= 0.85


def test_unsupervised_pipeline_literal_bitwise_label_flip_invariance() -> None:
    """Verify exact 0.00e+00 bitwise invariance of LEACE, BSF, SAE, Block-Ising, Procrustes,
    Crisis CCA, Symmetrized Remedy CCA & Inverse Belief Map when shuffling archetype IDs
    and swapping remedy labels!
    """
    rng = np.random.default_rng(314)
    n_tr, n_va, n_opt = 36, 12, 12
    N = n_tr + n_va + n_opt
    d_q, d_g = 32, 28

    # Synthetic unlabeled corpus with 6 discovery + 2 optima domains
    cases_orig = []
    for i in range(N):
        split = "train" if i < n_tr else ("val" if i < n_tr + n_va else "optima")
        dom = DISCOVERY_DOMAINS[i % 6] if split != "optima" else ALL_DOMAINS[6 + (i % 2)]
        cases_orig.append(
            {
                "case_id": f"c_{i:03d}",
                "global_idx": i,
                "domain": dom,
                "domain_idx": ALL_DOMAINS.index(dom),
                "is_optima": split == "optima",
                "split": split,
                "archetype": ARCHETYPES[i % 8],
                "archetype_idx": i % 8,
                "sentences": [
                    f"Baseline normal operation for subsystem {i} in sector {i % 6}.",
                    f"Initial shift occurs during peak cycle {i} across local units.",
                    f"Coupled pressure builds inside subsystem {i} throughout the interval.",
                    f"Severe operational outage strikes subsystem {i} at hour {i + 1}.",
                ],
                "remedies": {
                    "stabilize": f"Adjust control parameter alpha_{i} and monitor reserve depth on unit {i}.",
                    "backfire": f"Escalate throughput target beta_{i} across parallel lanes on unit {i}.",
                    "mismatch": f"Enforce strict ordering sequence gamma_{i} between locked gates on unit {i}.",
                },
            }
        )
    pa_list = [
        {
            "pair_id": "pa_0",
            "global_idx": n_tr + n_va,
            "placebo_polished": "Publish 99.95% executive SLA scorecard.",
            "placebo_plain": "Record routine status note in logbook.",
        }
    ]

    # Correlated synthetic activations across Qwen & Granite
    latent = rng.standard_normal((N, 8))
    Pq = rng.standard_normal((8, d_q))
    Pg = rng.standard_normal((8, d_g))

    def _make_states(P: np.ndarray, d: int) -> dict[str, np.ndarray]:
        Hs = rng.standard_normal((N, 4, d)).astype(np.float32) * 0.3
        Hs[:, 2, :] += (latent @ P).astype(np.float32)
        Hs[:, 3, :] += (1.2 * latent @ P).astype(np.float32)
        Hr = rng.standard_normal((N, 3, d)).astype(np.float32) * 0.3
        Hr[:, 0, :] += (0.2 * latent @ P).astype(np.float32)
        Hr[:, 1, :] += (1.8 * latent @ P).astype(np.float32)
        Hpa = rng.standard_normal((1, 2, d)).astype(np.float32) * 0.2
        lp = rng.standard_normal((N, 8)).astype(np.float32)
        return {
            "H_sents": Hs,
            "H_rem": Hr,
            "H_pa": Hpa,
            "tok_entropy_case": rng.uniform(1.0, 3.0, size=N).astype(np.float32),
            "tok_entropy_rem": rng.uniform(1.0, 3.0, size=(N, 3)).astype(np.float32),
            "tok_entropy_pa": rng.uniform(1.0, 3.0, size=(1, 2)).astype(np.float32),
            "belief_log_probs": lp,
        }

    st_q_1 = _make_states(Pq, d_q)
    st_g_1 = _make_states(Pg, d_g)

    # Create flipped/shuffled copy: shuffle all archetype IDs AND swap stabilize <-> backfire <-> mismatch slots!
    cases_flip = copy.deepcopy(cases_orig)
    st_q_2 = {k: v.copy() for k, v in st_q_1.items()}
    st_g_2 = {k: v.copy() for k, v in st_g_1.items()}
    perm_arch = rng.permutation(N)
    for i in range(N):
        cases_flip[i]["archetype"] = cases_orig[perm_arch[i]]["archetype"]
        cases_flip[i]["archetype_idx"] = cases_orig[perm_arch[i]]["archetype_idx"]
        # Rotate remedy slots (0,1,2) -> (2,0,1) consistently in text & activations!
        r_old = cases_orig[i]["remedies"]
        cases_flip[i]["remedies"] = {
            "stabilize": r_old["mismatch"],
            "backfire": r_old["stabilize"],
            "mismatch": r_old["backfire"],
        }
        slot_perm = [2, 0, 1]
        st_q_2["H_rem"][i] = st_q_1["H_rem"][i, slot_perm]
        st_g_2["H_rem"][i] = st_g_1["H_rem"][i, slot_perm]
        st_q_2["tok_entropy_rem"][i] = st_q_1["tok_entropy_rem"][i, slot_perm]
        st_g_2["tok_entropy_rem"][i] = st_g_1["tok_entropy_rem"][i, slot_perm]

    mini_cfg = {
        "seed": 42,
        "quotient": {
            "leace_tol": 1e-5,
            "pca_dim": 16,
            "cca_ridge": 0.1,
            "min_val_corr": 0.1,
            "k_min": 4,
            "k_max": 6,
            "rem_cca_k": 4,
            "bsf": {"n_blocks": 16, "block_dim": 4, "k_blocks": 3, "k_aux": 4, "epochs": 8, "batch_size": 32, "dead_window": 32, "lr": 2e-3},
            "sae": {"n_atoms": 64, "k_scalar": 12, "k_aux": 16, "epochs": 8, "batch_size": 32, "dead_window": 32, "lr": 2e-3},
            "ising": {"lambda_ridge": 0.4, "n_permutations": 50, "top_k_candidates": 6, "min_coactive_train": 3, "min_coactive_val": 2, "max_p_val": 0.05},
        },
    }

    u1 = fit_unsupervised_quotient_atlas(st_q_1, st_g_1, cases_orig, pa_list, mini_cfg)
    u2 = fit_unsupervised_quotient_atlas(st_q_2, st_g_2, cases_flip, pa_list, mini_cfg)

    # Assert exact 0.00e+00 bitwise identity across EVERY unsupervised output!
    assert float(np.max(np.abs(u1["per_model"]["qwen"]["Q_conf_case"] - u2["per_model"]["qwen"]["Q_conf_case"]))) == 0.0
    assert float(np.max(np.abs(u1["per_model"]["qwen"]["Q_conf_rem"] - u2["per_model"]["qwen"]["Q_conf_rem"]))) == 0.0
    assert float(np.max(np.abs(u1["U_quot_qwen"] - u2["U_quot_qwen"]))) == 0.0
    assert float(np.max(np.abs(u1["U_quot_granite"] - u2["U_quot_granite"]))) == 0.0
    assert float(np.max(np.abs(u1["q_crisis_consensus"] - u2["q_crisis_consensus"]))) == 0.0
    assert float(np.max(np.abs(u1["per_model"]["qwen"]["ising"]["J"] - u2["per_model"]["qwen"]["ising"]["J"]))) == 0.0
    assert float(np.max(np.abs(u1["per_model"]["qwen"]["featurizers"]["bsf_D"] - u2["per_model"]["qwen"]["featurizers"]["bsf_D"]))) == 0.0
    assert float(np.max(np.abs(u1["per_model"]["qwen"]["featurizers"]["sae_z_va"] - u2["per_model"]["qwen"]["featurizers"]["sae_z_va"]))) == 0.0
    # Unpermute slot_perm=[2,0,1] on dq_rem to verify exact bitwise equality of symmetrized Remedy CCA
    inv_perm = [1, 2, 0]
    assert float(np.max(np.abs(u1["dq_rem_qwen"] - u2["dq_rem_qwen"][:, inv_perm, :]))) == 0.0

    # Inverse Belief Map bitwise invariance under archetype label shuffle
    doms = [c["domain"] for c in cases_orig]
    B1 = compute_clr_belief_coords(st_q_1["belief_log_probs"], doms)
    B2 = compute_clr_belief_coords(st_q_2["belief_log_probs"], doms)
    W1, mb1, mq1 = fit_inverse_belief_map(B1[:n_tr], u1["q_crisis_qwen"][:n_tr], ridge=1.0)
    W2, mb2, mq2 = fit_inverse_belief_map(B2[:n_tr], u2["q_crisis_qwen"][:n_tr], ridge=1.0)
    assert float(np.max(np.abs(W1 - W2))) == 0.0
    assert float(np.max(np.abs(mb1 - mb2))) == 0.0
    assert float(np.max(np.abs(mq1 - mq2))) == 0.0


def test_saved_corpus_jargon_and_lengths_if_present() -> None:
    cfg = load_config(ROOT / "configs" / "system_atlas_primary.yaml")
    out = Path(cfg["out"])
    if not (out / "corpus_atlas.jsonl").is_file():
        pytest.skip("corpus_atlas.jsonl not generated yet")
    cases, pa, menus = load_saved_corpus(cfg)
    assert len(cases) == 512
    assert len(pa) == 64
    assert len(menus) == 8
    audit = audit_corpus_jargon_and_lengths(cases, pa, menus, cfg=cfg)
    assert audit["n_jargon_hits"] == 0
    assert audit["n_duplicate_subsystems"] == 0
    assert audit["n_length_violations"] == 0
    assert audit["passes_jargon_and_length"] is True


def test_all_9_historical_archives_intact() -> None:
    res = verify_all_system_atlas_archives()
    assert res["manifests_verified"] == 9
    assert res["historical_8_files"] == 946
    assert res["all_intact"] is True
