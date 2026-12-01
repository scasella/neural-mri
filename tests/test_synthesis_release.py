"""Unit & integration tests for the Synthesis Release (PlatonicTransferEngine, SVGs, Provenance & Hub)."""

from __future__ import annotations

import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from neural_mri.observatory_hub import create_unified_hub_app, verify_all_9_archives
from neural_mri.platonic_engine import (
    PlatonicTransferEngine,
    align_procrustes_blocks,
    fit_symmetrized_group_cca,
    leace_erase,
)


def test_leace_erase_anisotropic_zero_covariance():
    """Verify exact closed-form LEACE erasure eliminates confounds (< 1e-5) on anisotropic embeddings."""
    rng = np.random.default_rng(7)
    n_tr, n_va, d, k_c = 500, 200, 48, 4
    C_tr = rng.normal(size=(n_tr, k_c))
    C_va = rng.normal(size=(n_va, k_c))

    # Strongly anisotropic covariance (1000x eigenvalue stretch) + correlated confound loading
    scales = np.geomspace(10.0, 0.01, d)
    W_c = rng.normal(size=(k_c, d))
    X_tr = rng.normal(size=(n_tr, d)) * scales[None, :] + C_tr @ W_c
    X_va = rng.normal(size=(n_va, d)) * scales[None, :] + C_va @ W_c

    res = leace_erase(X_tr, C_tr, X_va, tol=1e-5)
    assert res.max_proj_residual < 1e-5
    assert res.max_cov_residual < 1e-5
    assert res.rank == k_c

    # Linear predictor trained on LEACE-erased X must fail to predict C (R^2 <= 0.05)
    clf = Ridge(alpha=1.0).fit(res.X_train, C_tr)
    r2_va = clf.score(res.X_splits[0], C_va)
    assert r2_va < 0.05, f"LEACE leaked linear confound predictability: R^2={r2_va:.4f}"


def test_symmetrized_cca_bitwise_label_swap_invariance():
    """Verify literal 0.00e+00 bitwise invariance of within-group CCA under arbitrary u <-> v swaps."""
    rng = np.random.default_rng(19)
    n_pairs, d_a, d_b = 180, 32, 24
    topic = rng.normal(scale=4.0, size=(n_pairs, 6))
    sig_u = rng.normal(size=(n_pairs, 6))
    sig_v = rng.normal(size=(n_pairs, 6))

    Pa = rng.normal(size=(6, d_a))
    Pb = rng.normal(size=(6, d_b))
    Ta = rng.normal(size=(6, d_a))
    Tb = rng.normal(size=(6, d_b))

    XA_u = topic @ Ta + sig_u @ Pa + 0.1 * rng.normal(size=(n_pairs, d_a))
    XA_v = topic @ Ta + sig_v @ Pa + 0.1 * rng.normal(size=(n_pairs, d_a))
    XB_u = topic @ Tb + sig_u @ Pb + 0.1 * rng.normal(size=(n_pairs, d_b))
    XB_v = topic @ Tb + sig_v @ Pb + 0.1 * rng.normal(size=(n_pairs, d_b))

    cca_orig = fit_symmetrized_group_cca(XA_u, XA_v, XB_u, XB_v, n_pca=16, ridge=5e-2, max_modes=8)

    # Randomly swap u <-> v on ~50% of pairs
    flip = rng.random(n_pairs) < 0.5
    XA_u2 = np.where(flip[:, None], XA_v, XA_u)
    XA_v2 = np.where(flip[:, None], XA_u, XA_v)
    XB_u2 = np.where(flip[:, None], XB_v, XB_u)
    XB_v2 = np.where(flip[:, None], XB_u, XB_v)

    cca_swap = fit_symmetrized_group_cca(XA_u2, XA_v2, XB_u2, XB_v2, n_pca=16, ridge=5e-2, max_modes=8)

    assert float(np.max(np.abs(cca_orig.A_axes - cca_swap.A_axes))) == 0.0
    assert float(np.max(np.abs(cca_orig.B_axes - cca_swap.B_axes))) == 0.0
    assert float(np.max(np.abs(cca_orig.mu_a - cca_swap.mu_a))) == 0.0
    assert float(np.max(np.abs(cca_orig.mu_b - cca_swap.mu_b))) == 0.0
    assert float(np.max(np.abs(cca_orig.canon_corrs - cca_swap.canon_corrs))) == 0.0


def test_procrustes_blocks_and_synthetic_cross_basis_zero_shot_transfer():
    """Verify O(4) Procrustes recovery and > 90% zero-shot transfer across rotated synthetic model bases."""
    rng = np.random.default_rng(123)
    n_tr, n_te = 360, 200
    n_tot = n_tr + n_te
    d_a, d_b = 44, 36

    # Shared 6D true latent task space + 4D huge static topic + 3D confounds
    w_true = np.array([1.8, -1.5, 1.2, -0.9, 0.7, -0.5])
    topic = rng.normal(scale=5.0, size=(n_tot, 4))
    z_a_raw = rng.normal(size=(n_tot, 6))
    z_b_raw = rng.normal(size=(n_tot, 6))
    score_a = z_a_raw @ w_true
    score_b = z_b_raw @ w_true
    win_is_a = score_a >= score_b
    z_win = np.where(win_is_a[:, None], z_a_raw, z_b_raw)
    z_lose = np.where(win_is_a[:, None], z_b_raw, z_a_raw)

    # Correlated confounds (deliberately skewed between win/lose on train, flipped on test)
    C_win = rng.normal(size=(n_tot, 3))
    C_lose = rng.normal(size=(n_tot, 3))
    C_win[:n_tr, 0] += 1.5
    C_win[n_tr:, 0] -= 1.5  # spurious confound reverses out-of-domain!

    # Two completely distinct random bases for Model A and Model B
    QA, _ = np.linalg.qr(rng.normal(size=(d_a, 13)))
    QB, _ = np.linalg.qr(rng.normal(size=(d_b, 13)))
    # Random per-model linear mixing of the 6D task space
    MA = rng.normal(size=(6, 6))
    MB = rng.normal(size=(6, 6))

    def embed(z, t, c, Q, M, d):
        lat = np.hstack([z @ M, t, c * 3.0])
        return lat @ Q.T + 0.12 * rng.normal(size=(len(z), d))

    XA_w = embed(z_win, topic, C_win, QA, MA, d_a)
    XA_l = embed(z_lose, topic, C_lose, QA, MA, d_a)
    XB_w = embed(z_win, topic, C_win, QB, MB, d_b)
    XB_l = embed(z_lose, topic, C_lose, QB, MB, d_b)

    # Also test 4D O(4) Procrustes block recovery
    Q4_true, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    Z4_base = rng.normal(size=(240, 3, 4))
    Z4_rot = np.einsum("npk,kl->npl", Z4_base, Q4_true) + 0.02 * rng.normal(size=(240, 3, 4))
    proc = align_procrustes_blocks(Z4_rot, Z4_base)
    assert float(np.min(proc.subspace_cosines)) > 0.99

    engine = PlatonicTransferEngine(n_pca=16, cca_ridge=1e-2, max_cca_modes=8, max_weights=8, n_boot=60, seed=42)
    engine.fit_unsupervised(
        XA_w[:n_tr], XA_l[:n_tr], XB_w[:n_tr], XB_l[:n_tr],
        C_A_u=C_win[:n_tr], C_A_v=C_lose[:n_tr], C_B_u=C_win[:n_tr], C_B_v=C_lose[:n_tr],
    )
    law_A = engine.fit_sparse_antisymmetric_law(XA_w[:n_tr], XA_l[:n_tr], source="A")
    law_B = engine.fit_sparse_antisymmetric_law(XB_win=XB_w[:n_tr], XB_lose=XB_l[:n_tr], source="B")
    law_C = engine.fit_sparse_antisymmetric_law(XA_w[:n_tr], XA_l[:n_tr], XB_w[:n_tr], XB_l[:n_tr], source="consensus")

    report = engine.evaluate_zero_shot_transfer(
        XA_w[n_tr:], XA_l[n_tr:], XB_w[n_tr:], XB_l[n_tr:],
        law_A=law_A, law_B=law_B, law_consensus=law_C, n_boot=200,
    )
    assert report["A_to_B_zero_shot"]["paired_win_rate"] > 0.90
    assert report["B_to_A_zero_shot"]["paired_win_rate"] > 0.90
    assert report["consensus"]["paired_win_rate"] > 0.90
    assert report["A_to_B_zero_shot"]["max_antisym_error"] < 1e-12
    assert report["consensus"]["max_antisym_error"] < 1e-12


def test_deterministic_svgs_and_provenance_audit():
    """Verify all 3 SVGs parse via ElementTree (> 4 KB) and PAPER/README provenance has 0 discrepancies."""
    from verify_paper_provenance import run_provenance_audit

    fig_dir = ROOT / "artifacts" / "synthesis_release" / "figures"
    for name in (
        "fig1_compilation_taxonomy.svg",
        "fig2_geometry_and_kinks.svg",
        "fig3_platonic_transfer.svg",
    ):
        fp = fig_dir / name
        assert fp.is_file(), f"Missing SVG figure: {fp}"
        raw = fp.read_text(encoding="utf-8")
        assert len(raw.encode("utf-8")) > 4096
        root = ET.fromstring(raw)
        assert root.tag.endswith("svg")

    audit = run_provenance_audit(full_hash=False)
    assert audit["n_discrepancies"] == 0, f"Provenance discrepancies: {audit['discrepancies']}"
    assert audit["n_broken_links"] == 0, f"Broken links: {audit['broken_links']}"
    assert audit["archives"]["manifests_verified"] == 9
    assert audit["all_passed"] is True


def test_unified_observatory_hub_routes_and_archives():
    """Verify Unified Hub boots in < 1.5s, mounts all 5 cockpits, serves SVGs, and passes zero-AI sandboxes."""
    t0 = time.perf_counter()
    app = create_unified_hub_app(verify_full_sha256=False)
    boot_dt = time.perf_counter() - t0
    assert boot_dt < 1.5, f"Hub startup exceeded 1.5s budget: {boot_dt:.3f}s"

    client = TestClient(app)
    for route in (
        "/",
        "/mri-v23",
        "/telescope",
        "/distill-ast",
        "/distill",
        "/distill-traj",
        "/traj-distill",
        "/belief-kinematics",
        "/api/hub/summary",
        "/api/telescope/meta",
        "/api/telescope/catalog",
        "/api/telescope/block/426",
        "/api/distill/summary",
        "/api/traj-distill/summary",
        "/api/belief-kinematics/summary",
        "/api/belief-kinematics/platonic-whitebox",
        "/figures/fig1_compilation_taxonomy.svg",
        "/figures/fig2_geometry_and_kinks.svg",
        "/figures/fig3_platonic_transfer.svg",
    ):
        resp = client.get(route)
        assert resp.status_code == 200, f"GET {route} returned {resp.status_code}"

    # Verify live zero-AI Python AST scanner sandbox endpoint works cleanly
    scan_resp = client.post(
        "/api/distill/scan",
        json={"code": "def foo(x=[]):\n    try:\n        return x[0]\n    except:\n        return None\n", "run_qwen": False},
    )
    assert scan_resp.status_code == 200
    assert "ast_rule" in scan_resp.json()
    assert scan_resp.json()["ast_rule"]["probability"] > 0.5

    # Verify live zero-AI Belief Kinematics argument sandbox endpoint works cleanly
    bk_resp = client.post(
        "/api/belief-kinematics/inspect",
        json={
            "op_text": "CMV: Cities should ban private cars from downtown centers entirely.",
            "reply_a": "What about mixed zones where emergency and disability vehicles keep access? If we separate delivery windows from pedestrian hours, transit efficiency rises without stranding mobility-limited residents.",
        },
    )
    assert bk_resp.status_code == 200
    assert "argument_a" in bk_resp.json()

    arch = verify_all_9_archives(ROOT, full_hash=False)
    assert arch["manifests_verified"] == 9
    assert arch["all_intact"] is True
