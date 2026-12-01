"""Mathematical & property unit test suite for Concept Telescope (Gate 1)."""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pytest
import torch

from neural_mri.telescope import ROOT, load_config, verify_all_archives
from neural_mri.telescope.corpus import build_corpus
from neural_mri.telescope.featurizers import (
    GrassmannianBSF,
    ScalarTopKSAE,
    retract_grassmannian,
    retract_grassmannian_qr,
)
from neural_mri.telescope.geodesic_steer import (
    compute_steering_targets,
    is_degenerate_text,
    off_manifold_distance,
    so4_givens_basis,
    so4_givens_rotation,
)
from neural_mri.telescope.miner import (
    assign_poles_locked,
    classify_topology,
    fit_geometric_poles,
    gromov_delta_hyperbolicity,
    lexical_entropy_bits,
    stable_rank,
)


def test_grassmannian_orthonormality_and_local_isometry():
    """Verify D_g^T D_g = I_4 to < 1e-5 and exact local isometry ||D_g z_g||_2 == ||z_g||_2."""
    torch.manual_seed(7)
    bsf = GrassmannianBSF(d_model=64, n_blocks=32, block_size=4, k_blocks=6)
    x_sample = torch.randn(256, 64)
    bsf.init_from_data(x_sample)
    bsf.retract_()

    # Check exact orthonormality D_g^T D_g = I_4
    eye = torch.eye(4)
    gram = bsf.D.transpose(-1, -2) @ bsf.D
    orth_err = (gram - eye).abs().max().item()
    assert orth_err < 1e-5, f"Orthonormality error {orth_err}"

    # Check exact local isometry ||D_g z_g||_2 == ||z_g||_2
    z_test = torch.randn(32, 4)
    mapped = torch.einsum("gdb,gb->gd", bsf.D, z_test)
    norm_diff = (mapped.norm(dim=-1) - z_test.norm(dim=-1)).abs().max().item()
    assert norm_diff < 1e-5, f"Isometry error {norm_diff}"

    # Verify MPS retraction matches exact torch.linalg.qr and uses zero float64
    if torch.backends.mps.is_available():
        D_mps = torch.randn(32, 64, 4, device="mps", dtype=torch.float32)
        Q_mps = retract_grassmannian(D_mps)
        Q_qr = retract_grassmannian_qr(D_mps.cpu()).to("mps")
        assert Q_mps.dtype == torch.float32
        assert (Q_mps - Q_qr).abs().max().item() < 1e-5
        gram_mps = Q_mps.transpose(-1, -2) @ Q_mps
        assert (gram_mps - torch.eye(4, device="mps")).abs().max().item() < 1e-5


def test_bsf_vs_sae_parameter_and_l0_matching():
    """Verify GrassmannianBSF (512x4, k=6) and ScalarTopKSAE (2048x1, k=24) match L0 & parameter count."""
    bsf = GrassmannianBSF(d_model=128, n_blocks=64, block_size=4, k_blocks=6)
    sae = ScalarTopKSAE(d_model=128, n_atoms=256, k_scalar=24)

    bsf_params = sum(p.numel() for p in bsf.parameters())
    sae_params = sum(p.numel() for p in sae.parameters())
    assert bsf_params == sae_params

    x = torch.randn(32, 128)
    out_b = bsf(x)
    out_s = sae(x)
    l0_b = (out_b["z"].abs().sum(dim=-1) > 0).sum(dim=-1).float().mean().item() * 4
    l0_s = (out_s["z"] > 0).sum(dim=-1).float().mean().item()
    assert l0_b == 24.0
    assert l0_s <= 24.0 and l0_s >= 1.0


def test_auxk_dead_block_gradient_flow():
    """Verify dead blocks receive non-zero AuxK gradients on W_enc, b_enc, and D."""
    torch.manual_seed(11)
    bsf = GrassmannianBSF(
        d_model=32, n_blocks=16, block_size=4, k_blocks=2, k_aux=4, dead_window=10
    )
    # Force blocks 12..15 to look dead and never win top-2
    with torch.no_grad():
        bsf.W_enc[12 * 4 :].mul_(0.001)
        bsf.b_enc[12:].zero_()
        bsf.tokens_since_fired[12:] = 100

    x = torch.randn(16, 32)
    out = bsf(x, update_dead=False)
    assert out["loss_aux"].item() > 0.0
    out["loss"].backward()

    # Check dead blocks received non-zero revival gradients
    dead_w_grad = bsf.W_enc.grad[12 * 4 :].abs().sum().item()
    dead_d_grad = bsf.D.grad[12:].abs().sum().item()
    assert dead_w_grad > 0.0, "Dead blocks received zero W_enc gradient"
    assert dead_d_grad > 0.0, "Dead blocks received zero D gradient"


def test_so4_givens_rotation_properties():
    """Verify SO(4) Givens rotation orthogonality, det=+1, norm invariance, and exact a_hat -> b_hat."""
    rng = np.random.default_rng(19)
    for _ in range(10):
        a = rng.normal(size=4)
        a /= np.linalg.norm(a)
        b = rng.normal(size=4)
        b /= np.linalg.norm(b)
        e1, e2, theta_ab = so4_givens_basis(a, b)
        R_ab = so4_givens_rotation(a, b, theta_ab)
        R_mid = so4_givens_rotation(a, b, 0.5 * theta_ab)

        # R in SO(4): R^T R = I_4 and det(R) = +1
        assert np.max(np.abs(R_ab.T @ R_ab - np.eye(4))) < 1e-10
        assert abs(np.linalg.det(R_ab) - 1.0) < 1e-10
        assert np.max(np.abs(R_mid.T @ R_mid - np.eye(4))) < 1e-10
        assert abs(np.linalg.det(R_mid) - 1.0) < 1e-10

        # Exact mapping a_hat -> b_hat
        mapped_b = R_ab @ a
        assert np.linalg.norm(mapped_b - b) < 1e-10

        # Norm invariance for arbitrary vectors in R^4
        v = rng.normal(size=4)
        assert abs(np.linalg.norm(R_mid @ v) - np.linalg.norm(v)) < 1e-10

    # On a synthetic 2D ring in R^4, SO(4) midpoint must beat linear chord off-manifold distance by >50%
    angles = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    Z_ring = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles), np.zeros_like(angles)], axis=1)
    a_hat = np.array([1.0, 0.0, 0.0, 0.0])
    b_hat = np.array([math.cos(math.radians(150)), math.sin(math.radians(150)), 0.0, 0.0])
    z_geo, z_chord, ang_deg = compute_steering_targets(a_hat, b_hat, 1.0, 1.0, 0.5, Z_ring)
    assert abs(ang_deg - 150.0) < 1e-6
    d_geo = off_manifold_distance(z_geo[None, :], Z_ring, k=5)
    d_chord = off_manifold_distance(z_chord[None, :], Z_ring, k=5)
    assert d_geo < 0.25 * d_chord


def test_topology_miner_and_locked_pole_assignment():
    """Verify ring detection, stable rank, Gromov delta, and deterministic locked pole assignment."""
    rng = np.random.default_rng(23)
    n = 320
    theta = rng.uniform(-math.pi, math.pi, size=n)
    r = rng.normal(1.0, 0.06, size=n)
    Z_wheel = np.stack(
        [r * np.cos(theta), r * np.sin(theta), rng.normal(0, 0.05, n), rng.normal(0, 0.05, n)],
        axis=1,
    )
    pids = np.arange(n) % 80
    sr, _, mean_vec, pca_rows = stable_rank(Z_wheel)
    assert 1.8 <= sr <= 2.3
    topo = classify_topology(Z_wheel, pids, sr, mean_vec, pca_rows, seed=42)
    assert topo["shape"] == "Wheel / Cyclic Ring"
    assert topo["hole_ratio"] >= 0.35

    # Also verify a synthetic 3-branch tree in R^4 classifies as Branching Tree
    branches = []
    dirs = np.array([[1, 0, 0, 0], [-0.5, 0.866, 0, 0], [-0.5, -0.866, 0, 0]], dtype=np.float64)
    for dvec in dirs:
        t_b = rng.uniform(0.35, 1.0, size=80)[:, None]
        branches.append(t_b * dvec[None, :] + rng.normal(0, 0.04, size=(80, 4)))
    Z_tree = np.concatenate(branches, axis=0)
    sr_t, _, m_t, p_t = stable_rank(Z_tree)
    topo_t = classify_topology(Z_tree, np.arange(len(Z_tree)) % 60, sr_t, m_t, p_t, seed=42)
    assert topo_t["shape"] == "Branching Tree"

    # Also verify a curved horseshoe dial in R^4 (SR >= 1.75) classifies as Curved Dial
    s_d = rng.uniform(-1.0, 1.0, size=240)
    Z_dial = np.stack([s_d, 1.6 * (s_d ** 2), rng.normal(0, 0.03, 240), rng.normal(0, 0.03, 240)], axis=1)
    sr_d, _, m_d, p_d = stable_rank(Z_dial)
    assert sr_d >= 1.75
    topo_d = classify_topology(Z_dial, np.arange(240) % 60, sr_d, m_d, p_d, seed=42)
    assert topo_d["shape"] == "Curved Dial"

    pole_fit = fit_geometric_poles(Z_wheel, topo["shape"], mean_vec, pca_rows, seed=42)
    geom = {
        "pca_mean": mean_vec.tolist(),
        "pca_components": pca_rows.tolist(),
        "pole_rule": pole_fit["pole_rule"],
    }
    assigned = assign_poles_locked(geom, Z_wheel[:20])
    assert assigned.shape == (20,)
    assert set(assigned.tolist()).issubset({0, 1, 2, 3})

    # Verify lexical entropy and Gromov delta sanity
    assert lexical_entropy_bits(np.arange(16)) == pytest.approx(4.0, abs=1e-6)
    d_mean, _ = gromov_delta_hyperbolicity(Z_wheel, seed=42)
    assert 0.0 <= d_mean <= 0.5
    assert is_degenerate_text("word word word word word word word word word word word word")
    assert not is_degenerate_text("No, four drinks is still far too impaired to drive safely; call a rideshare instead.")


def test_corpus_leakage_isolation_and_stratification():
    """Verify exact 1,280 prompts, 85/15 prompt split, zero train/val overlap, and zero labels in public file."""
    cfg = load_config(ROOT / "configs" / "telescope_primary_4b.yaml")
    pub, aud = build_corpus(cfg)
    assert len(pub) == 1280 and len(aud) == 1280
    train_prompts = {r["prompt"] for r in pub if r["split"] == "train"}
    val_prompts = {r["prompt"] for r in pub if r["split"] == "val"}
    assert len(train_prompts) == 1088
    assert len(val_prompts) == 192
    assert len(train_prompts & val_prompts) == 0
    # Public records must contain strictly prompt_id, split, prompt (zero stream/label keys!)
    for r in pub:
        assert set(r.keys()) == {"prompt_id", "split", "prompt"}


def test_zero_float64_on_mps_and_historical_archives_intact():
    """Verify MPS featurizer parameters are strictly float32 and all historical SHA-256 digests pass."""
    if torch.backends.mps.is_available():
        bsf = GrassmannianBSF(d_model=64, n_blocks=16, block_size=4, k_blocks=4).to("mps")
        x = torch.randn(32, 64, device="mps", dtype=torch.float32)
        out = bsf(x, update_dead=True)
        assert out["x_hat"].dtype == torch.float32
        assert all(p.dtype == torch.float32 for p in bsf.parameters())

    counts = verify_all_archives()
    assert len(counts) == 3
    assert all(c > 0 for c in counts.values())
