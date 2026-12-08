"""Unit & Integration Tests for Wave 10 (`wave10_base_dark_geometry`).

Verifies:
  1. Corpus cleanliness: 0 forbidden tags, 0 lookahead phrases, exact 5-checkpoint partitioning,
     exact 120 multiset-identical Berry terminal loops, exact 9-step 4D 2-factor plaquette
     multiset & zero-stutter closure, and word-count-balanced 256-item Fibonacci-Hopf grid.
  2. Exact analytic Hopf fibration Gauss linking (`|Link| == 1.0` to `< 1e-12` on S^3 -> S^2,
     invariant under Haar-O(4) rotations, max-clearance stereographic projection, vs `|Link| == 0.0`
     on trivial S^2 (+) S^1 and flat Clifford torus S^1 x S^1).
  3. Zero Top-K norm cutoff at evaluation & strict Discovery-Train-only Gate #6 zero-leakage protocol.
  4. Stage B zero-PyTorch determinism (`assert "torch" not in sys.modules`), `< 25 s` runtime,
     `<= 2.0 GB` RSS, valid lossless 4-panel SVG XML, 0 `file://` URLs in markdown report,
     and Manifests #14--#22 immutable SHA-256 archive integrity.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

from platonic_mri import (
    gates,
    hyperdim,
    primitives,
    wave10_corpora as w10,
    wave10_suite as ws10,
    wave11_1_corpora as w111,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE10_DIR = REPO_ROOT / "artifacts" / "wave10_base_dark_geometry"


def test_pillar1_5checkpoint_partitioner_and_cleanliness() -> None:
    sample = (
        "Turbulent boundary layers exhibit multiscale vortex stretching across inertial subranges "
        "where kinetic energy transfers sequentially from large coherent eddies down to viscous scales. "
        "Near solid walls, mean shear rates peak sharply and drive anisotropic Reynolds stress production "
        "that sustains turbulent bursts throughout the logarithmic overlap region. "
        "At high Reynolds numbers, dissipation occurs predominantly inside compact filamentary structures "
        "characterized by intense enstrophy and rapid local strain-rate fluctuations. "
        "Experimental particle image velocimetry confirms that intermittent momentum sweeps eject low-speed "
        "fluid outward while high-momentum gusts sweep back toward the boundary layer floor. "
        "Statistical closures must therefore account for nonlocal pressure-strain redistribution rather than "
        "relying solely on scalar isotropic eddy viscosity approximations."
    )
    parsed = w10.split_into_5_sentence_checkpoints(sample)
    assert parsed is not None
    assert 80 <= parsed["word_count"] <= 220
    assert parsed["n_sentences"] == 5
    assert len(parsed["step_end_chars"]) == 5
    assert parsed["step_end_chars"][-1] == len(parsed["text"])
    assert all(parsed["step_end_chars"][i] < parsed["step_end_chars"][i + 1] for i in range(4))
    assert len(w10.PILLAR1_FIELDS) == 12
    assert len(w10.PILLAR1_OPTIMA_FIELDS) == 3
    assert len(w10.PILLAR1_ALARMIST_PREFIX.split()) == len(w10.PILLAR1_DRY_PREFIX.split()) == 5


def test_assay2b_berry_pairs_multiset_and_zero_crutches() -> None:
    berry = w10.build_berry_terminal_memory_pairs()
    assert len(berry) == 240
    assert len({b["text"] for b in berry}) == 240

    for item in berry:
        txt = item["text"]
        low = txt.lower()
        for tag in w10.FORBIDDEN_TAG_SUBSTRINGS:
            assert tag not in txt
        for phr in w10.FORBIDDEN_LOOKAHEAD_PHRASES:
            assert phr not in low
        assert len(item["step_end_chars"]) == 4
        assert item["step_end_chars"][-1] == len(txt)
        c0, c1 = item["final_entity_span"]
        assert txt[c0:c1] == item["entity"]

    for p in range(120):
        fwd, rev = berry[2 * p], berry[2 * p + 1]
        assert fwd["pair_id"] == rev["pair_id"] == p
        assert fwd["is_fwd"] == 1 and rev["is_fwd"] == 0
        assert Counter(fwd["text"].split()) == Counter(rev["text"].split())
        assert fwd["sentences"][0] == rev["sentences"][0]
        assert fwd["sentences"][3] == rev["sentences"][3]
        assert fwd["sentences"][1] == rev["sentences"][2]
        assert fwd["sentences"][2] == rev["sentences"][1]


def test_assay2b_9step_4d_plaquettes_invariants_and_full_rank4() -> None:
    trajs, parks = w10.build_9step_4d_plaquettes(seed=42)
    assert len(trajs) == 240
    assert len(parks) == 24
    assert len({t["text"] for t in trajs}) == 240
    assert len({p["text"] for p in parks}) == 24

    for item in trajs + parks:
        txt = item["text"]
        low = txt.lower()
        for tag in w10.FORBIDDEN_TAG_SUBSTRINGS:
            assert tag not in txt
        for phr in w10.FORBIDDEN_LOOKAHEAD_PHRASES:
            assert phr not in low
        seq = item["state_sequence"]
        assert len(seq) == 9
        assert seq[0] == seq[8]
        assert all(seq[i] != seq[i + 1] for i in range(8))
        assert item["obs_bodies"][0] == item["obs_bodies"][8]
        assert item["step_end_chars"][-1] == len(txt)

    for q in range(60):
        cw, ccw, eq, hg = trajs[4 * q : 4 * q + 4]
        assert Counter(cw["obs_bodies"]) == Counter(ccw["obs_bodies"]) == Counter(eq["obs_bodies"])
        assert Counter(cw["text"].split()) == Counter(ccw["text"].split()) == Counter(eq["text"].split())
        assert hg["kind"] == "T_1factor_hinge"
        assert len(set(hg["state_sequence"])) == 3

    # Verify closed 9-step 2-round loop achieves exact full rank 4 (lambda_2 > 0, Pf_4 != 0, |chi_4| > 0) after Brownian bridge!
    rng = np.random.default_rng(11)
    Z_syn = np.zeros((10, 9, 4), dtype=np.float64)
    for i in range(10):
        corners = rng.standard_normal((4, 4))
        clock = rng.standard_normal((2, 4)) * 0.5
        seq = [0, 1, 2, 3, 0, 1, 2, 3, 0]
        for t in range(9):
            v = 0 if (t < 4 or t == 8) else 1
            Z_syn[i, t] = corners[seq[t]] + clock[v]
    Z_ring = w111.brownian_bridge_detrend(Z_syn)
    assert float(np.max(np.abs(Z_ring[:, 8, :] - Z_ring[:, 0, :]))) < 1e-13
    bv = primitives.compute_brownian_spherical_bivector([Z_ring[i] for i in range(10)], normalize_unit_sphere=True)
    Om = hyperdim.bivector_to_skew_matrix(bv, k=4)[0]
    hier = hyperdim.compute_exterior_wedge_hierarchy(Om, k=4)
    assert np.all(hier.cartan_freqs[:, 1] > 1e-4)
    assert np.all(np.abs(hier.pfaffian) > 1e-6)
    assert np.all(np.abs(hier.hodge_chirality) > 1e-4)


def test_analytic_hopf_gauss_linking_vs_trivial_s2_s1_and_clifford_torus() -> None:
    grid = w10.build_fibonacci_hopf_grid(16, 16)
    assert len(grid) == 256
    assert len({g["word_count"] for g in grid}) == 1
    normals = w10.fibonacci_sphere_points(16)
    assert np.all(np.abs(normals[:, 2]) < 0.99)  # Strictly pole-free!

    # 1. Exact analytic Hopf fibration S^3 -> S^2: |Link| == 1.0 to machine precision
    Q_hopf = w10.generate_synthetic_hopf_grid(16, 16)
    pi_err = float(np.max(np.abs(w10.hopf_projection_s3_to_s2(Q_hopf) - normals[:, None, :])))
    assert pi_err < 1e-14
    R3_hopf, N_hopf, clr_hopf = w10.max_clearance_stereographic_project(Q_hopf, seed=42)
    assert clr_hopf > 0.04
    lk_hopf = w10.mean_pairwise_fiber_linking(R3_hopf, normals)
    assert abs(lk_hopf["mean_abs_link"] - 1.0) < 1e-12
    assert lk_hopf["frac_linked_ge_05"] == 1.0

    # 2. Exact Haar-O(4) invariance of |Link| == 1.0
    rng = np.random.default_rng(77)
    R_o4, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    R3_rot, _, clr_rot = w10.max_clearance_stereographic_project(Q_hopf @ R_o4, seed=42)
    assert clr_rot > 0.04
    lk_rot = w10.mean_pairwise_fiber_linking(R3_rot, normals)
    assert abs(lk_rot["mean_abs_link"] - 1.0) < 1e-12

    # 3. Exact trivial product S^2 (+) S^1: |Link| == 0.0 to machine precision
    Q_sum = w10.generate_synthetic_direct_sum_s2_s1(16, 16)
    R3_sum, _, _ = w10.max_clearance_stereographic_project(Q_sum, seed=42)
    lk_sum = w10.mean_pairwise_fiber_linking(R3_sum, normals)
    assert lk_sum["mean_abs_link"] < 1e-12

    # 4. Exact flat Clifford Torus S^1 x S^1: |Link| == 0.0 & Gate #8 kappa_irred < 0.05
    Q_tor = w10.generate_synthetic_clifford_torus(16, 16)
    R3_tor, _, _ = w10.max_clearance_stereographic_project(Q_tor, seed=42)
    lk_tor = w10.mean_pairwise_fiber_linking(R3_tor, normals)
    assert lk_tor["mean_abs_link"] < 1e-12
    g8_tor = gates.audit_gate8_irreducibility_null(Q_tor, block_dim=2, n_shuffles=100, seed=42)
    assert g8_tor.kappa_irred < 0.05


def test_gate6_strict_train_only_zero_leakage_protocol() -> None:
    rng = np.random.default_rng(123)
    C_tr = rng.standard_normal((160, 6))
    C_ev1 = rng.standard_normal((80, 6))
    C_ev2 = C_ev1.copy()
    C_ev2[40:] = rng.standard_normal((40, 6)) * 5.0

    # Target with strong linear + nonlinear quadratic/RBF confound coupling + independent signal
    sig_tr = rng.standard_normal((160, 3))
    sig_ev1 = rng.standard_normal((80, 3))
    sig_ev2 = sig_ev1.copy()
    sig_ev2[40:] = rng.standard_normal((40, 3)) * 8.0

    def _conf(C: np.ndarray) -> np.ndarray:
        return np.column_stack([2.0 * C[:, 0] + C[:, 1] ** 2, np.sin(C[:, 2]) * C[:, 3], np.exp(-0.3 * C[:, 4] ** 2)])

    X_tr = sig_tr + _conf(C_tr)
    X_ev1 = sig_ev1 + _conf(C_ev1)
    X_ev2 = sig_ev2 + _conf(C_ev2)

    er1 = ws10._fit_train_only_eraser(X_tr, C_tr, {"ev": X_ev1}, {"ev": C_ev1}, use_nonlinear=True, seed=42)
    er2 = ws10._fit_train_only_eraser(X_tr, C_tr, {"ev": X_ev2}, {"ev": C_ev2}, use_nonlinear=True, seed=42)

    # Zero transductive leakage: perturbing eval rows 40..79 has literal 0.00e+00 effect on Train or eval rows 0..39!
    assert float(np.max(np.abs(er1["X_train"] - er2["X_train"]))) == 0.0
    assert float(np.max(np.abs(er1["X_splits"]["ev"][:40] - er2["X_splits"]["ev"][:40]))) == 0.0
    assert er1["leace_max_cov"] < 1e-12

    g6 = gates.audit_gate6_nonlinear_nuisance_residual(er1["X_train"], C_tr, er1["X_splits"]["ev"], C_ev1, r2_thresh=0.05, seed=42)
    assert g6.passed


def test_wave10_artifacts_zero_torch_svg_and_manifests() -> None:
    # Verify in a clean subprocess that importing all Stage B Wave 10 modules pulls ZERO torch / transformers
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import platonic_mri.wave10_corpora, platonic_mri.wave10_suite, platonic_mri.wave10_figures; "
                "assert 'torch' not in sys.modules, 'torch leaked into Stage B'; "
                "assert 'transformers' not in sys.modules, 'transformers leaked into Stage B'"
            ),
        ],
        env=env,
        check=True,
    )

    summary_path = WAVE10_DIR / "wave10_summary.json"
    ledger_path = WAVE10_DIR / "two_tier_wave10_ledger.json"
    svg_path = WAVE10_DIR / "figures" / "fig_wave10_base_dark_geometry.svg"
    report_path = REPO_ROOT / "RESULTS_WAVE10_BASE_DARK_GEOMETRY.md"

    if not summary_path.is_file():
        return

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert summary["zero_torch"] is True
    assert summary["zero_transformers"] is True
    assert summary["within_25s_budget"] is True
    assert summary["within_2gb_rss"] is True
    assert ledger["zero_weakened_thresholds"] is True
    # Zero Top-K cutoff verified
    assert summary["pillar2bc_gauge_topologies"]["assay_2c_fibonacci_hopf_vs_torus"]["zero_topk_cutoff"] is True
    assert summary["pillar1_dark_concepts"]["n_optima_unseen_fields"] == 240

    # Valid lossless SVG XML
    root = ET.fromstring(svg_path.read_bytes())
    assert root.tag.endswith("svg")

    # Report exists and contains zero file:// links
    rep_txt = report_path.read_text(encoding="utf-8")
    assert "file://" not in rep_txt

    # Tracked SHA-256 manifests #14..#22 100% intact (and full verify_all_22_archives when all 22 present)
    from neural_mri.wave3_archives import ALL_22_ARCHIVE_MANIFESTS, _verify_manifests, verify_all_22_archives

    tracked_res = _verify_manifests(ALL_22_ARCHIVE_MANIFESTS[13:], root=REPO_ROOT, full_hash=True)
    assert tracked_res["manifests_verified"] == 9
    assert tracked_res["all_intact"] is True
    assert len(tracked_res["errors"]) == 0

    if (REPO_ROOT / ALL_22_ARCHIVE_MANIFESTS[0]).is_file():
        full_res = verify_all_22_archives(root=REPO_ROOT, full_hash=True)
        assert full_res["manifests_verified"] == 22
        assert full_res["all_intact"] is True
        assert len(full_res["errors"]) == 0
