"""Unit tests for Wave 11 zero-PyTorch hyperdimensional primitives & falsification Gates #6--#9."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import platonic_mri
from platonic_mri import gates, hyperdim


def test_zero_torch_zero_transformers_import_isolation() -> None:
    """Subprocess check confirming platonic_mri + hyperdim + gates import zero torch/transformers."""
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "import platonic_mri; from platonic_mri import gates, hyperdim; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'transformers' not in sys.modules, 'transformers leaked!'; "
        "print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_cross_blas_sign_canonicalization_and_near_ties() -> None:
    """Verify deterministic smallest-index 1e-9 tie-breaking across eigh, svd, Schur, and CCA."""
    # Exact tie and near-tie within 1e-9 must break to smallest index (row 0) with positive sign
    v_pos = np.array([1.0, -(1.0 + 5e-10), 0.2], dtype=np.float64)
    v_neg = -v_pos
    c1, s1 = hyperdim.canonicalize_column_signs(v_pos, tie_tol=1e-9)
    c2, s2 = hyperdim.canonicalize_column_signs(v_neg, tie_tol=1e-9)
    assert np.array_equal(c1, c2)
    assert c1[0] > 0.0
    assert float(s1[0]) == 1.0 and float(s2[0]) == -1.0

    # Symmetric eigh invariance under sign flips & reconstruction exactness
    rng = np.random.default_rng(7)
    A = rng.standard_normal((12, 12))
    S = A.T @ A
    evals, evecs = hyperdim.canonical_eigh(S)
    assert np.max(np.abs(evecs @ np.diag(evals) @ evecs.T - S)) < 1e-12
    for j in range(12):
        col = evecs[:, j]
        mx = float(np.max(np.abs(col)))
        idx = int(np.flatnonzero(np.abs(col) >= mx - 1e-9)[0])
        assert col[idx] > 0.0

    # SVD exactness & sign anchor
    M = rng.standard_normal((15, 8))
    U, s, Vt = hyperdim.canonical_svd(M, full_matrices=False)
    assert np.max(np.abs((U * s[None, :]) @ Vt - M)) < 1e-12
    for j in range(8):
        col = U[:, j]
        mx = float(np.max(np.abs(col)))
        idx = int(np.flatnonzero(np.abs(col) >= mx - 1e-9)[0])
        assert col[idx] > 0.0

    # Symmetrized 2-view and 3-view CCA bitwise swap invariance preserved after canonicalization
    XA_u, XA_v = rng.standard_normal((40, 16)), rng.standard_normal((40, 16))
    XB_u, XB_v = rng.standard_normal((40, 14)), rng.standard_normal((40, 14))
    XC_u, XC_v = rng.standard_normal((40, 12)), rng.standard_normal((40, 12))
    sw = rng.random(40) < 0.5
    c2_a = platonic_mri.fit_symmetrized_group_cca(XA_u, XA_v, XB_u, XB_v, n_pca=10, max_modes=6)
    c2_b = platonic_mri.fit_symmetrized_group_cca(
        np.where(sw[:, None], XA_v, XA_u),
        np.where(sw[:, None], XA_u, XA_v),
        np.where(sw[:, None], XB_v, XB_u),
        np.where(sw[:, None], XB_u, XB_v),
        n_pca=10,
        max_modes=6,
    )
    assert float(np.max(np.abs(c2_a.A_axes - c2_b.A_axes))) == 0.0

    c3_a = platonic_mri.fit_multiset_symmetrized_cca([XA_u, XB_u, XC_u], [XA_v, XB_v, XC_v], n_pca=10, max_modes=6)
    c3_b = platonic_mri.fit_multiset_symmetrized_cca(
        [np.where(sw[:, None], XA_v, XA_u), np.where(sw[:, None], XB_v, XB_u), np.where(sw[:, None], XC_v, XC_u)],
        [np.where(sw[:, None], XA_u, XA_v), np.where(sw[:, None], XB_u, XB_v), np.where(sw[:, None], XC_u, XC_v)],
        n_pca=10,
        max_modes=6,
    )
    assert float(np.max(np.abs(c3_a.axes[0] - c3_b.axes[0]))) == 0.0


def test_exterior_wedge_hierarchy_4d_8d_12d_exact_identities_and_rank_annihilation() -> None:
    """Verify Cartan-Schur wedge norms, 70/924 Hodge star split, Pfaffians, and rank annihilation."""
    rng = np.random.default_rng(42)

    for k, expected_mid, expected_sd in ((4, 6, 3), (8, 70, 35), (12, 924, 462)):
        A = rng.standard_normal((5, k, k))
        Om = 0.5 * (A - np.swapaxes(A, 1, 2))
        hier = hyperdim.compute_exterior_wedge_hierarchy(Om, k=k)
        assert hier.mid_form.shape == (5, expected_mid)
        assert hier.self_dual_coords.shape == (5, expected_sd)
        assert hier.anti_self_dual_coords.shape == (5, expected_sd)

        for i in range(5):
            Q = hier.schur_Q[i]
            lams = hier.cartan_freqs[i]
            assert np.all(np.diff(lams) <= 1e-12)
            assert np.max(np.abs(Q.T @ Q - np.eye(k))) < 1e-12
            # Reconstruct T = Q^T Om Q
            T = Q.T @ Om[i] @ Q
            T_expected = np.zeros((k, k), dtype=np.float64)
            for a, lam in enumerate(lams):
                T_expected[2 * a, 2 * a + 1] = lam
                T_expected[2 * a + 1, 2 * a] = -lam
            assert np.max(np.abs(T - T_expected)) < 1e-12

            # Parseval identity: ||mid_form||^2 == ||w_+||^2 + ||w_-||^2 == e_{r/2}(lambda^2)
            mid_idx = (k // 4) - 1  # m=1 for k=4, m=2 for k=8, m=3 for k=12
            e_mid = float(hier.wedge_norms_sq[i, mid_idx])
            tot_hodge = float(hier.self_dual_norm_sq[i] + hier.anti_self_dual_norm_sq[i])
            mid_norm_sq = float(np.sum(hier.mid_form[i] ** 2))
            assert abs(tot_hodge - e_mid) < 1e-11 * max(1.0, e_mid)
            assert abs(mid_norm_sq - e_mid) < 1e-11 * max(1.0, e_mid)

            # Exact Pfaffian parity between Schur det(Q)*prod(lam) and exterior Hodge inner product
            pf_schur = float(np.linalg.det(Q)) * float(np.prod(lams))
            assert abs(float(hier.pfaffian[i]) - pf_schur) < 1e-11 * max(1.0, abs(pf_schur))

            # Chirality bounds in [-1, 1]
            assert -1.0 <= float(hier.hodge_chirality[i]) <= 1.0

    # Exact rank annihilation: rank(Omega) <= 4 in 8D => omega^3 == 0, Pf_8 == 0, chi_8D == 0
    Om4_in_8 = np.zeros((8, 8), dtype=np.float64)
    B4 = rng.standard_normal((4, 4))
    Om4_in_8[:4, :4] = B4 - B4.T
    Q8, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    Om4_rot = Q8 @ Om4_in_8 @ Q8.T
    h8_rank4 = hyperdim.compute_exterior_wedge_hierarchy(Om4_rot, k=8)
    assert float(h8_rank4.wedge_norms[0, 2]) < 1e-14
    assert abs(float(h8_rank4.pfaffian[0])) < 1e-14
    assert abs(float(h8_rank4.hodge_chirality[0])) < 1e-14

    # Exact rank annihilation: rank(Omega) <= 8 in 12D => Pf_12 == 0, chi_12D == 0
    Om8_in_12 = np.zeros((12, 12), dtype=np.float64)
    B8 = rng.standard_normal((8, 8))
    Om8_in_12[:8, :8] = B8 - B8.T
    Q12, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    Om8_rot = Q12 @ Om8_in_12 @ Q12.T
    h12_rank8 = hyperdim.compute_exterior_wedge_hierarchy(Om8_rot, k=12)
    assert float(h12_rank8.wedge_norms[0, 4]) < 1e-14
    assert abs(float(h12_rank8.pfaffian[0])) < 1e-14
    assert abs(float(h12_rank8.hodge_chirality[0])) < 1e-14

    # Exact isotropic self-dual (+1) and anti-self-dual (-1) chirality in 8D and 12D
    for k in (8, 12):
        Om_sd = np.zeros((k, k), dtype=np.float64)
        for a in range(k // 2):
            Om_sd[2 * a, 2 * a + 1] = 1.0
            Om_sd[2 * a + 1, 2 * a] = -1.0
        Om_asd = Om_sd.copy()
        Om_asd[0, 1] = -1.0
        Om_asd[1, 0] = 1.0
        h_sd = hyperdim.compute_exterior_wedge_hierarchy(Om_sd, k=k)
        h_asd = hyperdim.compute_exterior_wedge_hierarchy(Om_asd, k=k)
        assert abs(float(h_sd.hodge_chirality[0]) - 1.0) < 1e-14
        assert abs(float(h_asd.hodge_chirality[0]) + 1.0) < 1e-14


def test_wilson_triangle_holonomy_o4_cubed_gauge_invariance_and_time_reversal() -> None:
    """Verify exact O(4) x O(4) x O(4) gauge invariance (incl. det=-1) and T-reversal antisymmetry."""
    rng = np.random.default_rng(123)
    A = rng.standard_normal((6, 12, 12))
    Om = 0.5 * (A - np.swapaxes(A, 1, 2))
    base = hyperdim.compute_wilson_triangle_holonomy(Om)

    # Random orthogonal block rotations INCLUDING det = -1 reflections
    G = np.zeros((12, 12), dtype=np.float64)
    for b in range(3):
        Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        if b % 2 == 0 and np.linalg.det(Q) > 0:
            Q[:, 0] *= -1.0  # force det = -1 reflection
        G[4 * b : 4 * (b + 1), 4 * b : 4 * (b + 1)] = Q

    Om_gauge = np.einsum("ij,njk,kl->nil", G.T, Om, G)
    gauged = hyperdim.compute_wilson_triangle_holonomy(Om_gauge)

    assert float(np.max(np.abs(base.cycle_trace - gauged.cycle_trace))) < 1e-13
    assert float(np.max(np.abs(base.skew_circulation - gauged.skew_circulation))) < 1e-13
    assert float(np.max(np.abs(base.singular_values - gauged.singular_values))) < 1e-13
    assert float(np.max(np.abs(base.wilson_fro_norm - gauged.wilson_fro_norm))) < 1e-13

    # Exact time-reversal antisymmetry: I_cycle(-Omega) == -I_cycle(Omega)
    rev = hyperdim.compute_wilson_triangle_holonomy(-Om)
    assert float(np.max(np.abs(base.cycle_trace + rev.cycle_trace))) < 1e-14
    assert float(np.max(np.abs(base.wilson_matrix + rev.wilson_matrix))) < 1e-14

    # Decoupled 8D (+) 4D room must yield identically zero Wilson 3-cycle
    Om_dec = Om.copy()
    Om_dec[:, :8, 8:] = 0.0
    Om_dec[:, 8:, :8] = 0.0
    dec = hyperdim.compute_wilson_triangle_holonomy(Om_dec)
    assert float(np.max(np.abs(dec.wilson_matrix))) == 0.0
    assert float(np.max(np.abs(dec.cycle_trace))) == 0.0


def test_boolean_cube_mobius_and_bianchi_twist_exact_annihilation() -> None:
    """Verify delta_ABC == 0 on arbitrary nonlinear pairwise functions & Bianchi twist == 0 under translation."""
    rng = np.random.default_rng(77)
    n, k = 12, 8

    # Build arbitrary nonlinear pairwise cube: z(a,b,c) = g_0 + g_AB(a,b) + g_BC(b,c) + g_AC(a,c)
    cubes_pair = np.zeros((n, 8, k), dtype=np.float64)
    g0 = rng.standard_normal((n, k))
    gAB = rng.standard_normal((n, 2, 2, k))
    gBC = rng.standard_normal((n, 2, 2, k))
    gAC = rng.standard_normal((n, 2, 2, k))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                idx = 4 * a + 2 * b + c
                cubes_pair[:, idx, :] = g0 + gAB[:, a, b, :] + gBC[:, b, c, :] + gAC[:, a, c, :]

    res_pair = hyperdim.compute_boolean_cube_mobius_tensor(cubes_pair)
    assert float(np.max(np.abs(res_pair.delta_ABC))) < 1e-14
    assert float(np.max(res_pair.walsh_order_var_fracs[:, 2])) < 1e-26

    # Purely additive C translation preserves (A, B) diamond bivector => Bianchi twist Delta Omega_{AB|C} == 0
    cubes_addC = np.zeros((n, 8, k), dtype=np.float64)
    vC = rng.standard_normal((n, k))
    for a in (0, 1):
        for b in (0, 1):
            base_ab = g0 + gAB[:, a, b, :]
            cubes_addC[:, 4 * a + 2 * b + 0, :] = base_ab
            cubes_addC[:, 4 * a + 2 * b + 1, :] = base_ab + vC
    res_addC = hyperdim.compute_boolean_cube_mobius_tensor(cubes_addC)
    assert float(np.max(np.abs(res_addC.bianchi_twist["AB|C"]))) < 1e-14

    # Adding genuine 3rd-order triadic interaction produces exact non-zero delta_ABC and Bianchi twist
    triad = rng.standard_normal((n, k))
    cubes_3 = cubes_pair.copy()
    cubes_3[:, 7, :] += triad
    res_3 = hyperdim.compute_boolean_cube_mobius_tensor(cubes_3)
    assert float(np.max(np.abs(res_3.delta_ABC - triad))) < 1e-13
    assert float(np.mean(np.linalg.norm(res_3.bianchi_twist["AB|C"], axis=1))) > 0.1

    # 2^4 tesseract: arbitrary 3rd-order function annihilates delta_ABCD to < 1e-14
    tess_3 = np.zeros((6, 16, k), dtype=np.float64)
    hABC = rng.standard_normal((6, 2, 2, 2, k))
    hABD = rng.standard_normal((6, 2, 2, 2, k))
    hACD = rng.standard_normal((6, 2, 2, 2, k))
    hBCD = rng.standard_normal((6, 2, 2, 2, k))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                for d in (0, 1):
                    idx = 8 * a + 4 * b + 2 * c + d
                    tess_3[:, idx, :] = hABC[:, a, b, c, :] + hABD[:, a, b, d, :] + hACD[:, a, c, d, :] + hBCD[:, b, c, d, :]
    res_t3 = hyperdim.compute_boolean_cube_mobius_tensor(tess_3)
    assert res_t3.delta_ABCD is not None
    assert float(np.max(np.abs(res_t3.delta_ABCD))) < 1e-13

    quad = rng.standard_normal((6, k))
    tess_4 = tess_3.copy()
    tess_4[:, 15, :] += quad
    res_t4 = hyperdim.compute_boolean_cube_mobius_tensor(tess_4)
    assert res_t4.delta_ABCD is not None
    assert float(np.max(np.abs(res_t4.delta_ABCD - quad))) < 1e-13


def test_bilinear_associator_8d_octonion_vs_quaternion_pair() -> None:
    """Verify exact 0 associator on H (+) H control and non-zero recovery on octonions O."""
    rng = np.random.default_rng(99)
    n_tr, n_ev = 220, 80
    X_tr = rng.standard_normal((n_tr, 8))
    Y_tr = rng.standard_normal((n_tr, 8))
    Z_tr = rng.standard_normal((n_tr, 8))
    X_ev = rng.standard_normal((n_ev, 8))
    Y_ev = rng.standard_normal((n_ev, 8))
    Z_ev = rng.standard_normal((n_ev, 8))

    # 1. Associative H (+) H (4D (+) 4D) control
    B_quat = hyperdim.quaternion_pair_multiplication_tensor()
    XY_q_tr = np.einsum("na,nb,abc->nc", X_tr, Y_tr, B_quat)
    YZ_q_tr = np.einsum("nb,nc,bcd->nd", Y_tr, Z_tr, B_quat)
    L_q_tr = np.einsum("na,nb,abc->nc", XY_q_tr, Z_tr, B_quat)
    R_q_tr = np.einsum("na,nb,abc->nc", X_tr, YZ_q_tr, B_quat)
    assert float(np.max(np.abs(L_q_tr - R_q_tr))) < 1e-13  # associative ground truth

    fit_q = hyperdim.fit_bilinear_associator_8d(
        X_tr, Y_tr, Z_tr, L_q_tr, R_q_tr, xy_states=XY_q_tr, yz_states=YZ_q_tr, ridge=1e-12
    )
    L_q_ev = np.einsum("na,nb,abc->nc", np.einsum("na,nb,abc->nc", X_ev, Y_ev, B_quat), Z_ev, B_quat)
    R_q_ev = np.einsum("na,nb,abc->nc", X_ev, np.einsum("nb,nc,bcd->nd", Y_ev, Z_ev, B_quat), B_quat)
    ev_q = fit_q.evaluate(X_ev, Y_ev, Z_ev, L_q_ev, R_q_ev)
    assert ev_q["associator_norm_mean"] < 1e-9
    assert ev_q["commutator_norm_mean"] > 1.0  # quaternions are non-commutative!

    # 2. Non-associative Cayley-Dickson octonion O ground truth
    B_oct = hyperdim.octonion_multiplication_tensor()
    XY_o_tr = np.einsum("na,nb,abc->nc", X_tr, Y_tr, B_oct)
    YZ_o_tr = np.einsum("nb,nc,bcd->nd", Y_tr, Z_tr, B_oct)
    L_o_tr = np.einsum("na,nb,abc->nc", XY_o_tr, Z_tr, B_oct)
    R_o_tr = np.einsum("na,nb,abc->nc", X_tr, YZ_o_tr, B_oct)
    assert float(np.mean(np.linalg.norm(L_o_tr - R_o_tr, axis=1))) > 5.0

    fit_o = hyperdim.fit_bilinear_associator_8d(
        X_tr, Y_tr, Z_tr, L_o_tr, R_o_tr, xy_states=XY_o_tr, yz_states=YZ_o_tr, ridge=1e-12
    )
    L_o_ev = np.einsum("na,nb,abc->nc", np.einsum("na,nb,abc->nc", X_ev, Y_ev, B_oct), Z_ev, B_oct)
    R_o_ev = np.einsum("na,nb,abc->nc", X_ev, np.einsum("nb,nc,bcd->nd", Y_ev, Z_ev, B_oct), B_oct)
    ev_o = fit_o.evaluate(X_ev, Y_ev, Z_ev, L_o_ev, R_o_ev)
    assert ev_o["r2_associator"] > 0.999999
    assert ev_o["associator_cosine"] > 0.999999
    assert abs(ev_o["norm_preservation_ratio_mean"] - 1.0) < 1e-9
    assert ev_o["norm_preservation_ratio_cv"] < 1e-9

    # 3. Also test pure ternary L-BFGS-B mode (without xy_states/yz_states) on compact octonion trees
    fit_o_tern = hyperdim.fit_bilinear_associator_8d(
        X_tr[:120], Y_tr[:120], Z_tr[:120], L_o_tr[:120], R_o_tr[:120], ridge=1e-4, max_iter=150, n_restarts=1, seed=7
    )
    ev_o_tern = fit_o_tern.evaluate(X_ev, Y_ev, Z_ev, L_o_ev, R_o_ev)
    assert ev_o_tern["associator_cosine"] > 0.85
    assert ev_o_tern["associator_norm_mean"] > 1.0


def test_gate6_nonlinear_nuisance_residual() -> None:
    """Gate #6 must pass orthogonal signal and catch disguised quadratic nuisance leaks."""
    rng = np.random.default_rng(11)
    C_tr = rng.standard_normal((240, 4))
    C_ev = rng.standard_normal((120, 4))
    y_clean_tr = rng.standard_normal(240)
    y_clean_ev = rng.standard_normal(120)
    g6_pass = gates.audit_gate6_nonlinear_nuisance_residual(y_clean_tr, C_tr, y_clean_ev, C_ev, seed=42)
    assert g6_pass.passed is True
    assert g6_pass.max_nonlinear_r2 < 0.02

    # Quadratic leak (linear covariance ~ 0, but GBDT/RBF R^2 >> 0.02!)
    y_leak_tr = C_tr[:, 0] ** 2 - 1.0 + 0.1 * rng.standard_normal(240)
    y_leak_ev = C_ev[:, 0] ** 2 - 1.0 + 0.1 * rng.standard_normal(120)
    g6_fail = gates.audit_gate6_nonlinear_nuisance_residual(y_leak_tr, C_tr, y_leak_ev, C_ev, seed=42)
    assert g6_fail.passed is False
    assert g6_fail.max_nonlinear_r2 > 0.50


def test_gate7_hopf_loop_holonomy_nonabelian_vs_abelian_torus() -> None:
    """Gate #7 must reject abelian U(1)xU(1) torus and confirm non-abelian SU(2) Hopf loop holonomy."""
    m1, m2 = 12, 12
    th = np.linspace(0.0, 2.0 * math.pi, m1, endpoint=False)
    ph = np.linspace(0.0, 2.0 * math.pi, m2, endpoint=False)

    # Abelian torus in orthogonal planes (0,1) and (2,3) embedded in R^8 => [Oh, Ov] == 0
    Z_abel = np.zeros((m1, m2, 8), dtype=np.float64)
    for r, t in enumerate(th):
        for c, p in enumerate(ph):
            Z_abel[r, c, 0] = math.cos(t)
            Z_abel[r, c, 1] = math.sin(t)
            Z_abel[r, c, 2] = math.cos(p)
            Z_abel[r, c, 3] = math.sin(p)
    g7_abel = gates.audit_gate7_hopf_loop_holonomy(Z_abel, n_perm=300, seed=42)
    assert g7_abel.passed is False
    assert g7_abel.obs_commutator_norm < 1e-6

    # Non-abelian SU(2) / Quaternionic-Hopf sweep on S^7 where horizontal & vertical loops share coupled axes
    Z_hopf = np.zeros((m1, m2, 8), dtype=np.float64)
    for r, t in enumerate(th):
        for c, p in enumerate(ph):
            # Coupled SO(3) / SU(2) left-right rotation on two quaternions in S^7
            Z_hopf[r, c, 0] = math.cos(t) * math.cos(p)
            Z_hopf[r, c, 1] = math.sin(t) * math.cos(p)
            Z_hopf[r, c, 2] = math.sin(p)
            Z_hopf[r, c, 3] = math.cos(t + p) * 0.5
            Z_hopf[r, c, 4] = math.cos(t) * math.sin(p)
            Z_hopf[r, c, 5] = math.sin(t) * math.sin(p)
            Z_hopf[r, c, 6] = math.cos(p)
            Z_hopf[r, c, 7] = math.sin(t - p) * 0.5
    g7_hopf = gates.audit_gate7_hopf_loop_holonomy(Z_hopf, n_perm=300, seed=42)
    assert g7_hopf.passed is True
    assert g7_hopf.z_commutator >= 3.5
    assert g7_hopf.norm_gating_applied is False


def test_gate8_irreducibility_catches_rotated_4plus4_and_confirms_12d_3cycle() -> None:
    """Gate #8 must catch rotated 4D(+)4D / 4D(+)4D(+)4D traps and confirm true irreducible 12D 3-cycles."""
    rng = np.random.default_rng(2026)

    # 1. Hidden rotated 4D (+) 4D reducible trap (zero cross-block bivectors in latent frame,
    #    obscured by a dense random O(8) rotation!)
    n_s = 60
    Om_red8 = np.zeros((n_s, 8, 8), dtype=np.float64)
    for i in range(n_s):
        A1 = rng.standard_normal((4, 4))
        A2 = rng.standard_normal((4, 4))
        Om_red8[i, :4, :4] = A1 - A1.T
        Om_red8[i, 4:, 4:] = A2 - A2.T
    Q8, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    Om_red8_rot = np.einsum("ij,njk,kl->nil", Q8, Om_red8, Q8.T)
    # Two independent 4D trajectories rotated by Q8
    Z_red8 = rng.standard_normal((n_s, 6, 8))
    Z_red8_rot = Z_red8 @ Q8.T
    g8_red8 = gates.audit_gate8_irreducibility_null(
        Z_red8_rot, omega_eval=Om_red8_rot, block_dim=4, n_shuffles=200, seed=42
    )
    assert g8_red8.kappa_identity > 0.30  # looks coupled before O(8) optimization!
    assert g8_red8.kappa_irred < 1e-4  # Cayley O(8) optimization exposes exact 4+4 reducibility!
    assert g8_red8.passed is False
    assert g8_red8.verdict == "REDUCIBLE_BLOCK_DECOMPOSABLE"

    # 2. Hidden rotated 4D (+) 4D (+) 4D reducible trap in 12D
    Om_red12 = np.zeros((n_s, 12, 12), dtype=np.float64)
    for i in range(n_s):
        for b in range(3):
            Ab = rng.standard_normal((4, 4))
            Om_red12[i, 4 * b : 4 * (b + 1), 4 * b : 4 * (b + 1)] = Ab - Ab.T
    Q12, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    Om_red12_rot = np.einsum("ij,njk,kl->nil", Q12, Om_red12, Q12.T)
    Z_red12_rot = rng.standard_normal((n_s, 6, 12)) @ Q12.T
    g8_red12 = gates.audit_gate8_irreducibility_null(
        Z_red12_rot, omega_eval=Om_red12_rot, block_dim=4, n_shuffles=200, seed=42
    )
    assert g8_red12.kappa_irred < 1e-4
    assert g8_red12.passed is False

    # 3. Genuine irreducible 12D chiral 3-room cyclic trajectories (State 1 -> 2 -> 3 -> 1 -> 2 -> 3)
    #    Every trajectory rotates across all three 4D rooms coherently!
    Z_cyc = np.zeros((80, 6, 12), dtype=np.float64)
    for i in range(80):
        v1 = rng.standard_normal(4)
        v1 /= np.linalg.norm(v1)
        # Deterministic shared cross-room chiral coupling (state rotates from room 1 -> room 2 -> room 3 -> room 1)
        for t in range(6):
            room = t % 3
            phase = 0.25 * t
            vec = np.cos(phase) * v1 + np.sin(phase) * np.roll(v1, 1)
            Z_cyc[i, t, 4 * room : 4 * (room + 1)] = vec
            # Small cross-room carry-over so adjacent steps sweep M_12, M_23, M_31 strongly
            next_room = (room + 1) % 3
            Z_cyc[i, t, 4 * next_room : 4 * (next_room + 1)] += 0.25 * vec
    Z_cyc += 0.05 * rng.standard_normal(Z_cyc.shape)
    g8_cyc = gates.audit_gate8_irreducibility_null(Z_cyc, block_dim=4, n_shuffles=400, seed=42)
    assert g8_cyc.kappa_irred >= 0.20
    assert g8_cyc.z_brick_shuffle >= 3.5
    assert g8_cyc.p_brick_shuffle < 0.01
    assert g8_cyc.passed is True


def test_gate9_pairwise_sufficiency_regression_and_classification() -> None:
    """Gate #9 must catch disguised nonlinear lower-order features and pass true orthogonal 8D/12D lift."""
    rng = np.random.default_rng(314)
    n_tr, n_ev = 260, 140
    Xl_tr = rng.standard_normal((n_tr, 6))
    Xl_ev = rng.standard_normal((n_ev, 6))
    h_tr = rng.standard_normal((n_tr, 3))
    h_ev = rng.standard_normal((n_ev, 3))

    # Case 1: True irreducible higher-order regression lift
    y_tr = 0.8 * Xl_tr[:, 0] - 0.5 * Xl_tr[:, 1] ** 2 + 1.2 * h_tr[:, 0] - 0.7 * h_tr[:, 1] + 0.3 * rng.standard_normal(n_tr)
    y_ev = 0.8 * Xl_ev[:, 0] - 0.5 * Xl_ev[:, 1] ** 2 + 1.2 * h_ev[:, 0] - 0.7 * h_ev[:, 1] + 0.3 * rng.standard_normal(n_ev)
    # Mix a bit of linear Xl into Xh so LEACE has to work on Discovery-Train
    Xh_tr = h_tr + 0.4 * Xl_tr[:, :3]
    Xh_ev = h_ev + 0.4 * Xl_ev[:, :3]
    g9_pass = gates.audit_gate9_pairwise_sufficiency(
        Xl_tr, Xh_tr, y_tr, Xl_ev, Xh_ev, y_ev, task="regression", n_perm=500, seed=42
    )
    assert g9_pass.passed is True
    assert g9_pass.max_r2_lower_on_higher_pred < 0.02
    assert g9_pass.heldout_lift > 0.15
    assert g9_pass.lift_p_value < 0.005

    # Case 2: Disguised nonlinear pairwise leak (Xh = Xl^2; linear LEACE cannot remove it, GBDT/RBF catches it!)
    Xh_leak_tr = np.column_stack([Xl_tr[:, 0] ** 2, Xl_tr[:, 1] ** 2, Xl_tr[:, 0] * Xl_tr[:, 1]])
    Xh_leak_ev = np.column_stack([Xl_ev[:, 0] ** 2, Xl_ev[:, 1] ** 2, Xl_ev[:, 0] * Xl_ev[:, 1]])
    y_nl_tr = 1.5 * Xl_tr[:, 0] ** 2 + 0.2 * rng.standard_normal(n_tr)
    y_nl_ev = 1.5 * Xl_ev[:, 0] ** 2 + 0.2 * rng.standard_normal(n_ev)
    g9_leak = gates.audit_gate9_pairwise_sufficiency(
        Xl_tr, Xh_leak_tr, y_nl_tr, Xl_ev, Xh_leak_ev, y_nl_ev, task="regression", n_perm=300, seed=42
    )
    assert g9_leak.passed is False
    assert g9_leak.max_r2_lower_on_higher_pred > 0.40

    # Case 3: Pure noise higher-order feature => PAIRWISE_SUFFICIENT_NULL
    y_lo_tr = 1.0 * Xl_tr[:, 0] + 0.5 * Xl_tr[:, 1] + 0.3 * rng.standard_normal(n_tr)
    y_lo_ev = 1.0 * Xl_ev[:, 0] + 0.5 * Xl_ev[:, 1] + 0.3 * rng.standard_normal(n_ev)
    g9_null = gates.audit_gate9_pairwise_sufficiency(
        Xl_tr, h_tr, y_lo_tr, Xl_ev, h_ev, y_lo_ev, task="regression", n_perm=300, seed=42
    )
    assert g9_null.passed is False

    # Case 4: Classification task with genuine orthogonal higher-order signal
    yc_tr = (0.5 * Xl_tr[:, 0] + 1.4 * h_tr[:, 0] + 0.3 * rng.standard_normal(n_tr) > 0.0).astype(int)
    yc_ev = (0.5 * Xl_ev[:, 0] + 1.4 * h_ev[:, 0] + 0.3 * rng.standard_normal(n_ev) > 0.0).astype(int)
    g9_cls = gates.audit_gate9_pairwise_sufficiency(
        Xl_tr, Xh_tr, yc_tr, Xl_ev, Xh_ev, yc_ev, task="classification", n_perm=500, seed=42
    )
    assert g9_cls.passed is True
    assert g9_cls.max_r2_lower_on_higher_pred < 0.02
    assert g9_cls.heldout_lift > 0.10
    assert g9_cls.lift_p_value < 0.005
