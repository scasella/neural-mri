"""Zero-PyTorch command-line interface for platonic_mri (`python -m platonic_mri`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import numpy as np
from scipy.stats import chi2

import platonic_mri
from platonic_mri import gates


def run_selftest(*, seed: int = 42) -> dict[str, Any]:
    """Execute a fast (< 1.0 s) zero-PyTorch self-test covering primitives and all 5 audit gates."""
    t0 = time.perf_counter()
    assert "torch" not in sys.modules, "platonic_mri must NOT import torch!"
    assert "transformers" not in sys.modules, "platonic_mri must NOT import transformers!"

    rng = np.random.default_rng(seed)
    checks: dict[str, dict[str, Any]] = {}

    # 1. Core primitives: LEACE + 2-view & 3-view swap-invariant CCA + Procrustes + Bivectors + Engine
    n_p, d_a, d_b, d_c = 60, 24, 20, 18
    latent_u = rng.standard_normal((n_p, 6))
    latent_v = rng.standard_normal((n_p, 6))
    W_a = rng.standard_normal((6, d_a))
    W_b = rng.standard_normal((6, d_b))
    W_c = rng.standard_normal((6, d_c))
    C_u = rng.standard_normal((n_p, 3))
    C_v = rng.standard_normal((n_p, 3))
    XA_u = latent_u @ W_a + 0.8 * (C_u @ rng.standard_normal((3, d_a))) + 0.1 * rng.standard_normal((n_p, d_a))
    XA_v = latent_v @ W_a + 0.8 * (C_v @ rng.standard_normal((3, d_a))) + 0.1 * rng.standard_normal((n_p, d_a))
    XB_u = latent_u @ W_b + 0.8 * (C_u @ rng.standard_normal((3, d_b))) + 0.1 * rng.standard_normal((n_p, d_b))
    XB_v = latent_v @ W_b + 0.8 * (C_v @ rng.standard_normal((3, d_b))) + 0.1 * rng.standard_normal((n_p, d_b))
    XC_u = latent_u @ W_c + 0.1 * rng.standard_normal((n_p, d_c))
    XC_v = latent_v @ W_c + 0.1 * rng.standard_normal((n_p, d_c))

    le = platonic_mri.leace_erase(np.vstack([XA_u, XA_v]), np.vstack([C_u, C_v]), tol=1e-10)
    swap_mask = rng.random(n_p) < 0.5
    XA_u_sw = np.where(swap_mask[:, None], XA_v, XA_u)
    XA_v_sw = np.where(swap_mask[:, None], XA_u, XA_v)
    XB_u_sw = np.where(swap_mask[:, None], XB_v, XB_u)
    XB_v_sw = np.where(swap_mask[:, None], XB_u, XB_v)
    XC_u_sw = np.where(swap_mask[:, None], XC_v, XC_u)
    XC_v_sw = np.where(swap_mask[:, None], XC_u, XC_v)

    cca2 = platonic_mri.fit_symmetrized_group_cca(XA_u, XA_v, XB_u, XB_v, n_pca=12, max_modes=6)
    cca2_sw = platonic_mri.fit_symmetrized_group_cca(XA_u_sw, XA_v_sw, XB_u_sw, XB_v_sw, n_pca=12, max_modes=6)
    swap_err_2 = float(np.max(np.abs(cca2.A_axes - cca2_sw.A_axes)))

    cca3 = platonic_mri.fit_multiset_symmetrized_cca(
        [XA_u, XB_u, XC_u], [XA_v, XB_v, XC_v], n_pca=12, max_modes=6
    )
    cca3_sw = platonic_mri.fit_multiset_symmetrized_cca(
        [XA_u_sw, XB_u_sw, XC_u_sw], [XA_v_sw, XB_v_sw, XC_v_sw], n_pca=12, max_modes=6
    )
    swap_err_3 = float(np.max(np.abs(cca3.axes[0] - cca3_sw.axes[0])))

    Q_orth, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    ZA_blk = rng.standard_normal((40, 2, 4))
    ZB_blk = ZA_blk @ Q_orth
    proc = platonic_mri.align_procrustes_blocks(ZA_blk, ZB_blk)

    path_demo = rng.standard_normal((8, 6))
    om_f = platonic_mri.compute_spherical_levy_bivectors([path_demo])[0]
    om_r = platonic_mri.compute_spherical_levy_bivectors([path_demo[::-1]])[0]
    rev_err = float(np.max(np.abs(om_f + om_r)))
    om_b = platonic_mri.compute_brownian_spherical_bivector(path_demo)

    engine = platonic_mri.PlatonicTransferEngine(n_pca=12, max_cca_modes=6, max_weights=4, n_boot=30, seed=seed)
    engine.fit_unsupervised(XA_u, XA_v, XB_u, XB_v, C_A_u=C_u, C_A_v=C_v, C_B_u=C_u, C_B_v=C_v)
    law_c = engine.fit_sparse_antisymmetric_law(XA_u, XA_v, XB_u, XB_v, source="consensus", max_weights=4)

    prim_ok = bool(
        le.max_cov_residual < 1e-13
        and swap_err_2 == 0.0
        and swap_err_3 == 0.0
        and float(np.min(proc.subspace_cosines)) > 0.999
        and rev_err < 1e-14
        and om_b.shape == (15,)
        and law_c.n_weights <= 4
    )
    checks["primitives"] = {
        "passed": prim_ok,
        "leace_max_cov": le.max_cov_residual,
        "cca2_swap_err": swap_err_2,
        "cca3_swap_err": swap_err_3,
        "procrustes_min_cos": round(float(np.min(proc.subspace_cosines)), 6),
        "bivector_rev_err": rev_err,
        "engine_law_weights": law_c.n_weights,
    }

    # 2. Gate #1: Top-K chi2_4-tail Clifford Torus Null
    G_raw = rng.standard_normal((160, 4))
    u_tail = rng.uniform(1.0 - (4.0 / 128.0), 1.0 - 1e-12, size=160)
    Z_topk_null = (G_raw / np.linalg.norm(G_raw, axis=1, keepdims=True)) * np.sqrt(chi2.ppf(u_tail, df=4))[:, None]
    g1 = gates.audit_gate1_topk_clifford_torus(Z_topk_null, k_active=4, n_total_blocks=128, n_null_draws=120, seed=seed)
    g1_ok = bool(g1.n_passing_naive_fdr05 == 1 and g1.n_surviving_cond_fdr05 == 0)
    checks["gate1_topk_clifford_torus"] = {
        "passed": g1_ok,
        "naive_hits": g1.n_passing_naive_fdr05,
        "cond_hits": g1.n_surviving_cond_fdr05,
        "obs_void": g1.mean_obs_origin_void,
        "verdict": g1.verdict,
    }

    # 3. Gate #2: Isotropic Random-Matrix Skew Null
    M_iso = rng.standard_normal((12, 12))
    g2_null = gates.audit_gate2_isotropic_skew(M_iso, n_perm=300, seed=seed)
    A_curl = rng.standard_normal((12, 12))
    M_curl = A_curl - A_curl.T
    g2_curl = gates.audit_gate2_isotropic_skew(M_curl, n_perm=300, seed=seed)
    g2_ok = bool(
        abs(g2_null.isotropic_skew_baseline - 0.6770) < 0.001
        and g2_curl.skew_frobenius_share > 0.999
        and g2_curl.exceeds_isotropic_null
    )
    checks["gate2_isotropic_skew"] = {
        "passed": g2_ok,
        "iso_baseline_d12": g2_null.isotropic_skew_baseline,
        "curl_share": g2_curl.skew_frobenius_share,
        "curl_verdict": g2_curl.verdict,
    }

    # 4. Gate #3: Signed 3-Regime Order-Asymmetry Triad
    bu = rng.standard_normal(120)
    bv = rng.standard_normal(120)
    eps = 0.05 * rng.standard_normal(120)
    # Recency: L(u->v) - L(v->u) = -(bv - bu) + eps -> r < 0
    g3_rec = gates.audit_gate3_signed_order_triad(-bv + eps, -bu, bu, bv, n_boot=100, seed=seed)
    # Primacy: L(u->v) - L(v->u) = +(bv - bu) + eps -> r > 0
    g3_pri = gates.audit_gate3_signed_order_triad(-bu + eps, -bv, bu, bv, n_boot=100, seed=seed)
    g3_ok = bool(
        g3_rec.regime_classification == "OVERDAMPED_RECENCY_OVERWRITE"
        and g3_pri.regime_classification == "IRREVERSIBLE_CLIFF_PRIMACY"
        and g3_rec.share_sum_error < 1e-12
        and g3_pri.share_sum_error < 1e-12
    )
    checks["gate3_signed_order_triad"] = {
        "passed": g3_ok,
        "recency_regime": g3_rec.regime_classification,
        "primacy_regime": g3_pri.regime_classification,
        "max_sum_err": max(g3_rec.share_sum_error, g3_pri.share_sum_error),
    }

    # 5. Gate #4: Trans-Chromosomal GLS & Cis-Synteny Trap (10 chromosomes -> GLS removes global batch, exposes cis)
    n_g, n_s = 120, 60
    chroms = np.array([f"chr{(i // 12) + 1}" for i in range(n_g)])
    batch_factor = rng.standard_normal((2, n_s))
    batch_loadings = rng.standard_normal((n_g, 2))
    X_bio = rng.standard_normal((n_g, n_s)) + 2.0 * (batch_loadings @ batch_factor)
    for c_idx in range(10):
        arm_f = rng.standard_normal((1, n_s))
        X_bio[c_idx * 12 : (c_idx + 1) * 12] += 0.75 * arm_f
    g4 = gates.audit_gate4_trans_chromosomal_gls(X_bio, chroms, ridge_frac=1e-2, r_thresh=0.25)
    g4_ok = bool(
        g4.Z_gls.shape == (n_g, n_s)
        and g4.gls_stats["trans_tail_abs_rate"] < g4.raw_stats["trans_tail_abs_rate"]
        and g4.cis_trans_inflation_gls > 3.0
        and g4.requires_trans_masking
    )
    checks["gate4_trans_chromosomal_gls"] = {
        "passed": g4_ok,
        "batch_cut_x": g4.batch_noise_reduction_x,
        "cis_trans_infl_gls": g4.cis_trans_inflation_gls,
        "verdict": g4.verdict,
    }

    # 6. Gate #5: Two-Sided Brownian Bivector Scaling Trap
    paths_g5: list[np.ndarray] = []
    park_pairs: list[tuple[int, int]] = []
    for p_idx in range(20):
        # Verbose diffusive random walk (m=24) vs. terse random walk (m=6)
        pv = np.cumsum(rng.standard_normal((24, 6)), axis=0)
        pt = np.cumsum(rng.standard_normal((6, 6)), axis=0)
        paths_g5.append(pv)
        paths_g5.append(pt)
        park_pairs.append((2 * p_idx, 2 * p_idx + 1))
    g5 = gates.audit_gate5_brownian_bivector_scaling(paths_g5, parkinsons_pairs=park_pairs, seed=seed)
    g5_ok = bool(
        g5.leace_max_cov_residual < 1e-12
        and g5.regimes["raw_allpairs_O_m2"]["r_vs_steps"] > 0.3
        and g5.regimes["naive_1_over_m_s7_O_inv_sqrt_m"]["r_vs_steps"] < -0.3
        and g5.regimes["brownian_s7_plus_leace"]["abs_r_vs_steps"] < 1e-6
    )
    checks["gate5_brownian_bivector_scaling"] = {
        "passed": g5_ok,
        "raw_r": g5.regimes["raw_allpairs_O_m2"]["r_vs_steps"],
        "naive_r": g5.regimes["naive_1_over_m_s7_O_inv_sqrt_m"]["r_vs_steps"],
        "brownian_leace_r": g5.regimes["brownian_s7_plus_leace"]["r_vs_steps"],
        "leace_max_cov": g5.leace_max_cov_residual,
        "verdict": g5.verdict,
    }

    assert "torch" not in sys.modules, "platonic_mri selftest unexpectedly imported torch!"
    assert "transformers" not in sys.modules, "platonic_mri selftest unexpectedly imported transformers!"

    all_passed = all(c["passed"] for c in checks.values())
    return {
        "version": platonic_mri.__version__,
        "all_passed": all_passed,
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="platonic-mri",
        description="Standalone zero-PyTorch Platonic Geometry & 5-Gate Falsification CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"platonic_mri {platonic_mri.__version__} (neural-mri v{platonic_mri.__version__})",
    )
    sub = parser.add_subparsers(dest="command")

    p_self = sub.add_parser("selftest", help="Run <1s zero-PyTorch self-test across primitives and all 5 audit gates.")
    p_self.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")

    p_arch = sub.add_parser("verify-archives", help="Verify all 19/19 immutable SHA-256 archive manifests.")
    p_arch.add_argument("--fast", action="store_true", help="Check file presence instead of full bit-for-bit SHA-256.")
    p_arch.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")

    args = parser.parse_args(argv)
    if args.command == "selftest":
        report = run_selftest()
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"platonic_mri v{report['version']} selftest | "
                f"zero_torch={report['zero_torch_verified']} | "
                f"elapsed={report['elapsed_seconds']:.3f}s"
            )
            print("-" * 76)
            for name, detail in report["checks"].items():
                status = "PASS" if detail["passed"] else "FAIL"
                print(f"  [{status}] {name:32s} {json.dumps(detail)}")
            print("-" * 76)
            print(f"Overall: {'ALL PASSED' if report['all_passed'] else 'FAILED'}")
        return 0 if report["all_passed"] else 1

    if args.command == "verify-archives":
        from neural_mri.wave3_archives import verify_all_19_archives

        res = verify_all_19_archives(full_hash=not args.fast)
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            status = "INTACT" if res["all_intact"] else "FAILED"
            print(
                f"SHA-256 Archives: {res['manifests_verified']}/{res['manifests_total']} manifests "
                f"({res['total_files_verified']} locked files, full_hash={res['full_hash_checked']}) -> {status}"
            )
            for err in res["errors"]:
                print(f"  ERROR: {err}")
        return 0 if res["all_intact"] else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
