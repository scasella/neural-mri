#!/usr/bin/env python3
"""Zero-GPU CLI runner for the System-Atlas Discovery Probe (< 30s, <= 2.5 GB RSS, 0 PyTorch)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

assert "torch" not in sys.modules, "PyTorch must not be loaded at discovery_probe CLI startup!"

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.system_atlas import load_config  # noqa: E402
from neural_mri.system_atlas.discovery_probe import run_system_atlas_discovery_probe  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    assert "torch" not in sys.modules, "PyTorch leaked during CLI imports!"
    parser = argparse.ArgumentParser(
        description="Run zero-GPU System-Atlas Discovery Probe (Probes A, B, C)."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "system_atlas_primary.yaml"),
        help="Path to system_atlas config YAML",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional custom output directory (defaults to artifacts/system_atlas_discovery_probe)",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    res = run_system_atlas_discovery_probe(
        cfg,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        seed=args.seed,
    )

    hm = res["headline_metrics"]
    pa = hm["probe_a"]
    pb = hm["probe_b"]
    pc = hm["probe_c"]
    arch = res["archives_11"]

    print(
        f"[discovery_probe] Done in {res['elapsed_seconds']:.2f}s | peak_rss={res['memory']['peak_rss_gb']:.3f} GB | "
        f"zero_torch={res['zero_torch_loaded']} | archives={arch['manifests_verified']}/11 "
        f"({arch['total_files_verified']} files, intact={arch['all_intact']})"
    )
    print(
        f"[Probe A] M_rem: eff_rank={pa['M_rem_eff_rank_cons']:.2f}, Q<->G cos={pa['M_rem_frob_cos_QG']:.4f}, "
        f"Hungarian6={pa['M_rem_hungarian_top6_sum']:.3f} (p={pa['M_rem_hungarian_top6_p']:.2e}) | "
        f"M_post skew_frac={pa['M_post_skew_frac_cons']:.3f} (S_sym cos={pa['M_post_S_sym_QG_cos']:.3f} p={pa['M_post_S_sym_QG_p']:.2e}, "
        f"A_skew cos={pa['M_post_A_skew_QG_cos']:.3f} p={pa['M_post_A_skew_QG_p']:.2e})"
    )
    print(
        f"[Probe A] Codebook: {pa['codebook_unique_ternary_codes']}/8 unique codes | "
        f"OPTIMA NC: 6D={pa['quantum_6D_optima_nc_acc']*100:.2f}% vs 12D={pa['full_12D_optima_nc_acc']*100:.2f}% | "
        f"P_perp(5D) Held208 r_proc={pa['P_perp_5D_heldout208_procrustes_r']:.4f} (p={pa['P_perp_5D_heldout208_p']:.2e}), "
        f"OPT128 r_proc={pa['P_perp_5D_optima128_procrustes_r']:.4f} (p={pa['P_perp_5D_optima128_p']:.2e})"
    )
    print(
        f"[Probe B] Global K=8/12/16 ARI(Q,G)={pb['K8_ari_QG']:.3f}/{pb['K12_ari_QG']:.3f}/{pb['K16_ari_QG']:.3f} | "
        f"Verified Isotopes ({pb['n_verified_isotopes']}): {pb['verified_isotopes']} | "
        f"Partial: {pb['candidate_partial']}"
    )
    print(
        f"[Probe C] Backfire T_ij off-diag Q<->G: hard r={pc['backfire_offdiag_QG_hard_r']:.3f} (p={pc['backfire_offdiag_QG_hard_p']:.2e}), "
        f"soft r={pc['backfire_offdiag_QG_soft_r']:.3f} (p={pc['backfire_offdiag_QG_soft_p']:.2e}) | "
        f"NonCS->OPT cons soft r={pc['backfire_NonCS_to_OPT_cons_soft_r']:.3f} (p={pc['backfire_NonCS_to_OPT_cons_soft_p']:.2e}) | "
        f"Parkinson's A pol vs pln p(rho/cos)={pc['parkinsons_a_pol_vs_pln_rho_p_cons']:.3f}/{pc['parkinsons_a_pol_vs_pln_cos_p_cons']:.3f}"
    )
    print(
        f"[Probe C] s2->s4 Curl: ||J||/||L||={pc['s2_s4_curl_norm_frac_QG']} | "
        f"J_curl Q<->G cos={pc['s2_s4_J_curl_QG_frob_cos']:.4f} (p={pc['s2_s4_J_curl_QG_p']:.2e}) | "
        f"Element turning profile Q<->G r={pc['s2_s4_turn_deg_profile_QG_r']:.4f}"
    )
    print("[Campaign Decision Gate]:")
    for item in res["campaign_decision"]["ranked_campaigns"]:
        print(f"  #{item['rank']} {item['campaign_id']} ({item['evidence_score_0_100']:.1f}/100): {item['title']}")

    assert "torch" not in sys.modules, "PyTorch leaked before discovery_probe CLI exit!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
