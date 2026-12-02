"""Mandatory zero-GPU verification suite for CellGemma x Neural MRI — Wave 2.

Runs in < 10 s inside the locked ``.venv`` with ZERO network calls and ZERO PyTorch imports:
  1. 12/12 SHA-256 Archive Integrity (10 historical + 11th v1.1 + 12th Wave 1 = 996 files).
  2. Zero-PyTorch offline purity of Stage B & Unified Observatory Hub (/cellgemma + /api/cellgemma/wave2).
  3. LEACE idempotence & cross-covariance residuals (< 1e-11) on Move 2 Bio-LEACE and Move 3 Lineage-LEACE.
  4. Strict non-circularity bitwise invariance test for Move 2 Table A.21 predictor (shuffled/masked status).
  5. Exact Helmholtz decomposition (sym_err < 1e-12, skew_err < 1e-12) and row-stochastic T_ij^bio.
  6. XML-valid >= 15 KB publication SVGs (fig3 & fig4) and Stage A hardware/disk provenance guardrails.
"""

from __future__ import annotations

import copy
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR, FIGURES_DIR, ROOT, read_json
from neural_mri.cellgemma.live_gpnmb_mri import (
    _build_delta_maps,
    compute_noncircular_table_a21_scores,
    fit_live_bio_leace,
)
from neural_mri.cellgemma.gene_atlas import build_curated_hgnc_pathways
from neural_mri.cellgemma.wave2_prompts import (
    TABLE_A21_COMPOUNDS,
    WAVE2_DIR,
    verify_all_12_archives,
)


def test_12_of_12_archive_manifests_intact() -> None:
    res = verify_all_12_archives()
    assert res["all_intact"] is True
    assert res["manifests_verified"] == 12
    assert res["twelfth_wave1_files"] == 7
    assert res["total_files_verified"] >= 996


def test_zero_torch_stage_b_purity_and_budgets() -> None:
    # Fresh subprocess verifying importing Stage B modules never pulls torch or transformers
    code = (
        "import sys; "
        "import neural_mri.cellgemma.wave2_prompts, neural_mri.cellgemma.live_gpnmb_mri, "
        "neural_mri.cellgemma.cross_kingdom_atlas, neural_mri.cellgemma.figures_wave2, "
        "neural_mri.cellgemma.api, neural_mri.observatory_hub; "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "print('ZERO_TORCH_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ZERO_TORCH_OK" in proc.stdout

    w2 = read_json(WAVE2_DIR / "cellgemma_wave2_summary.json")
    assert w2["zero_torch_verified"] is True
    assert w2["elapsed_seconds"] < 25.0
    assert w2["memory_report"]["peak_rss_gb"] <= 2.5
    assert w2["archives_entry"]["all_intact"] is True
    assert w2["archives_exit"]["all_intact"] is True


def test_move2_bio_leace_and_noncircular_bitwise_invariance() -> None:
    m2_sum = read_json(WAVE2_DIR / "live_gpnmb_mri_summary.json")
    aud = m2_sum["live_bio_leace_audit"]
    assert aud["max_cov_residual"] < 1e-11
    assert aud["max_proj_residual"] < 1e-11
    assert aud["idempotence_error"] < 1e-11

    # Explicit non-circularity test: pass original, inverted/shuffled, and stripped status fields!
    w1_cache = np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False)
    canonical_genes = [str(s) for s in w1_cache["gene_symbols"]]
    w1_cache.close()
    g2i = {g: i for i, g in enumerate(canonical_genes)}
    pathways = build_curated_hgnc_pathways(canonical_genes)

    meta = read_json(WAVE2_DIR / "move2_harvest_meta.json")
    arr = np.load(WAVE2_DIR / "move2_live_harvest.npz", allow_pickle=False)
    try:
        layers = [int(x) for x in arr["layers"]]
        h_last = arr["h_last_f16"].astype(np.float32)
        log_p_plus = arr["log_p_plus_f16"].astype(np.float32)
        log_p_minus = arr["log_p_minus_f16"].astype(np.float32)
        log_odds = (log_p_plus - log_p_minus).astype(np.float32)
    finally:
        arr.close()

    pid_to_idx, dh_last, d_lo, d_lp, _ = _build_delta_maps(
        h_last, log_odds, log_p_plus, log_p_minus, meta["records"]
    )
    dh_l23 = dh_last[:, layers.index(23), :]
    dh_l41 = dh_last[:, layers.index(41), :]
    dh_l23_clean, _ = fit_live_bio_leace(dh_l23, d_lo, meta["records"], g2i, pathways)

    c_orig = copy.deepcopy(TABLE_A21_COMPOUNDS)
    c_inv = copy.deepcopy(TABLE_A21_COMPOUNDS)
    for row in c_inv:
        if row["wetlab_status"] == "validated_hit":
            row["wetlab_status"] = "false_positive"
        elif row["wetlab_status"] == "false_positive":
            row["wetlab_status"] = "validated_hit"
        else:
            row["wetlab_status"] = "corrupted_label"
        row["wetlab_surface_fold"] = {"B-CPAP": 999.0, "IHH-4": -999.0, "TPC-1": 0.0}
    c_stripped = [{k: v for k, v in row.items() if not k.startswith("wetlab_")} for row in TABLE_A21_COMPOUNDS]

    kwargs = dict(
        pid_to_idx=pid_to_idx,
        dh_l23_raw=dh_l23,
        dh_l23_clean=dh_l23_clean,
        dh_l41_raw=dh_l41,
        d_lo=d_lo,
        d_lp=d_lp,
        rollouts=meta["rollouts"],
        g2i=g2i,
    )
    out_orig = compute_noncircular_table_a21_scores(c_orig, **kwargs)
    out_inv = compute_noncircular_table_a21_scores(c_inv, **kwargs)
    out_stripped = compute_noncircular_table_a21_scores(c_stripped, **kwargs)

    assert out_orig == out_inv, "Move 2 predictor MUST be bitwise invariant to wet-lab status shuffling!"
    assert out_orig == out_stripped, "Move 2 predictor MUST be bitwise invariant to wet-lab status deletion!"

    # Move 2D: Context-dependent bilinear operator Eq. M.2 ANOVA exactness
    mctx = m2_sum["move2d_context_bilinear_operator"]
    assert mctx["n_perturbations_6ctx"] >= 20
    for key in ("l23_leace_hidden_2560d", "deg_log_odds_19881d", "gpnmb_scalar_6xP", "cytolysis_scalar_6xP"):
        d = mctx["eq_m2_decomposition"][key]
        assert d["anova_sum_err"] < 1e-10
        assert d["interaction_effective_rank"] >= 1.0


def test_move3_leace_helmholtz_and_markov_invariants() -> None:
    bio = read_json(WAVE2_DIR / "bio_perturbation_atlas_64.json")
    assert bio["n_cases"] == 64
    assert len(bio["bio_tr_idx"]) == 48
    assert len(bio["bio_te_idx"]) == 16
    assert set(bio["bio_tr_idx"]).isdisjoint(set(bio["bio_te_idx"]))

    m3 = read_json(WAVE2_DIR / "cross_kingdom_summary.json")
    for row in m3["test3_1_depth_emergence_and_a2_isotope"]["layers"]:
        assert row["leace_audit_delta"]["max_cov_residual"] < 1e-11
        assert row["leace_audit_delta"]["idempotence_error"] < 1e-11

    helm = m3["test3_3_biological_counter_torque_and_curl"]["helmholtz_escalation_curl"]
    assert helm["sym_err"] < 1e-12
    assert helm["skew_err"] < 1e-12
    assert helm["recon_err"] < 1e-12

    tr = m3["test3_4_backfire_transmutation_and_ising_null"]
    for key in ("T_bio_soft_backfire", "T_bio_hard_backfire", "T_bio_soft_stabilize", "T_bio_soft_mismatch"):
        mat = np.array(tr[key], dtype=np.float64)
        assert mat.shape == (8, 8)
        assert np.all(mat >= 0.0) and np.all(mat <= 1.0 + 1e-6)
        assert np.allclose(mat.sum(axis=1), 1.0, atol=1e-3), f"{key} rows not stochastic: {mat.sum(axis=1)}"
    assert tr["row_sums_max_err"] < 1e-6

    # Exact 5D P_{A1..A8}^perp orthogonality/idempotence, A6 continuous isotope, and L23<->128-Block BSF antisymmetry
    p5 = m3["test3_2_cross_kingdom_bridge"]["L23"]["subspace_comparison_6d_vs_comp6d_vs_perp5d"]["perp5_projector_audit"]
    assert p5["perp_dim"] == 5
    assert p5["max_orth_err"] < 1e-12
    assert p5["max_idempotence_err"] < 1e-12
    assert p5["max_centroid_null_err"] < 1e-12
    assert "a6_isotope_check" in m3["test3_1_depth_emergence_and_a2_isotope"]
    assert m3["test3_1_depth_emergence_and_a2_isotope"]["a6_isotope_check"]["n_cases"] == 8
    pte_bsf = m3["test3_5_interventional_shift_and_bsf_alignment"]["platonic_engine_l23_to_128block_bsf"]
    assert pte_bsf["zero_shot_max_antisym_error"] < 1e-12
    assert pte_bsf["bio_te_48pairs_procrustes_perm1k_p"] < 0.05


def test_wave2_svgs_xml_valid_and_size() -> None:
    for fname in (
        "fig3_live_gpnmb_therapeutic_window.svg",
        "fig4_cross_kingdom_periodic_table.svg",
    ):
        p = FIGURES_DIR / fname
        assert p.is_file(), f"Missing Wave 2 SVG: {p}"
        raw = p.read_bytes()
        assert len(raw) >= 15_000, f"{fname} too small: {len(raw)} bytes"
        root = ET.fromstring(raw)
        assert root.tag.endswith("svg")


def test_harvest_provenance_hardware_and_sanity_guardrails() -> None:
    prov = read_json(WAVE2_DIR / "harvest_provenance.json")
    assert prov["free_disk_final_gib"] >= 14.0
    assert prov["mps_alloc_gb"] <= 11.5
    assert prov["memory_report"]["peak_rss_gb"] <= 17.5
    assert prov["sanity_gate"]["valid_deg_generation"] is True
    assert prov["sanity_gate"]["single_token_rate"] == 1.0
    assert prov["sanity_gate"]["kv_cache_parity_plus_corr"] >= 0.999
    assert prov["sanity_gate"]["kv_cache_parity_minus_corr"] >= 0.999


def test_observatory_hub_wave2_endpoints_and_legacy_contract() -> None:
    from neural_mri.observatory_hub import create_unified_hub_app

    t0 = time.perf_counter()
    app = create_unified_hub_app()
    boot_s = time.perf_counter() - t0
    assert boot_s < 1.5, f"Observatory boot exceeded 1.5 s: {boot_s:.3f} s"

    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    # Verify legacy #cockpitGrid a.cockpit-card count stays strictly 6!
    m = re.search(r'id="cockpitGrid"[^>]*>(.*?)</section>', r_home.text, re.S)
    assert m is not None
    assert len(re.findall(r'class="cockpit-card"', m.group(1))) == 6

    r_page = client.get("/cellgemma")
    assert r_page.status_code == 200
    assert "Wave 2 Live Perturbation" in r_page.text

    r_sum = client.get("/api/cellgemma/summary")
    assert r_sum.status_code == 200
    assert r_sum.json()["wave2_available"] is True

    r_w2 = client.get("/api/cellgemma/wave2")
    assert r_w2.status_code == 200
    payload = r_w2.json()
    assert payload["available"] is True
    assert len(payload["move2"]["move2a_table_a21_live"]["compounds"]) == 10
    assert payload["move3"]["n_cases"] == 64

    for fig in ("fig3_live_gpnmb_therapeutic_window.svg", "fig4_cross_kingdom_periodic_table.svg"):
        rf = client.get(f"/api/cellgemma/figures/{fig}")
        assert rf.status_code == 200
        ET.fromstring(rf.content)
