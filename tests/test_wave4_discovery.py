"""Comprehensive Zero-GPU Verification Suite for Wave 4 (`v4.0` Unified Structural Discovery).

Runs strictly inside the repository's primary locked ``.venv`` with ZERO network
calls and ZERO PyTorch/transformers imports:
  1. Bitwise 0.00e+00 3-way swap invariance on ``fit_multiset_symmetrized_cca``.
  2. Exact < 1e-15 collinear annihilation & time-reversal antisymmetry on
     ``compute_spherical_levy_bivectors``.
  3. 15/15 legacy & 16/16 unified SHA-256 Archive Manifests bit-for-bit intact.
  4. Zero-PyTorch import purity across all Wave 4 modules & Observatory Hub
     (boot < 1.5 s, #wave4Grid == 3, 16/16 archives badge, all Wave 4 routes HTTP 200).
  5. Campaign A: CMV 28-plane Levy conservation (> +20 sigma vs both conditional
     scramble nulls), Top-4 orbital debate cards, and Track A2 7-wt CoT law
     (OPTIMA > 75%, bilateral zero-shot transfer, Parkinson's within 50% +/- 8%).
  6. Campaign B: 42-layer CellGemma PLE crystallization (L23->L24 jump, L35 peak),
     42-layer MHA Block-Ising flip, Top-K Clifford Torus conditional null audit,
     and 3-way unanimous Dark-Proteome Encyclopedia (broad & C*orf*-only).
  7. Campaign C: Expanded wild_corpus_v2 (N=480-620, >= 40% post-cutoff, 100% HTTPS),
     3-species multiset CCA swap invariance, post_subsource_r2 < 1e-10 on all axes,
     and Overdamped Recency-Overwrite vs Genuine Path Hysteresis across 240 RK4 ODEs.
  8. XML-valid Wave 4 publication SVGs (fig7, fig8, fig9) and offline suite budgets
     (< 25 s, <= 2.5 GB RSS, >= 14.0 GiB free disk, Manifest #16 deterministic parity).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from neural_mri.platonic_engine import (
    compute_spherical_levy_bivectors,
    fit_multiset_symmetrized_cca,
)
from neural_mri.wave3_archives import verify_all_15_archives, verify_all_16_archives
from neural_mri.wave4_discovery import ROOT, WAVE4_OUT_DIR, read_json


def test_multiset_symmetrized_cca_bitwise_3way_swap_invariance() -> None:
    rng = np.random.default_rng(31)
    n_pairs = 160
    dims = (36, 28, 32)
    topic = rng.normal(scale=4.0, size=(n_pairs, 5))
    sig_u = rng.normal(size=(n_pairs, 5))
    sig_v = rng.normal(size=(n_pairs, 5))

    views_u, views_v = [], []
    for d in dims:
        T_mat = rng.normal(size=(5, d))
        P_mat = rng.normal(size=(5, d))
        views_u.append(topic @ T_mat + sig_u @ P_mat + 0.1 * rng.normal(size=(n_pairs, d)))
        views_v.append(topic @ T_mat + sig_v @ P_mat + 0.1 * rng.normal(size=(n_pairs, d)))

    m_orig = fit_multiset_symmetrized_cca(views_u, views_v, n_pca=16, ridge=5e-2, max_modes=6)

    flip = rng.random(n_pairs) < 0.5
    views_u2 = [np.where(flip[:, None], v, u) for u, v in zip(views_u, views_v)]
    views_v2 = [np.where(flip[:, None], u, v) for u, v in zip(views_u, views_v)]
    m_swap = fit_multiset_symmetrized_cca(views_u2, views_v2, n_pca=16, ridge=5e-2, max_modes=6)

    assert m_orig.n_views == 3
    for k in range(3):
        assert float(np.max(np.abs(m_orig.axes[k] - m_swap.axes[k]))) == 0.0
        assert float(np.max(np.abs(m_orig.means[k] - m_swap.means[k]))) == 0.0
    assert float(np.max(np.abs(m_orig.maxvar_eigenvalues - m_swap.maxvar_eigenvalues))) == 0.0
    assert float(np.max(np.abs(m_orig.pairwise_corrs - m_swap.pairwise_corrs))) == 0.0
    assert float(np.mean(m_orig.pairwise_corrs[0])) > 0.85


def test_spherical_levy_bivectors_collinear_annihilation_and_time_reversal() -> None:
    rng = np.random.default_rng(77)
    # 1. Exact 1D collinear path annihilation (< 1e-15)
    u = rng.normal(size=(1, 8))
    t = np.linspace(-2.0, 3.0, 12)[:, None]
    collinear_path = np.repeat(u, 12, axis=0) * (1.0 + 0.25 * t)
    biv_col_s = compute_spherical_levy_bivectors([collinear_path], normalize_unit_sphere=True)
    biv_col_r = compute_spherical_levy_bivectors([collinear_path], normalize_unit_sphere=False)
    assert biv_col_s.shape == (1, 28)
    assert float(np.max(np.abs(biv_col_s))) < 1e-15
    assert float(np.max(np.abs(biv_col_r))) < 1e-15

    # 2. Exact time-reversal antisymmetry (< 1e-15)
    paths = [rng.normal(size=(9, 8)) for _ in range(15)]
    rev_paths = [p[::-1].copy() for p in paths]
    b_fwd_s = compute_spherical_levy_bivectors(paths, normalize_unit_sphere=True)
    b_rev_s = compute_spherical_levy_bivectors(rev_paths, normalize_unit_sphere=True)
    b_fwd_r = compute_spherical_levy_bivectors(paths, normalize_unit_sphere=False)
    b_rev_r = compute_spherical_levy_bivectors(rev_paths, normalize_unit_sphere=False)
    assert float(np.max(np.abs(b_fwd_s + b_rev_s))) < 1e-15
    assert float(np.max(np.abs(b_fwd_r + b_rev_r))) < 1e-15
    assert float(np.linalg.norm(b_fwd_s)) > 0.2
    assert float(np.linalg.norm(b_fwd_r)) > 1.0


def test_16_of_16_archive_manifests_bit_for_bit_intact() -> None:
    r15 = verify_all_15_archives(full_hash=True)
    assert r15["all_intact"] is True, f"15/15 errors: {r15['errors']}"
    assert r15["manifests_verified"] == 15
    assert r15["total_files_verified"] >= 1040

    r16 = verify_all_16_archives(full_hash=True)
    assert r16["all_intact"] is True, f"16/16 errors: {r16['errors']}"
    assert r16["manifests_verified"] == 16
    assert r16["manifests_total"] == 16
    assert r16["total_files_verified"] >= 1056


def test_wave4_zero_torch_purity_and_observatory_routes() -> None:
    code = (
        "import sys; "
        "from fastapi.testclient import TestClient; "
        "import neural_mri.platonic_engine, neural_mri.wave3_archives, "
        "neural_mri.wave4_discovery.bivector_reasoning, "
        "neural_mri.wave4_discovery.cellgemma_ple_dark_atlas, "
        "neural_mri.wave4_discovery.periodic_table_expansion, "
        "neural_mri.wave4_discovery.figures_wave4, "
        "neural_mri.observatory_hub; "
        "app = neural_mri.observatory_hub.create_unified_hub_app(verify_full_sha256=False); "
        "s = TestClient(app).get('/api/hub/summary').json(); "
        "assert s['zero_torch_at_startup'] is True; "
        "assert s['zero_transformers_at_startup'] is True; "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "print('WAVE4_ZERO_TORCH_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "WAVE4_ZERO_TORCH_OK" in proc.stdout

    from neural_mri.observatory_hub import create_unified_hub_app

    t0 = time.perf_counter()
    app = create_unified_hub_app(verify_full_sha256=False)
    boot_s = time.perf_counter() - t0
    assert boot_s < 1.5, f"Observatory Hub boot exceeded 1.5 s: {boot_s:.3f} s"

    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "16/16 SHA-256 Archives Intact" in r_home.text
    m_w4 = re.search(r'id="wave4Grid"[^>]*>(.*?)</section>', r_home.text, re.S)
    assert m_w4 is not None
    assert len(re.findall(r'class="cockpit-card"', m_w4.group(1))) == 3

    hub_sum = client.get("/api/hub/summary").json()
    assert hub_sum["archives_16"]["manifests_verified"] == 16
    assert hub_sum["archives_16"]["all_intact"] is True

    for route in (
        "/bivector-reasoning",
        "/api/bivector-reasoning/summary",
        "/api/bivector-reasoning/figure",
        "/dark-proteome",
        "/api/dark-proteome/summary",
        "/api/dark-proteome/encyclopedia",
        "/api/dark-proteome/figure",
        "/periodic-table-v4",
        "/api/periodic-table/wave4",
        "/api/periodic-table/wave4/figure",
    ):
        resp = client.get(route)
        assert resp.status_code == 200, f"GET {route} failed with {resp.status_code}"

    assert client.get("/api/bivector-reasoning/summary").json()["available"] is True
    assert client.get("/api/dark-proteome/encyclopedia").json()["available"] is True
    assert client.get("/api/periodic-table/wave4").json()["available"] is True


def test_campaign_a_cmv_bivectors_and_cot_parkinsons_law() -> None:
    ca = read_json(WAVE4_OUT_DIR / "bivector_reasoning_summary.json")
    assert ca["zero_torch_verified"] is True
    a1 = ca["track_a1_cmv_bivectors"]
    s7 = a1["s7_spherical_conservation"]
    op0 = a1["op0_fixed_endpoint_conservation"]
    assert s7["mean_r_qg"] > 0.55
    assert s7["mean_r_z_score"] > 20.0
    assert s7["planes_passing_p_lt_001"] == 28
    assert op0["mean_r_qg"] > 0.60
    assert op0["mean_r_z_score"] > 20.0
    assert op0["planes_passing_p_lt_001"] == 28

    cards = read_json(WAVE4_OUT_DIR / "bivector_plane_cards.json")
    assert len(cards["top_4_plane_cards"]) == 4

    a2 = ca["track_a2_cot_bivectors"]
    ev = a2["evaluation"]
    assert a2["whitebox_law_8wt"]["n_weights"] <= 8
    assert ev["optima_combined_60pairs"]["consensus"]["win_rate"] >= 0.80
    assert ev["optima_combined_60pairs"]["q_to_g_zero_shot"]["win_rate"] >= 0.65
    assert ev["optima_combined_60pairs"]["g_to_q_zero_shot"]["win_rate"] >= 0.75
    park_wr = ev["parkinsons_verbose_vs_terse_60"]["consensus"]["win_rate"]
    assert 0.42 <= park_wr <= 0.58, f"CoT Parkinson's bias outside 50%+/-8%: {park_wr:.4f}"


def test_campaign_b_42layer_circuits_clifford_null_and_dark_proteome() -> None:
    cb = read_json(WAVE4_OUT_DIR / "cellgemma_ple_dark_atlas_summary.json")
    assert cb["zero_torch_verified"] is True
    b1 = cb["track_b1_42layer_circuits"]
    ple = b1["ple_crystallization"]
    mha = b1["mha_block_ising_transport"]
    tor = b1["clifford_torus_topk_null_audit"]

    assert ple["leace_max_cov_across_42"] < 1e-12
    assert ple["jump_ratio_l23_24_vs_l21_22"] > 20.0
    assert ple["peak_l0_zsig_realignment_layer"] == 35
    assert mha["peak_positive_layer"] == 22
    assert mha["peak_positive_p"] < 0.005
    assert mha["min_r_forecast_regime"] < -0.15

    # Top-K Origin-Void Trap audit
    assert tor["qwen3_telescope_4b"]["mean_cond_topk_null_void"] > 0.90
    assert tor["cellgemma_gene_blocks"]["mean_cond_topk_null_void"] > 0.90
    assert tor["qwen3_telescope_4b"]["n_surviving_cond_fdr05"] == 0
    assert tor["cellgemma_gene_blocks"]["n_surviving_cond_fdr05"] == 0

    # Track B2 Dark Proteome 3-way convergence
    b2 = cb["track_b2_dark_proteome"]
    assert b2["leace_audit"]["v1_static_max_cov"] < 1e-12
    assert b2["leace_audit"]["v2_deep_ple_max_cov"] < 1e-12
    assert b2["leace_audit"]["v3_live_pert_max_cov"] < 1e-12
    assert b2["dark_broad_convergence"]["three_way_unanimous"]["fold_enrichment"] > 3.0
    assert b2["dark_broad_convergence"]["three_way_unanimous"]["strata_perm5k_p"] < 0.005
    assert b2["dark_corf_only_convergence"]["three_way_unanimous"]["fold_enrichment"] > 2.0
    assert b2["dark_corf_only_convergence"]["three_way_unanimous"]["strata_perm5k_p"] < 0.01

    enc = read_json(WAVE4_OUT_DIR / "dark_proteome_encyclopedia.json")
    assert len(enc["entries"]) == b2["dark_broad_convergence"]["n_3way_unanimous"]
    assert enc["n_3way_unanimous_corf"] == b2["dark_corf_only_convergence"]["n_3way_unanimous"]

    enc_md = ROOT / "DARK_PROTEOME_ENCYCLOPEDIA.md"
    assert enc_md.is_file() and "file://" not in enc_md.read_text(encoding="utf-8")


def test_campaign_c_wild_v2_3species_elements_and_recency_hysteresis() -> None:
    audit = read_json(WAVE4_OUT_DIR / "wild_v2" / "wild_corpus_v2_audit.json")
    assert 480 <= audit["n_total"] <= 620
    assert audit["post_cutoff_fraction"] >= 0.40
    assert audit["all_https_urls_verified"] is True
    assert audit["n_unique_sha256"] == audit["n_total"]
    assert audit["n_unique_urls"] == audit["n_total"]

    cc = read_json(WAVE4_OUT_DIR / "periodic_table_expansion_summary.json")
    assert cc["zero_torch_verified"] is True
    assert cc["study5_3species_quotient_anchor"]["multiset_swap_invariance_max_err"] == 0.0
    assert cc["wild_v2_leace_and_12d_alignment"]["leace_max_cov_pre"]["qwen"] < 1e-10
    assert cc["wild_v2_leace_and_12d_alignment"]["leace_max_cov_pre"]["granite"] < 1e-10
    assert cc["wild_v2_leace_and_12d_alignment"]["leace_max_cov_pre"]["gemma4"] < 1e-10

    for block_key in ("elements_09_12_p_perp_5d", "elements_09_12_ambient_nonmeadows"):
        blk = cc[block_key]
        assert blk["multiset_swap_invariance_max_err"] == 0.0
        for el in blk["elements"]:
            assert el["post_subsource_r2_max"] < 1e-10

    rec = cc["overdamped_recency_overwrite_audit"]["domains"]
    assert rec["bio_ode"]["recency_overwrite_pct"] > 85.0
    assert rec["bio_ode"]["regime_classification"] == "OVERDAMPED_RECENCY_OVERWRITE"
    assert rec["grid_ode"]["genuine_path_hysteresis_pct"] > 50.0
    assert rec["service_sim"]["genuine_path_hysteresis_pct"] > 50.0


def test_wave4_svgs_xml_valid_and_offline_suite_budgets() -> None:
    fig_dir = WAVE4_OUT_DIR / "figures"
    for fname in (
        "fig7_bivector_reasoning.svg",
        "fig8_cellgemma_42layer_and_dark_genes.svg",
        "fig9_multiset_elements_09_12.svg",
    ):
        fp = fig_dir / fname
        assert fp.is_file(), f"Missing Wave 4 SVG: {fp}"
        raw = fp.read_bytes()
        assert len(raw) >= 10_000, f"{fname} too small: {len(raw)} bytes"
        root = ET.fromstring(raw)
        assert root.tag.endswith("svg")

    master = read_json(WAVE4_OUT_DIR / "wave4_master_summary.json")
    assert master["zero_torch_verified"] is True
    assert master["manifest_16_parity_verified"] is True
    assert master["elapsed_seconds"] < 25.0
    assert master["memory_report"]["peak_rss_gb"] <= 2.5
    assert master["free_disk_final_gib"] >= 14.0
    assert (shutil.disk_usage("/").free / float(1024**3)) >= 14.0
    assert master["archives_16_exit"]["all_intact"] is True
    assert master["archives_16_exit"]["manifests_verified"] == 16
