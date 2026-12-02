"""Comprehensive Zero-GPU Verification Suite for Wave 3 (Tracks 1-3 + Track A Wet-Lab Brief).

Runs strictly inside the repository's primary locked ``.venv`` with ZERO network
calls and ZERO PyTorch imports:
  1. 14/14 legacy & 15/15 unified SHA-256 Archive Manifests bit-for-bit intact (1,040 files).
  2. Zero-PyTorch import purity across all new modules & Observatory Hub
     (boot < 1.5 s, #cockpitGrid == 6, #extensionsGrid == 3, all Wave 3 routes 200).
  3. Track 1 H3.3 analytical isotropic random-matrix skew null (sqrt(11/24) = 0.6770).
  4. Track 2 empirical profile authenticity (Spearman rho == 1.0, >= 12,000 HGNC genes,
     zero synthetic overrides, cell_name == "" and cell_description == "" on all 84
     empirical_detexted prompts, disk >= 14.0 GiB, MPS <= 11.5 GB, RSS <= 17.5 GB).
  5. Track 3 simulator determinism (seed=42), >= 35% context sign-flips per domain,
     raw cone >= 0.94, LEACE cov_res < 1e-11 & idemp_err < 1e-11, Michaud Fig. 37
     margin r = w - c > nonsense w + c (p_strata < 0.05), and P5 (LEACE + M_ctx)
     statistically outperforming P1 (Static Ising) and P3 (Context-Free).
  6. Track A scRNA biotype calibration (Spearman rho == 1.0 across >19,400 genes),
     40-prompt de-texted MPS harvest, wet-lab triage invariants & 2-page brief hygiene.
  7. XML validity and >= 15 KB size for fig5 and fig6, plus 15/15 offline suite parity.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR, FIGURES_DIR, ROOT, read_json
from neural_mri.cellgemma.depmap_ablation import DEPMAP_DIR
from neural_mri.cellgemma.wave2_prompts import WAVE2_DIR
from neural_mri.cellgemma.wetlab_nomination import WETLAB_DIR
from neural_mri.closed_loop_sim import WAVE3_OUT_DIR
from neural_mri.closed_loop_sim.simulators import DOMAINS, generate_domain_dataset
from neural_mri.wave3_archives import verify_all_14_archives, verify_all_15_archives


def test_14_of_14_archive_manifests_bit_for_bit_intact() -> None:
    res = verify_all_14_archives(full_hash=True)
    assert res["all_intact"] is True, f"Archive errors: {res['errors']}"
    assert res["manifests_verified"] == 14
    assert res["manifests_total"] == 14
    assert res["total_files_verified"] >= 1027


def test_15_of_15_archive_manifests_bit_for_bit_intact() -> None:
    res = verify_all_15_archives(full_hash=True)
    assert res["all_intact"] is True, f"Archive errors: {res['errors']}"
    assert res["manifests_verified"] == 15
    assert res["manifests_total"] == 15
    assert res["total_files_verified"] >= 1040


def test_zero_torch_purity_and_observatory_hub_wave3_contract() -> None:
    code = (
        "import sys; "
        "import neural_mri.wave3_archives, neural_mri.cellgemma.depmap_ablation, "
        "neural_mri.cellgemma.wetlab_nomination, neural_mri.cellgemma.figures_wave3, "
        "neural_mri.closed_loop_sim.simulators, neural_mri.closed_loop_sim.tournament, "
        "neural_mri.closed_loop_sim.figures_wave3, neural_mri.observatory_hub; "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "print('WAVE3_ZERO_TORCH_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "WAVE3_ZERO_TORCH_OK" in proc.stdout

    from neural_mri.observatory_hub import create_unified_hub_app

    t0 = time.perf_counter()
    app = create_unified_hub_app(verify_full_sha256=False)
    boot_s = time.perf_counter() - t0
    assert boot_s < 1.5, f"Observatory Hub boot exceeded 1.5 s: {boot_s:.3f} s"

    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "15/15 SHA-256 Archives Intact" in r_home.text
    # Legacy #cockpitGrid strictly 6 cards!
    m = re.search(r'id="cockpitGrid"[^>]*>(.*?)</section>', r_home.text, re.S)
    assert m is not None
    assert len(re.findall(r'class="cockpit-card"', m.group(1))) == 6
    # Extensions grid has CellGemma + Wild Postmortems + Closed-Loop Sim
    m_ext = re.search(r'id="extensionsGrid"[^>]*>(.*?)</section>', r_home.text, re.S)
    assert m_ext is not None
    assert len(re.findall(r'class="cockpit-card"', m_ext.group(1))) == 3

    hub_sum = client.get("/api/hub/summary").json()
    assert hub_sum["archives"]["manifests_verified"] == 15
    assert hub_sum["archives"]["files_verified"] >= 1040
    assert hub_sum["archives"]["all_intact"] is True

    for route in (
        "/wild-postmortems",
        "/api/wild-postmortems/summary",
        "/api/wild-postmortems/figure",
        "/closed-loop-sim",
        "/api/closed-loop-sim/summary",
        "/api/closed-loop-sim/figure",
        "/cellgemma",
        "/api/cellgemma/summary",
        "/api/cellgemma/depmap-ablation",
        "/api/cellgemma/figures/fig5_empirical_detexted_ablation.svg",
    ):
        resp = client.get(route)
        assert resp.status_code == 200, f"GET {route} failed with {resp.status_code}"

    dm_resp = client.get("/api/cellgemma/depmap-ablation").json()
    assert dm_resp["available"] is True
    cl_resp = client.get("/api/closed-loop-sim/summary").json()
    assert cl_resp["available"] is True


def test_track1_h33_isotropic_random_matrix_null_benchmark() -> None:
    ck = read_json(WAVE2_DIR / "cross_kingdom_summary.json")
    mp = ck["test3_3_biological_counter_torque_and_curl"]["M_post_bio"]
    expected_iso = math.sqrt(11.0 / 24.0)
    assert abs(mp["isotropic_random_skew_norm_expectation"] - expected_iso) < 1e-4
    assert abs(mp["isotropic_random_sym_norm_expectation"] - math.sqrt(13.0 / 24.0)) < 1e-4
    assert abs(mp["skew_excess_over_isotropic_null"] - (mp["skew_norm_frac"] - mp["isotropic_random_skew_norm_expectation"])) < 1e-3
    assert mp["operator_nonnull_verified"] is False

    w2 = read_json(WAVE2_DIR / "cellgemma_wave2_summary.json")
    h33 = next(h for h in w2["hypothesis_scorecard"] if h["id"] == "H3.3")
    assert h33["verdict"] == "SPLIT_LOWRANK_CURL_EXACT_MPOST_ISOTROPIC_NULL"


def test_track2_empirical_authenticity_detexted_hygiene_and_budgets() -> None:
    emp = read_json(DEPMAP_DIR / "empirical_cell_profiles.json")
    assert emp["synthetic_overrides_applied"] is False
    assert emp["free_disk_end_gib"] >= 14.0
    assert len(emp["contexts"]) == 6
    for cname, ctx in emp["contexts"].items():
        assert ctx["synthetic_overrides_applied"] is False
        assert ctx["n_measured_canonical_hgnc_19881"] >= 12000, f"{cname} too few genes"
        assert abs(ctx["quantile_map_spearman_rho_all"] - 1.0) < 1e-9, f"{cname} Spearman != 1.0"
        assert abs(ctx["quantile_map_spearman_rho_positive"] - 1.0) < 1e-9
        assert len(ctx["source_genes"]) == 1000
        assert len(ctx["mean_global_genes"]) == 1000
        assert ctx["source_url"].startswith("https://")
        assert len(ctx["raw_download_sha256"]) == 64

    meta = read_json(DEPMAP_DIR / "depmap_harvest_meta.json")
    assert meta["n_prompts"] == 168
    det = [r for r in meta["records"] if r["regime"] == "empirical_detexted"]
    wtxt = [r for r in meta["records"] if r["regime"] == "empirical_with_text"]
    assert len(det) == 84 and len(wtxt) == 84
    for r in det:
        assert r["cell_name"] == ""
        assert r["cell_description"] == ""
        assert r["has_cell_text_in_prompt"] is False

    prov = read_json(DEPMAP_DIR / "depmap_harvest_provenance.json")
    assert prov["detexted_zero_cell_text_verified"] is True
    assert prov["free_disk_start_gib"] >= 14.0
    assert (shutil.disk_usage("/").free / float(1024**3)) >= 14.0
    assert prov["mps_alloc_gb"] <= 11.5
    assert prov["memory_report"]["peak_rss_gb"] <= 17.5
    assert prov["npz_mb"] < 20.0
    assert prov["archives_14_entry"] is True
    assert prov["archives_14_exit"] is True

    ab = read_json(DEPMAP_DIR / "depmap_ablation_summary.json")
    assert ab["zero_torch_verified"] is True
    assert len(ab["michaud_2026_coord_to_forecast_and_strata_null"]["empirical_detexted_move2_layers"]) == 6
    assert ab["michaud_2026_coord_to_forecast_and_strata_null"]["move3_strata_conditioned_centroid_null"]["n_perm"] == 5000


def test_track3_simulator_determinism_flips_leace_and_p5_dominance() -> None:
    # Bitwise determinism on seed=42
    d_a = generate_domain_dataset("bio_ode", seed=42)
    d_b = generate_domain_dataset("bio_ode", seed=42)
    assert np.array_equal(d_a["Delta_L_true"], d_b["Delta_L_true"])
    assert np.array_equal(d_a["Y_steps"], d_b["Y_steps"])

    t_sum = read_json(WAVE3_OUT_DIR / "closed_loop_tournament_summary.json")
    assert t_sum["zero_torch_verified"] is True
    assert t_sum["n_episodes_total"] == 240
    assert t_sum["n_test_total"] == 60

    for dom in DOMAINS:
        d = t_sum["per_domain"][dom]
        # >= 35% ground-truth context sign flips & >= 0.94 raw observation cone
        assert d["diagnostics"]["raw_crisis_cone_mean_cos"] >= 0.94
        assert d["diagnostics"]["pair_flip_vs_marginal_frac"] >= 0.35
        assert d["diagnostics"]["action_flip_frac"] >= 0.80
        # LEACE exactness < 1e-11
        la = d["leace_audit"]
        assert la["state_max_cov_residual"] < 1e-11
        assert la["state_idempotence_error"] < 1e-11
        assert la["probe_max_cov_residual"] < 1e-11
        assert la["probe_idempotence_error"] < 1e-11
        assert la["clean_crisis_cone_cos"] < 0.15
        # Isotropic skew benchmark exact & Helmholtz exact
        op = d["operator_and_isotropic_null_audit"]
        assert abs(op["isotropic_random_skew_norm_expectation"] - math.sqrt(11.0 / 24.0)) < 1e-4
        assert op["helmholtz_sym_err"] < 1e-12
        assert op["helmholtz_skew_err"] < 1e-12
        assert op["helmholtz_recon_err"] < 1e-12
        # Michaud Fig. 37 reserve margin r = w - c beats nonsense sum w + c & strata null
        ma = d["michaud_margin_vs_nonsense_sum_audit"]
        assert ma["margin_beats_nonsense_sum_on_outcome"] is True
        assert ma["outcome_decoded_margin_strata_perm2k_p"] < 0.05

    # P5 (LEACE + M_ctx) statistically outperforms P1 (Static Ising) and P3 (Context-Free)
    pol = t_sum["pooled_unseen_60_policies"]
    sig = t_sum["pooled_p5_paired_significance"]
    assert pol["P5_LEACE_Context_Bilinear"]["top1_stabilization_rate"] > pol["P1_Static_Precision_Ising"]["top1_stabilization_rate"]
    assert pol["P5_LEACE_Context_Bilinear"]["top1_stabilization_rate"] > pol["P3_Context_Free_Marginal"]["top1_stabilization_rate"]
    assert pol["P5_LEACE_Context_Bilinear"]["top1_stabilization_rate"] >= 0.85
    assert sig["P1_Static_Precision_Ising"]["wilcoxon_p"] < 0.01
    assert sig["P1_Static_Precision_Ising"]["mcnemar_p"] < 0.01
    assert sig["P3_Context_Free_Marginal"]["wilcoxon_p"] < 0.01
    assert sig["P3_Context_Free_Marginal"]["mcnemar_p"] < 0.01


def test_track_a_wetlab_scrna_calibration_and_nomination_brief() -> None:
    cal = read_json(WETLAB_DIR / "scrna_calibrated_profiles.json")
    assert cal["zero_torch_verified"] is True
    assert cal["synthetic_overrides_applied"] is False
    assert cal["all_other_protein_coding_spearman_eq_1"] is True
    assert cal["biotype_universe_counts"]["protein_coding_other"] > 19400
    assert cal["biotype_universe_counts"]["mitochondrial"] == 13
    assert set(cal["contexts"].keys()) == {"B-CPAP", "TPC-1", "Healthy_Lung_AT2", "Healthy_Thyrocyte"}
    for cname, ctx in cal["contexts"].items():
        assert ctx["synthetic_overrides_applied"] is False
        assert ctx["raw_top1000_exact_match_verified"] is True
        assert abs(ctx["other_protein_coding_spearman_rho_all"] - 1.0) < 1e-9, f"{cname} Spearman != 1.0"
        assert ctx["top25_mt_ribo_count_scrna_cal"] < ctx["top25_mt_ribo_count_raw_bulk"]

    meta = read_json(WETLAB_DIR / "wetlab_scrna_harvest_meta.json")
    assert meta["n_prompts"] == 40
    assert len(meta["records"]) == 40
    for r in meta["records"]:
        assert r["cell_name"] == ""
        assert r["cell_description"] == ""
        assert r["has_cell_text_in_prompt"] is False

    prov = read_json(WETLAB_DIR / "wetlab_scrna_harvest_provenance.json")
    assert prov["detexted_zero_cell_text_verified"] is True
    assert prov["mps_alloc_gb"] <= 11.5
    assert prov["memory_report"]["peak_rss_gb"] <= 17.5
    assert prov["free_disk_start_gib"] >= 14.0
    assert prov["free_disk_final_gib"] >= 14.0
    assert prov["npz_mb"] < 5.0

    nom = read_json(WETLAB_DIR / "wetlab_nomination_summary.json")
    assert nom["zero_torch_verified"] is True
    hl = nom["headlines"]
    assert hl["all_other_protein_coding_spearman_eq_1"] is True
    assert hl["detexted_40_zero_cell_text_verified"] is True
    assert hl["nvp_mono_at2_shielded"] is True
    assert hl["gs9973_at2_hazard_persists"] is True
    assert hl["nvp_a1331852_antagonistic_on_tpc1"] is False
    assert hl["raw_vs_scrna_gpnmb_dlo_r"] > 0.85
    # Unbiased scRNA calibration restores BCL2L1 into TPC-1 Source[:1000]
    tpc1_bcl = hl["marker_ranks_scrna_cal"]["TPC-1"]["BCL2L1"]
    assert tpc1_bcl["in_raw_top1000"] is False
    assert tpc1_bcl["in_scrna_top1000"] is True
    # NVP-BHG712 shields AT2 while flipping B-CPAP direct +GPNMB log-prob positive
    nvp = nom["regimens_scrna_cal_detexted"]["NVP-BHG712"]
    assert nvp["at2_gpnmb_dlo"] < 0.0
    assert nvp["per_context"]["B-CPAP"]["gpnmb_dlogp_plus"] > 0.0

    brief = ROOT / "WETLAB_NOMINATION_BRIEF_GPNMB_CART.md"
    assert brief.is_file()
    brief_text = brief.read_text(encoding="utf-8")
    assert len(brief_text) > 4000
    assert "file://" not in brief_text
    assert "washout" in brief_text.lower()
    assert "Go / No-Go" in brief_text or "Go/No-Go" in brief_text


def test_wave3_svgs_xml_valid_size_and_offline_suite_budgets() -> None:
    for p in (
        FIGURES_DIR / "fig5_empirical_detexted_ablation.svg",
        WAVE3_OUT_DIR / "figures" / "fig6_closed_loop_counter_torque.svg",
    ):
        assert p.is_file(), f"Missing Wave 3 SVG: {p}"
        raw = p.read_bytes()
        assert len(raw) >= 15_000, f"{p.name} too small: {len(raw)} bytes"
        root = ET.fromstring(raw)
        assert root.tag.endswith("svg")

    master = read_json(WAVE3_OUT_DIR / "wave3_master_summary.json")
    assert master["zero_torch_verified"] is True
    assert master["manifest_15_parity_verified"] is True
    assert master["elapsed_seconds"] < 25.0
    assert master["memory_report"]["peak_rss_gb"] <= 2.5
    assert master["archives_14_entry"]["all_intact"] is True
    assert master["archives_14_exit"]["all_intact"] is True
    assert master["archives_15_entry"]["all_intact"] is True
    assert master["archives_15_entry"]["manifests_verified"] == 15
    assert master["archives_15_entry"]["files_verified"] >= 1040
    assert master["archives_15_exit"]["all_intact"] is True
    assert master["archives_15_exit"]["manifests_verified"] == 15
    assert master["archives_15_exit"]["files_verified"] >= 1040
