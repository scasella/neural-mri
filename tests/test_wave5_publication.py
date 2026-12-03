"""Comprehensive Zero-GPU Verification Suite for Wave 5 (`v5.0` Publication Hardening & Two-Paper Suite).

Runs strictly inside the repository's primary locked ``.venv`` with ZERO network
calls and ZERO PyTorch/transformers imports:
  1. 17/17 unified SHA-256 Archive Manifests intact bit-for-bit (plus 9/9, 15/15, 16/16).
  2. Phase 1B: Signed 3-Regime ODE Order-Asymmetry Triad across 240 RK4 episodes / 3,600 pairs.
  3. Phase 2A: 75 verified problems (10 disjoint domains: 40/10/25) & zero-leakage answer stripper.
  4. Phase 2B: Wave 4 Steps 1-7 prefix-truncation proof + Wild Free-Form CoT bivector conservation
     (S^7 & fixed-endpoint OP0) and adversarial TF-IDF / Surface / Parkinson's specificity audit.
  5. Phase 3: 16-Pathway Split Dark-Proteome v2 (C*orf* 5.03x, TMEM106B V2 -> Lysosome_Autophagy)
     & pre-registered bench-ready wet-lab protocols (zero file:// URLs).
  6. Phase 4: Zero-PyTorch Observatory Hub (/wave5-synthesis, /api/wave5/{summary,figure}, 17/17 badge,
     < 1.5 s boot), XML-valid fig10 SVG, offline suite budgets (< 20 s, <= 2.5 GB RSS, >= 14.0 GiB disk),
     and all 3 compiled arXiv PDFs + isolated round-trip verification (preprint_verification.json).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from fastapi.testclient import TestClient

from neural_mri.wave3_archives import (
    verify_all_15_archives,
    verify_all_16_archives,
    verify_all_17_archives,
)
from neural_mri.wave5_publication import ROOT, WAVE5_OUT_DIR, read_json, read_jsonl
from neural_mri.wave5_publication.wild_cot_problems import (
    WILD_COT_PROBLEMS,
    strip_answer_and_segment_steps,
    verify_final_answer,
)


def test_17_of_17_archive_manifests_bit_for_bit_intact() -> None:
    r15 = verify_all_15_archives(full_hash=True)
    assert r15["all_intact"] is True
    assert r15["manifests_verified"] == 15

    r16 = verify_all_16_archives(full_hash=True)
    assert r16["all_intact"] is True
    assert r16["manifests_verified"] == 16

    r17 = verify_all_17_archives(full_hash=True)
    assert r17["all_intact"] is True, f"17/17 errors: {r17['errors']}"
    assert r17["manifests_verified"] == 17
    assert r17["manifests_total"] == 17
    assert r17["total_files_verified"] >= 1064


def test_phase1b_signed_ode_primacy_recency_triad() -> None:
    triad = read_json(WAVE5_OUT_DIR / "ode_primacy_recency_triad.json")
    assert triad["zero_torch_verified"] is True
    assert triad["n_episodes_total"] == 240
    assert triad["n_ordered_action_pairs_total"] == 3600

    doms = triad["domains"]
    bio = doms["bio_ode"]
    svc = doms["service_sim"]
    grd = doms["grid_ode"]

    for d in (bio, svc, grd):
        total = d["recency_overwrite_pct"] + d["cliff_primacy_pct"] + d["nonlinear_interaction_hysteresis_pct"]
        assert abs(total - 100.0) < 0.05

    assert bio["pearson_r_order_asym_vs_recency"] < -0.90
    assert bio["recency_overwrite_pct"] > 90.0
    assert bio["cliff_primacy_pct"] == 0.0
    assert bio["regime_classification"] == "OVERDAMPED_RECENCY_OVERWRITE"

    assert svc["pearson_r_order_asym_vs_recency"] < -0.50
    assert svc["nonlinear_interaction_hysteresis_pct"] > 50.0
    assert svc["regime_classification"] == "MIXED_QUEUE_HYSTERESIS"

    assert grd["pearson_r_order_asym_vs_recency"] > 0.40
    assert grd["recency_overwrite_pct"] == 0.0
    assert grd["cliff_primacy_pct"] > 20.0
    assert grd["nonlinear_interaction_hysteresis_pct"] > 65.0
    assert grd["total_non_recency_path_dependence_pct"] == 100.0
    assert grd["regime_classification"] == "IRREVERSIBLE_CLIFF_PRIMACY"


def test_phase2a_wild_cot_problems_and_zero_leakage_stripper() -> None:
    assert len(WILD_COT_PROBLEMS) == 75
    splits: dict[str, set[str]] = {"discovery_train": set(), "discovery_val": set(), "optima": set()}
    counts: dict[str, int] = {"discovery_train": 0, "discovery_val": 0, "optima": 0}
    for p in WILD_COT_PROBLEMS:
        splits[p["split"]].add(p["domain"])
        counts[p["split"]] += 1
    assert counts == {"discovery_train": 40, "discovery_val": 10, "optima": 25}
    assert len(splits["discovery_train"] | splits["discovery_val"] | splits["optima"]) == 10
    assert splits["discovery_train"].isdisjoint(splits["discovery_val"])
    assert splits["discovery_train"].isdisjoint(splits["optima"])
    assert splits["discovery_val"].isdisjoint(splits["optima"])

    ok, val, _ = verify_final_answer("Step one.\nStep two.\nAnswer: 42", 42)
    assert ok is True and val == 42.0
    ok_bad, val_bad, _ = verify_final_answer("Reasoning...\n\\boxed{17}", 42)
    assert ok_bad is False and val_bad == 17.0

    sample = (
        "First we compute the base rate across all nodes.\n"
        "Next we subtract the overlapping boundary cases carefully.\n"
        "Then we check that negative roots violate the domain constraint.\n"
        "Finally we sum the surviving valid integers.\n"
        "Answer: 42"
    )
    steps, stripped = strip_answer_and_segment_steps(sample, min_steps=4, max_steps=12)
    assert 4 <= len(steps) <= 12
    assert "Answer:" in stripped
    assert "Answer:" not in "\n".join(steps)

    # Audit persisted rollouts & float16 harvest footprint
    harv = read_json(WAVE5_OUT_DIR / "wild_cot_harvest_summary.json")
    assert harv["total_npz_mb"] <= 25.0
    assert harv["corpus_audit"]["n_main_pairs"] >= 45
    assert harv["corpus_audit"]["n_parkinsons_pairs"] >= 45

    rows = read_jsonl(WAVE5_OUT_DIR / "wild_cot_rollouts.jsonl")
    assert len(rows) == harv["corpus_audit"]["n_traces_total"]
    for r in rows:
        assert 4 <= int(r["n_steps"]) <= 12
        assert not re.search(r"(?im)^\s*(?:final\s+)?answer\s*[:=]", r["text"])


def test_phase2b_prefix_truncation_and_wild_cot_bivectors() -> None:
    res = read_json(WAVE5_OUT_DIR / "wild_cot_bivectors_summary.json")
    assert res["zero_torch_verified"] is True

    # Part 1: Wave 4 Steps 1-7 truncation proof
    p1 = res["part1_wave4_prefix_truncation_audit"]
    assert p1["wave4_tfidf_full_8steps"]["parkinsons_60"]["win_rate"] >= 0.90
    assert p1["steps_1_to_7_bivector_conservation"]["mean_r_qg_s7"] > 0.35
    assert p1["steps_1_to_7_bivector_conservation"]["scramble_z"] > 8.0
    law3 = p1["steps_1_to_7_pure_3wt_s7_law"]
    assert law3["n_weights"] == 3
    assert law3["optima_60"]["consensus"]["win_rate"] >= 0.80
    assert 0.42 <= law3["parkinsons_60"]["consensus"]["win_rate"] <= 0.58

    # Part 2: Wave 5 Authentic Template-Free Wild CoT
    p2 = res["part2_wild_freeform_cot"]
    lc = p2["leace_and_cca_audit"]
    assert lc["qwen_max_cov_residual"] < 1e-12
    assert lc["granite_max_cov_residual"] < 1e-12
    assert lc["cca_swap_invariance_error"] == 0.0

    opt_c = p2["optima_bivector_conservation"]
    assert opt_c["s7_conservation"]["mean_r_qg"] > 0.35
    assert opt_c["s7_conservation"]["scramble_z"] > 5.0
    assert opt_c["s7_conservation"]["scramble_p"] < 0.005
    assert opt_c["op0_fixed_endpoint_conservation"]["max_endpoint_error"] < 1e-12
    assert opt_c["op0_fixed_endpoint_conservation"]["mean_r_qg"] > 0.45
    assert opt_c["op0_fixed_endpoint_conservation"]["scramble_z"] > 5.0

    bl = p2["baselines_and_laws"]
    # Adversarial TF-IDF & Surface confounds fail Wild Parkinson's while Bivector-7 holds neutral!
    assert abs(bl["adversarial_tfidf_1_2gram"]["parkinsons"]["win_rate"] - 0.5) > 0.15
    assert abs(bl["surface_confound_baseline"]["splits"]["parkinsons"]["consensus"]["win_rate"] - 0.5) > 0.15
    assert abs(bl["bivector_loop_7wt"]["splits"]["parkinsons"]["consensus"]["win_rate"] - 0.5) <= 0.08


def test_phase3_16pathway_dark_proteome_v2_and_wetlab_protocols() -> None:
    d2 = read_json(WAVE5_OUT_DIR / "dark_proteome_v2_summary.json")
    assert d2["zero_torch_verified"] is True
    assert d2["n_pathways"] == 16
    assert d2["leace_audit"]["v1_static_max_cov"] < 1e-12
    assert d2["leace_audit"]["v2_deep_ple_max_cov"] < 1e-12
    assert d2["leace_audit"]["v3_live_pert_max_cov"] < 1e-12
    for pw in ("Lysosome_Autophagy", "Melanocyte_Pigmentation", "Spliceosome_RNA_Processing"):
        assert pw in d2["pathway_names"]

    hd = d2["headlines"]
    assert hd["dark_broad_3way_fold"] > 3.0
    assert hd["dark_broad_3way_p"] < 0.005
    assert hd["dark_corf_3way_fold"] > 4.0
    assert hd["dark_corf_3way_p"] < 0.005
    assert hd["parkinsons_perm_3way_rate"] < 0.025

    tmem = next(x for x in d2["v1_to_v2_spotlight_audit"] if x["gene"] == "TMEM106B")
    assert tmem["v2_v2_ple"] == "Lysosome_Autophagy"
    assert tmem["v2_unanimous"] is False

    enc2 = read_json(WAVE5_OUT_DIR / "dark_proteome_encyclopedia_v2.json")
    assert len(enc2["entries"]) == hd["dark_broad_3way_n"]
    assert enc2["n_3way_unanimous_corf"] == hd["dark_corf_3way_n"]

    for md_path in (
        ROOT / "DARK_PROTEOME_ENCYCLOPEDIA_V2.md",
        ROOT / "RESULTS_WAVE5_PUBLICATION_SUITE.md",
        WAVE5_OUT_DIR / "wetlab_assay_protocols.md",
    ):
        assert md_path.is_file()
        txt = md_path.read_text(encoding="utf-8")
        assert len(txt) > 3000
        assert "file://" not in txt


def test_phase4_zero_torch_observatory_fig10_and_three_arxiv_manuscripts() -> None:
    # 1. Subprocess zero-torch import purity check
    code = (
        "import sys; "
        "from fastapi.testclient import TestClient; "
        "import neural_mri.wave3_archives, "
        "neural_mri.wave5_publication.ode_triad_audit, "
        "neural_mri.wave5_publication.wild_cot_problems, "
        "neural_mri.wave5_publication.wild_cot_bivectors, "
        "neural_mri.wave5_publication.dark_proteome_v2, "
        "neural_mri.wave5_publication.figures_wave5, "
        "neural_mri.observatory_hub; "
        "app = neural_mri.observatory_hub.create_unified_hub_app(verify_full_sha256=False); "
        "s = TestClient(app).get('/api/hub/summary').json(); "
        "assert s['zero_torch_at_startup'] is True; "
        "assert s['zero_transformers_at_startup'] is True; "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "print('WAVE5_ZERO_TORCH_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "WAVE5_ZERO_TORCH_OK" in proc.stdout

    # 2. Observatory Hub startup < 1.5 s, 17/17 badge, /wave5-synthesis routes
    from neural_mri.observatory_hub import create_unified_hub_app

    t0 = time.perf_counter()
    app = create_unified_hub_app(verify_full_sha256=False)
    boot_s = time.perf_counter() - t0
    assert boot_s < 1.5, f"Observatory Hub boot exceeded 1.5 s: {boot_s:.3f} s"

    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "17/17 SHA-256 Archives Intact" in r_home.text
    assert 'id="wave5Grid"' in r_home.text

    hub_sum = client.get("/api/hub/summary").json()
    assert hub_sum["archives_17"]["manifests_verified"] == 17
    assert hub_sum["archives_17"]["all_intact"] is True

    for route in ("/wave5-synthesis", "/api/wave5/summary", "/api/wave5/figure"):
        resp = client.get(route)
        assert resp.status_code == 200, f"GET {route} failed with {resp.status_code}"
    assert client.get("/api/wave5/summary").json()["available"] is True

    # 3. XML-valid fig10 SVG + offline suite runtime/RSS/disk budgets
    fig10_svg = WAVE5_OUT_DIR / "figures" / "fig10_wild_cot_triad_and_dark_v2.svg"
    assert fig10_svg.is_file() and fig10_svg.stat().st_size > 4096
    assert ET.fromstring(fig10_svg.read_bytes()).tag.endswith("svg")

    master = read_json(WAVE5_OUT_DIR / "wave5_master_summary.json")
    assert master["zero_torch_verified"] is True
    assert master["manifest_17_parity_verified"] is True
    assert master["elapsed_seconds"] < 20.0
    assert master["memory_report"]["peak_rss_gb"] <= 2.5
    assert master["archives_17_exit"]["manifests_verified"] == 17
    assert master["archives_17_exit"]["all_intact"] is True
    assert shutil.disk_usage("/").free / (1024**3) >= 14.0

    # 4. All three compiled PDFs, arXiv tarballs, and 5-gate preprint verification JSON
    for pdf_rel, tar_rel in (
        ("paper/main.pdf", "paper/arxiv_submission.tar.gz"),
        ("paper/venue_ml_geometry/ml_geometry_main.pdf", "paper/venue_ml_geometry/arxiv_ml_geometry.tar.gz"),
        ("paper/venue_compbio_cellgemma/cellgemma_mri_main.pdf", "paper/venue_compbio_cellgemma/arxiv_cellgemma_mri.tar.gz"),
    ):
        pdf_p = ROOT / pdf_rel
        tar_p = ROOT / tar_rel
        assert pdf_p.is_file() and pdf_p.read_bytes().startswith(b"%PDF-")
        assert tar_p.is_file() and tar_p.stat().st_size > 50_000

    ver = json.loads((ROOT / "paper" / "preprint_verification.json").read_text(encoding="utf-8"))
    assert ver["all_passed"] is True
    assert ver["gate1_archives_17_pre"]["manifests_verified"] == 17
    assert ver["gate1_archives_17_post"]["manifests_verified"] == 17
    assert ver["gate4_pdf_typography"]["per_manuscript"]["venue_ml_geometry"]["pages"] in range(13, 18)
    assert ver["gate4_pdf_typography"]["per_manuscript"]["venue_compbio_cellgemma"]["pages"] in range(13, 18)
