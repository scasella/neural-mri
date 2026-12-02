"""Regression, anti-leakage, and mathematical-invariance tests for system_atlas_discovery_probe."""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.system_atlas import load_config, read_json
from neural_mri.system_atlas.discovery_probe import (
    PROBE_OUT_DIR,
    V1_1_ARCHIVE_MANIFEST,
    run_system_atlas_discovery_probe,
    verify_all_11_archives,
)


def test_discovery_probe_zero_torch_import_hygiene(tmp_path: Path):
    """Verify discovery_probe module and CLI never import torch, transformers, peft, or accelerate."""
    code = (
        "import sys; "
        "import neural_mri.system_atlas.discovery_probe as m; "
        "forbidden = ('torch', 'transformers', 'peft', 'accelerate'); "
        "leaked = [x for x in forbidden if x in sys.modules]; "
        "assert not leaked, f'Forbidden GPU/LLM modules leaked: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Zero-torch import check failed: {proc.stderr}"

    # Verify standalone CLI runs cleanly end-to-end with startup & exit zero-torch assertions
    cli_out = tmp_path / "cli_run"
    cli_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_system_atlas_discovery_probe.py"),
            "--out-dir",
            str(cli_out),
            "--seed",
            "42",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert cli_proc.returncode == 0, f"CLI zero-torch run failed: {cli_proc.stderr}\n{cli_proc.stdout}"
    cli_summary = read_json(cli_out / "discovery_probe_summary.json")
    assert cli_summary["zero_torch_loaded"] is True
    assert cli_summary["elapsed_seconds"] < 30.0
    assert cli_summary["memory"]["peak_rss_gb"] <= 2.5
    assert cli_summary["archives_11"]["all_intact"] is True


def test_discovery_probe_all_11_sha256_archives_intact():
    """Verify all 11/11 SHA-256 manifests (10 historical/v1 + 11th v1.1 snapshot) pass bit-for-bit."""
    assert V1_1_ARCHIVE_MANIFEST.is_file(), f"Missing 11th manifest: {V1_1_ARCHIVE_MANIFEST}"
    arch = verify_all_11_archives(V1_1_ARCHIVE_MANIFEST)
    assert arch["manifests_verified"] == 11
    assert arch["all_intact"] is True
    assert arch["system_atlas_v1_1_files"] >= 6
    assert arch["total_files_verified"] >= 988


def test_discovery_probe_locked_artifacts_budgets_and_invariants():
    """Verify locked probe artifacts meet <30s / <=2.5GB RSS budgets, P_perp orthogonality, T_ij stochasticity, and PA neutrality."""
    req_files = (
        "archive_system_atlas_v1_1.sha256",
        "discovery_probe_summary.json",
        "eigenpairs_quantum_numbers.json",
        "isotopes_audit.json",
        "transmutation_matrix.json",
        "memory_discovery_probe.json",
        "fig_discovery_probe.svg",
    )
    for fname in req_files:
        fp = PROBE_OUT_DIR / fname
        assert fp.is_file(), f"Missing required discovery probe artifact: {fp}"

    summary = read_json(PROBE_OUT_DIR / "discovery_probe_summary.json")
    mem = read_json(PROBE_OUT_DIR / "memory_discovery_probe.json")
    pa = read_json(PROBE_OUT_DIR / "eigenpairs_quantum_numbers.json")
    pb = read_json(PROBE_OUT_DIR / "isotopes_audit.json")
    pc = read_json(PROBE_OUT_DIR / "transmutation_matrix.json")

    # 1. Runtime, RSS, zero-torch, and archive budgets
    assert summary["zero_torch_loaded"] is True
    assert summary["elapsed_seconds"] < 30.0
    assert summary["within_30s_budget"] is True
    assert mem["peak_rss_gb"] <= 2.5
    assert mem["within_budget"] is True
    assert summary["within_2p5gb_rss_budget"] is True
    assert summary["archives_11"]["manifests_verified"] == 11
    assert summary["archives_11"]["all_intact"] is True

    # 2. Exact orthogonality & idempotence of P_{A1..A8}^perp (< 1e-12)
    inv = pa["a3_mendeleev_residual_subspace"]["basis_invariants"]
    assert inv["qwen_centroid_rank"] <= 7
    assert inv["granite_centroid_rank"] <= 7
    assert inv["qwen_perp_dim"] >= 5
    assert inv["granite_perp_dim"] >= 5
    assert inv["qwen_max_orth_err"] < 1e-12
    assert inv["qwen_max_idempotence_err"] < 1e-12
    assert inv["qwen_max_centroid_null_err"] < 1e-12
    assert inv["granite_max_orth_err"] < 1e-12
    assert inv["granite_max_idempotence_err"] < 1e-12
    assert inv["granite_max_centroid_null_err"] < 1e-12

    # 3. Probe A codebook & contrast cards completeness
    assert len(pa["a2_quantum_codebook"]["rows"]) == 8
    assert len(pa["a2_quantum_codebook"]["contrast_cards"]) == 6

    # 4. Probe B sweep & 8-archetype isotope audit completeness
    assert [r["K_clus"] for r in pb["b1_global_overclustering_sweep"]] == [8, 9, 10, 12, 14, 16]
    assert len(pb["b2_within_archetype_isotopes"]["per_archetype"]) == 8

    # 5. Row-stochastic normalization of all 8x8 T_ij matrices (non-negative & unit row sums)
    mats = pc["c1_transmutation_matrix"]["matrices"]
    for group_name, slot_dict in mats.items():
        for slot_name, mat_list in slot_dict.items():
            M = np.asarray(mat_list, dtype=np.float64)
            assert M.shape == (8, 8), f"{group_name}.{slot_name} shape mismatch: {M.shape}"
            assert float(np.min(M)) >= 0.0, f"Negative probability in {group_name}.{slot_name}"
            assert float(np.max(M)) <= 1.0, f"Probability > 1 in {group_name}.{slot_name}"
            row_sums = M.sum(axis=1)
            # Serialized to 4 decimal places -> max row rounding drift <= 8 * 5e-5 = 4e-4
            assert float(np.max(np.abs(row_sums - 1.0))) <= 5e-4, (
                f"Row sums not stochastic in {group_name}.{slot_name}: {row_sums}"
            )

    # 6. Exact symmetry / skew-symmetry of velocity decomposition L = S_grad + J_curl
    op = pc["c2_trajectory_curl"]["operator_decomposition"]
    assert op["qwen_sym_err"] < 1e-12
    assert op["qwen_skew_err"] < 1e-12
    assert op["granite_sym_err"] < 1e-12
    assert op["granite_skew_err"] < 1e-12

    # 7. Parkinson's A placebo radial & cosine neutrality (polished vs plain non-significant)
    pm = pc["c1_transmutation_matrix"]["per_model_radial_and_neutrality"]
    for mkey in ("qwen", "granite", "consensus"):
        wt = pm[mkey]["paired_wilcoxon_tests"]
        assert wt["pa64_polished_vs_plain_rho_p"] > 0.05, (
            f"Parkinson's A radial bias detected in {mkey}: p={wt['pa64_polished_vs_plain_rho_p']}"
        )
        assert wt["pa64_polished_vs_plain_cos_p"] > 0.05, (
            f"Parkinson's A cosine bias detected in {mkey}: p={wt['pa64_polished_vs_plain_cos_p']}"
        )
        assert wt["pa64_soft_T_mean_abs_diff"] < 0.15

    # 8. Valid well-formed SVG figure and empirical markdown report
    svg_text = (PROBE_OUT_DIR / "fig_discovery_probe.svg").read_text(encoding="utf-8")
    root_el = ET.fromstring(svg_text)
    assert root_el.tag.endswith("svg")

    report_path = ROOT / "RESULTS_DISCOVERY_PROBE.md"
    assert report_path.is_file(), "Missing RESULTS_DISCOVERY_PROBE.md"
    report_txt = report_path.read_text(encoding="utf-8")
    assert "artifacts/system_atlas_discovery_probe/fig_discovery_probe.svg" in report_txt
    assert "Campaign #4" in report_txt and "Campaign #1" in report_txt and "Campaign #5" in report_txt


def test_discovery_probe_bitwise_deterministic_repeatability(tmp_path: Path):
    """Verify two independent runs with seed=42 produce bitwise-identical JSONs, SVG, and exact algebraic invariants."""
    torch_before = "torch" in sys.modules
    cfg = load_config(ROOT / "configs" / "system_atlas_primary.yaml")
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    # Use 200 perms here for fast CI execution while exercising every single codepath end-to-end
    res_a = run_system_atlas_discovery_probe(
        cfg, out_dir=out_a, seed=42, n_perm_a=200, n_perm_b=200, n_perm_c_mantel=200, n_perm_c_curl=200
    )
    res_b = run_system_atlas_discovery_probe(
        cfg, out_dir=out_b, seed=42, n_perm_a=200, n_perm_b=200, n_perm_c_mantel=200, n_perm_c_curl=200
    )

    if not torch_before:
        assert "torch" not in sys.modules
    assert res_a["headline_metrics"] == res_b["headline_metrics"]
    assert res_a["campaign_decision"] == res_b["campaign_decision"]

    # Bitwise equality across all deterministic analytical outputs & rendered SVG
    for fname in (
        "archive_system_atlas_v1_1.sha256",
        "eigenpairs_quantum_numbers.json",
        "isotopes_audit.json",
        "transmutation_matrix.json",
        "fig_discovery_probe.svg",
    ):
        bytes_a = (out_a / fname).read_bytes()
        bytes_b = (out_b / fname).read_bytes()
        assert bytes_a == bytes_b, f"Non-deterministic output detected in {fname}!"
