"""Regression suite for the Preprint Readiness Remediation Pass (P0-1 through P0-10 & P1).

Tests every adversarial counterexample and scientific/software invariant:
  1. Protocol 1 zero-viability falsy-or regression & missing-control completeness gates.
  2. Protocols 2A & 2B mandatory positive-control, off-pathway-control & sign-concordance gates.
  3. 100% (7/7) canonical compatibility with ``build_synthetic_gate_fixtures(seed=42)``.
  4. IEEE-754 ``-0.0`` -> ``+0.0`` bitwise swap canonicalization in ``platonic_engine``.
  5. Verified bibliographic records across all `.bib` files (zero wrong authors/titles/pages).
  6. Source-scrubbed ``anonymous_conference_bundle.tar.gz`` (0 leaks + ``\\pdfoutput=1`` + round-trip).
  7. Pure vector ``fig8_cellgemma_42layer_and_dark_genes.pdf`` & Manifest #18 bit-exact
     ``biorxiv_supplement/`` CSVs + ``SUPPLEMENTARY_DATA_DICTIONARY.md``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.platonic_engine import (
    PlatonicTransferEngine,
    _canonicalize_multiset_pair_diffs,
    _canonicalize_pair_diffs,
)
from neural_mri.wave6_bio_validation.bench_execution_kit import build_synthetic_gate_fixtures


def _call_gate_zero_torch(
    fn_name: str,
    rows: list[dict[str, object]],
    **kwargs: object,
) -> dict[str, object]:
    """Run a gate_engine analyzer inside a clean zero-PyTorch subprocess."""
    env = dict(os.environ)
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    driver = (
        "import json, sys; "
        "import neural_mri.wave6_bio_validation.gate_engine as ge; "
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules; "
        "req = json.loads(sys.stdin.read()); "
        "fn = getattr(ge, req['fn']); "
        "out = fn(req['rows'], **req['kwargs']); "
        "print(json.dumps(out))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", driver],
        input=json.dumps({"fn": fn_name, "rows": rows, "kwargs": kwargs}),
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{fn_name} failed in clean subprocess: {proc.stderr}"
    return json.loads(proc.stdout)


def test_p0_8_protocol1_zero_viability_counterexample() -> None:
    """Adversarial P0-8 counterexample: viability_pct=0.0 with missing controls must NEVER pass."""
    rows = [
        {
            "arm": "DMSO",
            "cell_system": "AT2",
            "timepoint_h": 48,
            "replicate": i,
            "gpnmb_mfi": 1000.0 + i * 5.0,
            "viability_pct": 100.0,
            "sftpc_log2fc": 0.0,
            "lamp3_log2fc": 0.0,
            "tumor_cytolysis_pct": "",
        }
        for i in range(1, 5)
    ] + [
        {
            "arm": "NVP-BHG712_1.0uM",
            "cell_system": "AT2",
            "timepoint_h": 48,
            "replicate": i,
            "gpnmb_mfi": 400.0 + i * 3.0,
            "viability_pct": 0.0,
            "sftpc_log2fc": "",
            "lamp3_log2fc": "",
            "tumor_cytolysis_pct": "",
        }
        for i in range(1, 5)
    ]
    res = _call_gate_zero_torch("analyze_protocol1_readouts", rows)
    assert res["verdict"] == "FALSIFIED_SHIELD_REJECTED"
    assert res["verdict"] != "PASS_PULMONARY_SHIELD_CONFIRMED"
    assert res["arm_results"][0]["mean_viability_pct"] == 0.0
    assert res["arm_results"][0]["gates"]["at2_viability_ge85"] is False


def test_p0_8_protocol1_incomplete_controls_and_combo_gates() -> None:
    """Healthy viability + 50% MFI drop must still return INCOMPLETE_ASSAY_INPUTS if controls/combo missing."""
    # Case A: monotherapy only + missing GS-9973 comparator
    mono_only = [
        {
            "arm": "DMSO",
            "cell_system": "AT2",
            "timepoint_h": 48,
            "replicate": i,
            "gpnmb_mfi": 1000.0 + i * 4.0,
            "viability_pct": 100.0,
            "sftpc_log2fc": 0.0,
            "lamp3_log2fc": 0.0,
            "tumor_cytolysis_pct": "",
        }
        for i in range(1, 5)
    ] + [
        {
            "arm": "NVP-BHG712_1.0uM",
            "cell_system": "AT2",
            "timepoint_h": 48,
            "replicate": i,
            "gpnmb_mfi": 500.0 + i * 4.0,
            "viability_pct": 95.0,
            "sftpc_log2fc": -0.05,
            "lamp3_log2fc": 0.04,
            "tumor_cytolysis_pct": "",
        }
        for i in range(1, 5)
    ]
    res_a = _call_gate_zero_torch("analyze_protocol1_readouts", mono_only)
    assert res_a["verdict"] == "INCOMPLETE_ASSAY_INPUTS"
    assert "missing_gs9973_comparator" in res_a["incomplete_reasons"]
    assert "missing_combination_arm" in res_a["incomplete_reasons"]

    # Case B: full canonical synthetic_pass minus GS-9973 rows
    fixtures = build_synthetic_gate_fixtures(seed=42)
    no_gs = [r for r in fixtures["synthetic_pass"]["protocol1_rows"] if "GS-9973" not in str(r["arm"])]
    res_b = _call_gate_zero_torch("analyze_protocol1_readouts", no_gs)
    assert res_b["verdict"] == "INCOMPLETE_ASSAY_INPUTS"
    assert "missing_gs9973_comparator" in res_b["incomplete_reasons"]

    # Case C: full canonical synthetic_pass minus tumor co-culture cytolysis rows
    no_cyto = [
        r for r in fixtures["synthetic_pass"]["protocol1_rows"]
        if str(r.get("cell_system", "")).upper() == "AT2"
    ]
    res_c = _call_gate_zero_torch("analyze_protocol1_readouts", no_cyto)
    assert res_c["verdict"] == "INCOMPLETE_ASSAY_INPUTS"
    assert "missing_combo_tumor_cytolysis" in res_c["incomplete_reasons"]

    # Case D (Round-2 adversarial): tumor DMSO present while partner sensitizer monotherapy is missing
    no_partner_with_tumor_dmso = [
        r for r in fixtures["synthetic_pass"]["protocol1_rows"]
        if str(r.get("arm", "")) != "Navitoclax_0.5uM"
    ] + [
        {
            "arm": "DMSO",
            "cell_system": "B-CPAP",
            "timepoint_h": 48,
            "replicate": rep,
            "gpnmb_mfi": "",
            "viability_pct": "",
            "sftpc_log2fc": "",
            "lamp3_log2fc": "",
            "tumor_cytolysis_pct": 12.0 + rep,
        }
        for rep in range(1, 5)
    ]
    res_d = _call_gate_zero_torch("analyze_protocol1_readouts", no_partner_with_tumor_dmso)
    assert res_d["verdict"] == "INCOMPLETE_ASSAY_INPUTS"
    assert res_d["verdict"] != "PASS_PULMONARY_SHIELD_CONFIRMED"
    assert "missing_combo_tumor_cytolysis" in res_d["incomplete_reasons"]

    # Case E (Round-3 adversarial): complete B-CPAP data + monotherapy-only TPC-1 must require TPC-1 combo
    bcpap_plus_tpc1_mono_only = list(fixtures["synthetic_pass"]["protocol1_rows"]) + [
        {
            "arm": "Navitoclax_0.5uM",
            "cell_system": "TPC-1",
            "timepoint_h": 48,
            "replicate": rep,
            "gpnmb_mfi": "",
            "viability_pct": "",
            "sftpc_log2fc": "",
            "lamp3_log2fc": "",
            "tumor_cytolysis_pct": 68.0 + rep,
        }
        for rep in range(1, 5)
    ]
    res_e = _call_gate_zero_torch("analyze_protocol1_readouts", bcpap_plus_tpc1_mono_only)
    assert res_e["verdict"] == "INCOMPLETE_ASSAY_INPUTS"
    assert res_e["verdict"] != "PASS_PULMONARY_SHIELD_CONFIRMED"
    assert "missing_combo_tumor_cytolysis" in res_e["incomplete_reasons"]


def test_p0_8_protocol2a_and_2b_controls_and_sign_concordance() -> None:
    """Missing positive/off-pathway controls and opposite-sign Protocol 2B guides must never confirm."""
    fixtures = build_synthetic_gate_fixtures(seed=42)

    # Protocol 2A without positive_ctrl
    p2a_no_pos = [r for r in fixtures["synthetic_pass"]["protocol2a_rows"] if r["role"] != "positive_ctrl"]
    res_2a_pos = _call_gate_zero_torch("analyze_protocol2a_readouts", p2a_no_pos, seed=42)
    assert res_2a_pos["assay_verdict"] == "QC_FAIL_POSITIVE_CONTROL"
    assert res_2a_pos["positive_controls_passed"] is False

    # Protocol 2A without off_pathway_ctrl
    p2a_no_off = [r for r in fixtures["synthetic_pass"]["protocol2a_rows"] if r["role"] != "off_pathway_ctrl"]
    res_2a_off = _call_gate_zero_torch("analyze_protocol2a_readouts", p2a_no_off, seed=42)
    assert res_2a_off["assay_verdict"] == "QC_FAIL_OFF_PATHWAY_SPECIFICITY"
    assert res_2a_off["off_pathway_control_within_10pct"] is False

    # Protocol 2B without positive_ctrl
    p2b_no_pos = [r for r in fixtures["synthetic_pass"]["protocol2b_rows"] if r["role"] != "positive_ctrl"]
    res_2b_pos = _call_gate_zero_torch("analyze_protocol2b_readouts", p2b_no_pos, seed=42)
    assert res_2b_pos["assay_verdict"] == "QC_FAIL_POSITIVE_CONTROL"
    assert res_2b_pos["positive_controls_passed"] is False

    # Protocol 2B with opposite-sign guides (+38% and -38% shift vs NT)
    rng = np.random.default_rng(123)
    disc_rows: list[dict[str, object]] = []
    specs = [
        ("NT_Control_KD", "NT_Control_KD_1", "negative_ctrl", 0.0, 0.0),
        ("NT_Control_KD", "NT_Control_KD_2", "negative_ctrl", 0.0, 0.0),
        ("ATP6V1A", "ATP6V1A_sg1", "positive_ctrl", 85.0, -0.40),
        ("ATP6V1A", "ATP6V1A_sg2", "positive_ctrl", 83.0, -0.38),
        ("TMEM106B", "TMEM106B_sg1", "dark_nomination", 84.0, +0.38),
        ("TMEM106B", "TMEM106B_sg2", "dark_nomination", 82.0, -0.38),
    ]
    for cond in ("Basal", "Bafilomycin_A1_50nM", "Torin1_250nM"):
        for g, sg, role, kd, sh in specs:
            for rep in range(1, 5):
                disc_rows.append(
                    {
                        "gene": g,
                        "sgrna_id": sg,
                        "role": role,
                        "condition": cond,
                        "replicate": rep,
                        "kd_efficiency_pct": kd,
                        "lysotracker_mfi": round(1000.0 * (1.0 + sh) + float(rng.normal(0, 12.0)), 2),
                        "lc3_flux_ratio": round(2.0 * (1.0 + sh) + float(rng.normal(0, 0.03)), 4),
                    }
                )
    res_disc = _call_gate_zero_torch("analyze_protocol2b_readouts", disc_rows, seed=42)
    tmem_rec = next(v for v in res_disc["gene_verdicts"] if v["gene"] == "TMEM106B")
    assert tmem_rec["verdict"] == "PARTIAL_OR_SINGLE_GUIDE_DISCORDANT"
    assert tmem_rec["verdict"] != "CONFIRMED_LYSOSOME_AUTOPHAGY_HIT"
    assert tmem_rec["directional_concordant"] is False

    # Round-2 Check 1: Protocol 2A off-pathway control failing knockdown QC must block confirmation
    p2a_bad_off_kd = [
        (dict(r, kd_efficiency_pct=35.0) if r["role"] == "off_pathway_ctrl" else dict(r))
        for r in fixtures["synthetic_pass"]["protocol2a_rows"]
    ]
    res_2a_bad_off = _call_gate_zero_torch("analyze_protocol2a_readouts", p2a_bad_off_kd, seed=42)
    assert res_2a_bad_off["assay_verdict"] == "QC_FAIL_OFF_PATHWAY_SPECIFICITY"
    assert res_2a_bad_off["assay_verdict"] != "PASS_ALL_NOMINATIONS_CONFIRMED"
    assert res_2a_bad_off["off_pathway_control_within_10pct"] is False

    # Round-2 Check 2: Protocol 2A & 2B with nomination outcome measurements removed must NEVER falsify
    p2a_unmeasured_nom = [
        (
            dict(r, basal_ocr="", atp_linked_ocr="", gal_glu_fitness_ratio="", tmre_mfi="")
            if r["role"] == "dark_nomination"
            else dict(r)
        )
        for r in fixtures["synthetic_pass"]["protocol2a_rows"]
    ]
    res_2a_unmeas = _call_gate_zero_torch("analyze_protocol2a_readouts", p2a_unmeasured_nom, seed=42)
    assert res_2a_unmeas["assay_verdict"] == "INCONCLUSIVE_OR_QC_FAIL"
    assert res_2a_unmeas["assay_verdict"] != "FALSIFIED_MANIFOLD_FALSE_POSITIVE"
    assert res_2a_unmeas["n_falsified_false_positives"] == 0
    assert all(
        v["verdict"] == "QC_FAIL_MISSING_OUTCOME_MEASUREMENTS"
        for v in res_2a_unmeas["gene_verdicts"]
        if v["role"] == "dark_nomination"
    )

    p2b_unmeasured_nom = [
        (
            dict(r, lysotracker_mfi="", lc3_flux_ratio="")
            if r["role"] == "dark_nomination"
            else dict(r)
        )
        for r in fixtures["synthetic_pass"]["protocol2b_rows"]
    ]
    res_2b_unmeas = _call_gate_zero_torch("analyze_protocol2b_readouts", p2b_unmeasured_nom, seed=42)
    assert res_2b_unmeas["assay_verdict"] == "INCONCLUSIVE_OR_QC_FAIL"
    assert res_2b_unmeas["assay_verdict"] != "FALSIFIED_MANIFOLD_FALSE_POSITIVE"
    assert res_2b_unmeas["n_falsified_false_positives"] == 0
    assert all(
        v["verdict"] == "QC_FAIL_MISSING_OUTCOME_MEASUREMENTS"
        for v in res_2b_unmeas["gene_verdicts"]
        if v["role"] == "dark_nomination"
    )

    # Round-3 Check: Protocol 2B null fixture with Bafilomycin/Torin flux conditions removed must NOT falsify
    p2b_basal_only_null = [
        dict(r, lc3_flux_ratio="")
        for r in fixtures["synthetic_null_falsified"]["protocol2b_rows"]
        if str(r.get("condition", "")).strip() == "Basal"
    ]
    res_2b_no_flux = _call_gate_zero_torch("analyze_protocol2b_readouts", p2b_basal_only_null, seed=42)
    assert res_2b_no_flux["assay_verdict"] != "FALSIFIED_MANIFOLD_FALSE_POSITIVE"
    assert res_2b_no_flux["n_falsified_false_positives"] == 0
    assert all(
        v["verdict"] == "QC_FAIL_MISSING_OUTCOME_MEASUREMENTS"
        for v in res_2b_no_flux["gene_verdicts"]
        if v["role"] == "dark_nomination"
    )


def test_p0_8_canonical_seven_fixtures_preserved() -> None:
    """All 7/7 canonical synthetic gate fixtures must preserve exact expected verdicts."""
    fixtures = build_synthetic_gate_fixtures(seed=42)
    assert _call_gate_zero_torch("analyze_protocol1_readouts", fixtures["synthetic_pass"]["protocol1_rows"])["verdict"] == "PASS_PULMONARY_SHIELD_CONFIRMED"
    assert _call_gate_zero_torch("analyze_protocol2a_readouts", fixtures["synthetic_pass"]["protocol2a_rows"], seed=42)["assay_verdict"] == "PASS_ALL_NOMINATIONS_CONFIRMED"
    assert _call_gate_zero_torch("analyze_protocol2b_readouts", fixtures["synthetic_pass"]["protocol2b_rows"], seed=42)["assay_verdict"] == "PASS_ALL_NOMINATIONS_CONFIRMED"
    assert _call_gate_zero_torch("analyze_protocol1_readouts", fixtures["synthetic_null_falsified"]["protocol1_rows"])["verdict"] == "FALSIFIED_SHIELD_REJECTED"
    assert _call_gate_zero_torch("analyze_protocol2a_readouts", fixtures["synthetic_null_falsified"]["protocol2a_rows"], seed=42)["assay_verdict"] == "FALSIFIED_MANIFOLD_FALSE_POSITIVE"
    assert _call_gate_zero_torch("analyze_protocol2b_readouts", fixtures["synthetic_null_falsified"]["protocol2b_rows"], seed=42)["assay_verdict"] == "FALSIFIED_MANIFOLD_FALSE_POSITIVE"
    assert _call_gate_zero_torch("analyze_protocol1_readouts", fixtures["synthetic_gs9973_hazard_inversion"]["protocol1_rows"])["verdict"] == "FALSIFIED_GS9973_HAZARD_INVERSION"


def test_p0_2_ieee754_signed_zero_swap_canonicalization() -> None:
    """Equal coordinates under (u, v) <-> (v, u) swap must produce identical +0.0 raw bytes."""
    u = np.array([[2.0, 1.0]], dtype=np.float64)
    v = np.array([[1.0, 1.0]], dtype=np.float64)
    a1, b1 = _canonicalize_pair_diffs(u, v, u, v)
    a2, b2 = _canonicalize_pair_diffs(v, u, v, u)
    assert a1.tobytes() == a2.tobytes()
    assert b1.tobytes() == b2.tobytes()
    assert not np.signbit(a1[0, 1]) and not np.signbit(a2[0, 1])

    m1 = _canonicalize_multiset_pair_diffs([u, u], [v, v])
    m2 = _canonicalize_multiset_pair_diffs([v, v], [u, u])
    for arr1, arr2 in zip(m1, m2):
        assert arr1.tobytes() == arr2.tobytes()
        assert not np.signbit(arr1[0, 1]) and not np.signbit(arr2[0, 1])

    # Round-2 deterministic 37-pair full PlatonicTransferEngine swap invariance (with confounds & blocks)
    rng = np.random.default_rng(37)
    n_pairs = 37
    Au = rng.normal(size=(n_pairs, 20))
    Av = rng.normal(size=(n_pairs, 20))
    Bu = rng.normal(size=(n_pairs, 16))
    Bv = rng.normal(size=(n_pairs, 16))
    CA_u = rng.normal(size=(n_pairs, 4))
    CA_v = rng.normal(size=(n_pairs, 4))
    CB_u = rng.normal(size=(n_pairs, 4))
    CB_v = rng.normal(size=(n_pairs, 4))
    ZA_u = rng.normal(size=(n_pairs, 3, 4))
    ZA_v = rng.normal(size=(n_pairs, 3, 4))
    ZB_u = rng.normal(size=(n_pairs, 3, 4))
    ZB_v = rng.normal(size=(n_pairs, 3, 4))

    eng1 = PlatonicTransferEngine(n_pca=10, cca_ridge=5e-2, max_cca_modes=6).fit_unsupervised(
        Au, Av, Bu, Bv, C_A_u=CA_u, C_A_v=CA_v, C_B_u=CB_u, C_B_v=CB_v,
        ZA_u=ZA_u, ZA_v=ZA_v, ZB_u=ZB_u, ZB_v=ZB_v,
    )
    alt = (np.arange(n_pairs) % 2) == 1
    Au2 = np.where(alt[:, None], Av, Au)
    Av2 = np.where(alt[:, None], Au, Av)
    Bu2 = np.where(alt[:, None], Bv, Bu)
    Bv2 = np.where(alt[:, None], Bu, Bv)
    CA_u2 = np.where(alt[:, None], CA_v, CA_u)
    CA_v2 = np.where(alt[:, None], CA_u, CA_v)
    CB_u2 = np.where(alt[:, None], CB_v, CB_u)
    CB_v2 = np.where(alt[:, None], CB_u, CB_v)
    ZA_u2 = np.where(alt[:, None, None], ZA_v, ZA_u)
    ZA_v2 = np.where(alt[:, None, None], ZA_u, ZA_v)
    ZB_u2 = np.where(alt[:, None, None], ZB_v, ZB_u)
    ZB_v2 = np.where(alt[:, None, None], ZB_u, ZB_v)

    eng2 = PlatonicTransferEngine(n_pca=10, cca_ridge=5e-2, max_cca_modes=6).fit_unsupervised(
        Au2, Av2, Bu2, Bv2, C_A_u=CA_u2, C_A_v=CA_v2, C_B_u=CB_u2, C_B_v=CB_v2,
        ZA_u=ZA_u2, ZA_v=ZA_v2, ZB_u=ZB_u2, ZB_v=ZB_v2,
    )
    assert eng1.leace_A is not None and eng2.leace_A is not None
    assert eng1.cca is not None and eng2.cca is not None
    assert eng1.procrustes is not None and eng2.procrustes is not None
    assert eng1.leace_A.Q.tobytes() == eng2.leace_A.Q.tobytes()
    assert eng1.cca.A_axes.tobytes() == eng2.cca.A_axes.tobytes()
    assert eng1.cca.B_axes.tobytes() == eng2.cca.B_axes.tobytes()
    assert eng1.procrustes.Q_blocks.tobytes() == eng2.procrustes.Q_blocks.tobytes()
    assert eng1.mu_z_A.tobytes() == eng2.mu_z_A.tobytes()
    assert eng1.sd_z_A.tobytes() == eng2.sd_z_A.tobytes()

    # Round-3 tied-activation pair check: Au[0]==Av[0] and Bu[0]==Bv[0] with distinct confounds/blocks
    Au_t, Av_t = Au.copy(), Av.copy()
    Bu_t, Bv_t = Bu.copy(), Bv.copy()
    Au_t[0] = Av_t[0]
    Bu_t[0] = Bv_t[0]
    eng_t1 = PlatonicTransferEngine(n_pca=10, cca_ridge=5e-2, max_cca_modes=6).fit_unsupervised(
        Au_t, Av_t, Bu_t, Bv_t, C_A_u=CA_u, C_A_v=CA_v, C_B_u=CB_u, C_B_v=CB_v,
        ZA_u=ZA_u, ZA_v=ZA_v, ZB_u=ZB_u, ZB_v=ZB_v,
    )
    swap0 = np.zeros(n_pairs, dtype=bool)
    swap0[0] = True
    eng_t2 = PlatonicTransferEngine(n_pca=10, cca_ridge=5e-2, max_cca_modes=6).fit_unsupervised(
        np.where(swap0[:, None], Av_t, Au_t),
        np.where(swap0[:, None], Au_t, Av_t),
        np.where(swap0[:, None], Bv_t, Bu_t),
        np.where(swap0[:, None], Bu_t, Bv_t),
        C_A_u=np.where(swap0[:, None], CA_v, CA_u),
        C_A_v=np.where(swap0[:, None], CA_u, CA_v),
        C_B_u=np.where(swap0[:, None], CB_v, CB_u),
        C_B_v=np.where(swap0[:, None], CB_u, CB_v),
        ZA_u=np.where(swap0[:, None, None], ZA_v, ZA_u),
        ZA_v=np.where(swap0[:, None, None], ZA_u, ZA_v),
        ZB_u=np.where(swap0[:, None, None], ZB_v, ZB_u),
        ZB_v=np.where(swap0[:, None, None], ZB_u, ZB_v),
    )
    assert eng_t1.cca is not None and eng_t2.cca is not None
    assert eng_t1.leace_A is not None and eng_t2.leace_A is not None
    assert eng_t1.procrustes is not None and eng_t2.procrustes is not None
    assert eng_t1.leace_A.Q.tobytes() == eng_t2.leace_A.Q.tobytes()
    assert eng_t1.cca.A_axes.tobytes() == eng_t2.cca.A_axes.tobytes()
    assert eng_t1.cca.B_axes.tobytes() == eng_t2.cca.B_axes.tobytes()
    assert eng_t1.procrustes.Q_blocks.tobytes() == eng_t2.procrustes.Q_blocks.tobytes()


def test_p0_10_verified_bibliographies_across_all_manuscripts() -> None:
    """All BibTeX files must be pure ASCII with verified metadata and zero known errors."""
    bib_paths = [
        ROOT / "paper" / "references.bib",
        ROOT / "paper" / "venue_ml_geometry" / "references.bib",
        ROOT / "paper" / "venue_ml_geometry" / "references_anonymous.bib",
        ROOT / "paper" / "venue_compbio_cellgemma" / "references.bib",
    ]
    for bp in bib_paths:
        txt = bp.read_text(encoding="ascii")
        assert txt.isascii()
        assert "Wang, Eric and Mahmoudieh, Parsa and Zhou, Wei and others" in txt
        assert "Chaudhari, Marmik" in txt
        assert "What Does It Take to Find a Feature Manifold?" in txt
        assert "Belief Updates (Simplex Blog)" in txt
        assert "https://belief-updates.pub/character-counts/" in txt
        assert "Arany, Zolt " not in txt and "Arany, Zolt}" not in txt
        assert "Yujie Wang" not in txt
        assert "Pratik" not in txt
        assert "goodfire2025research" not in txt
        if "wainberg2021covarying" in txt:
            assert "638--649" in txt
            assert "Dubreuil, Michael M." in txt
            assert "679--689" not in txt
            assert "Dubreuil, Marie M." not in txt


def test_p0_source_scrubbed_anonymous_conference_bundle() -> None:
    """anonymous_conference_bundle.tar.gz must have 0 author leaks, \\pdfoutput=1, and pass round-trip."""
    import package_arxiv
    import verify_latex_preprint

    bundle = ROOT / "paper" / "venue_ml_geometry" / "anonymous_conference_bundle.tar.gz"
    assert bundle.is_file()
    audit = verify_latex_preprint._check_tarball_deidentification(bundle)
    assert audit["deidentified"] is True
    assert audit["has_pdfoutput_line1"] is True
    assert audit["leak_counts"] == {"casella": 0, "scasella": 0, "sjcasella": 0}

    with tarfile.open(bundle, "r:gz") as tar:
        main_tex = tar.extractfile("main.tex").read().decode("ascii")  # type: ignore[union-attr]
        assert main_tex.splitlines()[0].strip() == "\\pdfoutput=1"
        assert "\\ifanonymous" not in main_tex

    rt = package_arxiv.roundtrip_compile_bundle(bundle)
    assert rt["passed"] is True
    assert rt["overfull_gt_8pt"] == 0
    assert rt["undefined_refs"] == 0
    assert rt["undefined_cites"] == 0


def test_p1_vector_fig8_and_biorxiv_supplement_exact_hashes() -> None:
    """fig8 PDF must be 100% vector (0 raster images) and biorxiv_supplement CSVs must match Manifest #18."""
    fig8 = ROOT / "paper" / "figures" / "fig8_cellgemma_42layer_and_dark_genes.pdf"
    assert fig8.is_file()
    raw = fig8.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert raw.count(b"/Subtype /Image") == 0

    # Parse Manifest #18 expected SHA-256 digests
    manifest18 = ROOT / "artifacts" / "wave6_bio_validation" / "archive_wave6_bio_validation.sha256"
    expected_hashes: dict[str, str] = {}
    for line in manifest18.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            expected_hashes[Path(parts[1]).name] = parts[0]

    supp_dir = ROOT / "paper" / "venue_compbio_cellgemma" / "biorxiv_supplement"
    required_csvs = [
        "protocol2_crispri_sgrna_oligos.csv",
        "protocols_1_2_rt_qpcr_primers.csv",
        "protocol1_gpnmb_flow_96well_map.csv",
        "protocol2a_seahorse_xfe96_map.csv",
        "protocol2b_lysotracker_96well_map.csv",
    ]
    for name in required_csvs:
        fp = supp_dir / name
        assert fp.is_file(), f"Missing supplement CSV: {fp}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected_hashes[name], f"SHA-256 mismatch on {name}"

    dd = supp_dir / "SUPPLEMENTARY_DATA_DICTIONARY.md"
    assert dd.is_file()
    dd_txt = dd.read_text(encoding="utf-8")
    assert "file://" not in dd_txt
    for name in required_csvs:
        assert name in dd_txt
        assert expected_hashes[name] in dd_txt

    # Zero-PyTorch subprocess check for gate_engine CLI module
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import neural_mri.wave6_bio_validation.gate_engine as ge; assert 'torch' not in sys.modules",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
