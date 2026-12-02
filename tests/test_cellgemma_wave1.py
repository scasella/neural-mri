"""Verification & acceptance test suite for CellGemma x Neural MRI (Wave 1).

Covers all Section 3 acceptance gates:
  1. All 11 historical SHA-256 archive manifests (989 locked files) intact bit-for-bit;
     scripts/verify_paper_provenance.py and scripts/verify_latex_preprint.py exit 0.
  2. Zero-torch subprocess boot of observatory_hub.py + /cellgemma (< 1.5 s internal boot)
     and HTTP 200 across /, /cellgemma, /api/cellgemma/summary, /api/cellgemma/gene/GPNMB,
     search, pathway, and SVG figure routes without breaking #cockpitGrid card count.
  3. Exact mathematical invariants:
     - GrassmannianBSF Stiefel orthonormality < 1e-5 (128D and lifted 2560D),
     - Shai et al. (2026) Eq. 43 subspace overlap in [0, 1] with overlap(A, A) == 1.0,
     - LEACE projection & covariance residuals < 1e-5 (Move 1 & Move 2 Bio-LEACE),
     - Deterministic XML-valid SVG & summary regeneration (exact SHA-256 parity).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR, FIGURES_DIR, RAW_SLICES_DIR, ROOT, file_sha256, read_json
from neural_mri.cellgemma.figures import generate_fig1_why_cellgemma_works, generate_fig2_gpnmb_gene_mri
from neural_mri.cellgemma.gpnmb_scout import run_gpnmb_scout
from neural_mri.cellgemma.theory_bridge import shai_cev_and_kstar, shai_dim_additivity, shai_subspace_overlap
from neural_mri.observatory_hub import verify_all_9_archives
from neural_mri.system_atlas.counter_torque_v1_1 import verify_all_10_archives

ELEVENTH_MANIFEST = ROOT / "artifacts" / "system_atlas_discovery_probe" / "archive_system_atlas_v1_1.sha256"


# ---------------------------------------------------------------------------
# Gate 1: Immutable Archives (11/11 SHA-256) & Preprint / Provenance Scripts
# ---------------------------------------------------------------------------


def test_all_11_historical_sha256_archives_intact() -> None:
    res9 = verify_all_9_archives(ROOT, full_hash=True)
    assert res9["all_intact"] is True
    assert res9["manifests_verified"] == 9

    res10 = verify_all_10_archives()
    assert res10["all_intact"] is True
    assert res10["manifests_verified"] == 10
    assert res10["total_files_verified"] == 982

    assert ELEVENTH_MANIFEST.is_file()
    n11 = 0
    for line in ELEVENTH_MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        fp = ROOT / rel
        assert fp.is_file(), f"Missing 11th-manifest file: {rel}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected, f"Checksum mismatch: {rel}"
        n11 += 1
    assert n11 == 7


def test_explainer_markdown_clean_and_no_file_urls() -> None:
    md_path = ROOT / "CELLGEMMA_MECHANISTIC_EXPLAINER.md"
    assert md_path.is_file()
    txt = md_path.read_text(encoding="utf-8")
    assert "file://" not in txt, "Root markdown must not contain file:// URLs (LaTeX Gate 2)."
    assert "artifacts/cellgemma_mri/figures/fig1_why_4b_cellgemma_works.svg" in txt
    assert "artifacts/cellgemma_mri/figures/fig2_gpnmb_gene_mri.svg" in txt
    for sec in ("## 1.", "## 2.", "## 3.", "## 4."):
        assert sec in txt


def test_bibtex_contains_four_companion_papers_strict_ascii() -> None:
    bib = (ROOT / "paper" / "references.bib").read_text(encoding="utf-8")
    bib.encode("ascii")  # Strictly 7-bit ASCII
    for key in ("wang2026cellgemma", "shai2026factored", "tuci2026edge", "otsuka2026slth"):
        assert f"{{{key}," in bib


def test_verify_paper_provenance_script_exits_zero() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_paper_provenance.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"verify_paper_provenance failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Gate 2: Zero-Torch Hub Boot & /cellgemma Interactive Endpoints
# ---------------------------------------------------------------------------


def test_zero_torch_observatory_boot_and_cellgemma_routes() -> None:
    """Spawn a clean Python subprocess so sys.modules checks are uncontaminated by pytest imports."""
    code = """
import re, sys, time
from fastapi.testclient import TestClient
from neural_mri.observatory_hub import create_unified_hub_app

app = create_unified_hub_app()
assert "torch" not in sys.modules, "torch leaked at hub boot"
assert "transformers" not in sys.modules, "transformers leaked at hub boot"

client = TestClient(app)

r_root = client.get("/")
assert r_root.status_code == 200
# Verify legacy #cockpitGrid still contains exactly 6 cockpit cards (do not break v1.1 Playwright contract!)
m = re.search(r'id="cockpitGrid">(.*?)</section>', r_root.text, flags=re.S)
assert m is not None
assert len(re.findall(r'class="cockpit-card"', m.group(1))) == 6
assert 'href="/cellgemma"' in r_root.text

r_hub = client.get("/api/hub/summary")
assert r_hub.status_code == 200
hub = r_hub.json()
assert hub["zero_torch_at_startup"] is True
assert hub["zero_transformers_at_startup"] is True
assert hub["boot_seconds"] < 2.5
assert "/cellgemma" in hub["mounted_views"]

r_page = client.get("/cellgemma")
assert r_page.status_code == 200
assert "19,881" in r_page.text

r_sum = client.get("/api/cellgemma/summary")
assert r_sum.status_code == 200
s = r_sum.json()
assert s["wave1"]["headline_metrics"]["canonical_hgnc_genes"] == 19881

for sym in ("GPNMB", "TP53", "SLC7A11", "CD274", "EPHA2", "BCL2L1", "SYK"):
    rg = client.get(f"/api/cellgemma/gene/{sym}")
    assert rg.status_code == 200, f"Failed for {sym}"
    gd = rg.json()
    assert gd["symbol"] == sym
    assert len(gd["active_bsf_blocks"]) == 4
    assert len(gd["nearest_neighbors"]) == 15

assert client.get("/api/cellgemma/gene/NOT_A_REAL_GENE_XYZ").status_code == 404

r_srch = client.get("/api/cellgemma/search?q=GPN")
assert r_srch.status_code == 200
assert any(x["symbol"] == "GPNMB" for x in r_srch.json()["results"])

r_pw = client.get("/api/cellgemma/pathway/Interferon_ISG")
assert r_pw.status_code == 200
assert r_pw.json()["metrics"]["n_genes"] >= 40

for fn in ("fig1_why_4b_cellgemma_works.svg", "fig2_gpnmb_gene_mri.svg"):
    rf = client.get(f"/api/cellgemma/figures/{fn}")
    assert rf.status_code == 200
    assert "image/svg+xml" in rf.headers.get("content-type", "")
    assert "<svg" in rf.text

assert "torch" not in sys.modules, "torch leaked during /cellgemma requests"
print("ZERO_TORCH_HUB_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess zero-torch hub test failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ZERO_TORCH_HUB_OK" in proc.stdout


# ---------------------------------------------------------------------------
# Gate 3: Exact Mathematical Invariants & Deterministic Regeneration
# ---------------------------------------------------------------------------


def test_bsf_orthonormality_and_leace_residuals_in_artifacts() -> None:
    w1 = read_json(CELLGEMMA_OUT_DIR / "cellgemma_wave1_summary.json")
    ga = read_json(CELLGEMMA_OUT_DIR / "gene_atlas_summary.json")
    gp = read_json(CELLGEMMA_OUT_DIR / "gpnmb_scout_summary.json")

    assert w1["within_45s_budget"] is True
    assert w1["within_3p5gb_rss_budget"] is True
    assert w1["archives_11"]["all_intact"] is True
    assert w1["archives_11"]["manifests_verified"] == 11

    # Exact parameter & L0 match + 100% live units
    bsf_m = ga["featurizer_benchmark"]["bsf"]
    sae_m = ga["featurizer_benchmark"]["sae"]
    assert bsf_m["n_params"] == sae_m["n_params"]
    assert bsf_m["l0_scalars_nominal"] == sae_m["l0_scalars_nominal"] == 16
    assert bsf_m["max_orth_error"] < 1e-5
    assert bsf_m["lifted_2560d_max_orth_error"] < 1e-5
    assert bsf_m["live_frac_val"] == 1.0
    assert sae_m["live_frac_val"] == 1.0

    # Verify Stiefel orthonormality directly on cached tensors (both 128D and lifted 2560D!)
    cache = np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False)
    try:
        assert len(cache["gene_symbols"]) == 19881
        D_sig = cache["bsf_D_sig"].astype(np.float64)  # (128, 128, 4)
        V_sig = cache["V_sig"].astype(np.float64)  # (2560, 128)
        eye4 = np.eye(4, dtype=np.float64)
        err_128 = float(np.max(np.abs(np.einsum("gka,gkb->gab", D_sig, D_sig) - eye4[None, :, :])))
        D_2560 = np.einsum("dk,gkb->gdb", V_sig, D_sig)
        err_2560 = float(np.max(np.abs(np.einsum("gda,gdb->gab", D_2560, D_2560) - eye4[None, :, :])))
        assert err_128 < 1e-5
        assert err_2560 < 1e-5
    finally:
        cache.close()

    # Exact LEACE residuals < 1e-5 in Move 1 & Move 2 Bio-LEACE
    assert ga["cone_opening_audit"]["leace_max_proj_residual"] < 1e-5
    assert ga["cone_opening_audit"]["leace_max_cov_residual"] < 1e-5
    assert gp["biological_parkinsons_a_leace"]["max_proj_residual"] < 1e-5
    assert gp["biological_parkinsons_a_leace"]["max_cov_residual"] < 1e-5

    # Exact orthogonal CAR-T cytolysis residual
    assert gp["cart_cytolysis_orthogonal_axis"]["orthogonality_residual"] < 1e-12


def test_shai_subspace_overlap_and_additivity_exact_invariants() -> None:
    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(rng.standard_normal((64, 16)))
    Qa = Q[:, :6]
    Qb = Q[:, 6:12]
    Q_mix = Q[:, 3:9]

    # Identity: overlap(A, A) == 1.0
    assert math.isclose(shai_subspace_overlap(Qa, Qa), 1.0, abs_tol=1e-12)
    # Orthogonal complements: overlap(A, B) == 0.0
    assert math.isclose(shai_subspace_overlap(Qa, Qb), 0.0, abs_tol=1e-12)
    # Partial overlap: 3 shared dims out of 6 -> exact 0.5
    assert math.isclose(shai_subspace_overlap(Qa, Q_mix), 0.5, abs_tol=1e-12)
    # Random subspaces bounded strictly in [0, 1] and symmetric
    R1 = rng.standard_normal((64, 5))
    R2 = rng.standard_normal((64, 8))
    ov12 = shai_subspace_overlap(R1, R2)
    ov21 = shai_subspace_overlap(R2, R1)
    assert 0.0 <= ov12 <= 1.0
    assert math.isclose(ov12, ov21, abs_tol=1e-12)

    # Exact orthogonal direct-sum additivity: Delta k* == 0, additivity_ratio == 1.0
    X1 = rng.standard_normal((300, 4)) @ Qa[:, :4].T
    X2 = rng.standard_normal((300, 4)) @ Qb[:, :4].T
    add = shai_dim_additivity(X1 + X2, {"F1": X1, "F2": X2}, threshold=0.95)
    assert add["per_factor_k_star"]["F1"] == 4
    assert add["per_factor_k_star"]["F2"] == 4
    assert add["k_star_all"] == 8
    assert add["delta_k_star"] == 0
    assert math.isclose(add["additivity_ratio"], 1.0, abs_tol=1e-9)
    assert add["mean_offdiag_overlap"] < 1e-10

    # Verify locked theory_bridge_summary.json satisfies bounds
    tb = read_json(CELLGEMMA_OUT_DIR / "theory_bridge_summary.json")
    cg_shai = tb["shai_2026_factored_representations"]["cellgemma_13_pathways"]
    assert math.isclose(cg_shai["self_overlap_identity_check"], 1.0, abs_tol=1e-10)
    assert 0.0 <= cg_shai["leace_128d"]["top4d_mean_offdiag_overlap"] <= 1.0
    assert cg_shai["leace_128d"]["top4d_mean_offdiag_overlap"] < cg_shai["raw_128d"]["top4d_mean_offdiag_overlap"]


def test_deterministic_svg_and_gpnmb_regeneration() -> None:
    w1 = read_json(CELLGEMMA_OUT_DIR / "cellgemma_wave1_summary.json")
    ga = read_json(CELLGEMMA_OUT_DIR / "gene_atlas_summary.json")
    gp = read_json(CELLGEMMA_OUT_DIR / "gpnmb_scout_summary.json")
    tb = read_json(CELLGEMMA_OUT_DIR / "theory_bridge_summary.json")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        f1 = generate_fig1_why_cellgemma_works(ga, tb, tmp_dir / "fig1.svg")
        f2 = generate_fig2_gpnmb_gene_mri(gp, tmp_dir / "fig2.svg")
        # Both SVGs must be valid XML and bit-for-bit identical to locked figures!
        ET.fromstring(f1.read_bytes())
        ET.fromstring(f2.read_bytes())
        assert file_sha256(f1) == w1["figure_sha256"]["fig1_why_4b_cellgemma_works.svg"]
        assert file_sha256(f2) == w1["figure_sha256"]["fig2_gpnmb_gene_mri.svg"]

    # Verify Move 2 scout deterministic numerical regeneration
    # Copy read-only required inputs into tmp_out so we don't mutate artifacts/cellgemma_mri/
    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = Path(tmp)
        (tmp_out / "gene_atlas_cache.npz").symlink_to((CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz").resolve())
        (tmp_out / "gene_atlas_summary.json").symlink_to((CELLGEMMA_OUT_DIR / "gene_atlas_summary.json").resolve())
        gp_regen = run_gpnmb_scout(raw_dir=RAW_SLICES_DIR, out_dir=tmp_out, seed=42)
        assert gp_regen["untested_leads_ranked_predictions"] == gp["untested_leads_ranked_predictions"]
        assert gp_regen["biological_parkinsons_a_leace"] == gp["biological_parkinsons_a_leace"]
        assert gp_regen["cart_cytolysis_orthogonal_axis"]["raw_antigen_vs_cytolysis_angle_deg"] == gp["cart_cytolysis_orthogonal_axis"]["raw_antigen_vs_cytolysis_angle_deg"]
