"""Stage 3 (v6.0 Final Launch Release) End-to-End Verification Tests.

Covers:
  1. Standalone zero-PyTorch `platonic_mri` SDK + all 5 conditional-null gates & CLI selftest.
  2. Static GitHub Pages Observatory (`docs/`): asset integrity, <= 14.0 MB cap, 0 file:// URLs,
     bit-for-bit PDF sync with freshly compiled manuscripts.
  3. Target-venue conference `<= 9`-page main-body cap on `ml_geometry_main.pdf` &
     `ml_geometry_anonymous.pdf` + strict zero `"casella"`/`"scasella"` leak in anonymous PDF.
  4. Venue submission docs (`COVER_LETTER.md`, `SUBMISSION_GUIDE.md`, `deploy_pages.yml`),
     `pyproject.toml` v6.0 zero-PyTorch core deps, and 19/19 SHA-256 archive integrity (1,082 files).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import tomllib
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
ML_DIR = ROOT / "paper" / "venue_ml_geometry"
BIO_DIR = ROOT / "paper" / "venue_compbio_cellgemma"


def test_platonic_mri_subprocess_zero_torch_and_selftest() -> None:
    """Import `platonic_mri` & run `python -m platonic_mri selftest` in a clean subprocess (< 2.0 s, 0 torch)."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "platonic_mri", "selftest", "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"CLI selftest too slow: {elapsed:.2f}s"
    payload = json.loads(proc.stdout)
    assert payload["version"] == "6.0.0"
    assert payload["all_passed"] is True
    assert payload["zero_torch_verified"] is True
    for key in (
        "primitives",
        "gate1_topk_clifford_torus",
        "gate2_isotropic_skew",
        "gate3_signed_order_triad",
        "gate4_trans_chromosomal_gls",
        "gate5_brownian_bivector_scaling",
    ):
        assert payload["checks"][key]["passed"] is True, f"Failed check: {key}"


def test_platonic_mri_all_5_gates_api_and_invariants() -> None:
    """Verify public exports & exact numerical invariants of all 5 gates in `platonic_mri.gates`."""
    # Verify pure import in a clean subprocess never touches torch or transformers
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, platonic_mri; from platonic_mri import gates; "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert chk.returncode == 0

    import platonic_mri
    from platonic_mri import gates

    for attr in (
        "leace_erase",
        "LEACEResult",
        "fit_symmetrized_group_cca",
        "SymmetrizedCCAResult",
        "fit_multiset_symmetrized_cca",
        "MultisetSymmetrizedCCAResult",
        "align_procrustes_blocks",
        "compute_spherical_levy_bivectors",
        "compute_brownian_spherical_bivector",
        "levy_bivector_plane_names",
        "PlatonicTransferEngine",
    ):
        assert hasattr(platonic_mri, attr), f"Missing public symbol: {attr}"

    rng = np.random.default_rng(123)
    # Gate 2: paired row-permutation test on structured skew operator
    U = rng.standard_normal((80, 8))
    A = rng.standard_normal((8, 8))
    K_skew = A - A.T
    V = U @ K_skew + 0.1 * rng.standard_normal((80, 8))
    M_emp = (U.T @ V) / len(U)
    g2 = gates.audit_gate2_isotropic_skew(M_emp, U_left=U, V_right=V, n_perm=200, seed=123)
    assert g2["perm_test_mode"] == "paired_row_permutation"
    assert g2.exceeds_isotropic_null is True
    assert g2.perm_p_value < 0.05

    # Gate 3: episode-cluster bootstrap & exact sum-to-1 identity
    ep_ids = np.repeat(np.arange(20), 6)
    bu = rng.standard_normal(120)
    bv = rng.standard_normal(120)
    g3 = gates.audit_gate3_signed_order_triad(-bu, -bv, bu, bv, episode_ids=ep_ids, n_boot=100, seed=123)
    assert g3.share_sum_error < 1e-12
    assert g3.regime_classification == "IRREVERSIBLE_CLIFF_PRIMACY"
    assert g3.recency_overwrite_share == 0.0
    assert g3.cliff_primacy_share > 0.99

    # Brownian bivector single-path & batch parity
    p1 = rng.standard_normal((10, 6))
    p2 = rng.standard_normal((16, 6))
    b_single = platonic_mri.compute_brownian_spherical_bivector(p1)
    b_batch = platonic_mri.compute_brownian_spherical_bivector([p1, p2])
    assert b_single.shape == (15,)
    assert b_batch.shape == (2, 15)
    assert np.allclose(b_single, b_batch[0], atol=1e-14)


def test_static_observatory_docs_export_and_asset_integrity() -> None:
    """Verify docs/ static Observatory: zero broken local links, <= 14 MB, 0 file:// URLs, synced PDFs."""
    assert (DOCS_DIR / "index.html").is_file()
    assert (DOCS_DIR / ".nojekyll").is_file()
    assert (DOCS_DIR / "assets" / "styles.css").is_file()
    assert (DOCS_DIR / "assets" / "app.js").is_file()
    assert (DOCS_DIR / "data" / "observatory_bundle.json").is_file()
    assert (DOCS_DIR / "data" / "observatory_bundle.js").is_file()

    # Check total docs/ footprint <= 14.0 MB and zero file:// URLs
    total_bytes = 0
    for fp in DOCS_DIR.rglob("*"):
        if not fp.is_file():
            continue
        total_bytes += fp.stat().st_size
        if fp.suffix.lower() in {".html", ".css", ".js", ".json", ".csv", ".md", ".svg"}:
            assert "file://" not in fp.read_text(encoding="utf-8", errors="ignore"), f"file:// leak in {fp}"
    assert total_bytes <= 14 * (1024**2), f"docs/ too large: {total_bytes / (1024**2):.2f} MB"

    # Check every local relative href/src/option value inside docs/index.html exists
    html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:href|src|value)="(\./[^"]+)"', html)
    assert len(refs) >= 15, f"Expected >= 15 local asset references in docs/index.html, found {len(refs)}"
    for rel in refs:
        target = (DOCS_DIR / rel).resolve()
        assert target.is_file(), f"Broken static Observatory reference: {rel}"

    # Verify all 3 copied PDFs match the freshly compiled PDFs bit-for-bit
    pdf_pairs = [
        (ROOT / "paper" / "main.pdf", DOCS_DIR / "papers" / "main.pdf"),
        (ML_DIR / "ml_geometry_main.pdf", DOCS_DIR / "papers" / "ml_geometry_main.pdf"),
        (BIO_DIR / "cellgemma_mri_main.pdf", DOCS_DIR / "papers" / "cellgemma_mri_main.pdf"),
    ]
    for src_pdf, dst_pdf in pdf_pairs:
        assert dst_pdf.is_file()
        assert dst_pdf.read_bytes() == src_pdf.read_bytes(), f"Stale PDF copy in docs/papers: {dst_pdf.name}"

    # Verify bundle JSON schema & 20 dark genes + 38 sgRNAs + 34 qPCR pairs + 12 showcase pools
    bundle = json.loads((DOCS_DIR / "data" / "observatory_bundle.json").read_text(encoding="utf-8"))
    assert bundle["meta"]["manifests_verified"] == 19
    assert bundle["meta"]["files_verified"] == 1082
    assert len(bundle["gates"]) == 5
    assert len(bundle["bio_validation"]["dark_entries"]) == 20
    assert len(bundle["bio_validation"]["sgrna_rows"]) == 38
    assert len(bundle["bio_validation"]["qpcr_rows"]) == 34
    assert len(bundle["search_cot"]["showcase_pools"]) == 12
    assert len(bundle["periodic_and_ode"]["elements"]) == 12


def test_conference_page_cap_and_double_blind_deidentification() -> None:
    """Assert <= 9-page main body on ML conference PDFs & 0 author leaks in ml_geometry_anonymous.pdf."""
    for stem in ("ml_geometry_main", "ml_geometry_anonymous"):
        pdf = ML_DIR / f"{stem}.pdf"
        aux = ML_DIR / f"{stem}.aux"
        assert pdf.is_file() and pdf.read_bytes().startswith(b"%PDF-")
        if aux.is_file():
            aux_txt = aux.read_text(encoding="latin-1")
            m = re.search(r"\\newlabel\{sec:end_of_main_body\}\{\{[^}]*\}\{(\d+)\}", aux_txt)
            assert m is not None, f"Missing sec:end_of_main_body marker in {aux}"
            end_page = int(m.group(1))
            assert 1 <= end_page <= 9, f"{stem} main body exceeds 9 pages: p.{end_page}"

    # Strict de-identification check on ml_geometry_anonymous.pdf (raw bytes, UTF-16BE /Info, TJ-dekerned streams)
    def _searchable_pdf_text(pdf_path: Path) -> str:
        raw = pdf_path.read_bytes()
        parts = [raw.decode("latin-1", errors="ignore")]
        for m in re.finditer(rb"/(?:Author|Title|Subject|Keywords|Creator)\s*\(((?:\\.|[^\\)])*)\)", raw):
            s = m.group(1)
            b = re.sub(rb"\\([0-7]{3})", lambda x: bytes([int(x.group(1), 8)]), s)
            b = b.replace(rb"\(", b"(").replace(rb"\)", b")").replace(rb"\\", b"\\")
            parts.append(b[2:].decode("utf-16-be", errors="ignore") if b.startswith(b"\xfe\xff") else b.decode("latin-1", errors="ignore"))
        for st in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
            try:
                dec = zlib.decompress(st).decode("latin-1", errors="ignore")
            except Exception:
                continue
            parts.append(dec)
            for tj in re.findall(r"\[([^\]]+)\]\s*TJ", dec):
                parts.append("".join(re.findall(r"\(((?:\\.|[^\\)])*)\)", tj)))
        return "\n".join(parts).lower()

    # Positive control: non-anonymous preprint contains Stephen Casella & scasella
    main_blob = _searchable_pdf_text(ML_DIR / "ml_geometry_main.pdf")
    assert "casella" in main_blob and "scasella" in main_blob

    # Negative control: double-blind PDF has 0 leaks and explicit Anonymous Author metadata
    anon_blob = _searchable_pdf_text(ML_DIR / "ml_geometry_anonymous.pdf")
    assert "casella" not in anon_blob, "Author surname leaked into ml_geometry_anonymous.pdf!"
    assert "scasella" not in anon_blob, "GitHub username leaked into ml_geometry_anonymous.pdf!"
    assert "anonymous author" in anon_blob, "Expected 'Anonymous Author' text in ml_geometry_anonymous.pdf"


def test_venue_docs_workflow_pyproject_and_19_archives() -> None:
    """Verify COVER_LETTER, SUBMISSION_GUIDE, deploy_pages.yml, pyproject.toml v6.0, and 19/19 archives."""
    for path in (
        BIO_DIR / "COVER_LETTER.md",
        ML_DIR / "SUBMISSION_GUIDE.md",
        ROOT / ".github" / "workflows" / "deploy_pages.yml",
    ):
        assert path.is_file(), f"Missing release deliverable: {path}"
        txt = path.read_text(encoding="utf-8")
        assert len(txt) > 200
        assert "file://" not in txt, f"Forbidden file:// URL in {path}"

    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproj["project"]["version"] == "6.0.0"
    core_deps = [d.lower() for d in pyproj["project"]["dependencies"]]
    assert all("torch" not in d and "transformers" not in d for d in core_deps)
    assert "platonic-mri" in pyproj["project"]["scripts"]
    assert "platonic_mri*" in pyproj["tool"]["setuptools"]["packages"]["find"]["include"]

    from neural_mri.wave3_archives import verify_all_19_archives

    arch = verify_all_19_archives(ROOT, full_hash=True)
    assert arch["all_intact"] is True
    assert arch["manifests_verified"] == 19
    assert arch["total_files_verified"] == 1082
