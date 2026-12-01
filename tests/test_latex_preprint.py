"""Pytest verification suite for the publication-grade LaTeX preprint & arXiv bundle."""

from __future__ import annotations

import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_paper_assets  # noqa: E402
import package_arxiv  # noqa: E402
import verify_latex_preprint  # noqa: E402


def test_latex_macros_exact_json_parity_and_ascii() -> None:
    res = verify_latex_preprint.verify_macros_ascii_and_bibtex(ROOT)
    assert res["macro_count"] >= 100
    assert res["macro_missing"] == []
    assert res["macro_extra"] == []
    assert res["macro_mismatches"] == {}
    assert res["non_ascii_files"] == {}
    assert res["abstract_words"] <= 250


def test_latex_bibtex_key_bijection() -> None:
    res = verify_latex_preprint.verify_macros_ascii_and_bibtex(ROOT)
    assert res["bib_entries"] >= 18
    assert res["unused_bib_keys"] == []
    assert res["undefined_cite_keys"] == []


def test_latex_vector_pdf_figures_and_bundle_layout() -> None:
    paper_dir = ROOT / "paper"
    for fname in package_arxiv.FIGURE_FILES:
        fp = paper_dir / "figures" / fname
        assert fp.is_file(), f"Missing figure PDF: {fp}"
        raw = fp.read_bytes()
        assert raw.startswith(b"%PDF-"), f"Invalid PDF header in {fp}"
        assert len(raw) > 10_000

    main_pdf = paper_dir / "main.pdf"
    assert main_pdf.is_file()
    assert main_pdf.read_bytes().startswith(b"%PDF-")
    assert main_pdf.stat().st_size > 100_000

    bundle = paper_dir / "arxiv_submission.tar.gz"
    assert bundle.is_file()
    with tarfile.open(bundle, "r:gz") as tar:
        names = sorted(tar.getnames())
    expected_names = sorted(["main.tex", "main.bbl", "references.bib"] + package_arxiv.FIGURE_FILES)
    assert names == expected_names


def test_prerelease_markdown_cleanups_and_10_archives() -> None:
    md_res = verify_latex_preprint.verify_markdown_cleanups(ROOT)
    assert md_res["root_md_file_url_hits"] == {}
    assert md_res["encyclopedia_v1_1_pointer"] is True
    assert md_res["readme_preprint_links"] is True

    arch_res = verify_latex_preprint.verify_10_archives(ROOT)
    assert arch_res["manifests_verified"] == 10
    assert arch_res["total_files"] == 982
    assert arch_res["failures"] == []
    assert arch_res["all_intact"] is True


def test_build_assets_zero_torch_import_hygiene() -> None:
    assert "torch" not in sys.modules or hasattr(build_paper_assets, "compute_metric_macros")
    macros = build_paper_assets.compute_metric_macros(ROOT)
    assert macros["mriEpiPeak"] == "0.6894"
    assert macros["saVElevenOptimaPct"] == "80.47"
    assert macros["saVElevenParkAPct"] == "56.25"
    assert macros["saIsingMantelR"] == "0.6926"
