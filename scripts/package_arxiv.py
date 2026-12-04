#!/usr/bin/env python3
"""Flattens all three LaTeX manuscripts (Master Monograph + two standalone venue papers)
into self-contained arXiv upload archives and executes isolated round-trip compilation
tests inside temporary directories outside the repository:
  1. paper/main.tex                               -> paper/arxiv_submission.tar.gz
  2. paper/venue_ml_geometry/ml_geometry_main.tex -> paper/venue_ml_geometry/arxiv_ml_geometry.tar.gz
  3. paper/venue_compbio_cellgemma/cellgemma_mri_main.tex
                                                  -> paper/venue_compbio_cellgemma/arxiv_cellgemma_mri.tar.gz
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
BUNDLE_PATH = PAPER_DIR / "arxiv_submission.tar.gz"

FIGURE_FILES = [
    "fig1_depth_and_substrates.pdf",
    "fig2_cross_species_transfer.pdf",
    "fig3_periodic_table_and_counter_torque.pdf",
    "fig4_ising_and_causal_patching.pdf",
    "fig5_wild_and_discovery_atlas.pdf",
    "fig6_cellgemma_and_closed_loop.pdf",
    "fig7_bivector_reasoning.pdf",
    "fig8_cellgemma_42layer_and_dark_genes.pdf",
    "fig9_multiset_elements_09_12.pdf",
    "fig10_wild_cot_triad_and_dark_v2.pdf",
    "fig11_orthogonal_crispr_and_bench_kit.pdf",
    "fig12_within_model_search_and_abort_control.pdf",
]

MANUSCRIPT_SPECS: list[dict[str, Any]] = [
    {
        "key": "master_monograph",
        "dir": PAPER_DIR,
        "stem": "main",
        "bundle": PAPER_DIR / "arxiv_submission.tar.gz",
        "min_pages": 15,
        "max_pages": 60,
    },
    {
        "key": "venue_ml_geometry",
        "dir": PAPER_DIR / "venue_ml_geometry",
        "stem": "ml_geometry_main",
        "bundle": PAPER_DIR / "venue_ml_geometry" / "arxiv_ml_geometry.tar.gz",
        "min_pages": 11,
        "max_pages": 24,
        "main_body_max_pages": 9,
    },
    {
        "key": "venue_compbio_cellgemma",
        "dir": PAPER_DIR / "venue_compbio_cellgemma",
        "stem": "cellgemma_mri_main",
        "bundle": PAPER_DIR / "venue_compbio_cellgemma" / "arxiv_cellgemma_mri.tar.gz",
        "min_pages": 11,
        "max_pages": 20,
    },
]

ANONYMOUS_MANUSCRIPT_SPEC: dict[str, Any] = {
    "key": "venue_ml_geometry_anonymous",
    "dir": PAPER_DIR / "venue_ml_geometry",
    "stem": "ml_geometry_anonymous",
    "min_pages": 11,
    "max_pages": 24,
    "main_body_max_pages": 9,
}

_FIG_PATH_RE = re.compile(r"(?:\.\./)?figures/(fig\d+_[a-z0-9_]+\.pdf)")
_FIG_NAME_RE = re.compile(r"\b(fig\d+_[a-z0-9_]+\.pdf)\b")


def _find_tex_bin(name: str) -> str:
    extra = ["/Library/TeX/texbin", "/opt/homebrew/bin", "/usr/local/bin"]
    search_path = os.environ.get("PATH", "") + ":" + ":".join(extra)
    found = shutil.which(name, path=search_path)
    if not found:
        raise FileNotFoundError(f"Required TeX binary not found: {name}")
    return found


def flatten_tex(entry_path: Path, base_dir: Path) -> str:
    """Recursively inline all \\input{...} statements and flatten figures/ paths."""
    text = entry_path.read_text(encoding="ascii")

    def _repl(match: re.Match[str]) -> str:
        target = match.group(1).strip()
        if not target.endswith(".tex"):
            target_path = (base_dir / f"{target}.tex").resolve()
        else:
            target_path = (base_dir / target).resolve()
        if not target_path.is_file():
            raise FileNotFoundError(f"Missing \\input target: {target_path}")
        inlined = flatten_tex(target_path, base_dir)
        return f"% --- BEGIN INLINED: {target} ---\n{inlined.rstrip()}\n% --- END INLINED: {target} ---"

    flattened = re.sub(r"\\input\{([^}]+)\}", _repl, text)
    # Flatten figures/fig*.pdf and ../figures/fig*.pdf -> fig*.pdf for zero-subdirectory arXiv bundle
    flattened = _FIG_PATH_RE.sub(r"\1", flattened)
    return flattened


def compile_paper(paper_dir: Path = PAPER_DIR, *, stem: str = "main") -> dict[str, Any]:
    """Run full pdflatex -> bibtex -> pdflatex -> pdflatex compilation."""
    pdflatex = _find_tex_bin("pdflatex")
    bibtex = _find_tex_bin("bibtex")
    env = os.environ.copy()
    env["PATH"] = f"{Path(pdflatex).parent}:{env.get('PATH', '')}"

    def _run(cmd: list[str]) -> None:
        proc = subprocess.run(
            cmd,
            cwd=str(paper_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            tail = (proc.stdout + "\n" + proc.stderr)[-2500:]
            raise RuntimeError(f"Command failed ({cmd}) in {paper_dir}:\n{tail}")

    tex_name = f"{stem}.tex"
    _run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name])
    _run([bibtex, stem])
    _run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name])
    _run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name])

    log_txt = (paper_dir / f"{stem}.log").read_text(encoding="latin-1")
    m = re.search(rf"Output written on {re.escape(stem)}\.pdf \((\d+) pages, (\d+) bytes", log_txt)
    if not m:
        raise RuntimeError(f"Could not parse page count from {paper_dir / (stem + '.log')}")
    return {
        "stem": stem,
        "pages": int(m.group(1)),
        "pdf_bytes": int(m.group(2)),
    }


def build_arxiv_bundle(
    paper_dir: Path = PAPER_DIR,
    out_tar: Path = BUNDLE_PATH,
    *,
    stem: str = "main",
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Build flattened self-contained arXiv .tar.gz bundle."""
    entry_tex = paper_dir / f"{stem}.tex"
    bbl_path = paper_dir / f"{stem}.bbl"
    bib_path = paper_dir / "references.bib"
    if not bib_path.is_file():
        bib_path = PAPER_DIR / "references.bib"
    if not bbl_path.is_file():
        compile_paper(paper_dir, stem=stem)

    flat_tex = flatten_tex(entry_tex, paper_dir)
    if not flat_tex.isascii():
        raise ValueError(f"Flattened {entry_tex.name} contains non-ASCII characters!")
    if "\\input{" in flat_tex:
        raise ValueError(f"Unresolved \\input{{}} remains in flattened {entry_tex.name}!")

    # Auto-detect referenced vector PDFs (fallback to FIGURE_FILES for master monograph)
    fig_dir = figures_dir or (PAPER_DIR / "figures")
    referenced_figs = sorted(set(_FIG_NAME_RE.findall(flat_tex)))
    if not referenced_figs and stem == "main":
        referenced_figs = list(FIGURE_FILES)

    members: list[str] = []
    with tarfile.open(out_tar, "w:gz") as tar:
        # 1. Flattened entry .tex (always named main.tex inside arXiv tarball for AutoTeX clarity)
        tex_bytes = flat_tex.encode("ascii")
        ti = tarfile.TarInfo(name="main.tex")
        ti.size = len(tex_bytes)
        ti.mtime = 0
        tar.addfile(ti, io.BytesIO(tex_bytes))
        members.append("main.tex")

        # 2. Precompiled .bbl (matching main.tex -> main.bbl) & references.bib
        for src_path, arcname in [(bbl_path, "main.bbl"), (bib_path, "references.bib")]:
            data = src_path.read_bytes()
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mtime = 0
            tar.addfile(info, io.BytesIO(data))
            members.append(arcname)

        # 3. Flattened vector PDF figures
        for fname in referenced_figs:
            src_fig = fig_dir / fname
            if not src_fig.is_file():
                raise FileNotFoundError(f"Missing PDF figure: {src_fig}")
            data = src_fig.read_bytes()
            info = tarfile.TarInfo(name=fname)
            info.size = len(data)
            info.mtime = 0
            tar.addfile(info, io.BytesIO(data))
            members.append(fname)

    return {
        "stem": stem,
        "bundle_path": str(out_tar),
        "bundle_bytes": out_tar.stat().st_size,
        "members": members,
        "figures_included": referenced_figs,
        "flattened_tex_lines": len(flat_tex.splitlines()),
    }


def roundtrip_compile_bundle(bundle_path: Path = BUNDLE_PATH) -> dict[str, Any]:
    """Extract bundle into an isolated temporary folder and compile standalone (arXiv AutoTeX simulation)."""
    pdflatex = _find_tex_bin("pdflatex")
    env = os.environ.copy()
    env["PATH"] = f"{Path(pdflatex).parent}:{env.get('PATH', '')}"

    with tempfile.TemporaryDirectory(prefix="arxiv_roundtrip_") as tmpdir:
        tmp = Path(tmpdir)
        with tarfile.open(bundle_path, "r:gz") as tar:
            tar.extractall(path=tmp, filter="data")

        subdirs = [p.name for p in tmp.iterdir() if p.is_dir()]
        if subdirs:
            raise RuntimeError(f"Expected flattened arXiv bundle with 0 subdirs, found: {subdirs}")

        for pass_idx in (1, 2):
            proc = subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                tail = (proc.stdout + "\n" + proc.stderr)[-2500:]
                raise RuntimeError(f"Standalone arXiv round-trip pass {pass_idx} failed for {bundle_path}:\n{tail}")

        log_txt = (tmp / "main.log").read_text(encoding="latin-1")
        pdf_path = tmp / "main.pdf"
        if not pdf_path.is_file() or pdf_path.stat().st_size < 40_000:
            raise RuntimeError(f"Round-trip compiled PDF missing or unexpectedly small for {bundle_path}")

        m = re.search(r"Output written on main\.pdf \((\d+) pages, (\d+) bytes", log_txt)
        if not m:
            raise RuntimeError("Could not parse page count in standalone round-trip log")

        undef_refs = re.findall(r"Reference `[^']+' on page \d+ undefined|There were undefined references", log_txt)
        undef_cites = re.findall(r"Citation `[^']+' on page \d+ undefined|There were undefined citations", log_txt)
        overfull_gt8 = [
            float(om.group(1))
            for ln in log_txt.splitlines()
            if (om := re.search(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", ln)) and float(om.group(1)) > 8.0
        ]
        if undef_refs or undef_cites or overfull_gt8:
            raise RuntimeError(
                f"Standalone round-trip hygiene failed for {bundle_path}: undef_refs={undef_refs}, "
                f"undef_cites={undef_cites}, overfull_gt8={overfull_gt8}"
            )

        return {
            "passed": True,
            "bundle": str(bundle_path),
            "pages": int(m.group(1)),
            "pdf_bytes": int(m.group(2)),
            "subdirs": subdirs,
            "undefined_refs": 0,
            "undefined_cites": 0,
            "overfull_gt_8pt": 0,
        }


def package_all_manuscripts() -> list[dict[str, Any]]:
    """Compile all 4 PDFs (including double-blind anonymous) and round-trip verify all 3 arXiv bundles."""
    results: list[dict[str, Any]] = []
    for spec in MANUSCRIPT_SPECS:
        mdir: Path = spec["dir"]
        stem: str = spec["stem"]
        bundle: Path = spec["bundle"]
        if not (mdir / f"{stem}.tex").is_file():
            continue
        comp = compile_paper(mdir, stem=stem)
        bnd = build_arxiv_bundle(mdir, bundle, stem=stem)
        rt = roundtrip_compile_bundle(bundle)
        results.append({"key": spec["key"], "compile": comp, "bundle": bnd, "roundtrip": rt})
    anon_dir: Path = ANONYMOUS_MANUSCRIPT_SPEC["dir"]
    anon_stem: str = ANONYMOUS_MANUSCRIPT_SPEC["stem"]
    if (anon_dir / f"{anon_stem}.tex").is_file():
        comp_a = compile_paper(anon_dir, stem=anon_stem)
        results.append({"key": ANONYMOUS_MANUSCRIPT_SPEC["key"], "compile": comp_a, "bundle": None, "roundtrip": None})
    return results


def main() -> None:
    for res in package_all_manuscripts():
        comp = res["compile"]
        bnd = res["bundle"]
        rt = res["roundtrip"]
        if bnd is not None and rt is not None:
            print(
                f"[package_arxiv] {res['key']}: {comp['pages']}p ({comp['pdf_bytes']:,}B) | "
                f"bundle={bnd['bundle_bytes']:,}B ({len(bnd['members'])} flat files) | "
                f"round-trip PASSED ({rt['pages']}p, 0 undef, 0 overfull > 8pt)"
            )
        else:
            print(f"[package_arxiv] {res['key']}: {comp['pages']}p ({comp['pdf_bytes']:,}B) | double-blind PDF compiled")


if __name__ == "__main__":
    main()
