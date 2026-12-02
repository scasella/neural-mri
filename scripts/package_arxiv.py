#!/usr/bin/env python3
"""Flattens the LaTeX preprint into a self-contained arXiv upload archive
(paper/arxiv_submission.tar.gz) and executes an isolated round-trip compilation
test inside a temporary directory outside the repository.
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
]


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
            target_path = base_dir / f"{target}.tex"
        else:
            target_path = base_dir / target
        if not target_path.is_file():
            raise FileNotFoundError(f"Missing \\input target: {target_path}")
        inlined = flatten_tex(target_path, base_dir)
        return f"% --- BEGIN INLINED: {target} ---\n{inlined.rstrip()}\n% --- END INLINED: {target} ---"

    flattened = re.sub(r"\\input\{([^}]+)\}", _repl, text)
    # Flatten figures/fig*.pdf -> fig*.pdf for zero-subdirectory arXiv bundle
    flattened = re.sub(r"figures/(fig[1-6]_[a-z0-9_]+\.pdf)", r"\1", flattened)
    return flattened


def compile_paper(paper_dir: Path = PAPER_DIR) -> dict[str, Any]:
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
            tail = (proc.stdout + "\n" + proc.stderr)[-2000:]
            raise RuntimeError(f"Command failed ({cmd}):\n{tail}")

    _run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"])
    _run([bibtex, "main"])
    _run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"])
    _run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"])

    log_txt = (paper_dir / "main.log").read_text(encoding="latin-1")
    m = re.search(r"Output written on main\.pdf \((\d+) pages, (\d+) bytes", log_txt)
    if not m:
        raise RuntimeError("Could not parse page count from paper/main.log")
    return {
        "pages": int(m.group(1)),
        "pdf_bytes": int(m.group(2)),
    }


def build_arxiv_bundle(paper_dir: Path = PAPER_DIR, out_tar: Path = BUNDLE_PATH) -> dict[str, Any]:
    """Build flattened self-contained paper/arxiv_submission.tar.gz."""
    entry_tex = paper_dir / "main.tex"
    bbl_path = paper_dir / "main.bbl"
    bib_path = paper_dir / "references.bib"
    if not bbl_path.is_file():
        compile_paper(paper_dir)

    flat_tex = flatten_tex(entry_tex, paper_dir)
    if not flat_tex.isascii():
        raise ValueError("Flattened main.tex contains non-ASCII characters!")
    if "\\input{" in flat_tex:
        raise ValueError("Unresolved \\input{} remains in flattened main.tex!")

    members: list[str] = []
    with tarfile.open(out_tar, "w:gz") as tar:
        # 1. Flattened main.tex
        tex_bytes = flat_tex.encode("ascii")
        ti = tarfile.TarInfo(name="main.tex")
        ti.size = len(tex_bytes)
        ti.mtime = 0
        tar.addfile(ti, io.BytesIO(tex_bytes))
        members.append("main.tex")

        # 2. Precompiled main.bbl & references.bib
        for src_path, arcname in [(bbl_path, "main.bbl"), (bib_path, "references.bib")]:
            data = src_path.read_bytes()
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mtime = 0
            tar.addfile(info, io.BytesIO(data))
            members.append(arcname)

        # 3. Flattened vector PDF figures
        for fname in FIGURE_FILES:
            src_fig = paper_dir / "figures" / fname
            if not src_fig.is_file():
                raise FileNotFoundError(f"Missing PDF figure: {src_fig}")
            data = src_fig.read_bytes()
            info = tarfile.TarInfo(name=fname)
            info.size = len(data)
            info.mtime = 0
            tar.addfile(info, io.BytesIO(data))
            members.append(fname)

    return {
        "bundle_path": str(out_tar),
        "bundle_bytes": out_tar.stat().st_size,
        "members": members,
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

        # Verify flat layout (0 subdirectories)
        subdirs = [p.name for p in tmp.iterdir() if p.is_dir()]
        if subdirs:
            raise RuntimeError(f"Expected flattened arXiv bundle with 0 subdirs, found: {subdirs}")

        # Compile twice without running bibtex (exactly as arXiv AutoTeX uses main.bbl)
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
                tail = (proc.stdout + "\n" + proc.stderr)[-2000:]
                raise RuntimeError(f"Standalone arXiv round-trip pass {pass_idx} failed:\n{tail}")

        log_txt = (tmp / "main.log").read_text(encoding="latin-1")
        pdf_path = tmp / "main.pdf"
        if not pdf_path.is_file() or pdf_path.stat().st_size < 50_000:
            raise RuntimeError("Round-trip compiled PDF missing or unexpectedly small")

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
                f"Standalone round-trip hygiene failed: undef_refs={undef_refs}, "
                f"undef_cites={undef_cites}, overfull_gt8={overfull_gt8}"
            )

        return {
            "passed": True,
            "pages": int(m.group(1)),
            "pdf_bytes": int(m.group(2)),
            "subdirs": subdirs,
            "undefined_refs": 0,
            "undefined_cites": 0,
            "overfull_gt_8pt": 0,
        }


def main() -> None:
    comp = compile_paper(PAPER_DIR)
    print(f"[package_arxiv] Compiled paper/main.pdf ({comp['pages']} pages, {comp['pdf_bytes']:,} bytes)")
    bnd = build_arxiv_bundle(PAPER_DIR, BUNDLE_PATH)
    print(
        f"[package_arxiv] Built {bnd['bundle_path']} ({bnd['bundle_bytes']:,} bytes, "
        f"{len(bnd['members'])} flat files, {bnd['flattened_tex_lines']} flattened TeX lines)"
    )
    rt = roundtrip_compile_bundle(BUNDLE_PATH)
    print(
        f"[package_arxiv] Isolated round-trip compile PASSED: {rt['pages']} pages, "
        f"{rt['pdf_bytes']:,} bytes, 0 subdirs, 0 undefined refs/cites, 0 overfull > 8pt."
    )


if __name__ == "__main__":
    main()
