#!/usr/bin/env python3
"""End-to-End Verifier for the Publication-Grade LaTeX Preprint (Gates 1-5).

Verifies:
  Gate 1: 10/10 canonical SHA-256 archive manifests (982 locked files) intact
  Gate 2: Pre-release Markdown cleanups (0 file:// URLs, v1.1 callout, README links)
  Gate 3: Programmatic JSON-to-LaTeX macro parity (0 drift), 100% ASCII safety, BibTeX bijection
  Gate 4: Clean pdflatex + bibtex compile (>=15 pages, 0 errors, 0 undef refs/cites, 0 overfull > 8pt)
  Gate 5: Isolated standalone round-trip compile of paper/arxiv_submission.tar.gz
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_paper_assets  # noqa: E402
import package_arxiv  # noqa: E402
from neural_mri.wave3_archives import verify_all_15_archives  # noqa: E402

PAPER_DIR = ROOT / "paper"

CANONICAL_10_MANIFESTS = [
    "artifacts/primary_4b_v2_1/archive_before.sha256",
    "artifacts/primary_4b_v2_2_frozen/archive_v2_1.sha256",
    "artifacts/primary_4b_v2_3_final/archive_v2_2_frozen.sha256",
    "artifacts/telescope_4b/archive_v2_3_final.sha256",
    "artifacts/distill_4b/archive_telescope_4b.sha256",
    "artifacts/traj_distill_4b/archive_distill_4b.sha256",
    "artifacts/belief_kinematics/archive_traj_distill_4b.sha256",
    "artifacts/belief_kinematics_platonic_test/archive_belief_kinematics.sha256",
    "artifacts/synthesis_release/archive_platonic_test.sha256",
    "artifacts/system_atlas_v1_1/archive_system_atlas_v1.sha256",
]


def verify_10_archives(root: Path = ROOT) -> dict[str, Any]:
    checked = 0
    failures: list[str] = []
    per_manifest: dict[str, int] = {}
    for rel in CANONICAL_10_MANIFESTS:
        mp = root / rel
        if not mp.is_file():
            failures.append(f"MISSING_MANIFEST:{rel}")
            continue
        cnt = 0
        for line in mp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            expected, target_rel = parts[0], parts[1].lstrip("*")
            cnt += 1
            checked += 1
            tp = root / target_rel
            if not tp.is_file():
                failures.append(f"MISSING_FILE:{target_rel}")
            else:
                actual = hashlib.sha256(tp.read_bytes()).hexdigest()
                if actual != expected:
                    failures.append(f"SHA_MISMATCH:{target_rel}")
        per_manifest[rel] = cnt
    return {
        "manifests_verified": len(CANONICAL_10_MANIFESTS),
        "total_files": checked,
        "failures": failures,
        "all_intact": len(failures) == 0 and checked == 982,
        "per_manifest": per_manifest,
    }


def verify_markdown_cleanups(root: Path = ROOT) -> dict[str, Any]:
    file_url_hits: dict[str, list[str]] = {}
    for md in sorted(root.glob("*.md")):
        txt = md.read_text(encoding="utf-8")
        hits = re.findall(r"file://[^\s)\]>]+", txt)
        if hits:
            file_url_hits[md.name] = hits

    enc_txt = (root / "ENCYCLOPEDIA_SYSTEM_MECHANICS.md").read_text(encoding="utf-8")
    has_v11_pointer = (
        "RESULTS_PERIODIC_TABLE_V1_1.md" in enc_txt
        and "score_conjugate_remedy" in enc_txt
        and "56.25%" in enc_txt
    )

    readme_txt = (root / "README.md").read_text(encoding="utf-8")
    has_readme_links = "paper/main.tex" in readme_txt and "paper/main.pdf" in readme_txt

    passed = (len(file_url_hits) == 0) and has_v11_pointer and has_readme_links
    return {
        "passed": passed,
        "root_md_file_url_hits": file_url_hits,
        "encyclopedia_v1_1_pointer": has_v11_pointer,
        "readme_preprint_links": has_readme_links,
    }


def parse_macros_tex(path: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    for line in path.read_text(encoding="ascii").splitlines():
        m = re.match(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", line.strip())
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def verify_macros_ascii_and_bibtex(root: Path = ROOT) -> dict[str, Any]:
    paper_dir = root / "paper"
    expected_macros = build_paper_assets.compute_metric_macros(root)
    actual_macros = parse_macros_tex(paper_dir / "macros_metrics.tex")

    missing = sorted(set(expected_macros) - set(actual_macros))
    extra = sorted(set(actual_macros) - set(expected_macros))
    mismatches = {
        k: {"expected": expected_macros[k], "actual": actual_macros[k]}
        for k in sorted(set(expected_macros) & set(actual_macros))
        if expected_macros[k] != actual_macros[k]
    }

    # Check 100% ASCII across paper/**/*.tex and paper/references.bib
    non_ascii_files: dict[str, list[int]] = {}
    tex_and_bib = sorted(list(paper_dir.glob("*.tex")) + list((paper_dir / "sections").glob("*.tex")) + [paper_dir / "references.bib"])
    for fp in tex_and_bib:
        raw = fp.read_bytes()
        bad_lines = [i + 1 for i, ln in enumerate(raw.splitlines()) if not ln.isascii()]
        if bad_lines:
            non_ascii_files[str(fp.relative_to(root))] = bad_lines

    # BibTeX bijection
    bib_txt = (paper_dir / "references.bib").read_text(encoding="ascii")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    cited_keys: set[str] = set()
    for tf in list(paper_dir.glob("*.tex")) + list((paper_dir / "sections").glob("*.tex")):
        txt = tf.read_text(encoding="ascii")
        for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", txt):
            for key in m.group(1).split(","):
                k = key.strip()
                if k:
                    cited_keys.add(k)
    unused_bib = sorted(bib_keys - cited_keys)
    undefined_cites = sorted(cited_keys - bib_keys)

    # Check rendered abstract word count <= 250
    abs_txt = (paper_dir / "sections" / "00_abstract.tex").read_text(encoding="ascii")
    abs_txt = re.sub(r"\\begin\{abstract\}|\\end\{abstract\}", "", abs_txt)
    for k, v in actual_macros.items():
        abs_txt = re.sub(rf"\\{k}\b", v, abs_txt)
    abs_txt = re.sub(r"\\(?:code|emph|SO)\{([^}]*)\}", r"\1", abs_txt)
    abs_txt = re.sub(r"\\times|\\to|\\mu|\\kappa|\\,|\\ ", " ", abs_txt)
    abs_txt = re.sub(r"[~$]", " ", abs_txt)
    abstract_words = len(abs_txt.split())

    passed = (
        not missing
        and not extra
        and not mismatches
        and not non_ascii_files
        and not unused_bib
        and not undefined_cites
        and abstract_words <= 250
    )
    return {
        "passed": passed,
        "macro_count": len(actual_macros),
        "macro_missing": missing,
        "macro_extra": extra,
        "macro_mismatches": mismatches,
        "non_ascii_files": non_ascii_files,
        "bib_entries": len(bib_keys),
        "unused_bib_keys": unused_bib,
        "undefined_cite_keys": undefined_cites,
        "abstract_words": abstract_words,
    }


def verify_pdf_and_logs(root: Path = ROOT) -> dict[str, Any]:
    paper_dir = root / "paper"
    comp = package_arxiv.compile_paper(paper_dir)

    pdf_path = paper_dir / "main.pdf"
    pdf_valid = pdf_path.is_file() and pdf_path.read_bytes().startswith(b"%PDF-")

    fig_checks: dict[str, dict[str, Any]] = {}
    all_figs_valid = True
    for fname in package_arxiv.FIGURE_FILES:
        fp = paper_dir / "figures" / fname
        ok = fp.is_file() and fp.stat().st_size > 10_000 and fp.read_bytes().startswith(b"%PDF-")
        fig_checks[fname] = {"exists_and_pdf": ok, "bytes": fp.stat().st_size if fp.is_file() else 0}
        if not ok:
            all_figs_valid = False

    log_txt = (paper_dir / "main.log").read_text(encoding="latin-1")
    blg_txt = (paper_dir / "main.blg").read_text(encoding="latin-1")

    latex_errors = [ln for ln in log_txt.splitlines() if ln.startswith("! ")]
    undef_refs = re.findall(r"Reference `[^']+' on page \d+ undefined|There were undefined references", log_txt)
    undef_cites = re.findall(r"Citation `[^']+' on page \d+ undefined|There were undefined citations", log_txt)
    bib_issues = [ln for ln in blg_txt.splitlines() if "Warning" in ln or "error" in ln.lower()]
    overfull_gt8 = [
        float(om.group(1))
        for ln in log_txt.splitlines()
        if (om := re.search(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", ln)) and float(om.group(1)) > 8.0
    ]

    passed = (
        pdf_valid
        and all_figs_valid
        and comp["pages"] >= 15
        and len(latex_errors) == 0
        and len(undef_refs) == 0
        and len(undef_cites) == 0
        and len(bib_issues) == 0
        and len(overfull_gt8) == 0
    )
    return {
        "passed": passed,
        "pages": comp["pages"],
        "pdf_bytes": comp["pdf_bytes"],
        "pdf_valid_header": pdf_valid,
        "figures": fig_checks,
        "latex_errors": latex_errors,
        "undefined_refs": undef_refs,
        "undefined_cites": undef_cites,
        "bibtex_warnings_or_errors": bib_issues,
        "overfull_gt_8pt": overfull_gt8,
    }


def main() -> None:
    t0 = time.perf_counter()
    g1 = verify_10_archives(ROOT)
    g1_15 = verify_all_15_archives(ROOT, full_hash=True)
    g2 = verify_markdown_cleanups(ROOT)
    g3 = verify_macros_ascii_and_bibtex(ROOT)
    g4 = verify_pdf_and_logs(ROOT)
    bnd = package_arxiv.build_arxiv_bundle(PAPER_DIR, PAPER_DIR / "arxiv_submission.tar.gz")
    g5 = package_arxiv.roundtrip_compile_bundle(PAPER_DIR / "arxiv_submission.tar.gz")
    g1_post = verify_10_archives(ROOT)
    g1_15_post = verify_all_15_archives(ROOT, full_hash=True)

    all_passed = bool(
        g1["all_intact"]
        and g1_post["all_intact"]
        and g1_15["all_intact"]
        and g1_15_post["all_intact"]
        and g1_15_post["manifests_verified"] == 15
        and g2["passed"]
        and g3["passed"]
        and g4["passed"]
        and g5["passed"]
        and g5["pages"] == g4["pages"]
    )
    report = {
        "all_passed": all_passed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gate1_archives_pre": {k: g1[k] for k in ("manifests_verified", "total_files", "all_intact", "failures")},
        "gate1_archives_post": {k: g1_post[k] for k in ("manifests_verified", "total_files", "all_intact", "failures")},
        "gate1_archives_15_pre": {k: g1_15[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate1_archives_15_post": {k: g1_15_post[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate2_markdown_cleanups": g2,
        "gate3_macros_ascii_bibtex": g3,
        "gate4_pdf_typography": g4,
        "gate5_arxiv_roundtrip": {**g5, "bundle_bytes": bnd["bundle_bytes"], "members": bnd["members"]},
    }
    out_json = PAPER_DIR / "preprint_verification.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[verify_latex_preprint] Gate 1 (10/10 Legacy & 15/15 Unified Archives, "
        f"{g1_15_post['total_files_verified']} files): "
        f"{'PASS' if (g1_post['all_intact'] and g1_15_post['all_intact']) else 'FAIL'}"
    )
    print(f"[verify_latex_preprint] Gate 2 (Markdown Cleanups):        {'PASS' if g2['passed'] else 'FAIL'}")
    print(
        f"[verify_latex_preprint] Gate 3 (Macros={g3['macro_count']}, ASCII, BibTeX={g3['bib_entries']}, Abs={g3['abstract_words']}w): "
        f"{'PASS' if g3['passed'] else 'FAIL'}"
    )
    print(
        f"[verify_latex_preprint] Gate 4 (PDF={g4['pages']}p, 0 err/undef/overfull>8pt): "
        f"{'PASS' if g4['passed'] else 'FAIL'}"
    )
    print(
        f"[verify_latex_preprint] Gate 5 (arXiv Bundle Round-Trip={g5['pages']}p, {bnd['bundle_bytes']:,}B): "
        f"{'PASS' if g5['passed'] else 'FAIL'}"
    )
    print(f"[verify_latex_preprint] Overall: {'ALL PASSED' if all_passed else 'FAILED'} in {report['elapsed_seconds']}s -> {out_json}")
    if not all_passed:
        print(json.dumps(report, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
