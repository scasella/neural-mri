#!/usr/bin/env python3
"""End-to-End Verifier for the Wave 5 Three-Manuscript Publication Suite (Gates 1-5).

Verifies:
  Gate 1: 10/10 (982), 15/15, 16/16, and 17/17 unified SHA-256 archive manifests intact pre & post
  Gate 2: Repository Markdown cleanups (0 file:// URLs, v1.1 callout, README links to all 3 papers)
  Gate 3: Programmatic JSON-to-LaTeX macro parity (0 drift), 100% ASCII safety across all 3 papers,
          exact BibTeX bijection (0 unused / 0 undefined) and <= 250-word abstract on all 3 papers
  Gate 4: Clean pdflatex + bibtex compile for Master Monograph + 2 standalone venue papers
          (0 errors, 0 undef refs/cites, 0 BibTeX warnings, 0 overfull > 8pt, all 10 fig PDFs valid)
  Gate 5: Isolated standalone /tmp round-trip compile of all 3 arXiv .tar.gz bundles
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import tarfile
import time
import zlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_paper_assets  # noqa: E402
import package_arxiv  # noqa: E402
from neural_mri.wave3_archives import (  # noqa: E402
    verify_all_15_archives,
    verify_all_16_archives,
    verify_all_17_archives,
    verify_all_18_archives,
    verify_all_19_archives,
)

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
    md_files = sorted(
        list(root.glob("*.md"))
        + list((root / "paper").rglob("*.md"))
        + list((root / "artifacts" / "wave5_publication").glob("*.md"))
        + list((root / "artifacts" / "wave6_bio_validation").rglob("*.md"))
        + list((root / "artifacts" / "wave6_search_cot").rglob("*.md"))
    )
    for md in md_files:
        txt = md.read_text(encoding="utf-8")
        hits = re.findall(r"file://[^\s)\]>]+", txt)
        if hits:
            file_url_hits[str(md.relative_to(root))] = hits

    docs_dir = root / "docs"
    if docs_dir.is_dir():
        for fp in sorted(docs_dir.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in {".html", ".css", ".js", ".json", ".md", ".svg"}:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                hits = re.findall(r"file://[^\s)\]>'\"]+", txt)
                if hits:
                    file_url_hits[str(fp.relative_to(root))] = hits

    enc_txt = (root / "ENCYCLOPEDIA_SYSTEM_MECHANICS.md").read_text(encoding="utf-8")
    has_v11_pointer = (
        "RESULTS_PERIODIC_TABLE_V1_1.md" in enc_txt
        and "score_conjugate_remedy" in enc_txt
        and "56.25%" in enc_txt
    )

    readme_txt = (root / "README.md").read_text(encoding="utf-8")
    has_readme_links = (
        "paper/main.tex" in readme_txt
        and "paper/main.pdf" in readme_txt
        and "paper/venue_ml_geometry/ml_geometry_main.pdf" in readme_txt
        and "paper/venue_ml_geometry/ml_geometry_anonymous.pdf" in readme_txt
        and "paper/venue_compbio_cellgemma/cellgemma_mri_main.pdf" in readme_txt
        and "https://scasella.github.io/neural-mri/" in readme_txt
        and "platonic_mri" in readme_txt
    )

    passed = (len(file_url_hits) == 0) and has_v11_pointer and has_readme_links
    return {
        "passed": passed,
        "md_files_checked": len(md_files),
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


def _count_rendered_abstract_words(abs_path: Path, macros: dict[str, str]) -> int:
    abs_txt = abs_path.read_text(encoding="ascii")
    abs_txt = re.sub(r"\\begin\{abstract\}|\\end\{abstract\}", "", abs_txt)
    for k, v in macros.items():
        abs_txt = re.sub(rf"\\{k}\b", v, abs_txt)
    abs_txt = re.sub(r"\\(?:code|emph|SO|textbf|mathrm|mathcal)\{([^}]*)\}", r"\1", abs_txt)
    abs_txt = re.sub(r"\\times|\\to|\\mu|\\kappa|\\rho|\\Delta|\\,|\\ |\\chi", " ", abs_txt)
    abs_txt = re.sub(r"[~$]", " ", abs_txt)
    return len(abs_txt.split())


def _count_rendered_abstract_plain_chars(abs_path: Path, macros: dict[str, str]) -> int:
    txt = abs_path.read_text(encoding="ascii")
    txt = re.sub(r"\\begin\{abstract\}|\\end\{abstract\}", "", txt)
    for k, v in macros.items():
        txt = re.sub(rf"\\{k}\b", v, txt)
    txt = re.sub(r"\\(?:code|emph|SO|textbf|mathrm|mathcal)\{([^}]*)\}", r"\1", txt)
    txt = txt.replace(r"\%", "%").replace(r"\#", "#").replace(r"\,", " ").replace(r"\ ", " ").replace("~", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    return len(txt)


def _check_tarball_deidentification(
    bundle_path: Path,
    forbidden_terms: tuple[str, ...] = ("casella", "scasella", "sjcasella"),
) -> dict[str, Any]:
    """Audit every extracted member of an anonymous source bundle for identifying leaks."""
    counts = {term: 0 for term in forbidden_terms}
    members_checked: list[str] = []
    has_pdfoutput_line1 = False
    with tarfile.open(bundle_path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            members_checked.append(member.name)
            fh = tar.extractfile(member)
            if fh is None:
                continue
            raw = fh.read()
            if member.name == "main.tex":
                first_line = raw.decode("ascii", errors="ignore").splitlines()[0].strip() if raw else ""
                has_pdfoutput_line1 = (first_line == "\\pdfoutput=1")
            if member.name.lower().endswith(".pdf"):
                # Scan raw bytes + decompressed streams of figure PDFs
                parts = [raw.decode("latin-1", errors="ignore")]
                for st in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
                    try:
                        parts.append(zlib.decompress(st).decode("latin-1", errors="ignore"))
                    except Exception:
                        continue
                blob = "\n".join(parts).lower()
            else:
                blob = raw.decode("latin-1", errors="ignore").lower()
            for term in forbidden_terms:
                counts[term] += blob.count(term.lower())
    return {
        "deidentified": all(v == 0 for v in counts.values()) and has_pdfoutput_line1,
        "has_pdfoutput_line1": has_pdfoutput_line1,
        "leak_counts": counts,
        "members_checked": members_checked,
    }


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

    # Check 100% ASCII across ALL paper/**/*.tex and paper/**/*.bib
    non_ascii_files: dict[str, list[int]] = {}
    tex_and_bib = sorted(list(paper_dir.rglob("*.tex")) + list(paper_dir.rglob("*.bib")))
    for fp in tex_and_bib:
        raw = fp.read_bytes()
        bad_lines = [i + 1 for i, ln in enumerate(raw.splitlines()) if not ln.isascii()]
        if bad_lines:
            non_ascii_files[str(fp.relative_to(root))] = bad_lines

    # Check BibTeX bijection & <= 250-word abstract independently for all 3 manuscripts
    per_manuscript: dict[str, Any] = {}
    all_ms_ok = True
    for spec in package_arxiv.MANUSCRIPT_SPECS:
        mdir: Path = spec["dir"]
        key: str = spec["key"]
        bib_txt = (mdir / "references.bib").read_text(encoding="ascii")
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
        cited_keys: set[str] = set()
        for tf in list(mdir.glob("*.tex")) + list((mdir / "sections").glob("*.tex")):
            txt = tf.read_text(encoding="ascii")
            for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", txt):
                for ck in m.group(1).split(","):
                    ck_s = ck.strip()
                    if ck_s:
                        cited_keys.add(ck_s)
        unused_bib = sorted(bib_keys - cited_keys)
        undefined_cites = sorted(cited_keys - bib_keys)
        abs_words = _count_rendered_abstract_words(mdir / "sections" / "00_abstract.tex", actual_macros)
        abs_chars = _count_rendered_abstract_plain_chars(mdir / "sections" / "00_abstract.tex", actual_macros)
        ok_ms = (not unused_bib) and (not undefined_cites) and (abs_words <= 250) and (abs_chars < 1920)
        if not ok_ms:
            all_ms_ok = False
        per_manuscript[key] = {
            "passed": ok_ms,
            "bib_entries": len(bib_keys),
            "unused_bib_keys": unused_bib,
            "undefined_cite_keys": undefined_cites,
            "abstract_words": abs_words,
            "abstract_plain_chars": abs_chars,
        }

    # Verify anonymous bibliography bijection as well when present
    anon_bib_path = paper_dir / "venue_ml_geometry" / "references_anonymous.bib"
    if anon_bib_path.is_file():
        abib_txt = anon_bib_path.read_text(encoding="ascii")
        abib_keys = set(re.findall(r"@\w+\{([^,\s]+),", abib_txt))
        acited: set[str] = set()
        mdir_a = paper_dir / "venue_ml_geometry"
        for tf in list(mdir_a.glob("*.tex")) + list((mdir_a / "sections").glob("*.tex")):
            txt = re.sub(r"\\ifanonymous(.*?)\\else(.*?)\\fi", r"\1", tf.read_text(encoding="ascii"), flags=re.DOTALL)
            for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", txt):
                for ck in m.group(1).split(","):
                    if ck.strip():
                        acited.add(ck.strip())
        a_unused = sorted(abib_keys - acited)
        a_undef = sorted(acited - abib_keys)
        a_casella = sorted(k for k in abib_keys if k.lower().startswith("casella"))
        a_ok = (not a_unused) and (not a_undef) and (not a_casella)
        if not a_ok:
            all_ms_ok = False
        per_manuscript["venue_ml_geometry_anonymous_bib"] = {
            "passed": a_ok,
            "bib_entries": len(abib_keys),
            "unused_bib_keys": a_unused,
            "undefined_cite_keys": a_undef,
            "casella_keys": a_casella,
        }

    master_ms = per_manuscript["master_monograph"]
    passed = (
        not missing
        and not extra
        and not mismatches
        and not non_ascii_files
        and all_ms_ok
    )
    return {
        "passed": passed,
        "macro_count": len(actual_macros),
        "macro_missing": missing,
        "macro_extra": extra,
        "macro_mismatches": mismatches,
        "non_ascii_files": non_ascii_files,
        "bib_entries": master_ms["bib_entries"],
        "unused_bib_keys": master_ms["unused_bib_keys"],
        "undefined_cite_keys": master_ms["undefined_cite_keys"],
        "abstract_words": master_ms["abstract_words"],
        "per_manuscript": per_manuscript,
    }


def _extract_pdf_searchable_text(pdf_path: Path) -> str:
    """Extract raw PDF bytes, UTF-16BE /Info metadata, and decompressed TJ-dekerned PDF text."""
    raw = pdf_path.read_bytes()
    parts = [raw.decode("latin-1", errors="ignore")]

    def _unescape(m: re.Match[bytes]) -> str:
        s = m.group(1)
        b = re.sub(rb"\\([0-7]{3})", lambda x: bytes([int(x.group(1), 8)]), s)
        b = b.replace(rb"\(", b"(").replace(rb"\)", b")").replace(rb"\\", b"\\")
        if b.startswith(b"\xfe\xff"):
            return b[2:].decode("utf-16-be", errors="ignore")
        return b.decode("latin-1", errors="ignore")

    for m in re.finditer(rb"/(?:Author|Title|Subject|Keywords|Creator)\s*\(((?:\\.|[^\\)])*)\)", raw):
        parts.append(_unescape(m))
    for st in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
        try:
            dec = zlib.decompress(st).decode("latin-1", errors="ignore")
        except Exception:
            continue
        parts.append(dec)
        for tj in re.findall(r"\[([^\]]+)\]\s*TJ", dec):
            segs = re.findall(r"\(((?:\\.|[^\\)])*)\)", tj)
            parts.append("".join(segs))
    return "\n".join(parts).lower()


def _check_pdf_deidentification(
    pdf_path: Path,
    forbidden_terms: tuple[str, ...] = ("casella", "scasella", "sjcasella"),
) -> dict[str, Any]:
    """Scan raw PDF bytes, UTF-16BE metadata, and decompressed TJ-dekerned streams for author leaks."""
    blob = _extract_pdf_searchable_text(pdf_path)
    counts = {term: blob.count(term.lower()) for term in forbidden_terms}
    return {
        "deidentified": all(v == 0 for v in counts.values()) and ("anonymous author" in blob),
        "leak_counts": counts,
        "has_anonymous_author_marker": ("anonymous author" in blob),
    }


def _verify_single_pdf(
    mdir: Path,
    stem: str,
    min_pages: int,
    max_pages: int,
    *,
    main_body_max_pages: int | None = None,
    check_anonymous: bool = False,
) -> dict[str, Any]:
    comp = package_arxiv.compile_paper(mdir, stem=stem)
    pdf_path = mdir / f"{stem}.pdf"
    pdf_valid = pdf_path.is_file() and pdf_path.read_bytes().startswith(b"%PDF-")

    log_txt = (mdir / f"{stem}.log").read_text(encoding="latin-1")
    blg_txt = (mdir / f"{stem}.blg").read_text(encoding="latin-1")
    aux_txt = (mdir / f"{stem}.aux").read_text(encoding="latin-1")

    latex_errors = [ln for ln in log_txt.splitlines() if ln.startswith("! ")]
    undef_refs = re.findall(r"Reference `[^']+' on page \d+ undefined|There were undefined references", log_txt)
    undef_cites = re.findall(r"Citation `[^']+' on page \d+ undefined|There were undefined citations", log_txt)
    bib_issues = [ln for ln in blg_txt.splitlines() if "Warning" in ln or "error" in ln.lower()]
    overfull_gt8 = [
        float(om.group(1))
        for ln in log_txt.splitlines()
        if (om := re.search(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", ln)) and float(om.group(1)) > 8.0
    ]

    main_body_end_page: int | None = None
    main_body_ok = True
    if main_body_max_pages is not None:
        mb = re.search(r"\\newlabel\{sec:end_of_main_body\}\{\{[^}]*\}\{(\d+)\}", aux_txt)
        if mb:
            main_body_end_page = int(mb.group(1))
            main_body_ok = 1 <= main_body_end_page <= int(main_body_max_pages)
        else:
            main_body_ok = False

    anon_check: dict[str, Any] | None = None
    anon_ok = True
    if check_anonymous:
        anon_check = _check_pdf_deidentification(pdf_path)
        anon_ok = bool(anon_check["deidentified"])

    passed = (
        pdf_valid
        and (min_pages <= comp["pages"] <= max_pages)
        and len(latex_errors) == 0
        and len(undef_refs) == 0
        and len(undef_cites) == 0
        and len(bib_issues) == 0
        and len(overfull_gt8) == 0
        and main_body_ok
        and anon_ok
    )
    out: dict[str, Any] = {
        "passed": passed,
        "stem": stem,
        "pages": comp["pages"],
        "pdf_bytes": comp["pdf_bytes"],
        "pdf_valid_header": pdf_valid,
        "latex_errors": latex_errors,
        "undefined_refs": undef_refs,
        "undefined_cites": undef_cites,
        "bibtex_warnings_or_errors": bib_issues,
        "overfull_gt_8pt": overfull_gt8,
    }
    if main_body_max_pages is not None:
        out["main_body_end_page"] = main_body_end_page
        out["main_body_max_pages"] = int(main_body_max_pages)
        out["main_body_page_cap_ok"] = main_body_ok
    if anon_check is not None:
        out["double_blind_check"] = anon_check
    return out


def verify_pdf_and_logs(root: Path = ROOT) -> dict[str, Any]:
    paper_dir = root / "paper"

    fig_checks: dict[str, dict[str, Any]] = {}
    all_figs_valid = True
    for fname in package_arxiv.FIGURE_FILES:
        fp = paper_dir / "figures" / fname
        ok = fp.is_file() and fp.stat().st_size > 10_000 and fp.read_bytes().startswith(b"%PDF-")
        fig_checks[fname] = {"exists_and_pdf": ok, "bytes": fp.stat().st_size if fp.is_file() else 0}
        if not ok:
            all_figs_valid = False

    per_ms: dict[str, Any] = {}
    all_ms_ok = True
    for spec in package_arxiv.MANUSCRIPT_SPECS:
        res = _verify_single_pdf(
            spec["dir"],
            spec["stem"],
            spec["min_pages"],
            spec["max_pages"],
            main_body_max_pages=spec.get("main_body_max_pages"),
            check_anonymous=False,
        )
        per_ms[spec["key"]] = res
        if not res["passed"]:
            all_ms_ok = False

    anon_spec = package_arxiv.ANONYMOUS_MANUSCRIPT_SPEC
    anon_res = _verify_single_pdf(
        anon_spec["dir"],
        anon_spec["stem"],
        anon_spec["min_pages"],
        anon_spec["max_pages"],
        main_body_max_pages=anon_spec.get("main_body_max_pages"),
        check_anonymous=True,
    )
    per_ms[anon_spec["key"]] = anon_res
    if not anon_res["passed"]:
        all_ms_ok = False

    master = per_ms["master_monograph"]
    return {
        "passed": all_figs_valid and all_ms_ok,
        "pages": master["pages"],
        "pdf_bytes": master["pdf_bytes"],
        "pdf_valid_header": master["pdf_valid_header"],
        "figures": fig_checks,
        "latex_errors": master["latex_errors"],
        "undefined_refs": master["undefined_refs"],
        "undefined_cites": master["undefined_cites"],
        "bibtex_warnings_or_errors": master["bibtex_warnings_or_errors"],
        "overfull_gt_8pt": master["overfull_gt_8pt"],
        "per_manuscript": per_ms,
    }


def main() -> None:
    t0 = time.perf_counter()
    assert shutil.disk_usage(ROOT).free >= 14 * (1024**3), "Need >= 14.0 GiB free disk at entry"
    g1 = verify_10_archives(ROOT)
    g1_15 = verify_all_15_archives(ROOT, full_hash=True)
    g1_16 = verify_all_16_archives(ROOT, full_hash=True)
    g1_17 = verify_all_17_archives(ROOT, full_hash=True)
    g1_18 = verify_all_18_archives(ROOT, full_hash=True)
    g1_19 = verify_all_19_archives(ROOT, full_hash=True)
    g2 = verify_markdown_cleanups(ROOT)
    g3 = verify_macros_ascii_and_bibtex(ROOT)
    g4 = verify_pdf_and_logs(ROOT)

    g5_per_ms: dict[str, Any] = {}
    g5_all_ok = True
    for spec in package_arxiv.MANUSCRIPT_SPECS:
        bnd = package_arxiv.build_arxiv_bundle(spec["dir"], spec["bundle"], stem=spec["stem"])
        rt = package_arxiv.roundtrip_compile_bundle(spec["bundle"])
        pages_match = rt["pages"] == g4["per_manuscript"][spec["key"]]["pages"]
        with tarfile.open(spec["bundle"], "r:gz") as _tf:
            _first_line = _tf.extractfile("main.tex").read().decode("ascii").splitlines()[0].strip()  # type: ignore[union-attr]
        pdfoutput_ok = (_first_line == "\\pdfoutput=1")
        ok = bool(rt["passed"] and pages_match and pdfoutput_ok)
        if not ok:
            g5_all_ok = False
        g5_per_ms[spec["key"]] = {
            **rt,
            "bundle_bytes": bnd["bundle_bytes"],
            "members": bnd["members"],
            "pages_match_gate4": pages_match,
            "has_pdfoutput_line1": pdfoutput_ok,
        }

    # Build & verify genuinely source-scrubbed anonymous_conference_bundle.tar.gz
    anon_spec = package_arxiv.ANONYMOUS_MANUSCRIPT_SPEC
    anon_bnd = package_arxiv.build_anonymous_conference_bundle(
        anon_spec["dir"], anon_spec["bundle"], stem=anon_spec["stem"]
    )
    anon_rt = package_arxiv.roundtrip_compile_bundle(anon_spec["bundle"])
    anon_tar_audit = _check_tarball_deidentification(anon_spec["bundle"])
    anon_pages_match = anon_rt["pages"] == g4["per_manuscript"][anon_spec["key"]]["pages"]
    anon_g5_ok = bool(anon_rt["passed"] and anon_pages_match and anon_tar_audit["deidentified"])
    if not anon_g5_ok:
        g5_all_ok = False
    g5_per_ms[anon_spec["key"]] = {
        **anon_rt,
        "bundle_bytes": anon_bnd["bundle_bytes"],
        "members": anon_bnd["members"],
        "pages_match_gate4": anon_pages_match,
        "tarball_deidentification": anon_tar_audit,
    }

    # Re-sync docs/papers/*.pdf with freshly verified PDFs via zero-PyTorch static exporter
    import export_static_observatory  # noqa: E402

    static_obs = export_static_observatory.export_static_observatory()

    g1_post = verify_10_archives(ROOT)
    g1_15_post = verify_all_15_archives(ROOT, full_hash=True)
    g1_16_post = verify_all_16_archives(ROOT, full_hash=True)
    g1_17_post = verify_all_17_archives(ROOT, full_hash=True)
    g1_18_post = verify_all_18_archives(ROOT, full_hash=True)
    g1_19_post = verify_all_19_archives(ROOT, full_hash=True)
    assert shutil.disk_usage(ROOT).free >= 14 * (1024**3), "Need >= 14.0 GiB free disk at exit"

    all_passed = bool(
        g1["all_intact"]
        and g1_post["all_intact"]
        and g1_15["all_intact"]
        and g1_15_post["all_intact"]
        and g1_15_post["manifests_verified"] == 15
        and g1_16["all_intact"]
        and g1_16_post["all_intact"]
        and g1_16_post["manifests_verified"] == 16
        and g1_17["all_intact"]
        and g1_17_post["all_intact"]
        and g1_17_post["manifests_verified"] == 17
        and g1_18["all_intact"]
        and g1_18_post["all_intact"]
        and g1_18_post["manifests_verified"] == 18
        and g1_19["all_intact"]
        and g1_19_post["all_intact"]
        and g1_19_post["manifests_verified"] == 19
        and g2["passed"]
        and g3["passed"]
        and g4["passed"]
        and g5_all_ok
        and static_obs["passed"]
    )
    master_g5 = g5_per_ms["master_monograph"]
    report = {
        "all_passed": all_passed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gate1_archives_pre": {k: g1[k] for k in ("manifests_verified", "total_files", "all_intact", "failures")},
        "gate1_archives_post": {k: g1_post[k] for k in ("manifests_verified", "total_files", "all_intact", "failures")},
        "gate1_archives_15_pre": {k: g1_15[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate1_archives_15_post": {k: g1_15_post[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate1_archives_16_pre": {k: g1_16[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate1_archives_16_post": {k: g1_16_post[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate1_archives_17_pre": {k: g1_17[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate1_archives_17_post": {k: g1_17_post[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate1_archives_18_pre": {k: g1_18[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate1_archives_18_post": {k: g1_18_post[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate1_archives_19_pre": {k: g1_19[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate1_archives_19_post": {k: g1_19_post[k] for k in ("manifests_verified", "total_files_verified", "all_intact", "errors")},
        "gate2_markdown_cleanups": g2,
        "gate3_macros_ascii_bibtex": g3,
        "gate4_pdf_typography": g4,
        "gate5_arxiv_roundtrip": {**master_g5, "per_manuscript": g5_per_ms},
        "static_observatory_sync": static_obs,
    }
    out_json = PAPER_DIR / "preprint_verification.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[verify_latex_preprint] Gate 1 (10/10 through 19/19 Archives, "
        f"{g1_19_post['total_files_verified']} files): "
        f"{'PASS' if (g1_post['all_intact'] and g1_19_post['all_intact']) else 'FAIL'}"
    )
    print(f"[verify_latex_preprint] Gate 2 (Markdown & Docs Cleanups): {'PASS' if g2['passed'] else 'FAIL'}")
    print(
        f"[verify_latex_preprint] Gate 3 (Macros={g3['macro_count']}, 100% ASCII, 3-Paper BibTeX & Abs): "
        f"{'PASS' if g3['passed'] else 'FAIL'}"
    )
    for mk, mv in g4["per_manuscript"].items():
        rtv = g5_per_ms.get(mk)
        mb_str = f" [main<=9: p.{mv['main_body_end_page']}]" if "main_body_end_page" in mv else ""
        anon_str = f" [anon_leaks={mv['double_blind_check']['leak_counts']}]" if "double_blind_check" in mv else ""
        if rtv is not None:
            print(
                f"[verify_latex_preprint]   {mk:28s}: Gate4={mv['pages']:2d}p{mb_str} ({'PASS' if mv['passed'] else 'FAIL'}) | "
                f"Gate5 arXiv={rtv['pages']:2d}p, {rtv['bundle_bytes']:,}B ({'PASS' if rtv['passed'] else 'FAIL'})"
            )
        else:
            print(
                f"[verify_latex_preprint]   {mk:28s}: Gate4={mv['pages']:2d}p{mb_str}{anon_str} ({'PASS' if mv['passed'] else 'FAIL'})"
            )
    print(
        f"[verify_latex_preprint] Static Observatory synced -> docs/ ({static_obs['total_mb']:.2f} MB, "
        f"{static_obs['n_files']} files, zero_torch={static_obs['zero_torch_verified']})"
    )
    print(f"[verify_latex_preprint] Overall: {'ALL PASSED' if all_passed else 'FAILED'} in {report['elapsed_seconds']}s -> {out_json}")
    if not all_passed:
        print(json.dumps(report, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
