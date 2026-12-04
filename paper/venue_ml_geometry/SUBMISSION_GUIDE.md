# ML / Geometry Preprint & Conference Submission Guide (`paper/venue_ml_geometry/`)

This directory contains the standalone `arXiv cs.LG` (`cs.AI` cross-list) preprint and double-blind conference review package for:

> **Platonic Geometry, Exterior Reasoning Bivectors, and Context-Bilinear Control Laws in Frozen Language Models**  
> **Author:** Stephen Casella (Independent Researcher, `sjcasella@icloud.com`) — December 2026

## 1. Preprint (`arXiv`) vs. Double-Blind Conference Builds

Both builds share the same LaTeX sources (`ml_geometry_main.tex` + `sections/*.tex`) and programmatic metric macros (`../macros_metrics.tex`) with **zero** hardcoded metric drift:

1. **Named Preprint / arXiv Submission (`ml_geometry_main.pdf` + `arxiv_ml_geometry.tar.gz`):**
   - Displays full author attribution (**Stephen Casella**, Independent Researcher, `sjcasella@icloud.com`), GitHub repository (`https://github.com/scasella/neural-mri`), live static Observatory (`https://scasella.github.io/neural-mri/`), and companion CompBio preprint cross-reference.
   - `arxiv_ml_geometry.tar.gz` starts with `\pdfoutput=1`, flattens all `\input{...}` and figures into a single directory, and passes isolated `/tmp` `pdflatex` round-trip compilation.
   - Build & bundle:
     ```bash
     .venv/bin/python scripts/package_arxiv.py
     ```
2. **Double-Blind Conference Review (`ml_geometry_anonymous.pdf` + `anonymous_conference_bundle.tar.gz`):**
   - Entry wrapper `ml_geometry_anonymous.tex` sets `\def\MakeAnonymous{1}` before `\input{ml_geometry_main}`, replacing author name, email, PDF `/Author` metadata, running header, companion author citation, and repository URLs with `"Anonymous Author(s)"` and `[anonymized repository and interactive observatory supplied in supplementary material]`, and switching bibliography to `references_anonymous.bib` (zero `casella*` keys).
   - `anonymous_conference_bundle.tar.gz` is **genuinely source-scrubbed**: `scripts/package_arxiv.py` statically resolves every `\ifanonymous ... \else ... \fi` block in the flattened TeX so the `\else` branch (containing author name, email, and GitHub URLs) is completely deleted from `main.tex`, strips any `casella*` entry from `references.bib`, compiles a clean `main.bbl`, and verifies isolated `/tmp` round-trip compilation.
   - **Important Conference Formatting Note:** `ml_geometry_main.tex` uses an **approximate NeurIPS-proportioned preprint geometry** (`10pt`, `5.5 in x 9.0 in` single-column, main body currently `<= 9` pages). Before formal conference upload, swap the preamble layout to the target year's official conference `.sty` macro file (e.g., `neurips_2026.sty` or `icml2027.sty`) and follow venue-specific blinded supplementary-material rules.
   - Build & verify zero author leaks across both PDF and tarball sources:
     ```bash
     .venv/bin/python scripts/verify_latex_preprint.py
     ```

## 2. Automated Gate Verification

`scripts/verify_latex_preprint.py` programmatically enforces all publication and blinding checks on `ml_geometry_main.pdf`, `ml_geometry_anonymous.pdf`, `arxiv_ml_geometry.tar.gz`, and `anonymous_conference_bundle.tar.gz`:

- **Main Body Page Cap:** `\label{sec:end_of_main_body}` (Conclusion end, immediately prior to Impact & Reproducibility Statement, References, Technical Appendices A--D, and the NeurIPS Paper Checklist) must land on **Page <= 9** in approximate NeurIPS dimensions (`10pt`, `5.5 in x 9.0 in`).
- **Abstract Limits:** Rendered abstract `<= 250` words and `< 1,920` plain-text characters for arXiv compatibility.
- **Zero Hardcoded Drift:** 100% parity with `paper/macros_metrics.tex` generated directly from the `19/19` SHA-256 locked JSON artifacts (`1,082` local manifest paths).
- **Double-Blind Source & PDF Integrity:** PDF raw bytes, UTF-16BE `/Info` metadata, decompressed `TJ`-dekerned PDF streams of `ml_geometry_anonymous.pdf`, AND every extracted file inside `anonymous_conference_bundle.tar.gz` contain literally **0** case-insensitive occurrences of `"casella"`, `"scasella"`, or `"sjcasella"`.
- **Typographic Hygiene:** 0 LaTeX errors, 0 BibTeX warnings, exact 100% BibTeX citation bijection, 100% 7-bit ASCII, and 0 overfull `\hbox > 8pt`.
