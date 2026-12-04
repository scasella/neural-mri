# ML / Geometry Conference Submission Guide (`paper/venue_ml_geometry/`)

This directory contains the target-venue NeurIPS / ICML submission package for:

> **Platonic Geometry, Exterior Reasoning Bivectors, and Context-Bilinear Control Laws in Frozen Language Models**

## 1. Preprint / Camera-Ready vs. Double-Blind Compilation

Both builds share the exact same LaTeX sources (`ml_geometry_main.tex` + `sections/*.tex`) and programmatic metric macros (`../macros_metrics.tex`) with **zero** hardcoded metric drift:

1. **Camera-Ready / arXiv Preprint (`ml_geometry_main.pdf` + `arxiv_ml_geometry.tar.gz`):**
   - Displays full author attribution (**Stephen Casella**), GitHub repository (`https://github.com/scasella/neural-mri`), and live static Observatory (`https://scasella.github.io/neural-mri/`).
   - Build & bundle:
     ```bash
     .venv/bin/python scripts/package_arxiv.py
     ```
2. **Double-Blind Conference Review (`ml_geometry_anonymous.pdf`):**
   - Entry wrapper `ml_geometry_anonymous.tex` sets `\def\MakeAnonymous{1}` before `\input{ml_geometry_main}`.
   - Replaces author name, PDF `/Author` metadata, running header, and repository URLs with `"Anonymous Author(s)"` and `[anonymized repository and interactive observatory supplied in supplementary material]`.
   - Build & verify zero author leaks:
     ```bash
     .venv/bin/python scripts/verify_latex_preprint.py
     ```

## 2. Automated Conference Gate Verification

`scripts/verify_latex_preprint.py` programmatically enforces all conference formatting requirements on both `ml_geometry_main.pdf` and `ml_geometry_anonymous.pdf`:

- **Main Body Page Cap:** `\label{sec:end_of_main_body}` (Conclusion end, immediately prior to Impact Statement, References, Technical Appendices A--D, and the NeurIPS Paper Checklist) must land on **Page <= 9** in exact NeurIPS dimensions (`10pt`, `5.5 in x 9.0 in`).
- **Abstract Word Limit:** Rendered abstract <= 250 words.
- **Zero Hardcoded Drift:** 100% parity with `paper/macros_metrics.tex` generated directly from the `19/19` SHA-256 locked JSON artifacts (`1,082` files).
- **Double-Blind Integrity:** Text extraction, PDF metadata, and decompressed PDF streams of `ml_geometry_anonymous.pdf` contain literally **0** case-insensitive occurrences of `"casella"` or `"scasella"`.
- **Typographic Hygiene:** 0 LaTeX errors, 0 BibTeX warnings, exact 100% BibTeX citation bijection, and 0 overfull `\hbox > 8pt`.
