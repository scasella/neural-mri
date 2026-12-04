#!/usr/bin/env python3
"""Wave 6A Phase 1: Zero-Bloat Orthogonal Human Functional Genomics Fetcher.

Streams four strictly model-independent human experimental atlases + Ensembl GRCh38
canonical promoter/exon DNA sequences directly in RAM with ZERO temporary raw CSVs
written to disk, ZERO PyTorch/transformers imports, >= 14.0 GiB disk guard, and
bit-for-bit 17/17 SHA-256 archive verification at entry and exit:

  1. HGNC Complete Set (chromosomal coordinates, arms, Ensembl, Entrez, UniProt)
  2. Broad DepMap Public 24Q4 (Model.csv, CRISPRGeneEffect.csv Chronos GLS-whitened
     & raw profiles + lineage dependency stats, OmicsExpressionProteinCodingGenesTPMLogp1.csv
     GLS-whitened focused panel + genome-wide top-128 SVD)
  3. Human Protein Atlas (experimental subcellular immunofluorescence locations &
     81-cell-type primary human single-cell RNA atlas)
  4. STRING v12 Experimental Physical Human PPIs (experiments > 0, sparse CSR)
  5. Ensembl REST GRCh38 canonical promoter (-50..+300 bp relative to TSS) &
     spliced exon-boundary cDNA sequences for all Protocol 1 & 2 targets/controls

Outputs under artifacts/wave6_bio_validation/:
  - orthogonal_fetch_provenance.json       (tracked, SHA-256 download hashes & stats)
  - wetlab_grch38_sequences.json           (tracked, < 250 KB authentic GRCh38 DNA)
  - orthogonal_human_atlases_cache.npz     (gitignored, <= 25 MB float16/CSR cache)
"""

from __future__ import annotations

import csv
import gc
import gzip
import hashlib
import io
import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

assert "torch" not in sys.modules, "Wave 6A fetcher MUST NOT import torch"
assert "transformers" not in sys.modules, "Wave 6A fetcher MUST NOT import transformers"

import certifi
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR  # noqa: E402
from neural_mri.wave3_archives import verify_all_17_archives  # noqa: E402
from neural_mri.wave4_discovery.cellgemma_ple_dark_atlas import (  # noqa: E402
    DARK_BROAD_RE,
)
from neural_mri.wave5_publication.dark_proteome_v2 import (  # noqa: E402
    build_16_nondark_pathways,
)
from neural_mri.wave6_bio_validation import (  # noqa: E402
    PROTOCOL1_GENETIC_DEP_GENES,
    WAVE6A_OUT_DIR,
    WETLAB_GRCH38_TARGET_GENES,
    assert_disk_headroom,
    save_json,
)

csv.field_size_limit(10_000_000)

HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
DEPMAP_24Q4_ARTICLE_URL = "https://api.figshare.com/v2/articles/27993248"
HPA_SUBCELL_URL = "https://www.proteinatlas.org/download/tsv/subcellular_location.tsv.zip"
HPA_SC_URL = "https://www.proteinatlas.org/download/tsv/rna_single_cell_type.tsv.zip"
STRING_INFO_URL = "https://stringdb-static.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz"
STRING_PHYS_URL = (
    "https://stringdb-static.org/download/protein.physical.links.detailed.v12.0/"
    "9606.protein.physical.links.detailed.v12.0.txt.gz"
)
ENSEMBL_REST = "https://rest.ensembl.org"

CANONICAL_ORGANELLE_TAGS: tuple[str, ...] = (
    "Mitochondria",
    "Nucleoplasm_Splicing_Speckles",
    "Vesicles_Lysosomes_Endosomes",
    "Golgi_ER_Secretory",
    "Mitotic_Spindle_Centrosome",
    "Plasma_Membrane",
    "Cytosol",
    "Nucleoli",
)

_HPA_TO_ORGANELLE: dict[str, str] = {
    "mitochondria": "Mitochondria",
    "nuclear speckles": "Nucleoplasm_Splicing_Speckles",
    "nucleoplasm": "Nucleoplasm_Splicing_Speckles",
    "lysosomes": "Vesicles_Lysosomes_Endosomes",
    "endosomes": "Vesicles_Lysosomes_Endosomes",
    "vesicles": "Vesicles_Lysosomes_Endosomes",
    "endoplasmic reticulum": "Golgi_ER_Secretory",
    "golgi apparatus": "Golgi_ER_Secretory",
    "mitotic spindle": "Mitotic_Spindle_Centrosome",
    "centrosome": "Mitotic_Spindle_Centrosome",
    "midbody": "Mitotic_Spindle_Centrosome",
    "cytokinetic bridge": "Mitotic_Spindle_Centrosome",
    "plasma membrane": "Plasma_Membrane",
    "cytosol": "Cytosol",
    "nucleoli": "Nucleoli",
    "nucleoli fibrillar center": "Nucleoli",
    "nucleoli rim": "Nucleoli",
}

_RELIABILITY_RANK = {"Enhanced": 4, "Supported": 3, "Approved": 2, "Uncertain": 1, "": 0}
_VALID_CHROMS = {str(i) for i in range(1, 23)} | {"X", "Y"}
_CHR_ARM_RE = re.compile(r"^([1-9]|1[0-9]|2[0-2]|X|Y)([pq])")
_CHR_ONLY_RE = re.compile(r"^([1-9]|1[0-9]|2[0-2]|X|Y)\b")
_DEPMAP_COL_RE = re.compile(r"^(.+?)\s*\((\d+)\)$")

_SSL_CTX = ssl.create_default_context(cafile=certifi.where())
_HEADERS = {"User-Agent": "NeuralMRI-Wave6A-BioValidation/1.0"}


def _http_get_bytes(url: str, *, timeout: int = 120, extra_headers: dict[str, str] | None = None) -> tuple[bytes, str]:
    headers = dict(_HEADERS)
    if extra_headers:
        headers.update(extra_headers)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=_SSL_CTX, timeout=timeout) as resp:
                data = resp.read()
            return data, hashlib.sha256(data).hexdigest()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else (1.5 * (attempt + 1))
                time.sleep(min(wait_s, 15.0))
                continue
            raise
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed HTTP GET: {url}")


def _parse_hgnc_location(loc: str, sym: str) -> tuple[str, str]:
    loc_s = (loc or "").strip()
    if sym.startswith("MT-") or loc_s.lower().startswith("mitochondria") or loc_s.upper() == "MT":
        return "MT", "MT"
    m = _CHR_ARM_RE.match(loc_s)
    if m:
        return m.group(1), f"{m.group(1)}{m.group(2)}"
    m2 = _CHR_ONLY_RE.match(loc_s)
    if m2:
        return m2.group(1), f"{m2.group(1)}cen"
    return "UNK", "UNK"


def fetch_hgnc_dictionary(gene_symbols: list[str]) -> dict[str, Any]:
    """Download HGNC complete set in RAM and map all 19,881 CellGemma genes."""
    print("[wave6a-fetch] 1/5 Downloading HGNC complete set dictionary...", flush=True)
    t0 = time.perf_counter()
    raw, sha = _http_get_bytes(HGNC_URL, timeout=120)
    text = raw.decode("utf-8", errors="replace")

    approved_by_sym: dict[str, dict[str, str]] = {}
    any_by_sym: dict[str, dict[str, str]] = {}
    prev_map: dict[str, list[dict[str, str]]] = {}
    alias_map: dict[str, list[dict[str, str]]] = {}

    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    n_rows = 0
    for row in reader:
        n_rows += 1
        sym = (row.get("symbol") or "").strip()
        if not sym:
            continue
        rec = {
            "symbol": sym,
            "status": (row.get("status") or "").strip(),
            "locus_group": (row.get("locus_group") or "").strip(),
            "location": (row.get("location") or "").strip(),
            "ensembl_gene_id": (row.get("ensembl_gene_id") or "").strip().split(".")[0],
            "entrez_id": (row.get("entrez_id") or "").strip(),
            "uniprot_ids": (row.get("uniprot_ids") or "").strip(),
            "prev_symbol": (row.get("prev_symbol") or "").strip(),
            "alias_symbol": (row.get("alias_symbol") or "").strip(),
        }
        su = sym.upper()
        if rec["status"] == "Approved":
            approved_by_sym[su] = rec
        if su not in any_by_sym:
            any_by_sym[su] = rec
        for ps in rec["prev_symbol"].split("|"):
            ps_u = ps.strip().strip('"').upper()
            if ps_u:
                prev_map.setdefault(ps_u, []).append(rec)
        for al in rec["alias_symbol"].split("|"):
            al_u = al.strip().strip('"').upper()
            if al_u:
                alias_map.setdefault(al_u, []).append(rec)

    def _pick_best(cands: list[dict[str, str]]) -> dict[str, str]:
        return sorted(
            cands,
            key=lambda r: (
                0 if r["status"] == "Approved" else 1,
                0 if r["locus_group"] == "protein-coding gene" else 1,
                0 if r["ensembl_gene_id"] else 1,
                r["symbol"],
            ),
        )[0]

    n_genes = len(gene_symbols)
    official_sym = np.empty(n_genes, dtype=object)
    chrom = np.empty(n_genes, dtype=object)
    chr_arm = np.empty(n_genes, dtype=object)
    location = np.empty(n_genes, dtype=object)
    ensembl_id = np.empty(n_genes, dtype=object)
    entrez_id = np.empty(n_genes, dtype=object)
    uniprot_id = np.empty(n_genes, dtype=object)

    sym_to_cg: dict[str, int] = {g: i for i, g in enumerate(gene_symbols)}
    entrez_to_cg: dict[str, int] = {}
    ensg_to_cg: dict[str, int] = {}
    n_exact = 0
    n_prev = 0
    n_alias = 0
    n_unmapped = 0

    for i, g in enumerate(gene_symbols):
        rec = approved_by_sym.get(g) or any_by_sym.get(g)
        if rec is not None:
            n_exact += 1
        elif g in prev_map:
            rec = _pick_best(prev_map[g])
            n_prev += 1
        elif g in alias_map:
            rec = _pick_best(alias_map[g])
            n_alias += 1
        else:
            n_unmapped += 1
            c_fb, a_fb = _parse_hgnc_location("", g)
            official_sym[i] = g
            chrom[i] = c_fb
            chr_arm[i] = a_fb
            location[i] = ""
            ensembl_id[i] = ""
            entrez_id[i] = ""
            uniprot_id[i] = ""
            continue

        c_val, a_val = _parse_hgnc_location(rec["location"], g)
        official_sym[i] = rec["symbol"]
        chrom[i] = c_val
        chr_arm[i] = a_val
        location[i] = rec["location"]
        ensembl_id[i] = rec["ensembl_gene_id"]
        entrez_id[i] = rec["entrez_id"]
        up_parts = [p.strip().strip('"') for p in rec["uniprot_ids"].split("|") if p.strip()]
        uniprot_id[i] = up_parts[0] if up_parts else ""

        # Populate fallback cross-database reverse maps (without clobbering canonical symbols)
        off_u = rec["symbol"].upper()
        if off_u not in sym_to_cg:
            sym_to_cg[off_u] = i
        if rec["entrez_id"] and rec["entrez_id"] not in entrez_to_cg:
            entrez_to_cg[rec["entrez_id"]] = i
        if rec["ensembl_gene_id"] and rec["ensembl_gene_id"] not in ensg_to_cg:
            ensg_to_cg[rec["ensembl_gene_id"]] = i
        for ps in rec["prev_symbol"].split("|"):
            ps_u = ps.strip().strip('"').upper()
            if ps_u and ps_u not in sym_to_cg:
                sym_to_cg[ps_u] = i

    n_valid_chr = int(sum(1 for c in chrom if c in _VALID_CHROMS or c == "MT"))
    n_chr19 = int(sum(1 for c in chrom if c == "19"))
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[wave6a-fetch]     HGNC mapped in {elapsed}s: exact={n_exact}, prev={n_prev}, alias={n_alias}, "
        f"unmapped={n_unmapped} | valid_chr={n_valid_chr}/{n_genes} (chr19={n_chr19}) | sha={sha[:12]}",
        flush=True,
    )
    assert n_valid_chr >= 19000, f"Too few HGNC chromosomes mapped: {n_valid_chr}"

    return {
        "provenance": {
            "source_url": HGNC_URL,
            "raw_download_sha256": sha,
            "raw_bytes": len(raw),
            "n_hgnc_rows": n_rows,
            "n_exact_mapped": n_exact,
            "n_prev_mapped": n_prev,
            "n_alias_mapped": n_alias,
            "n_unmapped": n_unmapped,
            "n_valid_chr": n_valid_chr,
            "n_chr19_genes": n_chr19,
            "elapsed_seconds": elapsed,
        },
        "official_symbol": np.array(official_sym.tolist(), dtype="<U32"),
        "chromosome": np.array(chrom.tolist(), dtype="<U8"),
        "chr_arm": np.array(chr_arm.tolist(), dtype="<U8"),
        "location": np.array(location.tolist(), dtype="<U32"),
        "ensembl_id": np.array(ensembl_id.tolist(), dtype="<U24"),
        "entrez_id": np.array(entrez_id.tolist(), dtype="<U16"),
        "uniprot_id": np.array(uniprot_id.tolist(), dtype="<U16"),
        "sym_to_cg": sym_to_cg,
        "entrez_to_cg": entrez_to_cg,
        "ensg_to_cg": ensg_to_cg,
    }


def _stream_depmap_matrix_in_ram(
    download_url: str,
    total_size: int,
    label: str,
    *,
    gene_symbols: list[str],
    sym_to_cg: dict[str, int],
    entrez_to_cg: dict[str, int],
    chunk_mb: int = 16,
    wave_size: int = 8,
) -> dict[str, Any]:
    """Stream a large DepMap CSV matrix directly into RAM via bounded parallel HTTP Range slices (0 B disk)."""
    t0 = time.perf_counter()
    chunk_sz = chunk_mb * 1024 * 1024
    ranges = [(s, min(s + chunk_sz - 1, total_size - 1)) for s in range(0, total_size, chunk_sz)]
    print(
        f"[wave6a-fetch]     Streaming {label} ({total_size / 1e6:.1f} MB) via {wave_size} parallel HTTP Range streams...",
        flush=True,
    )

    def _fetch_range(bounds: tuple[int, int]) -> bytes:
        s_b, e_b = bounds
        for attempt in range(5):
            try:
                req = urllib.request.Request(
                    download_url,
                    headers={**_HEADERS, "Range": f"bytes={s_b}-{e_b}"},
                )
                with urllib.request.urlopen(req, context=_SSL_CTX, timeout=90) as resp:
                    data = resp.read()
                if len(data) == (e_b - s_b + 1):
                    return data
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed range {s_b}-{e_b} for {label}")

    cg_exact = {g: i for i, g in enumerate(gene_symbols)}
    hasher = hashlib.sha256()
    buf = b""
    is_header = True
    col_indices: list[int] = []
    mapped_cg_indices: list[int] = []
    n_cols_total = 0
    model_ids: list[str] = []
    row_arrays: list[np.ndarray] = []
    total_bytes = 0

    def _process_line(line_bytes: bytes) -> None:
        nonlocal is_header, col_indices, mapped_cg_indices, n_cols_total
        if not line_bytes:
            return
        if is_header:
            is_header = False
            cols = line_bytes.decode("utf-8", errors="replace").rstrip("\r").split(",")
            n_cols_total = len(cols) - 1
            seen_cg: set[int] = set()
            for ci, raw_col in enumerate(cols[1:]):
                c_clean = raw_col.strip().strip('"')
                m = _DEPMAP_COL_RE.match(c_clean)
                if m:
                    sym_u = m.group(1).strip().upper()
                    ent = m.group(2).strip()
                else:
                    sym_u = c_clean.split(" ")[0].upper()
                    ent = ""
                gi = cg_exact.get(sym_u)
                if gi is None and ent:
                    gi = entrez_to_cg.get(ent)
                if gi is None:
                    gi = sym_to_cg.get(sym_u)
                if gi is not None and gi not in seen_cg:
                    seen_cg.add(gi)
                    col_indices.append(ci)
                    mapped_cg_indices.append(gi)
            return

        comma = line_bytes.find(b",")
        if comma <= 0:
            return
        mid = line_bytes[:comma].decode("utf-8", errors="replace").strip().strip('"')
        if not mid:
            return
        vals_str = line_bytes[comma + 1 :].decode("utf-8", errors="replace").rstrip("\r").split(",")
        if len(vals_str) < n_cols_total:
            vals_str.extend([""] * (n_cols_total - len(vals_str)))
        arr = np.empty(len(col_indices), dtype=np.float32)
        for k, ci in enumerate(col_indices):
            vs = vals_str[ci]
            if not vs or vs == "NA" or vs == "NaN":
                arr[k] = np.nan
            else:
                arr[k] = float(vs)
        model_ids.append(mid)
        row_arrays.append(arr)

    with ThreadPoolExecutor(max_workers=wave_size) as ex:
        for w0 in range(0, len(ranges), wave_size):
            batch = ranges[w0 : w0 + wave_size]
            chunks = list(ex.map(_fetch_range, batch))
            for chunk in chunks:
                hasher.update(chunk)
                total_bytes += len(chunk)
                buf += chunk
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    _process_line(buf[:nl])
                    buf = buf[nl + 1 :]
            print(
                f"[wave6a-fetch]       {label}: {total_bytes / 1e6:.1f}/{total_size / 1e6:.1f} MB "
                f"({len(model_ids)} lines, {len(mapped_cg_indices)} mapped genes, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    if buf.strip():
        _process_line(buf.strip())

    mat_lines_by_genes = np.vstack(row_arrays).astype(np.float32)  # (N_lines, N_mapped_genes)
    del row_arrays
    gc.collect()
    sha = hasher.hexdigest()
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[wave6a-fetch]     {label} complete in {elapsed}s | shape={mat_lines_by_genes.shape} | sha={sha[:12]}",
        flush=True,
    )
    return {
        "model_ids": model_ids,
        "cg_indices": np.array(mapped_cg_indices, dtype=np.int32),
        "matrix_lines_x_genes": mat_lines_by_genes,
        "raw_download_sha256": sha,
        "raw_bytes": total_bytes,
        "elapsed_seconds": elapsed,
    }


def _gls_whiten_genes_by_lines(X_genes_x_lines: np.ndarray, ridge_scale: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact row-normalized raw centered & Wainberg-2021 GLS-whitened profiles in RAM.

    Input: X_genes_x_lines (N_genes, N_lines), NaNs mean-imputed per gene before centering.
    Returns: (Z_raw_f64, Z_gls_f64) both row-L2-normalized of shape (N_genes, N_lines).
    """
    X = np.asarray(X_genes_x_lines, dtype=np.float64)
    # Impute NaNs with gene mean
    nan_mask = np.isnan(X)
    if np.any(nan_mask):
        gene_means = np.nanmean(X, axis=1, keepdims=True)
        gene_means = np.where(np.isnan(gene_means), 0.0, gene_means)
        X = np.where(nan_mask, gene_means, X)
    G = X - X.mean(axis=1, keepdims=True)
    n_genes, n_lines = G.shape

    raw_norms = np.linalg.norm(G, axis=1, keepdims=True)
    Z_raw = G / np.clip(raw_norms, 1e-12, None)

    Sigma = (G.T @ G) / float(max(n_genes, 1))
    lam = float(ridge_scale) * float(np.trace(Sigma)) / float(max(n_lines, 1))
    Sigma_reg = Sigma + lam * np.eye(n_lines, dtype=np.float64)
    evals, evecs = np.linalg.eigh(Sigma_reg)
    inv_sqrt = (evecs * (1.0 / np.sqrt(np.maximum(evals, 1e-12)))[None, :]) @ evecs.T
    G_gls = G @ inv_sqrt
    gls_norms = np.linalg.norm(G_gls, axis=1, keepdims=True)
    Z_gls = G_gls / np.clip(gls_norms, 1e-12, None)
    return Z_raw, Z_gls


def _compute_full_genome_cis_trans_gate4(
    Z_f32: np.ndarray,
    chroms: np.ndarray,
    arms: np.ndarray,
    block_size: int = 2048,
) -> dict[str, Any]:
    """Exact blockwise genome-wide cis-vs-trans correlation audit across all measured genes (~160M pairs)."""
    valid_idx = np.where(np.isin(chroms, list(_VALID_CHROMS)))[0]
    Zv = np.ascontiguousarray(Z_f32[valid_idx], dtype=np.float32)
    ch = chroms[valid_idx]
    ar = arms[valid_idx]
    # Encode chromosomes & arms to int codes for fast vectorized comparisons
    uniq_ch = sorted(set(ch.tolist()))
    ch_map = {c: i for i, c in enumerate(uniq_ch)}
    ch_code = np.array([ch_map[c] for c in ch.tolist()], dtype=np.int16)
    uniq_ar = sorted(set(ar.tolist()))
    ar_map = {a: i for i, a in enumerate(uniq_ar)}
    ar_code = np.array([ar_map[a] for a in ar.tolist()], dtype=np.int16)
    c19_code = ch_map.get("19", -999)

    n = len(Zv)

    def _init_acc() -> dict[str, float]:
        return {
            "n": 0.0,
            "sum_r": 0.0,
            "sum_r2": 0.0,
            "sum_abs_r": 0.0,
            "cnt_abs_gt_015": 0.0,
            "cnt_pos_gt_015": 0.0,
            "cnt_abs_gt_020": 0.0,
            "cnt_pos_gt_020": 0.0,
        }

    acc_cis = _init_acc()
    acc_arm = _init_acc()
    acc_trans = _init_acc()
    acc_c19_cis = _init_acc()
    acc_c19_arm = _init_acc()
    acc_c19_trans = _init_acc()

    def _upd(acc: dict[str, float], vals: np.ndarray) -> None:
        if vals.size == 0:
            return
        vf = vals.astype(np.float64, copy=False)
        av = np.abs(vf)
        acc["n"] += float(vf.size)
        acc["sum_r"] += float(np.sum(vf))
        acc["sum_r2"] += float(np.sum(vf * vf))
        acc["sum_abs_r"] += float(np.sum(av))
        acc["cnt_abs_gt_015"] += float(np.sum(av > 0.15))
        acc["cnt_pos_gt_015"] += float(np.sum(vf > 0.15))
        acc["cnt_abs_gt_020"] += float(np.sum(av > 0.20))
        acc["cnt_pos_gt_020"] += float(np.sum(vf > 0.20))

    for i0 in range(0, n, block_size):
        i1 = min(n, i0 + block_size)
        Zi = Zv[i0:i1]
        ci = ch_code[i0:i1]
        ai = ar_code[i0:i1]
        for j0 in range(i0, n, block_size):
            j1 = min(n, j0 + block_size)
            S = Zi @ Zv[j0:j1].T  # float32 BLAS GEMM
            cj = ch_code[j0:j1]
            aj = ar_code[j0:j1]
            if i0 == j0:
                tri_r, tri_c = np.triu_indices(i1 - i0, k=1)
                vals = S[tri_r, tri_c]
                same_ch = ci[tri_r] == cj[tri_c]
                same_ar = ai[tri_r] == aj[tri_c]
                is_c19_i = ci[tri_r] == c19_code
                is_c19_j = cj[tri_c] == c19_code
            else:
                vals = S.ravel()
                same_ch = (ci[:, None] == cj[None, :]).ravel()
                same_ar = (ai[:, None] == aj[None, :]).ravel()
                is_c19_i = np.broadcast_to((ci == c19_code)[:, None], S.shape).ravel()
                is_c19_j = np.broadcast_to((cj == c19_code)[None, :], S.shape).ravel()

            _upd(acc_cis, vals[same_ch])
            _upd(acc_arm, vals[same_ar])
            _upd(acc_trans, vals[~same_ch])

            both_c19 = is_c19_i & is_c19_j
            one_c19 = is_c19_i ^ is_c19_j
            if np.any(both_c19):
                _upd(acc_c19_cis, vals[both_c19])
                _upd(acc_c19_arm, vals[both_c19 & same_ar])
            if np.any(one_c19):
                _upd(acc_c19_trans, vals[one_c19])

    def _fin(acc: dict[str, float]) -> dict[str, Any]:
        nn = max(acc["n"], 1.0)
        mu = acc["sum_r"] / nn
        var = max(acc["sum_r2"] / nn - mu * mu, 0.0)
        return {
            "n_pairs": int(acc["n"]),
            "mean_r": round(mu, 6),
            "std_r": round(float(np.sqrt(var)), 6),
            "mean_abs_r": round(acc["sum_abs_r"] / nn, 6),
            "frac_abs_gt_015": round(acc["cnt_abs_gt_015"] / nn, 6),
            "frac_pos_gt_015": round(acc["cnt_pos_gt_015"] / nn, 6),
            "frac_abs_gt_020": round(acc["cnt_abs_gt_020"] / nn, 6),
            "frac_pos_gt_020": round(acc["cnt_pos_gt_020"] / nn, 6),
        }

    g_cis = _fin(acc_cis)
    g_arm = _fin(acc_arm)
    g_tr = _fin(acc_trans)
    c19_cis = _fin(acc_c19_cis)
    c19_arm = _fin(acc_c19_arm)
    c19_tr = _fin(acc_c19_trans)

    return {
        "n_measured_valid_chr_genes": int(n),
        "n_measured_chr19_genes": int(np.sum(ch_code == c19_code)),
        "genome_wide": {
            "cis_chr": g_cis,
            "cis_arm": g_arm,
            "trans_chr": g_tr,
            "delta_r_cis_minus_trans": round(g_cis["mean_r"] - g_tr["mean_r"], 6),
            "delta_r_arm_minus_trans": round(g_arm["mean_r"] - g_tr["mean_r"], 6),
            "inflation_abs_gt_015_cis_over_trans": round(
                g_cis["frac_abs_gt_015"] / max(g_tr["frac_abs_gt_015"], 1e-12), 3
            ),
            "inflation_pos_gt_015_cis_over_trans": round(
                g_cis["frac_pos_gt_015"] / max(g_tr["frac_pos_gt_015"], 1e-12), 3
            ),
            "inflation_pos_gt_015_arm_over_trans": round(
                g_arm["frac_pos_gt_015"] / max(g_tr["frac_pos_gt_015"], 1e-12), 3
            ),
            "inflation_abs_gt_020_cis_over_trans": round(
                g_cis["frac_abs_gt_020"] / max(g_tr["frac_abs_gt_020"], 1e-12), 3
            ),
        },
        "chr19": {
            "cis_chr19": c19_cis,
            "cis_arm_19pq": c19_arm,
            "trans_chr19_vs_other": c19_tr,
            "delta_r_cis_minus_trans": round(c19_cis["mean_r"] - c19_tr["mean_r"], 6),
            "delta_r_arm_minus_trans": round(c19_arm["mean_r"] - c19_tr["mean_r"], 6),
            "inflation_abs_gt_015_cis_over_trans": round(
                c19_cis["frac_abs_gt_015"] / max(c19_tr["frac_abs_gt_015"], 1e-12), 3
            ),
            "inflation_pos_gt_015_cis_over_trans": round(
                c19_cis["frac_pos_gt_015"] / max(c19_tr["frac_pos_gt_015"], 1e-12), 3
            ),
            "inflation_pos_gt_015_arm_over_trans": round(
                c19_arm["frac_pos_gt_015"] / max(c19_tr["frac_pos_gt_015"], 1e-12), 3
            ),
            "inflation_abs_gt_020_cis_over_trans": round(
                c19_cis["frac_abs_gt_020"] / max(c19_tr["frac_abs_gt_020"], 1e-12), 3
            ),
        },
    }


def fetch_depmap_24q4_crispr_and_expr(
    gene_symbols: list[str],
    hgnc: dict[str, Any],
    focused_panel_idx: np.ndarray,
) -> dict[str, Any]:
    """Stream DepMap 24Q4 Model.csv, CRISPRGeneEffect.csv, and OmicsExpressionProteinCodingGenesTPMLogp1.csv."""
    print("[wave6a-fetch] 2/5 Querying Broad DepMap Public 24Q4 Figshare release...", flush=True)
    art_bytes, art_sha = _http_get_bytes(DEPMAP_24Q4_ARTICLE_URL, timeout=60)
    art = json.loads(art_bytes.decode("utf-8"))
    files = {f["name"]: f for f in art["files"]}

    model_info = files["Model.csv"]
    crispr_info = files["CRISPRGeneEffect.csv"]
    expr_info = files["OmicsExpressionProteinCodingGenesTPMLogp1.csv"]

    # 2a. Model.csv metadata
    model_bytes, model_sha = _http_get_bytes(model_info["download_url"], timeout=60)
    model_meta: dict[str, dict[str, str]] = {}
    for row in csv.DictReader(io.StringIO(model_bytes.decode("utf-8", errors="replace"))):
        mid = (row.get("ModelID") or "").strip()
        if not mid:
            continue
        model_meta[mid] = {
            "cell_line_name": (row.get("CellLineName") or "").strip(),
            "rrid": (row.get("RRID") or "").strip().upper(),
            "lineage": (row.get("OncotreeLineage") or "").strip(),
            "subtype": (row.get("OncotreeSubtype") or "").strip(),
        }
    print(f"[wave6a-fetch]     Model.csv parsed: {len(model_meta)} models (sha={model_sha[:12]})", flush=True)

    # 2b. Stream CRISPRGeneEffect.csv in RAM
    cr = _stream_depmap_matrix_in_ram(
        crispr_info["download_url"],
        int(crispr_info["size"]),
        "CRISPRGeneEffect.csv",
        gene_symbols=gene_symbols,
        sym_to_cg=hgnc["sym_to_cg"],
        entrez_to_cg=hgnc["entrez_to_cg"],
    )
    cr_mids = cr["model_ids"]
    cr_cg_raw = cr["cg_indices"]
    cr_mat_lxg = cr["matrix_lines_x_genes"]  # (N_lines, N_mapped)
    n_cr_lines = len(cr_mids)

    line_names = np.array([model_meta.get(m, {}).get("cell_line_name", "") for m in cr_mids], dtype="<U40")
    line_rrids = np.array([model_meta.get(m, {}).get("rrid", "") for m in cr_mids], dtype="<U20")
    line_lineages = np.array([model_meta.get(m, {}).get("lineage", "") for m in cr_mids], dtype="<U40")
    line_subtypes = np.array([model_meta.get(m, {}).get("subtype", "") for m in cr_mids], dtype="<U64")

    thy_mask = line_lineages == "Thyroid"
    lung_mask = line_lineages == "Lung"
    heme_mask = np.isin(line_lineages, ["Lymphoid", "Myeloid"])
    other_solid_mask = (~thy_mask) & (~lung_mask) & (~heme_mask) & (line_lineages != "")
    print(
        f"[wave6a-fetch]     CRISPR lineages: total={n_cr_lines}, Thyroid={int(thy_mask.sum())}, "
        f"Lung={int(lung_mask.sum())}, OtherSolid={int(other_solid_mask.sum())}",
        flush=True,
    )

    # Filter genes with >= 50% observed values and finite variance
    X_cr_gxl = cr_mat_lxg.T  # (N_mapped, N_lines)
    obs_frac = np.mean(~np.isnan(X_cr_gxl), axis=1)
    gene_std = np.nanstd(X_cr_gxl, axis=1)
    keep_cr = (obs_frac >= 0.50) & np.isfinite(gene_std) & (gene_std > 1e-6)
    cr_cg_meas = cr_cg_raw[keep_cr]
    X_cr_meas = X_cr_gxl[keep_cr]
    del cr_mat_lxg, X_cr_gxl
    gc.collect()

    n_genes_all = len(gene_symbols)
    chronos_measured_mask = np.zeros(n_genes_all, dtype=bool)
    chronos_pan_mean = np.full(n_genes_all, np.nan, dtype=np.float32)
    chronos_pan_q10 = np.full(n_genes_all, np.nan, dtype=np.float32)
    chronos_ess_frac = np.full(n_genes_all, np.nan, dtype=np.float32)
    chronos_thy_mean = np.full(n_genes_all, np.nan, dtype=np.float32)
    chronos_thy_q10 = np.full(n_genes_all, np.nan, dtype=np.float32)
    chronos_lung_mean = np.full(n_genes_all, np.nan, dtype=np.float32)
    chronos_lung_q10 = np.full(n_genes_all, np.nan, dtype=np.float32)
    chronos_os_mean = np.full(n_genes_all, np.nan, dtype=np.float32)
    chronos_os_q10 = np.full(n_genes_all, np.nan, dtype=np.float32)

    chronos_measured_mask[cr_cg_meas] = True
    chronos_pan_mean[cr_cg_meas] = np.nanmean(X_cr_meas, axis=1).astype(np.float32)
    chronos_pan_q10[cr_cg_meas] = np.nanquantile(X_cr_meas, 0.10, axis=1).astype(np.float32)
    chronos_ess_frac[cr_cg_meas] = np.nanmean(X_cr_meas < -0.5, axis=1).astype(np.float32)
    if np.any(thy_mask):
        chronos_thy_mean[cr_cg_meas] = np.nanmean(X_cr_meas[:, thy_mask], axis=1).astype(np.float32)
        chronos_thy_q10[cr_cg_meas] = np.nanquantile(X_cr_meas[:, thy_mask], 0.10, axis=1).astype(np.float32)
    if np.any(lung_mask):
        chronos_lung_mean[cr_cg_meas] = np.nanmean(X_cr_meas[:, lung_mask], axis=1).astype(np.float32)
        chronos_lung_q10[cr_cg_meas] = np.nanquantile(X_cr_meas[:, lung_mask], 0.10, axis=1).astype(np.float32)
    if np.any(other_solid_mask):
        chronos_os_mean[cr_cg_meas] = np.nanmean(X_cr_meas[:, other_solid_mask], axis=1).astype(np.float32)
        chronos_os_q10[cr_cg_meas] = np.nanquantile(X_cr_meas[:, other_solid_mask], 0.10, axis=1).astype(np.float32)

    # Extract exact per-line Chronos scores for Protocol 1 drug-target genes
    cg_to_meas_pos = {int(cg): pos for pos, cg in enumerate(cr_cg_meas.tolist())}
    sym2cg = {g: i for i, g in enumerate(gene_symbols)}
    p1_genes = list(PROTOCOL1_GENETIC_DEP_GENES)
    p1_chronos_mat = np.full((len(p1_genes), n_cr_lines), np.nan, dtype=np.float32)
    for pi, pg in enumerate(p1_genes):
        gi = sym2cg.get(pg)
        if gi is not None and gi in cg_to_meas_pos:
            p1_chronos_mat[pi] = X_cr_meas[cg_to_meas_pos[gi]]

    # Wainberg-2021 GLS whitening across ALL measured CRISPR genes in RAM
    print(f"[wave6a-fetch]     Applying Wainberg-2021 GLS whitening to {X_cr_meas.shape} Chronos matrix...", flush=True)
    t_gls = time.perf_counter()
    Z_cr_raw_f64, Z_cr_gls_f64 = _gls_whiten_genes_by_lines(X_cr_meas, ridge_scale=1e-2)
    Z_cr_raw_f32 = Z_cr_raw_f64.astype(np.float32)
    Z_cr_gls_f32 = Z_cr_gls_f64.astype(np.float32)
    del Z_cr_raw_f64, Z_cr_gls_f64, X_cr_meas
    gc.collect()
    print(f"[wave6a-fetch]     GLS whitening done in {time.perf_counter() - t_gls:.2f}s", flush=True)

    # Full-genome exact Gate #4 cis-vs-trans audit (~160M pairs) in RAM
    print("[wave6a-fetch]     Computing exact full-genome cis-vs-trans Gate #4 audit (raw vs GLS)...", flush=True)
    t_g4 = time.perf_counter()
    cr_chroms = hgnc["chromosome"][cr_cg_meas]
    cr_arms = hgnc["chr_arm"][cr_cg_meas]
    gate4_full_raw = _compute_full_genome_cis_trans_gate4(Z_cr_raw_f32, cr_chroms, cr_arms)
    gate4_full_gls = _compute_full_genome_cis_trans_gate4(Z_cr_gls_f32, cr_chroms, cr_arms)
    print(
        f"[wave6a-fetch]     Gate #4 genome-wide done in {time.perf_counter() - t_g4:.2f}s | "
        f"chr19 raw cis/trans infl(|r|>0.15)={gate4_full_raw['chr19']['inflation_abs_gt_015_cis_over_trans']}x "
        f"-> GLS={gate4_full_gls['chr19']['inflation_abs_gt_015_cis_over_trans']}x",
        flush=True,
    )

    # Exact genome-wide top-20 trans-chromosomal (and raw cis-included) Chronos partners for focused panel
    panel_in_cr = np.array([int(cg) for cg in focused_panel_idx.tolist() if int(cg) in cg_to_meas_pos], dtype=np.int32)
    panel_meas_pos = np.array([cg_to_meas_pos[int(cg)] for cg in panel_in_cr.tolist()], dtype=np.int32)
    K_NBR = 20
    S_panel_gls_all = Z_cr_gls_f32[panel_meas_pos] @ Z_cr_gls_f32.T  # (N_panel_cr, N_meas)
    S_panel_raw_all = Z_cr_raw_f32[panel_meas_pos] @ Z_cr_raw_f32.T
    top20_trans_gls_cg = np.full((len(panel_in_cr), K_NBR), -1, dtype=np.int32)
    top20_trans_gls_r = np.zeros((len(panel_in_cr), K_NBR), dtype=np.float16)
    top20_raw_any_cg = np.full((len(panel_in_cr), K_NBR), -1, dtype=np.int32)
    top20_raw_any_r = np.zeros((len(panel_in_cr), K_NBR), dtype=np.float16)

    for row_i, (cg_q, mpos_q) in enumerate(zip(panel_in_cr.tolist(), panel_meas_pos.tolist())):
        ch_q = str(hgnc["chromosome"][cg_q])
        # Trans-chromosomal GLS top-20
        sg = S_panel_gls_all[row_i].copy()
        sg[mpos_q] = -2.0
        if ch_q in _VALID_CHROMS:
            sg[cr_chroms == ch_q] = -2.0
        part = np.argpartition(sg, -K_NBR)[-K_NBR:]
        order = part[np.argsort(sg[part])[::-1]]
        top20_trans_gls_cg[row_i] = cr_cg_meas[order]
        top20_trans_gls_r[row_i] = sg[order].astype(np.float16)

        # Raw cis-included top-20 (for diagnostic comparison on chr19 leads!)
        sr = S_panel_raw_all[row_i].copy()
        sr[mpos_q] = -2.0
        part_r = np.argpartition(sr, -K_NBR)[-K_NBR:]
        order_r = part_r[np.argsort(sr[part_r])[::-1]]
        top20_raw_any_cg[row_i] = cr_cg_meas[order_r]
        top20_raw_any_r[row_i] = sr[order_r].astype(np.float16)

    del S_panel_gls_all, S_panel_raw_all

    # Subset for full-line offline cache: focused panel union ALL measured chr19 genes
    chr19_meas_cg = cr_cg_meas[cr_chroms == "19"]
    sub_cg_set = sorted(set(panel_in_cr.tolist()) | set(chr19_meas_cg.tolist()))
    chronos_sub_cg_idx = np.array(sub_cg_set, dtype=np.int32)
    sub_meas_pos = np.array([cg_to_meas_pos[int(cg)] for cg in sub_cg_set], dtype=np.int32)
    chronos_sub_Z_gls_f16 = Z_cr_gls_f32[sub_meas_pos].astype(np.float16)
    chronos_sub_Z_raw_f16 = Z_cr_raw_f32[sub_meas_pos].astype(np.float16)
    del Z_cr_gls_f32, Z_cr_raw_f32
    gc.collect()

    # 2c. Stream OmicsExpressionProteinCodingGenesTPMLogp1.csv in RAM
    ex = _stream_depmap_matrix_in_ram(
        expr_info["download_url"],
        int(expr_info["size"]),
        "OmicsExpressionProteinCodingGenesTPMLogp1.csv",
        gene_symbols=gene_symbols,
        sym_to_cg=hgnc["sym_to_cg"],
        entrez_to_cg=hgnc["entrez_to_cg"],
    )
    ex_cg_raw = ex["cg_indices"]
    X_ex_gxl = ex["matrix_lines_x_genes"].T  # (N_mapped, N_expr_lines)
    ex_obs = np.mean(~np.isnan(X_ex_gxl), axis=1)
    ex_std = np.nanstd(X_ex_gxl, axis=1)
    keep_ex = (ex_obs >= 0.50) & np.isfinite(ex_std) & (ex_std > 1e-6)
    ex_cg_meas = ex_cg_raw[keep_ex]
    X_ex_meas = X_ex_gxl[keep_ex]
    del ex["matrix_lines_x_genes"], X_ex_gxl
    gc.collect()

    print(f"[wave6a-fetch]     Applying GLS whitening + top-128 SVD to {X_ex_meas.shape} expression matrix...", flush=True)
    t_ex = time.perf_counter()
    _, Z_ex_gls_f64 = _gls_whiten_genes_by_lines(X_ex_meas, ridge_scale=1e-2)
    del X_ex_meas
    gc.collect()

    # Focused panel GLS expression vectors (exact QR orthonormal compression if N_lines > N_panel preserves Gram matrix!)
    ex_cg_to_pos = {int(cg): pos for pos, cg in enumerate(ex_cg_meas.tolist())}
    expr_panel_cg_idx = np.array([int(cg) for cg in focused_panel_idx.tolist() if int(cg) in ex_cg_to_pos], dtype=np.int32)
    expr_panel_pos = np.array([ex_cg_to_pos[int(cg)] for cg in expr_panel_cg_idx.tolist()], dtype=np.int32)
    Z_ex_panel = Z_ex_gls_f64[expr_panel_pos]  # (N_panel_ex, N_expr_lines)
    if Z_ex_panel.shape[1] > Z_ex_panel.shape[0]:
        # Exact lossless QR isometric compression into R^{N_panel_ex}: R.T @ R == Z @ Z.T to 1e-14!
        _, R_ex = np.linalg.qr(Z_ex_panel.T, mode="reduced")
        expr_panel_Z_gls_f16 = R_ex.T.astype(np.float16)
    else:
        expr_panel_Z_gls_f16 = Z_ex_panel.astype(np.float16)

    # Top-128 SVD whitened coordinates across all 19,881 genes (fast via N_lines x N_lines Gram eigendecomp)
    C_ex = Z_ex_gls_f64.T @ Z_ex_gls_f64
    ev_ex, V_ex = np.linalg.eigh(C_ex)
    top128 = np.argsort(ev_ex)[::-1][:128]
    V128 = V_ex[:, top128]  # (N_lines, 128)
    U128 = (Z_ex_gls_f64 @ V128).astype(np.float16)  # (N_meas, 128)
    expr_all_svd128_f16 = np.zeros((n_genes_all, 128), dtype=np.float16)
    expr_all_svd128_f16[ex_cg_meas] = U128
    expr_measured_mask = np.zeros(n_genes_all, dtype=bool)
    expr_measured_mask[ex_cg_meas] = True
    del Z_ex_gls_f64, C_ex, V_ex, U128
    gc.collect()
    print(f"[wave6a-fetch]     Expression GLS + SVD-128 done in {time.perf_counter() - t_ex:.2f}s", flush=True)

    return {
        "provenance": {
            "article_url": DEPMAP_24Q4_ARTICLE_URL,
            "dataset_version": f"{art.get('title', 'DepMap 24Q4 Public')} (DOI: {art.get('doi', '')})",
            "article_meta_sha256": art_sha,
            "model_csv_url": model_info["download_url"],
            "model_csv_sha256": model_sha,
            "model_csv_n_rows": len(model_meta),
            "crispr_csv_url": crispr_info["download_url"],
            "crispr_csv_sha256": cr["raw_download_sha256"],
            "crispr_csv_bytes": cr["raw_bytes"],
            "crispr_n_lines": n_cr_lines,
            "crispr_n_thyroid_lines": int(thy_mask.sum()),
            "crispr_n_lung_lines": int(lung_mask.sum()),
            "crispr_n_other_solid_lines": int(other_solid_mask.sum()),
            "crispr_n_measured_genes": int(len(cr_cg_meas)),
            "expr_csv_url": expr_info["download_url"],
            "expr_csv_sha256": ex["raw_download_sha256"],
            "expr_csv_bytes": ex["raw_bytes"],
            "expr_n_lines": len(ex["model_ids"]),
            "expr_n_measured_genes": int(len(ex_cg_meas)),
            "gate4_full_genome_raw": gate4_full_raw,
            "gate4_full_genome_gls": gate4_full_gls,
        },
        "arrays": {
            "chronos_model_ids": np.array(cr_mids, dtype="<U16"),
            "chronos_cell_line_names": line_names,
            "chronos_rrids": line_rrids,
            "chronos_lineages": line_lineages,
            "chronos_subtypes": line_subtypes,
            "chronos_measured_mask": chronos_measured_mask,
            "chronos_pan_mean": chronos_pan_mean,
            "chronos_pan_q10": chronos_pan_q10,
            "chronos_essential_frac_lt_neg0p5": chronos_ess_frac,
            "chronos_thyroid_mean": chronos_thy_mean,
            "chronos_thyroid_q10": chronos_thy_q10,
            "chronos_lung_mean": chronos_lung_mean,
            "chronos_lung_q10": chronos_lung_q10,
            "chronos_other_solid_mean": chronos_os_mean,
            "chronos_other_solid_q10": chronos_os_q10,
            "protocol1_dep_genes": np.array(p1_genes, dtype="<U16"),
            "protocol1_chronos_per_line": p1_chronos_mat,
            "chronos_sub_cg_idx": chronos_sub_cg_idx,
            "chronos_sub_Z_gls_f16": chronos_sub_Z_gls_f16,
            "chronos_sub_Z_raw_f16": chronos_sub_Z_raw_f16,
            "chronos_panel_cg_idx": panel_in_cr,
            "chronos_panel_top20_trans_gls_cg": top20_trans_gls_cg,
            "chronos_panel_top20_trans_gls_r_f16": top20_trans_gls_r,
            "chronos_panel_top20_raw_any_cg": top20_raw_any_cg,
            "chronos_panel_top20_raw_any_r_f16": top20_raw_any_r,
            "expr_measured_mask": expr_measured_mask,
            "expr_panel_cg_idx": expr_panel_cg_idx,
            "expr_panel_Z_gls_f16": expr_panel_Z_gls_f16,
            "expr_all_svd128_f16": expr_all_svd128_f16,
        },
    }


def fetch_hpa_subcellular_and_sc(gene_symbols: list[str], hgnc: dict[str, Any]) -> dict[str, Any]:
    """Download HPA experimental subcellular IF & primary human single-cell RNA atlas in RAM."""
    print("[wave6a-fetch] 3/5 Downloading Human Protein Atlas Subcellular IF & Single-Cell Atlas...", flush=True)
    t0 = time.perf_counter()
    n_genes = len(gene_symbols)
    cg_exact = {g: i for i, g in enumerate(gene_symbols)}
    sym_to_cg = hgnc["sym_to_cg"]
    ensg_to_cg = hgnc["ensg_to_cg"]

    # 3a. Subcellular immunofluorescence
    raw_sub, sub_sha = _http_get_bytes(HPA_SUBCELL_URL, timeout=120)
    tag_to_col = {t: j for j, t in enumerate(CANONICAL_ORGANELLE_TAGS)}
    org_mask = np.zeros((n_genes, len(CANONICAL_ORGANELLE_TAGS)), dtype=bool)
    hpa_rel = [""] * n_genes
    hpa_main = [""] * n_genes
    hpa_add = [""] * n_genes
    hpa_measured = np.zeros(n_genes, dtype=bool)

    with zipfile.ZipFile(io.BytesIO(raw_sub)) as zf:
        tsv_name = next(n for n in zf.namelist() if n.endswith(".tsv"))
        with zf.open(tsv_name) as fh:
            reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"), delimiter="\t")
            for row in reader:
                ensg = (row.get("Gene") or "").strip().split(".")[0]
                sym_u = (row.get("Gene name") or "").strip().upper()
                gi = ensg_to_cg.get(ensg) if ensg else None
                if gi is None:
                    gi = cg_exact.get(sym_u)
                if gi is None:
                    gi = sym_to_cg.get(sym_u)
                if gi is None:
                    continue
                rel = (row.get("Reliability") or "").strip()
                main_l = (row.get("Main location") or "").strip()
                add_l = (row.get("Additional location") or "").strip()
                if hpa_measured[gi] and _RELIABILITY_RANK.get(rel, 0) < _RELIABILITY_RANK.get(hpa_rel[gi], 0):
                    continue
                hpa_measured[gi] = True
                hpa_rel[gi] = rel
                hpa_main[gi] = main_l
                hpa_add[gi] = add_l
                org_mask[gi, :] = False
                for loc_str in (main_l, add_l):
                    for part in loc_str.split(";"):
                        p_low = part.strip().lower()
                        tag = _HPA_TO_ORGANELLE.get(p_low)
                        if tag is not None:
                            org_mask[gi, tag_to_col[tag]] = True

    # 3b. Primary human single-cell RNA atlas (81 cell types)
    raw_sc, sc_sha = _http_get_bytes(HPA_SC_URL, timeout=120)
    sc_cells_set: set[str] = set()
    rows_tmp: list[tuple[int, str, float]] = []
    with zipfile.ZipFile(io.BytesIO(raw_sc)) as zf:
        tsv_name = next(n for n in zf.namelist() if n.endswith(".tsv"))
        with zf.open(tsv_name) as fh:
            reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"), delimiter="\t")
            fnames = reader.fieldnames or []
            val_col = "nCPM" if "nCPM" in fnames else ("nTPM" if "nTPM" in fnames else fnames[-1])
            for row in reader:
                ensg = (row.get("Gene") or "").strip().split(".")[0]
                sym_u = (row.get("Gene name") or "").strip().upper()
                gi = ensg_to_cg.get(ensg) if ensg else None
                if gi is None:
                    gi = cg_exact.get(sym_u)
                if gi is None:
                    gi = sym_to_cg.get(sym_u)
                if gi is None:
                    continue
                ctype = (row.get("Cell type") or "").strip()
                if not ctype:
                    continue
                val = float(row.get(val_col) or 0.0)
                sc_cells_set.add(ctype)
                rows_tmp.append((gi, ctype, val))

    cell_types = sorted(sc_cells_set)
    ct_to_col = {c: j for j, c in enumerate(cell_types)}
    sc_ncpm = np.zeros((n_genes, len(cell_types)), dtype=np.float32)
    sc_measured = np.zeros(n_genes, dtype=bool)
    for gi, ctype, val in rows_tmp:
        sc_ncpm[gi, ct_to_col[ctype]] += val
        sc_measured[gi] = True
    del rows_tmp
    sc_log1p_f16 = np.log1p(np.maximum(0.0, sc_ncpm)).astype(np.float16)
    del sc_ncpm
    gc.collect()

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[wave6a-fetch]     HPA parsed in {elapsed}s: subcell_IF={int(hpa_measured.sum())} genes (sha={sub_sha[:10]}) | "
        f"scRNA={int(sc_measured.sum())} genes x {len(cell_types)} primary cell types (sha={sc_sha[:10]})",
        flush=True,
    )
    assert int(hpa_measured.sum()) >= 10000, f"Too few HPA IF genes: {int(hpa_measured.sum())}"
    assert int(sc_measured.sum()) >= 17000, f"Too few HPA scRNA genes: {int(sc_measured.sum())}"

    return {
        "provenance": {
            "subcellular_url": HPA_SUBCELL_URL,
            "subcellular_sha256": sub_sha,
            "subcellular_bytes": len(raw_sub),
            "subcellular_n_mapped_genes": int(hpa_measured.sum()),
            "sc_rna_url": HPA_SC_URL,
            "sc_rna_sha256": sc_sha,
            "sc_rna_bytes": len(raw_sc),
            "sc_rna_n_mapped_genes": int(sc_measured.sum()),
            "sc_rna_n_cell_types": len(cell_types),
            "sc_rna_cell_types": cell_types,
            "elapsed_seconds": elapsed,
        },
        "arrays": {
            "hpa_organelle_tags": np.array(CANONICAL_ORGANELLE_TAGS, dtype="<U32"),
            "hpa_subcell_measured": hpa_measured,
            "hpa_subcell_org_mask": org_mask,
            "hpa_subcell_reliability": np.array(hpa_rel, dtype="<U16"),
            "hpa_subcell_main_loc": np.array(hpa_main, dtype="<U128"),
            "hpa_subcell_add_loc": np.array(hpa_add, dtype="<U128"),
            "hpa_sc_cell_types": np.array(cell_types, dtype="<U48"),
            "hpa_sc_measured": sc_measured,
            "hpa_sc_log1p_f16": sc_log1p_f16,
        },
    }


def fetch_string_v12_physical_ppis(gene_symbols: list[str], hgnc: dict[str, Any]) -> dict[str, Any]:
    """Stream STRING v12 human experimental physical PPIs (experiments > 0) into sparse CSR in RAM."""
    print("[wave6a-fetch] 4/5 Streaming STRING v12 Experimental Human Physical PPIs...", flush=True)
    t0 = time.perf_counter()
    cg_exact = {g: i for i, g in enumerate(gene_symbols)}
    sym_to_cg = hgnc["sym_to_cg"]

    # 4a. Protein info map (ENSP -> cg_idx)
    raw_info, info_sha = _http_get_bytes(STRING_INFO_URL, timeout=120)
    ensp_to_cg: dict[str, int] = {}
    info_txt = gzip.decompress(raw_info).decode("utf-8", errors="replace")
    for line in info_txt.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        pid = parts[0].strip()
        pname = parts[1].strip().upper()
        gi = cg_exact.get(pname)
        if gi is None:
            gi = sym_to_cg.get(pname)
        if gi is not None:
            ensp_to_cg[pid] = gi
    del raw_info, info_txt

    # 4b. Stream physical.links.detailed.v12.0.txt.gz directly via zlib streaming decompressor (0 B temp disk!)
    hasher = hashlib.sha256()
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    edges_best: dict[tuple[int, int], tuple[int, int]] = {}
    raw_bytes = 0
    total_lines = 0
    exp_col = -1
    comb_col = -1
    buf = b""

    req = urllib.request.Request(STRING_PHYS_URL, headers=_HEADERS)
    with urllib.request.urlopen(req, context=_SSL_CTX, timeout=180) as resp:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
            raw_bytes += len(chunk)
            buf += decomp.decompress(chunk)
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line_b = buf[:nl]
                buf = buf[nl + 1 :]
                if not line_b:
                    continue
                if exp_col < 0:
                    hdr = line_b.decode("utf-8", errors="replace").strip().split()
                    if "experiments" in hdr:
                        exp_col = hdr.index("experiments")
                    elif "experimental" in hdr:
                        exp_col = hdr.index("experimental")
                    else:
                        raise RuntimeError(f"Cannot locate experiments column in STRING header: {hdr}")
                    comb_col = hdr.index("combined_score") if "combined_score" in hdr else (len(hdr) - 1)
                    continue
                total_lines += 1
                parts = line_b.decode("utf-8", errors="replace").split()
                if len(parts) <= max(exp_col, comb_col):
                    continue
                exp_v = int(parts[exp_col])
                if exp_v <= 0:
                    continue
                u = ensp_to_cg.get(parts[0])
                if u is None:
                    continue
                v = ensp_to_cg.get(parts[1])
                if v is None or u == v:
                    continue
                comb_v = int(parts[comb_col])
                for a, b in ((u, v), (v, u)):
                    prev = edges_best.get((a, b))
                    if prev is None or exp_v > prev[0] or (exp_v == prev[0] and comb_v > prev[1]):
                        edges_best[(a, b)] = (exp_v, comb_v)
    buf += decomp.flush()
    if buf.strip() and exp_col >= 0:
        parts = buf.decode("utf-8", errors="replace").strip().split()
        if len(parts) > max(exp_col, comb_col):
            exp_v = int(parts[exp_col])
            if exp_v > 0:
                u = ensp_to_cg.get(parts[0])
                v = ensp_to_cg.get(parts[1])
                if u is not None and v is not None and u != v:
                    comb_v = int(parts[comb_col])
                    for a, b in ((u, v), (v, u)):
                        prev = edges_best.get((a, b))
                        if prev is None or exp_v > prev[0]:
                            edges_best[(a, b)] = (exp_v, comb_v)

    phys_sha = hasher.hexdigest()
    n_genes = len(gene_symbols)
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_genes)]
    for (u, v), (ev, cv) in edges_best.items():
        adj[u].append((v, ev, cv))
    del edges_best

    indptr = np.zeros(n_genes + 1, dtype=np.int32)
    indices_l: list[int] = []
    exp_l: list[int] = []
    comb_l: list[int] = []
    for u in range(n_genes):
        nbrs = sorted(adj[u], key=lambda t: (-t[1], t[0]))
        for v, ev, cv in nbrs:
            indices_l.append(v)
            exp_l.append(ev)
            comb_l.append(cv)
        indptr[u + 1] = len(indices_l)
    del adj

    indices_arr = np.array(indices_l, dtype=np.int32)
    exp_arr = np.array(exp_l, dtype=np.int16)
    comb_arr = np.array(comb_l, dtype=np.int16)
    n_undirected = len(indices_l) // 2
    n_nodes_with_edges = int(np.sum(np.diff(indptr) > 0))
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[wave6a-fetch]     STRING v12 complete in {elapsed}s: {len(ensp_to_cg)} mapped proteins | "
        f"{n_undirected:,} experimental physical edges (experiments > 0) across {n_nodes_with_edges:,} genes | sha={phys_sha[:12]}",
        flush=True,
    )
    assert n_undirected >= 50000, f"Unexpectedly few STRING experimental physical edges: {n_undirected}"

    return {
        "provenance": {
            "protein_info_url": STRING_INFO_URL,
            "protein_info_sha256": info_sha,
            "protein_info_mapped_genes": len(ensp_to_cg),
            "physical_links_url": STRING_PHYS_URL,
            "physical_links_sha256": phys_sha,
            "physical_links_bytes": raw_bytes,
            "physical_links_rows_scanned": total_lines,
            "experimental_undirected_edges": n_undirected,
            "genes_with_experimental_ppis": n_nodes_with_edges,
            "elapsed_seconds": elapsed,
        },
        "arrays": {
            "string_indptr": indptr,
            "string_indices": indices_arr,
            "string_exp_score": exp_arr,
            "string_comb_score": comb_arr,
        },
    }


def _ensembl_get_json(path: str) -> Any:
    url = f"{ENSEMBL_REST}{path}"
    data, _ = _http_get_bytes(url, timeout=60, extra_headers={"Accept": "application/json"})
    return json.loads(data.decode("utf-8"))


def fetch_ensembl_grch38_wetlab_sequences(gene_symbols: list[str], hgnc: dict[str, Any]) -> dict[str, Any]:
    """Fetch exact GRCh38 canonical promoter (-50..+300 bp relative to TSS) & exon-boundary cDNA via Ensembl REST."""
    print(
        f"[wave6a-fetch] 5/5 Fetching Ensembl GRCh38 canonical promoters & exon cDNAs for "
        f"{len(WETLAB_GRCH38_TARGET_GENES)} targets/controls...",
        flush=True,
    )
    t0 = time.perf_counter()
    sym2cg = {g: i for i, g in enumerate(gene_symbols)}
    records: dict[str, Any] = {}

    for idx, g in enumerate(WETLAB_GRCH38_TARGET_GENES, start=1):
        gi = sym2cg[g]
        off_sym = str(hgnc["official_symbol"][gi])
        ensg = str(hgnc["ensembl_id"][gi])
        if not ensg:
            xrefs = _ensembl_get_json(f"/xrefs/symbol/homo_sapiens/{off_sym}?object_type=gene")
            ensg = next((x["id"] for x in xrefs if str(x.get("id", "")).startswith("ENSG")), "")
        assert ensg.startswith("ENSG"), f"Could not resolve Ensembl gene ID for {g} ({off_sym})"

        gene_obj = _ensembl_get_json(f"/lookup/id/{ensg}?expand=1")
        txs = gene_obj.get("Transcript") or []
        assert txs, f"No transcripts returned by Ensembl for {g} ({ensg})"

        # Prefer is_canonical == 1, then protein_coding with longest CDS/length
        canon_tx = next((t for t in txs if int(t.get("is_canonical") or 0) == 1), None)
        if canon_tx is None:
            canon_tx = sorted(
                txs,
                key=lambda t: (
                    0 if t.get("biotype") == "protein_coding" else 1,
                    -int(t.get("length") or 0),
                ),
            )[0]

        enst = str(canon_tx["id"])
        chrom = str(canon_tx.get("seq_region_name") or gene_obj.get("seq_region_name"))
        strand = int(canon_tx.get("strand") or gene_obj.get("strand"))
        tx_start = int(canon_tx["start"])
        tx_end = int(canon_tx["end"])
        if strand == 1:
            tss = tx_start
            win_start = tss - 50
            win_end = tss + 300
        else:
            tss = tx_end
            win_start = tss - 300
            win_end = tss + 50

        prom_obj = _ensembl_get_json(f"/sequence/region/homo_sapiens/{chrom}:{win_start}..{win_end}:{strand}")
        prom_seq = str(prom_obj["seq"]).strip().upper()
        assert len(prom_seq) == 351, f"{g}: expected 351 bp promoter (-50..+300), got {len(prom_seq)}"
        assert set(prom_seq) <= set("ACGTN"), f"{g}: invalid DNA characters in promoter"

        cdna_obj = _ensembl_get_json(f"/sequence/id/{enst}?type=cdna")
        cdna_seq = str(cdna_obj["seq"]).strip().upper()
        assert len(cdna_seq) >= 120, f"{g}: unexpectedly short cDNA ({len(cdna_seq)} bp)"
        assert set(cdna_seq) <= set("ACGTN"), f"{g}: invalid DNA characters in cDNA"

        exons_raw = canon_tx.get("Exon") or []
        if strand == 1:
            exons_ord = sorted(exons_raw, key=lambda e: int(e["start"]))
        else:
            exons_ord = sorted(exons_raw, key=lambda e: -int(e["end"]))
        exon_lengths = [int(e["end"]) - int(e["start"]) + 1 for e in exons_ord]
        assert sum(exon_lengths) == len(cdna_seq), (
            f"{g} ({enst}): sum(exon_lengths)={sum(exon_lengths)} != len(cdna)={len(cdna_seq)}"
        )
        junctions: list[int] = []
        acc = 0
        for elen in exon_lengths[:-1]:
            acc += elen
            junctions.append(acc)

        records[g] = {
            "gene": g,
            "hgnc_official_symbol": off_sym,
            "ensembl_gene_id": ensg,
            "canonical_transcript_id": enst,
            "transcript_biotype": str(canon_tx.get("biotype") or ""),
            "is_canonical": bool(int(canon_tx.get("is_canonical") or 0) == 1),
            "assembly_name": str(gene_obj.get("assembly_name") or "GRCh38"),
            "chromosome": chrom,
            "chr_arm": str(hgnc["chr_arm"][gi]),
            "strand": "+" if strand == 1 else "-",
            "strand_int": strand,
            "tss_genomic_1based": tss,
            "promoter_window_start_1based": win_start,
            "promoter_window_end_1based": win_end,
            "promoter_region_grch38": f"chr{chrom}:{win_start}-{win_end}:{'+' if strand == 1 else '-'}",
            "promoter_tss_offset_range": [-50, 300],
            "promoter_tss_index_0based": 50,
            "promoter_length_bp": len(prom_seq),
            "promoter_seq_5to3": prom_seq,
            "promoter_sha256": hashlib.sha256(prom_seq.encode("ascii")).hexdigest(),
            "n_exons": len(exon_lengths),
            "is_single_exon": len(exon_lengths) == 1,
            "exon_lengths": exon_lengths,
            "exon_junction_positions_0based": junctions,
            "cdna_length_bp": len(cdna_seq),
            "cdna_seq_5to3": cdna_seq,
            "cdna_sha256": hashlib.sha256(cdna_seq.encode("ascii")).hexdigest(),
        }
        if idx % 8 == 0 or idx == len(WETLAB_GRCH38_TARGET_GENES):
            print(
                f"[wave6a-fetch]       Ensembl GRCh38 {idx}/{len(WETLAB_GRCH38_TARGET_GENES)}: "
                f"{g} ({off_sym}, {enst}, chr{chrom}:{'+' if strand == 1 else '-'}, "
                f"{len(exon_lengths)} exons, cDNA={len(cdna_seq)} bp)",
                flush=True,
            )
        time.sleep(0.12)  # Polite pacing for Ensembl REST

    elapsed = round(time.perf_counter() - t0, 2)
    single_exon_genes = sorted(g for g, r in records.items() if r["is_single_exon"])
    print(
        f"[wave6a-fetch]     Ensembl GRCh38 complete in {elapsed}s: {len(records)} targets | "
        f"single-exon={single_exon_genes}",
        flush=True,
    )
    return {
        "module": "wave6a_wetlab_grch38_sequences",
        "source_api": ENSEMBL_REST,
        "assembly": "GRCh38",
        "n_targets": len(records),
        "single_exon_targets": single_exon_genes,
        "elapsed_seconds": elapsed,
        "targets": records,
    }


def main() -> None:
    assert "torch" not in sys.modules, "Wave 6A fetcher must start without torch"
    assert "transformers" not in sys.modules, "Wave 6A fetcher must start without transformers"

    t0 = time.perf_counter()
    free_start = assert_disk_headroom("wave6a_fetch_start")
    print(f"[wave6a-fetch] Disk headroom start: {free_start:.2f} GiB (>= 14.0 GiB)", flush=True)

    arch17_pre = verify_all_17_archives(full_hash=True)
    assert arch17_pre["all_intact"] and arch17_pre["manifests_verified"] == 17, (
        f"17/17 archives failed at fetch entry: {arch17_pre}"
    )
    print(
        f"[wave6a-fetch] Entry archive gate PASS: 17/17 manifests ({arch17_pre['total_files_verified']} locked files).",
        flush=True,
    )

    with np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False) as gc_npz:
        gene_symbols = [str(s) for s in gc_npz["gene_symbols"]]
    assert len(gene_symbols) == 19881, f"Expected 19881 canonical genes, got {len(gene_symbols)}"
    sym2cg = {g: i for i, g in enumerate(gene_symbols)}

    # Build focused panel (16-pathway ref genes + 675 dark_broad + wetlab/Protocol 1+2 controls)
    dark_broad_mask = np.array([bool(DARK_BROAD_RE.match(s)) for s in gene_symbols], dtype=bool)
    pathways_16 = build_16_nondark_pathways(gene_symbols, dark_broad_mask)
    ref_union = {i for idxs in pathways_16.values() for i in idxs}
    dark_union = set(np.where(dark_broad_mask)[0].tolist())
    extra_syms = set(WETLAB_GRCH38_TARGET_GENES) | set(PROTOCOL1_GENETIC_DEP_GENES)
    extra_union = {sym2cg[s] for s in extra_syms if s in sym2cg}
    focused_panel_idx = np.array(sorted(ref_union | dark_union | extra_union), dtype=np.int32)
    print(
        f"[wave6a-fetch] Focused panel: {len(focused_panel_idx)} unique HGNC genes "
        f"(ref_union={len(ref_union)}, dark_broad={len(dark_union)}, extra={len(extra_union)})",
        flush=True,
    )

    # Execute all 5 orthogonal fetches
    hgnc = fetch_hgnc_dictionary(gene_symbols)
    depmap = fetch_depmap_24q4_crispr_and_expr(gene_symbols, hgnc, focused_panel_idx)
    hpa = fetch_hpa_subcellular_and_sc(gene_symbols, hgnc)
    string_ppi = fetch_string_v12_physical_ppis(gene_symbols, hgnc)
    ensembl_seq = fetch_ensembl_grch38_wetlab_sequences(gene_symbols, hgnc)

    # Save compact compressed float16 / CSR cache (<= 25 MB)
    WAVE6A_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = WAVE6A_OUT_DIR / "orthogonal_human_atlases_cache.npz"
    seq_path = WAVE6A_OUT_DIR / "wetlab_grch38_sequences.json"
    prov_path = WAVE6A_OUT_DIR / "orthogonal_fetch_provenance.json"

    arrays_to_save: dict[str, np.ndarray] = {
        "gene_symbols": np.array(gene_symbols, dtype="<U24"),
        "focused_panel_idx": focused_panel_idx,
        "hgnc_official_symbol": hgnc["official_symbol"],
        "hgnc_chromosome": hgnc["chromosome"],
        "hgnc_chr_arm": hgnc["chr_arm"],
        "hgnc_location": hgnc["location"],
        "hgnc_ensembl_id": hgnc["ensembl_id"],
        "hgnc_entrez_id": hgnc["entrez_id"],
        "hgnc_uniprot_id": hgnc["uniprot_id"],
        "gate4_full_genome_json": np.array(
            json.dumps(
                {
                    "raw": depmap["provenance"]["gate4_full_genome_raw"],
                    "gls": depmap["provenance"]["gate4_full_genome_gls"],
                }
            )
        ),
        **depmap["arrays"],
        **hpa["arrays"],
        **string_ppi["arrays"],
    }
    np.savez_compressed(cache_path, **arrays_to_save)
    cache_mb = round(cache_path.stat().st_size / float(1024**2), 3)
    cache_sha = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    print(f"[wave6a-fetch] Saved compact cache -> {cache_path} ({cache_mb:.2f} MB, sha={cache_sha[:12]})", flush=True)
    assert cache_mb <= 30.0, f"Cache exceeds 30 MB budget: {cache_mb:.2f} MB"

    save_json(seq_path, ensembl_seq)
    seq_kb = round(seq_path.stat().st_size / 1024.0, 2)
    seq_sha = hashlib.sha256(seq_path.read_bytes()).hexdigest()
    print(f"[wave6a-fetch] Saved GRCh38 sequences -> {seq_path} ({seq_kb:.1f} KB, sha={seq_sha[:12]})", flush=True)
    assert seq_kb <= 250.0, f"wetlab_grch38_sequences.json exceeds 250 KB: {seq_kb:.1f} KB"

    arch17_post = verify_all_17_archives(full_hash=True)
    assert arch17_post["all_intact"] and arch17_post["manifests_verified"] == 17, (
        f"17/17 archives failed at fetch exit: {arch17_post}"
    )
    free_end = assert_disk_headroom("wave6a_fetch_end")
    elapsed_total = round(time.perf_counter() - t0, 2)

    provenance = {
        "module": "wave6a_phase1_orthogonal_human_atlases_fetch",
        "elapsed_seconds": elapsed_total,
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "free_disk_start_gib": free_start,
        "free_disk_end_gib": free_end,
        "n_canonical_cellgemma_genes": len(gene_symbols),
        "n_focused_panel_genes": int(len(focused_panel_idx)),
        "cache_npz_path": "artifacts/wave6_bio_validation/orthogonal_human_atlases_cache.npz",
        "cache_npz_mb": cache_mb,
        "cache_npz_sha256": cache_sha,
        "wetlab_sequences_json_kb": seq_kb,
        "wetlab_sequences_json_sha256": seq_sha,
        "archives_17_entry_intact": bool(arch17_pre["all_intact"]),
        "archives_17_exit_intact": bool(arch17_post["all_intact"]),
        "sources": {
            "hgnc": hgnc["provenance"],
            "depmap_24q4": depmap["provenance"],
            "hpa": hpa["provenance"],
            "string_v12_physical": string_ppi["provenance"],
            "ensembl_grch38": {
                "api_url": ENSEMBL_REST,
                "assembly": "GRCh38",
                "n_targets": ensembl_seq["n_targets"],
                "single_exon_targets": ensembl_seq["single_exon_targets"],
                "elapsed_seconds": ensembl_seq["elapsed_seconds"],
            },
        },
    }
    save_json(prov_path, provenance)

    assert "torch" not in sys.modules, "torch leaked during Wave 6A fetcher!"
    assert "transformers" not in sys.modules, "transformers leaked during Wave 6A fetcher!"
    print(
        f"[wave6a-fetch] ALL DONE in {elapsed_total}s | cache={cache_mb:.2f} MB (<= 30 MB) | "
        f"GRCh38 seq={seq_kb:.1f} KB | 17/17 archives PASS | free={free_end:.2f} GiB | zero-torch PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
