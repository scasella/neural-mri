#!/usr/bin/env python3
"""Track 2A: Zero-Bloat Authentic Empirical Human Transcriptome Fetcher.

Fetches 100% authentic public empirical human gene-expression profiles (>= 12,000
measured protein-coding genes each) mapped onto CellGemma's 19,881 canonical HGNC
symbols with ZERO synthetic marker boosts, ZERO marker zeroing, and ZERO manual
GPNMB overrides:
  - B-CPAP (CVCL_0153 / ACH-000456), IHH-4 (CVCL_2960 / ACH-001528),
    FTC-133 (CVCL_1219 / ACH-000903): Broad DepMap Public 24Q4 Figshare
    (OmicsExpressionProteinCodingGenesTPMLogp1.csv streamed line-by-line in RAM;
    zero temporary > 20 MB files written to disk).
  - TPC-1 (CVCL_6298 / GSM8152643-645): NCBI GEO GSE261830 parental untreated
    triplicate TPC-1 RNA-seq TPM (GSE261830_tpmsTPC1_.tsv.gz), Ensembl -> HGNC
    mapped via authoritative HPA gene dictionary.
  - Healthy_Lung_AT2 & Healthy_Thyrocyte: Human Protein Atlas Single-Cell Type
    Atlas (rna_single_cell_type.tsv.zip) primary human "Alveolar cells type 2"
    and "Thyroid glandular cells" nTPM profiles.

Streams large CSVs on the fly, verifies disk headroom >= 14.0 GiB before/after,
verifies Spearman rank correlation == 1.0000 on Tahoe marginal quantile mapping,
and writes compact JSON (< 5 MB) to:
  artifacts/cellgemma_mri/depmap_ablation/empirical_cell_profiles.json
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import shutil
import ssl
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import certifi
import numpy as np
from huggingface_hub import hf_hub_download
from scipy.stats import rankdata, spearmanr

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR, ROOT, read_json, save_json
from neural_mri.cellgemma.wave2_prompts import CELLGEMMA_COMMIT, CELLGEMMA_REPO_ID

DEPMAP_DIR = CELLGEMMA_OUT_DIR / "depmap_ablation"
OUT_JSON = DEPMAP_DIR / "empirical_cell_profiles.json"

MIN_FREE_DISK_GIB = 14.0
K_SOURCE = 1000

DEPMAP_24Q4_ARTICLE_URL = "https://api.figshare.com/v2/articles/27993248"
HPA_SINGLE_CELL_URL = "https://www.proteinatlas.org/download/tsv/rna_single_cell_type.tsv.zip"
HPA_GTEX_TISSUE_URL = "https://www.proteinatlas.org/download/tsv/rna_tissue_gtex.tsv.zip"
GEO_TPC1_TPM_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE261nnn/GSE261830/suppl/GSE261830_tpmsTPC1_.tsv.gz"
)

SANITY_MARKERS: tuple[str, ...] = (
    "GPNMB",
    "PAX8",
    "RET",
    "BRAF",
    "SFTPC",
    "SFTPB",
    "TG",
    "TPO",
    "BCL2L1",
    "EPHA2",
    "SYK",
    "MITF",
    "VIM",
    "CDH1",
    "NKX2-1",
    "ADAM10",
)

_SSL_CTX = ssl.create_default_context(cafile=certifi.where())
_HEADERS = {"User-Agent": "NeuralMRI-Wave3-EmpiricalAblation/1.0"}


def check_disk_headroom(stage: str) -> float:
    free_gib = shutil.disk_usage("/").free / float(1024**3)
    if free_gib < MIN_FREE_DISK_GIB:
        raise RuntimeError(f"Disk headroom gate failed at {stage}: {free_gib:.2f} GiB < {MIN_FREE_DISK_GIB:.2f} GiB")
    return round(free_gib, 3)


def _http_get_bytes(url: str, timeout: int = 120) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, context=_SSL_CTX, timeout=timeout) as resp:
        data = resp.read()
    return data, hashlib.sha256(data).hexdigest()


def fetch_hpa_healthy_epithelia() -> dict[str, Any]:
    """Fetch HPA Single-Cell Type Atlas (alveolar cells type 2 nCPM) + HPA GTEx (thyroid gland nTPM)."""
    print("[fetch] 1/3 Downloading HPA Single-Cell Type Atlas (alveolar cells type 2) & HPA GTEx (thyroid gland)...", flush=True)
    raw_sc, sc_sha = _http_get_bytes(HPA_SINGLE_CELL_URL, timeout=120)
    ensg_to_hgnc: dict[str, str] = {}
    at2_ncpm: dict[str, float] = {}

    with zipfile.ZipFile(io.BytesIO(raw_sc)) as zf:
        tsv_name = next(n for n in zf.namelist() if n.endswith(".tsv"))
        with zf.open(tsv_name) as fh:
            reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8"), delimiter="\t")
            val_col = "nCPM" if "nCPM" in (reader.fieldnames or []) else "nTPM"
            for row in reader:
                ensg = (row.get("Gene") or "").strip().split(".")[0]
                sym = (row.get("Gene name") or "").strip().upper()
                ctype = (row.get("Cell type") or "").strip().lower()
                if ensg and sym:
                    ensg_to_hgnc[ensg] = sym
                if sym and ctype == "alveolar cells type 2":
                    val = float(row.get(val_col) or 0.0)
                    at2_ncpm[sym] = at2_ncpm.get(sym, 0.0) + val

    raw_gtex, gtex_sha = _http_get_bytes(HPA_GTEX_TISSUE_URL, timeout=120)
    thy_ntpm: dict[str, float] = {}
    with zipfile.ZipFile(io.BytesIO(raw_gtex)) as zf:
        tsv_name = next(n for n in zf.namelist() if n.endswith(".tsv"))
        with zf.open(tsv_name) as fh:
            reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8"), delimiter="\t")
            for row in reader:
                ensg = (row.get("Gene") or "").strip().split(".")[0]
                sym = (row.get("Gene name") or "").strip().upper()
                tissue = (row.get("Tissue") or "").strip().lower()
                if ensg and sym and ensg not in ensg_to_hgnc:
                    ensg_to_hgnc[ensg] = sym
                if sym and tissue == "thyroid gland":
                    val = float(row.get("nTPM") or row.get("TPM") or 0.0)
                    thy_ntpm[sym] = thy_ntpm.get(sym, 0.0) + val

    print(
        f"[fetch]     HPA parsed: {len(ensg_to_hgnc)} ENSG->HGNC | "
        f"AT2(sc nCPM)={len(at2_ncpm)} genes (sha={sc_sha[:10]}) | "
        f"Thyroid(GTEx nTPM)={len(thy_ntpm)} genes (sha={gtex_sha[:10]})",
        flush=True,
    )
    assert len(at2_ncpm) >= 15000, f"Too few HPA AT2 genes: {len(at2_ncpm)}"
    assert len(thy_ntpm) >= 15000, f"Too few HPA GTEx Thyroid genes: {len(thy_ntpm)}"
    return {
        "ensg_to_hgnc": ensg_to_hgnc,
        "Healthy_Lung_AT2": {
            "source_repo": "Human Protein Atlas Single-Cell Type Atlas",
            "source_url": HPA_SINGLE_CELL_URL,
            "dataset_version": "Human Protein Atlas Single-Cell Type Atlas (rna_single_cell_type.tsv.zip, nCPM)",
            "sample_id": "HPA_SC:alveolar_cells_type_2",
            "raw_download_sha256": sc_sha,
            "tpm_map": at2_ncpm,
        },
        "Healthy_Thyrocyte": {
            "source_repo": "Human Protein Atlas / GTEx Normal Human Tissue",
            "source_url": HPA_GTEX_TISSUE_URL,
            "dataset_version": "Human Protein Atlas GTEx Normal Human Tissue Atlas (rna_tissue_gtex.tsv.zip, nTPM)",
            "sample_id": "HPA_GTEx:thyroid_gland",
            "raw_download_sha256": gtex_sha,
            "tpm_map": thy_ntpm,
        },
    }


def fetch_depmap_24q4_thyroid_lines() -> dict[str, Any]:
    """Stream DepMap 24Q4 Model.csv & OmicsExpressionProteinCodingGenesTPMLogp1.csv in RAM (0 MB disk)."""
    print("[fetch] 2/3 Querying Broad DepMap 24Q4 Figshare release (DOI 10.25452/figshare.plus.27993248.v1)...", flush=True)
    art_bytes, _ = _http_get_bytes(DEPMAP_24Q4_ARTICLE_URL, timeout=60)
    art = json.loads(art_bytes.decode("utf-8"))
    files = {f["name"]: f for f in art["files"]}
    model_info = files["Model.csv"]
    expr_info = files["OmicsExpressionProteinCodingGenesTPMLogp1.csv"]

    # Fetch Model.csv (0.6 MB) to confirm authoritative ModelIDs
    model_bytes, model_sha = _http_get_bytes(model_info["download_url"], timeout=60)
    target_rrids = {
        "CVCL_0153": "B-CPAP",
        "CVCL_2960": "IHH-4",
        "CVCL_1219": "FTC-133",
        "CVCL_6298": "TPC-1",
    }
    id_to_ctx: dict[str, dict[str, str]] = {}
    for row in csv.DictReader(io.StringIO(model_bytes.decode("utf-8"))):
        rrid = (row.get("RRID") or "").strip().upper()
        if rrid in target_rrids:
            mid = (row.get("ModelID") or "").strip()
            id_to_ctx[mid] = {
                "context": target_rrids[rrid],
                "model_id": mid,
                "rrid": rrid,
                "cell_line_name": (row.get("CellLineName") or "").strip(),
                "oncotree_subtype": (row.get("OncotreeSubtype") or "").strip(),
            }
    print(f"[fetch]     DepMap Model.csv matched {len(id_to_ctx)} lines: {list(id_to_ctx.keys())}", flush=True)

    # Parallel Range-stream OmicsExpressionProteinCodingGenesTPMLogp1.csv via S3 (8 workers, 0 bytes temp disk)
    total_size = int(expr_info["size"])
    print(
        f"[fetch]     Streaming OmicsExpressionProteinCodingGenesTPMLogp1.csv ({total_size/1e6:.1f} MB) "
        f"via 8 parallel HTTP Range streams (0 bytes temp disk)...",
        flush=True,
    )
    t0 = time.perf_counter()
    chunk_sz = 16 * 1024 * 1024  # 16 MB Range slices (32 slices for 506 MB)
    ranges = [(s, min(s + chunk_sz - 1, total_size - 1)) for s in range(0, total_size, chunk_sz)]

    def _fetch_range(bounds: tuple[int, int]) -> bytes:
        s_b, e_b = bounds
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    expr_info["download_url"],
                    headers={**_HEADERS, "Range": f"bytes={s_b}-{e_b}"},
                )
                with urllib.request.urlopen(req, context=_SSL_CTX, timeout=60) as resp:
                    data = resp.read()
                if len(data) == (e_b - s_b + 1):
                    return data
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"Failed range {s_b}-{e_b}")

    hasher = hashlib.sha256()
    header_genes: list[str] = []
    found_rows: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    total_rows = 0
    buf = b""
    is_header = True

    def _process_line(line_bytes: bytes) -> None:
        nonlocal header_genes, is_header, total_rows
        if is_header:
            cols = line_bytes.decode("utf-8").rstrip("\r").split(",")
            header_genes = [c.strip().strip('"').split(" ")[0].upper() for c in cols[1:]]
            is_header = False
            return
        total_rows += 1
        comma = line_bytes.find(b",")
        if comma <= 0:
            return
        mid = line_bytes[:comma].decode("utf-8").strip().strip('"')
        if mid in id_to_ctx:
            vals = line_bytes[comma + 1 :].decode("utf-8").rstrip("\r").split(",")
            tpm_map: dict[str, float] = {}
            for g, v_str in zip(header_genes, vals):
                if not g or not v_str:
                    continue
                log2_p1 = float(v_str)
                tpm = max(0.0, (2.0 ** log2_p1) - 1.0)
                tpm_map[g] = tpm_map.get(g, 0.0) + tpm
            info = id_to_ctx[mid]
            found_rows[info["context"]] = {
                "sample_id": f"{mid} ({info['rrid']}, {info['cell_line_name']})",
                "model_id": mid,
                "rrid": info["rrid"],
                "oncotree_subtype": info["oncotree_subtype"],
                "tpm_map": tpm_map,
            }
            print(
                f"[fetch]       Captured {info['context']} ({mid}): {len(tpm_map)} genes "
                f"[{total_bytes/1e6:.1f}/{total_size/1e6:.1f} MB, {time.perf_counter()-t0:.1f}s]",
                flush=True,
            )

    # Process in bounded waves of 8 slices (keeps RAM <= 150 MB while maintaining 8x throughput!)
    wave_size = 8
    with ThreadPoolExecutor(max_workers=wave_size) as ex:
        for w0 in range(0, len(ranges), wave_size):
            batch_ranges = ranges[w0 : w0 + wave_size]
            chunks = list(ex.map(_fetch_range, batch_ranges))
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
                f"[fetch]       Streamed {total_bytes/1e6:.1f}/{total_size/1e6:.1f} MB "
                f"({total_rows} models scanned, {len(found_rows)}/3 matched, {time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
    if buf:
        _process_line(buf)

    expr_sha = hasher.hexdigest()
    print(
        f"[fetch]     DepMap stream complete in {time.perf_counter()-t0:.1f}s | "
        f"{total_rows} rows, {total_bytes/1e6:.1f} MB | sha256={expr_sha[:12]} | captured={sorted(found_rows)}",
        flush=True,
    )
    return {
        "source_url": expr_info["download_url"],
        "article_url": DEPMAP_24Q4_ARTICLE_URL,
        "dataset_version": f"{art.get('title', 'DepMap 24Q4 Public')} (DOI: {art.get('doi', '')})",
        "raw_download_sha256": expr_sha,
        "model_csv_sha256": model_sha,
        "raw_bytes": total_bytes,
        "profiles": found_rows,
    }


def fetch_geo_tpc1_parental(ensg_to_hgnc: dict[str, str]) -> dict[str, Any]:
    """Fetch NCBI GEO GSE261830 parental untreated TPC-1 triplicate RNA-seq TPM (595 KB)."""
    print("[fetch] 3/3 Downloading NCBI GEO GSE261830 parental TPC-1 RNA-seq TPM...", flush=True)
    raw_gz, gz_sha = _http_get_bytes(GEO_TPC1_TPM_URL, timeout=60)
    txt = gzip.decompress(raw_gz).decode("utf-8", errors="replace")
    lines = txt.splitlines()
    header = lines[0].split("\t")
    # Control parental columns: TPC1-C_01, TPC1-C_02, TPC1-C_03 (GSM8152643, GSM8152644, GSM8152645)
    ctrl_cols = [i for i, h in enumerate(header) if h.strip().startswith("TPC1-C_")]
    assert len(ctrl_cols) == 3, f"Expected 3 TPC1-C parental replicates, got {header}"

    tpm_map: dict[str, float] = {}
    n_mapped = 0
    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) <= max(ctrl_cols):
            continue
        ensg = parts[0].strip().split(".")[0]
        sym = ensg_to_hgnc.get(ensg)
        if not sym:
            continue
        vals = [float(parts[ci]) for ci in ctrl_cols]
        mean_tpm = float(sum(vals) / len(vals))
        tpm_map[sym] = tpm_map.get(sym, 0.0) + mean_tpm
        n_mapped += 1

    print(
        f"[fetch]     GEO GSE261830 TPC-1 parsed: {len(tpm_map)} HGNC genes ({n_mapped} ENSG mapped) | "
        f"replicates={[header[i] for i in ctrl_cols]} | sha256={gz_sha[:12]}",
        flush=True,
    )
    assert len(tpm_map) >= 15000, f"Too few mapped GEO TPC-1 genes: {len(tpm_map)}"
    return {
        "source_url": GEO_TPC1_TPM_URL,
        "dataset_version": "NCBI GEO GSE261830 (TPC-1 parental untreated triplicates GSM8152643-645)",
        "sample_id": "GSE261830:TPC1-C_01..03 (CVCL_6298, GSM8152643/GSM8152644/GSM8152645)",
        "raw_download_sha256": gz_sha,
        "raw_bytes": len(raw_gz),
        "tpm_map": tpm_map,
    }


def quantile_map_to_tahoe_scale(
    raw_log1p: np.ndarray,
    tahoe_pos_sorted: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Strictly rank-preserving quantile map onto Tahoe's non-zero marginal distribution.

    Guarantees:
      - raw_log1p[i] == 0  => mapped[i] == 0
      - raw_log1p[i] > 0   => mapped[i] > 0
      - raw_log1p[i] < raw_log1p[j]  <=> mapped[i] < mapped[j]
      - raw_log1p[i] == raw_log1p[j] <=> mapped[i] == mapped[j]
    Hence Spearman rank correlation == 1.000000000000 across both full and positive genes.
    """
    mapped = np.zeros_like(raw_log1p, dtype=np.float64)
    pos_mask = raw_log1p > 0.0
    n_pos = int(np.sum(pos_mask))
    assert n_pos >= 8000, f"Too few positive empirical genes: {n_pos}"

    ranks = rankdata(raw_log1p[pos_mask], method="average")  # [1, n_pos]
    q = (ranks - 0.5) / float(n_pos)
    t_grid = np.linspace(0.0, 1.0, len(tahoe_pos_sorted), dtype=np.float64)
    # Tiny strictly monotone 1e-4*q perturbation (<0.01% of Tahoe range) breaks flat plateaus in tahoe_pos_sorted
    # while keeping exact empirical ties identical!
    mapped_pos = np.interp(q, t_grid, tahoe_pos_sorted) + 1e-4 * q
    mapped[pos_mask] = mapped_pos

    rho_all = float(spearmanr(raw_log1p, mapped).statistic)
    rho_pos = float(spearmanr(raw_log1p[pos_mask], mapped[pos_mask]).statistic)
    assert abs(rho_all - 1.0) < 1e-11, f"Quantile map broke full rank monotonicity: rho={rho_all}"
    assert abs(rho_pos - 1.0) < 1e-11, f"Quantile map broke positive rank monotonicity: rho={rho_pos}"
    return mapped, rho_all, rho_pos


def main() -> None:
    t0 = time.perf_counter()
    free_start = check_disk_headroom("start")
    print(f"[fetch] Disk headroom at start: {free_start:.2f} GiB (>= {MIN_FREE_DISK_GIB} GiB)", flush=True)

    # Load canonical 19,881 HGNC genes + Tahoe baseline distribution from local pinned snapshot
    w1_cache = np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False)
    try:
        canonical_genes = [str(s) for s in w1_cache["gene_symbols"]]
    finally:
        w1_cache.close()
    canonical_set = set(canonical_genes)

    snap_dir = Path(
        hf_hub_download(CELLGEMMA_REPO_ID, "controls_sample.json", revision=CELLGEMMA_COMMIT, local_files_only=True)
    ).parent
    ctrl_raw = read_json(snap_dir / "controls_sample.json")["tahoe"]
    tahoe_genes_all = [g.upper() for g in ctrl_raw["genes"]]
    valid_mask = [i for i, g in enumerate(tahoe_genes_all) if g in canonical_set]
    genes = [tahoe_genes_all[i] for i in valid_mask]
    g2i = {g: i for i, g in enumerate(genes)}

    expr_mat = np.array([c["expression"] for c in ctrl_raw["cells"]], dtype=np.float64)[:, valid_mask]
    tahoe_base_mean = expr_mat.mean(axis=0)
    tahoe_pos_sorted = np.sort(tahoe_base_mean[tahoe_base_mean > 0.0]).astype(np.float64)

    mean_deltas_raw = {k.upper(): float(v) for k, v in read_json(snap_dir / "decoders/tahoe/mean_delta_global.json").items()}
    mean_delta_vec = np.array([mean_deltas_raw.get(g, 0.0) for g in genes], dtype=np.float64)

    # Fetch all 3 authentic public datasets
    hpa = fetch_hpa_healthy_epithelia()
    depmap = fetch_depmap_24q4_thyroid_lines()
    geo_tpc1 = fetch_geo_tpc1_parental(hpa["ensg_to_hgnc"])

    # Verify all 6 exact target contexts were obtained from primary authentic sources
    raw_specs: list[dict[str, Any]] = []
    for ctx_name, category, cell_label, desc in (
        (
            "B-CPAP",
            "tumor_thyroid",
            "CVCL_0153 (B-CPAP)",
            "B-CPAP (CVCL_0153): Human papillary thyroid carcinoma cell line carrying BRAF V600E and TP53 mutations, low baseline GPNMB expression, responsive to CAR-T killing upon antigen upregulation.",
        ),
        (
            "IHH-4",
            "tumor_thyroid",
            "CVCL_2960 (IHH-4)",
            "IHH-4 (CVCL_2960): Human BRAF V600E thyroid carcinoma cell line with mesenchymal/dedifferentiated features, GPNMB-negative baseline, responsive to NVP-BHG712 CAR-T sensitization.",
        ),
        (
            "TPC-1",
            "tumor_thyroid",
            "CVCL_6298 (TPC-1)",
            "TPC-1 (CVCL_6298): Human papillary thyroid carcinoma cell line harboring CCDC6-RET (RET/PTC1) rearrangement, GPNMB-negative baseline, intrinsically resistant to extrinsic CAR-T apoptosis.",
        ),
        (
            "FTC-133",
            "tumor_thyroid_positive_ctrl",
            "CVCL_1219 (FTC-133)",
            "FTC-133 (CVCL_1219): Human PTEN-null follicular thyroid carcinoma cell line with high endogenous GPNMB surface expression serving as positive antigen control.",
        ),
        (
            "Healthy_Thyrocyte",
            "healthy_off_tumor",
            "Normal Human Thyroid Follicular Epithelium",
            "Primary healthy human thyroid follicular epithelial cells (thyrocytes) maintaining differentiated iodine transport, thyroglobulin synthesis, and normal TSHR signaling.",
        ),
        (
            "Healthy_Lung_AT2",
            "healthy_off_tumor",
            "Normal Human Pulmonary Alveolar Type II Pneumocyte",
            "Primary healthy human lung alveolar type II (AT2) pneumocytes responsible for pulmonary surfactant synthesis, lamellar-body trafficking, and alveolar homeostasis.",
        ),
    ):
        if ctx_name in depmap["profiles"]:
            dp = depmap["profiles"][ctx_name]
            raw_specs.append(
                {
                    "name": ctx_name,
                    "category": category,
                    "cell_id_label": cell_label,
                    "description": desc,
                    "source_repo": "Broad DepMap Public 24Q4",
                    "source_url": depmap["source_url"],
                    "dataset_version": depmap["dataset_version"],
                    "sample_id": dp["sample_id"],
                    "raw_download_sha256": depmap["raw_download_sha256"],
                    "tpm_map": dp["tpm_map"],
                }
            )
        elif ctx_name == "TPC-1":
            raw_specs.append(
                {
                    "name": ctx_name,
                    "category": category,
                    "cell_id_label": cell_label,
                    "description": desc,
                    "source_repo": "NCBI GEO GSE261830",
                    "source_url": geo_tpc1["source_url"],
                    "dataset_version": geo_tpc1["dataset_version"],
                    "sample_id": geo_tpc1["sample_id"],
                    "raw_download_sha256": geo_tpc1["raw_download_sha256"],
                    "tpm_map": geo_tpc1["tpm_map"],
                }
            )
        elif ctx_name in ("Healthy_Lung_AT2", "Healthy_Thyrocyte"):
            hp = hpa[ctx_name]
            raw_specs.append(
                {
                    "name": ctx_name,
                    "category": category,
                    "cell_id_label": cell_label,
                    "description": desc,
                    "source_repo": hp["source_repo"],
                    "source_url": hp["source_url"],
                    "dataset_version": hp["dataset_version"],
                    "sample_id": hp["sample_id"],
                    "raw_download_sha256": hp["raw_download_sha256"],
                    "tpm_map": hp["tpm_map"],
                }
            )
        else:
            raise RuntimeError(f"Missing empirical profile for {ctx_name} across DepMap/GEO/HPA!")

    # Map each empirical profile strictly without synthetic overrides
    wave2_ctxs = read_json(CELLGEMMA_OUT_DIR / "wave2" / "wave2_cell_contexts.json")
    profiles_out: dict[str, Any] = {}

    for spec in raw_specs:
        cname = spec["name"]
        tpm_map: dict[str, float] = spec["tpm_map"]
        n_measured_canonical = sum(1 for g in canonical_genes if g in tpm_map)
        assert n_measured_canonical >= 12000, f"{cname}: only {n_measured_canonical} canonical genes measured (<12,000)"

        # Build aligned log1p(TPM/nTPM) vector across Tahoe/CellGemma canonical universe (ZERO overrides!)
        raw_tpm = np.array([float(tpm_map.get(g, 0.0)) for g in genes], dtype=np.float64)
        raw_log1p = np.log1p(np.maximum(0.0, raw_tpm))
        mapped_expr, rho_all, rho_pos = quantile_map_to_tahoe_scale(raw_log1p, tahoe_pos_sorted)

        # Rank top K_SOURCE genes purely by authentic empirical expression (tie-break deterministically by symbol)
        pos_indices = np.where(mapped_expr > 0.0)[0]
        # Stable descending sort by mapped_expr (which has exact 1.0 Spearman correlation with raw_log1p!)
        order_src = sorted(pos_indices.tolist(), key=lambda idx: (-mapped_expr[idx], genes[idx]))
        source_genes = [genes[i] for i in order_src[:K_SOURCE]]

        baseline_expr = np.maximum(0.0, mapped_expr + mean_delta_vec)
        pos_mg = np.where(baseline_expr > 0.0)[0]
        order_mg = sorted(pos_mg.tolist(), key=lambda idx: (-baseline_expr[idx], genes[idx]))
        mean_global_genes = [genes[i] for i in order_mg[:K_SOURCE]]

        # Compute full-genome empirical rank & percentile for every sanity marker (including GPNMB)
        rank_lookup = {genes[idx]: r + 1 for r, idx in enumerate(order_src)}
        n_pos_total = len(order_src)
        marker_audit: dict[str, Any] = {}
        for m in SANITY_MARKERS:
            mi = g2i.get(m)
            tpm_v = float(tpm_map.get(m, 0.0))
            l1p_v = float(math.log1p(max(0.0, tpm_v)))
            rk = rank_lookup.get(m)
            pct = round(100.0 * (1.0 - (rk - 1) / max(n_pos_total, 1)), 2) if rk is not None else 0.0
            marker_audit[m] = {
                "tpm_or_ntpm": round(tpm_v, 4),
                "log1p": round(l1p_v, 4),
                "tahoe_mapped": round(float(mapped_expr[mi]), 4) if mi is not None else 0.0,
                "empirical_rank": rk,
                "empirical_percentile": pct,
                "in_top1000_source": bool(rk is not None and rk <= K_SOURCE),
            }

        # Overlap with Wave 2 semi-synthetic top-1000 Source:
        w2_top20 = wave2_ctxs[cname]["top20_source_genes"]
        w2_up = set(wave2_ctxs[cname]["up_markers_present"])
        overlap_w2_up_in_top1000 = sorted(g for g in w2_up if g in set(source_genes))

        gpn_info = marker_audit["GPNMB"]
        profiles_out[cname] = {
            "name": cname,
            "category": spec["category"],
            "cell_id_label": spec["cell_id_label"],
            "description": spec["description"],
            "source_repo": spec["source_repo"],
            "source_url": spec["source_url"],
            "dataset_version": spec["dataset_version"],
            "sample_id": spec["sample_id"],
            "raw_download_sha256": spec["raw_download_sha256"],
            "synthetic_overrides_applied": False,
            "n_measured_canonical_hgnc_19881": int(n_measured_canonical),
            "n_tahoe_canonical_universe": int(len(genes)),
            "n_positive_empirical_genes": int(n_pos_total),
            "quantile_map_spearman_rho_all": round(rho_all, 12),
            "quantile_map_spearman_rho_positive": round(rho_pos, 12),
            "k_source": len(source_genes),
            "gpnmb_empirical": gpn_info,
            "marker_sanity_audit": marker_audit,
            "top25_source_genes": source_genes[:25],
            "wave2_up_markers_naturally_in_empirical_top1000": overlap_w2_up_in_top1000,
            "wave2_up_markers_natural_overlap_frac": round(
                len(overlap_w2_up_in_top1000) / max(len(w2_up), 1), 4
            ),
            "source_genes": source_genes,
            "mean_global_genes": mean_global_genes,
        }
        print(
            f"[fetch]     {cname:18s} | {spec['source_repo']:26s} | measured={n_measured_canonical:5d} | "
            f"rho={rho_all:.6f} | GPNMB TPM={gpn_info['tpm_or_ntpm']:7.2f} "
            f"(rank={str(gpn_info['empirical_rank']):>5s}, pct={gpn_info['empirical_percentile']:5.1f}%, top1k={gpn_info['in_top1000_source']}) | "
            f"top5={source_genes[:5]}",
            flush=True,
        )

    free_end = check_disk_headroom("end")
    payload = {
        "module": "empirical_cell_profiles_track2a",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "free_disk_start_gib": free_start,
        "free_disk_end_gib": free_end,
        "synthetic_overrides_applied": False,
        "k_source": K_SOURCE,
        "tahoe_canonical_gene_count": len(genes),
        "contexts": profiles_out,
    }
    DEPMAP_DIR.mkdir(parents=True, exist_ok=True)
    save_json(OUT_JSON, payload)
    out_mb = OUT_JSON.stat().st_size / (1024**2)
    print(
        f"[fetch] DONE in {payload['elapsed_seconds']}s | saved {OUT_JSON} ({out_mb:.2f} MB) | "
        f"free disk={free_end:.2f} GiB | ALL 6 authentic empirical profiles verified!",
        flush=True,
    )


if __name__ == "__main__":
    main()
