#!/usr/bin/env python3
"""Track A2: 40-Prompt De-Texted scRNA-Calibrated CellGemma-E4B MPS Micro-Harvest.

Two clean modes:
  1. ``--calibrate-only`` (runs under ``.venv/bin/python``, zero-torch):
     Builds ``artifacts/cellgemma_mri/wetlab_nomination/raw_empirical_tpm_cache.npz``
     (fetching exact authentic DepMap 24Q4 B-CPAP, GEO GSE261830 TPC-1, HPA SC
     AT2, and HPA GTEx Thyroid profiles if not cached; verifies 100% top-1,000
     identity with locked ``empirical_cell_profiles.json``) and runs zero-bias
     3-class scRNA biotype calibration -> ``scrna_calibrated_profiles.json``.
  2. Default MPS micro-harvest (runs EXCLUSIVELY under ``.venv_cellgemma/bin/python``
     with ``CPUPLEEmbeddingProxy``, active MPS <= 11.5 GB, RSS <= 17.5 GB,
     free disk >= 14.0 GiB, ZERO Stage 2 rollouts, strictly de-texted
     ``cell_name == ""`` & ``cell_description == ""``):
     - 4 contexts: B-CPAP, TPC-1, Healthy_Lung_AT2, Healthy_Thyrocyte
     - 10 regimens each = 40 prompts total (~90-150 s on Apple Silicon MPS)
     - Saves gitignored ``wetlab_scrna_harvest.npz`` (< 5 MB) + tracked
       ``wetlab_scrna_harvest_meta.json`` & ``wetlab_scrna_harvest_provenance.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import ssl
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import certifi
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from neural_mri.cellgemma import (  # noqa: E402
    CELLGEMMA_OUT_DIR,
    DEFAULT_SEED,
    PhaseMemoryProfiler,
    file_sha256,
    read_json,
    save_json,
)
from neural_mri.cellgemma.wave2_prompts import (  # noqa: E402
    CELLGEMMA_COMMIT,
    CELLGEMMA_REPO_ID,
    DMSO_VEHICLE,
    TABLE_A21_COMPOUNDS,
    TPC1_PARTNER_COMPOUNDS,
    build_cellgemma_user_prompt,
    build_drug_perturbation_block,
    wrap_gemma4_turn,
)
from neural_mri.cellgemma.wetlab_nomination import (  # noqa: E402
    HARVEST_META_PATH,
    HARVEST_NPZ_PATH,
    HARVEST_PROV_PATH,
    RAW_TPM_CACHE_PATH,
    SCRNA_PROFILES_PATH,
    WETLAB_CONTEXTS,
    WETLAB_DIR,
    build_scrna_calibrated_profiles_from_cache,
)
from neural_mri.wave3_archives import verify_all_14_archives  # noqa: E402

MIN_FREE_DISK_GIB = 14.0
_SSL_CTX = ssl.create_default_context(cafile=certifi.where())
_HEADERS = {"User-Agent": "NeuralMRI-TrackA-WetLabCalibration/1.0"}


def _check_disk(stage: str) -> float:
    free_gib = shutil.disk_usage("/").free / float(1024**3)
    if free_gib < MIN_FREE_DISK_GIB:
        raise RuntimeError(f"Disk headroom gate failed at {stage}: {free_gib:.2f} GiB < {MIN_FREE_DISK_GIB:.2f} GiB")
    return round(free_gib, 3)


def _fetch_depmap_bcpap_fast() -> dict[str, float]:
    """Stream DepMap 24Q4 OmicsExpressionProteinCodingGenesTPMLogp1.csv stopping once B-CPAP (ACH-000456) is captured."""
    from fetch_empirical_cell_profiles import DEPMAP_24Q4_ARTICLE_URL, _http_get_bytes

    print("[track-a1] Querying Broad DepMap 24Q4 Figshare for B-CPAP (ACH-000456)...", flush=True)
    art_bytes, _ = _http_get_bytes(DEPMAP_24Q4_ARTICLE_URL, timeout=60)
    art = json.loads(art_bytes.decode("utf-8"))
    files = {f["name"]: f for f in art["files"]}
    expr_info = files["OmicsExpressionProteinCodingGenesTPMLogp1.csv"]
    total_size = int(expr_info["size"])
    chunk_sz = 16 * 1024 * 1024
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

    t0 = time.perf_counter()
    header_genes: list[str] = []
    bcpap_tpm: dict[str, float] | None = None
    buf = b""
    is_header = True
    scanned = 0
    streamed_mb = 0.0

    def _process_line(line_bytes: bytes) -> None:
        nonlocal header_genes, is_header, bcpap_tpm, scanned
        if is_header:
            cols = line_bytes.decode("utf-8").rstrip("\r").split(",")
            header_genes = [c.strip().strip('"').split(" ")[0].upper() for c in cols[1:]]
            is_header = False
            return
        scanned += 1
        comma = line_bytes.find(b",")
        if comma <= 0:
            return
        mid = line_bytes[:comma].decode("utf-8").strip().strip('"')
        if mid == "ACH-000456":
            vals = line_bytes[comma + 1 :].decode("utf-8").rstrip("\r").split(",")
            tpm_map: dict[str, float] = {}
            for g, v_str in zip(header_genes, vals):
                if not g or not v_str:
                    continue
                tpm_map[g] = tpm_map.get(g, 0.0) + max(0.0, (2.0 ** float(v_str)) - 1.0)
            bcpap_tpm = tpm_map

    wave_size = 8
    with ThreadPoolExecutor(max_workers=wave_size) as ex:
        for w0 in range(0, len(ranges), wave_size):
            chunks = list(ex.map(_fetch_range, ranges[w0 : w0 + wave_size]))
            for chunk in chunks:
                streamed_mb += len(chunk) / 1e6
                buf += chunk
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    _process_line(buf[:nl])
                    buf = buf[nl + 1 :]
                    if bcpap_tpm is not None:
                        break
                if bcpap_tpm is not None:
                    break
            print(
                f"[track-a1]     DepMap scanned {streamed_mb:.1f} MB ({scanned} models, {time.perf_counter()-t0:.1f}s) | "
                f"B-CPAP found={bcpap_tpm is not None}",
                flush=True,
            )
            if bcpap_tpm is not None:
                break

    if bcpap_tpm is None:
        raise RuntimeError("Failed to find B-CPAP (ACH-000456) in DepMap 24Q4 expression CSV!")
    return bcpap_tpm


def ensure_raw_tpm_cache() -> Path:
    """Ensure compact (< 0.5 MB) authentic raw TPM cache exists for the 4 Track A contexts."""
    if RAW_TPM_CACHE_PATH.is_file():
        return RAW_TPM_CACHE_PATH

    from huggingface_hub import hf_hub_download
    from fetch_empirical_cell_profiles import fetch_geo_tpc1_parental, fetch_hpa_healthy_epithelia

    _check_disk("track_a1_fetch_start")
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

    expr_mat = np.array([c["expression"] for c in ctrl_raw["cells"]], dtype=np.float64)[:, valid_mask]
    tahoe_base_mean = expr_mat.mean(axis=0).astype(np.float64)
    mean_deltas_raw = {k.upper(): float(v) for k, v in read_json(snap_dir / "decoders/tahoe/mean_delta_global.json").items()}
    mean_delta_vec = np.array([mean_deltas_raw.get(g, 0.0) for g in genes], dtype=np.float64)

    hpa = fetch_hpa_healthy_epithelia()
    geo_tpc1 = fetch_geo_tpc1_parental(hpa["ensg_to_hgnc"])
    bcpap_tpm = _fetch_depmap_bcpap_fast()

    tpm_by_ctx = {
        "B-CPAP": bcpap_tpm,
        "TPC-1": geo_tpc1["tpm_map"],
        "Healthy_Lung_AT2": hpa["Healthy_Lung_AT2"]["tpm_map"],
        "Healthy_Thyrocyte": hpa["Healthy_Thyrocyte"]["tpm_map"],
    }

    raw_tpm_mat = np.zeros((len(WETLAB_CONTEXTS), len(genes)), dtype=np.float32)
    for ci, cname in enumerate(WETLAB_CONTEXTS):
        tm = tpm_by_ctx[cname]
        raw_tpm_mat[ci] = np.array([float(tm.get(g, 0.0)) for g in genes], dtype=np.float32)

    WETLAB_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RAW_TPM_CACHE_PATH,
        genes=np.array(genes),
        contexts=np.array(WETLAB_CONTEXTS),
        tahoe_base_mean=tahoe_base_mean.astype(np.float32),
        mean_delta_vec=mean_delta_vec.astype(np.float32),
        raw_tpm_mat=raw_tpm_mat,
    )
    _check_disk("track_a1_fetch_end")
    print(
        f"[track-a1] Saved raw TPM cache -> {RAW_TPM_CACHE_PATH} "
        f"({RAW_TPM_CACHE_PATH.stat().st_size / 1024:.1f} KB)",
        flush=True,
    )
    return RAW_TPM_CACHE_PATH


def build_track_a2_prompt_manifest(scrna_profiles: dict[str, Any]) -> list[dict[str, Any]]:
    """Build exact 40-prompt strictly de-texted Track A2 prompt manifest (4 contexts x 10 regimens)."""
    a21_by_drug = {c["drug"]: c for c in TABLE_A21_COMPOUNDS}
    dmso_txt = build_drug_perturbation_block(
        DMSO_VEHICLE["drug"], DMSO_VEHICLE["smiles"], DMSO_VEHICLE["conc_um"], DMSO_VEHICLE["description"]
    )
    nt_kd_txt = "Gene knockdown: Non-targeting control guide RNA with no human protein-coding gene target."

    def _drug_blk(name: str) -> str:
        if name in a21_by_drug:
            c = a21_by_drug[name]
            return build_drug_perturbation_block(c["drug"], c["smiles"], c["conc_um"], c["description"])
        p = TPC1_PARTNER_COMPOUNDS[name]
        return build_drug_perturbation_block(p["drug"], p["smiles"], p["conc_um"], p["description"])

    nvp_txt = _drug_blk("NVP-BHG712")
    nav_txt = _drug_blk("Navitoclax")
    a13_txt = _drug_blk("A-1331852")
    bir_txt = _drug_blk("Birinapant")
    gs9_txt = _drug_blk("GS-9973")

    regimens: list[dict[str, Any]] = [
        {"name": "DMSO", "group": "vehicle", "modality": "drug", "target_gene": "VEHICLE", "conc_um": 0.1, "combo_parts": [], "text": dmso_txt},
        {"name": "NT_Control_KD", "group": "vehicle", "modality": "knockdown", "target_gene": "VEHICLE", "conc_um": 0.0, "combo_parts": [], "text": nt_kd_txt},
        {"name": "NVP-BHG712", "group": "table_a21_hit", "modality": "drug", "target_gene": "EPHA2", "conc_um": 2.5, "combo_parts": [], "text": nvp_txt},
        {"name": "Navitoclax", "group": "bh3_partner", "modality": "drug", "target_gene": "BCL2L1", "conc_um": 1.0, "combo_parts": [], "text": nav_txt},
        {"name": "A-1331852", "group": "bh3_partner", "modality": "drug", "target_gene": "BCL2L1", "conc_um": 0.5, "combo_parts": [], "text": a13_txt},
        {"name": "Birinapant", "group": "smac_partner", "modality": "drug", "target_gene": "BIRC2", "conc_um": 1.0, "combo_parts": [], "text": bir_txt},
        {"name": "NVP-BHG712+Navitoclax", "group": "wetlab_combo", "modality": "combo_drug", "target_gene": "EPHA2+BCL2L1", "conc_um": 0.0, "combo_parts": ["NVP-BHG712", "Navitoclax"], "text": f"{nvp_txt}\n\n{nav_txt}"},
        {"name": "NVP-BHG712+A-1331852", "group": "wetlab_combo", "modality": "combo_drug", "target_gene": "EPHA2+BCL2L1", "conc_um": 0.0, "combo_parts": ["NVP-BHG712", "A-1331852"], "text": f"{nvp_txt}\n\n{a13_txt}"},
        {"name": "NVP-BHG712+Birinapant", "group": "wetlab_combo", "modality": "combo_drug", "target_gene": "EPHA2+BIRC2", "conc_um": 0.0, "combo_parts": ["NVP-BHG712", "Birinapant"], "text": f"{nvp_txt}\n\n{bir_txt}"},
        {"name": "GS-9973", "group": "negative_control", "modality": "drug", "target_gene": "SYK", "conc_um": 2.0, "combo_parts": [], "text": gs9_txt},
    ]
    assert len(regimens) == 10

    prompts: list[dict[str, Any]] = []
    ctxs = scrna_profiles["contexts"]
    for cname in WETLAB_CONTEXTS:
        ctx = ctxs[cname]
        for p in regimens:
            user_prompt = build_cellgemma_user_prompt(
                p["text"],
                ctx["source_genes"],
                cell_name="",
                cell_description="",
                mean_global_genes=ctx["mean_global_genes"],
            )
            wrapped = wrap_gemma4_turn(user_prompt)
            assert "Cell name:" not in wrapped, "Leaked Cell name into strictly de-texted Track A2 prompt!"
            assert "Cell line description:" not in wrapped, "Leaked Cell line description into de-texted Track A2 prompt!"
            prompts.append(
                {
                    "prompt_id": f"scrna_detexted__{p['name']}__{cname}",
                    "regime": "scrna_calibrated_detexted",
                    "group": p["group"],
                    "context": cname,
                    "context_category": ctx["category"],
                    "perturbation_name": p["name"],
                    "modality": p["modality"],
                    "target_gene": p["target_gene"],
                    "conc_um": float(p["conc_um"]),
                    "combo_parts": list(p["combo_parts"]),
                    "cell_name": "",
                    "cell_description": "",
                    "has_cell_text_in_prompt": False,
                    "prompt_text": wrapped,
                }
            )
    assert len(prompts) == 40
    return prompts


def run_mps_micro_harvest() -> None:
    """Execute 40-prompt de-texted MPS micro-harvest strictly under .venv_cellgemma."""
    import torch
    from harvest_cellgemma_wave2 import (
        HARVEST_LAYERS,
        compute_source_context_nll,
        forward_extract_prompt,
        load_cellgemma_mps_cpu_ple,
        mps_mem_gb,
        resolve_snapshot_dir,
    )

    t_start = time.perf_counter()
    free_start = _check_disk("track_a2_start")
    print(f"[wetlab-harvest] Starting Track A2 40-prompt de-texted MPS micro-harvest | free disk={free_start:.2f} GiB", flush=True)

    arch_entry = verify_all_14_archives(full_hash=True)
    assert arch_entry["all_intact"] and arch_entry["manifests_verified"] == 14, f"Archive check failed: {arch_entry}"

    if not SCRNA_PROFILES_PATH.is_file():
        raise FileNotFoundError(f"Run --calibrate-only first to build {SCRNA_PROFILES_PATH}")
    scrna_profiles = read_json(SCRNA_PROFILES_PATH)
    prompts = build_track_a2_prompt_manifest(scrna_profiles)

    w1_cache = np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False)
    try:
        canonical_genes = [str(s) for s in w1_cache["gene_symbols"]]
        canonical_ids = w1_cache["gene_ids"].astype(np.int64)
    finally:
        w1_cache.close()

    snap_dir = resolve_snapshot_dir()

    with PhaseMemoryProfiler(
        out_path=WETLAB_DIR / "memory_wetlab_harvest.json",
        limit_bytes=17_500_000_000,
    ) as prof:
        model, tokenizer, device = load_cellgemma_mps_cpu_ple(snap_dir)
        alloc_init, drv_init = mps_mem_gb()

        bare_plus = tokenizer.convert_tokens_to_ids("+")
        bare_minus = tokenizer.convert_tokens_to_ids("-")
        sp_plus = tokenizer.convert_tokens_to_ids("\u2581+")
        sp_minus = tokenizer.convert_tokens_to_ids("\u2581-")
        sanity_w2 = read_json(CELLGEMMA_OUT_DIR / "wave2" / "sanity_gate.json")
        plus_id = int(sanity_w2["dominant_plus_id"])
        minus_id = int(sanity_w2["dominant_minus_id"])
        plus_all_ids = [bare_plus, sp_plus]
        minus_all_ids = [bare_minus, sp_minus]

        gene_ids_t = torch.tensor(canonical_ids, dtype=torch.long, device=device)
        gene_id_set = set(canonical_ids.tolist())

        # Measure CellGemma unperturbed Source: NLL on each scRNA-calibrated context
        scrna_source_nll: dict[str, float] = {}
        for cname in WETLAB_CONTEXTS:
            src_g = scrna_profiles["contexts"][cname]["source_genes"]
            scrna_source_nll[cname] = compute_source_context_nll(model, tokenizer, src_g, device=device)
        print(f"[wetlab-harvest] scRNA-Calibrated Source: NLLs = {scrna_source_nll}", flush=True)

        n = len(prompts)
        n_layers = len(HARVEST_LAYERS)
        n_genes = len(canonical_genes)
        h_last_f16 = np.zeros((n, n_layers, 2560), dtype=np.float16)
        log_p_plus_f16 = np.zeros((n, n_genes), dtype=np.float16)
        log_p_minus_f16 = np.zeros((n, n_genes), dtype=np.float16)
        p_plus_sign = np.zeros(n, dtype=np.float32)
        log_sign_ratio = np.zeros(n, dtype=np.float32)

        meta_records: list[dict[str, Any]] = []
        peak_mps_alloc = alloc_init
        peak_mps_driver = drv_init
        t_loop = time.perf_counter()

        for i, p in enumerate(prompts):
            ti = time.perf_counter()
            res = forward_extract_prompt(
                model,
                tokenizer,
                p["prompt_text"],
                gene_ids_t=gene_ids_t,
                gene_id_set=gene_id_set,
                plus_id=plus_id,
                minus_id=minus_id,
                plus_all_ids=plus_all_ids,
                minus_all_ids=minus_all_ids,
                device=device,
                layers=HARVEST_LAYERS,
                return_prefill_for_rollout=False,
            )
            dt_i = time.perf_counter() - ti

            h_last_f16[i] = res["h_last"].astype(np.float16)
            log_p_plus_f16[i] = res["log_p_plus"].astype(np.float16)
            log_p_minus_f16[i] = res["log_p_minus"].astype(np.float16)
            p_plus_sign[i] = float(res["p_plus_sign"])
            log_sign_ratio[i] = float(res["log_sign_ratio"])

            alloc_now, drv_now = mps_mem_gb()
            peak_mps_alloc = max(peak_mps_alloc, alloc_now)
            peak_mps_driver = max(peak_mps_driver, drv_now)
            if alloc_now > 11.5:
                raise RuntimeError(f"MPS alloc guardrail breached at prompt {i}: {alloc_now:.2f} GB > 11.5 GB")

            meta_records.append(
                {
                    "index": i,
                    "prompt_id": p["prompt_id"],
                    "regime": p["regime"],
                    "group": p["group"],
                    "context": p["context"],
                    "context_category": p["context_category"],
                    "perturbation_name": p["perturbation_name"],
                    "modality": p["modality"],
                    "target_gene": p["target_gene"],
                    "conc_um": p["conc_um"],
                    "combo_parts": p["combo_parts"],
                    "cell_name": "",
                    "cell_description": "",
                    "has_cell_text_in_prompt": False,
                    "seq_len": int(res["seq_len"]),
                    "source_span": res["source_span"],
                    "p_plus_sign": round(float(res["p_plus_sign"]), 6),
                    "log_sign_ratio": round(float(res["log_sign_ratio"]), 4),
                    "elapsed_s": round(dt_i, 3),
                }
            )
            if (i + 1) % 10 == 0 or i == 0 or (i + 1) == n:
                el = time.perf_counter() - t_loop
                rate = el / float(i + 1)
                eta = rate * float(n - (i + 1))
                print(
                    f"[wetlab-harvest] {i+1:2d}/{n} ({p['context']:17s} | {p['perturbation_name']:22s}) "
                    f"seq={res['seq_len']} dt={dt_i:.2f}s | avg={rate:.2f}s/p ETA={eta:.0f}s | "
                    f"MPS={alloc_now:.2f}/{drv_now:.2f} GB",
                    flush=True,
                )
            if (i + 1) % 20 == 0:
                gc.collect()
                torch.mps.empty_cache()

        WETLAB_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            HARVEST_NPZ_PATH,
            layers=np.array(HARVEST_LAYERS, dtype=np.int32),
            h_last_f16=h_last_f16,
            log_p_plus_f16=log_p_plus_f16,
            log_p_minus_f16=log_p_minus_f16,
            p_plus_sign=p_plus_sign,
            log_sign_ratio=log_sign_ratio,
        )
        npz_bytes = int(HARVEST_NPZ_PATH.stat().st_size)
        npz_sha = file_sha256(HARVEST_NPZ_PATH)

        del model
        gc.collect()
        torch.mps.empty_cache()
        mem_rep = prof.report("complete")

    free_end = shutil.disk_usage("/").free / float(1024**3)
    arch_exit = verify_all_14_archives(full_hash=True)
    assert arch_exit["all_intact"] and arch_exit["manifests_verified"] == 14

    meta_payload = {
        "module": "wetlab_scrna_harvest_meta_track_a2",
        "seed": int(DEFAULT_SEED),
        "n_prompts": len(meta_records),
        "layers": list(HARVEST_LAYERS),
        "scrna_source_nll": scrna_source_nll,
        "records": meta_records,
    }
    save_json(HARVEST_META_PATH, meta_payload)

    prov_payload = {
        "module": "wetlab_scrna_harvest_provenance_track_a2",
        "model_repo_id": CELLGEMMA_REPO_ID,
        "model_commit": CELLGEMMA_COMMIT,
        "python_executable": sys.executable,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "n_prompts": len(meta_records),
        "detexted_zero_cell_text_verified": all(
            (r["cell_name"] == "" and r["cell_description"] == "" and not r["has_cell_text_in_prompt"])
            for r in meta_records
        ),
        "layers": list(HARVEST_LAYERS),
        "dominant_plus_id": plus_id,
        "dominant_minus_id": minus_id,
        "scrna_source_nll": scrna_source_nll,
        "mps_alloc_gb": round(peak_mps_alloc, 4),
        "mps_driver_peak_gb": round(peak_mps_driver, 4),
        "memory_report": mem_rep,
        "free_disk_start_gib": free_start,
        "free_disk_final_gib": round(free_end, 3),
        "npz_path": str(HARVEST_NPZ_PATH),
        "npz_bytes": npz_bytes,
        "npz_mb": round(npz_bytes / (1024**2), 3),
        "npz_sha256": npz_sha,
        "archives_14_entry": arch_entry["all_intact"],
        "archives_14_exit": arch_exit["all_intact"],
    }
    save_json(HARVEST_PROV_PATH, prov_payload)
    print(
        f"[wetlab-harvest] ALL DONE in {prov_payload['elapsed_seconds']}s | "
        f"npz={prov_payload['npz_mb']:.2f} MB (sha={npz_sha[:12]}) | "
        f"MPS peak={peak_mps_alloc:.2f}/{peak_mps_driver:.2f} GB | RSS={mem_rep['peak_rss_gb']} GB | "
        f"free disk={free_end:.2f} GiB | 14/14 archives PASS",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A1/A2 scRNA biotype calibration & 40-prompt MPS micro-harvest.")
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Run Track A1 zero-bias scRNA biotype calibration only (zero-torch, builds scrna_calibrated_profiles.json).",
    )
    args = parser.parse_args()
    if args.calibrate_only:
        assert "torch" not in sys.modules
        ensure_raw_tpm_cache()
        res = build_scrna_calibrated_profiles_from_cache(save_outputs=True)
        assert "torch" not in sys.modules
        print(
            f"[track-a1] Calibration COMPLETE in {res['elapsed_seconds']}s | "
            f"Tahoe top-1k mix={res['tahoe_reference_top1000_biotype_mix']} | "
            f"all_other_spearman_eq_1={res['all_other_protein_coding_spearman_eq_1']}",
            flush=True,
        )
        for cname, c in res["contexts"].items():
            m = c["marker_rank_audit"]
            print(
                f"  {cname:18s} | top1k raw={c['top1000_biotype_mix_raw_bulk']} -> cal={c['top1000_biotype_mix_scrna_cal']} | "
                f"top25 MT/ribo: {c['top25_mt_ribo_count_raw_bulk']} -> {c['top25_mt_ribo_count_scrna_cal']} | "
                f"EPHA2:{m['EPHA2']['raw_bulk_rank']}->{m['EPHA2']['scrna_cal_rank']} "
                f"PAX8:{m['PAX8']['raw_bulk_rank']}->{m['PAX8']['scrna_cal_rank']} "
                f"BCL2L1:{m['BCL2L1']['raw_bulk_rank']}->{m['BCL2L1']['scrna_cal_rank']} "
                f"GPNMB:{m['GPNMB']['raw_bulk_rank']}->{m['GPNMB']['scrna_cal_rank']}",
                flush=True,
            )
        return

    run_mps_micro_harvest()


if __name__ == "__main__":
    main()
