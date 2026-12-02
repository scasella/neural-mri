#!/usr/bin/env python3
"""Track 2B: Stage A 2x2 De-Texted Empirical CellGemma-E4B MPS Mini-Harvest.

Runs EXCLUSIVELY under the isolated sidecar ``.venv_cellgemma/bin/python``
(``transformers 5.25.0``) using ``CPUPLEEmbeddingProxy`` (6.07 GB PLE on CPU,
9.39 GB bfloat16 backbone on MPS; active MPS <= 11.5 GB, RSS <= 17.5 GB,
free disk >= 14.0 GiB).

Panel (168 total prompts, ZERO Stage 2 128-token rollouts):
  - 6 authentic empirical human contexts from empirical_cell_profiles.json:
      B-CPAP, IHH-4, TPC-1, FTC-133, Healthy_Thyrocyte, Healthy_Lung_AT2
  - 2 prompt text regimes:
      1. empirical_detexted (PRIMARY): cell_name="", cell_description=""
         (100% empirical 1,000-gene Source: sequence, zero cell text hints!)
      2. empirical_with_text (CONTROL): identical empirical Source: + Wave 2
         cell_name & cell_description.
  - 14 perturbations per (context, regime):
      DMSO, NT_Control_KD,
      NVP-BHG712 (2.5 uM), Tesaglitazar (100 uM), TGX-221 (2.0 uM),
      Marimastat (20 uM), DMH-1 (10 uM), GS-9973 (2.0 uM),
      Navitoclax (1.0 uM), Birinapant (1.0 uM), IFNG (cytokine),
      NVP-BHG712+Navitoclax, NVP-BHG712+Birinapant, GS-9973+IFNG.

Saves compact compressed float16 arrays (< 20 MB, gitignored) to:
  artifacts/cellgemma_mri/depmap_ablation/depmap_live_harvest.npz
and tracked metadata + provenance JSONs to:
  artifacts/cellgemma_mri/depmap_ablation/depmap_harvest_meta.json
  artifacts/cellgemma_mri/depmap_ablation/depmap_harvest_provenance.json
"""

from __future__ import annotations

import gc
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Add scripts/ so we cleanly reuse battle-tested CPUPLEEmbeddingProxy & forward_extract_prompt
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from harvest_cellgemma_wave2 import (  # noqa: E402
    HARVEST_LAYERS,
    MIN_FREE_DISK_GIB,
    check_disk_headroom,
    compute_source_context_nll,
    forward_extract_prompt,
    load_cellgemma_mps_cpu_ple,
    mps_mem_gb,
    resolve_snapshot_dir,
)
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
    build_genetic_perturbation_block,
    wrap_gemma4_turn,
)
from neural_mri.wave3_archives import verify_all_14_archives  # noqa: E402

DEPMAP_DIR = CELLGEMMA_OUT_DIR / "depmap_ablation"
EMPIRICAL_PROFILES_PATH = DEPMAP_DIR / "empirical_cell_profiles.json"

CONTEXT_ORDER: tuple[str, ...] = (
    "B-CPAP",
    "IHH-4",
    "TPC-1",
    "FTC-133",
    "Healthy_Thyrocyte",
    "Healthy_Lung_AT2",
)
REGIME_ORDER: tuple[str, ...] = ("empirical_detexted", "empirical_with_text")


def build_track2b_prompt_manifest(
    empirical_profiles: dict[str, Any],
    kg_sentences: dict[str, str],
) -> list[dict[str, Any]]:
    """Build exact 168-prompt 2x2 ablation manifest (6 contexts x 2 regimes x 14 perturbations)."""
    a21_by_drug = {c["drug"]: c for c in TABLE_A21_COMPOUNDS}
    dmso_txt = build_drug_perturbation_block(
        DMSO_VEHICLE["drug"], DMSO_VEHICLE["smiles"], DMSO_VEHICLE["conc_um"], DMSO_VEHICLE["description"]
    )
    nt_kd_txt = "Gene knockdown: Non-targeting control guide RNA with no human protein-coding gene target."

    def _drug_blk(name: str) -> tuple[str, str, float]:
        if name in a21_by_drug:
            c = a21_by_drug[name]
            return (
                build_drug_perturbation_block(c["drug"], c["smiles"], c["conc_um"], c["description"]),
                c["primary_target"],
                float(c["conc_um"]),
            )
        p = TPC1_PARTNER_COMPOUNDS[name]
        return (
            build_drug_perturbation_block(p["drug"], p["smiles"], p["conc_um"], p["description"]),
            p["target"],
            float(p["conc_um"]),
        )

    nvp_txt, _, _ = _drug_blk("NVP-BHG712")
    tes_txt, _, _ = _drug_blk("Tesaglitazar")
    tgx_txt, _, _ = _drug_blk("TGX-221")
    mar_txt, _, _ = _drug_blk("Marimastat")
    dmh_txt, _, _ = _drug_blk("DMH-1")
    gs9_txt, _, _ = _drug_blk("GS-9973")
    nav_txt, _, _ = _drug_blk("Navitoclax")
    bir_txt, _, _ = _drug_blk("Birinapant")
    ifng_txt = build_genetic_perturbation_block("cytokine", "IFNG", kg_sentences)

    # Exact 14-perturbation panel specified in Track 2B
    pert_panel: list[dict[str, Any]] = [
        {"name": "DMSO", "group": "vehicle", "modality": "drug", "target_gene": "VEHICLE", "conc_um": 0.1, "combo_parts": [], "text": dmso_txt},
        {"name": "NT_Control_KD", "group": "vehicle", "modality": "knockdown", "target_gene": "VEHICLE", "conc_um": 0.0, "combo_parts": [], "text": nt_kd_txt},
        {"name": "NVP-BHG712", "group": "table_a21_drug", "modality": "drug", "target_gene": "EPHA2", "conc_um": 2.5, "combo_parts": [], "text": nvp_txt},
        {"name": "Tesaglitazar", "group": "table_a21_drug", "modality": "drug", "target_gene": "PPARA", "conc_um": 100.0, "combo_parts": [], "text": tes_txt},
        {"name": "TGX-221", "group": "table_a21_drug", "modality": "drug", "target_gene": "PIK3CB", "conc_um": 2.0, "combo_parts": [], "text": tgx_txt},
        {"name": "Marimastat", "group": "table_a21_drug", "modality": "drug", "target_gene": "MMP2", "conc_um": 20.0, "combo_parts": [], "text": mar_txt},
        {"name": "DMH-1", "group": "table_a21_drug", "modality": "drug", "target_gene": "BMPR1B", "conc_um": 10.0, "combo_parts": [], "text": dmh_txt},
        {"name": "GS-9973", "group": "table_a21_drug", "modality": "drug", "target_gene": "SYK", "conc_um": 2.0, "combo_parts": [], "text": gs9_txt},
        {"name": "Navitoclax", "group": "tpc1_partner_single", "modality": "drug", "target_gene": "BCL2L1", "conc_um": 1.0, "combo_parts": [], "text": nav_txt},
        {"name": "Birinapant", "group": "tpc1_partner_single", "modality": "drug", "target_gene": "BIRC2", "conc_um": 1.0, "combo_parts": [], "text": bir_txt},
        {"name": "IFNG", "group": "tpc1_partner_single", "modality": "cytokine", "target_gene": "IFNG", "conc_um": 0.0, "combo_parts": [], "text": ifng_txt},
        {"name": "NVP-BHG712+Navitoclax", "group": "tpc1_combo", "modality": "combo_drug", "target_gene": "EPHA2+BCL2L1", "conc_um": 0.0, "combo_parts": ["NVP-BHG712", "Navitoclax"], "text": f"{nvp_txt}\n\n{nav_txt}"},
        {"name": "NVP-BHG712+Birinapant", "group": "tpc1_combo", "modality": "combo_drug", "target_gene": "EPHA2+BIRC2", "conc_um": 0.0, "combo_parts": ["NVP-BHG712", "Birinapant"], "text": f"{nvp_txt}\n\n{bir_txt}"},
        {"name": "GS-9973+IFNG", "group": "tpc1_combo", "modality": "combo_drug", "target_gene": "SYK+IFNG", "conc_um": 0.0, "combo_parts": ["GS-9973", "IFNG"], "text": f"{gs9_txt}\n\n{ifng_txt}"},
    ]
    assert len(pert_panel) == 14

    prompts: list[dict[str, Any]] = []
    ctxs = empirical_profiles["contexts"]
    for regime in REGIME_ORDER:
        for cname in CONTEXT_ORDER:
            ctx = ctxs[cname]
            if regime == "empirical_detexted":
                cell_name = ""
                cell_desc = ""
            else:
                cell_name = str(ctx["cell_id_label"])
                cell_desc = str(ctx["description"])

            for p in pert_panel:
                user_prompt = build_cellgemma_user_prompt(
                    p["text"],
                    ctx["source_genes"],
                    cell_name=cell_name,
                    cell_description=cell_desc,
                    mean_global_genes=ctx["mean_global_genes"],
                )
                wrapped = wrap_gemma4_turn(user_prompt)
                if regime == "empirical_detexted":
                    assert cell_name == "" and cell_desc == ""
                    assert "Cell name:" not in wrapped, "Leaked Cell name into de-texted prompt!"
                    assert "Cell line description:" not in wrapped, "Leaked Cell line description into de-texted prompt!"
                else:
                    assert "Cell name:" in wrapped and "Cell line description:" in wrapped

                prompts.append(
                    {
                        "prompt_id": f"{regime}__{p['name']}__{cname}",
                        "regime": regime,
                        "group": p["group"],
                        "context": cname,
                        "context_category": ctx["category"],
                        "perturbation_name": p["name"],
                        "modality": p["modality"],
                        "target_gene": p["target_gene"],
                        "conc_um": float(p["conc_um"]),
                        "combo_parts": list(p["combo_parts"]),
                        "cell_name": cell_name,
                        "cell_description": cell_desc,
                        "has_cell_text_in_prompt": bool(cell_name or cell_desc),
                        "prompt_text": wrapped,
                    }
                )

    assert len(prompts) == 168, f"Expected 168 prompts, got {len(prompts)}"
    assert sum(1 for x in prompts if x["regime"] == "empirical_detexted") == 84
    assert sum(1 for x in prompts if x["regime"] == "empirical_with_text") == 84
    return prompts


def main() -> None:
    t_start = time.perf_counter()
    free_start = check_disk_headroom("track2b_start")
    print(f"[depmap-harvest] Starting Track 2B 168-prompt MPS mini-harvest | free disk={free_start:.2f} GiB", flush=True)

    # 1. Verify all 14/14 immutable SHA-256 archives before starting
    arch_entry = verify_all_14_archives(full_hash=True)
    assert arch_entry["all_intact"] and arch_entry["manifests_verified"] == 14, f"Archive check failed: {arch_entry}"
    print(
        f"[depmap-harvest] Archive check PASS: {arch_entry['manifests_verified']}/14 manifests "
        f"({arch_entry['total_files_verified']} locked files intact).",
        flush=True,
    )

    if not EMPIRICAL_PROFILES_PATH.is_file():
        raise FileNotFoundError(f"Missing Track 2A empirical profiles: {EMPIRICAL_PROFILES_PATH}")
    empirical_profiles = read_json(EMPIRICAL_PROFILES_PATH)

    # Load canonical 19,881 HGNC gene IDs from locked Wave 1 gene atlas cache
    w1_cache = np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False)
    try:
        canonical_genes = [str(s) for s in w1_cache["gene_symbols"]]
        canonical_ids = w1_cache["gene_ids"].astype(np.int64)
    finally:
        w1_cache.close()

    snap_dir = resolve_snapshot_dir()
    kg_sentences = read_json(snap_dir / "kg_sentences.json")
    prompts = build_track2b_prompt_manifest(empirical_profiles, kg_sentences)
    print(f"[depmap-harvest] Built {len(prompts)} prompts (84 empirical_detexted + 84 empirical_with_text).", flush=True)

    with PhaseMemoryProfiler(
        out_path=DEPMAP_DIR / "memory_depmap_harvest.json",
        limit_bytes=17_500_000_000,
    ) as prof:
        model, tokenizer, device = load_cellgemma_mps_cpu_ple(snap_dir)
        alloc_init, drv_init = mps_mem_gb()

        # Resolve exact sign token IDs matching Wave 2 sanity gate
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

        # Measure unperturbed CellGemma NLL on each authentic empirical Source: (256 genes)
        empirical_source_nll: dict[str, float] = {}
        for cname in CONTEXT_ORDER:
            src_g = empirical_profiles["contexts"][cname]["source_genes"]
            empirical_source_nll[cname] = compute_source_context_nll(model, tokenizer, src_g, device=device)
        print(f"[depmap-harvest] Empirical Source: NLLs = {empirical_source_nll}", flush=True)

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
                    "cell_name": p["cell_name"],
                    "cell_description": p["cell_description"],
                    "has_cell_text_in_prompt": p["has_cell_text_in_prompt"],
                    "seq_len": int(res["seq_len"]),
                    "source_span": res["source_span"],
                    "p_plus_sign": round(float(res["p_plus_sign"]), 6),
                    "log_sign_ratio": round(float(res["log_sign_ratio"]), 4),
                    "elapsed_s": round(dt_i, 3),
                }
            )

            if (i + 1) % 14 == 0 or i == 0 or (i + 1) == n:
                elapsed_tot = time.perf_counter() - t_loop
                rate = elapsed_tot / float(i + 1)
                eta = rate * float(n - (i + 1))
                print(
                    f"[depmap-harvest] {i+1:3d}/{n} ({p['regime']:19s} | {p['context']:17s} | {p['perturbation_name']:22s}) "
                    f"seq={res['seq_len']} dt={dt_i:.2f}s | avg={rate:.2f}s/p ETA={eta:.0f}s | "
                    f"MPS={alloc_now:.2f}/{drv_now:.2f} GB",
                    flush=True,
                )
            if (i + 1) % 28 == 0:
                gc.collect()
                torch.mps.empty_cache()

        # Save compact compressed .npz (< 20 MB!)
        DEPMAP_DIR.mkdir(parents=True, exist_ok=True)
        npz_path = DEPMAP_DIR / "depmap_live_harvest.npz"
        np.savez_compressed(
            npz_path,
            layers=np.array(HARVEST_LAYERS, dtype=np.int32),
            h_last_f16=h_last_f16,
            log_p_plus_f16=log_p_plus_f16,
            log_p_minus_f16=log_p_minus_f16,
            p_plus_sign=p_plus_sign,
            log_sign_ratio=log_sign_ratio,
        )
        npz_bytes = int(npz_path.stat().st_size)
        npz_sha = file_sha256(npz_path)

        # Free MPS model before final disk & archive checks
        del model
        gc.collect()
        torch.mps.empty_cache()

        mem_rep = prof.report("complete")

    free_end = shutil.disk_usage("/").free / float(1024**3)
    arch_exit = verify_all_14_archives(full_hash=True)
    assert arch_exit["all_intact"] and arch_exit["manifests_verified"] == 14

    meta_payload = {
        "module": "depmap_ablation_harvest_meta",
        "seed": int(DEFAULT_SEED),
        "n_prompts": len(meta_records),
        "n_detexted": sum(1 for r in meta_records if r["regime"] == "empirical_detexted"),
        "n_with_text": sum(1 for r in meta_records if r["regime"] == "empirical_with_text"),
        "layers": list(HARVEST_LAYERS),
        "empirical_source_nll": empirical_source_nll,
        "records": meta_records,
    }
    save_json(DEPMAP_DIR / "depmap_harvest_meta.json", meta_payload)

    prov_payload = {
        "module": "depmap_ablation_harvest_provenance",
        "model_repo_id": CELLGEMMA_REPO_ID,
        "model_commit": CELLGEMMA_COMMIT,
        "python_executable": sys.executable,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "n_prompts": len(meta_records),
        "n_detexted": meta_payload["n_detexted"],
        "n_with_text": meta_payload["n_with_text"],
        "detexted_zero_cell_text_verified": all(
            (r["cell_name"] == "" and r["cell_description"] == "" and not r["has_cell_text_in_prompt"])
            for r in meta_records
            if r["regime"] == "empirical_detexted"
        ),
        "layers": list(HARVEST_LAYERS),
        "dominant_plus_id": plus_id,
        "dominant_minus_id": minus_id,
        "empirical_source_nll": empirical_source_nll,
        "mps_alloc_gb": round(peak_mps_alloc, 4),
        "mps_driver_peak_gb": round(peak_mps_driver, 4),
        "memory_report": mem_rep,
        "free_disk_start_gib": free_start,
        "free_disk_final_gib": round(free_end, 3),
        "npz_path": str(npz_path),
        "npz_bytes": npz_bytes,
        "npz_mb": round(npz_bytes / (1024**2), 3),
        "npz_sha256": npz_sha,
        "archives_14_entry": arch_entry["all_intact"],
        "archives_14_exit": arch_exit["all_intact"],
    }
    save_json(DEPMAP_DIR / "depmap_harvest_provenance.json", prov_payload)
    print(
        f"[depmap-harvest] ALL DONE in {prov_payload['elapsed_seconds']}s | "
        f"npz={prov_payload['npz_mb']:.2f} MB (sha={npz_sha[:12]}) | "
        f"MPS peak={peak_mps_alloc:.2f}/{peak_mps_driver:.2f} GB | RSS={mem_rep['peak_rss_gb']} GB | "
        f"free disk={free_end:.2f} GiB | 14/14 archives PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
