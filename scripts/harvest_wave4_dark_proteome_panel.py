#!/usr/bin/env python3
"""Track B2 Stage A: 120-Prompt Multi-Pathway Strictly De-Texted CellGemma-E4B MPS Harvest.

Runs EXCLUSIVELY under the isolated sidecar ``.venv_cellgemma/bin/python``
(transformers 5.25.0) using ``CPUPLEEmbeddingProxy`` (CPU offload of the 6.07 GB
``embed_tokens_per_layer`` table; flat ~9.4 GB MPS allocation, peak RSS <= 17.5 GB,
free disk >= 14.0 GiB).

Design:
  - 4 diverse empirical scRNA-calibrated human cellular contexts from Track A
    (``scrna_calibrated_profiles.json``: B-CPAP, TPC-1, Healthy_Lung_AT2, Healthy_Thyrocyte)
    with strictly verified ``cell_name == ""`` and ``cell_description == ""``.
  - 30 conditions per context = 120 prompts total:
      * 2 vehicles: DMSO (drug vehicle) and NT_Control_KD (genetic/cytokine control)
      * 28 canonical single-pathway chemical & genetic/cytokine perturbations spanning
        all 14 major functional pathways (2 independent perturbations per pathway!):
          1. Proteasome            : Bortezomib, MG132
          2. OXPHOS                : Oligomycin A, Rotenone
          3. Chaperone_UPR         : Tunicamycin, Thapsigargin
          4. Cell_Cycle_Mitosis    : Palbociclib, Nocodazole
          5. Apoptosis             : Venetoclax, Staurosporine
          6. Ferroptosis_Redox     : Erastin, RSL3
          7. Interferon_ISG        : IFNG (cytokine), IFNA2 (cytokine)
          8. MAPK_RTK              : Trametinib, Erlotinib
          9. BMP_SMAD              : BMP4 (cytokine), LDN-193189
         10. MMP_ADAM_ECM          : Ilomastat, TGFB1 (cytokine)
         11. Lysosome_Melanocyte_GPNMB : Bafilomycin A1, Torin-1
         12. Antigen_Presentation  : Vorinostat, CIITA_OE (gene activation)
         13. DNA_Repair            : Etoposide, Olaparib
         14. Ribosome              : Homoharringtonine, Cycloheximide
  - Saves gitignored ``artifacts/wave4_discovery/dark_proteome_harvest.npz`` (float16
    ``log_p_plus_f16``, ``log_p_minus_f16``, ``h_l23_l35_f16``; <= 25 MB) and tracked
    ``dark_proteome_harvest_meta.json`` & ``dark_proteome_harvest_provenance.json``.
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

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
    build_cellgemma_user_prompt,
    build_drug_perturbation_block,
    build_genetic_perturbation_block,
    wrap_gemma4_turn,
)
from neural_mri.cellgemma.wetlab_nomination import SCRNA_PROFILES_PATH, WETLAB_CONTEXTS  # noqa: E402
from neural_mri.wave3_archives import verify_all_15_archives  # noqa: E402
from neural_mri.wave4_discovery import WAVE4_OUT_DIR, assert_disk_headroom  # noqa: E402

DARK_HARVEST_LAYERS: tuple[int, ...] = (23, 35)

# 28 canonical single-pathway perturbations (2 per pathway x 14 pathways) with verified PubChem SMILES
DARK_PANEL_PERTURBATIONS: list[dict[str, Any]] = [
    # 1. Proteasome
    {
        "name": "Bortezomib",
        "pathway": "Proteasome",
        "modality": "drug",
        "target_gene": "PSMB5",
        "conc_um": 0.05,
        "smiles": "B([C@H](CC(C)C)NC(=O)[C@H](CC1=CC=CC=C1)NC(=O)C2=NC=CN=C2)(O)O",
        "description": "Reversible 20S proteasome chymotrypsin-like PSMB5 subunit inhibitor.",
    },
    {
        "name": "MG132",
        "pathway": "Proteasome",
        "modality": "drug",
        "target_gene": "PSMB5",
        "conc_um": 1.0,
        "smiles": "CC(C)C[C@@H](C=O)NC(=O)[C@@H](CC(C)C)NC(=O)[C@@H](CC(C)C)NC(=O)OCC1=CC=CC=C1",
        "description": "Cell-permeable peptide aldehyde 26S proteasome inhibitor.",
    },
    # 2. OXPHOS
    {
        "name": "Oligomycin_A",
        "pathway": "OXPHOS",
        "modality": "drug",
        "target_gene": "ATP5F1A",
        "conc_um": 1.0,
        "smiles": "CC[C@@H]1CC[C@H](O[C@]2(CC[C@@H]([C@H](O2)[C@@H](C)O)C)O1)[C@H](C)C(=O)[C@H](C)[C@@H](O)[C@H](C)/C=C/C=C/[C@@H](C)[C@@H](O)C[C@H](C)[C@H](O)[C@H](C)C(=O)O",
        "description": "Mitochondrial F0F1-ATP synthase proton-channel oxidative phosphorylation inhibitor.",
    },
    {
        "name": "Rotenone",
        "pathway": "OXPHOS",
        "modality": "drug",
        "target_gene": "NDUFS1",
        "conc_um": 0.5,
        "smiles": "CC(=C)[C@H]1CC2=C(O1)C=CC3=C2O[C@@H]4COC5=CC(=C(C=C5[C@@H]4C3=O)OC)OC",
        "description": "Mitochondrial respiratory chain Complex I (NADH dehydrogenase) inhibitor.",
    },
    # 3. Chaperone_UPR
    {
        "name": "Tunicamycin",
        "pathway": "Chaperone_UPR",
        "modality": "drug",
        "target_gene": "DPAGT1",
        "conc_um": 2.0,
        "smiles": "CC(C)CCCCCCCC/C=C/C(=O)N[C@@H]1[C@H]([C@@H]([C@H](O[C@@H]1O[C@@H]2[C@@H]([C@H]([C@H](O[C@@H]2O[C@H](CC[C@@H]([C@H](C(=O)O)O)O)[C@@H]3[C@H]([C@H]([C@@H](O3)N4C=CC(=O)NC4=O)O)O)CO)O)O)NC(=O)C)O)O",
        "description": "N-linked protein glycosylation inhibitor triggering ER unfolded protein response (UPR).",
    },
    {
        "name": "Thapsigargin",
        "pathway": "Chaperone_UPR",
        "modality": "drug",
        "target_gene": "ATP2A2",
        "conc_um": 0.5,
        "smiles": "CCCCCCCC(=O)O[C@H]1C(=C2[C@@H](C(=O)O[C@H]2[C@@](C1)(C)O)[C@](C)([C@@H]([C@H](C3=C(C1)C)OC(=O)CCC)OC(=O)/C(=C/C)/C)O)C",
        "description": "Selective sarco/endoplasmic reticulum Ca2+-ATPase (SERCA) inhibitor inducing ER stress and UPR.",
    },
    # 4. Cell_Cycle_Mitosis
    {
        "name": "Palbociclib",
        "pathway": "Cell_Cycle_Mitosis",
        "modality": "drug",
        "target_gene": "CDK4",
        "conc_um": 1.0,
        "smiles": "CC1=C(C(=O)N(C2=NC(=NC=C12)NC3=NC=C(C=C3)N4CCNCC4)C5CCCC5)C(=O)C",
        "description": "Selective cyclin-dependent kinase CDK4/CDK6 inhibitor inducing G1 cell-cycle arrest.",
    },
    {
        "name": "Nocodazole",
        "pathway": "Cell_Cycle_Mitosis",
        "modality": "drug",
        "target_gene": "TUBB",
        "conc_um": 0.5,
        "smiles": "COC(=O)NC1=NC2=C(N1)C=C(C=C2)C(=O)C3=CC=CS3",
        "description": "Microtubule polymerization inhibitor arresting cells in G2/M mitosis.",
    },
    # 5. Apoptosis
    {
        "name": "Venetoclax",
        "pathway": "Apoptosis",
        "modality": "drug",
        "target_gene": "BCL2",
        "conc_um": 1.0,
        "smiles": "CC1(CCC(=C(C1)C2=CC=C(C=C2)Cl)CN3CCN(CC3)C4=CC=C(C=C4)C(=O)NS(=O)(=O)C5=CC(=C(C=C5)NCC6CCOCC6)[N+](=O)[O-])C",
        "description": "Selective BCL2 BH3-mimetic small molecule promoting intrinsic mitochondrial apoptosis.",
    },
    {
        "name": "Staurosporine",
        "pathway": "Apoptosis",
        "modality": "drug",
        "target_gene": "PRKCA",
        "conc_um": 0.2,
        "smiles": "C[C@@]12[C@@H]([C@@H](C[C@@H](O1)N3C4=CC=CC=C4C5=C6C(=C7C8=CC=CC=C8N2C7=C53)CNC6=O)NC)OC",
        "description": "Potent pan-kinase inhibitor inducing rapid caspase-dependent apoptosis.",
    },
    # 6. Ferroptosis_Redox
    {
        "name": "Erastin",
        "pathway": "Ferroptosis_Redox",
        "modality": "drug",
        "target_gene": "SLC7A11",
        "conc_um": 5.0,
        "smiles": "CCOC1=CC=CC=C1N2C(=NC3=CC=CC=C3C2=O)CN4CCN(CC4)C(=O)COC5=CC=C(C=C5)Cl",
        "description": "System xc- (SLC7A11) cystine-glutamate antiporter inhibitor triggering glutathione depletion and ferroptosis.",
    },
    {
        "name": "RSL3",
        "pathway": "Ferroptosis_Redox",
        "modality": "drug",
        "target_gene": "GPX4",
        "conc_um": 0.5,
        "smiles": "COC(=O)C1=CC=C(C=C1)[C@H]2C3=C(CCN2C(=O)CCl)C4=CC=CC=C4N3",
        "description": "Covalent glutathione peroxidase 4 (GPX4) inhibitor inducing lipid peroxidation and ferroptosis.",
    },
    # 7. Interferon_ISG
    {
        "name": "IFNG",
        "pathway": "Interferon_ISG",
        "modality": "cytokine",
        "target_gene": "IFNG",
        "conc_um": 0.0,
        "smiles": "",
        "description": "Type II interferon-gamma cytokine activating JAK1/2-STAT1 antiviral and ISG transcription.",
    },
    {
        "name": "IFNA2",
        "pathway": "Interferon_ISG",
        "modality": "cytokine",
        "target_gene": "IFNA2",
        "conc_um": 0.0,
        "smiles": "",
        "description": "Type I interferon-alpha-2 cytokine activating IFNAR-STAT1/STAT2/IRF9 ISGF3 signaling.",
    },
    # 8. MAPK_RTK
    {
        "name": "Trametinib",
        "pathway": "MAPK_RTK",
        "modality": "drug",
        "target_gene": "MAP2K1",
        "conc_um": 0.1,
        "smiles": "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC=CC(=C4)NC(=O)C)C5CC5",
        "description": "Allosteric MEK1/MEK2 (MAP2K1/MAP2K2) inhibitor blocking MAPK/ERK signaling.",
    },
    {
        "name": "Erlotinib",
        "pathway": "MAPK_RTK",
        "modality": "drug",
        "target_gene": "EGFR",
        "conc_um": 2.0,
        "smiles": "COCCOC1=C(C=C2C(=C1)C(=NC=N2)NC3=CC=CC(=C3)C#C)OCCOC",
        "description": "Reversible epidermal growth factor receptor (EGFR) tyrosine kinase inhibitor.",
    },
    # 9. BMP_SMAD
    {
        "name": "BMP4",
        "pathway": "BMP_SMAD",
        "modality": "cytokine",
        "target_gene": "BMP4",
        "conc_um": 0.0,
        "smiles": "",
        "description": "Bone morphogenetic protein 4 ligand activating BMPR1A/BMPR2-SMAD1/5/8-ID1/2/3 signaling.",
    },
    {
        "name": "LDN-193189",
        "pathway": "BMP_SMAD",
        "modality": "drug",
        "target_gene": "ACVR1",
        "conc_um": 0.5,
        "smiles": "C1CN(CCN1)C2=CC=C(C=C2)C3=CN4C(=C(C=N4)C5=CC=NC6=CC=CC=C56)N=C3",
        "description": "Selective BMP type I receptor ALK2/ALK3 (ACVR1/BMPR1A) kinase inhibitor blocking SMAD1/5/8.",
    },
    # 10. MMP_ADAM_ECM
    {
        "name": "Ilomastat",
        "pathway": "MMP_ADAM_ECM",
        "modality": "drug",
        "target_gene": "MMP2",
        "conc_um": 10.0,
        "smiles": "CC(C)C[C@H](CC(=O)NO)C(=O)N[C@@H](CC1=CNC2=CC=CC=C21)C(=O)NC",
        "description": "Broad-spectrum hydroxamate matrix metalloproteinase and ADAM sheddase inhibitor (GM6001).",
    },
    {
        "name": "TGFB1",
        "pathway": "MMP_ADAM_ECM",
        "modality": "cytokine",
        "target_gene": "TGFB1",
        "conc_um": 0.0,
        "smiles": "",
        "description": "Transforming growth factor beta-1 cytokine driving extracellular matrix remodeling, collagens, and EMT.",
    },
    # 11. Lysosome_Melanocyte_GPNMB (Lysosome / Autophagy)
    {
        "name": "Bafilomycin_A1",
        "pathway": "Lysosome_Melanocyte_GPNMB",
        "modality": "drug",
        "target_gene": "ATP6V0A1",
        "conc_um": 0.05,
        "smiles": "C/C/1=C\\C=C\\[C@@H]([C@@H](C[C@@H]([C@@H]([C@H]([C@@H]([C@H](C(=O)O[C@H]([C@H](C1)OC)[C@H](C)[C@H]2[C@@H]([C@H](C[C@](O2)(C[C@H](C)O)O)O)C)C)O)C)O)C)OC)C",
        "description": "Macrolide vacuolar H+-ATPase (V-ATPase) inhibitor blocking lysosomal acidification and autophagic flux.",
    },
    {
        "name": "Torin-1",
        "pathway": "Lysosome_Melanocyte_GPNMB",
        "modality": "drug",
        "target_gene": "MTOR",
        "conc_um": 0.25,
        "smiles": "CCC(=O)N1CCN(CC1)C2=CC(=C(C=C2)N3C4=C5C=C(C=CC5=NC=C4C=CC3=O)C6=CC7=CC=CC=C7N=C6)C(F)(F)F",
        "description": "ATP-competitive mTORC1/mTORC2 catalytic inhibitor activating TFEB lysosomal biogenesis and autophagy.",
    },
    # 12. Antigen_Presentation
    {
        "name": "Vorinostat",
        "pathway": "Antigen_Presentation",
        "modality": "drug",
        "target_gene": "HDAC1",
        "conc_um": 2.0,
        "smiles": "C1=CC=C(C=C1)NC(=O)CCCCCCC(=O)NO",
        "description": "Pan-histone deacetylase (HDAC) inhibitor (SAHA) enhancing chromatin accessibility and MHC antigen presentation.",
    },
    {
        "name": "CIITA_OE",
        "pathway": "Antigen_Presentation",
        "modality": "activation",
        "target_gene": "CIITA",
        "conc_um": 0.0,
        "smiles": "",
        "description": "CRISPRa transcriptional activation of CIITA, master transactivator of MHC class II and HLA antigen presentation.",
    },
    # 13. DNA_Repair
    {
        "name": "Etoposide",
        "pathway": "DNA_Repair",
        "modality": "drug",
        "target_gene": "TOP2A",
        "conc_um": 5.0,
        "smiles": "C[C@@H]1OC[C@@H]2[C@@H](O1)[C@@H]([C@H]([C@@H](O2)O[C@H]3[C@H]4COC(=O)[C@@H]4[C@H](C5=CC6=C(C=C35)OCO6)C7=CC(=C(C(=C7)OC)O)OC)O)O",
        "description": "Topoisomerase II poison generating DNA double-strand breaks and p53/ATM DNA damage response.",
    },
    {
        "name": "Olaparib",
        "pathway": "DNA_Repair",
        "modality": "drug",
        "target_gene": "PARP1",
        "conc_um": 5.0,
        "smiles": "C1CC1C(=O)N2CCN(CC2)C(=O)C3=C(C=CC(=C3)CC4=NNC(=O)C5=CC=CC=C54)F",
        "description": "Selective poly(ADP-ribose) polymerase PARP1/PARP2 DNA base-excision repair inhibitor.",
    },
    # 14. Ribosome
    {
        "name": "Homoharringtonine",
        "pathway": "Ribosome",
        "modality": "drug",
        "target_gene": "RPL3",
        "conc_um": 0.5,
        "smiles": "CC(C)(CCCC(CC(=O)OC)(C(=O)O[C@H]1C(=C[C@]23[C@@H]1C4=CC5=C(C=C4CCN2CCC3)OCO5)OC)O)O",
        "description": "Ribosomal A-site peptidyl-transferase inhibitor halting eukaryotic translation elongation.",
    },
    {
        "name": "Cycloheximide",
        "pathway": "Ribosome",
        "modality": "drug",
        "target_gene": "RPL36A",
        "conc_um": 5.0,
        "smiles": "C[C@H]1C[C@@H](C(=O)[C@@H](C1)[C@H](CC2CC(=O)NC(=O)C2)O)C",
        "description": "Eukaryotic 60S ribosomal E-site inhibitor blocking translational elongation.",
    },
]


def build_dark_proteome_prompt_manifest(
    scrna_profiles: dict[str, Any],
    kg_sentences: dict[str, str],
) -> list[dict[str, Any]]:
    """Build 120 strictly de-texted prompts (4 empirical scRNA-calibrated contexts x 30 conditions)."""
    dmso_txt = build_drug_perturbation_block(
        DMSO_VEHICLE["drug"], DMSO_VEHICLE["smiles"], DMSO_VEHICLE["conc_um"], DMSO_VEHICLE["description"]
    )
    nt_kd_txt = "Gene knockdown: Non-targeting control guide RNA with no human protein-coding gene target."

    conditions: list[dict[str, Any]] = [
        {
            "name": "DMSO",
            "pathway": "Vehicle",
            "modality": "drug",
            "target_gene": "VEHICLE",
            "conc_um": 0.1,
            "text": dmso_txt,
        },
        {
            "name": "NT_Control_KD",
            "pathway": "Vehicle",
            "modality": "knockdown",
            "target_gene": "VEHICLE",
            "conc_um": 0.0,
            "text": nt_kd_txt,
        },
    ]

    for p in DARK_PANEL_PERTURBATIONS:
        if p["modality"] == "drug":
            ptxt = build_drug_perturbation_block(p["name"], p["smiles"], p["conc_um"], p["description"])
        else:
            ptxt = build_genetic_perturbation_block(p["modality"], p["target_gene"], kg_sentences, max_triples=18)
        conditions.append(
            {
                "name": p["name"],
                "pathway": p["pathway"],
                "modality": p["modality"],
                "target_gene": p["target_gene"],
                "conc_um": float(p["conc_um"]),
                "text": ptxt,
            }
        )

    assert len(conditions) == 30
    ctxs = scrna_profiles["contexts"]
    prompts: list[dict[str, Any]] = []
    for cname in WETLAB_CONTEXTS:
        ctx = ctxs[cname]
        for c in conditions:
            user_prompt = build_cellgemma_user_prompt(
                c["text"],
                ctx["source_genes"],
                cell_name="",
                cell_description="",
                mean_global_genes=ctx["mean_global_genes"],
            )
            wrapped = wrap_gemma4_turn(user_prompt)
            assert "Cell name:" not in wrapped, "Leaked Cell name into de-texted Dark-Proteome prompt!"
            assert "Cell line description:" not in wrapped, "Leaked Cell description into Dark-Proteome prompt!"
            prompts.append(
                {
                    "prompt_id": f"dark_panel__{c['pathway']}__{c['name']}__{cname}",
                    "context": cname,
                    "perturbation_name": c["name"],
                    "pathway": c["pathway"],
                    "modality": c["modality"],
                    "target_gene": c["target_gene"],
                    "conc_um": c["conc_um"],
                    "cell_name": "",
                    "cell_description": "",
                    "has_cell_text_in_prompt": False,
                    "prompt_text": wrapped,
                }
            )
    assert len(prompts) == 120
    return prompts


def main() -> None:
    import torch
    from harvest_cellgemma_wave2 import (
        forward_extract_prompt,
        load_cellgemma_mps_cpu_ple,
        mps_mem_gb,
        resolve_snapshot_dir,
    )

    t_start = time.perf_counter()
    free_start = assert_disk_headroom("track_b2_harvest_start")
    arch_entry = verify_all_15_archives(full_hash=True)
    assert arch_entry["all_intact"] and arch_entry["manifests_verified"] == 15

    scrna_profiles = read_json(SCRNA_PROFILES_PATH)
    snap_dir = resolve_snapshot_dir()
    kg_sentences = read_json(snap_dir / "kg_sentences.json")
    prompts = build_dark_proteome_prompt_manifest(scrna_profiles, kg_sentences)

    with np.load(CELLGEMMA_OUT_DIR / "gene_atlas_cache.npz", allow_pickle=False) as w1_cache:
        canonical_genes = [str(s) for s in w1_cache["gene_symbols"]]
        canonical_ids = w1_cache["gene_ids"].astype(np.int64)

    WAVE4_OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = WAVE4_OUT_DIR / "dark_proteome_harvest.npz"
    meta_path = WAVE4_OUT_DIR / "dark_proteome_harvest_meta.json"
    prov_path = WAVE4_OUT_DIR / "dark_proteome_harvest_provenance.json"

    print(
        f"[dark-harvest] Starting Track B2 120-prompt strictly de-texted MPS harvest | free={free_start:.2f} GiB",
        flush=True,
    )

    with PhaseMemoryProfiler(
        out_path=WAVE4_OUT_DIR / "memory_dark_proteome_harvest.json",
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

        n = len(prompts)
        n_genes = len(canonical_genes)
        h_l23_l35_f16 = np.zeros((n, len(DARK_HARVEST_LAYERS), 2560), dtype=np.float16)
        log_p_plus_f16 = np.zeros((n, n_genes), dtype=np.float16)
        log_p_minus_f16 = np.zeros((n, n_genes), dtype=np.float16)
        p_plus_sign = np.zeros(n, dtype=np.float32)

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
                layers=DARK_HARVEST_LAYERS,
                return_prefill_for_rollout=False,
            )
            dt_i = time.perf_counter() - ti

            h_l23_l35_f16[i] = res["h_last"].astype(np.float16)
            log_p_plus_f16[i] = res["log_p_plus"].astype(np.float16)
            log_p_minus_f16[i] = res["log_p_minus"].astype(np.float16)
            p_plus_sign[i] = float(res["p_plus_sign"])

            alloc_now, drv_now = mps_mem_gb()
            peak_mps_alloc = max(peak_mps_alloc, alloc_now)
            peak_mps_driver = max(peak_mps_driver, drv_now)
            if alloc_now > 11.5:
                raise RuntimeError(f"MPS alloc guardrail breached at prompt {i}: {alloc_now:.2f} GB > 11.5 GB")

            meta_records.append(
                {
                    "index": i,
                    "prompt_id": p["prompt_id"],
                    "context": p["context"],
                    "perturbation_name": p["perturbation_name"],
                    "pathway": p["pathway"],
                    "modality": p["modality"],
                    "target_gene": p["target_gene"],
                    "conc_um": p["conc_um"],
                    "cell_name": "",
                    "cell_description": "",
                    "has_cell_text_in_prompt": False,
                    "seq_len": int(res["seq_len"]),
                    "p_plus_sign": round(float(res["p_plus_sign"]), 6),
                    "elapsed_s": round(dt_i, 3),
                }
            )
            if (i + 1) % 15 == 0 or i == 0 or (i + 1) == n:
                el = time.perf_counter() - t_loop
                rate = el / float(i + 1)
                eta = rate * float(n - (i + 1))
                print(
                    f"[dark-harvest] {i+1:3d}/{n} ({p['context']:17s} | {p['pathway']:18s} | {p['perturbation_name']:17s}) "
                    f"seq={res['seq_len']} dt={dt_i:.2f}s | avg={rate:.2f}s/p ETA={eta:.0f}s | "
                    f"MPS={alloc_now:.2f}/{drv_now:.2f} GB",
                    flush=True,
                )
            if (i + 1) % 24 == 0:
                gc.collect()
                torch.mps.empty_cache()

        np.savez_compressed(
            npz_path,
            layers=np.array(DARK_HARVEST_LAYERS, dtype=np.int32),
            h_l23_l35_f16=h_l23_l35_f16,
            log_p_plus_f16=log_p_plus_f16,
            log_p_minus_f16=log_p_minus_f16,
            p_plus_sign=p_plus_sign,
        )
        npz_bytes = int(npz_path.stat().st_size)
        npz_mb = round(npz_bytes / (1024**2), 3)
        assert npz_mb <= 25.0, f"Dark-proteome harvest npz {npz_mb} MB exceeded 25 MB limit!"
        npz_sha = file_sha256(npz_path)

        del model
        gc.collect()
        torch.mps.empty_cache()
        mem_rep = prof.report("complete")

    free_end = assert_disk_headroom("track_b2_harvest_end")
    arch_exit = verify_all_15_archives(full_hash=True)
    assert arch_exit["all_intact"] and arch_exit["manifests_verified"] == 15

    save_json(
        meta_path,
        {
            "module": "wave4_dark_proteome_harvest_meta",
            "seed": int(DEFAULT_SEED),
            "n_prompts": len(meta_records),
            "n_contexts": len(WETLAB_CONTEXTS),
            "n_conditions": 30,
            "n_pathways": 14,
            "layers": list(DARK_HARVEST_LAYERS),
            "records": meta_records,
        },
    )
    prov = {
        "module": "wave4_dark_proteome_harvest_provenance",
        "model_repo_id": CELLGEMMA_REPO_ID,
        "model_commit": CELLGEMMA_COMMIT,
        "python_executable": sys.executable,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "n_prompts": len(meta_records),
        "detexted_zero_cell_text_verified": all(
            (r["cell_name"] == "" and r["cell_description"] == "" and not r["has_cell_text_in_prompt"])
            for r in meta_records
        ),
        "layers": list(DARK_HARVEST_LAYERS),
        "mps_alloc_gb": round(peak_mps_alloc, 4),
        "mps_driver_peak_gb": round(peak_mps_driver, 4),
        "memory_report": mem_rep,
        "free_disk_start_gib": free_start,
        "free_disk_final_gib": free_end,
        "npz_path": str(npz_path),
        "npz_bytes": npz_bytes,
        "npz_mb": npz_mb,
        "npz_sha256": npz_sha,
        "archives_15_entry": arch_entry["all_intact"],
        "archives_15_exit": arch_exit["all_intact"],
    }
    save_json(prov_path, prov)
    print(
        f"[dark-harvest] ALL DONE in {prov['elapsed_seconds']}s | npz={npz_mb:.2f} MB | "
        f"MPS={peak_mps_alloc:.2f}/{peak_mps_driver:.2f} GB | RSS={mem_rep['peak_rss_gb']} GB | "
        f"free={free_end:.2f} GiB | 15/15 archives PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
