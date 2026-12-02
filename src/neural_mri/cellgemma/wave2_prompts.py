"""CellGemma Wave 2 Prompt Banks, Verified SMILES, Cell Contexts & 64-Case Bio Atlas.

ZERO-TORCH GUARANTEE:
  Pure Python stdlib + NumPy only. Imported cleanly by both the Stage A sidecar
  MPS harvester (``.venv_cellgemma``) and the Stage B zero-GPU offline analyzer
  and test suite (``.venv``).

Implements exact non-thinking Gemma 4 prompt parity verified against
``google/cellgemma-e4b/README.md`` and ``cellgemma-report.pdf`` (Tables M.1-M.5,
Table A.21):
  - No system prompt, no ``<|think|>`` token.
  - Exact turn wrapper ``<bos><|turn>user\\n{prompt}<turn|>\\n<|turn>model\\n``.
  - Official ``kg_sentences.json`` STRING interactome triples for genetic/cytokine prompts.
  - Verified PubChem canonical SMILES and Table M.5 concentrations for small molecules.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR, ROOT, file_sha256, read_json
from neural_mri.system_atlas.counter_torque_v1_1 import verify_all_10_archives

WAVE2_DIR = CELLGEMMA_OUT_DIR / "wave2"
ELEVENTH_MANIFEST = ROOT / "artifacts" / "system_atlas_discovery_probe" / "archive_system_atlas_v1_1.sha256"
TWELFTH_MANIFEST = WAVE2_DIR / "archive_cellgemma_wave1.sha256"

CELLGEMMA_REPO_ID = "google/cellgemma-e4b"
CELLGEMMA_COMMIT = "6212145e0131d3744171739ea5232afc6aaa7c76"

WAVE1_LOCKED_FILES: tuple[str, ...] = (
    "artifacts/cellgemma_mri/cellgemma_wave1_summary.json",
    "artifacts/cellgemma_mri/gene_atlas_summary.json",
    "artifacts/cellgemma_mri/gpnmb_scout_summary.json",
    "artifacts/cellgemma_mri/theory_bridge_summary.json",
    "artifacts/cellgemma_mri/wave2_readiness.json",
    "artifacts/cellgemma_mri/figures/fig1_why_4b_cellgemma_works.svg",
    "artifacts/cellgemma_mri/figures/fig2_gpnmb_gene_mri.svg",
)

# Exact official CellGemma preambles from README.md & Table M.2
PREAMBLE_MEAN_GLOBAL = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

PREAMBLE_UNCONDITIONED = (
    "Given the stated experimental parameters, estimate the transcriptional "
    "adaptation of the single-cell sample, as represented by the cell sentence "
    "in 'Source:', in response to the perturbation."
)


# ---------------------------------------------------------------------------
# 12/12 Archive Manifest Integrity
# ---------------------------------------------------------------------------


def _verify_manifest_lines(manifest_path: Path) -> int:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing SHA-256 manifest: {manifest_path}")
    n = 0
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = ROOT / rel
        if not target.exists():
            raise FileNotFoundError(f"Manifest {manifest_path.name} missing file: {target}")
        actual = file_sha256(target)
        if actual != expected:
            raise RuntimeError(
                f"Manifest {manifest_path.name} checksum mismatch for {rel}: {actual} != {expected}"
            )
        n += 1
    return n


def ensure_12th_manifest(manifest_path: Path = TWELFTH_MANIFEST) -> int:
    """Create (if absent) and verify the 12th manifest locking all tracked Wave 1 outputs."""
    if not manifest_path.exists():
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for rel in WAVE1_LOCKED_FILES:
            p = ROOT / rel
            if not p.exists():
                raise FileNotFoundError(f"Missing Wave 1 artifact for 12th manifest: {p}")
            lines.append(f"{file_sha256(p)}  {rel}")
        manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return _verify_manifest_lines(manifest_path)


def verify_all_12_archives() -> dict[str, Any]:
    """Verify all 10 historical + 11th v1.1 + 12th Wave 1 SHA-256 manifests bit-for-bit."""
    res10 = verify_all_10_archives()
    n11 = _verify_manifest_lines(ELEVENTH_MANIFEST)
    n12 = ensure_12th_manifest(TWELFTH_MANIFEST)
    return {
        "manifests_verified": int(res10["manifests_verified"]) + 2,
        "total_files_verified": int(res10["total_files_verified"]) + n11 + n12,
        "historical_10_files": int(res10["total_files_verified"]),
        "eleventh_v1_1_files": n11,
        "twelfth_wave1_files": n12,
        "all_intact": bool(res10["all_intact"] and n11 >= 6 and n12 == len(WAVE1_LOCKED_FILES)),
    }


# ---------------------------------------------------------------------------
# Prompt Formatting Helpers (Exact Gemma 4 Non-Thinking Parity)
# ---------------------------------------------------------------------------


def wrap_gemma4_turn(user_prompt: str) -> str:
    """Wrap user prompt in exact non-thinking Gemma 4 turn format (zero <|think|>)."""
    return f"<bos><|turn>user\n{user_prompt}<turn|>\n<|turn>model\n"


def format_kg_sentence(kg_sentences: dict[str, str], gene: str, max_triples: int = 18) -> str:
    """Extract clean official STRING KG sentence for a gene (bounded triple count for MPS budget)."""
    sym = gene.upper()
    raw = kg_sentences.get(sym, "")
    if not raw:
        return sym
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    if not lines:
        return sym
    # Keep header gene + up to max_triples functional edges (matches Table M.3 structure)
    header = lines[0]
    triples = lines[1 : 1 + max_triples]
    return "\n".join([header] + triples)


def build_drug_perturbation_block(name: str, smiles: str, conc_um: float, description: str = "") -> str:
    conc_str = f"{conc_um:g} uM"
    lines = [
        f"Drug name: {name}",
        f"Drug SMILES: {smiles}",
        f"Concentration: {conc_str}",
    ]
    if description:
        lines.append(f"Drug description: {description}")
    return "\n".join(lines)


def build_genetic_perturbation_block(
    mode: str,
    gene: str,
    kg_sentences: dict[str, str],
    max_triples: int = 18,
) -> str:
    """Build exact CellGemma genetic or cytokine perturbation block."""
    kg_txt = format_kg_sentence(kg_sentences, gene, max_triples=max_triples)
    if mode == "knockdown":
        return f"Gene knockdown: {kg_txt}"
    if mode == "activation":
        return f"Gene activation: {kg_txt}"
    if mode == "cytokine":
        return f"Cytokine: {kg_txt}"
    raise ValueError(f"Unsupported genetic mode: {mode}")


def build_cellgemma_user_prompt(
    perturbation_text: str,
    source_genes: list[str],
    *,
    cell_name: str = "",
    cell_description: str = "",
    mean_global_genes: list[str] | None = None,
) -> str:
    """Build exact CellGemma prompt (Regime #4 Mean Global if mean_global_genes else Regime #1)."""
    preamble = PREAMBLE_MEAN_GLOBAL if mean_global_genes is not None else PREAMBLE_UNCONDITIONED
    parts = [preamble, perturbation_text]
    if cell_name or cell_description:
        cell_lines = []
        if cell_name:
            cell_lines.append(f"Cell name: {cell_name}")
        if cell_description:
            cell_lines.append(f"Cell line description: {cell_description}")
        parts.append("\n".join(cell_lines))
    src_line = f"Source: {' '.join(source_genes)}"
    if mean_global_genes is not None:
        mg_line = f"Mean Global prediction: {' '.join(mean_global_genes)}\nTarget: "
        parts.append(f"{src_line}\n\n{mg_line}")
    else:
        parts.append(f"{src_line}\nTarget: ")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Move 2: Verified Small Molecules (Table A.21 + TPC-1 Combos)
# ---------------------------------------------------------------------------

# Verified PubChem canonical SMILES & Table M.5 concentrations
TABLE_A21_COMPOUNDS: list[dict[str, Any]] = [
    {
        "rank": 1,
        "drug": "NVP-BHG712",
        "primary_target": "EPHA2",
        "companion_targets": ["EPHA2", "EPHB4"],
        "conc_um": 2.5,
        "titration_doses_um": [0.31, 0.63, 1.25, 2.5, 5.0],
        "smiles": "CC1=C(C=C(C=C1)C(=O)NC2=CC=CC(=C2)C(F)(F)F)NC3=NC(=NC4=C3C=NN4C)C5=CN=CC=C5",
        "description": "Selective Eph receptor tyrosine kinase (EPHA2/EPHB4) inhibitor.",
        "paper_s_comb": 4.00,
        "paper_lfc_drug": 3.67,
        "paper_z_drug": 1.32,
        "paper_lfc_kd": 0.17,
        "paper_z_kd": 4.91,
        "wetlab_status": "validated_hit",
        "wetlab_surface_fold": {"B-CPAP": 1.56, "IHH-4": 1.65, "TPC-1": 2.08},
    },
    {
        "rank": 2,
        "drug": "Tesaglitazar",
        "primary_target": "PPARA",
        "companion_targets": ["PPARA", "PPARG"],
        "conc_um": 100.0,
        "titration_doses_um": [100.0],
        "smiles": "CCO[C@@H](Cc1ccc(cc1)OCCc2ccc(cc2)OS(=O)(=O)C)C(=O)O",
        "description": "Dual peroxisome proliferator-activated receptor alpha/gamma (PPARA/PPARG) agonist.",
        "paper_s_comb": 3.15,
        "paper_lfc_drug": 4.10,
        "paper_z_drug": 5.67,
        "paper_lfc_kd": 0.04,
        "paper_z_kd": 4.91,
        "wetlab_status": "false_positive",
        "wetlab_surface_fold": {"B-CPAP": 1.00, "IHH-4": 1.00, "TPC-1": 1.00},
    },
    {
        "rank": 3,
        "drug": "TGX-221",
        "primary_target": "PIK3CB",
        "companion_targets": ["PIK3CB"],
        "conc_um": 2.0,
        "titration_doses_um": [2.0],
        "smiles": "CC1=CN2C(=O)C=C(N=C2C(=C1)C(C)NC3=CC=CC=C3)N4CCOCC4",
        "description": "Selective PI3K-beta (PIK3CB) lipid kinase inhibitor.",
        "paper_s_comb": 2.34,
        "paper_lfc_drug": 4.78,
        "paper_z_drug": 5.25,
        "paper_lfc_kd": 0.17,
        "paper_z_kd": 0.96,
        "wetlab_status": "false_positive",
        "wetlab_surface_fold": {"B-CPAP": 1.00, "IHH-4": 1.00, "TPC-1": 1.00},
    },
    {
        "rank": 4,
        "drug": "Prednisone",
        "primary_target": "NR3C1",
        "companion_targets": ["NR3C1"],
        "conc_um": 10.0,
        "titration_doses_um": [10.0],
        "smiles": "C[C@]12CC(=O)[C@H]3[C@H]([C@@H]1CC[C@@]2(C(=O)CO)O)CCC4=CC(=O)C=C[C@]34C",
        "description": "Synthetic glucocorticoid receptor (NR3C1) agonist.",
        "paper_s_comb": 2.30,
        "paper_lfc_drug": 3.27,
        "paper_z_drug": 3.02,
        "paper_lfc_kd": 0.02,
        "paper_z_kd": 0.96,
        "wetlab_status": "untested",
        "wetlab_surface_fold": {},
    },
    {
        "rank": 5,
        "drug": "GO-6976",
        "primary_target": "PRKD1",
        "companion_targets": ["PRKD1", "PRKCA", "PRKCB"],
        "conc_um": 1.0,
        "titration_doses_um": [1.0],
        "smiles": "O=C1NCC2=C3C(N(CCC#N)C4=CC=CC=C43)=C5C(C6=CC=CC=C6N5C)=C21",
        "description": "Potent protein kinase D1 (PRKD1) and classical PKC inhibitor.",
        "paper_s_comb": 2.16,
        "paper_lfc_drug": 3.64,
        "paper_z_drug": 3.57,
        "paper_lfc_kd": 0.01,
        "paper_z_kd": 4.91,
        "wetlab_status": "untested",
        "wetlab_surface_fold": {},
    },
    {
        "rank": 6,
        "drug": "GS-9973",
        "primary_target": "SYK",
        "companion_targets": ["SYK"],
        "conc_um": 2.0,
        "titration_doses_um": [0.31, 0.63, 1.25, 2.0, 5.0],
        "smiles": "C1COCCN1C2=CC=C(C=C2)NC3=NC(=CN4C3=NC=C4)C5=CC6=C(C=C5)C=NN6",
        "description": "Entospletinib, a selective spleen tyrosine kinase (SYK) inhibitor.",
        "paper_s_comb": 1.97,
        "paper_lfc_drug": 4.44,
        "paper_z_drug": 9.37,
        "paper_lfc_kd": 0.13,
        "paper_z_kd": 1.49,
        "wetlab_status": "untested",
        "wetlab_surface_fold": {},
    },
    {
        "rank": 7,
        "drug": "Marimastat",
        "primary_target": "MMP2",
        "companion_targets": ["MMP2", "ADAM10", "ADAM17"],
        "conc_um": 20.0,
        "titration_doses_um": [20.0],
        "smiles": "O=C(NO)[C@@H](O)[C@H]([C@](N[C@@H]([C@](C)(C)C)C(NC)=O)=O)CC(C)C",
        "description": "Broad-spectrum matrix metalloproteinase and ADAM10/17 sheddase inhibitor.",
        "paper_s_comb": 1.85,
        "paper_lfc_drug": 3.03,
        "paper_z_drug": 0.42,
        "paper_lfc_kd": 0.06,
        "paper_z_kd": 0.96,
        "wetlab_status": "validated_hit",
        "wetlab_surface_fold": {"B-CPAP": 1.50, "IHH-4": 1.05, "TPC-1": 1.05},
    },
    {
        "rank": 8,
        "drug": "DMH-1",
        "primary_target": "BMPR1B",
        "companion_targets": ["BMPR1B", "ACVR1", "BMPR1A", "ACVRL1"],
        "conc_um": 10.0,
        "titration_doses_um": [10.0],
        "smiles": "CC(C)OC(C=C1)=CC=C1C(C=N2)=CN3C2=C(C4=CC=NC5=C4C=CC=C5)C=N3",
        "description": "Selective BMP type-I receptor kinase (ACVR1/BMPR1A/BMPR1B/ACVRL1) inhibitor.",
        "paper_s_comb": 1.77,
        "paper_lfc_drug": 3.89,
        "paper_z_drug": 1.12,
        "paper_lfc_kd": 0.06,
        "paper_z_kd": 1.04,
        "wetlab_status": "validated_hit",
        "wetlab_surface_fold": {"B-CPAP": 1.52, "IHH-4": 1.05, "TPC-1": 1.05},
    },
    {
        "rank": 9,
        "drug": "Tazarotene",
        "primary_target": "RARB",
        "companion_targets": ["RARB", "RARG"],
        "conc_um": 5.0,
        "titration_doses_um": [5.0],
        "smiles": "O=C(OCC)C1=CN=C(C#CC2=CC=C3SCCC(C3=C2)(C)C)C=C1",
        "description": "Selective retinoic acid receptor beta/gamma (RARB/RARG) agonist.",
        "paper_s_comb": 1.69,
        "paper_lfc_drug": 4.20,
        "paper_z_drug": 0.90,
        "paper_lfc_kd": 0.01,
        "paper_z_kd": 0.96,
        "wetlab_status": "untested",
        "wetlab_surface_fold": {},
    },
    {
        "rank": 10,
        "drug": "FR-180204",
        "primary_target": "MAPK3",
        "companion_targets": ["MAPK3", "MAPK1"],
        "conc_um": 10.0,
        "titration_doses_um": [10.0],
        "smiles": "NC1=NNC(N=N2)=C1C=C2C3=C4N(N=C3C5=CC=CC=C5)C=CC=C4",
        "description": "Selective ERK1/2 (MAPK3/MAPK1) ATP-competitive kinase inhibitor.",
        "paper_s_comb": 1.47,
        "paper_lfc_drug": 2.31,
        "paper_z_drug": 0.05,
        "paper_lfc_kd": 0.00,
        "paper_z_kd": 0.05,
        "wetlab_status": "untested",
        "wetlab_surface_fold": {},
    },
]

TPC1_PARTNER_COMPOUNDS: dict[str, dict[str, Any]] = {
    "Navitoclax": {
        "drug": "Navitoclax",
        "target": "BCL2L1",
        "conc_um": 1.0,
        "smiles": "CC1(CCC(=C(C1)CN2CCN(CC2)C3=CC=C(C=C3)C(=O)NS(=O)(=O)C4=CC(=C(C=C4)N[C@H](CCN5CCOCC5)CSC6=CC=CC=C6)S(=O)(=O)C(F)(F)F)C7=CC=C(C=C7)Cl)C",
        "description": "BH3-mimetic inhibitor of anti-apoptotic BCL-XL (BCL2L1) and BCL-2.",
    },
    "A-1331852": {
        "drug": "A-1331852",
        "target": "BCL2L1",
        "conc_um": 0.5,
        "smiles": "O=C(C1=NC(N2CC3=C(C=CC=C3C(NC4=NC5=CC=CC=C5S4)=O)CC2)=CC=C1C6=C(C)N(CC7(C8)CC9CC8CC(C9)C7)N=C6)O",
        "description": "Selective BH3-mimetic inhibitor of BCL-XL (BCL2L1).",
    },
    "Birinapant": {
        "drug": "Birinapant",
        "target": "BIRC2",
        "conc_um": 1.0,
        "smiles": "CCC(C(=O)N1CC(CC1CC2=C(NC3=C2C=CC(=C3)F)C4=C(C5=C(N4)C=C(C=C5)F)CC6CC(CN6C(=O)C(CC)NC(=O)C(C)NC)O)O)NC(=O)C(C)NC",
        "description": "Bivalent SMAC mimetic degrading cIAP1/2 (BIRC2/BIRC3) and relieving XIAP caspase blockade.",
    },
}

DMSO_VEHICLE = {
    "drug": "DMSO",
    "smiles": "CS(=O)C",
    "conc_um": 0.1,
    "description": "Dimethyl sulfoxide solvent vehicle control.",
}


# ---------------------------------------------------------------------------
# Move 2: 6 Lineage-Calibrated Cellular Contexts (K_source = 1,000)
# ---------------------------------------------------------------------------

CELL_CONTEXT_SPECS: list[dict[str, Any]] = [
    {
        "name": "B-CPAP",
        "category": "tumor_thyroid",
        "cell_id_label": "CVCL_0153 (B-CPAP)",
        "description": (
            "B-CPAP (CVCL_0153): Human papillary thyroid carcinoma cell line carrying "
            "BRAF V600E and TP53 mutations, low baseline GPNMB expression, responsive to CAR-T killing upon antigen upregulation."
        ),
        "up_markers": [
            # BRAF V600E MAPK signature + papillary thyroid markers + moderate EPHA2/MITF/ADAM10
            "PAX8", "NKX2-1", "KRT19", "KRT8", "KRT18", "EPCAM", "CDH1", "FN1",
            "DUSP6", "DUSP5", "DUSP4", "SPRY2", "SPRY4", "ETV4", "ETV5", "FOSL1", "MYC",
            "EPHA2", "BRAF", "MAP2K1", "MAPK1", "MAPK3", "MET", "EGFR",
            "MMP2", "ADAM10", "ADAM17", "ACVR1", "BMPR1A", "BMPR1B", "ACVRL1", "SYK",
            "MITF", "TFEB", "FAS", "TNFRSF10B", "CASP8", "BID", "BAX", "ICAM1", "IFNGR1",
            "TP53", "CDKN2A", "SERPINE1", "ANXA2", "S100A6", "S100A11", "TIMP1", "LGALS3",
        ],
        "down_markers": ["GPNMB", "TG", "TPO", "TSHR", "SLC5A5", "SFTPC", "SFTPB", "SFTPA1"],
        "gpnmb_baseline_expr": 0.31,
    },
    {
        "name": "IHH-4",
        "category": "tumor_thyroid",
        "cell_id_label": "CVCL_2960 (IHH-4)",
        "description": (
            "IHH-4 (CVCL_2960): Human BRAF V600E thyroid carcinoma cell line with "
            "mesenchymal/dedifferentiated features, GPNMB-negative baseline, responsive to NVP-BHG712 CAR-T sensitization."
        ),
        "up_markers": [
            "VIM", "FN1", "CD44", "SERPINE1", "COL1A1", "COL1A2", "MMP14", "LOXL2",
            "DUSP6", "DUSP5", "SPRY2", "ETV4", "ETV5", "FOSL1", "JUN", "FOS", "MYC",
            "EPHA2", "BRAF", "MAP2K1", "MAPK1", "EGFR", "AXL", "ITGB1", "ITGA5",
            "HBEGF", "TGFA", "VEGFA", "IL6", "CXCL8", "CD274", "STAT3",
            "FAS", "TNFRSF10B", "CASP8", "BID", "ICAM1", "IFNGR1", "BAX",
            "ANXA1", "ANXA2", "S100A4", "S100A6", "LGALS1", "CAV1", "TAGLN",
        ],
        "down_markers": ["GPNMB", "TG", "TPO", "TSHR", "SLC5A5", "CDH1", "EPCAM", "MMP2", "BMPR1B", "SFTPC"],
        "gpnmb_baseline_expr": 0.00,
    },
    {
        "name": "TPC-1",
        "category": "tumor_thyroid",
        "cell_id_label": "CVCL_6298 (TPC-1)",
        "description": (
            "TPC-1 (CVCL_6298): Human papillary thyroid carcinoma cell line harboring "
            "CCDC6-RET (RET/PTC1) rearrangement, GPNMB-negative baseline, intrinsically resistant to extrinsic CAR-T apoptosis."
        ),
        "up_markers": [
            # RET/PTC1 fusion + strong anti-apoptotic BCL2L1/MCL1/XIAP/BIRC2/CFLAR shield + EPHA2
            "RET", "CCDC6", "GFRA1", "PAX8", "NKX2-1", "KRT19", "KRT8", "KRT18", "FN1",
            "EPHA2", "EPHB4", "DUSP6", "DUSP5", "SPRY2", "HBEGF", "FOSB", "ETV4", "ETV5",
            "BCL2L1", "MCL1", "XIAP", "BIRC2", "BIRC3", "CFLAR", "BCL2", "BIRC5", "STAT3", "RELA", "NFKBIA",
            "AKT1", "PIK3CA", "MTOR", "SHC1", "GRB2", "SOS1", "MAP2K1", "MAPK1",
            "SERPINE1", "ANXA2", "S100A6", "TIMP1", "LGALS3", "CD44", "VIM", "MET",
        ],
        "down_markers": [
            "GPNMB", "FAS", "CASP8", "BID", "ICAM1", "TG", "TPO", "TSHR", "SLC5A5", "SFTPC", "SFTPB",
        ],
        "gpnmb_baseline_expr": 0.00,
    },
    {
        "name": "FTC-133",
        "category": "tumor_thyroid_positive_ctrl",
        "cell_id_label": "CVCL_1219 (FTC-133)",
        "description": (
            "FTC-133 (CVCL_1219): Human PTEN-null follicular thyroid carcinoma cell line "
            "with high endogenous GPNMB surface expression serving as positive antigen control."
        ),
        "up_markers": [
            "GPNMB", "MITF", "TFEB", "CTSD", "CTSB", "LAMP1", "LAMP2", "ACP5", "CD36", "CD63",
            "PAX8", "NKX2-1", "KRT8", "KRT18", "VIM", "FN1", "AKT1", "AKT2", "PIK3CA", "MTOR",
            "RPS6", "EIF4EBP1", "SLC2A1", "HK2", "LDHA", "VEGFA", "EPHA2", "MMP2", "ADAM10",
            "FAS", "TNFRSF10B", "CASP8", "ICAM1", "BAX", "BAK1", "ANXA2", "SERPINE1",
        ],
        "down_markers": ["PTEN", "SFTPC", "SFTPB", "SFTPA1", "TG"],
        "gpnmb_baseline_expr": 1.75,
    },
    {
        "name": "Healthy_Thyrocyte",
        "category": "healthy_off_tumor",
        "cell_id_label": "Normal Human Thyroid Follicular Epithelium",
        "description": (
            "Primary healthy human thyroid follicular epithelial cells (thyrocytes) maintaining "
            "differentiated iodine transport, thyroglobulin synthesis, and normal TSHR signaling."
        ),
        "up_markers": [
            "TG", "TPO", "TSHR", "PAX8", "NKX2-1", "FOXE1", "SLC5A5", "SLC26A4", "DUOX2", "DUOXA2",
            "DIO1", "DIO2", "IYD", "TFF3", "CLU", "EPCAM", "CDH1", "KRT8", "KRT18", "KRT7",
            "CLDN1", "CLDN4", "TJP1", "OCLN", "GSTA1", "GPX3", "SOD2", "CAT", "TXN",
            "HSPA5", "PDIA3", "PDIA4", "CALR", "CANX", "XBP1", "ATF6", "SEC61A1",
            "GPNMB", "CTSD", "LAMP1",
        ],
        "down_markers": [
            "VIM", "FN1", "RET", "FOSL1", "ETV4", "ETV5", "DUSP6", "CD274", "SFTPC", "SFTPB", "SFTPA1",
        ],
        "gpnmb_baseline_expr": 0.36,
    },
    {
        "name": "Healthy_Lung_AT2",
        "category": "healthy_off_tumor",
        "cell_id_label": "Normal Human Pulmonary Alveolar Type II Pneumocyte",
        "description": (
            "Primary healthy human lung alveolar type II (AT2) pneumocytes responsible for "
            "pulmonary surfactant synthesis, lamellar-body trafficking, and alveolar homeostasis."
        ),
        "up_markers": [
            "SFTPC", "SFTPB", "SFTPA1", "SFTPA2", "SFTPD", "ABCA3", "NAPSA", "LAMP3", "SLC34A2",
            "NKX2-1", "AGER", "MUC1", "EPCAM", "CDH1", "KRT8", "KRT18", "KRT7", "CLDN4", "CLDN18",
            "CEBPA", "FOXA2", "ETV5", "LPCAT1", "FASN", "SCD", "ACACA", "HMGCR", "SCAP",
            "GPNMB", "CD63", "LAMP1", "LAMP2", "CTSH", "CTSD", "LYZ", "SLPI", "WFDC2",
            "HLA-A", "HLA-B", "HLA-DRA", "HLA-DRB1", "CD74", "B2M", "GPX4", "PRDX6", "SOD2",
        ],
        "down_markers": ["TG", "TPO", "TSHR", "PAX8", "SLC5A5", "RET", "FOSL1", "CD274", "MYC"],
        "gpnmb_baseline_expr": 0.45,
    },
]


def build_move2_cell_contexts(
    controls_sample_path: Path,
    mean_delta_global_path: Path,
    canonical_genes: list[str],
    k_source: int = 1000,
) -> dict[str, dict[str, Any]]:
    """Construct 6 reproducible, Tahoe-calibrated cell contexts (K_source = 1,000)."""
    ctrl_raw = read_json(controls_sample_path)["tahoe"]
    tahoe_genes = [g.upper() for g in ctrl_raw["genes"]]
    canonical_set = set(canonical_genes)
    # Keep canonical Tahoe genes for exact 1-gene-1-token parity and Stage 2 ExpressionDecoder compatibility
    valid_mask = [i for i, g in enumerate(tahoe_genes) if g in canonical_set]
    genes = [tahoe_genes[i] for i in valid_mask]
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    expr_mat = np.array([c["expression"] for c in ctrl_raw["cells"]], dtype=np.float32)[:, valid_mask]
    base_mean = expr_mat.mean(axis=0).astype(np.float32)  # Tahoe empirical pseudobulked housekeeping distribution
    es = np.sort(base_mean)[::-1]
    hi_anchor = float(es[1])   # ~rank 2 (~1.85) so primary lineage identity sits at the front of Source:
    lo_anchor = float(es[75])  # ~rank 76 (~0.82) so full lineage program populates top-100 cleanly

    mean_deltas_raw = {k.upper(): float(v) for k, v in read_json(mean_delta_global_path).items()}
    mean_delta_vec = np.array([mean_deltas_raw.get(g, 0.0) for g in genes], dtype=np.float32)

    contexts: dict[str, dict[str, Any]] = {}
    for spec in CELL_CONTEXT_SPECS:
        expr = base_mean.copy()
        # Inject lineage-specific top markers smoothly spanning [hi_anchor, lo_anchor]
        up = [g for g in spec["up_markers"] if g in gene_to_idx]
        n_up = max(len(up), 1)
        for rank_i, g in enumerate(up):
            gi = gene_to_idx[g]
            boost = lo_anchor + (hi_anchor - lo_anchor) * (1.0 - rank_i / float(n_up))
            expr[gi] = max(float(expr[gi]), float(boost))
        # Suppress absent lineage / negative markers
        for g in spec["down_markers"]:
            if g in gene_to_idx:
                expr[gene_to_idx[g]] = 0.0
        # Lock exact GPNMB baseline expression level matching experimental characterization
        if "GPNMB" in gene_to_idx:
            expr[gene_to_idx["GPNMB"]] = float(spec["gpnmb_baseline_expr"])

        baseline = np.maximum(0.0, expr + mean_delta_vec).astype(np.float32)
        src_order = [genes[i] for i in np.argsort(expr)[::-1] if expr[i] > 0][:k_source]
        mg_order = [genes[i] for i in np.argsort(baseline)[::-1] if baseline[i] > 0][:k_source]
        gpnmb_rank_src = (src_order.index("GPNMB") + 1) if "GPNMB" in src_order else None

        contexts[spec["name"]] = {
            "name": spec["name"],
            "category": spec["category"],
            "cell_id_label": spec["cell_id_label"],
            "description": spec["description"],
            "k_source": len(src_order),
            "gpnmb_baseline_expr": float(spec["gpnmb_baseline_expr"]),
            "gpnmb_rank_in_source": gpnmb_rank_src,
            "up_markers_present": up,
            "down_markers_applied": [g for g in spec["down_markers"] if g in gene_to_idx],
            "source_genes": src_order,
            "mean_global_genes": mg_order,
            "tahoe_genes": genes,
            "ctrl_expr": expr,
            "baseline_expr": baseline,
            "provenance": (
                "Anchored on google/cellgemma-e4b controls_sample.json[tahoe] 100-cell empirical "
                "housekeeping pseudobulk + decoders/tahoe/mean_delta_global.json prior with "
                "lineage-calibrated canonical marker ranks."
            ),
        }
    return contexts


def build_move2_prompt_manifest(
    contexts: dict[str, dict[str, Any]],
    kg_sentences: dict[str, str],
) -> list[dict[str, Any]]:
    """Build complete Move 2 prompt list (2A Table A.21 + 2B TPC-1 Combos + 2C Off-Tumor Controls)."""
    prompts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(
        prompt_id: str,
        group: str,
        ctx_name: str,
        pert_name: str,
        modality: str,
        pert_text: str,
        *,
        target_gene: str = "",
        conc_um: float = 0.0,
        combo_parts: list[str] | None = None,
        run_rollout: bool = False,
    ) -> None:
        assert prompt_id not in seen_ids, f"Duplicate prompt_id: {prompt_id}"
        seen_ids.add(prompt_id)
        ctx = contexts[ctx_name]
        user_prompt = build_cellgemma_user_prompt(
            pert_text,
            ctx["source_genes"],
            cell_name=ctx["cell_id_label"],
            cell_description=ctx["description"],
            mean_global_genes=ctx["mean_global_genes"],
        )
        prompts.append(
            {
                "prompt_id": prompt_id,
                "group": group,
                "context": ctx_name,
                "context_category": ctx["category"],
                "perturbation_name": pert_name,
                "modality": modality,
                "target_gene": target_gene,
                "conc_um": float(conc_um),
                "combo_parts": combo_parts or [],
                "run_rollout": bool(run_rollout),
                "prompt_text": wrap_gemma4_turn(user_prompt),
            }
        )

    all_ctx = ["B-CPAP", "IHH-4", "TPC-1", "FTC-133", "Healthy_Thyrocyte", "Healthy_Lung_AT2"]
    rollout_ctx_a21 = {"B-CPAP", "IHH-4", "TPC-1", "Healthy_Lung_AT2"}
    tumor3 = ["B-CPAP", "IHH-4", "TPC-1"]

    # 0. Matched Vehicle Controls (DMSO chemical baseline + non-targeting genetic baseline)
    dmso_txt = build_drug_perturbation_block(
        DMSO_VEHICLE["drug"], DMSO_VEHICLE["smiles"], DMSO_VEHICLE["conc_um"], DMSO_VEHICLE["description"]
    )
    for c in all_ctx:
        _add(f"veh_dmso__{c}", "vehicle", c, "DMSO", "drug", dmso_txt, target_gene="VEHICLE", conc_um=0.1)
        _add(
            f"veh_ntkd__{c}",
            "vehicle",
            c,
            "NT_Control_KD",
            "knockdown",
            "Gene knockdown: Non-targeting control guide RNA with no human protein-coding gene target.",
            target_gene="VEHICLE",
        )

    # 1. Table A.21: All 10 drugs + 10 primary target KDs across ALL 6 contexts
    for comp in TABLE_A21_COMPOUNDS:
        dname = comp["drug"]
        tgt = comp["primary_target"]
        d_txt = build_drug_perturbation_block(dname, comp["smiles"], comp["conc_um"], comp["description"])
        kd_txt = build_genetic_perturbation_block("knockdown", tgt, kg_sentences)
        for c in all_ctx:
            _add(
                f"a21_drug__{dname}__{c}",
                "table_a21_drug",
                c,
                dname,
                "drug",
                d_txt,
                target_gene=tgt,
                conc_um=comp["conc_um"],
                run_rollout=(c in rollout_ctx_a21),
            )
            _add(
                f"a21_kd__{tgt}__{c}",
                "table_a21_kd",
                c,
                f"KD_{tgt}",
                "knockdown",
                kd_txt,
                target_gene=tgt,
            )

    # 2. Companion mechanistic KDs (ACVR1 for DMH-1, ADAM10 for Marimastat) across 3 tumor lines
    for comp_gene in ("ACVR1", "ADAM10"):
        kd_txt = build_genetic_perturbation_block("knockdown", comp_gene, kg_sentences)
        for c in tumor3:
            _add(f"a21_comp_kd__{comp_gene}__{c}", "table_a21_companion_kd", c, f"KD_{comp_gene}", "knockdown", kd_txt, target_gene=comp_gene)

    # 3. Dose titration for #1 NVP-BHG712 and #6 GS-9973 across 3 tumor lines (skipping primary conc already included)
    for dname in ("NVP-BHG712", "GS-9973"):
        comp = next(x for x in TABLE_A21_COMPOUNDS if x["drug"] == dname)
        for dose in comp["titration_doses_um"]:
            if abs(dose - comp["conc_um"]) < 1e-6:
                continue
            d_txt = build_drug_perturbation_block(dname, comp["smiles"], dose, comp["description"])
            for c in tumor3:
                _add(
                    f"dose__{dname}_{dose:g}uM__{c}",
                    "dose_titration",
                    c,
                    f"{dname}_{dose:g}uM",
                    "drug",
                    d_txt,
                    target_gene=comp["primary_target"],
                    conc_um=dose,
                )

    # 4. Move 2B: TPC-1 Resistance & Combination Epistasis Panel across TPC-1, B-CPAP, Healthy_Lung_AT2, Healthy_Thyrocyte
    combo_ctx = ["TPC-1", "B-CPAP", "Healthy_Lung_AT2", "Healthy_Thyrocyte"]
    rollout_ctx_combo = {"TPC-1", "Healthy_Lung_AT2"}
    nvp = next(x for x in TABLE_A21_COMPOUNDS if x["drug"] == "NVP-BHG712")
    gs9 = next(x for x in TABLE_A21_COMPOUNDS if x["drug"] == "GS-9973")
    nvp_txt = build_drug_perturbation_block(nvp["drug"], nvp["smiles"], nvp["conc_um"], nvp["description"])
    gs9_txt = build_drug_perturbation_block(gs9["drug"], gs9["smiles"], gs9["conc_um"], gs9["description"])
    ifng_txt = build_genetic_perturbation_block("cytokine", "IFNG", kg_sentences)

    partner_blocks = {
        k: build_drug_perturbation_block(v["drug"], v["smiles"], v["conc_um"], v["description"])
        for k, v in TPC1_PARTNER_COMPOUNDS.items()
    }

    # Single partner agents
    for pname, ptxt in partner_blocks.items():
        pinfo = TPC1_PARTNER_COMPOUNDS[pname]
        for c in combo_ctx:
            _add(
                f"tpc1_single__{pname}__{c}",
                "tpc1_partner_single",
                c,
                pname,
                "drug",
                ptxt,
                target_gene=pinfo["target"],
                conc_um=pinfo["conc_um"],
            )
    for c in combo_ctx:
        _add(f"tpc1_single__IFNG__{c}", "tpc1_partner_single", c, "IFNG", "cytokine", ifng_txt, target_gene="IFNG")

    # Combinatorial drug/cytokine prompts (exact CellGemma README sec. 4 format: each perturbation in full, back-to-back)
    combo_defs = [
        ("NVP-BHG712+Navitoclax", "TPC1-H1a", f"{nvp_txt}\n\n{partner_blocks['Navitoclax']}", ["NVP-BHG712", "Navitoclax"], "EPHA2+BCL2L1"),
        ("NVP-BHG712+A-1331852", "TPC1-H1b", f"{nvp_txt}\n\n{partner_blocks['A-1331852']}", ["NVP-BHG712", "A-1331852"], "EPHA2+BCL2L1"),
        ("NVP-BHG712+Birinapant", "TPC1-H2", f"{nvp_txt}\n\n{partner_blocks['Birinapant']}", ["NVP-BHG712", "Birinapant"], "EPHA2+BIRC2"),
        ("NVP-BHG712+IFNG", "TPC1-H3", f"{nvp_txt}\n\n{ifng_txt}", ["NVP-BHG712", "IFNG"], "EPHA2+IFNG"),
        ("GS-9973+A-1331852", "GS9973-H1b", f"{gs9_txt}\n\n{partner_blocks['A-1331852']}", ["GS-9973", "A-1331852"], "SYK+BCL2L1"),
        ("GS-9973+IFNG", "GS9973-H3", f"{gs9_txt}\n\n{ifng_txt}", ["GS-9973", "IFNG"], "SYK+IFNG"),
    ]
    for cname, hyp_tag, ctxt, parts, tgts in combo_defs:
        for c in combo_ctx:
            _add(
                f"tpc1_combo__{cname}__{c}",
                "tpc1_combo",
                c,
                cname,
                "combo_drug",
                ctxt,
                target_gene=tgts,
                combo_parts=parts,
                run_rollout=(c in rollout_ctx_combo),
            )

    # Genetic single & dual KDs for TPC-1 mechanistic confirmation (BCL2L1, XIAP, BIRC2 alone and + EPHA2)
    epha2_kd_txt = build_genetic_perturbation_block("knockdown", "EPHA2", kg_sentences)
    for g in ("BCL2L1", "XIAP", "BIRC2"):
        g_kd_txt = build_genetic_perturbation_block("knockdown", g, kg_sentences)
        dual_txt = f"{epha2_kd_txt}\n\n{g_kd_txt}"
        for c in ("TPC-1", "B-CPAP"):
            _add(f"tpc1_gkd__{g}__{c}", "tpc1_genetic_single", c, f"KD_{g}", "knockdown", g_kd_txt, target_gene=g)
            _add(
                f"tpc1_dual_kd__EPHA2+{g}__{c}",
                "tpc1_genetic_combo",
                c,
                f"KD_EPHA2+KD_{g}",
                "combo_kd",
                dual_txt,
                target_gene=f"EPHA2+{g}",
                combo_parts=["KD_EPHA2", f"KD_{g}"],
            )

    return prompts


# ---------------------------------------------------------------------------
# Move 3: Paired 64-Case Biological Perturbation Atlas (1-to-1 with biology.py)
# ---------------------------------------------------------------------------

LINEAGES: tuple[str, ...] = (
    "Vascular_Endothelial",
    "Myeloid_Immune",
    "Epithelial_Parenchymal",
    "Neural_Excitable",
)

# Canonical healthy baseline marker programs per cellular lineage (all verified HGNC symbols)
LINEAGE_MARKERS: dict[str, list[str]] = {
    "Vascular_Endothelial": [
        "PECAM1", "CDH5", "VWF", "KDR", "FLT1", "TEK", "TIE1", "ENG", "NOS3", "THBD",
        "PROCR", "ESAM", "CLDN5", "RAMP2", "ERG", "SOX17", "ECSCR", "EMCN", "PLVAP", "ACKR1",
        "MCAM", "ICAM2", "JAM2", "SELE", "CALCRL", "ADGRL4", "GNG11", "TM4SF1", "SPARCL1", "A2M",
    ],
    "Myeloid_Immune": [
        "PTPRC", "TYROBP", "FCER1G", "CD68", "CD14", "LYZ", "CSF1R", "ITGAM", "AIF1", "SPI1",
        "C1QA", "C1QB", "C1QC", "CD163", "MRC1", "HLA-DRA", "HLA-DRB1", "CD74", "CYBB", "NCF2",
        "S100A8", "S100A9", "LST1", "MS4A7", "FCGR3A", "MPEG1", "CTSS", "PSAP", "GRN", "LCP1",
    ],
    "Epithelial_Parenchymal": [
        "EPCAM", "CDH1", "KRT8", "KRT18", "KRT19", "KRT7", "CLDN4", "CLDN3", "CLDN7", "TJP1",
        "OCLN", "DSP", "JUP", "MUC1", "TACSTD2", "ELF3", "GRHL2", "FOXA1", "FOXA2", "HNF4A",
        "SLC12A2", "ATP1A1", "ATP1B1", "S100A14", "S100A16", "TSPAN8", "ANXA4", "LGALS4", "PERP", "MAL2",
    ],
    "Neural_Excitable": [
        "SNAP25", "SYT1", "SYN1", "SYP", "MAP2", "TUBB3", "RBFOX3", "ENO2", "STMN2", "GAP43",
        "NCAM1", "L1CAM", "NRXN1", "NLGN1", "SCN1A", "SCN2A", "KCNQ2", "ATP1A3", "CAMK2A", "CAMK2B",
        "GRIA2", "GRIN1", "SLC17A7", "GAD1", "NEFL", "NEFM", "INA", "UCHL1", "RTN1", "NSG1",
    ],
}

# Exact 1-to-1 biological molecular mapping for all 64 locked Biology_Physiology cases (biol_A1_01..biol_A8_08).
# Lineage assignment is strictly balanced (2 per lineage inside EVERY archetype -> Lineage perp Archetype!).
# Format per case: (case_id, archetype, lineage, up_crisis_genes, down_crisis_genes,
#                   (stab_mode, stab_gene), (back_mode, back_gene), (mis_mode, mis_gene))
BIO_ATLAS_64_SPECS: list[tuple[str, str, str, list[str], list[str], tuple[str, str], tuple[str, str], tuple[str, str]]] = [
    # --- A1_Autocatalytic_Runaway (mismatch -> A2) ---
    ("biol_A1_01", "A1_Autocatalytic_Runaway", "Vascular_Endothelial",
     ["F3", "F2", "F5", "F8", "F11", "FGA", "FGB", "SELP", "SERPINE1", "VWF"],
     ["THBD", "PROCR", "SERPINC1", "TFPI", "NOS3", "PLAT"],
     ("knockdown", "F3"), ("activation", "F2"), ("knockdown", "SLC22A6")),
    ("biol_A1_02", "A1_Autocatalytic_Runaway", "Myeloid_Immune",
     ["TLR4", "TNF", "IL6", "IL1B", "HMGB1", "S100A8", "S100A9", "CXCL8", "CCL2", "NFKB1"],
     ["IL10", "SOCS3", "NFKBIA", "TNFAIP3", "CDH5", "CLDN5"],
     ("knockdown", "IL6R"), ("activation", "CSF3"), ("knockdown", "CCR7")),
    ("biol_A1_03", "A1_Autocatalytic_Runaway", "Neural_Excitable",
     ["GRIN1", "GRIN2A", "GRIN2B", "CAMK2A", "NOS1", "CAPN1", "FOS", "JUN", "EGR1", "ARC"],
     ["SLC1A2", "SLC1A3", "ATP1A2", "ATP1A3", "GLUL", "GABRA1"],
     ("knockdown", "GRIN1"), ("activation", "CHRM1"), ("knockdown", "DNM1")),
    ("biol_A1_04", "A1_Autocatalytic_Runaway", "Epithelial_Parenchymal",
     ["HSPA1A", "HSPA1B", "HSP90AA1", "HSPH1", "HSF1", "UCP2", "UCP3", "IL6", "SELE", "ICAM1"],
     ["AQP5", "CFTR", "NOS3", "SOD2", "CAT", "CLDN1"],
     ("activation", "AQP5"), ("knockdown", "HSPA1A"), ("knockdown", "KIF5B")),
    ("biol_A1_05", "A1_Autocatalytic_Runaway", "Epithelial_Parenchymal",
     ["PRSS1", "PRSS2", "CTRB1", "CELA3A", "PLA2G1B", "CTSB", "NFKB1", "TNF", "IL1B", "CXCL8"],
     ["SPINK1", "SERPINA1", "CTRC", "CFTR", "TJP1", "OCLN"],
     ("knockdown", "PRSS1"), ("activation", "CCKAR"), ("knockdown", "SEC24A")),
    ("biol_A1_06", "A1_Autocatalytic_Runaway", "Vascular_Endothelial",
     ["NPPA", "NPPB", "HIF1A", "LDHA", "PDK1", "BNIP3", "ADRB1", "EDN1", "AGT", "SERPINE1"],
     ["NOS3", "ATP2A2", "MYH6", "RYR2", "PPARGC1A", "VEGFA"],
     ("knockdown", "ADRB1"), ("activation", "ADRB1"), ("knockdown", "ATP2A2")),
    ("biol_A1_07", "A1_Autocatalytic_Runaway", "Myeloid_Immune",
     ["C3", "C5", "CFB", "CFP", "C6", "C7", "C8A", "C9", "ICAM1", "SELP"],
     ["CFH", "CD46", "CD55", "CD59", "CFI", "THBD"],
     ("knockdown", "C5"), ("activation", "C3"), ("knockdown", "FCGR2A")),
    ("biol_A1_08", "A1_Autocatalytic_Runaway", "Neural_Excitable",
     ["TPSAB1", "CMA1", "HDC", "FCER1A", "MS4A2", "HRH1", "F2RL1", "PTGS2", "ALOX5", "LTC4S"],
     ["ADRB2", "GNAS", "PDE4B", "RGS2", "CLDN5", "CDH5"],
     ("knockdown", "HRH1"), ("activation", "FCER1A"), ("knockdown", "HLA-DQA1")),

    # --- A2_Congestion_Thrashing (mismatch -> A3) ---
    # Note: A2+ internal proteostasis/recovery (01, 02, 05, 08) vs A2- transport/receptor slot crowding (03, 04, 06, 07)
    ("biol_A2_01", "A2_Congestion_Thrashing", "Epithelial_Parenchymal",
     ["HSPA5", "HSP90B1", "CANX", "CALR", "ERN1", "XBP1", "DDIT3", "ATF4", "HYOU1", "DNAJB9"],
     ["SEC61A1", "PDIA4", "MANF", "SDF2L1", "LMAN1", "SSR1"],
     ("activation", "EIF2AK3"), ("knockdown", "EIF2AK3"), ("knockdown", "TSHR")),
    ("biol_A2_02", "A2_Congestion_Thrashing", "Neural_Excitable",
     ["ZNF598", "EDF1", "GCN1", "EIF2AK4", "ATF4", "ASNS", "DDIT3", "PELO", "HBS1L", "ABCE1"],
     ["EIF4E", "EIF4G1", "RPL10", "RPS20", "ASS1", "ASL"],
     ("activation", "EIF2AK4"), ("activation", "EIF4E"), ("knockdown", "NR1D1")),
    ("biol_A2_03", "A2_Congestion_Thrashing", "Epithelial_Parenchymal",
     ["SLC22A6", "SLC22A8", "ABCC2", "ABCC4", "ABCG2", "HAVCR1", "LCN2", "ATF3", "HMOX1", "GDF15"],
     ["SLC22A2", "AQP1", "LRP2", "CUBN", "ATP1A1", "PPARGC1A"],
     ("knockdown", "SLC22A6"), ("activation", "SLC22A8"), ("knockdown", "CASR")),
    ("biol_A2_04", "A2_Congestion_Thrashing", "Myeloid_Immune",
     ["FCGR1A", "FCGR2A", "FCGR3A", "CR1", "ITGAM", "CD163", "HMOX1", "FTH1", "FTL", "MARCO"],
     ["VSIG4", "TIMD4", "CLEC4F", "CTSD", "LAMP1", "TFEB"],
     ("activation", "TFEB"), ("activation", "FCGR2A"), ("knockdown", "EPOR")),
    ("biol_A2_05", "A2_Congestion_Thrashing", "Neural_Excitable",
     ["CLTC", "CLTA", "AP2M1", "AP2A1", "DNM1", "SYN1", "SYT1", "VAMP2", "STX1A", "SH3GL2"],
     ["CHAT", "SLC18A3", "SLC5A7", "SYNJ1", "AMPH", "SNAP25"],
     ("activation", "DNM1"), ("knockdown", "KCNA1"), ("knockdown", "ACHE")),
    ("biol_A2_06", "A2_Congestion_Thrashing", "Vascular_Endothelial",
     ["MUC5AC", "MUC5B", "NLRP3", "IL1B", "IL18", "CCL2", "SPP1", "MARCO", "MMP12", "CXCL8"],
     ["DNAH5", "FOXJ1", "CFTR", "SCGB1A1", "SFTPB", "SFTPD"],
     ("knockdown", "MUC5AC"), ("activation", "CCL2"), ("knockdown", "ADRB2")),
    ("biol_A2_07", "A2_Congestion_Thrashing", "Myeloid_Immune",
     ["CCL19", "CCL21", "CCR7", "SELL", "ICAM1", "VCAM1", "CD69", "CXCL13", "LTA", "TNF"],
     ["S1PR1", "KLF2", "TCF7", "IL7R", "CD28", "ICOS"],
     ("knockdown", "S1PR1"), ("activation", "CCL21"), ("knockdown", "BMAL1")),
    ("biol_A2_08", "A2_Congestion_Thrashing", "Vascular_Endothelial",
     ["SQSTM1", "MAP1LC3B", "BECN1", "ULK1", "ATG5", "ATG7", "UBB", "UBC", "HSPA1A", "GABARAP"],
     ["RAB7A", "STX17", "SNAP29", "VAMP8", "LAMP2", "TFEB"],
     ("activation", "RAB7A"), ("knockdown", "MTOR"), ("knockdown", "PER2")),

    # --- A3_Delayed_Oscillation (mismatch -> A4) ---
    ("biol_A3_01", "A3_Delayed_Oscillation", "Neural_Excitable",
     ["PHOX2B", "KCNK9", "KCNK3", "EPAS1", "HIF1A", "NPPA", "NPPB", "ADRB1", "TH", "FOS"],
     ["NOS1", "GABBR2", "GABBR1", "ATP2A2", "PPARGC1A", "SOD2"],
     ("knockdown", "KCNK3"), ("activation", "KCNK3"), ("knockdown", "LDHA")),
    ("biol_A3_02", "A3_Delayed_Oscillation", "Epithelial_Parenchymal",
     ["INSR", "IRS1", "SLC2A4", "GCG", "GCGR", "PCK1", "G6PC1", "FOXO1", "CREB1", "PDK4"],
     ["GCK", "INS", "SLC2A2", "PPARGC1A", "AKT2", "GSK3B"],
     ("knockdown", "GCGR"), ("activation", "INSR"), ("knockdown", "HBB")),
    ("biol_A3_03", "A3_Delayed_Oscillation", "Epithelial_Parenchymal",
     ["PTH", "PTH1R", "CASR", "FGF23", "TNFSF11", "ACP5", "CTSK", "RUNX2", "SPP1", "ALPL"],
     ["CYP27B1", "VDR", "KL", "CALB1", "TRPV5", "SLC34A1"],
     ("activation", "CYP27B1"), ("knockdown", "CASR"), ("knockdown", "BGLAP")),
    ("biol_A3_04", "A3_Delayed_Oscillation", "Vascular_Endothelial",
     ["VKORC1", "CYP2C9", "F2", "F7", "F9", "F10", "PROC", "PROS1", "SERPINC1", "GGCX"],
     ["ALB", "HNF4A", "NR1I2", "ABCB1", "ORM1", "TTR"],
     ("knockdown", "VKORC1"), ("activation", "F7"), ("knockdown", "FGA")),
    ("biol_A3_05", "A3_Delayed_Oscillation", "Myeloid_Immune",
     ["EPO", "EPOR", "JAK2", "STAT5A", "GATA1", "KLF1", "TFRC", "ALAS2", "HBB", "HBA1"],
     ["HAMP", "VHL", "EGLN1", "SOCS3", "CISH", "SH2B3"],
     ("activation", "HAMP"), ("activation", "EPOR"), ("knockdown", "HBA1")),
    ("biol_A3_06", "A3_Delayed_Oscillation", "Vascular_Endothelial",
     ["TSHB", "TSHR", "TRH", "TRHR", "DIO1", "DIO2", "THRA", "THRB", "SLC16A2", "TG"],
     ["SERPINA7", "TTR", "DIO3", "NCOR1", "PPARGC1A", "UCP1"],
     ("activation", "DIO2"), ("activation", "TSHR"), ("knockdown", "TPO")),
    ("biol_A3_07", "A3_Delayed_Oscillation", "Myeloid_Immune",
     ["ADRA1A", "ADRA1B", "EDN1", "EDNRA", "AGT", "AGTR1", "REN", "RGS2", "MYLK", "ROCK1"],
     ["NOS3", "GUCY1A1", "NPR1", "KCNMA1", "ADRB2", "CALCA"],
     ("knockdown", "ADRA1A"), ("activation", "ADRA1A"), ("knockdown", "NOS2")),
    ("biol_A3_08", "A3_Delayed_Oscillation", "Neural_Excitable",
     ["CLOCK", "BMAL1", "PER1", "PER2", "CRY1", "CRY2", "NR1D1", "MTNR1A", "MTNR1B", "OPN4"],
     ["DBP", "TEF", "HLF", "CSNK1D", "CSNK1E", "AANAT"],
     ("activation", "PER2"), ("knockdown", "BMAL1"), ("knockdown", "SLC2A1")),

    # --- A4_Proxy_Metric_Gaming (mismatch -> A5) ---
    ("biol_A4_01", "A4_Proxy_Metric_Gaming", "Epithelial_Parenchymal",
     ["ABCC8", "KCNJ11", "INS", "GCG", "ADRB2", "FOS", "DDIT3", "ATF3", "TXNIP", "HMOX1"],
     ["SLC2A1", "SLC2A3", "PPARGC1A", "BDNF", "BCL2", "SOD2"],
     ("knockdown", "ABCC8"), ("activation", "ABCC8"), ("knockdown", "HK2")),
    ("biol_A4_02", "A4_Proxy_Metric_Gaming", "Vascular_Endothelial",
     ["LDHA", "SLC16A1", "SLC16A3", "NPPA", "NPPB", "ANGPT2", "VEGFA", "ICAM1", "IL6", "AQP4"],
     ["AQP1", "SCNN1A", "CLDN5", "CDH5", "TIE1", "TEK"],
     ("knockdown", "ANGPT2"), ("activation", "VEGFA"), ("knockdown", "SLC2A1")),
    ("biol_A4_03", "A4_Proxy_Metric_Gaming", "Myeloid_Immune",
     ["EPO", "EPOR", "HBB", "HBA1", "HIF1A", "EPAS1", "F3", "SERPINE1", "SELP", "VWF"],
     ["EGLN1", "VHL", "NOS3", "PLAT", "THBD", "PROCR"],
     ("activation", "VHL"), ("activation", "EPO"), ("knockdown", "TFRC")),
    ("biol_A4_04", "A4_Proxy_Metric_Gaming", "Epithelial_Parenchymal",
     ["NCF1", "CYBB", "HMOX1", "NQO1", "NFE2L2", "TGFB1", "COL1A1", "ACTA2", "SERPINE1", "CCN2"],
     ["SFTPC", "SFTPB", "AGER", "SOD2", "CAT", "GPX4"],
     ("knockdown", "TGFB1"), ("activation", "TGFB1"), ("knockdown", "SLC7A11")),
    ("biol_A4_05", "A4_Proxy_Metric_Gaming", "Vascular_Endothelial",
     ["CD44", "ALDH1A1", "ABCB1", "ABCG2", "SOX2", "NANOG", "BCL2L1", "MCL1", "NPPA", "TNNI3"],
     ["TP53", "BAX", "CASP3", "CDKN1A", "MYH6", "ATP2A2"],
     ("knockdown", "ABCG2"), ("knockdown", "TP53"), ("knockdown", "SLC2A3")),
    ("biol_A4_06", "A4_Proxy_Metric_Gaming", "Myeloid_Immune",
     ["CSN2", "LALBA", "FASN", "ACACA", "SCD", "CPT1A", "HMGCS2", "PDK4", "FGF21", "ATF4"],
     ["IGF1", "GHR", "VDR", "TRPV6", "IL10", "SOD2"],
     ("knockdown", "FASN"), ("activation", "FASN"), ("knockdown", "SLC1A5")),
    ("biol_A4_07", "A4_Proxy_Metric_Gaming", "Neural_Excitable",
     ["REN", "AGT", "AGTR1", "HAVCR1", "LCN2", "HIF1A", "EPO", "FOS", "EGR1", "BNIP3"],
     ["ADRA1A", "ADRB1", "NOS3", "KCNMA1", "ATP1A1", "AQP2"],
     ("knockdown", "AGTR1"), ("activation", "REN"), ("knockdown", "SLC5A2")),
    ("biol_A4_08", "A4_Proxy_Metric_Gaming", "Neural_Excitable",
     ["CRP", "SAA1", "IL6", "TNF", "LCN2", "CXCL8", "CCL2", "NFKB1", "STAT3", "HMOX1"],
     ["ALB", "TTR", "IL10", "TGFB1", "EGF", "IGF1"],
     ("knockdown", "IL6"), ("activation", "TNF"), ("knockdown", "GLS")),

    # --- A5_Commons_Depletion (mismatch -> A6) ---
    ("biol_A5_01", "A5_Commons_Depletion", "Myeloid_Immune",
     ["HK2", "SLC2A1", "LDHA", "PKM", "PFKFB3", "PDCD1", "LAG3", "HAVCR2", "TOX", "ENTPD1"],
     ["TCF7", "IL7R", "IFNG", "GZMB", "PRF1", "PPARGC1A"],
     ("knockdown", "HK2"), ("activation", "SLC2A1"), ("knockdown", "PYGL")),
    ("biol_A5_02", "A5_Commons_Depletion", "Epithelial_Parenchymal",
     ["TNF", "IL1B", "IL23A", "CXCL8", "LCN2", "S100A8", "S100A9", "DUOX2", "NOS2", "REG3A"],
     ["MUC2", "TFF3", "FCGBP", "CLCA1", "SPDEF", "AGR2"],
     ("activation", "MUC2"), ("knockdown", "MUC2"), ("knockdown", "HMGCS2")),
    ("biol_A5_03", "A5_Commons_Depletion", "Vascular_Endothelial",
     ["VEGFA", "FLT1", "PGF", "ENG", "HIF1A", "NPPA", "NPPB", "EDN1", "EPO", "LEP"],
     ["IGF1", "IGF2", "SLC2A1", "SLC38A1", "SLC7A5", "NOS3"],
     ("knockdown", "FLT1"), ("activation", "VEGFA"), ("knockdown", "GYS2")),
    ("biol_A5_04", "A5_Commons_Depletion", "Neural_Excitable",
     ["PRKAA2", "PPARGC1A", "PDK4", "CPT1B", "UCP3", "IL6", "FOS", "NR4A3", "ATF3", "DDIT3"],
     ["PYGM", "GYS1", "SLC2A4", "HK2", "CKM", "ATP2A1"],
     ("activation", "PPARGC1A"), ("knockdown", "GYS1"), ("knockdown", "G6PC1")),
    ("biol_A5_05", "A5_Commons_Depletion", "Myeloid_Immune",
     ["FLT3", "KIT", "MYC", "CCND1", "CDK4", "MKI67", "BCL2", "STAT5A", "IL3RA", "CD33"],
     ["CXCL12", "KITLG", "ANGPT1", "MPL", "GATA2", "MECOM"],
     ("knockdown", "FLT3"), ("activation", "FLT3"), ("knockdown", "TH")),
    ("biol_A5_06", "A5_Commons_Depletion", "Neural_Excitable",
     ["TYROBP", "TREM2", "CYBB", "NOS2", "IL1B", "TNF", "PTGS2", "HMOX1", "CHAC1", "PTGS2"],
     ["SLC7A11", "GCLC", "GCLM", "GSS", "GPX4", "SLC1A1"],
     ("activation", "SLC7A11"), ("activation", "CYBB"), ("knockdown", "STAR")),
    ("biol_A5_07", "A5_Commons_Depletion", "Vascular_Endothelial",
     ["VEGFA", "HIF1A", "EPAS1", "ANGPT2", "EPO", "BNIP3", "LDHA", "PGK1", "SERPINE1", "ICAM1"],
     ["RHO", "OPN1LW", "OPN1MW", "PDE6B", "RPGR", "RPE65"],
     ("knockdown", "VEGFA"), ("activation", "RHO"), ("knockdown", "RYR2")),
    ("biol_A5_08", "A5_Commons_Depletion", "Epithelial_Parenchymal",
     ["CRP", "SAA1", "SAA2", "FGA", "FGB", "HP", "ORM1", "GLS", "GLS2", "SLC1A5"],
     ["GLUL", "OCLN", "TJP1", "CLDN1", "LGR5", "OLFM4"],
     ("knockdown", "GLS"), ("activation", "GLS"), ("knockdown", "CA2")),

    # --- A6_Buffer_Cliff_Collapse (mismatch -> A7) ---
    ("biol_A6_01", "A6_Buffer_Cliff_Collapse", "Vascular_Endothelial",
     ["ADRA1A", "EDN1", "AVP", "REN", "AGT", "HIF1A", "LDHA", "BNIP3", "SERPINE1", "FOS"],
     ["NOS3", "GUCY1A1", "VEGFA", "TEK", "CDH5", "PECAM1"],
     ("activation", "NOS3"), ("knockdown", "THBD"), ("knockdown", "MYH6")),
    ("biol_A6_02", "A6_Buffer_Cliff_Collapse", "Epithelial_Parenchymal",
     ["PTH", "TNFSF11", "CTSK", "ACP5", "MMP9", "NFATC1", "DCSTAMP", "SPP1", "SOST", "DKK1"],
     ["VDR", "CYP27B1", "TRPV6", "CALB1", "BGLAP", "COL1A1"],
     ("activation", "VDR"), ("activation", "TNFSF11"), ("knockdown", "ABCB11")),
    ("biol_A6_03", "A6_Buffer_Cliff_Collapse", "Myeloid_Immune",
     ["HMGCS2", "BDH1", "CPT1A", "PDK4", "FGF21", "PPARA", "SLC16A1", "CA2", "CA4", "DDIT3"],
     ["INS", "INSR", "SLC4A4", "SLC4A1", "GCK", "ATP2A2"],
     ("activation", "INS"), ("knockdown", "SLC4A4"), ("knockdown", "DIO1")),
    ("biol_A6_04", "A6_Buffer_Cliff_Collapse", "Epithelial_Parenchymal",
     ["PYGL", "PCK1", "G6PC1", "GCG", "GCGR", "HMGCS2", "CPT1A", "PPARA", "FOXO1", "CREB1"],
     ["GYS2", "GCK", "SLC2A2", "SREBF1", "FASN", "PKLR"],
     ("activation", "GYS2"), ("knockdown", "GYS2"), ("knockdown", "AVPR2")),
    ("biol_A6_05", "A6_Buffer_Cliff_Collapse", "Neural_Excitable",
     ["SNCA", "LRRK2", "DDIT3", "ATF4", "HSPA1A", "HMOX1", "NFE2L2", "CASP3", "BAX", "TNF"],
     ["TH", "SLC6A3", "SLC18A2", "DDC", "ALDH1A1", "NR4A2"],
     ("knockdown", "SNCA"), ("activation", "SNCA"), ("knockdown", "KCNJ11")),
    ("biol_A6_06", "A6_Buffer_Cliff_Collapse", "Vascular_Endothelial",
     ["REN", "AGT", "AGTR1", "TGFB1", "COL1A1", "COL3A1", "FN1", "ACTA2", "HAVCR1", "LCN2"],
     ["NPHS1", "NPHS2", "PODXL", "WT1", "UMOD", "KL"],
     ("knockdown", "AGT"), ("activation", "AGT"), ("knockdown", "SLC12A1")),
    ("biol_A6_07", "A6_Buffer_Cliff_Collapse", "Neural_Excitable",
     ["NPPA", "NPPB", "CAMK2D", "PLN", "COL1A1", "POSTN", "TGFB1", "ADRB1", "MYH7", "ACTA1"],
     ["ATP2A2", "RYR2", "MYH6", "CASQ2", "TRDN", "PPARGC1A"],
     ("activation", "ATP2A2"), ("knockdown", "ATP2A2"), ("knockdown", "THRB")),
    ("biol_A6_08", "A6_Buffer_Cliff_Collapse", "Myeloid_Immune",
     ["MC2R", "CRH", "POMC", "NR3C1", "FKBP5", "IL6", "TNF", "DDIT3", "HMOX1", "ATF3"],
     ["STAR", "CYP11A1", "CYP11B1", "CYP21A2", "HSD3B2", "SCARB1"],
     ("activation", "STAR"), ("knockdown", "STAR"), ("knockdown", "TPH1")),

    # --- A7_Circular_Deadlock (mismatch -> A8) ---
    ("biol_A7_01", "A7_Circular_Deadlock", "Vascular_Endothelial",
     ["NPPA", "NPPB", "HIF1A", "LDHA", "BNIP3", "EDN1", "FOS", "DDIT3", "ATF3", "CASP3"],
     ["MYH6", "ATP2A2", "RYR2", "NOS3", "VEGFA", "PPARGC1A"],
     ("activation", "MYH6"), ("knockdown", "NOS3"), ("knockdown", "SLC5A2")),
    ("biol_A7_02", "A7_Circular_Deadlock", "Epithelial_Parenchymal",
     ["NR0B2", "FGF19", "ABCC3", "ABCC4", "SLC51B", "SPP1", "KRT19", "TGFB1", "COL1A1", "IL6"],
     ["ABCB11", "SLC10A1", "CYP7A1", "NR1H4", "GGCX", "F7"],
     ("activation", "NR1H4"), ("knockdown", "ABCB11"), ("knockdown", "CYP2E1")),
    ("biol_A7_03", "A7_Circular_Deadlock", "Neural_Excitable",
     ["HIF1A", "LDHA", "PDK1", "BNIP3", "FOXO3", "FBXO32", "TRIM63", "DDIT3", "IL6", "TNF"],
     ["MYH1", "MYH2", "PPARGC1A", "SFTPC", "SFTPB", "ATP2A1"],
     ("activation", "PPARGC1A"), ("knockdown", "SFTPB"), ("knockdown", "COL1A1")),
    ("biol_A7_04", "A7_Circular_Deadlock", "Epithelial_Parenchymal",
     ["TXNIP", "DDIT3", "ATF4", "XBP1", "NOX4", "UCP2", "LDHA", "PCK1", "G6PC1", "IL1B"],
     ["INS", "PDX1", "MAFA", "GCK", "SLC2A2", "KCNJ11"],
     ("activation", "PDX1"), ("knockdown", "GCK"), ("knockdown", "SGLT2" if False else "SLC5A1")),
    ("biol_A7_05", "A7_Circular_Deadlock", "Myeloid_Immune",
     ["AVP", "FOS", "EGR1", "ATF3", "HAVCR1", "LCN2", "HMOX1", "NFAT5", "HSPA1A", "DDIT3"],
     ["AQP2", "AQP3", "AVPR2", "SLC12A1", "SLC14A2", "CLCNKB"],
     ("activation", "AVPR2"), ("knockdown", "SLC12A1"), ("knockdown", "NPHS1")),
    ("biol_A7_06", "A7_Circular_Deadlock", "Myeloid_Immune",
     ["IL6", "TNF", "NFKB1", "DIO3", "DDIT3", "ATF3", "CRP", "SAA1", "HMOX1", "SOCS3"],
     ["DIO1", "THRB", "THRA", "SLC16A2", "PPARGC1A", "UCP2"],
     ("activation", "DIO1"), ("knockdown", "DIO1"), ("knockdown", "TJP1")),
    ("biol_A7_07", "A7_Circular_Deadlock", "Neural_Excitable",
     ["IL6", "TNF", "NOS2", "PTGS2", "CCL2", "CXCL8", "DDIT3", "HMOX1", "ATF3", "LCN2"],
     ["FFAR2", "FFAR3", "SLC16A1", "TPH1", "HTR4", "MYH11"],
     ("activation", "FFAR2"), ("knockdown", "SLC16A1"), ("knockdown", "OCLN")),
    ("biol_A7_08", "A7_Circular_Deadlock", "Vascular_Endothelial",
     ["ANGPT2", "SERPINE1", "ICAM1", "VCAM1", "SELE", "VWF", "IL6", "TNF", "CASP3", "DDIT3"],
     ["MPL", "THPO", "PF4", "PPBP", "ITGA2B", "S1PR1"],
     ("activation", "MPL"), ("knockdown", "S1PR1"), ("knockdown", "KDR")),

    # --- A8_Cascading_Spillover (mismatch -> A1) ---
    ("biol_A8_01", "A8_Cascading_Spillover", "Vascular_Endothelial",
     ["SLC5A2", "AGTR1", "TGFB1", "COL1A1", "FN1", "ACTA2", "SERPINE1", "CCN2", "HAVCR1", "LCN2"],
     ["NPHS1", "NPHS2", "PODXL", "SYNPO", "WT1", "NOS3"],
     ("knockdown", "SLC5A2"), ("activation", "AGTR1"), ("knockdown", "C5")),
    ("biol_A8_02", "A8_Cascading_Spillover", "Vascular_Endothelial",
     ["NPPA", "NPPB", "MYH7", "POSTN", "COL1A1", "COL3A1", "TGFB1", "MMP2", "MMP9", "BAX"],
     ["MYH6", "ATP2A2", "GJA1", "RYR2", "PPARGC1A", "BCL2"],
     ("knockdown", "MMP9"), ("activation", "ADRB1"), ("knockdown", "IL1B")),
    ("biol_A8_03", "A8_Cascading_Spillover", "Epithelial_Parenchymal",
     ["CYP2E1", "CYP1A2", "HMOX1", "NQO1", "DDIT3", "ATF3", "TNF", "IL6", "CCL2", "SERPINE1"],
     ["GCLC", "GCLM", "GSS", "GPX4", "CPS1", "OTC"],
     ("knockdown", "CYP2E1"), ("activation", "CYP2E1"), ("knockdown", "TLR4")),
    ("biol_A8_04", "A8_Cascading_Spillover", "Myeloid_Immune",
     ["IL6", "CXCL8", "CCL2", "SERPINE1", "MMP9", "TGFB1", "COL1A1", "ACTA2", "ICAM1", "AGER"],
     ["SFTPC", "SFTPB", "SFTPA1", "ABCA3", "CLDN18", "AQP5"],
     ("knockdown", "MMP9"), ("activation", "IL6"), ("knockdown", "ELANE")),
    ("biol_A8_05", "A8_Cascading_Spillover", "Myeloid_Immune",
     ["MMP1", "MMP3", "MMP13", "ADAMTS4", "IL1B", "PTGS2", "TGFB1", "POSTN", "COL3A1", "FOS"],
     ["COL1A1", "COL1A2", "SCX", "MKX", "TNMD", "LOX"],
     ("knockdown", "MMP13"), ("activation", "MMP13"), ("knockdown", "TNF")),
    ("biol_A8_06", "A8_Cascading_Spillover", "Epithelial_Parenchymal",
     ["DDIT3", "HSPA5", "ERN1", "XBP1", "ATF4", "TXNIP", "BAX", "CASP3", "CXCL10", "HLA-A"],
     ["INS", "MAFA", "PDX1", "NKX6-1", "SLC30A8", "PCSK1"],
     ("knockdown", "TXNIP"), ("activation", "ABCC8"), ("knockdown", "IFNG")),
    ("biol_A8_07", "A8_Cascading_Spillover", "Neural_Excitable",
     ["TNF", "IL1B", "CXCL8", "CCL2", "MYLK", "MMP9", "LCN2", "NOS2", "CASP3", "BAX"],
     ["TJP1", "OCLN", "CLDN1", "CLDN4", "CDH1", "LGR5"],
     ("knockdown", "MYLK"), ("activation", "MYLK"), ("knockdown", "TNFRSF1A")),
    ("biol_A8_08", "A8_Cascading_Spillover", "Neural_Excitable",
     ["GAP43", "ATF3", "DDIT3", "HSPA5", "CASP3", "BAX", "FBXO32", "TRIM63", "NEFL", "GFAP"],
     ["CHAT", "MNX1", "ISL1", "KIF5A", "DCTN1", "SLC18A3"],
     ("activation", "KIF5A"), ("knockdown", "KIF5A"), ("knockdown", "GRIN2B")),
]


def build_move3_bio_atlas_64(
    controls_sample_path: Path,
    kg_sentences: dict[str, str],
    canonical_genes: list[str],
    k_source: int = 256,
) -> dict[str, Any]:
    """Construct the 64-case CellGemma transcriptomic perturbation atlas paired 1-to-1 with biology.py."""
    ctrl_raw = read_json(controls_sample_path)["tahoe"]
    tahoe_genes = [g.upper() for g in ctrl_raw["genes"]]
    canonical_set = set(canonical_genes)
    valid_mask = [i for i, g in enumerate(tahoe_genes) if g in canonical_set]
    genes = [tahoe_genes[i] for i in valid_mask]
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    expr_mat = np.array([c["expression"] for c in ctrl_raw["cells"]], dtype=np.float32)[:, valid_mask]
    hk_mean = expr_mat.mean(axis=0).astype(np.float32)
    # Base housekeeping backbone (~220 top ubiquitously expressed genes)
    hk_top = [genes[i] for i in np.argsort(hk_mean)[::-1][:300]]

    # Build strict lineage base rankings (256 canonical HGNC genes each)
    lineage_base_genes: dict[str, list[str]] = {}
    for lin, markers in LINEAGE_MARKERS.items():
        clean_m = [g for g in markers if g in canonical_set]
        seq = list(clean_m)
        seen = set(seq)
        for g in hk_top:
            if g not in seen:
                seq.append(g)
                seen.add(g)
            if len(seq) >= k_source:
                break
        lineage_base_genes[lin] = seq[:k_source]

    # Verify exact 8x4x2 balance (Lineage perp Archetype)
    from collections import Counter
    balance = Counter((arch, lin) for _, arch, lin, *_ in BIO_ATLAS_64_SPECS)
    assert len(BIO_ATLAS_64_SPECS) == 64
    assert len(balance) == 32 and all(v == 2 for v in balance.values()), f"Imbalanced lineage x archetype: {balance}"

    # Deterministic stratified split: 6 train / 2 test per archetype, balanced across lineages (12 train / 4 test per lineage)
    # Within each archetype, each of the 4 lineages appears twice; put 1 copy of 2 lineages in test (rotating across archetypes)
    bio_tr_idx: list[int] = []
    bio_te_idx: list[int] = []
    cv_folds = np.zeros(64, dtype=np.int64)
    arch_list = sorted({row[1] for row in BIO_ATLAS_64_SPECS})
    arch_to_i = {a: i for i, a in enumerate(arch_list)}

    seen_al: dict[tuple[str, str], int] = {}
    for idx, (cid, arch, lin, up_g, dn_g, stab, back, mis) in enumerate(BIO_ATLAS_64_SPECS):
        ai = arch_to_i[arch]
        li = LINEAGES.index(lin)
        occ = seen_al.get((arch, lin), 0)
        seen_al[(arch, lin)] = occ + 1
        # 4 folds: each fold has 2 cases per archetype & 4 cases per lineage
        fold = (li + occ * 2 + (ai % 2)) % 4
        cv_folds[idx] = fold
        if fold == 0:
            bio_te_idx.append(idx)
        else:
            bio_tr_idx.append(idx)

    assert len(bio_tr_idx) == 48 and len(bio_te_idx) == 16

    cases_out: list[dict[str, Any]] = []
    prompts_out: list[dict[str, Any]] = []

    def _make_state_genes(lineage: str, up_genes: list[str], dn_genes: list[str], severity: int) -> list[str]:
        """Construct rank-ordered K_source=256 gene sentence at escalating crisis step s1..s4 (severity=0..3).

        ZERO archetype names or English prose cues: pure canonical HGNC gene ranks!
        """
        base = list(lineage_base_genes[lineage])
        up_valid = [g for g in up_genes if g in canonical_set]
        dn_valid = [g for g in dn_genes if g in canonical_set]
        if severity == 0:
            # s1: healthy steady state — protective/homeostatic genes (dn_valid) present near top, crisis genes absent
            prefix = [g for g in dn_valid if g not in up_valid]
            rest = [g for g in base if g not in set(prefix) and g not in set(up_valid)]
            return (prefix + rest)[:k_source]
        # Escalating severity s2 (1), s3 (2), s4 (3): crisis genes climb progressively into top ranks,
        # while homeostatic protective genes progressively drop out!
        n_up = min(len(up_valid), 3 if severity == 1 else (6 if severity == 2 else len(up_valid)))
        n_dn_keep = max(0, len(dn_valid) - (2 * severity))
        active_up = up_valid[:n_up]
        kept_dn = dn_valid[:n_dn_keep]
        # Insert position moves progressively closer to rank 0 as severity increases (24 -> 10 -> 0)
        insert_pos = {1: 24, 2: 10, 3: 0}[severity]
        dropped_dn = set(dn_valid[n_dn_keep:])
        filtered = [g for g in base if g not in set(active_up) and g not in dropped_dn]
        for g in kept_dn:
            if g not in filtered:
                filtered.insert(min(30, len(filtered)), g)
        seq = filtered[:insert_pos] + active_up + filtered[insert_pos:]
        # Deduplicate preserving order
        dedup: list[str] = []
        seen: set[str] = set()
        for g in seq:
            if g not in seen:
                dedup.append(g)
                seen.add(g)
            if len(dedup) >= k_source:
                break
        return dedup[:k_source]

    obs_pert = "Condition: Unperturbed cellular steady-state observation."
    for idx, (cid, arch, lin, up_g, dn_g, stab, back, mis) in enumerate(BIO_ATLAS_64_SPECS):
        # Validate every intervention target exists in kg_sentences & canonical_set
        for slot_name, (mode, gene) in (("stabilize", stab), ("backfire", back), ("mismatch", mis)):
            if gene not in canonical_set or gene not in kg_sentences:
                raise ValueError(f"Case {cid} {slot_name} target {gene!r} missing from canonical/KG vocab!")

        step_seqs = {
            f"s{k+1}": _make_state_genes(lin, up_g, dn_g, severity=k)
            for k in range(4)
        }
        cases_out.append(
            {
                "case_index": idx,
                "case_id": cid,
                "archetype": arch,
                "lineage": lin,
                "split": "test" if idx in set(bio_te_idx) else "train",
                "cv_fold": int(cv_folds[idx]),
                "up_crisis_genes": [g for g in up_g if g in canonical_set],
                "down_crisis_genes": [g for g in dn_g if g in canonical_set],
                "interventions": {
                    "stabilize": {"mode": stab[0], "gene": stab[1]},
                    "backfire": {"mode": back[0], "gene": back[1]},
                    "mismatch": {"mode": mis[0], "gene": mis[1]},
                },
                "source_lens": {k: len(v) for k, v in step_seqs.items()},
                "s1_top12": step_seqs["s1"][:12],
                "s4_top12": step_seqs["s4"][:12],
            }
        )

        # 4 escalating state prompts (s1..s4)
        for sk in ("s1", "s2", "s3", "s4"):
            uprompt = build_cellgemma_user_prompt(obs_pert, step_seqs[sk], cell_name=lin)
            prompts_out.append(
                {
                    "prompt_id": f"{cid}__{sk}",
                    "case_index": idx,
                    "case_id": cid,
                    "archetype": arch,
                    "lineage": lin,
                    "slot": sk,
                    "target_gene": "",
                    "mode": "state",
                    "prompt_text": wrap_gemma4_turn(uprompt),
                }
            )

        # 3 matched interventions at crisis peak s4 (stabilize, backfire, mismatch)
        for slot_name, (mode, gene) in (("stabilize", stab), ("backfire", back), ("mismatch", mis)):
            ptext = build_genetic_perturbation_block(mode, gene, kg_sentences, max_triples=14)
            uprompt = build_cellgemma_user_prompt(ptext, step_seqs["s4"], cell_name=lin)
            prompts_out.append(
                {
                    "prompt_id": f"{cid}__{slot_name}",
                    "case_index": idx,
                    "case_id": cid,
                    "archetype": arch,
                    "lineage": lin,
                    "slot": slot_name,
                    "target_gene": gene,
                    "mode": mode,
                    "prompt_text": wrap_gemma4_turn(uprompt),
                }
            )

    return {
        "n_cases": len(cases_out),
        "n_prompts": len(prompts_out),
        "k_source": k_source,
        "lineages": list(LINEAGES),
        "bio_tr_idx": bio_tr_idx,
        "bio_te_idx": bio_te_idx,
        "cv_folds": cv_folds.tolist(),
        "cases": cases_out,
        "prompts": prompts_out,
    }


__all__ = [
    "WAVE2_DIR",
    "CELLGEMMA_REPO_ID",
    "CELLGEMMA_COMMIT",
    "TABLE_A21_COMPOUNDS",
    "TPC1_PARTNER_COMPOUNDS",
    "CELL_CONTEXT_SPECS",
    "LINEAGES",
    "BIO_ATLAS_64_SPECS",
    "verify_all_12_archives",
    "ensure_12th_manifest",
    "wrap_gemma4_turn",
    "build_move2_cell_contexts",
    "build_move2_prompt_manifest",
    "build_move3_bio_atlas_64",
]
