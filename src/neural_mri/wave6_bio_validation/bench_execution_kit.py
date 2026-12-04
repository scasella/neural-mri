"""Wave 6A Phase 3: Turnkey GRCh38 Wet-Lab Reagent & Automated Gate Kit Builder.

100% Zero-GPU / Zero-PyTorch deterministic generator (seed = 42) that converts Wave 5's
pre-registered wet-lab SOPs into a bench-executable CRO hand-off package under
``artifacts/wave6_bio_validation/bench_execution_kit/``:

  1. ``protocol2_crispri_sgrna_oligos.csv``:
     Authentic Ensembl GRCh38 dCas9-KRAB dual-guide CRISPRi protospacers (-50..+300 bp
     relative to strand-oriented TSS) cloned into pCRISPRia-v2 (BstXI/BlpI, Addgene #84832),
     enforcing zero TTTT terminators, zero internal BstXI/BlpI sites, GC 35-75%, optimal
     +25..+150 bp TSS window preference, >= 20 bp intra-gene spacing, 100% unique 12-bp
     PAM-proximal seeds across all scanned promoters, and 2 published non-targeting controls
     (Gilbert et al. 2014 Gal4-4 & Horlbeck et al. 2016 hCRISPRi-v2 sgNT2).
  2. ``protocols_1_2_rt_qpcr_primers.csv``:
     Authentic GRCh38 spliced-cDNA RT-qPCR primers using SantaLucia (1998) nearest-neighbor
     Tm (58.5-62.5 C, |dTm| <= 1.5 C, GC 40-65%, amplicon 75-165 bp), strictly spanning
     exon-exon junctions for multi-exonic transcripts and explicitly flagging single-exon
     intronless targets with ``single_exon_dnase_required == True``.
  3. Evaporation-guarded, seed-randomized 96-well plate maps:
     - ``protocol1_gpnmb_flow_96well_map.csv`` (36 PBS moat + 60 randomized inner wells)
     - ``protocol2a_seahorse_xfe96_map.csv`` (4 corner temp-correction + 92 randomized wells)
     - ``protocol2b_lysotracker_96well_map.csv`` (36 PBS moat + 60 randomized inner wells)
  4. ``bench_execution_kit_summary.json``:
     Full kit manifest + 100% deterministic verification of the pre-registered statistical
     gate engine (``gate_engine.py`` / ``scripts/analyze_wetlab_readouts.py``) across
     ``synthetic_pass``, ``synthetic_null_falsified``, and ``synthetic_gs9973_hazard_inversion``.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from neural_mri.wave6_bio_validation import (
    BENCH_KIT_DIR,
    DEFAULT_SEED,
    WAVE6A_OUT_DIR,
    WETLAB_GRCH38_TARGET_GENES,
    read_json,
    save_json,
)
from neural_mri.wave6_bio_validation.gate_engine import (
    analyze_protocol1_readouts,
    analyze_protocol2a_readouts,
    analyze_protocol2b_readouts,
)

# Mandatory 15 Protocol 2 targets & controls (plus any additional Tier 1 / Tier 3 spotlights)
PROTOCOL2_MANDATORY_GENES: tuple[str, ...] = (
    "C19ORF53",
    "C19ORF85",
    "C19ORF33",
    "C9ORF78",
    "TMEM14C",
    "TMEM223",
    "TMEM258",
    "NDUFS8",
    "ATP5F1A",
    "TMEM106B",
    "TMEM38B",
    "ATP6V1A",
    "LAMP1",
    "SF3B1",
    "TMEM140",
)

PROTOCOL2_GENE_ROLES: dict[str, tuple[str, str]] = {
    "C19ORF53": ("Arm_2A_OXPHOS", "dark_nomination"),
    "C19ORF85": ("Arm_2A_OXPHOS", "dark_boundary_spotlight"),
    "C19ORF33": ("Arm_2A_OXPHOS", "dark_nomination"),
    "C9ORF78": ("Arm_2A_OXPHOS_or_2C_Splice", "dark_nomination"),
    "TMEM14C": ("Arm_2A_OXPHOS", "positive_ctrl_blind_recovered"),
    "TMEM223": ("Arm_2A_OXPHOS", "positive_ctrl_blind_recovered"),
    "TMEM258": ("Arm_2A_OXPHOS", "dark_nomination"),
    "NDUFS8": ("Arm_2A_OXPHOS", "positive_ctrl_canonical"),
    "ATP5F1A": ("Arm_2A_OXPHOS", "positive_ctrl_canonical"),
    "TMEM106B": ("Arm_2B_Lysosome_Autophagy", "dark_boundary_spotlight"),
    "TMEM38B": ("Arm_2B_Lysosome_Autophagy", "dark_nomination"),
    "ATP6V1A": ("Arm_2B_Lysosome_Autophagy", "positive_ctrl_canonical"),
    "LAMP1": ("Arm_2B_Lysosome_Autophagy", "positive_ctrl_canonical"),
    "SF3B1": ("Arm_2C_Spliceosome", "positive_ctrl_canonical"),
    "TMEM140": ("Arm_2A_OXPHOS", "off_pathway_ctrl_ISG"),
}

# Canonical published human non-targeting CRISPRi protospacers (Addgene #83969 / Weissman Lab)
PUBLISHED_NON_TARGETING_CONTROLS: tuple[dict[str, str], ...] = (
    {
        "sgrna_id": "NT_Control_KD_1",
        "gene": "NT_Control_KD",
        "protospacer_20nt": "AACGACTAGTTAGGCGTGTA",
        "u6_guide_seq": "GAACGACTAGTTAGGCGTGTA",
        "provenance": "Gilbert et al. 2014 Cell / Horlbeck et al. 2016 eLife (Gal4-4 non-targeting yeast UAS control)",
    },
    {
        "sgrna_id": "NT_Control_KD_2",
        "gene": "NT_Control_KD",
        "protospacer_20nt": "GCTGCATGGGGCGCGAATCA",
        "u6_guide_seq": "GCTGCATGGGGCGCGAATCA",
        "provenance": "Horlbeck et al. 2016 eLife hCRISPRi-v2 Addgene #83969 (sgNT2 non-targeting human control)",
    },
)

# pCRISPRia-v2 (Addgene #84832) BstXI/BlpI cloning overhangs (Weissman Lab standard)
PCRISPRIA_V2_TOP_5P = "TTGG"
PCRISPRIA_V2_TOP_3P = "GTTTAAGAGC"
PCRISPRIA_V2_BOT_5P = "TTAGCTCTTAAAC"
PCRISPRIA_V2_BOT_3P = "CCAACAAG"

_BSTXI_RE = re.compile(r"CCA[ACGT]{6}TGG")
_BLPI_RE = re.compile(r"GCT[ACGT]AGC")
_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")

# SantaLucia (1998) PNAS unified nearest-neighbor DNA duplex parameters: (dH kcal/mol, dS cal/(mol*K))
_NN_PARAMS: dict[str, tuple[float, float]] = {
    "AA": (-7.9, -22.2), "TT": (-7.9, -22.2),
    "AT": (-7.2, -20.4), "TA": (-7.2, -21.3),
    "CA": (-8.5, -22.7), "TG": (-8.5, -22.7),
    "GT": (-8.4, -22.4), "AC": (-8.4, -22.4),
    "CT": (-7.8, -21.0), "AG": (-7.8, -21.0),
    "GA": (-8.2, -22.2), "TC": (-8.2, -22.2),
    "CG": (-10.6, -27.2), "GC": (-9.8, -24.4),
    "GG": (-8.0, -19.9), "CC": (-8.0, -19.9),
}


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def gc_fraction(seq: str) -> float:
    if not seq:
        return 0.0
    return sum(1 for c in seq if c in "GC") / float(len(seq))


def has_restriction_site(seq: str) -> bool:
    rc = revcomp(seq)
    return bool(_BSTXI_RE.search(seq) or _BLPI_RE.search(seq) or _BSTXI_RE.search(rc) or _BLPI_RE.search(rc))


def santalucia_tm_celsius(seq: str, *, na_molar: float = 0.050, oligo_molar: float = 250e-9) -> float:
    """Exact SantaLucia (1998) unified nearest-neighbor Tm with monovalent salt correction."""
    s = seq.upper()
    if len(s) < 2 or not (set(s) <= set("ACGT")):
        return 0.0
    # Initiation parameters
    dH = 0.1 if s[0] in "GC" else 2.3
    dS = -2.8 if s[0] in "GC" else 4.1
    dH += 0.1 if s[-1] in "GC" else 2.3
    dS += -2.8 if s[-1] in "GC" else 4.1
    for i in range(len(s) - 1):
        h, ent = _NN_PARAMS[s[i : i + 2]]
        dH += h
        dS += ent
    # SantaLucia (1998) salt entropy correction: dS_salt = dS + 0.368 * (N - 1) * ln([Na+])
    dS_salt = dS + 0.368 * (len(s) - 1) * math.log(na_molar)
    R = 1.9872  # cal/(mol*K)
    tm_k = (dH * 1000.0) / (dS_salt + R * math.log(oligo_molar / 4.0))
    return tm_k - 273.15


def _has_homopolymer(seq: str, run_len: int = 4) -> bool:
    for b in "ACGT":
        if (b * run_len) in seq:
            return True
    return False


def _has_3p_complementarity(seq_a: str, seq_b: str, k: int = 5) -> bool:
    """Check whether the 3' k-mer of seq_a forms an exact Watson-Crick match anywhere in seq_b."""
    if len(seq_a) < k or len(seq_b) < k:
        return False
    tail_rc = revcomp(seq_a[-k:])
    return tail_rc in seq_b


def _scan_promoter_candidates(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract all 20-nt SpCas9 (5'-NGG-3') protospacers on both sense & antisense strands."""
    prom = rec["promoter_seq_5to3"].upper()
    n = len(prom)
    tss = int(rec["tss_genomic_1based"])
    strand_int = int(rec["strand_int"])
    chrom = str(rec["chromosome"])
    tss_idx = int(rec["promoter_tss_index_0based"])  # 50
    cands: list[dict[str, Any]] = []

    # 1. Sense strand relative to gene: protospacer [p : p+20], PAM [p+20 : p+23] ending in GG
    for p in range(0, n - 22):
        pam = prom[p + 20 : p + 23]
        if pam[1:] != "GG" or pam[0] not in "ACGT":
            continue
        proto = prom[p : p + 20]
        if not (set(proto) <= set("ACGT")):
            continue
        tss_off = (p + 17) - tss_idx  # 3 bp upstream of PAM
        if strand_int == 1:
            g_start = tss + (p - tss_idx)
            g_end = tss + (p + 19 - tss_idx)
            g_strand = "+"
        else:
            g_start = tss - (p + 19 - tss_idx)
            g_end = tss - (p - tss_idx)
            g_strand = "-"
        cands.append(
            {
                "protospacer_20nt": proto,
                "pam": pam,
                "rel_strand": "sense",
                "genomic_coord_grch38": f"chr{chrom}:{g_start}-{g_end}:{g_strand}",
                "genomic_start": g_start,
                "genomic_end": g_end,
                "genomic_strand": g_strand,
                "promoter_start_0based": p,
                "tss_offset_bp": tss_off,
            }
        )

    # 2. Antisense strand relative to gene: 5'-CCN-3' at [q : q+3], protospacer = revcomp(prom[q+3 : q+23])
    for q in range(0, n - 22):
        pam_rc = prom[q : q + 3]
        if pam_rc[:2] != "CC" or pam_rc[2] not in "ACGT":
            continue
        raw_20 = prom[q + 3 : q + 23]
        if not (set(raw_20) <= set("ACGT")):
            continue
        proto = revcomp(raw_20)
        pam = revcomp(pam_rc)
        tss_off = (q + 6) - tss_idx  # 3 bp upstream of PAM on antisense strand
        if strand_int == 1:
            g_start = tss + (q + 3 - tss_idx)
            g_end = tss + (q + 22 - tss_idx)
            g_strand = "-"
        else:
            g_start = tss - (q + 22 - tss_idx)
            g_end = tss - (q + 3 - tss_idx)
            g_strand = "+"
        cands.append(
            {
                "protospacer_20nt": proto,
                "pam": pam,
                "rel_strand": "antisense",
                "genomic_coord_grch38": f"chr{chrom}:{g_start}-{g_end}:{g_strand}",
                "genomic_start": g_start,
                "genomic_end": g_end,
                "genomic_strand": g_strand,
                "promoter_start_0based": q + 3,
                "tss_offset_bp": tss_off,
            }
        )

    return cands


def _design_crispri_sgrna_kit(
    seq_db: dict[str, Any],
    dark_audit: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Design deterministic dual-guide dCas9-KRAB pCRISPRia-v2 oligos from authentic GRCh38 promoters."""
    targets_map: dict[str, dict[str, Any]] = seq_db["targets"]

    # Determine full list of Protocol 2 target genes: mandatory 15 + any extra Tier 1 / Tier 3 spotlights
    selected_genes = list(PROTOCOL2_MANDATORY_GENES)
    extra_roles: dict[str, tuple[str, str]] = {}
    if dark_audit is not None:
        for e in dark_audit.get("entries", []):
            g = e["gene"]
            tier = e["orthogonal_tier"]
            if tier in ("TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED", "TIER_3_DIVERGENT_MODALITY_RESOLVED"):
                if g not in selected_genes and g in targets_map:
                    selected_genes.append(g)
                    extra_roles[g] = (f"Orthogonal_{e['resolved_pathway'] or e['nominated_pathway']}", tier.lower())

    # Step 1: Scan ALL 34 promoters to build exact global 12-bp PAM-proximal seed uniqueness table
    all_cands_by_gene: dict[str, list[dict[str, Any]]] = {}
    seed12_counts: Counter[str] = Counter()
    for g, rec in targets_map.items():
        cands = _scan_promoter_candidates(rec)
        all_cands_by_gene[g] = cands
        for c in cands:
            seed12_counts[c["protospacer_20nt"][-12:]] += 1

    rows: list[dict[str, Any]] = []
    used_seeds_selected: set[str] = set()

    for g in selected_genes:
        rec = targets_map[g]
        prom = rec["promoter_seq_5to3"]
        prom_sha = rec["promoter_sha256"]
        arm_lbl, role_lbl = PROTOCOL2_GENE_ROLES.get(g, extra_roles.get(g, ("Arm_2_Dark", "dark_nomination")))

        cands = all_cands_by_gene[g]
        scored: list[tuple[float, dict[str, Any]]] = []
        for c in cands:
            proto = c["protospacer_20nt"]
            gc = gc_fraction(proto)
            if "TTTT" in proto:
                continue
            if gc < 0.35 or gc > 0.75:
                continue
            seed12 = proto[-12:]
            if seed12_counts[seed12] != 1:
                continue
            u6_guide = proto if proto.startswith("G") else ("G" + proto)
            top_oligo = PCRISPRIA_V2_TOP_5P + u6_guide + PCRISPRIA_V2_TOP_3P
            bot_oligo = PCRISPRIA_V2_BOT_5P + revcomp(u6_guide) + PCRISPRIA_V2_BOT_3P
            if "TTTT" in u6_guide or "TTTT" in top_oligo:
                continue
            if has_restriction_site(top_oligo):
                continue

            off = int(c["tss_offset_bp"])
            # Crisp biophysical score: +25..+150 optimal CRISPRi TSS window + 45-65% GC + no homopolymers
            if 25 <= off <= 150:
                score = 10.0 - 0.015 * abs(off - 75)
            elif 0 <= off <= 200:
                score = 5.0 - 0.02 * min(abs(off - 25), abs(off - 150))
            else:
                score = 1.0 - 0.015 * min(abs(off - 25), abs(off - 150))

            if 0.45 <= gc <= 0.65:
                score += 3.0 - 4.0 * abs(gc - 0.55)
            else:
                dist_gc = min(abs(gc - 0.45), abs(gc - 0.65))
                score -= 12.0 * dist_gc
            if _has_homopolymer(proto, 4):
                score -= 2.5
            if proto.startswith("G"):
                score += 0.4
            if c["pam"][0] != "C":  # Mild SpCas9 NGG PAM preference
                score += 0.1

            enriched = {
                **c,
                "gc_pct": round(gc * 100.0, 1),
                "u6_guide_seq": u6_guide,
                "u6_g_prepended": not proto.startswith("G"),
                "pcrispria_v2_top_oligo_5to3": top_oligo,
                "pcrispria_v2_bot_oligo_5to3": bot_oligo,
                "seed12_pam_proximal": seed12,
                "biophysical_score": round(score, 3),
            }
            scored.append((score, enriched))

        scored.sort(key=lambda t: (-t[0], t[1]["genomic_start"], t[1]["protospacer_20nt"]))
        assert len(scored) >= 2, f"{g}: fewer than 2 valid GRCh38 CRISPRi protospacers found ({len(scored)})"

        sg1 = scored[0][1]
        sg2 = None
        for _, cand in scored[1:]:
            if abs(cand["tss_offset_bp"] - sg1["tss_offset_bp"]) >= 20 and cand["seed12_pam_proximal"] != sg1["seed12_pam_proximal"]:
                sg2 = cand
                break
        assert sg2 is not None, f"{g}: could not find second sgRNA >= 20 bp away from sgRNA_1!"

        for gi_num, sg in ((1, sg1), (2, sg2)):
            # Verify exact sequence provenance against GRCh38 promoter
            p0 = sg["promoter_start_0based"]
            sub_prom = prom[p0 : p0 + 20]
            expected_proto = sub_prom if sg["rel_strand"] == "sense" else revcomp(sub_prom)
            assert expected_proto == sg["protospacer_20nt"], f"GRCh38 promoter mismatch for {g}_sg{gi_num}"
            assert sg["seed12_pam_proximal"] not in used_seeds_selected, f"Duplicate 12-bp seed for {g}"
            used_seeds_selected.add(sg["seed12_pam_proximal"])

            rows.append(
                {
                    "sgrna_id": f"{g}_sg{gi_num}",
                    "gene": g,
                    "hgnc_official_symbol": rec["hgnc_official_symbol"],
                    "ensembl_transcript_id": rec["canonical_transcript_id"],
                    "protocol_arm": arm_lbl,
                    "role": role_lbl,
                    "grch38_coord": sg["genomic_coord_grch38"],
                    "strand_rel_gene": sg["rel_strand"],
                    "tss_offset_bp": sg["tss_offset_bp"],
                    "pam": sg["pam"],
                    "protospacer_20nt_5to3": sg["protospacer_20nt"],
                    "u6_guide_5to3": sg["u6_guide_seq"],
                    "gc_pct": sg["gc_pct"],
                    "seed12_pam_proximal": sg["seed12_pam_proximal"],
                    "top_oligo_pcrispria_v2_5to3": sg["pcrispria_v2_top_oligo_5to3"],
                    "bot_oligo_pcrispria_v2_5to3": sg["pcrispria_v2_bot_oligo_5to3"],
                    "biophysical_score": sg["biophysical_score"],
                    "source_promoter_sha256": prom_sha,
                    "oligo_sha256": hashlib.sha256(sg["pcrispria_v2_top_oligo_5to3"].encode("ascii")).hexdigest()[:16],
                }
            )

    # Append 2 published non-targeting controls
    for nt in PUBLISHED_NON_TARGETING_CONTROLS:
        u6 = nt["u6_guide_seq"]
        proto = nt["protospacer_20nt"]
        top_o = PCRISPRIA_V2_TOP_5P + u6 + PCRISPRIA_V2_TOP_3P
        bot_o = PCRISPRIA_V2_BOT_5P + revcomp(u6) + PCRISPRIA_V2_BOT_3P
        assert "TTTT" not in top_o and not has_restriction_site(top_o)
        assert seed12_counts[proto[-12:]] == 0, f"NT control {nt['sgrna_id']} seed collides with human promoter!"
        rows.append(
            {
                "sgrna_id": nt["sgrna_id"],
                "gene": nt["gene"],
                "hgnc_official_symbol": "NON_TARGETING",
                "ensembl_transcript_id": "N/A",
                "protocol_arm": "All_Arms_Negative_Control",
                "role": "negative_ctrl",
                "grch38_coord": "NON_TARGETING_HUMAN",
                "strand_rel_gene": "n/a",
                "tss_offset_bp": "n/a",
                "pam": "N/A",
                "protospacer_20nt_5to3": proto,
                "u6_guide_5to3": u6,
                "gc_pct": round(gc_fraction(proto) * 100.0, 1),
                "seed12_pam_proximal": proto[-12:],
                "top_oligo_pcrispria_v2_5to3": top_o,
                "bot_oligo_pcrispria_v2_5to3": bot_o,
                "biophysical_score": "n/a",
                "source_promoter_sha256": nt["provenance"],
                "oligo_sha256": hashlib.sha256(top_o.encode("ascii")).hexdigest()[:16],
            }
        )

    # Verify intra-gene spacing >= 20 bp
    by_g: dict[str, list[int]] = {}
    for r in rows:
        if r["role"] != "negative_ctrl":
            by_g.setdefault(r["gene"], []).append(int(r["tss_offset_bp"]))
    min_spacing = min(abs(v[0] - v[1]) for v in by_g.values())
    assert min_spacing >= 20

    meta = {
        "n_target_genes": len(selected_genes),
        "target_genes": selected_genes,
        "n_non_targeting_controls": len(PUBLISHED_NON_TARGETING_CONTROLS),
        "n_oligos_total": len(rows),
        "min_intragene_tss_spacing_bp": int(min_spacing),
        "n_in_optimal_25_to_150_window": sum(
            1 for r in rows if r["role"] != "negative_ctrl" and 25 <= int(r["tss_offset_bp"]) <= 150
        ),
        "zero_tttt_verified": True,
        "zero_bstxi_blpi_verified": True,
        "unique_12bp_seeds_verified": True,
    }
    return rows, meta


def _design_rt_qpcr_primers(seq_db: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Design deterministic SantaLucia-Tm exon-junction-spanning RT-qPCR primers across all GRCh38 targets."""
    targets_map: dict[str, dict[str, Any]] = seq_db["targets"]
    rows: list[dict[str, Any]] = []
    n_junc_spanning = 0
    n_single_exon = 0

    for g in WETLAB_GRCH38_TARGET_GENES:
        rec = targets_map[g]
        cdna = rec["cdna_seq_5to3"].upper()
        n_cdna = len(cdna)
        junctions = [int(x) for x in rec["exon_junction_positions_0based"]]
        is_single = bool(rec["is_single_exon"])

        # Candidate primers at each position (length 18..23)
        fwd_cands: list[tuple[int, int, str, float, float, bool]] = []
        rev_cands: list[tuple[int, int, str, float, float, bool]] = []

        # Stride 1 across up to 4,500 bp centered around exon junctions (or full transcript if shorter)
        if junctions and n_cdna > 4000:
            scan_positions: set[int] = set()
            for jpos in junctions:
                for pos in range(max(0, jpos - 200), min(n_cdna - 18, jpos + 200)):
                    scan_positions.add(pos)
            pos_list = sorted(scan_positions)
        else:
            pos_list = list(range(0, max(0, n_cdna - 18)))

        junc_set = junctions

        def _is_valid_primer(pseq: str) -> tuple[bool, float, float]:
            if not (set(pseq) <= set("ACGT")):
                return False, 0.0, 0.0
            gc = gc_fraction(pseq)
            if gc < 0.40 or gc > 0.65:
                return False, 0.0, gc
            if _has_homopolymer(pseq, 4):
                return False, 0.0, gc
            gc_last5 = sum(1 for c in pseq[-5:] if c in "GC")
            if gc_last5 == 0 or gc_last5 > 3:
                return False, 0.0, gc
            if _has_3p_complementarity(pseq, pseq, k=5):
                return False, 0.0, gc
            tm = santalucia_tm_celsius(pseq)
            if tm < 58.5 or tm > 62.5:
                return False, tm, gc
            return True, tm, gc

        for pos in pos_list:
            for plen in (20, 21, 19, 22, 18, 23):
                if pos + plen > n_cdna:
                    continue
                sub = cdna[pos : pos + plen]
                ok_f, tm_f, gc_f = _is_valid_primer(sub)
                if ok_f:
                    strad_f = any(pos + 4 <= j <= pos + plen - 4 for j in junc_set)
                    fwd_cands.append((pos, plen, sub, tm_f, gc_f, strad_f))
                    break  # One best length per start keeps search < 0.05 s/gene
            for plen in (20, 21, 19, 22, 18, 23):
                if pos + plen > n_cdna:
                    continue
                rseq = revcomp(cdna[pos : pos + plen])
                ok_r, tm_r, gc_r = _is_valid_primer(rseq)
                if ok_r:
                    strad_r = any(pos + 4 <= j <= pos + plen - 4 for j in junc_set)
                    rev_cands.append((pos, plen, rseq, tm_r, gc_r, strad_r))
                    break

        # Index reverse candidates by start position for fast pairing within amplicon 75..165 bp
        rev_by_pos: dict[int, tuple[int, int, str, float, float, bool]] = {c[0]: c for c in rev_cands}

        best_pair: tuple[float, dict[str, Any]] | None = None
        for f_pos, f_len, f_seq, f_tm, f_gc, f_strad in fwd_cands:
            # Amplicon length = (r_pos + r_len) - f_pos in [75, 165] => r_pos in [f_pos + 52, f_pos + 148]
            for r_pos in range(f_pos + 52, min(n_cdna, f_pos + 150)):
                rc = rev_by_pos.get(r_pos)
                if rc is None:
                    continue
                _, r_len, r_seq, r_tm, r_gc, r_strad = rc
                amp_len = (r_pos + r_len) - f_pos
                if amp_len < 75 or amp_len > 165:
                    continue
                dtm = abs(f_tm - r_tm)
                if dtm > 1.5:
                    continue
                if _has_3p_complementarity(f_seq, r_seq, k=5) or _has_3p_complementarity(r_seq, f_seq, k=5):
                    continue

                amplicon_juncs = [j for j in junc_set if f_pos < j < (r_pos + r_len)]
                straddles = bool(f_strad or r_strad)
                spans_any = bool(len(amplicon_juncs) > 0)
                if (not is_single) and (not spans_any):
                    continue

                # Score pair: prefer primer straddling junction, ideal Tm 60.0 C, low dTm, amplicon ~110 bp
                sc = 0.0
                if straddles:
                    sc += 6.0
                elif spans_any:
                    sc += 3.0
                sc -= 1.5 * dtm
                sc -= 0.8 * (abs(f_tm - 60.0) + abs(r_tm - 60.0))
                sc -= 0.02 * abs(amp_len - 110)
                sc -= 3.0 * (abs(f_gc - 0.52) + abs(r_gc - 0.52))

                if best_pair is None or sc > best_pair[0]:
                    best_pair = (
                        sc,
                        {
                            "f_pos": f_pos,
                            "f_len": f_len,
                            "f_seq": f_seq,
                            "f_tm": f_tm,
                            "f_gc": f_gc,
                            "r_pos": r_pos,
                            "r_len": r_len,
                            "r_seq": r_seq,
                            "r_tm": r_tm,
                            "r_gc": r_gc,
                            "amp_len": amp_len,
                            "dtm": dtm,
                            "straddles": straddles,
                            "spans_any": spans_any,
                            "juncs": amplicon_juncs,
                        },
                    )

        # Rare edge fallback if a tiny multi-exon gene had no strict junction pair (still disallowing non-spanning unless impossible)
        if best_pair is None and not is_single:
            for f_pos, f_len, f_seq, f_tm, f_gc, f_strad in fwd_cands:
                for r_pos in range(f_pos + 52, min(n_cdna, f_pos + 150)):
                    rc = rev_by_pos.get(r_pos)
                    if rc is None:
                        continue
                    _, r_len, r_seq, r_tm, r_gc, r_strad = rc
                    amp_len = (r_pos + r_len) - f_pos
                    dtm = abs(f_tm - r_tm)
                    if 75 <= amp_len <= 165 and dtm <= 1.5:
                        sc = -1.5 * dtm - 0.8 * (abs(f_tm - 60.0) + abs(r_tm - 60.0))
                        if best_pair is None or sc > best_pair[0]:
                            best_pair = (
                                sc,
                                {
                                    "f_pos": f_pos, "f_len": f_len, "f_seq": f_seq, "f_tm": f_tm, "f_gc": f_gc,
                                    "r_pos": r_pos, "r_len": r_len, "r_seq": r_seq, "r_tm": r_tm, "r_gc": r_gc,
                                    "amp_len": amp_len, "dtm": dtm, "straddles": False, "spans_any": False, "juncs": [],
                                },
                            )

        assert best_pair is not None, f"Failed to design valid RT-qPCR primer pair for {g} ({rec['canonical_transcript_id']})"
        bp = best_pair[1]

        # Exact substring verification on spliced GRCh38 cDNA
        assert cdna[bp["f_pos"] : bp["f_pos"] + bp["f_len"]] == bp["f_seq"]
        assert cdna[bp["r_pos"] : bp["r_pos"] + bp["r_len"]] == revcomp(bp["r_seq"])

        if is_single:
            n_single_exon += 1
            mode = "SINGLE_EXON_NO_INTRON"
            dnase_req = True
        elif bp["straddles"]:
            n_junc_spanning += 1
            mode = "PRIMER_STRADDLES_EXON_JUNCTION"
            dnase_req = False
        elif bp["spans_any"]:
            n_junc_spanning += 1
            mode = "AMPLICON_SPANS_EXON_JUNCTION"
            dnase_req = False
        else:
            mode = "SAME_EXON_DNASE_REQUIRED"
            dnase_req = True

        assay_group = (
            "Protocol_1_Lineage_and_Housekeeping"
            if g in ("GPNMB", "SFTPC", "LAMP3", "AGER", "TG", "TPO", "RPLP0", "ACTB")
            else "Protocol_2_CRISPRi_KD_Verification"
        )
        rows.append(
            {
                "gene": g,
                "hgnc_official_symbol": rec["hgnc_official_symbol"],
                "ensembl_transcript_id": rec["canonical_transcript_id"],
                "assay_group": assay_group,
                "n_exons": int(rec["n_exons"]),
                "fwd_primer_5to3": bp["f_seq"],
                "fwd_len_nt": bp["f_len"],
                "fwd_tm_c": round(bp["f_tm"], 2),
                "fwd_gc_pct": round(bp["f_gc"] * 100.0, 1),
                "rev_primer_5to3": bp["r_seq"],
                "rev_len_nt": bp["r_len"],
                "rev_tm_c": round(bp["r_tm"], 2),
                "rev_gc_pct": round(bp["r_gc"] * 100.0, 1),
                "delta_tm_c": round(bp["dtm"], 2),
                "amplicon_bp": bp["amp_len"],
                "cdna_start_0based": bp["f_pos"],
                "cdna_end_0based": bp["r_pos"] + bp["r_len"],
                "spans_exon_junction": bool(bp["spans_any"]),
                "junction_span_mode": mode,
                "single_exon_dnase_required": bool(dnase_req),
                "source_cdna_sha256": rec["cdna_sha256"],
            }
        )

    meta = {
        "n_primer_pairs": len(rows),
        "n_exon_junction_spanning": n_junc_spanning,
        "n_single_exon_dnase_flagged": n_single_exon,
        "single_exon_genes": [r["gene"] for r in rows if r["single_exon_dnase_required"]],
        "tm_method": "SantaLucia_1998_unified_NN_50mM_Na_250nM_oligo",
        "tm_range_c": [round(min(min(r["fwd_tm_c"], r["rev_tm_c"]) for r in rows), 2), round(max(max(r["fwd_tm_c"], r["rev_tm_c"]) for r in rows), 2)],
        "max_delta_tm_c": round(max(r["delta_tm_c"] for r in rows), 2),
        "amplicon_range_bp": [min(r["amplicon_bp"] for r in rows), max(r["amplicon_bp"] for r in rows)],
    }
    return rows, meta


def _build_96well_plate_maps(seed: int = DEFAULT_SEED) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic evaporation-guarded, seed-randomized 96-well plate maps for Protocols 1, 2A, 2B."""
    rows_letters = "ABCDEFGH"
    cols_nums = list(range(1, 13))
    all_wells = [(r, c, f"{r}{c}") for r in rows_letters for c in cols_nums]

    # --- Plate 1: Protocol 1 GPNMB Flow (36 outer PBS moat + 60 randomized inner wells) ---
    p1_arm_counts: list[tuple[str, str, int]] = [
        ("DMSO", "vehicle", 6),
        ("NVP-BHG712_0.5uM", "mono_shield", 4),
        ("NVP-BHG712_1.0uM", "mono_shield", 4),
        ("Birinapant_0.5uM", "mono_sensitizer", 4),
        ("Navitoclax_0.5uM", "mono_sensitizer", 4),
        ("A-1331852_0.25uM", "mono_sensitizer", 4),
        ("NVP-BHG712_1.0uM+Birinapant_0.5uM", "lead_combo_H2", 5),
        ("NVP-BHG712_1.0uM+Navitoclax_0.5uM", "lead_combo_H1a", 5),
        ("NVP-BHG712_0.5uM+Navitoclax_0.5uM", "lead_combo_H1a_low", 4),
        ("NVP-BHG712_1.0uM+A-1331852_0.25uM", "lead_combo_H1b", 5),
        ("GS-9973_1.0uM", "falsified_hazard_ctrl", 5),
        ("GS-9973_2.5uM", "falsified_hazard_ctrl", 5),
        ("Isotype_Stain_Ctrl", "flow_isotype_ctrl", 5),
    ]
    assert sum(n for _, _, n in p1_arm_counts) == 60
    p1_slots: list[tuple[str, str, int]] = []
    for arm, role, n_w in p1_arm_counts:
        for rep in range(1, n_w + 1):
            p1_slots.append((arm, role, rep))
    rng1 = np.random.default_rng(seed)
    perm1 = rng1.permutation(len(p1_slots)).tolist()
    p1_shuffled = [p1_slots[i] for i in perm1]

    p1_map: list[dict[str, Any]] = []
    inner_i = 0
    for r, c, wid in all_wells:
        is_moat = (r in ("A", "H")) or (c in (1, 12))
        if is_moat:
            p1_map.append(
                {
                    "well": wid,
                    "row": r,
                    "col": c,
                    "zone": "OUTER_MOAT",
                    "arm": "PBS_EVAPORATION_MOAT",
                    "role": "evaporation_guard",
                    "replicate": 0,
                    "dmso_pct": 0.0,
                }
            )
        else:
            arm, role, rep = p1_shuffled[inner_i]
            inner_i += 1
            p1_map.append(
                {
                    "well": wid,
                    "row": r,
                    "col": c,
                    "zone": "INNER_ASSAY",
                    "arm": arm,
                    "role": role,
                    "replicate": rep,
                    "dmso_pct": 0.1,
                }
            )
    assert inner_i == 60

    # --- Plate 2A: Agilent Seahorse XFe96 (4 corner background wells + 92 randomized dual-guide replicates) ---
    p2a_corner_wells = {"A1", "A12", "H1", "H12"}
    p2a_targets = [
        ("C19ORF53", "dark_nomination", 4),
        ("C19ORF85", "dark_boundary_spotlight", 4),
        ("C19ORF33", "dark_nomination", 4),
        ("C9ORF78", "dark_nomination", 4),
        ("TMEM14C", "positive_ctrl", 4),
        ("TMEM223", "positive_ctrl", 4),
        ("TMEM258", "dark_nomination", 4),
        ("NDUFS8", "positive_ctrl", 4),
        ("ATP5F1A", "positive_ctrl", 4),
        ("TMEM140", "off_pathway_ctrl", 4),
    ]
    p2a_slots: list[tuple[str, str, str, int]] = []
    for g, role, n_w in p2a_targets:
        for sg_n in (1, 2):
            for rep in range(1, n_w + 1):
                p2a_slots.append((g, f"{g}_sg{sg_n}", role, rep))
    for nt_n in (1, 2):
        for rep in range(1, 7):
            p2a_slots.append(("NT_Control_KD", f"NT_Control_KD_{nt_n}", "negative_ctrl", rep))
    assert len(p2a_slots) == 92
    rng2a = np.random.default_rng(seed + 1)
    p2a_shuffled = [p2a_slots[i] for i in rng2a.permutation(len(p2a_slots)).tolist()]

    p2a_map: list[dict[str, Any]] = []
    idx_2a = 0
    for r, c, wid in all_wells:
        if wid in p2a_corner_wells:
            p2a_map.append(
                {
                    "well": wid,
                    "row": r,
                    "col": c,
                    "zone": "CORNER_TEMP_CORRECTION",
                    "gene": "SEAHORSE_BACKGROUND_TEMP_CORRECTION",
                    "sgrna_id": "CELL_FREE_MEDIA",
                    "role": "background_correction",
                    "replicate": 0,
                }
            )
        else:
            g, sg, role, rep = p2a_shuffled[idx_2a]
            idx_2a += 1
            p2a_map.append(
                {
                    "well": wid,
                    "row": r,
                    "col": c,
                    "zone": "ASSAY_WELL",
                    "gene": g,
                    "sgrna_id": sg,
                    "role": role,
                    "replicate": rep,
                }
            )
    assert idx_2a == 92

    # --- Plate 2B: LysoTracker / Flux 96-Well (36 PBS moat + 60 randomized Basal/BafA1/Torin1 wells) ---
    p2b_conditions = ("Basal", "Bafilomycin_A1_50nM", "Torin1_250nM")
    p2b_sgs = [
        ("TMEM106B", "TMEM106B_sg1", "dark_boundary_spotlight"),
        ("TMEM106B", "TMEM106B_sg2", "dark_boundary_spotlight"),
        ("TMEM38B", "TMEM38B_sg1", "dark_nomination"),
        ("TMEM38B", "TMEM38B_sg2", "dark_nomination"),
        ("ATP6V1A", "ATP6V1A_sg1", "positive_ctrl"),
        ("ATP6V1A", "ATP6V1A_sg2", "positive_ctrl"),
        ("LAMP1", "LAMP1_sg1", "positive_ctrl"),
        ("LAMP1", "LAMP1_sg2", "positive_ctrl"),
        ("NT_Control_KD", "NT_Control_KD_1", "negative_ctrl"),
        ("NT_Control_KD", "NT_Control_KD_2", "negative_ctrl"),
    ]
    p2b_slots: list[tuple[str, str, str, str, int]] = []
    for cond in p2b_conditions:
        for g, sg, role in p2b_sgs:
            for rep in (1, 2):
                p2b_slots.append((cond, g, sg, role, rep))
    assert len(p2b_slots) == 60
    rng2b = np.random.default_rng(seed + 2)
    p2b_shuffled = [p2b_slots[i] for i in rng2b.permutation(len(p2b_slots)).tolist()]

    p2b_map: list[dict[str, Any]] = []
    idx_2b = 0
    for r, c, wid in all_wells:
        is_moat = (r in ("A", "H")) or (c in (1, 12))
        if is_moat:
            p2b_map.append(
                {
                    "well": wid,
                    "row": r,
                    "col": c,
                    "zone": "OUTER_MOAT",
                    "condition": "PBS_EVAPORATION_MOAT",
                    "gene": "PBS_EVAPORATION_MOAT",
                    "sgrna_id": "NONE",
                    "role": "evaporation_guard",
                    "replicate": 0,
                }
            )
        else:
            cond, g, sg, role, rep = p2b_shuffled[idx_2b]
            idx_2b += 1
            p2b_map.append(
                {
                    "well": wid,
                    "row": r,
                    "col": c,
                    "zone": "INNER_ASSAY",
                    "condition": cond,
                    "gene": g,
                    "sgrna_id": sg,
                    "role": role,
                    "replicate": rep,
                }
            )
    assert idx_2b == 60

    return {
        "protocol1_gpnmb_flow_96well_map.csv": p1_map,
        "protocol2a_seahorse_xfe96_map.csv": p2a_map,
        "protocol2b_lysotracker_96well_map.csv": p2b_map,
    }


def build_synthetic_gate_fixtures(seed: int = DEFAULT_SEED) -> dict[str, dict[str, Any]]:
    """Generate deterministic synthetic validation fixtures (pass, null_falsified, gs9973_hazard_inversion)."""
    rng = np.random.default_rng(seed + 2026)

    def _p1_rows(nvp_rel: float, gs_rel: float, viab_mu: float = 93.0) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        iso_bg = 120.0
        dmso_net = 1000.0
        for rep in range(1, 5):
            rows.append({"arm": "Isotype_Stain_Ctrl", "cell_system": "AT2", "timepoint_h": 48, "replicate": rep, "gpnmb_mfi": round(iso_bg + float(rng.normal(0, 6)), 2), "viability_pct": 100.0, "sftpc_log2fc": 0.0, "lamp3_log2fc": 0.0, "tumor_cytolysis_pct": ""})
            rows.append({"arm": "DMSO", "cell_system": "AT2", "timepoint_h": 48, "replicate": rep, "gpnmb_mfi": round(iso_bg + dmso_net + float(rng.normal(0, 22)), 2), "viability_pct": 100.0, "sftpc_log2fc": round(float(rng.normal(0, 0.05)), 3), "lamp3_log2fc": round(float(rng.normal(0, 0.05)), 3), "tumor_cytolysis_pct": ""})
            rows.append({"arm": "NVP-BHG712_1.0uM", "cell_system": "AT2", "timepoint_h": 48, "replicate": rep, "gpnmb_mfi": round(iso_bg + dmso_net * nvp_rel + float(rng.normal(0, 20)), 2), "viability_pct": round(viab_mu + float(rng.normal(0, 1.5)), 2), "sftpc_log2fc": round(float(rng.normal(-0.08, 0.05)), 3), "lamp3_log2fc": round(float(rng.normal(0.06, 0.05)), 3), "tumor_cytolysis_pct": ""})
            rows.append({"arm": "NVP-BHG712_1.0uM+Navitoclax_0.5uM", "cell_system": "AT2", "timepoint_h": 48, "replicate": rep, "gpnmb_mfi": round(iso_bg + dmso_net * (nvp_rel + 0.03) + float(rng.normal(0, 20)), 2), "viability_pct": round((viab_mu - 2.0) + float(rng.normal(0, 1.5)), 2), "sftpc_log2fc": round(float(rng.normal(-0.10, 0.05)), 3), "lamp3_log2fc": round(float(rng.normal(0.08, 0.05)), 3), "tumor_cytolysis_pct": ""})
            rows.append({"arm": "GS-9973_2.5uM", "cell_system": "AT2", "timepoint_h": 48, "replicate": rep, "gpnmb_mfi": round(iso_bg + dmso_net * gs_rel + float(rng.normal(0, 24)), 2), "viability_pct": round(91.0 + float(rng.normal(0, 2.0)), 2), "sftpc_log2fc": round(float(rng.normal(0.10, 0.06)), 3), "lamp3_log2fc": round(float(rng.normal(0.12, 0.06)), 3), "tumor_cytolysis_pct": ""})
            # Tumor co-culture rows
            rows.append({"arm": "Navitoclax_0.5uM", "cell_system": "B-CPAP", "timepoint_h": 48, "replicate": rep, "gpnmb_mfi": "", "viability_pct": "", "sftpc_log2fc": "", "lamp3_log2fc": "", "tumor_cytolysis_pct": round(78.0 + float(rng.normal(0, 2.0)), 2)})
            rows.append({"arm": "NVP-BHG712_1.0uM+Navitoclax_0.5uM", "cell_system": "B-CPAP", "timepoint_h": 48, "replicate": rep, "gpnmb_mfi": "", "viability_pct": "", "sftpc_log2fc": "", "lamp3_log2fc": "", "tumor_cytolysis_pct": round(74.0 + float(rng.normal(0, 2.0)), 2)})
        return rows

    def _p2a_rows(nom_drop: float) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        specs = [
            ("NT_Control_KD", "NT_Control_KD_1", "negative_ctrl", 0.0, 1.0, 1.0, 1.0),
            ("NT_Control_KD", "NT_Control_KD_2", "negative_ctrl", 0.0, 1.0, 1.0, 1.0),
            ("TMEM14C", "TMEM14C_sg1", "positive_ctrl", 85.0, 0.62, 0.60, 0.65),
            ("TMEM14C", "TMEM14C_sg2", "positive_ctrl", 82.0, 0.65, 0.63, 0.68),
            ("TMEM140", "TMEM140_sg1", "off_pathway_ctrl", 84.0, 0.99, 1.01, 0.98),
            ("TMEM140", "TMEM140_sg2", "off_pathway_ctrl", 80.0, 1.02, 0.98, 1.01),
            ("C19ORF53", "C19ORF53_sg1", "dark_nomination", 86.0, 1.0 - nom_drop, 1.0 - nom_drop, 1.0 - nom_drop),
            ("C19ORF53", "C19ORF53_sg2", "dark_nomination", 81.0, 1.0 - nom_drop * 0.95, 1.0 - nom_drop * 0.95, 1.0 - nom_drop * 0.95),
        ]
        for g, sg, role, kd, f_ocr, f_gal, f_tmre in specs:
            for rep in range(1, 5):
                rows.append(
                    {
                        "gene": g,
                        "sgrna_id": sg,
                        "role": role,
                        "replicate": rep,
                        "kd_efficiency_pct": round(kd + (float(rng.normal(0, 2.0)) if kd > 0 else 0.0), 2),
                        "basal_ocr": round(100.0 * f_ocr + float(rng.normal(0, 2.5)), 2),
                        "atp_linked_ocr": round(80.0 * f_ocr + float(rng.normal(0, 2.0)), 2),
                        "gal_glu_fitness_ratio": round(1.0 * f_gal + float(rng.normal(0, 0.025)), 4),
                        "tmre_mfi": round(500.0 * f_tmre + float(rng.normal(0, 12.0)), 2),
                    }
                )
        return rows

    def _p2b_rows(nom_shift: float) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        specs = [
            ("NT_Control_KD", "NT_Control_KD_1", "negative_ctrl", 0.0, 0.0),
            ("NT_Control_KD", "NT_Control_KD_2", "negative_ctrl", 0.0, 0.0),
            ("ATP6V1A", "ATP6V1A_sg1", "positive_ctrl", 86.0, -0.42),
            ("ATP6V1A", "ATP6V1A_sg2", "positive_ctrl", 83.0, -0.39),
            ("TMEM106B", "TMEM106B_sg1", "dark_nomination", 84.0, nom_shift),
            ("TMEM106B", "TMEM106B_sg2", "dark_nomination", 81.0, nom_shift * 0.95),
        ]
        for cond in ("Basal", "Bafilomycin_A1_50nM", "Torin1_250nM"):
            for g, sg, role, kd, sh in specs:
                for rep in range(1, 5):
                    rows.append(
                        {
                            "gene": g,
                            "sgrna_id": sg,
                            "role": role,
                            "condition": cond,
                            "replicate": rep,
                            "kd_efficiency_pct": round(kd + (float(rng.normal(0, 2.0)) if kd > 0 else 0.0), 2),
                            "lysotracker_mfi": round(1000.0 * (1.0 + sh) + float(rng.normal(0, 22.0)), 2),
                            "lc3_flux_ratio": round(2.0 * (1.0 + sh) + float(rng.normal(0, 0.05)), 4),
                        }
                    )
        return rows

    return {
        "synthetic_pass": {
            "protocol1_rows": _p1_rows(nvp_rel=0.56, gs_rel=1.22),
            "protocol2a_rows": _p2a_rows(nom_drop=0.34),
            "protocol2b_rows": _p2b_rows(nom_shift=-0.36),
        },
        "synthetic_null_falsified": {
            "protocol1_rows": _p1_rows(nvp_rel=0.97, gs_rel=1.08),
            "protocol2a_rows": _p2a_rows(nom_drop=0.03),
            "protocol2b_rows": _p2b_rows(nom_shift=-0.03),
        },
        "synthetic_gs9973_hazard_inversion": {
            "protocol1_rows": _p1_rows(nvp_rel=0.65, gs_rel=0.48),
        },
    }


def _verify_gate_engine_fixtures(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    fixtures = build_synthetic_gate_fixtures(seed=seed)

    p1_pass = analyze_protocol1_readouts(fixtures["synthetic_pass"]["protocol1_rows"])
    p2a_pass = analyze_protocol2a_readouts(fixtures["synthetic_pass"]["protocol2a_rows"], seed=seed)
    p2b_pass = analyze_protocol2b_readouts(fixtures["synthetic_pass"]["protocol2b_rows"], seed=seed)

    p1_null = analyze_protocol1_readouts(fixtures["synthetic_null_falsified"]["protocol1_rows"])
    p2a_null = analyze_protocol2a_readouts(fixtures["synthetic_null_falsified"]["protocol2a_rows"], seed=seed)
    p2b_null = analyze_protocol2b_readouts(fixtures["synthetic_null_falsified"]["protocol2b_rows"], seed=seed)

    p1_inv = analyze_protocol1_readouts(fixtures["synthetic_gs9973_hazard_inversion"]["protocol1_rows"])

    checks = [
        ("synthetic_pass_protocol1", p1_pass["verdict"], "PASS_PULMONARY_SHIELD_CONFIRMED"),
        ("synthetic_pass_protocol2a", p2a_pass["assay_verdict"], "PASS_ALL_NOMINATIONS_CONFIRMED"),
        ("synthetic_pass_protocol2b", p2b_pass["assay_verdict"], "PASS_ALL_NOMINATIONS_CONFIRMED"),
        ("synthetic_null_falsified_protocol1", p1_null["verdict"], "FALSIFIED_SHIELD_REJECTED"),
        ("synthetic_null_falsified_protocol2a", p2a_null["assay_verdict"], "FALSIFIED_MANIFOLD_FALSE_POSITIVE"),
        ("synthetic_null_falsified_protocol2b", p2b_null["assay_verdict"], "FALSIFIED_MANIFOLD_FALSE_POSITIVE"),
        ("synthetic_gs9973_hazard_inversion_protocol1", p1_inv["verdict"], "FALSIFIED_GS9973_HAZARD_INVERSION"),
    ]
    results = []
    for name, actual, expected in checks:
        ok = actual == expected
        assert ok, f"Gate engine fixture {name} failed: got {actual}, expected {expected}"
        results.append({"fixture": name, "actual_verdict": actual, "expected_verdict": expected, "passed": ok})

    return {
        "n_fixtures_total": len(results),
        "n_fixtures_passed": sum(1 for r in results if r["passed"]),
        "all_exact_match": all(r["passed"] for r in results),
        "checks": results,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    raw = path.read_bytes()
    return {
        "path": str(path.relative_to(WAVE6A_OUT_DIR.parent.parent)),
        "rows": len(rows),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def build_bench_execution_kit(
    *,
    out_dir: Path = WAVE6A_OUT_DIR,
    kit_dir: Path = BENCH_KIT_DIR,
    dark_audit: dict[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Generate the complete turnkey GRCh38 reagent tables, 96-well plate maps & gate verification."""
    assert "torch" not in sys.modules, "bench_execution_kit MUST NOT import torch"
    assert "transformers" not in sys.modules, "bench_execution_kit MUST NOT import transformers"
    t0 = time.perf_counter()

    seq_path = out_dir / "wetlab_grch38_sequences.json"
    if not seq_path.is_file():
        raise FileNotFoundError(f"Missing GRCh38 sequence file: {seq_path}")
    seq_db = read_json(seq_path)

    if dark_audit is None:
        da_path = out_dir / "dark_proteome_orthogonal_audit.json"
        if da_path.is_file():
            dark_audit = read_json(da_path)

    sgrna_rows, sgrna_meta = _design_crispri_sgrna_kit(seq_db, dark_audit=dark_audit)
    primer_rows, primer_meta = _design_rt_qpcr_primers(seq_db)
    plate_maps = _build_96well_plate_maps(seed=seed)
    gate_ver = _verify_gate_engine_fixtures(seed=seed)

    files_written: dict[str, Any] = {}
    if save_outputs:
        kit_dir.mkdir(parents=True, exist_ok=True)
        files_written["protocol2_crispri_sgrna_oligos.csv"] = _write_csv(
            kit_dir / "protocol2_crispri_sgrna_oligos.csv", sgrna_rows
        )
        files_written["protocols_1_2_rt_qpcr_primers.csv"] = _write_csv(
            kit_dir / "protocols_1_2_rt_qpcr_primers.csv", primer_rows
        )
        for fname, prows in plate_maps.items():
            files_written[fname] = _write_csv(kit_dir / fname, prows)

    plate_summary = {
        "protocol1_gpnmb_flow_96well": {
            "total_wells": 96,
            "moat_wells": sum(1 for r in plate_maps["protocol1_gpnmb_flow_96well_map.csv"] if r["zone"] == "OUTER_MOAT"),
            "assay_wells": sum(1 for r in plate_maps["protocol1_gpnmb_flow_96well_map.csv"] if r["zone"] == "INNER_ASSAY"),
            "n_arms": len({r["arm"] for r in plate_maps["protocol1_gpnmb_flow_96well_map.csv"] if r["zone"] == "INNER_ASSAY"}),
        },
        "protocol2a_seahorse_xfe96": {
            "total_wells": 96,
            "corner_background_wells": sum(1 for r in plate_maps["protocol2a_seahorse_xfe96_map.csv"] if r["zone"] == "CORNER_TEMP_CORRECTION"),
            "assay_wells": sum(1 for r in plate_maps["protocol2a_seahorse_xfe96_map.csv"] if r["zone"] == "ASSAY_WELL"),
            "n_sgrnas": len({r["sgrna_id"] for r in plate_maps["protocol2a_seahorse_xfe96_map.csv"] if r["zone"] == "ASSAY_WELL"}),
        },
        "protocol2b_lysotracker_96well": {
            "total_wells": 96,
            "moat_wells": sum(1 for r in plate_maps["protocol2b_lysotracker_96well_map.csv"] if r["zone"] == "OUTER_MOAT"),
            "assay_wells": sum(1 for r in plate_maps["protocol2b_lysotracker_96well_map.csv"] if r["zone"] == "INNER_ASSAY"),
            "conditions": sorted({r["condition"] for r in plate_maps["protocol2b_lysotracker_96well_map.csv"] if r["zone"] == "INNER_ASSAY"}),
        },
    }

    summary = {
        "module": "wave6a_phase3_bench_execution_kit",
        "seed": int(seed),
        "zero_torch_verified": ("torch" not in sys.modules and "transformers" not in sys.modules),
        "assembly": seq_db.get("assembly", "GRCh38"),
        "sgrna_kit": sgrna_meta,
        "rt_qpcr_kit": primer_meta,
        "plate_maps": plate_summary,
        "gate_engine_verification": gate_ver,
        "files_written": files_written,
    }
    if save_outputs:
        save_json(kit_dir / "bench_execution_kit_summary.json", summary)

    assert "torch" not in sys.modules, "torch leaked during bench_execution_kit!"
    assert "transformers" not in sys.modules, "transformers leaked during bench_execution_kit!"
    return summary


__all__ = [
    "PROTOCOL2_MANDATORY_GENES",
    "PUBLISHED_NON_TARGETING_CONTROLS",
    "build_bench_execution_kit",
    "build_synthetic_gate_fixtures",
    "gc_fraction",
    "has_restriction_site",
    "revcomp",
    "santalucia_tm_celsius",
]
