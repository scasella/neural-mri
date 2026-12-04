# Supplementary Data Dictionary — bioRxiv Preprint Supplement

**Companion Preprint:** *Mechanistic MRI of a 42-Layer Transcriptomic Foundation Model: KV-Sharing Phase Transitions, De-Texted Pulmonary Safety Triage, and a 3-Way Human Dark-Proteome Atlas*  
**Author:** Stephen Casella (Independent Researcher, `sjcasella@icloud.com`) — December 2026  
**Repository & Observatory:** `https://github.com/scasella/neural-mri` | `https://scasella.github.io/neural-mri/`

This directory packages exact, bit-for-bit copies of the five GRCh38 reagent and randomized 96-well plate-map CSV tables checksum-locked under **Manifest #18** (`artifacts/wave6_bio_validation/archive_wave6_bio_validation.sha256`).

---

## 1. File Inventory & Manifest #18 SHA-256 Digests

| Table | Filename | Rows | Bytes | SHA-256 Digest (Manifest #18 Exact Match) |
|---|---|---:|---:|---|
| **Table S1** | `protocol2_crispri_sgrna_oligos.csv` | 38 | 13,870 | `a4c32357fa42f8f034ebdfa9d994fe4c5cc10986f5a2c11f28cf9a0a4892f68f` |
| **Table S2** | `protocols_1_2_rt_qpcr_primers.csv` | 34 | 9,336 | `9de032e01be66f88b90557b2dca9e44957483cd445e583c8252466f6b0455707` |
| **Table S3** | `protocol1_gpnmb_flow_96well_map.csv` | 96 | 6,152 | `4c51f9a50fa33cdfbf7920f020e0f4875197119d03baaa65f11e3b76d145a5f6` |
| **Table S4** | `protocol2a_seahorse_xfe96_map.csv` | 96 | 5,904 | `ddd5a4a55c66fe53ef50aa67111a4b7fbe6329a7146bf123d8560f00c2332f6b` |
| **Table S5** | `protocol2b_lysotracker_96well_map.csv` | 96 | 7,582 | `81ce7c5ca341826fff0c25c15018f3bc76718865263b85b4178271859b22abbc` |

---

## 2. Provenance & Biophysical Design Rules

- **Genome Assembly & Sequence Provenance:** Every target promoter (`-50..+300 bp` relative to strand-oriented canonical TSS) and spliced cDNA sequence was retrieved directly from **Ensembl GRCh38** and SHA-256 hashed in `artifacts/wave6_bio_validation/wetlab_grch38_sequences.json` (`d9c290c1...`, Manifest #18).
- **Table S1 (`protocol2_crispri_sgrna_oligos.csv`, 38 guide records = 18 target genes × 2 independent sgRNAs + 2 published non-targeting controls):**
  - Cloning overhangs target `pCRISPRia-v2` (`BstXI`/`BlpI`, Addgene `#84832`; Weissman Lab standard).
  - Non-targeting controls (`NT_Control_KD_1`, `NT_Control_KD_2`) are published human controls (Gilbert et al. 2014 / Horlbeck et al. 2016 `hCRISPRi-v2`, Addgene `#83969`).
  - Hard constraints enforced: `0` Pol-III `TTTT` terminators, `0` internal `BstXI`/`BlpI` restriction sites, GC `35–75%`, `>= 20 bp` intra-gene TSS spacing (`36/36` targeting guides in optimal `+25..+150 bp` window).
  - **Scope of 12-bp Seed Uniqueness Check:** Every targeting protospacer's 12-bp PAM-proximal seed (`seed12_pam_proximal`) is verified unique across all `34` GRCh38 target promoters scanned in this panel (and across all `38` selected guide records, with `0` NT-control collisions). Standard genome-wide off-target alignment (e.g., Bowtie/Cas-OFFinder against whole GRCh38) is recommended as a routine CRO synthesis check prior to cloning.
- **Table S2 (`protocols_1_2_rt_qpcr_primers.csv`, 34 RT-qPCR primer pairs):**
  - Thermodynamic melting temperatures (`fwd_tm_c`, `rev_tm_c`, `delta_tm_c`) follow SantaLucia (1998) unified nearest-neighbor DNA duplex parameters (`50 mM` Na+, `250 nM` oligo): `Tm` range `58.64–60.47 °C`, max `|delta_Tm| = 0.43 °C`, amplicon length `77–163 bp`.
  - **`32/34` pairs span an exon–exon junction** (`spans_exon_junction = True`); **`2/34` single-exon intronless targets (`C6ORF226`, `TMEM158`)** are explicitly flagged `single_exon_dnase_required = True` requiring DNase I treatment and `-RT` controls.
- **Tables S3–S5 (`96-well` randomized plate maps, `seed = 42`):**
  - **Table S3 (Protocol 1):** `36` outer PBS evaporation-moat wells (`A1–A12`, `H1–H12`, cols `1`/`12`) + `60` randomized inner assay wells across `13` arms (`0.1%` matched DMSO).
  - **Table S4 (Protocol 2A, Seahorse XFe96):** `4` corner temperature-correction background wells (`A1`, `A12`, `H1`, `H12`) + `92` randomized dual-guide replicate wells.
  - **Table S5 (Protocol 2B, LysoTracker / LC3-II Flux):** `36` outer PBS moat wells + `60` randomized inner wells spanning `Basal`, `Bafilomycin_A1_50nM`, and `Torin1_250nM`.

---

## 3. Column-by-Column Schema Reference

### Table S1: `protocol2_crispri_sgrna_oligos.csv`
| Column | Type / Unit | Description |
|---|---|---|
| `sgrna_id` | string | Unique guide identifier (`<GENE>_sg1`, `<GENE>_sg2`, or `NT_Control_KD_1/2`) |
| `gene` | string | Assay gene label |
| `hgnc_official_symbol` | string | Official HGNC symbol (`NON_TARGETING` for NT controls) |
| `ensembl_transcript_id` | string | Canonical Ensembl GRCh38 transcript ID (`ENST...`) |
| `protocol_arm` | string | Protocol assignment (`Arm_2A_OXPHOS`, `Arm_2B_Lysosome_Autophagy`, etc.) |
| `role` | string | Control/target role (`dark_nomination`, `dark_boundary_spotlight`, `positive_ctrl_*`, `off_pathway_ctrl_ISG`, `negative_ctrl`) |
| `grch38_coord` | string | 1-based GRCh38 protospacer coordinates (`chr<N>:<start>-<end>:<strand>`) |
| `strand_rel_gene` | string | Protospacer orientation relative to gene transcription (`sense`, `antisense`, `n/a`) |
| `tss_offset_bp` | int (bp) | Distance from canonical TSS to 3 bp upstream of PAM (`n/a` for NT) |
| `pam` | string | 3-nt SpCas9 PAM sequence (`NGG`) |
| `protospacer_20nt_5to3` | string (20 nt) | Genomic 20-nt protospacer (`5'->3'`) |
| `u6_guide_5to3` | string (20–21 nt) | U6-ready guide sequence (`5'` `G` prepended if protospacer does not start with `G`) |
| `gc_pct` | float (%) | GC content percentage of the 20-nt protospacer |
| `seed12_pam_proximal` | string (12 nt) | PAM-proximal 12-nt seed verified unique across the 34-promoter panel |
| `top_oligo_pcrispria_v2_5to3` | string (nt) | Top cloning oligo (`5'->3'`) with `pCRISPRia-v2` `BstXI`/`BlpI` overhangs |
| `bot_oligo_pcrispria_v2_5to3` | string (nt) | Bottom cloning oligo (`5'->3'`) with `pCRISPRia-v2` `BstXI`/`BlpI` overhangs |
| `biophysical_score` | float | Deterministic TSS-window + GC + homopolymer design score (`n/a` for NT) |
| `source_promoter_sha256` | hex / string | SHA-256 of source GRCh38 promoter (or literature provenance for NT controls) |
| `oligo_sha256` | hex (16 chars) | Short SHA-256 fingerprint of `top_oligo_pcrispria_v2_5to3` |

### Table S2: `protocols_1_2_rt_qpcr_primers.csv`
| Column | Type / Unit | Description |
|---|---|---|
| `gene`, `hgnc_official_symbol`, `ensembl_transcript_id` | string | Target gene, official HGNC symbol, and canonical Ensembl GRCh38 transcript |
| `assay_group` | string | `Protocol_1_Lineage_and_Housekeeping` or `Protocol_2_CRISPRi_KD_Verification` |
| `n_exons` | int | Exon count of the canonical transcript (`1` for intronless genes) |
| `fwd_primer_5to3`, `rev_primer_5to3` | string (nt) | Forward and reverse RT-qPCR primer sequences (`5'->3'`) |
| `fwd_len_nt`, `rev_len_nt` | int (nt) | Primer lengths (`18–23 nt`) |
| `fwd_tm_c`, `rev_tm_c`, `delta_tm_c` | float (°C) | SantaLucia (1998) nearest-neighbor melting temperatures and `|Tm_fwd - Tm_rev|` |
| `fwd_gc_pct`, `rev_gc_pct` | float (%) | Primer GC percentages |
| `amplicon_bp` | int (bp) | Spliced-cDNA amplicon length (`77–163 bp`) |
| `cdna_start_0based`, `cdna_end_0based` | int (bp) | 0-based start and end coordinates on canonical spliced GRCh38 cDNA |
| `spans_exon_junction` | bool | `True` for the `32` multi-exon junction-spanning pairs; `False` for `2` single-exon pairs |
| `junction_span_mode` | string | `PRIMER_STRADDLES_EXON_JUNCTION`, `AMPLICON_SPANS_EXON_JUNCTION`, or `SINGLE_EXON_NO_INTRON` |
| `single_exon_dnase_required` | bool | `True` for `C6ORF226` and `TMEM158` (DNase I + `-RT` control required) |
| `source_cdna_sha256` | hex | SHA-256 digest of source GRCh38 spliced cDNA |

### Tables S3–S5: Randomized 96-Well Plate Maps
| Column | Applies To | Type / Unit | Description |
|---|---|---|---|
| `well`, `row`, `col` | S3, S4, S5 | string, char, int | 96-well plate coordinate (`A1`–`H12`) |
| `zone` | S3, S4, S5 | string | `OUTER_MOAT`, `CORNER_TEMP_CORRECTION`, `INNER_ASSAY`, or `ASSAY_WELL` |
| `arm` | S3 | string | Drug treatment arm (`DMSO`, `NVP-BHG712_*`, combinations, `GS-9973_*`, `Isotype_Stain_Ctrl`) |
| `dmso_pct` | S3 | float (%) | Final DMSO concentration (`0.1%` across all inner assay wells; `0.0%` moat) |
| `condition` | S5 | string | Flux condition (`Basal`, `Bafilomycin_A1_50nM`, `Torin1_250nM`, or `PBS_EVAPORATION_MOAT`) |
| `gene`, `sgrna_id` | S4, S5 | string | Target gene and sgRNA guide ID (or background/moat label) |
| `role`, `replicate` | S3, S4, S5 | string, int | Experimental role and replicate index (`0` for moat/background wells) |

---

## 4. Automated Wet-Lab Gate CLI (`scripts/analyze_wetlab_readouts.py`)

Experimental plate CSV readouts can be evaluated deterministically on CPU (zero PyTorch) using the hardened pre-specified statistical gate engine (`src/neural_mri/wave6_bio_validation/gate_engine.py`):

```bash
.venv/bin/python scripts/analyze_wetlab_readouts.py --protocol 1  --input p1_readouts.csv  --output p1_verdict.json
.venv/bin/python scripts/analyze_wetlab_readouts.py --protocol 2a --input p2a_readouts.csv --output p2a_verdict.json
.venv/bin/python scripts/analyze_wetlab_readouts.py --protocol 2b --input p2b_readouts.csv --output p2b_verdict.json
```

**Hardened Gate Safeguards (Zero-Viability, Missing-Control & Sign-Concordance Enforcement):**
- **Protocol 1:** Uses explicit `None` parsing (never falsy `or` coercion; `viability_pct = 0.0` triggers `FALSIFIED_SHIELD_REJECTED`), requires present `GS-9973` comparator (`>= 2` replicates), non-null AT2 `gpnmb_mfi`, `viability_pct`, `sftpc_log2fc`, and `lamp3_log2fc`, and combination-arm `tumor_cytolysis_pct` (`>= 80%` relative to sensitizer monotherapy). Omitted controls or missing combination arms return `INCOMPLETE_ASSAY_INPUTS` with explicit `incomplete_reasons` rather than passing.
- **Protocol 2A:** Requires `>= 1` passing `positive_ctrl` gene (otherwise `QC_FAIL_POSITIVE_CONTROL`), `>= 1` `off_pathway_ctrl` gene within `+/- 10%` (otherwise `QC_FAIL_OFF_PATHWAY_SPECIFICITY`), complete `kd_efficiency_pct >= 70%` on both guides, and exact Dunnett many-to-one `p < 0.01`.
- **Protocol 2B:** Requires `>= 1` passing `positive_ctrl` gene, complete `kd_efficiency_pct >= 70%` on both guides, exact Dunnett `p < 0.01` (`>= 25%` shift), and **directional sign concordance** across both independent sgRNAs on at least one shared primary readout (opposite-sign guides classify as `PARTIAL_OR_SINGLE_GUIDE_DISCORDANT`).
