# Wave 6A (`v5.1`) Orthogonal Human Genetic, Transcriptomic & Subcellular Validation of `CellGemma-E4B` + Turnkey Wet-Lab Kit

> **Provenance:** Strictly model-independent validation of Wave 5's frozen 16-pathway `CellGemma-E4B` hypotheses against HGNC, Broad DepMap Public 24Q4 (`CRISPRGeneEffect.csv` Chronos & `OmicsExpressionProteinCodingGenesTPMLogp1.csv`), Human Protein Atlas Subcellular IF & primary `155`-cell-type atlas, STRING v12 experimental physical PPIs (`experiments > 0`), and Ensembl GRCh38 canonical genomic DNA. Zero GPU minutes, zero PyTorch/transformers, locked under Manifest `#18` (`artifacts/wave6_bio_validation/archive_wave6_bio_validation.sha256`).

![Wave 6A Orthogonal Human CRISPR, Primary-Cell & Physical Validation + Turnkey Wet-Lab Kit](artifacts/wave6_bio_validation/figures/fig11_orthogonal_crispr_and_bench_kit.svg)

---

## 1. Conditional-Null Gate #4: Cis-Chromosomal Synteny & Screen-Batch Co-Essentiality Trap

Because three prominent mitochondrial/splicing dark leads (`C19ORF53`, `C19ORF85`, `C19ORF33`) sit on gene-dense **Chromosome 19** (`19p13` / `19q13`), naive raw Pearson co-essentiality conflates genuine pathway co-membership with both screen-batch covariance and chromosomal-arm proximity bias. Across all `17,784` measured DepMap 24Q4 Chronos genes (`1,306` on `chr19`), Wainberg-2021 GLS cell-line covariance whitening suppresses trans-chromosomal screen-batch noise by **`804x`** on `chr19` (`1.93%` -> `0.0024%` pairs with `|r| > 0.15`; **`537x`** genome-wide), **exposing a massive `27.71x` (`55.39x` same-arm `19p`/`19q` for `r > 0.15`; `17.24x` genome-wide) cis-chromosomal synteny bias** that artificially inflates 16-pathway LOO Top-1 accuracy by **`+6.37 pp`** (`46.24%` cis-included vs. `39.87%` strict trans-chromosomal). Consequently, **GLS whitening alone is insufficient**; Wave 6A enforces **both** GLS whitening and strict trans-chromosomal separation (`chr_ref != chr_query`) in every downstream score:

| Scoring Regime & Scope | Cis-Chr Mean $r$ | Cis-Arm Mean $r$ | Trans-Chr Mean $r$ | Trans `|r|>0.15` Rate | Cis/Trans Inflation (`|r|>0.15`) | Same-Arm Inflation (`r>0.15`) |
|---|---:|---:|---:|---:|---:|---:|
| **Raw Pearson Chronos — Genome-Wide** | `+0.00175` | `+0.00206` | `+0.00138` | `1.988%` | `1.61x` | `2.22x` |
| **GLS-Whitened Chronos — Genome-Wide** | `+0.00113` | `+0.00169` | `+0.00037` | **`0.0037%`** | **`17.24x`** | **`30.86x`** |
| **Raw Pearson Chronos — `chr19` Only** | `+0.00122` | `+0.00172` | `+0.00108` | `1.930%` | `1.61x` | `2.43x` |
| **GLS-Whitened Chronos — `chr19` Only** | `+0.00096` | `+0.00173` | `+0.00029` | **`0.0024%`** | **`27.71x`** | **`55.39x`** |

Pairing GLS whitening with strict trans-chromosomal masking (`0/20` cis-`chr19` neighbors permitted for `C19ORF53`, `C19ORF85`, or `C19ORF33`) lifts selective signaling/mitotic pathways substantially over raw trans (`Antigen_Presentation +17.9 pp`, `Cell_Cycle_Mitosis +16.9 pp`, `Apoptosis +15.2 pp`, `Lysosome_Autophagy +9.3 pp`) while eliminating the `+6.37 pp` cis-arm proximity artifact.

---

## 2. Global Chemical-FM (`CellGemma-E4B`) <-> Genetic-CRISPR (`DepMap Chronos`) Bridge (`840` Reference Genes, `16` Pathways)

| External Human Experimental Modality (Strict Trans-Chromosomal) | Overall Top-1 (`chance 6.25%`) | Overall Top-3 (`chance 18.75%`) | Cell-Autonomous Essential (9 pw) Top-1 / Top-3 | Extrinsic & Lineage (7 pw) Top-1 / Top-3 |
|---|---:|---:|---:|---:|
| **DepMap 24Q4 Genetic CRISPR Chronos (GLS)** | **`39.87%`** | **`54.14%`** | **`52.48%` / `66.93%`** | `17.14%` / `31.07%` |
| **DepMap 24Q4 Basal Co-Expression (GLS)** | `64.19%` | `79.40%` | `67.45%` / `81.45%` | **`57.89%` / `75.44%`** |
| **HPA Primary Human Single-Cell Atlas (`155` cell types)** | `51.74%` | `72.27%` | `55.29%` / `73.72%` | **`44.91%` / `69.47%`** |
| **Combined Pan-Human Transcriptomic (DepMap + HPA)** | **`57.45%`** | **`76.08%`** | `61.79%` / `78.06%` | **`49.12%` / `72.28%`** |

- **Trans-Chromosomal Chemical-to-Genetic Mantel Correlation (`5,000` node permutations, `775` measured reference genes, `284,891` trans pairs):** `CellGemma-E4B` live de-texted chemical perturbation geometry (View 3) correlates significantly with human genetic CRISPR Chronos GLS co-essentiality (**`r = 0.0040`, `z = +2.11`, `p = 1.74e-02`**), and static L0 $Z_{\mathrm{sig}}$ (View 1) reaches **`r = 0.0494`, `z = +22.27`, `p = 2.00e-04`**.
- **Physical PPI & Subcellular Confirmation Anchor:** Among reference genes with trans-chromosomal STRING v12 experimental physical PPIs (`experiments > 0`, `N = 796`), Top-1 recovery reaches **`78.89%`** (Top-3 **`89.95%`**).

---

## 3. Prospective External Audit of All `16` Locked Dark-Proteome v2 Leads + `4` Boundary Spotlights (`20` Genes)

**Tier Distribution across `20` Frozen Hypotheses (`16` Unanimous v2 + `4` Boundary Spotlights):** `TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED` = **`3`**, `TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION` = **`6`**, `TIER_3_DIVERGENT_MODALITY_RESOLVED` = **`5`**, `TIER_4_ORTHOGONAL_CLEAN_NULL` = **`6`**.

| Gene | Chr | Frozen v2 Hypothesis | Cohort | Chronos Mean | Trans-Chronos $z$ (Top-1) | DepMap Expr $z$ | HPA scRNA $z$ (Top Cell Type) | HPA IF / STRING Physical | Orthogonal Tier Verdict |
|---|---|---|---|---:|---|---:|---|---|---|
| **`TMEM258`** | `11q` | `OXPHOS` | Unanimous v2 | `-0.85` | `+3.23` (`OXPHOS` `+3.23`) | `+3.51` | `+7.10` (epididymal principal cells) | IF:Cytosol; PPI>=400:0/18 | **`TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED`** |
| **`TMEM14C`** | `6p` | `OXPHOS` | Unanimous v2 | `+0.09` | `-0.85` (`Melanocyte_Pigmentation` `+1.14`) | `+1.88` | `+1.42` (erythrocyte progenitors) | IF:None; PPI>=400:0/0 | **`TIER_4_ORTHOGONAL_CLEAN_NULL`** |
| **`TMEM140`** | `7q` | `Interferon_ISG` | Unanimous v2 | `+0.03` | `+0.29` (`Cell_Cycle_Mitosis` `+1.62`) | `+4.07` | `+5.29` (platelets) | IF:None; PPI>=400:0/0 | **`TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION`** |
| **`C20ORF203`** | `20q` | `Melanocyte_Pigmentation` | Unanimous v2 | `n/a` | Unmeasured | `+0.25` | `+3.15` (retinal horizontal cells) | IF:None; PPI>=400:0/1 | **`TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION`** |
| **`C19ORF53`** | `19p` | `OXPHOS` | Unanimous v2 | `-0.61` | `-1.71` (`Apoptosis` `+1.73`) | `+3.64` | `+7.68` (esophageal suprabasal cells) | IF:Nucleoli;Nucleoplasm; PPI>=400:0/0 | **`TIER_3_DIVERGENT_MODALITY_RESOLVED`** |
| **`TMEM158`** | `3p` | `MMP_ADAM_ECM` | Unanimous v2 | `+0.08` | `-1.59` (`Apoptosis` `+0.88`) | `+2.57` | `+7.32` (platelets) | IF:None; PPI>=400:0/0 | **`TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION`** |
| **`C4ORF33`** | `4q` | `Interferon_ISG` | Unanimous v2 | `+0.03` | `-0.50` (`BMP_SMAD` `+1.50`) | `+2.02` | `+0.71` (megakaryocytes) | IF:Golgi apparatus; PPI>=400:0/1 | **`TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION`** |
| **`C17ORF58`** | `17q` | `Cell_Cycle_Mitosis` | Unanimous v2 | `-0.38` | `+0.44` (`Antigen_Presentation` `+2.40`) | `-0.18` | `-1.70` (decidual stromal cells) | IF:Cytosol;Plasma membrane; PPI>=400:0/0 | **`TIER_4_ORTHOGONAL_CLEAN_NULL`** |
| **`FAM177B`** | `1q` | `Interferon_ISG` | Unanimous v2 | `-0.08` | `-0.43` (`OXPHOS` `+3.20`) | `-0.38` | `+4.09` (foveolar cells) | IF:Mid piece; PPI>=400:0/0 | **`TIER_3_DIVERGENT_MODALITY_RESOLVED`** |
| **`C4ORF51`** | `4q` | `Melanocyte_Pigmentation` | Unanimous v2 | `-0.04` | `-1.68` (`Antigen_Presentation` `+2.85`) | `-0.76` | `+1.53` (early spermatids) | IF:None; PPI>=400:0/0 | **`TIER_3_DIVERGENT_MODALITY_RESOLVED`** |
| **`C9ORF78`** | `9q` | `OXPHOS` | Unanimous v2 | `-0.34` | `-1.19` (`MAPK_RTK` `+1.24`) | `-0.93` | `+6.65` (erythrocytes) | IF:Nucleoplasm; PPI>=400:0/14 (div:Spliceosome_RNA_Processing) | **`TIER_3_DIVERGENT_MODALITY_RESOLVED`** |
| **`C6ORF226`** | `6p` | `Antigen_Presentation` | Unanimous v2 | `-0.09` | `+0.38` (`Apoptosis` `+3.21`) | `+0.42` | `+0.09` (epididymal principal cells) | IF:Nuclear speckles; PPI>=400:0/2 | **`TIER_3_DIVERGENT_MODALITY_RESOLVED`** |
| **`C19ORF33`** | `19q` | `OXPHOS` | Unanimous v2 | `+0.08` | `+0.59` (`Ferroptosis_Redox` `+1.65`) | `-1.13` | `+6.58` (colonocytes) | IF:Nucleoplasm; PPI>=400:0/0 | **`TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION`** |
| **`C2ORF15`** | `2q` | `Melanocyte_Pigmentation` | Unanimous v2 | `+0.09` | `-0.54` (`Ferroptosis_Redox` `+1.64`) | `-0.62` | `-1.88` (paneth cells) | IF:None; PPI>=400:0/0 | **`TIER_4_ORTHOGONAL_CLEAN_NULL`** |
| **`TMEM123`** | `11q` | `Interferon_ISG` | Unanimous v2 | `+0.09` | `-0.79` (`Chaperone_UPR` `+2.48`) | `-0.99` | `+1.46` (kupffer cells) | IF:Golgi apparatus; PPI>=400:0/1 | **`TIER_4_ORTHOGONAL_CLEAN_NULL`** |
| **`FAM219A`** | `9p` | `Apoptosis` | Unanimous v2 | `-0.07` | `-1.87` (`DNA_Repair` `+0.80`) | `+1.03` | `-0.42` (myonuclei) | IF:Golgi apparatus; PPI>=400:0/6 | **`TIER_4_ORTHOGONAL_CLEAN_NULL`** |
| **`TMEM106B`** | `7p` | `Lysosome_Autophagy` | Boundary v1->v2 | `+0.05` | `+0.28` (`BMP_SMAD` `+1.34`) | `+0.92` | `+3.14` (syncytiotrophoblasts) | IF:Endosomes;Lysosomes; PPI>=400:0/3 | **`TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED`** |
| **`TMEM223`** | `11q` | `OXPHOS` | Boundary v1->v2 | `-0.11` | `-1.36` (`Antigen_Presentation` `+1.84`) | `+6.92` | `+7.07` (breast myoepithelial cells) | IF:Mitochondria;Nuclear m..; PPI>=400:0/1 | **`TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED`** |
| **`C19ORF85`** | `19q` | `OXPHOS` | Boundary v1->v2 | `n/a` | Unmeasured | n/a | `-7.62` (submucosal glandular cells) | IF:None; PPI>=400:0/0 | **`TIER_4_ORTHOGONAL_CLEAN_NULL`** |
| **`FAM72A`** | `1q` | `Cell_Cycle_Mitosis` | Boundary v1->v2 | `n/a` | Unmeasured | `+10.04` | `+9.56` (late primary spermatocytes) | IF:Vesicles; PPI>=400:0/0 | **`TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION`** |

**Cohort-Level Enrichment (`16` Unanimous v2 vs. `659` Non-Unanimous `dark_broad`):** Mean max-orthogonal trans-chromosomal $z$ = **`+3.487`** vs. `+2.787` (Mann-Whitney `p = 1.764e-01`, 5k-perm `p = 1.684e-01`); strict `C*orf*` (`9` vs. `209`): **`+3.088`** vs. `+2.413` (Mann-Whitney `p = 3.166e-01`).

---

## 4. Protocol 1 (`GPNMB` CAR-T Triage) Orthogonal Human Genetic Dependency Check (`DepMap 24Q4`)

Across `N = 11` human Thyroid carcinoma lines (including `B-CPAP`, `FTC-133`, and `IHH-4`) vs. `N = 126` Lung lines and `N = 1,178` Pan-Cancer models in `CRISPRGeneEffect.csv`:

| Protocol 1 Drug Target | Mechanism / Drug | Thyroid Mean (`q10`, `% < -0.5`) | `B-CPAP` / `FTC-133` / `IHH-4` | Lung Mean (`% < -0.5`) | Pan-Cancer Mean |
|---|---|---:|---|---:|---:|
| **`BCL2L1`** | Navitoclax / A-1331852 target (anti-apoptotic Bcl-xL) | **`-1.295`** (`-2.33`, `90.9%`) | `-1.51` / `-2.33` / `-0.19` | `-1.121` (`92.1%`) | `-1.060` |
| **`BRAF`** | B-CPAP/IHH-4 BRAF-V600E driver control | **`-0.490`** (`-1.24`, `45.5%`) | `-1.04` / `-0.02` / `-0.91` | `-0.001` (`0.0%`) | `-0.108` |
| **`BIRC2`** | Birinapant target (cIAP1) | **`-0.255`** (`-0.56`, `18.2%`) | `-0.26` / `-0.56` / `-0.07` | `-0.132` (`3.2%`) | `-0.171` |
| **`BIRC3`** | Birinapant target (cIAP2) | **`+0.036`** (`-0.03`, `0.0%`) | `+0.03` / `+0.06` / `+0.04` | `+0.039` (`0.0%`) | `+0.023` |
| **`EPHA2`** | NVP-BHG712 target (RTK pulmonary shield) | **`-0.052`** (`-0.16`, `0.0%`) | `-0.13` / `+0.04` / `-0.27` | `-0.068` (`0.0%`) | `-0.018` |
| **`GPNMB`** | CAR-T surface target antigen | **`+0.005`** (`-0.07`, `0.0%`) | `+0.02` / `+0.00` / `+0.05` | `-0.011` (`0.0%`) | `-0.005` |
| **`SYK`** | Falsified GS-9973 target (expected non-essential Chronos ~ 0) | **`+0.005`** (`-0.02`, `0.0%`) | `+0.00` / `-0.02` / `+0.04` | `+0.016` (`0.0%`) | `-0.016` |

- **Independent Genetic Corroboration:** Thyroid carcinoma exhibits deep genetic dependency on **`BCL2L1`** (mean Chronos **`-1.295`**, **`90.9%`** strongly essential `< -0.5`, vs. Lung `-1.121`, MWU `p = 1.47e-01`), whereas falsified `GS-9973` target **`SYK`** is completely non-essential in thyroid carcinoma (mean Chronos **`+0.005`**, **`0.0%`** `< -0.5`; `BCL2L1` vs. `SYK` MWU `p = 4.08e-05`).

---

## 5. Turnkey GRCh38 Wet-Lab Reagent & Automated Statistical Gate Kit (`artifacts/wave6_bio_validation/bench_execution_kit/`)

- **Dual-Guide `dCas9-KRAB` CRISPRi Oligos (`protocol2_crispri_sgrna_oligos.csv`):** `38` authentic Ensembl GRCh38 `pCRISPRia-v2` (`BstXI`/`BlpI`) cloning pairs across `18` targets + `2` published non-targeting controls (`0` `TTTT` motifs, `0` internal `BstXI`/`BlpI` sites, `100%` unique 12-bp PAM-proximal seeds, `>= 20 bp` intra-gene spacing).
- **Exon-Junction `RT-qPCR` Primers (`protocols_1_2_rt_qpcr_primers.csv`):** `34` GRCh38 spliced-cDNA primer pairs (`Tm 58.5-62.5 C`, `|dTm| <= 1.5 C`, amplicon `75-165 bp`, `32` exon-junction spanning, `2` intronless single-exon targets explicitly flagged `SINGLE_EXON_DNASE_REQUIRED`).
- **Evaporation-Guarded Randomized 96-Well Plate Maps (`seed = 42`):** `protocol1_gpnmb_flow_96well_map.csv` (`36` PBS moat + `60` randomized inner wells), `protocol2a_seahorse_xfe96_map.csv` (`4` corner temp-correction wells + `92` randomized dual-guide replicates), and `protocol2b_lysotracker_96well_map.csv` (`36` PBS moat + `60` randomized Basal/BafA1/Torin-1 wells).
- **Executable Pre-Registered Gate Engine (`scripts/analyze_wetlab_readouts.py`):** Verified `100%` (`7/7`) across `synthetic_pass`, `synthetic_null_falsified`, and `synthetic_gs9973_hazard_inversion` fixtures.

