# CellGemma 3-Way Dark-Proteome Encyclopedia (`Wave 4 — Campaign B`)

> **Provenance:** Generated strictly from locked Wave 4 Campaign B artifacts (`artifacts/wave4_discovery/dark_proteome_encyclopedia.json` and `artifacts/wave4_discovery/cellgemma_ple_dark_atlas_summary.json`, `seed = 42`, zero synthetic overrides, zero cell-name text in all 120 live MPS perturbation prompts).

## 1. Non-Circular Three-Modality Convergence Protocol

Across the `19,881` canonical HGNC protein-coding genes embedded in `google/cellgemma-e4b` (`commit 6212145e0131d3744171739ea5232afc6aaa7c76`), we isolate human **dark-proteome** genes — both **`dark_broad` (`N = 675`: `C*orf*`, `FAM*`, `TMEM*`, `KIAA*`)** and the strictest uncharacterized open-reading-frame subset **`C*orf*`-only (`N = 218`)** — and score each gene against **14 curated non-dark biological reference pathways (`790` reference genes)** independently across **three disjoint physical views** of the model:

1. **View 1 — Static L0 Gene Embedding (`Z_sig`, 128D):** LEACE-cleaned static gene geometry (`max_cov = 4.77e-16`), erasing baseline empirical expression TPMs, Tahoe mean perturbation delta, mitochondrial/ribosomal flags, norm, and HGNC symbol length. Non-dark reference LOO pathway accuracy: **`56.71%`** (`chance = 7.14%`).
2. **View 2 — Deep PLE Crystal (`L30..L41`, 256D):** LEACE-cleaned deep Per-Layer Embedding table averaged across the post-crystallization layers (`max_cov = 2.53e-16`), which emerge after the **`56.48x` L23->L24 KV-sharing crystallization jump** (`RSA 0.0037 -> 0.2068`) and re-align maximally with L0 at **`L35` (`r = 0.1638`)**. Non-dark reference LOO pathway accuracy: **`29.37%`**.
3. **View 3 — Live Strictly De-Texted Empirical Perturbation Matrix (`112` conditions):** Live forward-pass conditional log-odds shift matrix harvested across **`120` strictly de-texted prompts** (`cell_name == ""`, `cell_description == ""`, `4` scRNA-calibrated human contexts: `B-CPAP`, `TPC-1`, `Healthy_Lung_AT2`, `Healthy_Thyrocyte` x `28` pathway-spanning perturbations + `2` vehicles `DMSO`/`PBS`, LEACE `max_cov = 1.88e-15`). Non-dark reference LOO pathway accuracy: **`20.25%`**.

Each dark gene receives an independent top-1 pathway call in View 1, View 2, and View 3. Significance is evaluated against **`5,000` norm-strata-conditioned permutations** (Michaud et al. 2026, Sec. A.6.5) plus two **Biological Parkinson's Controls** (permuted reference-pathway labels and matched non-curated shuffled View 3).

---

## 2. Headline Convergence & Falsification Scorecard

| Cohort & Agreement Test | Observed Rate | Strata-Null Mean | Fold Enrichment | $z$-Score | 5,000-Perm $p$ |
|---|---:|---:|---:|---:|---:|
| **`dark_broad` (`N = 675`) — V1 Static <-> V2 Deep PLE** | `19.85%` | `10.39%` | `1.91x` | `+9.25` | `2.0e-04` |
| **`dark_broad` (`N = 675`) — V1 Static <-> V3 Live De-Texted** | `11.11%` | `7.20%` | `1.54x` | `+4.09` | `2.0e-04` |
| **`dark_broad` (`N = 675`) — V2 Deep PLE <-> V3 Live De-Texted** | `9.93%` | `7.76%` | `1.28x` | `+2.22` | `1.82e-02` |
| **`dark_broad` (`N = 675`) — 3-Way Unanimous (`22 / 675`)** | **`3.26%`** | `0.74%` | **`4.38x`** | **`+7.74`** | **`2.0e-04`** |
| **`C*orf*`-only (`N = 218`) — V1 Static <-> V2 Deep PLE** | `17.43%` | `9.99%` | `1.75x` | `+3.94` | `4.0e-04` |
| **`C*orf*`-only (`N = 218`) — V1 Static <-> V3 Live De-Texted** | `11.93%` | `9.07%` | `1.32x` | `+1.57` | `7.84e-02` |
| **`C*orf*`-only (`N = 218`) — V2 Deep PLE <-> V3 Live De-Texted** | `13.30%` | `10.27%` | `1.30x` | `+1.65` | `6.94e-02` |
| **`C*orf*`-only (`N = 218`) — 3-Way Unanimous (`9 / 218`)** | **`4.13%`** | `1.15%` | **`3.59x`** | **`+4.31`** | **`6.0e-04`** |
| *Bio Parkinson's Control — Permuted Reference Labels (3-Way)* | `1.04%` | — | — | — | Collapses to null |
| *Bio Parkinson's Control — Matched Non-Curated Shuffled V3 (3-Way)* | `1.48%` | — | — | — | Below real `2.22%` |

---

## 3. Complete 3-Way Unanimous Dark-Proteome Catalog (`22` High-Confidence Entries, Including `9` `C*orf*` Genes)

Pathway distribution across the 22 unanimous nominations: **`OXPHOS` (9)**, **`Interferon_ISG` (4)**, **`Cell_Cycle_Mitosis` (2)**, **`MMP_ADAM_ECM` (2)**, **`Antigen_Presentation` (1)**, **`Apoptosis` (1)**, **`BMP_SMAD` (1)**, **`Lysosome_Melanocyte_GPNMB` (1)**, **`Ribosome` (1)**.

| Rank | Gene | `C*orf*` | Assigned Pathway | Geom-Mean $z$ | V1 L0 $z$ | V2 PLE $z$ | V3 Live $z$ | BSF Block | Top Wave 1 Annotated Neighbors (L0 cos) | Strongest Live Up / Down Perturbations ($z$) |
|---:|---|:---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | **`TMEM258`** | No | `OXPHOS` | `2.311` | `2.98` | `2.20` | `1.88` | `60` | `UXT` (0.56), `ATP5MC2` (0.52), `ATP5MF` (0.49) | Up: `IFNG` (+0.46) / Dn: `Nocodazole` (-1.33) |
| 2 | **`TMEM14C`** | No | `OXPHOS` | `2.298` | `2.91` | `2.07` | `2.02` | `80` | `ARL6IP4` (0.47), `ATP5PD` (0.46), `MRPL51` (0.44) | Up: `Torin-1` (+0.34) / Dn: `Vorinostat` (-1.26) |
| 3 | **`C10ORF90`** | **Yes** | `MMP_ADAM_ECM` | `2.256` | `2.52` | `1.84` | `2.47` | `4` | `CLDN14` (0.48), `CNTNAP4` (0.48), `ADAMTS18` (0.44) | Up: `IFNA2` (+1.16) / Dn: `Torin-1` (-0.98) |
| 4 | **`TMEM38B`** | No | `Lysosome_Melanocyte_GPNMB` | `2.187` | `2.19` | `2.43` | `1.96` | `80` | `AP1AR` (0.45), `STX3` (0.44), `HEXB` (0.44), `ASAH1` (0.43) | Up: `Homoharringtonine` (+1.05) / Dn: `IFNA2` (-0.99) |
| 5 | **`C19ORF53`** | **Yes** | `OXPHOS` | `2.149` | `2.93` | `2.00` | `1.69` | `60` | `SNRPD2` (0.61), `ATP6V1F` (0.55), `NDUFS8` (0.54), `NDUFAB1` (0.53) | Up: `Bortezomib` (+0.10) / Dn: `RSL3` (-1.83) |
| 6 | **`TMEM140`** | No | `Interferon_ISG` | `2.081` | `2.20` | `2.33` | `1.75` | `40` | `GBP5` (0.54), `RSAD2` (0.50), `CD38` (0.49), `SAMD9L` (0.49) | Up: `Olaparib` (+1.05) / Dn: `Rotenone` (-0.52) |
| 7 | **`TMEM198`** | No | `Ribosome` | `2.015` | `1.98` | `1.96` | `2.11` | `72` | `VWA5B2` (0.42), `ISL1` (0.42), `TRAPPC14` (0.41) | Up: `Bortezomib` (+1.05) / Dn: `Ilomastat` (-0.12) |
| 8 | **`C19ORF85`** | **Yes** | `OXPHOS` | `2.006` | `1.55` | `2.32` | `2.25` | `112` | `CSNKA2IP` (0.34), `SLC25A47` (0.33), `PLEKHS1` (0.32) | Up: `Nocodazole` (+0.74) / Dn: `Oligomycin_A` (-1.24) |
| 9 | **`C17ORF58`** | **Yes** | `Cell_Cycle_Mitosis` | `2.002` | `1.70` | `2.15` | `2.20` | `47` | `SFXN4` (0.35), `GLRX2` (0.35), `LRRC75A` (0.34) | Up: `Cycloheximide` (+1.47) / Dn: `IFNA2` (-0.93) |
| 10 | **`TMEM158`** | No | `MMP_ADAM_ECM` | `1.968` | `2.76` | `1.39` | `1.99` | `76` | `STC1` (0.48), `TFPI2` (0.47), `TIMP1` (0.45) | Up: `Nocodazole` (+0.50) / Dn: `RSL3` (-1.27) |
| 11 | **`C9ORF78`** | **Yes** | `OXPHOS` | `1.945` | `1.79` | `2.06` | `2.00` | `80` | `TRIR` (0.48), `GOLGA7` (0.44), `ATP6V1G1` (0.43) | Up: `CIITA_OE` (+0.85) / Dn: `Venetoclax` (-1.59) |
| 12 | **`TMEM106B`** | No | `BMP_SMAD` | `1.934` | `1.96` | `1.63` | `2.27` | `16` | `CLCN3` (0.49), `PITRM1` (0.42), `EXOC1` (0.40) | Up: `Torin-1` (+0.56) / Dn: `Bafilomycin_A1` (-1.67) |
| 13 | **`FAM177B`** | No | `Interferon_ISG` | `1.890` | `2.35` | `1.62` | `1.78` | `64` | `ZNF418` (0.41), `PLEKHG7` (0.40), `TCEA3` (0.37) | Up: `IFNA2` (+0.82) / Dn: `Oligomycin_A` (-0.40) |
| 14 | **`C5ORF60`** | **Yes** | `OXPHOS` | `1.852` | `1.33` | `2.37` | `2.01` | `100` | `LRRC10B` (0.42), `TAAR1` (0.40), `PJVK` (0.38) | Up: `Bortezomib` (+0.94) / Dn: `Bafilomycin_A1` (-0.96) |
| 15 | **`TMEM205`** | No | `OXPHOS` | `1.792` | `2.61` | `1.94` | `1.14` | `60` | `WDR83OS` (0.55), `POLR2G` (0.45), `ROMO1` (0.45) | Up: `Vorinostat` (+1.10) / Dn: `CIITA_OE` (-1.74) |
| 16 | **`C4ORF33`** | **Yes** | `Interferon_ISG` | `1.761` | `1.88` | `1.81` | `1.60` | `44` | `SCLT1` (0.44), `MMAA` (0.43), `LRRCC1` (0.42) | Up: `Etoposide` (+1.65) / Dn: `TGFB1` (-0.52) |
| 17 | **`C19ORF33`** | **Yes** | `OXPHOS` | `1.759` | `1.81` | `1.67` | `1.80` | `124` | `S100A14` (0.56), `SPINT2` (0.47), `MZT2B` (0.46) | Up: `IFNG` (+1.55) / Dn: `Homoharringtonine` (-1.47) |
| 18 | **`C6ORF226`** | **Yes** | `Antigen_Presentation` | `1.720` | `2.16` | `1.64` | `1.44` | `72` | `NUDT18` (0.46), `YY2` (0.44), `SP9` (0.42) | Up: `Cycloheximide` (+1.25) / Dn: `Nocodazole` (-0.36) |
| 19 | **`FAM72A`** | No | `Cell_Cycle_Mitosis` | `1.709` | `2.04` | `1.70` | `1.43` | `72` | `IDO2` (0.49), `CDC20B` (0.48), `H2BC26` (0.44), `H1-6` (0.43) | Up: `Thapsigargin` (+0.93) / Dn: `LDN-193189` (-0.78) |
| 20 | **`TMEM223`** | No | `OXPHOS` | `1.519` | `1.71` | `1.60` | `1.29` | `32` | `ADAL` (0.43), `POLR2G` (0.43), `MRPL46` (0.40) | Up: `Trametinib` (+0.58) / Dn: `Vorinostat` (-0.86) |
| 21 | **`TMEM123`** | No | `Interferon_ISG` | `1.318` | `1.61` | `1.17` | `1.22` | `84` | `SMCHD1` (0.53), `GNB1` (0.53), `LY6E` (0.51) | Up: `IFNA2` (+1.13) / Dn: `Rotenone` (-0.77) |
| 22 | **`FAM219A`** | No | `Apoptosis` | `1.269` | `1.12` | `1.40` | `1.30` | `80` | `NFE2L1` (0.55), `HSPA8` (0.53), `YWHAG` (0.51) | Up: `Bafilomycin_A1` (+1.10) / Dn: `Homoharringtonine` (-0.83) |

---

## 4. Literature Positive-Control Sanity Checks & Concrete Wet-Lab Validation Predictions

Without ever receiving literature text or pathway labels for dark-named genes, CellGemma's 3-way consensus autonomously recovers multiple established human molecular functions alongside genuinely uncharacterized `C*orf*` nominations:

- **Established Positive Controls Rediscovered Blind:**
  - **`TMEM14C` -> `OXPHOS` (Rank #2):** Verified inner-mitochondrial membrane protoporphyrinogen IX transporter required for terminal heme biosynthesis and oxidative phosphorylation; clusters directly with `ATP5PD` and `MRPL51`.
  - **`TMEM140` -> `Interferon_ISG` (Rank #6):** Verified interferon-stimulated antiviral restriction factor; clusters directly with `GBP5`, `RSAD2` (viperin), `CD38`, and `SAMD9L`.
  - **`TMEM223` -> `OXPHOS` (Rank #20):** Verified inner-mitochondrial membrane cytochrome *c* oxidase (Complex IV) assembly factor; neighbors `MRPL46`.
  - **`FAM72A` -> `Cell_Cycle_Mitosis` (Rank #19):** Verified mitotic/UNG2 proliferation regulator; neighbors `CDC20B`, `H2BC26`, and `H1-6`.
  - **`TMEM38B` (`TRIC-B`) -> `Lysosome_Melanocyte_GPNMB` (Rank #4):** Endolysosomal/ER cation counter-ion channel clustering directly with lysosomal hydrolases `HEXB` and `ASAH1` plus trafficking factors `STX3`/`AP1AR`.
- **Top Uncharacterized `C*orf*` Wet-Lab Nominations:**
  - **`C19ORF53` (`OXPHOS`, Rank #5, BSF Block 60):** Co-localizes with Complex I subunits `NDUFS8`/`NDUFAB1` and `ATP6V1F`, strongly suppressed under ferroptotic redox stress (`RSL3` `-1.83 z`). *Assay:* Oligomycin A (1 uM) / Rotenone (500 nM) Seahorse OCR/ECAR + CRISPRi TMRE potential.
  - **`C19ORF85` (`OXPHOS`, Rank #8, BSF Block 112):** Top live downward responder is literally **`Oligomycin_A` (`-1.24 z`)** alongside mitochondrial carrier neighbor `SLC25A47`. *Assay:* CRISPRi Seahorse OCR + Complex V sensitivity screen.
  - **`C10ORF90` (`MMP_ADAM_ECM`, Rank #3, BSF Block 4):** Co-localizes with `ADAMTS18`/`CLDN14` and shifts under `IFNA2` (`+1.16 z`) vs `Torin-1` (`-0.98 z`). *Assay:* TGFB1 (10 ng/mL) vs Ilomastat (10 uM) ECM remodeling / collagen-FN1 shedding under CRISPRi.
  - **`C4ORF33` (`Interferon_ISG`, Rank #16, BSF Block 44):** Induced strongly by DNA-damage/cGAS-STING trigger `Etoposide` (`+1.65 z`). *Assay:* IFNG / IFNA2 (10 ng/mL, 24h) STAT1-pY701 & ISG15/OAS1 induction panel under CRISPRi.
  - **`C6ORF226` (`Antigen_Presentation`, Rank #18, BSF Block 72):** *Assay:* Vorinostat (2 uM) / IFNG HLA-A/B/C & HLA-DR surface flow cytometry under CRISPRi.

---

## 5. Reproducibility

```bash
# Re-verify Campaign B (0 GPU, 0 PyTorch, ~13 s) against Manifest #16
.venv/bin/python scripts/run_wave4_offline_suite.py
```

See also: [RESULTS_WAVE4_STRUCTURAL_DISCOVERY.md](RESULTS_WAVE4_STRUCTURAL_DISCOVERY.md) and `artifacts/wave4_discovery/dark_proteome_encyclopedia.json`.
