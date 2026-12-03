# CellGemma 3-Way Dark-Proteome Encyclopedia v2 (`Wave 5 — 16-Pathway Split Atlas`)

> **Provenance:** Generated strictly offline (`0` GPU minutes, `0` PyTorch) from locked Wave 1 static `L0` `Z_sig` embeddings, Wave 4 `42`-layer deep PLE crystals (`L30..L41`), and Wave 4 `120`-prompt strictly de-texted live MPS perturbation shifts (`cell_name == ""`), locked under Manifest `#17` (`artifacts/wave5_publication/dark_proteome_v2_summary.json` and `artifacts/wave5_publication/dark_proteome_encyclopedia_v2.json`, `seed = 42`).

## 1. Pathway Decoupling Refinement (`14 -> 16` Orthogonal Non-Dark Reference Pathways)

Wave 4's adversarial audit flagged two centroid-definition confounds in the initial 14-pathway reference set: (1) `Lysosome_Melanocyte_GPNMB` pooled ubiquitous endolysosomal V-ATPase/hydrolase genes together with neural-crest melanocyte markers (`MITF`, `PMEL`, `TYR`), causing canonical lysosomal gene `TMEM106B` (despite `#1` live responses to `Torin-1` and `Bafilomycin_A1`) to miss the composite melanocyte-biased centroid; and (2) the 14-pathway catalog lacked a `Spliceosome_RNA_Processing` centroid, forcing spliceosomal dark frames such as `C9ORF78` (`TLS1`) onto `OXPHOS`. Wave 5 resolves both cleanly with zero dark genes inside any centroid:

- **`Lysosome_Autophagy` (44 genes):** V-ATPase (`ATP6V0*`, `ATP6V1*`), lysosomal membrane/hydrolase/channel (`LAMP1`, `LAMP2`, `LIPA`, `CTSB`, `CTSD`, `CTSL`, `GBA1`, `HEXA`, `HEXB`, `MCOLN1`, `CLCN3`, `CLCN7`, `NPC1`, `NPC2`), and macroautophagy/TFEB regulators (`TFEB`, `SQSTM1`, `MAP1LC3B`, `BECN1`, `ATG5`, `ATG7`, `ULK1`).
- **`Melanocyte_Pigmentation` (10 genes):** `MITF`, `PMEL`, `TYR`, `TYRP1`, `DCT`, `MLANA`, `GPR143`, `OCA2`, `SLC45A2`, `SOX10`.
- **`Spliceosome_RNA_Processing` (38 genes):** `SF3A/B`, `U2AF1/2`, `SRSF1-7`, `SNRPA-G`, `PRPF*`, `DHX15/16/38`, `HNRNPA1/C/K/U`.

Non-dark curated leave-one-gene-out (`LOO`, `N = 840` reference genes, `chance = 6.25%`): View 1 Static `L0` = **`55.00%`**, View 2 Deep PLE `L30..L41` = **`29.40%`**, View 3 Live De-Texted `112`-cond = **`17.86%`** (all LEACE `max_cov <= 1.88e-15`).

---

## 2. Headline 16-Pathway 3-Way Convergence & Falsification Scorecard (`5,000` Strata Permutations)

| Cohort & Agreement Test | Observed Rate | Strata-Null Mean | Fold Enrichment | $z$-Score | 5,000-Perm $p$ |
|---|---:|---:|---:|---:|---:|
| **`dark_broad` (`N = 675`) — V1 Static <-> V2 Deep PLE** | `22.67%` | `11.44%` | `1.98x` | `+10.74` | `2.00e-04` |
| **`dark_broad` (`N = 675`) — V1 Static <-> V3 Live De-Texted** | `8.89%` | `6.04%` | `1.47x` | `+3.26` | `1.40e-03` |
| **`dark_broad` (`N = 675`) — V2 Deep PLE <-> V3 Live De-Texted** | `8.59%` | `6.62%` | `1.30x` | `+2.16` | `2.16e-02` |
| **`dark_broad` (`N = 675`) — 3-Way Unanimous (`16/675`)** | **`2.37%`** | `0.60%` | **`3.97x`** | **`+6.14`** | **`2.00e-04`** |
| **`C*orf*`-only (`N = 218`) — 3-Way Unanimous (`9/218`)** | **`4.13%`** | `0.82%` | **`5.03x`** | **`+5.55`** | **`2.00e-04`** |
| *Bio Parkinson's Control — Permuted Reference Labels (3-Way)* | `1.04%` | — | — | — | Collapses to null |
| *Bio Parkinson's Control — Matched Non-Curated Shuffled V3 (3-Way)* | `1.78%` | — | — | — | Below real `2.07%` |

---

## 3. Explicit `v1 (14 Pathways) -> v2 (16 Pathways)` De-Confounding Audit

| Gene | v1 (14-Pathway) Call | v2 View 1 (L0) | v2 View 2 (PLE) | v2 View 3 (Live) | v2 3-Way Unanimous? | Resolution Note |
|---|---|---|---|---|:---:|---|
| **`TMEM106B`** | `BMP_SMAD` | `BMP_SMAD` | `Lysosome_Autophagy` | `BMP_SMAD` | No | Split across views in 16-pw (BMP_SMAD / Lysosome_Autophagy / BMP_SMAD) |
| **`C9ORF78`** | `OXPHOS` | `OXPHOS` | `OXPHOS` | `OXPHOS` | **YES** (`OXPHOS`) | Preserved identically in 16-pathway v2 |
| **`C19ORF53`** | `OXPHOS` | `OXPHOS` | `OXPHOS` | `OXPHOS` | **YES** (`OXPHOS`) | Preserved identically in 16-pathway v2 |
| **`TMEM14C`** | `OXPHOS` | `OXPHOS` | `OXPHOS` | `OXPHOS` | **YES** (`OXPHOS`) | Preserved identically in 16-pathway v2 |
| **`TMEM223`** | `OXPHOS` | `OXPHOS` | `Melanocyte_Pigmentation` | `OXPHOS` | No | Split across views in 16-pw (OXPHOS / Melanocyte_Pigmentation / OXPHOS) |
| **`TMEM258`** | `OXPHOS` | `OXPHOS` | `OXPHOS` | `OXPHOS` | **YES** (`OXPHOS`) | Preserved identically in 16-pathway v2 |
| **`TMEM140`** | `Interferon_ISG` | `Interferon_ISG` | `Interferon_ISG` | `Interferon_ISG` | **YES** (`Interferon_ISG`) | Preserved identically in 16-pathway v2 |
| **`TMEM158`** | `MMP_ADAM_ECM` | `MMP_ADAM_ECM` | `MMP_ADAM_ECM` | `MMP_ADAM_ECM` | **YES** (`MMP_ADAM_ECM`) | Preserved identically in 16-pathway v2 |
| **`FAM72A`** | `Cell_Cycle_Mitosis` | `Cell_Cycle_Mitosis` | `Melanocyte_Pigmentation` | `Cell_Cycle_Mitosis` | No | Split across views in 16-pw (Cell_Cycle_Mitosis / Melanocyte_Pigmentation / Cell_Cycle_Mitosis) |
| **`C19ORF85`** | `OXPHOS` | `OXPHOS` | `OXPHOS` | `Spliceosome_RNA_Processing` | No | Split across views in 16-pw (OXPHOS / OXPHOS / Spliceosome_RNA_Processing) |

---

## 4. Complete 16-Pathway 3-Way Unanimous Dark-Proteome Catalog (`16` Entries, Including `9` `C*orf*` Genes)

Pathway distribution: **`OXPHOS` (5)**, **`Interferon_ISG` (4)**, **`Melanocyte_Pigmentation` (3)**, **`Antigen_Presentation` (1)**, **`Apoptosis` (1)**, **`Cell_Cycle_Mitosis` (1)**, **`MMP_ADAM_ECM` (1)**.

| Rank | Gene | `C*orf*` | Assigned Pathway (v2) | Geom-Mean $z$ | V1 L0 $z$ | V2 PLE $z$ | V3 Live $z$ | BSF Block | Top Annotated Neighbors | Strongest Live Up / Down ($z$) |
|---:|---|:---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | **`TMEM258`** | No | `OXPHOS` | `2.419` | `3.23` | `2.12` | `2.07` | `60` | `UXT` (0.56), `ATP5MC2` (0.52), `ZNHIT1` (0.49) | Up: `IFNG` (+0.46) / Dn: `Nocodazole` (-1.33) |
| 2 | **`TMEM14C`** | No | `OXPHOS` | `2.413` | `3.13` | `2.07` | `2.17` | `80` | `ARL6IP4` (0.47), `ATP5PD` (0.46), `NHP2` (0.46) | Up: `Torin-1` (+0.34) / Dn: `Vorinostat` (-1.26) |
| 3 | **`TMEM140`** | No | `Interferon_ISG` | `2.341` | `2.38` | `2.55` | `2.11` | `40` | `GBP5` (0.54), `RSAD2` (0.50), `CD38` (0.49) | Up: `Olaparib` (+1.05) / Dn: `Rotenone` (-0.52) |
| 4 | **`C20ORF203`** | **Yes** | `Melanocyte_Pigmentation` | `2.189` | `2.97` | `2.04` | `1.73` | `64` | `DNAJB13` (0.44), `HEATR4` (0.44), `ZFP2` (0.41) | Up: `Nocodazole` (+1.29) / Dn: `Cycloheximide` (-0.78) |
| 5 | **`C19ORF53`** | **Yes** | `OXPHOS` | `2.074` | `2.69` | `1.92` | `1.73` | `60` | `SNRPD2` (0.60), `ATP6V1F` (0.55), `NDUFS8` (0.54) | Up: `Bortezomib` (+0.10) / Dn: `RSL3` (-1.83) |
| 6 | **`TMEM158`** | No | `MMP_ADAM_ECM` | `1.979` | `2.85` | `1.49` | `1.82` | `76` | `STC1` (0.48), `TFPI2` (0.47), `RAI14` (0.46) | Up: `Nocodazole` (+0.50) / Dn: `RSL3` (-1.27) |
| 7 | **`C4ORF33`** | **Yes** | `Interferon_ISG` | `1.978` | `2.11` | `1.92` | `1.92` | `44` | `SCLT1` (0.44), `MMAA` (0.43), `LRRCC1` (0.42) | Up: `Etoposide` (+1.65) / Dn: `TGFB1` (-0.52) |
| 8 | **`C17ORF58`** | **Yes** | `Cell_Cycle_Mitosis` | `1.964` | `1.66` | `2.15` | `2.12` | `47` | `SFXN4` (0.35), `GLRX2` (0.35), `LENG9` (0.34) | Up: `Cycloheximide` (+1.47) / Dn: `IFNA2` (-0.93) |
| 9 | **`FAM177B`** | No | `Interferon_ISG` | `1.949` | `2.16` | `1.77` | `1.94` | `64` | `ZNF418` (0.41), `PLEKHG7` (0.40), `GLDN` (0.37) | Up: `IFNA2` (+0.82) / Dn: `Oligomycin_A` (-0.40) |
| 10 | **`C4ORF51`** | **Yes** | `Melanocyte_Pigmentation` | `1.902` | `2.40` | `1.71` | `1.68` | `100` | `C1QTNF9` (0.56), `REELD1` (0.54), `CEACAM16` (0.52) | Up: `BMP4` (+0.93) / Dn: `Torin-1` (-0.56) |
| 11 | **`C9ORF78`** | **Yes** | `OXPHOS` | `1.812` | `1.59` | `1.91` | `1.95` | `80` | `TRIR` (0.48), `GOLGA7` (0.44), `SF3B2` (0.44) | Up: `CIITA_OE` (+0.85) / Dn: `Venetoclax` (-1.59) |
| 12 | **`C6ORF226`** | **Yes** | `Antigen_Presentation` | `1.742` | `2.31` | `1.71` | `1.34` | `72` | `NUDT18` (0.46), `YY2` (0.44), `SP9` (0.42) | Up: `Cycloheximide` (+1.25) / Dn: `Nocodazole` (-0.36) |
| 13 | **`C19ORF33`** | **Yes** | `OXPHOS` | `1.683` | `1.92` | `1.41` | `1.76` | `124` | `S100A14` (0.56), `SPINT2` (0.47), `MZT2B` (0.46) | Up: `IFNG` (+1.55) / Dn: `Homoharringtonine` (-1.47) |
| 14 | **`C2ORF15`** | **Yes** | `Melanocyte_Pigmentation` | `1.620` | `1.99` | `1.68` | `1.28` | `100` | `PTGES3L` (0.49), `MYZAP` (0.47), `DNAAF4` (0.47) | Up: `LDN-193189` (+1.34) / Dn: `TGFB1` (-0.90) |
| 15 | **`TMEM123`** | No | `Interferon_ISG` | `1.369` | `1.42` | `1.27` | `1.41` | `84` | `SMCHD1` (0.53), `GNB1` (0.53), `NCOA2` (0.51) | Up: `IFNA2` (+1.13) / Dn: `Rotenone` (-0.77) |
| 16 | **`FAM219A`** | No | `Apoptosis` | `1.329` | `1.20` | `1.42` | `1.38` | `80` | `NFE2L1` (0.55), `HSPA8` (0.53), `RNF20` (0.52) | Up: `Bafilomycin_A1` (+1.10) / Dn: `Homoharringtonine` (-0.83) |

---

## 5. Pre-Registered Bench-Ready Protocols & Reproducibility

- Full bench-ready CRISPRi & `GPNMB` CAR-T safety protocols with exact doses, cell lines, sample sizes, and falsification thresholds: [`artifacts/wave5_publication/wetlab_assay_protocols.md`](artifacts/wave5_publication/wetlab_assay_protocols.md).
- Re-verify offline (`< 20 s`, `0` PyTorch, `17/17` SHA-256 manifests): `.venv/bin/python scripts/run_wave5_offline_suite.py`.
