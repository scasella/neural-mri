# Pre-Registered Wet-Lab Experimental Falsification Protocols (`Wave 5 — Manifest #17`)

> **Status:** Bench-executable, pre-registered falsification protocols derived strictly from locked scRNA-calibrated `CellGemma-E4B` JSON summaries (`artifacts/cellgemma_mri/wetlab_nomination/wetlab_nomination_summary.json`, Manifest `#15`) and the 16-pathway Split Dark-Proteome Encyclopedia v2 (`artifacts/wave5_publication/dark_proteome_v2_summary.json`, Manifest `#17`). Zero synthetic overrides.

---

## Protocol 1: `GPNMB` CAR-T Pulmonary Safety Shield (`B-CPAP` / `TPC-1` vs. Primary Human `AT2` & Thyrocytes)

### 1.1 Mechanistic Hypothesis & Locked In-Silico Anchors
In scRNA-calibrated strictly de-texted `CellGemma-E4B` (`cell_name == ""`, protein-coding Spearman `rho = 1.000000`), monotherapy **`NVP-BHG712`** (`EPHA2` RTK inhibitor) selectively suppresses `GPNMB` conditional log-odds in primary human alveolar type II (`AT2`) pneumocytes (`AT2 d_lo = -2.97`, `d_logP(+) = -5.98`), whereas the Wave 2 semi-synthetic lead **`GS-9973`** (`SYK` inhibitor) is **falsified as an acute pulmonary hazard** (`AT2 d_lo = +9.94`, `d_logP(+) = +1.83`) because primary `AT2` and thyroid carcinoma lines lack `SYK` expression. Pairing `NVP-BHG712` with apoptotic sensitizers preserves tumor cytolysis while shielding `AT2` pneumocytes:

| Regimen (Locked scRNA-Calibrated De-Texted) | `B-CPAP` GPNMB $\Delta\ell$ | `TPC-1` GPNMB $\Delta\ell$ | Primary `AT2` GPNMB $\Delta\ell$ | `AT2` Shield Gain ($\Delta\mathrm{TWI}$) | Role in Protocol |
|---|---:|---:|---:|---:|---|
| **`NVP-BHG712` (monotherapy)** | `-16.70` | `-8.93` | **`-2.97`** | Reference shield | Mono shield arm |
| **`NVP-BHG712 + Navitoclax`** | `-12.77` | `-4.90` | **`+3.06`** | **`+17.02`** | Primary Combo H1a |
| **`NVP-BHG712 + A-1331852`** | `-21.03` | `-9.11` | **`-0.73`** | **`+10.16`** | Platelet-sparing H1b |
| **`NVP-BHG712 + Birinapant`** | `-13.32` | `-8.69` | **`+4.12`** | **`+15.96`** | Primary Combo H2 |
| **`GS-9973` (Falsified Control)** | `-2.70` | `-8.02` | **`+9.94`** | Hazard control | Negative safety control |

### 1.2 Cell Systems, Dosing & Experimental Layout (96-Well Format)
- **Target Tumor Models:** `B-CPAP` (`BRAF V600E` papillary thyroid carcinoma, `EPHA2`-high) and `TPC-1` (`RET/PTC1` thyroid carcinoma, `BCL2L1`-high), STR-verified, mycoplasma-negative.
- **Primary Healthy Counter-Screens:** Primary human alveolar type II (`AT2`) pneumocytes (passage `<= 3`, `SFTPC+`/`LAMP3+` verified) and primary human normal thyrocytes (`TG+`/`TPO+`).
- **Treatment Arms (`24 h` and `48 h`, `n = 4` biological replicates / condition, `0.1%` final `DMSO`):**
  1. `DMSO` vehicle (`0.1% v/v`)
  2. `NVP-BHG712` monotherapy (`0.5 uM` and `1.0 uM`)
  3. `Birinapant` monotherapy (`0.5 uM`) and `Navitoclax` monotherapy (`0.5 uM`, plus `A-1331852` `0.25 uM`)
  4. **Lead Combos:** `NVP-BHG712 (0.5 / 1.0 uM) + Birinapant (0.5 uM)` and `NVP-BHG712 (0.5 / 1.0 uM) + Navitoclax (0.5 uM)` (plus `+ A-1331852 0.25 uM`)
  5. **Falsified Pulmonary Hazard Control:** `GS-9973` (`1.0 uM` and `2.5 uM`)
- **Primary Readouts:**
  - Live-cell surface `GPNMB` mean fluorescence intensity (`MFI`, APC-conjugated anti-human `GPNMB` ectodomain antibody vs. isotype control) at `24 h` and `48 h` via flow cytometry (`>= 10,000` live singlet events/well).
  - Parallel cell viability (`CellTiter-Glo` + Annexin-V/7-AAD) and `AT2` lineage integrity (`SFTPC`, `LAMP3`, `AGER` RT-qPCR) to distinguish genuine `GPNMB` down-modulation from non-specific pneumocyte cytotoxicity.
  - Secondary functional check: `E:T = 2:1` co-culture with anti-`GPNMB` CAR-T cells (`24 h` LDH / luciferase cytolysis & `IFNG` ELISA).

### 1.3 Pre-Registered Quantitative Pass & Falsification Thresholds
- **PASS (Pulmonary Shield Confirmed):** In primary human `AT2` pneumocytes at `48 h`, `NVP-BHG712` (mono and combo arms) reduces surface `GPNMB` MFI by **`>= 30%`** vs. `DMSO` (`Holm-Sidak p < 0.01`, `n = 4`) while maintaining **`>= 85%`** `AT2` viability and `SFTPC`/`LAMP3` transcript retention (`|log2FC| < 0.5`), AND preserves tumor `B-CPAP`/`TPC-1` CAR-T cytolysis (`>= 80%` of sensitizer monotherapy), AND strictly outperforms `GS-9973` on `AT2` surface `GPNMB` (`MFI(NVP) < MFI(GS-9973)`, `p < 0.01`).
- **FALSIFIED (Protocol Rejection):** Reject the shield hypothesis if `NVP-BHG712` fails to lower `AT2` surface `GPNMB` (`< 15%` change or increase vs. `DMSO`), triggers `> 25%` `AT2` viability loss at `0.5-1.0 uM`, or if `GS-9973` reduces `AT2` surface `GPNMB` more than `NVP-BHG712`.

---

## Protocol 2: Dark-Proteome Mitochondrial (`OXPHOS`) & Lysosomal (`Lysosome_Autophagy`) CRISPRi Validation

### 2.1 Target Nominations & Built-In Positive / Negative Controls
Under the 16-pathway Split Dark-Proteome Encyclopedia v2 (`16/675` broad unanimous, `3.97x`, `p = 2.00e-04`; `9/218` strict `C*orf*` unanimous), we pre-register a two-arm dual-guide CRISPRi (`dCas9-KRAB`) functional validation panel:

- **Arm 2A — Mitochondrial `OXPHOS` Screen (Seahorse OCR & Galactose Fitness):**
  - **Primary Uncharacterized `C*orf*` Nominations:** `C19ORF53, C9ORF78, C19ORF33`.
  - **Blind-Recovered Positive Controls:** `TMEM14C` (`z = 2.413`) (inner-membrane heme transporter) and `TMEM223` (Complex IV assembly factor), plus canonical `NDUFS8` / `ATP5F1A` reference guides.
  - **Negative Controls:** Two independent non-targeting sgRNAs (`NT_Control_KD_1`, `NT_Control_KD_2`) + off-pathway dark control `TMEM140` (`Interferon_ISG`).
  - **Cell Line & Perturbation Conditions:** `A549` or `HEK293T` stably expressing `dCas9-KRAB` (`2` independent sgRNAs/gene, verified `>= 70%` RT-qPCR knockdown at Day 5, `n = 4` technical wells x `3` biological replicates).
  - **Assay Readouts:** (i) Seahorse XFe96 Mito Stress Test measuring basal OCR, ATP-linked OCR after **`Oligomycin A (1.0 uM)`**, maximal FCCP OCR, and non-mitochondrial OCR after **`Rotenone (0.5 uM) + Antimycin A (0.5 uM)`**; (ii) `72 h` glucose (`25 mM`) vs. galactose (`10 mM`) differential fitness ratio (strictly requiring intact OXPHOS); (iii) `TMRE (50 nM)` mitochondrial membrane potential flow cytometry.

- **Arm 2B — Endolysosomal (`Lysosome_Autophagy`) Flux Screen:**
  - **Targets:** v2 `Lysosome_Autophagy` dark leads (`TMEM106B, TMEM38B`; `TMEM106B` v1 `BMP_SMAD` -> v2 `BMP_SMAD/Lysosome_Autophagy/BMP_SMAD`), with canonical positive control `ATP6V1A` / `LAMP1` CRISPRi and negative control `NT_Control_KD`.
  - *(Optional Arm 2C — Splicing Screen if `Spliceosome_RNA_Processing` dark hits emerge: `C9ORF78` under `Pladienolide B 25 nM` intron-retention RT-qPCR.)*
  - **Perturbation Conditions & Readouts:** Basal vs. **`Bafilomycin A1 (50 nM, 6 h)`** and **`Torin-1 (250 nM, 16 h)`**; readouts: `LysoTracker Red DND-99 (50 nM)` acidification MFI, `Magic Red` Cathepsin-B activity, and `LC3-II / LC3-I` + `SQSTM1 (p62)` immunoblot flux ratio (`n = 3` biological replicates).

### 2.2 Pre-Registered Quantitative Pass & Falsification Thresholds
- **PASS (Arm 2A `OXPHOS`):** Knockdown of `C19ORF85` (or nominated `C*orf*`) with **both independent sgRNAs** produces **`>= 20%`** reduction in basal or ATP-linked OCR (`p < 0.01` vs. `NT_Control_KD`, Dunnett-adjusted) OR **`>= 25%`** selective fitness deficit in galactose vs. glucose media (`p < 0.01`), concordant in direction with blind-recovered positive controls `TMEM14C`/`TMEM223` while off-pathway control `TMEM140` remains within `+/- 10%` of `NT_Control_KD`.
- **PASS (Arm 2B `Lysosome_Autophagy`):** Dual-guide knockdown alters basal `LysoTracker` MFI or `Bafilomycin A1 / Torin-1` `LC3-II` flux ratio by **`>= 25%`** (`p < 0.01` vs. `NT_Control_KD`).
- **FALSIFIED:** If neither sgRNA against a nominated `C*orf*` produces `>= 15%` shift in OCR, galactose/glucose viability, or `TMRE` despite verified `>= 70%` mRNA knockdown (while `TMEM14C`/`TMEM223` positive controls succeed), that dark-gene nomination is classified as a **false positive** of CellGemma's 3-way co-expression manifold.
