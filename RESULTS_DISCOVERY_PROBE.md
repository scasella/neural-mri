# Zero-GPU System-Atlas Discovery Probe (`system_atlas_discovery_probe`) — Empirical Report & Campaign Decision Gate

**Frozen Representations (Zero GPU / Zero PyTorch / Zero Network):** `Qwen/Qwen3-4B-Instruct-2507` (`L20`, `d = 2560`) × `ibm-granite/granite-3.1-2b-instruct` (`L22`, `d = 2048`) atop locked `system_atlas` (`v1` & `v1.1`) caches (`512` cases = `384` Non-CS Discovery [`304` Train / `80` Val] + `128` strictly unseen Engineering `OPTIMA` [`64` Software + `64` PowerGrid], plus `64` `Parkinson's A` placebo pairs)  
**Runtime & Footprint:** **`7.02 s`** wall clock (`< 30.0 s` budget) · **`1.218 GB`** peak RSS (`<= 2.5 GB` budget) · **`0`** PyTorch imports (`assert "torch" not in sys.modules` enforced at startup & exit) · Locked `seed = 42`  
**Archive Protection:** **`11 / 11`** SHA-256 manifests verified bit-for-bit intact (`989` locked files: `982` historical/v1 + `7` `system_atlas_v1_1` files snapshotted in [`artifacts/system_atlas_discovery_probe/archive_system_atlas_v1_1.sha256`](artifacts/system_atlas_discovery_probe/archive_system_atlas_v1_1.sha256))  
**Companion Reports:** [`RESULTS_PERIODIC_TABLE.md`](RESULTS_PERIODIC_TABLE.md) (`v1`) · [`RESULTS_PERIODIC_TABLE_V1_1.md`](RESULTS_PERIODIC_TABLE_V1_1.md) (`v1.1`) · [`ENCYCLOPEDIA_SYSTEM_MECHANICS.md`](ENCYCLOPEDIA_SYSTEM_MECHANICS.md)

![System-Atlas Discovery Probe: Quantum Numbers, Isotopes, and Backfire Transmutation](artifacts/system_atlas_discovery_probe/fig_discovery_probe.svg)

---

## 1. Executive Scorecard — Three Falsifiable Discovery Probes

All `v1.1` varnish-LEACE projectors, Symmetrized Remedy CCA axes, domain-origin normalizers, bilinear operators (`M_rem`, `M_post`), archetype centroids (`A1..A8`), orthogonal complement projectors ($\mathbf{P}_{\text{A1..A8}}^\perp$), and within-crisis velocity operators ($L = S_{\text{grad}} + J_{\text{curl}}$) were fit strictly on `tr_idx` (`304` Non-CS cases) with **zero archetype labels** exposed during basis/projector fitting and **zero OPTIMA / `Parkinson's A` exposure**.

| Probe & Sub-Hypothesis | Primary Metric | Measured Result | Null / Baseline & Exact $p$-Value | Candid Verdict |
|---|---|---|---|---|
| **A1.** Conjugate eigen-pairs of $M_{\text{rem}}$ (`12×20`) | Cross-species Frobenius $\cos$ & Top-6 Hungarian $\sum \|\mathbf{u}_Q\cdot\mathbf{u}_G\|\|\mathbf{v}_Q\cdot\mathbf{v}_G\|$ | **`0.9333`** · **`3.9549`** (all `6/6` diagonal `m1↔1..m6↔6`; mean $|\mathbf{u}|=0.812$, $|\mathbf{v}|=0.796$) | Null `0.8139 ± 0.1681` (`5,000` perms, **`p = 2.00e-04`**, `18.7σ`) | **STRONG HIT** |
| **A1.** Rotational counter-torque in $M_{\text{post}}$ (`12×12`) | $\|A_{\text{skew}}\|_F / \|M_{\text{post}}\|_F$ & `Q↔G` alignment of $S_{\text{sym}}$ / $A_{\text{skew}}$ | **`66.07%`** skew (`66.85%` Q / `67.22%` G) · $S_{\text{sym}} = \mathbf{0.3967}$ · $A_{\text{skew}} = \mathbf{0.3429}$ | Null SD `0.111 / 0.122`; $S_{\text{sym}}$ **`p = 2.00e-04`**, $A_{\text{skew}}$ **`p = 3.20e-03`** | **HIT (MODEST SNR)** |
| **A2.** `8×6` Quantum-Number Codebook & OPTIMA decoding | Unique 95%-CI ternary codes & unseen OPTIMA Nearest-Centroid (`6D` vs `12D`) | **`8 / 8`** unique codes · **`85.16%`** (`6D`) vs **`85.16%`** (`12D`, **`100.0%` retention**); Top-3 twin **`91.41%`** vs `89.06%` | Complement `6D` modes `7..12` = `27.34%` (chance `12.5%`) | **STRONG HIT** |
| **A3.** Mendeleev Residual Subspace $\mathbf{P}_{\text{A1..A8}}^\perp$ (`5D`) | Held-out `208` (`Val+OPT`) & `OPT 128` cross-species Procrustes $r$ / mean CC | Held-out `208`: **`r = 0.7540`** (`mean CC = 0.7431`, `direct = 0.7370`) · OPT `128`: **`r = 0.7393`** · `domain R² = 0.0088` | Null `0.1264` (`5,000` perms, **`p = 2.00e-04`**); strict `4D` `r = 0.7336` (`p = 2.00e-04`) | **STRONG HIT** |
| **B1.** Global `K = 8..16` unsupervised over-clustering | Cross-species `ARI(Q,G)` & normalized domain entropy $H(\text{dom}\mid c)/\log 8$ | Peaks at **`K = 9` (`ARI = 0.5014`, `NMI = 0.5728`)** > `K = 8` (`0.4644`); `K = 16` stays domain-mixed (`mean H = 0.909/0.901`, `min >= 0.760`) | Domain-collapse threshold `< 0.75` never violated across any cluster at any `K` | **HIT** |
| **B2.** Within-archetype mechanical isotopes (`A1..A8`) | Joint 3-gate pass (`ARI p < 0.01`, `dom H >= 0.75`, zero-shot `Non-CS→OPT`) | **`2` Verified (`A2`, `A8`)** · `3` Partial (`A4`, `A5`, `A7`) · `3` Rejected (`A1`, `A3`, `A6`) | **`A2`:** `ARI=0.556 (2e-4)`, **`OPT r=0.852 (2.8e-5)`** · **`A8`:** `ARI=0.509 (2e-4)`, **`OPT 13/16 (0.011)`** · **`A1`:** `ARI=0.064` (**CLEAN NULL**) | **MIXED / TARGETED HIT** |
| **C1.** Off-diagonal `backfire` Transmutation $T_{ij}$ (`56` pairs) | `Q↔G` off-diag $r$ & Zero-shot `Non-CS (384) → OPTIMA (128)` $r$ | `Q↔G`: hard **`0.4354`** (`p=1.8e-3`), soft **`0.4865`** (`p=6.0e-4`) · `NonCS→OPT`: Qwen **`0.3577`** (`p=9.2e-3`), Cons soft **`0.2812`** (`p=4.99e-2`), Granite `0.2023` (`p=0.083`) | `10,000`-perm Mantel null `0.000 ± 0.140–0.153`; `Parkinson's A` pol vs pln **`p = 0.234 / 0.309` (NEUTRAL)** | **MODERATE HIT (G WEAK ON OPT)** |
| **C1.** `Block-Ising` precision coupling vs. transmutation flux | Mantel $r$ across `28` symmetric pairs $(T_{ij}+T_{ji})$ vs $J_{ij}$ | Qwen `r = +0.005..+0.107` · Granite `r = +0.006..+0.171` | `10,000`-perm Mantel **`p = 0.188..0.497`** | **CLEAN NULL** |
| **C2.** Within-crisis trajectory curl $L = S_{\text{grad}} + J_{\text{curl}}$ | $\|J_{\text{curl}}\|_F/\|L\|_F$, `Q↔G` $J_{\text{curl}}$ cosine & `A1..A8` turning profile | $\|J\|/\|L\| =$ **`0.2788` (Q) / `0.2793` (G)** · **`J_curl` cos = `0.7464`** · Element turning `Q↔G` **`r = 0.9103`** (`p=1.69e-3`) | `J_curl` 5k-perm null SD `0.0779`, **`p = 2.00e-04`** (`9.6σ`); OPT velocity $R^2$ lift `+2.66–4.73 pp`; `{A3,A7}` vs `{A1,A5,A6}` turning **`p = 1.00` (Q) / `0.021` (G)** | **STRONG GLOBAL CURL / MIXED CYCLIC SPLIT** |

---

## 2. Probe A — Conjugate Crisis–Remedy Eigen-Pairs ("Quantum Numbers") & Mendeleev Residual Subspace

### 2.1 Full Spectral & Cross-Species Mode Audit (`M_rem` and `M_post`)

On `tr_idx` (`304` Non-CS cases), the restorative bilinear operator $M_{\text{rem}} \in \mathbb{R}^{12 \times 20}$ concentrates **`93.43%`** of squared Frobenius energy into its top `6` singular modes (`effective rank = 8.26` Consensus, `8.29` Qwen3, `8.36` Granite; full consensus spectrum `[0.0471, 0.0408, 0.0363, 0.0316, 0.0284, 0.0198, 0.0146, 0.0113, 0.0089, 0.0072, 0.0055, 0.0043]`). Independent SVDs of `M_rem` on `Qwen3-4B` and `Granite-3.1-2B` match **strictly diagonally (`m1↔1` through `m6↔6`)** under 1-to-1 Hungarian assignment without a single rank swap:

| Mode Pair (`Q ↔ G`) | Consensus $s_k$ | Cum. Energy | $|\langle \mathbf{u}_{k,Q}, \mathbf{u}_{k,G}\rangle|$ (Crisis) | $|\langle \mathbf{v}_{k,Q}, \mathbf{v}_{k,G}\rangle|$ (Remedy) | Product $|\mathbf{u}_Q\cdot\mathbf{u}_G||\mathbf{v}_Q\cdot\mathbf{v}_G|$ |
|---|---:|---:|---:|---:|---:|
| **`m1 ↔ m1`** | `0.0471` | `28.06%` | **`0.9229`** | **`0.9240`** | **`0.8528`** |
| `m2 ↔ m2` *(near-deg. w/ m3)* | `0.0408` | `49.05%` | `0.6860` | `0.6474` | `0.4441` |
| `m3 ↔ m3` *(near-deg. w/ m2)* | `0.0363` | `65.70%` | `0.6415` | `0.6081` | `0.3901` |
| **`m4 ↔ m4`** | `0.0316` | `78.33%` | **`0.8255`** | **`0.8490`** | **`0.7008`** |
| **`m5 ↔ m5`** | `0.0284` | `88.49%` | **`0.8592`** | **`0.8507`** | **`0.7309`** |
| **`m6 ↔ m6`** | `0.0198` | `93.43%` | **`0.9348`** | **`0.8944`** | **`0.8361`** |
| **Top-6 Total / Mean** | — | **`93.43%`** | **`0.8117`** | **`0.7956`** | **`3.9549`** *(null `0.8139 ± 0.1681`, **`p = 2.00e-04`**)* |

- **Symmetric vs. Rotational Counter-Torque in $M_{\text{post}} \in \mathbb{R}^{12 \times 12}$:** `M_post` has effective rank `7.63` (Consensus; `94.97%` top-6 energy; `s = [0.0051, 0.0044, 0.0038, 0.0035, 0.0031, 0.0021, ...]`) and is predominantly **rotational/skew-symmetric**: $\|A_{\text{skew}}\|_F / \|M_{\text{post}}\|_F = \mathbf{0.6685}$ (Qwen3), **`0.6722`** (Granite), **`0.6607`** (Consensus), with **`32.81%`** imaginary eigenvalue energy. Although `M_post` is `~5×` noisier than `M_rem` (`Q↔G` Frobenius cosine **`0.3725`**, $p = 2.00 \times 10^{-4}$ vs null SD `0.0889`; top-6 Hungarian sum `1.4827` vs null `0.8756 ± 0.1749`, $p = 1.80 \times 10^{-3}$), **both** radial symmetric pullback ($S_{\text{sym}}$: $\cos = \mathbf{0.3967}, p = 2.00 \times 10^{-4}$) and orthogonal rotational torque ($A_{\text{skew}}$: $\cos = \mathbf{0.3429}, p = 3.20 \times 10^{-3}$) replicate above chance across architectures.

### 2.2 The `8 × 6` Quantum-Number Codebook & Zero-Shot OPTIMA Decoding

Projecting `tr_idx` cases onto the top `6` consensus crisis eigen-axes $z_k(C) = \mathbf{u}_{r,k}^\top \hat{\mathbf{q}}_{\text{crisis}}(C)$ and computing `1,000`-resample bootstrap `95%` confidence intervals assigns **every one of the `8` dynamical elements a distinct `6`-trit address (`8 / 8` unique codes)**:

| Element (`tr_idx` Standardized Mean Loading) | Code | $u_1$ | $u_2$ | $u_3$ | $u_4$ | $u_5$ | $u_6$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `A1_Autocatalytic_Runaway` | `+00++-` | `+0.67` | `+0.01` | `-0.02` | **`+1.00`** | `+0.52` | `-0.69` |
| `A2_Congestion_Thrashing` | `++00-+` | `+0.73` | **`+0.92`** | `+0.02` | `+0.05` | **`-1.41`** | `+0.59` |
| `A3_Delayed_Oscillation` | `-0--00` | `-0.65` | `+0.05` | `-0.23` | **`-1.54`** | `+0.17` | `-0.19` |
| `A4_Proxy_Metric_Gaming` | `--+-+0` | `-0.34` | `-0.30` | **`+1.76`** | `-0.43` | `+0.30` | `+0.08` |
| `A5_Commons_Depletion` | `+0--++` | **`+1.09`** | `-0.00` | `-0.38` | `-0.51` | `+0.64` | `+0.53` |
| `A6_Buffer_Cliff_Collapse` | `-+-+++` | **`-1.60`** | `+0.27` | `-0.84` | `+0.21` | `+0.30` | `+0.38` |
| `A7_Circular_Deadlock` | `0--+-0` | `+0.07` | **`-1.81`** | `-0.48` | `+0.41` | `-0.77` | `+0.03` |
| `A8_Cascading_Spillover` | `0+0++-` | `+0.04` | **`+0.86`** | `+0.17` | **`+0.82`** | `+0.26` | `-0.72` |

- **Zero-Shot Unseen `OPTIMA` Decoding (`6D` Quantum Numbers vs. Full `12D` Quotient):**

| Coordinate Space (Centroids/Probes Fit Strictly on `tr_idx`) | Dim | Val NC Acc (`N=80`) | **OPTIMA NC Acc (`N=128`)** | Software / PowerGrid | OPTIMA Linear Probe | OPTIMA Twin Top-1 / Top-3 (`128→384`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Consensus 6D Quantum Numbers (u1..u6)`** | **`6`** | `76.25%` | **`85.16%`** (`100.0%` ret.) | `87.50%` / `82.81%` | **`85.16%`** | **`75.00%`** / **`91.41%`** |
| `Consensus 12D Full Quotient` | `12` | `78.75%` | `85.16%` | `89.06%` / `81.25%` | `85.16%` | `75.78%` / `89.06%` |
| `Consensus 6D Complement (u7..u12 ablation)` | `6` | `23.75%` | `27.34%` | `26.56%` / `28.12%` | `32.81%` | `24.22%` / `47.66%` |
| `Qwen3 6D Quantum Numbers` / `12D Full` | `6 / 12` | `68.75% / 71.25%` | **`83.59%`** / `82.81%` | `85.94% / 81.25%` (6D) | `81.25% / 84.38%` | `64.06% / 66.41%` (`86.7% / 85.9%` T3) |
| `Granite 6D Quantum Numbers` / `12D Full` | `6 / 12` | **`80.00%`** / `77.50%` | `77.34%` / `80.47%` | `76.56% / 78.12%` (6D) | `79.69% / 82.03%` | `65.62% / 71.09%` (`82.8% / 89.8%` T3) |

**Finding:** The `6` restorative singular axes of `M_rem` compress **100% of cross-domain element identity** on unseen Software & PowerGrid outages (`85.16%` vs `85.16%` Nearest-Centroid, and `+2.35 pp` higher Top-3 twin retrieval than full `12D`), while the remaining `6` axes (`u7..u12`) drop to `27.34%`.

### 2.3 Physical Interpretation of the 6 Conjugate Eigen-Pairs (Contrast Cards)

| Mode ($s_k$) | Crisis Axis Contrast (`+` Pole vs. `-` Pole, Non-CS & Unseen OPTIMA Twins) | Conjugate Stabilizing Remedy Action ($\mathbf{v}_k$) |
|---|---|---|
| **Mode 1** (`0.0471`) | **Over-Extraction / Saturation (`+A5/+A2/+A1`)** (*Shared Solvent Tank*, *Tumor Glucose Competition*, *Solar Inverter PLL*) vs. **Hidden Reserve / Buffer Cliff (`-A6/-A3`)** (*Activated-Carbon Canister*, *Dopaminergic Reserve Loss*, *Etcd MVCC Quota*) | `+`: **Usage quotas & escalating tariffs** (*assign weekly feed quotas & wet-solvent tariffs*). `-`: **Deep reserve metering & active replenishment** (*2-meter neutron soil probes + snow-fence recharge*). |
| **Mode 2** (`0.0408`) | **Dynamic Flow Overload / Spillover (`+A2/+A8`)** (*Mountain Highway Work Zone*, *Ethylene Cracker Row*, *Linux Epoll Thread Pool*) vs. **Static Mutual-Wait Deadlock (`-A7`)** (*Steam-Turbine/Boiler Loop*, *Thyroid–Hepatic Loop*, *Dual-Feeder ATS*, *Helm CRD Bootstrap*) | `-`: **Atomic cycle-breaking & staged external priming** (*atomic swap compression with ordered margin release*; *low-dose IV T3 to trigger nuclear hepatic transcription*). |
| **Mode 3** (`0.0363`) | **Proxy-Metric Gaming (`+A4 = +1.76`)** (*Audit Finding Quotas*, *Fishery Bycatch Rule*, *Pothole Closure Metric*, *Search CTR Ranker*, *EV Charger Uptime*) vs. **Physical Resource/Capacity Systems (`-A6/-A7/-A5`)** (*Fuel-Subsidy Account*, *CI Runner Fleet*) | `+`: **Replace single proxy with multi-outcome ground-truth audits** (*evaluate raptor recovery on fledged juveniles + tissue toxicants*; *audit clinical survival instead of 8-min dispatch*). |
| **Mode 4** (`0.0316`) | **Runaway / Contagion Amplification (`+A1/+A8`)** (*Sepsis Cytokine Storm*, *Boreal Crown-Fire*, *Elasticsearch Shard Recovery Storm*, *Transformer Core Saturation*) vs. **Phase-Lagged Oscillation (`-A3 = -1.54`)** (*Heat Exchanger Steam Control*, *Adaptive Traffic Corridor*, *District Heating Valve*, *Cassandra Compaction*) | `-`: **Widen forecast horizon & damp control gain** (*5-year horizon + 6% annual cap on admissions*; *narrow quarterly plea-guideline steps anchored to rolling intakes*). |
| **Mode 5** (`0.0284`) | **Macro Reserve / Pool / Runaway Stock (`+A5/+A1`)** (*Disaster Contingency Fund*, *Permafrost Ice-Wedge*, *Switchgear SF6*, *gRPC Checkout Retry*) vs. **Micro Queue / Slot Thrashing (`-A2 = -1.41, -A7`)** (*Savanna Waterhole Gridlock*, *Building Permit Desk*, *Freight Cross-Dock*, *CAN-Bus Sensor Network*) | `-`: **Strict WIP caps & staged admission control** (*cut active examination desks to 8 + clerk pre-screening*; *hold inbound trailers in outer yard until aisles 30% clear*). |
| **Mode 6** (`0.0198`) | **Internal Clearance / Quota Bottlenecks (`+A2/+A5/+A6`)** (*Renal Tubule OAT1 Transport*, *Linux Epoll Pool*, *Diesel Fuel Header*) vs. **External Breach / Contagion Cascades (`-A8/-A1`)** (*Floodplain Levee Breach*, *Margin Liquidation Desk*, *Li-Ion Thermal Stack*, *Coastal Dune Washover*, *Anycast DNS Failover*, *Reactor Arcing*) | `-`: **Physical firewalls & sacrificial circuit-breakers** (*segmented geotextile sill walls inside dune breach gaps*). `+`: **Stagger competing internal loads** (*stagger methotrexate cycles to clear OAT1 exchangers*). |

### 2.4 Mendeleev Residual Subspace Check ($\mathbf{P}_{\text{A1..A8}}^\perp$ inside `K = 12`)

Fitting the orthonormal basis of centered `A1..A8` centroids strictly on `tr_idx` gives exact `rank = 7` and a `5`-dimensional orthogonal complement $\mathbf{P}_{\text{A1..A8}}^\perp$ (orthogonality error `2.50e-16` Qwen / `2.36e-16` Granite; idempotence error `<= 4.44e-16`; centroid null residual `<= 7.52e-17`):

| Residual Subspace Split | Dim | Retained Var (`Q / G`) | Canonical Corrs ($r_1 \dots r_d$) | Mean CC | **Procrustes $r$** | Direct Unrotated $r$ | `5k`-Perm $p$ (Null) | Top Axis `dom R²` / `arch R²` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **Held-Out All (`Val + OPT`, `N=208`)** | `5` | `36.7% / 34.8%` | `[0.854, 0.774, 0.767, 0.688, 0.633]` | **`0.7431`** | **`0.7540`** | **`0.7370`** | **`2.00e-04`** (`0.126`) | **`0.0088`** / `0.1716` |
| Held-Out Non-CS `Val` (`N=80`) | `5` | `37.9% / 35.2%` | `[0.872, 0.826, 0.755, 0.720, 0.636]` | `0.7619` | `0.7828` | `0.7557` | — | — |
| **Unseen `OPTIMA` (`N=128`)** | `5` | `35.8% / 34.5%` | `[0.861, 0.786, 0.737, 0.645, 0.561]` | **`0.7181`** | **`0.7393`** | **`0.7249`** | **`2.00e-04`** | **`0.0000`** / `0.5699`\* |
| Strict Uncentered Complement (`N=208`) | `4` | `28.9% / 28.4%` | `[0.852, 0.738, 0.690, 0.644]` | **`0.7308`** | **`0.7336`** | **`0.6817`** | **`2.00e-04`** (`0.113`) | **`0.0079`** / `0.1939` |

*\*Candid diagnostic note:* Across all `208` held-out cases, `P_perp` retains `~35–37%` of Quotient variance with **zero domain leakage** (`domain R² = 0.0088`) and **`82.8%` of top-axis variance orthogonal to the 8 archetype means**, proving massive shared cross-species mechanical structure beyond the 8 named elements (and replicated in the stricter `4D` uncentered complement at `r_proc = 0.7336, domain R² = 0.0079`). On unseen `OPTIMA` alone (`N = 128`), `cv1_arch_r2 = 0.5699` indicates that part of the OPTIMA residual axis captures domain-shift rotation of `A5/A4` vs `A3` centroids relative to Non-CS centroids, alongside genuine within-archetype mechanical variation.

---

## 3. Probe B — Sub-Element ("Isotope") Discovery in High-Rank Elements & `K > 8`

### 3.1 Global Unsupervised Over-Clustering Sweep (`K = 8..16`, `0` Labels)

| `K_clus` | `ARI(Q, G)` Sph-KM | `NMI(Q, G)` Sph-KM | `ARI(Q, G)` Spectral | Mean Norm. Domain Entropy (`Q / G`) | Min Cluster Domain Entropy (`Q / G`) | Monolithic Elements (`top1 >= 75%`) | Cleanly Split Elements (`top1 <= 65%`) |
|---:|---:|---:|---:|---:|---:|---|---|
| `8` | `0.4644` | `0.5425` | `0.3269` | `0.981 / 0.985` | `0.957 / 0.957` | `A6, A7` | `A1, A5` |
| **`9`** | **`0.5014`** | **`0.5728`** | `0.4129` | `0.974 / 0.976` | `0.922 / 0.896` | `A6, A7` | `A1, A5` |
| `10` | `0.4942` | `0.5543` | `0.3910` | `0.965 / 0.960` | `0.884 / 0.830` | `A6, A7` | `A1, A5` |
| `12` | `0.3644` | `0.4999` | `0.4150` | `0.956 / 0.935` | `0.806 / 0.760` | *(none)* | `A1, A3, A5` |
| `14` | `0.3986` | `0.5369` | **`0.4652`** | `0.930 / 0.929` | `0.834 / 0.790` | `A7` | `A1, A3, A5, A6` |
| `16` | `0.3756` | `0.5477` | `0.3931` | `0.909 / 0.901` | `0.806 / 0.760` | *(none)* | `A1, A2, A3, A5, A6, A8` |

Every single cluster across `K = 8..16` stays strictly domain-mixed (`min cluster entropy >= 0.760`, mean `0.901–0.985`), and cross-species spherical k-means agreement peaks at **`K = 9` (`ARI = 0.5014`)** rather than `K = 8`, confirming genuine sub-element granularity without domain collapse.

### 3.2 Targeted Within-Archetype Isotope Test (`A1..A8`, Joint 3-Gate Audit)

| Archetype (`N = 64`: `48` Non-CS + `16` OPTIMA) | Full-64 `ARI(Q,G)` (`5k`-perm $p$) | Min Split | Min Dom. Entropy (`Q / G`, gate `>= 0.75`) | Non-CS `48` `ARI` (`axCos`) | Zero-Shot `OPT 16` Agree ($p$) | Zero-Shot `OPT 16` Axis $r$ ($p$) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `A1_Autocatalytic_Runaway` | `+0.0644` (`4.2e-2`) | `0.45` | `0.908 / 0.846` | `-0.021` (`-0.018`) | `6/16` (`0.895`) | `+0.134` (`0.620`) | **REJECTED (CLEAN NULL)** |
| **`A2_Congestion_Thrashing`** | **`+0.5558`** (**`2.0e-4`**) | **`0.39`** | **`0.969 / 0.933`** | **`+0.688`** (**`+0.970`**) | **`12/16`** (**`0.038`**) | **`+0.852`** (**`2.8e-5`**) | **VERIFIED ISOTOPE** |
| `A3_Delayed_Oscillation` | `+0.3056` (`2.0e-4`) | `0.38` | `0.840 / 0.707` *(FAIL)* | `-0.005` (`+0.344`) | `11/16` (`0.105`) | `+0.264` (`0.320`) | **REJECTED** |
| `A4_Proxy_Metric_Gaming` | `+0.5556` (`2.0e-4`) | `0.42` | `0.940 / 0.950` | `+0.545` (`+0.931`) | `10/16` (`0.227`) | `+0.306` (`0.250`) | **PARTIAL** *(no OPT sig.)* |
| `A5_Commons_Depletion` | `+0.6043` (`2.0e-4`) | `0.41` | `0.756 / 0.873` | `+0.193` (`+0.551`) | `11/16` (`0.105`) | `+0.364` (`0.170`) | **PARTIAL** *(no OPT sig.)* |
| `A6_Buffer_Cliff_Collapse` | `+0.5092` (`2.0e-4`) | `0.34` | `0.828 / 0.692` *(FAIL)* | `+0.619` (`+0.864`) | `13/16` (`0.011`) | `+0.527` (`0.036`) | **REJECTED** *(G domH < 0.75)* |
| `A7_Circular_Deadlock` | `+0.4650` (`2.0e-4`) | `0.34` | `0.797 / 0.820` | `+0.156` (`+0.618`) | `8/16` (`0.598`) | `+0.610` (`0.012`) | **PARTIAL** *(OPT bin 50%)* |
| **`A8_Cascading_Spillover`** | **`+0.5087`** (**`2.0e-4`**) | **`0.38`** | **`0.890 / 0.820`** | **`+0.554`** (**`+0.923`**) | **`13/16`** (**`0.011`**) | **`+0.566`** (**`0.022`**) | **VERIFIED ISOTOPE** |

#### Physical Contrasts of the Two Verified Cross-Domain Mechanical Isotopes
1. **`A2_Congestion_Thrashing` (`ARI = 0.556`, Non-CS axis $\cos = 0.970$, unseen OPTIMA $r = 0.852, p = 2.8 \times 10^{-5}$):**
   - **Isotope `A2+` — *State-Switching / Internal Recovery-Overhead Thrashing*:** *Batch Pharmaceutical Fluid-Bed Dryer* (damp powder blinds filter socks, triggering continuous pneumatic backpulse cycling), *Endoplasmic Reticulum Chaperone Folding*, *Packed Fractional Distillation Column*, *Substation Capacitor Bank Switchgear* (OPT), *Smart Meter RF Mesh Collector* (OPT), *Real-Time PLC Interrupt Controller* (OPT), *Linux Kernel Page Cache Reclaim* (OPT).
   - **Isotope `A2-` — *Spatial / Queue-Slot / Multi-Agent Reshuffling Gridlock*:** *Container Yard Top-Pick Crane Stacking Blocks* (hoisting & restacking four blocking boxes to reach ground row), *Cross-Docking Freight Terminal* (forklifts shifting blocking skids twice), *Alpine Meadow Pollinator Floral Crowding*, *Equity Limit-Order Book Matching Gateway*, *Downtown Curbside On-Street Parking*, *Kafka Consumer Group Rebalance* (OPT).
2. **`A8_Cascading_Spillover` (`ARI = 0.509`, Non-CS axis $\cos = 0.923$, unseen OPTIMA `13/16 = 81.25%`, $p = 0.011$):**
   - **Isotope `A8+` — *Continuum / Border-Zone Stress-Field Redistribution*:** *Myocardial Infarct Border-Zone Wall Stress* (adjacent cardiomyocytes absorb missing ejection force), *Intestinal Villus Epithelial Barrier Breakdown*, *Pulmonary Alveolar Atelectasis Tidal Redistribution*, *Skeletal Tendon Fascicle Tensile Rupture*, *Coral Reef Herbivore Patch Depletion*, *Global Anycast DNS Traffic Failover* (OPT), *Multi-AZ Stateless API Fleet* (OPT), *Ring-Main Urban Distribution Feeders* (OPT).
   - **Isotope `A8-` — *Discrete Node-to-Node Rerouting / Failover Cascade*:** *Regional Airport Fog Ground-Stop Diversions* (rerouting entire arrival wave to nearest crammed field), *Urban ER Ambulance Diversion Network*, *Regional Cold-Storage Ammonia Evacuation*, *Airspace Sector Controller Hand-Off Overload*, *Sharded Vitess MySQL Keyspace* (OPT), *Consistent-Hash Memcached Ring* (OPT), *Parallel Substation Step-Down Transformers* (OPT), *Multi-Region Kafka Mirror Cluster* (OPT).
3. **Important Null (`A1_Autocatalytic_Runaway`):** Despite `A1`'s `43%` purity and high `SR = 5.61` in `v1`, `A1` is a **clean negative** for binary isotope splitting (`ARI_64 = +0.064`, `Non-CS ARI = -0.021`, `axCos = -0.018`, `OPT = 6/16`). Its high rank reflects continuous/multi-way dispersion rather than two clean cross-domain sub-species.

---

## 4. Probe C — Post-Remedy Transmutation Matrix ($T_{ij}$) & Within-Crisis Curl Kinematics

### 4.1 Radial Action, Cosine Pullback & `Parkinson's A` Placebo Neutrality

Using exact `v1.1` varnish-cleaned post-remedy Quotient states before RMS rescaling (`qp_dc`, removing the constant unlabeled per-domain sentence-5 prompt shift) evaluated against domain-origin-centered crisis states `qc_dc`:

| Slot (Consensus / Qwen3 / Granite) | Radial Action $\rho = \|\mathbf{q}_{\text{post}}\|/\|\mathbf{q}_{\text{crisis}}\|$ | Cosine Pullback $\cos(\mathbf{q}_{\text{post}}, \mathbf{q}_{\text{crisis}})$ | Diagonal Retention $T_{ii}$ | Off-Diag Transmutation $1 - T_{ii}$ | Key Paired Wilcoxon $p$ (Cons. / Q / G) |
|---|---:|---:|---:|---:|---|
| `stabilize` (`All 512`) | **`0.1567`** (`0.1732 / 0.1961`) | `+0.1341` (`+0.087 / +0.154`) | `16.02%` | `83.98%` | `stab < back` $\rho$: **`3.77e-10`** (`4.25e-7 / 1.78e-7`) |
| `backfire` (`All 512`) | **`0.1678`** (`0.1837 / 0.2084`) | **`+0.1673`** (`+0.107 / +0.188`) | **`22.66%`** | `77.34%` | `stab < back` $\cos$: **`2.43e-03`** (`0.024 / 3.81e-3`) |
| `mismatch` (`All 512`) | `0.1687` (`0.1853 / 0.2042`) | **`+0.0485`** (`+0.044 / +0.066`) | `8.01%` | `91.99%`\* | `back > mis` $\cos$: **`2.32e-23`** (`1.39e-7 / 1.82e-20`) |
| `Parkinson's A` Polished (`N=64` matched) | `0.2029` (`0.2094 / 0.2586`) | `+0.1096` (`+0.121 / +0.080`) | `21.88%` | `78.12%` | **Polished vs Plain $\rho$: `p = 0.234`** (`0.297 / 0.209`) |
| `Parkinson's A` Plain (`N=64` matched) | `0.2139` (`0.2217 / 0.2691`) | `+0.0682` (`+0.041 / +0.092`) | `9.38%` | `90.62%` | **Polished vs Plain $\cos$: `p = 0.309`** (`0.156 / 0.888`) |

*\*Mismatch jumped to the explicitly designed `mismatch_archetype` at `14.45%` Consensus (`11.13%` Q / `14.26%` G, near `12.5%` chance): mismatched interventions knock the system off-axis (`cos` collapses from `+0.167` to `+0.049`) rather than implanting the mismatched archetype verbatim.* `Parkinson's A` placebos show **zero statistically significant difference** between authoritative SLA-polished and plain clerical text on either radial action or cosine pullback across Qwen3, Granite, and Consensus.

### 4.2 Off-Diagonal Transmutation Law (`56` Pairs, $i \neq j$), Zero-Shot OPTIMA Transfer & `Block-Ising` Null

| Falsifiable Test (`56` Off-Diagonal Entries, `10,000`-Perm Mantel) | Hard Argmax $r$ (Mantel $p$ / Row-Perm $p$) | Soft Boltzmann $\tau=0.20$ $r$ ($\rho$, Mantel $p$ / Row-Perm $p$) |
|---|---|---|
| **Cross-Species `Q ↔ G` (`backfire`, `qp_dc`)** | **`+0.4354`** (**`1.80e-03`** / `1.00e-03`) | **`+0.4865`** (`ρ=0.457`, **`6.00e-04`** / `7.00e-04`) |
| Cross-Species `Q ↔ G` (`backfire`, $\hat{\mathbf{q}} + 0.8\,\Delta\hat{\mathbf{q}}$ consistency) | **`+0.4919`** (**`1.10e-03`** / `5.10e-03`) | **`+0.7964`** (`ρ=0.736`, **`1.00e-04`** / `1.00e-04`) |
| Cross-Species `Q ↔ G` (`backfire`, $\hat{\mathbf{q}} + 1.0\,\Delta\hat{\mathbf{q}}$ consistency) | **`+0.4534`** (**`2.20e-03`** / `4.00e-04`) | **`+0.6459`** (`ρ=0.597`, **`1.00e-04`** / `1.00e-04`) |
| Cross-Species `Q ↔ G` (`stabilize` / `mismatch`, `qp_dc`) | `+0.4059` (`1.4e-3`) / `+0.2614` (`0.033`) | `+0.3465` (`5.4e-3`) / `+0.3583` (`5.4e-3`) |
| **Zero-Shot `Non-CS (384) → OPTIMA (128)` (`backfire`, Consensus)** | `+0.2265` (`0.080` / `0.044`) | **`+0.2812`** (`ρ=0.303`, **`0.0499`** / `0.0218`) |
| Zero-Shot `Non-CS → OPTIMA` (`backfire`, **Qwen3** / **Granite**) | **`+0.3577`** (`9.2e-3`) / `+0.1567` (`0.137`) | **`+0.3499`** (`ρ=0.404`, **`0.0119`**) / `+0.2023` (`ρ=0.282`, `0.083`) |
| Zero-Shot `Non-CS → OPTIMA` (`mismatch`, Consensus) | `+0.1595` (`0.114`) | **`+0.3168`** (**`7.50e-03`** / `3.60e-03`) |
| **`Block-Ising` Coupling $J_{gh}$ vs. Symmetric Flux $T_{ij}+T_{ji}$ (`28` pairs)** | Q: `+0.107` (`p=0.255`) · G: `+0.057` (`p=0.418`) | Q: `+0.024–0.031` (`p>=0.42`) · G: `+0.006–0.171` (`p>=0.188`) (**NULL**) |

#### Top Replicated Cross-Domain `backfire` Transmutation Pathways ($A_i \xrightarrow{\text{backfire}} A_j$)
1. **`A5 → A6` (*Commons Depletion → Buffer Cliff Collapse*, `All = 28.1%`, `Non-CS = 12.5%`, `OPTIMA = 75.0%`, `Q = 14.1% / G = 28.1%`):**
   - *Non-CS:* `Unslotted Metropolitan General-Aviation Approach Sector` (expanding outer holding rings with unscheduled clearances pushes shared airspace over its safety cliff).
   - *OPTIMA:* `Embedded CAN-FD Shared DMA Bandwidth` (raising shared SoC clock with open DMA bursts drives hidden buffer exhaustion into sudden cliff collapse).
2. **`A6 → A5` (*Buffer Cliff Collapse → Commons Depletion*, `All = 25.0%`, `Non-CS = 18.8%`, `OPTIMA = 43.8%`, `Q = 17.2% / G = 20.3%`):**
   - *Non-CS:* `Tropical Peatland Subsurface Water-Table Drawdown` (deferring canal plugging & dismissing subsurface alerts accelerates open drainage depletion).
   - *OPTIMA:* `PostgreSQL Transaction ID Wraparound` (keeping green latency monitors while raising autovacuum thresholds drains the remaining shared XID horizon).
3. **`A7 → A2` (*Circular Deadlock → Congestion Thrashing*, `All = 23.4%`, `Non-CS = 20.8%`, `OPTIMA = 31.2%`, `Q = 25.0% / G = 21.9%`):**
   - *Non-CS:* `Hospital Credentialing & Insurer Panel Enrollment` (extending 6-month verification loops & piling on clerical coordinators turns mutual wait into churn).
   - *OPTIMA:* `HVDC Bipole Pole-Control Handshake` (stretching 15-minute fiber-optic handshake timeouts with redundant cross-terminal retries turns deadlock into link thrashing).
4. **`A1 → A5` (*Autocatalytic Runaway → Commons Depletion*, `All = 23.4%`, `Non-CS = 20.8%`, `OPTIMA = 31.2%`, `Q = 20.3% / G = 20.3%`):**
   - *Non-CS:* `Emergency Procurement Waiver Proliferation` (widening waiver ceilings exhausts fiscal oversight commons).
   - *OPTIMA:* `Synchronous Generator AVR Excitation` (high AVR proportional gain with disabled reactive droop exhausts shared grid reactive reserve).
5. **`A6 → A7` (*Buffer Cliff → Circular Deadlock*, `All = 28.1%`, `Non-CS = 31.2%`, `OPTIMA = 18.8%`, `Q = 35.9% / G = 20.3%`):** *Forest Podzol Acid-Rain Leaching* ↔ *Hydro Reservoir Headwater Storage*.

### 4.3 Within-Crisis Trajectory Curl vs. Gradient (`q_steps`: `s2 → s3 → s4`)

Fitting $\mathbf{q}_{t+1} - \mathbf{q}_t \approx L\,\mathbf{q}_t$ strictly on `tr_idx` (`608` transitions) with `tr_idx`-locked per-domain centering yields exact symmetric/skew-symmetric decomposition $L = S_{\text{grad}} + J_{\text{curl}}$ (`sym/skew err = 0.00e+00`):

- **Non-Equilibrium Rotational Fraction Matches to 3 Decimal Places Across Architectures:** $\|J_{\text{curl}}\|_F / \|L\|_F = \mathbf{0.2788}$ (`Qwen3-4B`) vs. **`0.2793`** (`Granite-3.1-2B`).
- **Held-Out Velocity $R^2$ Gain from $J_{\text{curl}}$:** Including rotational curl improves out-of-domain velocity prediction over pure gradient flow $S_{\text{grad}}$ on every held-out split — **Unseen OPTIMA:** `Qwen3` `0.3324 → 0.3797` (**`+4.73 pp`**), `Granite` `0.3338 → 0.3604` (**`+2.66 pp`**); **`Val`:** `0.3677 → 0.3983` (Q), `0.3192 → 0.3433` (G).
- **Cross-Species Operator Replication (`5,000`-perm case-shuffle null):**
  - Full velocity operator $L$: Frobenius cosine = **`0.9657`** ($p = 2.00 \times 10^{-4}$, null SD `0.0466`).
  - Symmetric gradient $S_{\text{grad}}$: Frobenius cosine = **`0.9842`** ($p = 2.00 \times 10^{-4}$, null SD `0.0576`).
  - **Pure skew-symmetric rotational curl $J_{\text{curl}}$: Frobenius cosine = `0.7464`** (**$p = 2.00 \times 10^{-4}$**, null SD `0.0779`, **`9.6σ`** above null!).
- **Per-Element Trajectory Kinematics (`A1..A8`):**
  - The `8`-element turning-angle profile replicates across species at **`r = 0.9103`** ($p = 1.69 \times 10^{-3}$; Kruskal-Wallis across elements: Qwen $H = 48.18, p = 3.29 \times 10^{-8}$; Granite $H = 69.82, p = 1.61 \times 10^{-12}$), and curl-energy fraction replicates at **`r = 0.7259`** ($p = 0.0415$).
  - **Candid Nuance on Cyclic (`A3, A7`) vs. Monotonic (`A1, A5, A6`) Turning:** `A7_Circular_Deadlock` (`118.9° Q / 124.7° G`) and `A6_Buffer_Cliff_Collapse` (`118.9° Q / 123.4° G` — sharp sudden collapse reversal) sit at the top of turning angle in both models, while `A3_Delayed_Oscillation` (`107.2° Q / 111.9° G`) is mid-pack. Consequently, the planned `{A3, A7}` vs `{A1, A5, A6}` contrast is **null on Qwen turning angle** (`113.05° vs 113.05°`, $p = 1.00$), modest on Granite turning angle (`118.31° vs 113.85°`, $p = 0.021$), and modest on Qwen curl-energy fraction (`0.0825 vs 0.0755`, $p = 0.0064$; Granite `p = 0.897`). Three discrete narrative steps (`s2→s3→s4`) clearly resolve global cross-species curl $J_{\text{curl}}$ and element-specific geometry, but lack temporal resolution to separate multi-cycle oscillation (`A3`) from single-step cliff snaps (`A6`).

---

## 5. Evidence-Ranked Campaign Decision Gate

Using the locked programmatic rubric in [`src/neural_mri/system_atlas/discovery_probe.py`](src/neural_mri/system_atlas/discovery_probe.py) (`score_campaign_recommendations`):

| Rank | Campaign | Score (`/100`) | Triggering Empirical Evidence | Candid Risks & Design Constraints Exposed by Probe |
|---:|---|---:|---|---|
| **#1 (GREEN LIGHT PRIMARY)** | **Campaign #4 — Biomimetic Remedy Synthesis & Cascade Stabilization for Multi-Agent AI** | **`85.1`** | Strongest, cleanest invariants in the probe: `M_rem` `Q↔G` **`0.9333`** (`p=2e-4`), **6/6 diagonal Hungarian eigen-pair replication (`18.7σ`)**, **`8/8` unique ternary quantum codes**, **`100.0%` (`85.16%`) unseen OPTIMA retention** in `6D` alone (beating `12D` on Top-3 twin retrieval `91.41%`), plus significant `Q↔G` off-diagonal `backfire` transmutation (`soft r = 0.487, p = 6e-4`; `Qwen` Non-CS→OPT `r = 0.358, p = 9.2e-3`; `Parkinson's A` neutral). | Static `Block-Ising` precision couplings are **null** for predicting post-remedy transmutations ($p \ge 0.188$), and Granite's Non-CS→OPT transmutation transfer is weak (`r = 0.202, p = 0.083`). **Actionable design rule:** Build biomimetic remedy synthesis directly in the **`6D` conjugate `M_rem` counter-torque basis** (using the 6 quantum numbers as explicit control targets and guarding against `A5↔A6`, `A7→A2`, `A1→A5` backfire traps) rather than static `Block-Ising` priors. |
| **#2 (SECONDARY)** | **Campaign #5 — ODE Bifurcation & Non-Equilibrium Curl Isomorphism** | **`69.4`** | Unexpectedly sharp cross-species rotational dynamics: **`J_curl` Frobenius cosine = `0.7464`** (`p=2e-4`, `9.6σ`), identical `27.9%` curl norm fraction (`0.2788 / 0.2793`), `+2.66–4.73 pp` held-out OPTIMA velocity $R^2$ lift from $J_{\text{curl}}$, `r = 0.9103` cross-species element turning profile, and `66.1%` skew fraction in `M_post` ($A_{\text{skew}}$ $p = 3.2\times 10^{-3}$). | `3`-sentence episodes (`s2→s3→s4`) cannot separate `A3` multi-cycle oscillation from `A6` sudden cliff snap (`{A3,A7}` vs `{A1,A5,A6}` null on Qwen turning angle). **Actionable design rule:** Only launch Campaign #5 with **long-horizon (`>= 8`-step) paired ODE + narrative phase trajectories** so Hopf oscillations vs. saddle-node cliffs are temporally resolved. |
| **#3 (CO-SECONDARY — VIRTUAL TIE)** | **Campaign #1 — Wild-Corpus Mendeleev Hole & Isotope Hunt** | **`69.0`** | Massive shared unlabeled capacity beyond `A1..A8`: `5D` $\mathbf{P}_{\text{A1..A8}}^\perp$ carries `35–37%` of held-out variance with **`r_proc = 0.7540`** (`Held 208`) & **`0.7393`** (`OPT 128`, $p=2e-4$, `domain R² < 0.01`, `> 80%` orthogonal to centroids), plus **`2` strictly verified cross-domain isotopes** (`A2` `OPT r = 0.852, p = 2.8e-5`; `A8` `OPT 13/16, p = 0.011`) and `K = 9` > `K = 8` global ARI (`0.501` vs `0.464`) at `>= 0.90` domain entropy. | `A1` is a **clean null** (`ARI = 0.064`), `3` other archetypes (`A4, A5, A7`) are underpowered on `N = 16` OPTIMA cases, and global `K = 12..16` ARI softens (`0.364–0.399`). **Actionable design rule:** Scale directly to a **`>= 2,000`-incident uncurated wild corpus** (postmortems, aviation/FDA/FERC reports) projected through the locked `12D` Quotient + `5D` $\mathbf{P}_{\text{A1..A8}}^\perp$ filter to isolate new Mendeleev holes and confirm `A4/A5/A7` isotopes. |

**Recommendation Summary:** Give the **immediate green light to Campaign #4 (Biomimetic Remedy Synthesis & Cascade Stabilization in the `6D` Conjugate Quantum-Number Basis)** as our flagship engineering & scientific campaign (`85.1/100`), while queueing **Campaign #1** (`69.0/100`, wild-corpus scanning inside the confirmed `5D` $\mathbf{P}_{\text{A1..A8}}^\perp$ residual channel and `A2`/`A8` isotope taxonomy) and **Campaign #5** (`69.4/100`, multi-step ODE curl trajectories) as high-value follow-on tracks once larger/longer-horizon corpora are collected.

---

## 6. Reproducibility & Artifact Map

- **Core Module:** [`src/neural_mri/system_atlas/discovery_probe.py`](src/neural_mri/system_atlas/discovery_probe.py)
- **Zero-GPU CLI Runner (`< 10 s`):** `.venv/bin/python scripts/run_system_atlas_discovery_probe.py`
- **Regression & Invariance Suite:** `.venv/bin/pytest -v tests/test_discovery_probe.py`
- **Generated Artifacts (`artifacts/system_atlas_discovery_probe/`):**
  - [`archive_system_atlas_v1_1.sha256`](artifacts/system_atlas_discovery_probe/archive_system_atlas_v1_1.sha256) (11th SHA-256 manifest, `7` `v1.1` files)
  - [`discovery_probe_summary.json`](artifacts/system_atlas_discovery_probe/discovery_probe_summary.json)
  - [`eigenpairs_quantum_numbers.json`](artifacts/system_atlas_discovery_probe/eigenpairs_quantum_numbers.json)
  - [`isotopes_audit.json`](artifacts/system_atlas_discovery_probe/isotopes_audit.json)
  - [`transmutation_matrix.json`](artifacts/system_atlas_discovery_probe/transmutation_matrix.json)
  - [`memory_discovery_probe.json`](artifacts/system_atlas_discovery_probe/memory_discovery_probe.json)
  - [`fig_discovery_probe.svg`](artifacts/system_atlas_discovery_probe/fig_discovery_probe.svg)
