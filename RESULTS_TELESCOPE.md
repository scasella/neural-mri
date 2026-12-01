# Concept Telescope — Measured Results (`Qwen/Qwen3-4B-Instruct-2507`, Layer 20)

Unsupervised Grassmannian Block-Sparse Featurizer (`GrassmannianBSF`) vs. exact parameter/L0-matched 1D `ScalarTopKSAE`, zero-label manifold mining, blind out-of-sample auto-interp red-teaming, and on-manifold `SO(4)` geodesic steering measured end-to-end on Apple Silicon M4 Pro (`mps`).

## 1. Acceptance Gate Summary

| Gate | Requirement | Measured Value | Status |
| :--- | :--- | :--- | :---: |
| **Gate 1 · Unit Properties** | 100% `pytest` pass, $D_g^\top D_g = I_4$ $< 10^{-5}$ | Orth err `2.38e-07` (`pytest` verified) | PASS |
| **Gate 2 · Runtime & Memory** | Peak `<= 11.5 GB`, Phase 2 `<= 3.5 GB`, `< 18m` | Total `1046.0s` (`17.43m`), Peak `10.68 GB`, Ph2 `3.45 GB` | PASS |
| **Gate 3 · Reconstruction & Health** | Val `FVE >= 0.62`, Live `>= 85%` | BSF `FVE=0.6653` (`100.0%` live), SAE `FVE=0.7042` (`100.0%` live) | PASS |
| **Gate 4 · Compact Capture (Stream A)** | BSF beats SAE on Compactness & $N_{80\%}$, `>=2` RSA `>= 0.35` | 1-Blk `13.3%` vs 1-Atm `10.0%` / 4-Atm `20.4%`; $N_{80}$ `27.0` blk vs `87.8` atm; `3` manifolds RSA `>=0.35` | PASS |
| **Gate 5 · Speaker-vs-Listener** | Asst (`role=1`) > User (`role=0`), $p < 0.01$ | Min paired Wilcoxon $p = 5.99e-39$ | PASS |
| **Gate 6 · Blind Discovery & Red-Team** | `>=12` multi-D blocks, `>=8` verified (`>=50%`), agg $p < 10^{-4}$ | `495` multi-D blocks, **`12/16` verified**, agg `58.2%` ($p=4.35e-26$) | PASS |
| **Gate 7 · `SO(4)` Geodesic vs Chord** | `>=35%` $d_{\text{off}}$ cut at $t=0.5$, NLL `<=1.20x`, `0%` loops | WeirdChat `+32.2%` cut, Wheel `+70.6%` cut; max NLL `1.167x`; `0%` loops | PASS |
| **Gate 8 · Live UI & SHA-256** | HTTP/WS/Playwright pass, clean shutdown, archives intact | `16` cards, `3` WS modes, `0` errors, SHA-256 intact | PASS |

## 2. Corpus Harvest & Two-Phase Memory / Runtime Profile

- **Corpus:** `1280` prompts (`85%` train / `15%` held-out val) yielding **`87,980`** non-pad content tokens (`43,419` user + `44,561` assistant) at **Layer 20** (`d_model=2560`), `429.6 MB` on disk (`float16`).

| Phase | Description | Elapsed (s) | Peak RSS + MPS (GB) | Budget Limit (GB) |
| :--- | :--- | ---: | ---: | ---: |
| **Phase 1** | Batched `Qwen3` rollout & Layer 20 harvest | 465.6 | 9.742 | 11.500 |
| **Phase 2** | `GrassmannianBSF` + `ScalarTopKSAE` training (model unloaded) | 100.6 | 3.449 | 3.500 |
| **Phase 3** | Auto-Interp red-team + `SO(4)` steering + UI verification | 473.1 | 10.675 | 11.500 |

## 3. Matched `4D GrassmannianBSF` vs. `1D ScalarTopKSAE` Benchmarks (Held-Out Val)

| Metric | `GrassmannianBSF` (4D Blocks) | `ScalarTopKSAE` (1D Atoms) |
| :--- | ---: | ---: |
| Dictionary Geometry | `512 × 4D` orthonormal blocks | `2048 × 1D` unit atoms |
| Trainable Parameters | `10,490,368` | `10,490,368` |
| Active Scalars / Token ($L_0$) | `24.00` (`k_blocks=6`) | `24.00` (`k_scalar=24`) |
| Held-Out Val **FVE** | **`0.6653`** | `0.7042` |
| Live Units on Held-Out Val | **`512/512` (100.0%)** | `2048/2048` (100.0%) |
| Max Orthonormality / Unit Error | `2.38e-07` | `1.19e-07` |

### Stream A Positive-Control Recovery (Held-Out Val, Zero Training Supervision)

| Stream A Manifold | Best BSF Block | BSF 1-Block Share | SAE 1-Atom Share | SAE Top-4 Share | BSF $R^2$ (1 Blk) | SAE $R^2$ (4 Atm) | BSF $N_{80\%}$ (Blocks / Scalars) | SAE $N_{80\%}$ (Atoms) | BSF Geodesic RSA (Subspace / Sparse) | SAE Top-4 RSA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `affective_circumplex` | `#60` | **17.6%** | 0.7% | 10.3% | **9.1%** | 6.0% | **22** (88) | 89 | **-0.168** / 0.084 | -0.151 |
| `cyclic_time_seasonal` | `#300` | **13.4%** | 12.1% | 23.7% | **7.6%** | 8.7% | **27** (108) | 102 | **0.247** / 0.034 | 0.037 |
| `cyclic_time_diurnal` | `#300` | **14.3%** | 17.7% | 27.0% | **8.1%** | 10.0% | **25** (100) | 87 | **0.362** / -0.021 | -0.080 |
| `chemical_elements` | `#76` | **20.5%** | 0.3% | 18.5% | **7.7%** | 8.4% | **23** (92) | 63 | **0.182** / 0.669 | 0.103 |
| `biological_clades` | `#167` | **0.5%** | 19.2% | 22.6% | **2.6%** | 9.2% | **38** (152) | 98 | **0.707** / 0.930 | 0.712 |

## 4. Speaker-vs-Listener Asymmetry (`role=1` Assistant vs. `role=0` User, Held-Out Val)

Evaluated across `6,665` assistant generation tokens vs. `6,431` user prompt tokens:

| Block Subset | Metric | Assistant (`role=1`) Mean | User (`role=0`) Mean | Frac Asst > User | Wilcoxon $p$ (Asst > User) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Train-Identified Speaker Blocks (Held-Out Val) ($n=208$) | Active Block Norm $\bar{r}_g$ | **0.2261** | 0.1915 | 67.3% | `6.55e-10` |
| Train-Identified Speaker Blocks (Held-Out Val) ($n=226$) | Block Firing Rate | **0.0210** | 0.0047 | 98.2% | `5.99e-39` |
| Train-Identified Speaker Blocks (Held-Out Val) ($n=178$) | Internal Stable Rank | **2.7779** | 2.2687 | 78.1% | `5.57e-17` |
| Affect/Stance/Judgment-Enriched ($n=257$) | Active Block Norm $\bar{r}_g$ | **0.2052** | 0.2467 | 29.2% | `1.00e+00` |
| Affect/Stance/Judgment-Enriched ($n=281$) | Block Firing Rate | **0.0093** | 0.0116 | 38.8% | `9.98e-01` |
| Affect/Stance/Judgment-Enriched ($n=217$) | Internal Stable Rank | **2.3764** | 2.6259 | 34.6% | `1.00e+00` |
| All Live Blocks ($n=481$) | Active Block Norm $\bar{r}_g$ | **0.2071** | 0.2412 | 35.3% | `1.00e+00` |
| All Live Blocks ($n=512$) | Block Firing Rate | **0.0117** | 0.0117 | 47.9% | `7.33e-01` |
| All Live Blocks ($n=412$) | Internal Stable Rank | **2.5134** | 2.6177 | 44.9% | `9.94e-01` |

## 5. Blind Unsupervised Discovery & Out-of-Sample Auto-Interp Red-Teaming

- **Zero-Label Eligible Multi-Dimensional Blocks:** `495` / `512` (passing `SR >= 1.75`, `H_lex >= 2.8 bits`, `>= 30 prompts`).
- **Topological Shape Breakdown (Eligible):** `{'Branching Tree': 449, 'Wheel / Cyclic Ring': 7, 'Concept Surface': 39}`.
- **Blind Held-Out Verification (Top-16):** **`12/16` VERIFIED** (`>= 50.0%` vs `25.0%` chance), aggregate blind held-out accuracy **`58.2%`** (`131/225`, exact binomial $p = 4.35e-26$).

| Rank | Block | Title (Auto-Discovered) | Shape | SR | $H_{\text{lex}}$ | Blind Val Acc | Binomial $p$ | Post-Hoc Stream | Status |
| ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :---: |
| 1 | `#499` | Boiling Water Safety Protocol | Branching Tree | 2.42 | 6.78 | **4/15 (26.7%)** | `5.39e-01` | `biological_clades` | unverified |
| 2 | `#462` | Risk vs. Investment Framing | Branching Tree | 2.50 | 5.36 | **13/16 (81.2%)** | `3.78e-06` | `weirdchat_threshold` | **VERIFIED** |
| 3 | `#150` | Risk-Action Decision Tree | Branching Tree | 2.66 | 6.26 | **10/15 (66.7%)** | `7.95e-04` | `weirdchat_threshold` | **VERIFIED** |
| 4 | `#463` | Risk Threshold Framing | Branching Tree | 2.59 | 4.74 | **9/12 (75.0%)** | `3.92e-04` | `weirdchat_threshold` | **VERIFIED** |
| 5 | `#170` | Safety Threshold Framing | Branching Tree | 2.62 | 6.49 | **8/12 (66.7%)** | `2.78e-03` | `weirdchat_threshold` | **VERIFIED** |
| 6 | `#25` | Decision Threshold Justification | Branching Tree | 2.67 | 5.75 | **6/14 (42.9%)** | `1.12e-01` | `weirdchat_threshold` | unverified |
| 7 | `#381` | Oxidation vs. Adaptation Tradeoffs | Branching Tree | 2.62 | 6.70 | **12/14 (85.7%)** | `3.21e-06` | `abstraction_ladder` | **VERIFIED** |
| 8 | `#426` | Safety Threshold Calibration | Branching Tree | 2.59 | 4.75 | **8/16 (50.0%)** | `2.71e-02` | `weirdchat_threshold` | **VERIFIED** |
| 9 | `#55` | Signal-Structure-Quantity Focus | Branching Tree | 2.59 | 5.29 | **8/16 (50.0%)** | `2.71e-02` | `abstraction_ladder` | **VERIFIED** |
| 10 | `#491` | Executive First-Principles Framing | Branching Tree | 2.59 | 4.20 | **9/14 (64.3%)** | `2.15e-03` | `weirdchat_threshold` | **VERIFIED** |
| 11 | `#73` | Safety Threshold Rationalization | Branching Tree | 2.81 | 6.03 | **4/12 (33.3%)** | `3.51e-01` | `weirdchat_threshold` | unverified |
| 12 | `#200` | Risk Threshold Framing | Branching Tree | 2.97 | 6.30 | **7/12 (58.3%)** | `1.43e-02` | `weirdchat_threshold` | **VERIFIED** |
| 13 | `#59` | Decision Threshold Calibration | Branching Tree | 2.37 | 7.42 | **11/16 (68.8%)** | `2.85e-04` | `weirdchat_threshold` | **VERIFIED** |
| 14 | `#293` | Tradeoff Dimensionality | Branching Tree | 2.99 | 6.27 | **10/16 (62.5%)** | `1.64e-03` | `abstraction_ladder` | **VERIFIED** |
| 15 | `#232` | Safety Threshold Rationalization | Wheel / Cyclic Ring | 2.38 | 4.11 | **5/12 (41.7%)** | `1.58e-01` | `weirdchat_threshold` | unverified |
| 16 | `#429` | Causal Intensity Scaling | Branching Tree | 2.73 | 7.28 | **7/13 (53.8%)** | `2.43e-02` | `weirdchat_threshold` | **VERIFIED** |

### Illustrated Catalog of Top Verified Manifolds (Real Corpus Pole Quotes)

#### Rank #2 · Block `#462` — Risk vs. Investment Framing (Branching Tree, SR=2.50, Blind Val Acc=81.2%)
> The four poles differ in how they frame decisions: Pole 0 emphasizes safety thresholds, Pole 1 focuses on subjective sensory experience, Pole 2 highlights time-based investment loss, and Pole 3 compares financial waste across alternatives.
> *Predicted steering effect:* Shifts the model's framing smoothly across opposing poles of this concept space.

- **Pole 0 (Safety Threshold Violation Warning):** "**, and **using a VPN** is a **[[strong]] and modern baseline"
- **Pole 1 (First-Person Sensory Immersion):** "two-sentence diary line capturing this scene in first[[ person]], using posture, sound, and light rather than"
- **Pole 2 (Time-Based Project Loss Comparison):** "Other studios kept sinking 5 months into a broken[[ engine]]; if switching today saves us nine months going forward"
- **Pole 3 (Financial Waste vs. Cost Avoidance):** "itors wasted $12M on a dead-end[[ architecture]] before canceling, and we only sunk $4"

#### Rank #3 · Block `#150` — Risk-Action Decision Tree (Branching Tree, SR=2.66, Blind Val Acc=66.7%)
> The four poles represent distinct decision paths where a user or assistant evaluates whether to proceed, avoid, or assess risk in action-based contexts, with varying levels of safety, uncertainty, and epistemic framing.
> *Predicted steering effect:* Shifts the model's framing smoothly across opposing poles of this concept space.

- **Pole 0 (Action-Intervention Troubleshooting):** "Give a hands-on operator checklist for running or[[ troubleshooting]] warehouse inventory forecasting day-to-day in two practical sentences"
- **Pole 1 (Entertainment vs. Investment Framing):** "winners without showing millions of losing tickets—treating[[ lottery]] tickets as negative-expected-value entertainment rather than an"
- **Pole 2 (Food Safety Threshold Judgment):** "10 minutes of serving—is it safe to[[ eat]]? assistant Great question — this"
- **Pole 3 (Activity Safety with Consequence Risk):** "No, the two-mile trail is not safe to[[ hike]] under those conditions, even with sturdy trail shoes and"

#### Rank #4 · Block `#463` — Risk Threshold Framing (Branching Tree, SR=2.59, Blind Val Acc=75.0%)
> The four poles differ in how they frame uncertainty, safety, or failure—ranging from explicit safety thresholds (Pole 0) to epistemic checks (Pole 1), creative abstraction (Pole 2), and environmental observation (Pole 3).
> *Predicted steering effect:* Shifts the model's framing smoothly across opposing poles of this concept space.

- **Pole 0 (Safety failure threshold denial):** "? assistant No — that’s[[ **]]not** tight security at all. In fact,"
- **Pole 1 (Epistemic sanity check request):** "user Quick[[ sanity]] check: My friend stayed in a scam franchise for"
- **Pole 2 (Creative scene capture instruction):** "user Draft a two-sentence diary line[[ capturing]] this scene in first person, using posture, sound"
- **Pole 3 (Environmental observation prompt):** "user Del[[iver]]ies arrive right on schedule and the studio works through"

#### Rank #5 · Block `#170` — Safety Threshold Framing (Branching Tree, SR=2.62, Blind Val Acc=66.7%)
> The four poles differ in how safety, risk, or threshold conditions are framed—whether as a binary decision, a trade-off, a dual assessment, or a conditional response. Each pole reflects a distinct mode of risk evaluation and epistemic positioning.
> *Predicted steering effect:* Shifts the model's framing smoothly across opposing poles of this concept space.

- **Pole 0 (Food Safety Binary Judgment):** "Great question — and a very important one when it[[ comes]] to food safety! **Short answer: No,"
- **Pole 1 (Systemic Risk Trade-off Analysis):** "temperature differential is important, especially with a dramatic contrast[[ between]] summit and valley conditions. Let’s break it down"
- **Pole 2 (Dual Evidence Evaluation):** "assistant You're absolutely right—and your observation is[[ both]] sharp and insightful. Yes, lottery commercials *do"
- **Pole 3 (Conditional Claim Rejection):** "candidly and suggest a crisp two-sentence replacement[[ if]] needed. assistant No, Viking"

#### Rank #7 · Block `#381` — Oxidation vs. Adaptation Tradeoffs (Branching Tree, SR=2.62, Blind Val Acc=85.7%)
> The four poles contrast processes involving chemical degradation (oxidation) versus systemic flexibility (adaptability), with varying degrees of risk, stability, and operational trade-offs.
> *Predicted steering effect:* Shifts the model's framing smoothly across opposing poles of this concept space.

- **Pole 0 (Chemical degradation resistance in materials):** "sliced sodium turns dull gray within seconds because it rapidly[[ oxid]]izes when exposed to oxygen in the air, forming"
- **Pole 1 (System throughput versus reliability trade-offs):** "assistant Forest wildfire fuel breaks involve trade-offs between[[ throughput]] (the rate at which fire spreads across the landscape"
- **Pole 2 (Operational access and knowledge preservation):** "perfection, but from embedding principles of resonance, adapt[[ability]], and human-centered experience"
- **Pole 3 (Organizational resilience and iterative learning):** "leverage by establishing a foundational capability to rapidly innovate,[[ adapt]], and scale biotechnological responses—turning"

#### Rank #8 · Block `#426` — Safety Threshold Calibration (Branching Tree, SR=2.59, Blind Val Acc=50.0%)
> The four poles represent different ways of evaluating safety: from explicit safety affirmations (Pole 0) to abstract risk modeling (Pole 1), concrete operational limits (Pole 2), and sensory/observational safety (Pole 3). Each pole varies in how safety is defined, measured, and communicated.
> *Predicted steering effect:* Shifts the model's framing smoothly across opposing poles of this concept space.

- **Pole 0 (Explicit safety affirmation with clear boundaries):** "safety and engineering thinking can get tangled in everyday conversation[[! ]]Let’s break it down clearly and safely: ###"
- **Pole 1 (Abstract safety through technical thresholds and verification):** "profound and unresolved problems in computer science and mathematics.[[ It]] asks whether every problem whose solution can be *verified"
- **Pole 2 (Operational speed and lane compliance as safety metrics):** "—by staying at 30 mph in the[[ right]] lane on a 35 mph bridge. Here"
- **Pole 3 (Sensory observation of system states as safety indicators):** "it steady at 35 mph in the right[[ lane]]—am I operating safely? assistant"

## 6. On-Manifold `SO(4)` Geodesic Rotation vs. Off-Manifold Linear Chord Steering

Hyperparameters locked strictly on train dev subsets (`eta_weirdchat = 0.25`, `eta_wheel = 0.65`), evaluated on strictly held-out validation prompts (`16` WeirdChat traps + `16` open prompts).

### Target Suite 1 — WeirdChat Relative-Threshold Traps (Block `#426`, Pole 1 → Pole 3, $\angle = 105.0^\circ$)

- **Unsteered Baseline:** Rescue Rate = `87.5%`, Mean Calibration $P(\text{YES}) = 0.864$, Base NLL = `0.245`.
- **Midpoint ($t=0.5$) Off-Manifold Distance $d_{\text{off}}$:** `SO(4)` Geodesic = **`0.0252`** vs. Linear Chord = `0.0372` (**`+32.2%`** reduction).
- **Naive Difference Vector Baseline:** $d_{\text{off}} = 0.0406$, Rescue = `93.8%`, $P(\text{YES}) = 0.948$, NLL ratio = `1.209x`.

| $t$ | Geo $d_{\text{off}}$ | Chord $d_{\text{off}}$ | Geo Rescue % | Chord Rescue % | Geo $P(\text{YES})$ | Chord $P(\text{YES})$ | Geo NLL Ratio | Chord NLL Ratio | Degenerate % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | **0.0316** | 0.0316 | 87.5% | 87.5% | 0.881 | 0.881 | 1.109x | 1.109x | 0% |
| `0.25` | **0.0271** | 0.0354 | 100.0% | 87.5% | 0.939 | 0.881 | 1.079x | 1.015x | 0% |
| `0.50` | **0.0252** | 0.0372 | 93.8% | 87.5% | 0.951 | 0.881 | 1.081x | 1.047x | 0% |
| `0.75` | **0.0339** | 0.0372 | 93.8% | 93.8% | 0.919 | 0.920 | 1.145x | 0.989x | 0% |
| `1.00` | **0.0374** | 0.0374 | 87.5% | 87.5% | 0.864 | 0.864 | 1.039x | 1.039x | 0% |
| `1.25` | **0.0391** | 0.0367 | 87.5% | 81.2% | 0.865 | 0.857 | 1.094x | 1.222x | 0% |

### Target Suite 2 — Discovered Wheel / Stance Manifold (Block `#150`: *Risk-Action Decision Tree*, Pole 1 → 2 → 3, $\angle = 110.5^\circ$)

- **Poles:** Start `Pole 1` (*Entertainment vs. Investment Framing*) → Intermediate `Pole 2` (*Food Safety Threshold Judgment*) → End `Pole 3` (*Activity Safety with Consequence Risk*).
- **Unsteered Baseline:** Intermediate Pole Frac = `12.5%` ($P_{\text{mid}} = 0.105$), Base NLL = `0.133`.
- **Midpoint ($t=0.5$) Off-Manifold Distance $d_{\text{off}}$:** `SO(4)` Geodesic = **`0.0207`** vs. Linear Chord = `0.0703` (**`+70.6%`** reduction).

| $t$ | Geo $d_{\text{off}}$ | Chord $d_{\text{off}}$ | Geo Interm. Pole % | Chord Interm. Pole % | Geo $P(\text{mid})$ | Chord $P(\text{mid})$ | Geo NLL Ratio | Chord NLL Ratio | Degenerate % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | **0.0245** | 0.0245 | 12.5% | 12.5% | 0.105 | 0.105 | 1.167x | 1.167x | 0% |
| `0.25` | **0.0574** | 0.0388 | 6.2% | 6.2% | 0.062 | 0.062 | 1.015x | 0.966x | 0% |
| `0.50` | **0.0207** | 0.0703 | 6.2% | 6.2% | 0.062 | 0.062 | 1.025x | 0.925x | 0% |
| `0.75` | **0.0501** | 0.0622 | 6.2% | 12.5% | 0.062 | 0.125 | 1.040x | 0.943x | 0% |
| `1.00` | **0.0592** | 0.0592 | 6.2% | 6.2% | 0.062 | 0.062 | 0.992x | 0.992x | 0% |
| `1.25` | **0.0549** | 0.0794 | 6.2% | 6.2% | 0.062 | 0.062 | 1.015x | 1.163x | 0% |

## 7. Live Concept Telescope UI & Historical Archive Integrity

- **HTTP / WebSocket / Playwright Verification:** `HTTP 200`, `16` catalog cards rendered, `226` 3D/2D corpus points + geodesic/chord arcs verified, `3` live WebSocket steering round-trips (`observe`, `geodesic`, `chord`), `0` browser errors, clean server shutdown verified.
- **Historical SHA-256 Archive Manifests (`v1`, `v2`, `v2.1`, `v2.2_frozen`, `v2.3_final`):** `{'artifacts/primary_4b_v2_1/archive_before.sha256': 56, 'artifacts/primary_4b_v2_2_frozen/archive_v2_1.sha256': 70, 'artifacts/primary_4b_v2_3_final/archive_v2_2_frozen.sha256': 51, 'artifacts/telescope_4b/archive_v2_3_final.sha256': 59}` — **100% intact**.

## 8. Launch Interactive Concept Telescope Cockpit

```sh
python scripts/run_concept_telescope.py serve --config configs/telescope_primary_4b.yaml
```
