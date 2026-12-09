"""Grounded Gemini 4 Neon (Medium) Scientific Analyst Backend for the 3D Brain Imaging Observatory.

Provides:
  - Cached, zero-per-query-I/O loading of locked SHA-256 observatory bundles
    (`docs/brain-imaging/data/brain_imaging_bundle.json` and `docs/data/observatory_bundle.json`).
  - Complete 12-view mathematical & empirical reference guides (`VIEW_GUIDES`) covering
    every dedicated 3D WebGL2 stage (`01-undulating-manifold` .. `12-dark-continuum-synthesizer`).
  - Prompt construction for single-point, multi-point cohort, and whole-stage questions,
    including statistical contrasts against unselected background points and strict
    read-only / no-mutation analyst guardrails.
  - Safe non-shell subprocess execution of `/Users/scasella/.local/bin/agy --model gemini-4-neon-medium --effort medium`
    with NDJSON streaming, multi-turn `--conversation` UUID resumption, timeout watchdog,
    and clean subprocess termination on client abort.
"""

from __future__ import annotations

import functools
import json
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "gemini-4-neon-medium"
EFFORT_LEVEL = "medium"
MAX_BODY_BYTES = 512 * 1024  # 512 KB
MAX_QUESTION_CHARS = 4000
MAX_VERBATIM_POINTS = 45
DEFAULT_TIMEOUT_SECONDS = 120.0

UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def is_valid_uuid(value: Any) -> bool:
    """Return True iff `value` is a canonical RFC-4122-shaped UUID string."""
    return isinstance(value, str) and bool(UUID_RE.match(value.strip()))


def find_agy_binary() -> str | None:
    """Locate the local `agy` CLI binary without shell expansion."""
    found = shutil.which("agy")
    if found:
        return found
    fallback = Path("/Users/scasella/.local/bin/agy")
    if fallback.is_file():
        return str(fallback)
    return None


@functools.lru_cache(maxsize=4)
def get_cached_bundles(root_str: str = str(ROOT)) -> dict[str, Any]:
    """Load locked observatory JSON bundles once per process so queries do zero disk I/O."""
    root = Path(root_str)
    out: dict[str, Any] = {"brain_imaging": {}, "observatory": {}}
    bi_path = root / "docs" / "brain-imaging" / "data" / "brain_imaging_bundle.json"
    if bi_path.is_file():
        try:
            out["brain_imaging"] = json.loads(bi_path.read_text(encoding="utf-8"))
        except Exception:
            out["brain_imaging"] = {}
    obs_path = root / "docs" / "data" / "observatory_bundle.json"
    if obs_path.is_file():
        try:
            out["observatory"] = json.loads(obs_path.read_text(encoding="utf-8"))
        except Exception:
            out["observatory"] = {}
    return out


# ---------------------------------------------------------------------------
# Complete 12-View Mathematical & Empirical Reference Dictionary
# ---------------------------------------------------------------------------

VIEW_GUIDES: dict[str, dict[str, str]] = {
    "01-undulating-manifold": {
        "num": "01",
        "title": "The Undulating Reasoning Landscape (W10.1-L1 x W10.1-L2)",
        "dataset": (
            "Wave 10.1 Base Architectural Laws W10.1-L1 (depth participation ratio PR_96d & stable rank SR "
            "across 9 fractional depths z in [0.00..1.00] for Qwen3-4B, Granite-3.1-2B, Mamba-2.8B) crossed "
            "with W10.1-L2 (8 isotropic cross-species canonical modes after 85 human confounds erased) and "
            "real 4D GrassmannianBSF z4 vectors from 16 locked LEACE Gr(4,D) blocks (3,849 train + 1,568 val, "
            "featured Block 426 Truth/Safety 333 pts, Block 150 Risk-Action Tree 194 pts, Block 232 Cyclic Wheel 360 pts)."
        ),
        "geometry": (
            "X-axis = normalized network depth u in [0,1] (input z=0.00 -> mid-trunk expansion z=0.50 -> "
            "readout mouth z=1.00). Z-axis = W10.1-L2 cross-species 8D mode axis v in [0,1]. Surface height Y = "
            "coupled depth envelope (Qwen3 7.14x, Granite 9.18x, Mamba 5.66x mid-trunk PR expansion) modulated by "
            "8D mode correlations. Star beacons hover above crests at (u01 = clamp(0.5 + 1.15*z4[0]), "
            "v01 = clamp(0.5 + 1.15*z4[1]), y = surface + 0.18*|z4[2]|), colored by LEACE S^3 pole ID (P0 Amber, "
            "P1 Cyan, P2 Magenta, P3 Emerald). Ridge nodes mark exact 9x4 (W10.1-L1 depth x W10.1-L2 mode) intersections."
        ),
        "mechanistic_focus": (
            "Demonstrates why 1D token outputs & 2D benchmark lines miss the 5.7x-9.2x mid-trunk dimensional expansion "
            "and why distinct 4D Grassmannian pole basins (P0..P3) inhabit separated topological crests before readout contraction."
        ),
    },
    "02-double-shadow-collapse": {
        "num": "02",
        "title": "The Double 2D Compression Bottleneck",
        "dataset": (
            "Wave 10.1-L1 9-station depth trajectories (PR_96d and SR for Qwen3-4B 7.14x, Granite-3.1-2B 9.18x, "
            "Mamba-2.8B 5.66x) projected upward onto an upper 2D crossover curve plane via continuous Compression comp in [0,1]."
        ),
        "geometry": (
            "Lower undulating 3D manifold (x=depth z, z=cross-species mode, y=3D volume) collapses linearly with "
            "comp -> 1.0 onto the upper 2D L-axis shadow plane (zPlane=-0.18). Selectable points include 2D upper-plane "
            "stations for each species, lower 3D manifold crests, and vertical projection ray-curtain stations measuring "
            "exact vertical span lost under 2D projection."
        ),
        "mechanistic_focus": (
            "Explains the Double 2D Compression Bottleneck & 2D Crossover Illusions: models that tie or invert on a 2D "
            "scalar plot occupy dramatically separated internal geometries in 3D/high-D."
        ),
    },
    "03-grassmannian-4d-cloud": {
        "num": "03",
        "title": "4D Grassmannian Fiber Cloud & S^3 Pole Collapse",
        "dataset": (
            "All 16 locked 4D GrassmannianBSF LEACE quotient blocks (3,849 real z4 vectors + 1,568 held-out val vectors): "
            "Block 426 Truth & Safety Boundary (333 pts), Block 150 Risk-Action Decision Tree (194 pts), "
            "Block 232 Cyclic Wheel Manifold (360 pts), Block 499 Rank-1 Branching Tree, Block 462 Rank-2 Branching Tree, etc."
        ),
        "geometry": (
            "Each 4D vector z4 = [x0, y0, z0, w0] is rotated by orthogonal SO(4) Givens planes (x,w) by degXW and "
            "(y,z) by degYZ, projected to 3D with optional 1D shadow collapse comp in [0,1]: "
            "px = (rx + 0.28*rw)*1.85, py = ry*(1-0.94*comp)*1.85 + 0.21*comp*px, pz = rz*(1-0.94*comp)*1.85. "
            "Pole centroids P0 (Amber), P1 (Cyan), P2 (Magenta), P3 (Emerald) anchor S^3 basins; mean pairwise pixel "
            "separation collapses when comp -> 1.0."
        ),
        "mechanistic_focus": (
            "Shows that true conceptual clusters live on 4D/S^3 spheres with 4 distinct poles (e.g., truth/safety boundaries "
            "or risk-action trees) that collide catastrophically onto a single line when compressed to 1D/2D."
        ),
    },
    "04-mri-eval-gyro-gantry": {
        "num": "04",
        "title": "6-Pulse Gyroscopic Tomographic Gantry & Clifford Torus",
        "dataset": (
            "Hardened live Apple M4 Pro MRI-Eval benchmark (< 30s scan, 0 autoregressive generate calls, < 5 GiB peak Metal): "
            "Track B1 (6 regimes on Qwen3-4B: none, kv-4bit-so4, kv-4bit-norotor, iso-2p5-so4-midtrunk, iso-2p5-so4-edge, "
            "iso-2p5-naive-norotor at exact delta_bytes=0 iso-byte parity) and Track B2 (Cross-substrate Qwen3-4B 36 Attn vs "
            "Granite-4.0-H-Micro 36 Mamba-2 + 4 Attn, intact and mid-attention W=32 clamped)."
        ),
        "geometry": (
            "Outer cyan torus is sculpted by Model A's 6 normalized MRI-Eval pulses; inner tilted amber torus by Model B's "
            "6 pulses; six tilted SO(3) gyroscopic gimbals encode Pulse 1 (T1 Depth Envelope), Pulse 2 (FLAIR Quotient World, "
            "Gate #6 pair-disjoint), Pulse 3 (DTI Schur Leverage & Crest Factor), Pulse 4 (MRA Berry Holonomy z_swap), "
            "Pulse 5 (Angiography Step-Corruption NLL Sensitivity), Pulse 6 (TMS Causal & S2 HS-BPB). Floating upper-left "
            "glass grid shows the 2D Benchmark Shadow Crossover where 1D S0 boilerplate BPB gives a false tie/inversion."
        ),
        "mechanistic_focus": (
            "At exact delta_bytes=0, iso-2p5-naive-norotor beats iso-2p5-so4-midtrunk on 1D boilerplate S0 BPB while collapsing "
            "7x on unseen greedy reasoning. In Track B2, Granite-4.0-H's 4 interleaved full-attention layers rescue Berry "
            "hysteresis while its 36 Mamba-2 layers survive mid-attention window clamping."
        ),
    },
    "05-spectral-pulse-landscape": {
        "num": "05",
        "title": "3D Multi-Pulse Spectral Ridge & Holdout Predictor Landscape",
        "dataset": (
            "N=36 unseen multi-step holdout validation across all 6 live M4 Pro Track B1 regimes. MRI-Eval Composite Health "
            "predicts holdout choice accuracy at Pearson r = 0.991 (p = 0.0001), untuned Pulse 5 Step-Corruption Sensitivity "
            "at r = 0.969, and Pulse 6 S2 High-Holonomy BPB at high significance, whereas 1D All-Token BPB and 1D S0 Boilerplate "
            "BPB fail statistical significance (NS)."
        ),
        "geometry": (
            "Front twin volumetric glass pillars compare Model A (Cyan) vs Model B (Amber) across 4 key metrics (or in "
            "`matrix_6` mode, a 6-regime x 6-pulse continuous spectral elevation surface). Mid-ground back rail plots the "
            "6-pulse normalized spectral wave curtain. Elevated rear ribbon plots N=36 holdout Pearson |r| predictors."
        ),
        "mechanistic_focus": (
            "Quantifies why multi-pulse internal tomography predicts unseen multi-step reasoning accuracy far more accurately "
            "than 1D perplexity or boilerplate S0 bits-per-byte."
        ),
    },
    "06-shortcut-angiography-crystals": {
        "num": "06",
        "title": "Twin Crystalline Icosahedra: True Manifold vs. Surface Shortcut",
        "dataset": (
            "Gate S0 Arithmetic Hygiene (25/70 = 35.7% of positive pass@1 traces contain corrupted LHS != RHS arithmetic), "
            "Live-GeoKV Pilot (candidly FALSIFIED_KILL_CRITERION_TRIGGERED: Arm1 Static P5 16.7% vs Arm3a Live GeoKV 10.0%, "
            "6.7% sound), Gate #5 Brownian 1/sqrt(m-1) + LEACE scaling (collapsing Parkinson verbosity bias from 94.4% raw / "
            "naive 1/(m-1) inversion -> 42.6% neutral while preserving 72.2% mid-search OPTIMA vs 47.3% TF-IDF), "
            "System Atlas v1.1 LEACE varnish erasure (Parkinson's A executive-authority placebo 95.31% -> 56.25% p=0.38 NS, "
            "preserving 80.47% unseen engineering OPTIMA), and live M4 Pro Pulse 5 step-corruption angiography bars."
        ),
        "geometry": (
            "Left crystal (x = -1.16): three luminous internal manifold toroids (Upper L12-L16, Central Mid-Trunk L18-L24, "
            "Lower Readout L26-L32) + helical internal circulation filaments. Right crystal (x = +1.16): hollow cold interior "
            "bypassed by exterior amber surface-shortcut lightning arcs that quench progressively across Stages 0->3."
        ),
        "mechanistic_focus": (
            "Distinguishes genuine deep mid-trunk reasoning from hollow surface shortcuts, lucky arithmetic guesses, O(m^2) "
            "verbosity inflation, and authoritative prose varnish."
        ),
    },
    "07-so4-hopf-geodesic-bridge": {
        "num": "07",
        "title": "S^3 Hopf Fibration & SO(4) Givens Geodesic Bridge",
        "dataset": (
            "495 multi-dimensional Grassmannian blocks mined in Qwen3-4B; locked steering sweeps Suite 1 (Block 426 Truth & "
            "Safety, -32.2% midpoint off-manifold drift reduction) and Suite 2 (Block 150 Risk-Action Decision Tree, -70.6% "
            "midpoint drift reduction); plus Platonic White-Box 10-weight consensus law (461x compression over 4,608-D teacher, "
            "100.0% recovery, zero-shot Qwen3->Granite transfer 59.57%, +14.12 pp over non-Platonic) and carrier-fog opening "
            "(~0.995 raw cosine -> quotient separation)."
        ),
        "geometry": (
            "Stereographic Clifford torus shell with helical Hopf streamlines surrounding a crimson Dead Origin Void at (0,0,0). "
            "Pole A (Amber, t=0) and Pole B (Cyan, t=1) are connected by an incandescent cyan SO(4) geodesic ribbon riding the "
            "manifold shell vs. a dashed crimson 1D Euclidean chord plunging straight through the low-density Origin Void. "
            "Selectable checkpoints along both paths report exact measured d_off(t) and NLL ratios."
        ),
        "mechanistic_focus": (
            "Demonstrates why linear 1D vector addition/interpolation falls off the representational manifold into a high-NLL "
            "void, whereas orthogonal SO(4) Givens transport stays on-manifold and enables cross-species Platonic transfer."
        ),
    },
    "08-gate1-hollow-donut-null": {
        "num": "08",
        "title": "Gate #1 Conditional chi^2_d Null: Fake Clifford Torus",
        "dataset": (
            "Gate #1 audit across 128 blocks in CellGemma-E4B (42L, 19,881 HGNC genes) and Qwen3-4B: naive Top-K norm "
            "truncation yields 120/128 false CellGemma tori (FDR<0.05) which collapse to 0/128 under the exact conditional "
            "chi_d survival null! By contrast, unconditional W10.1-L4 2D+2D Abelian torus survives cleanly at z = +3.729 "
            "(with 0 Top-K truncation and Gate #6 R^2 = 0.0000)."
        ),
        "geometry": (
            "3D cutaway cloud of d-dimensional isotropic Gaussian samples with radial norm R ~ chi_d, mode at sqrt(d-1), "
            "and glowing amber cutoff ring at r_cut = chiQuantile(TopK, d). Points inside r_cut become extinguished ghost "
            "particles, carving a fake hollow donut hole. Rear wall plots the exact analytic chi_d PDF f(r) split at r_cut."
        ),
        "mechanistic_focus": (
            "Exposes the Top-K radial-truncation topological mirage: selecting high-norm tokens from pure Gaussian noise "
            "mechanically creates a hollow shell/torus due to chi_d concentration, requiring conditional-null falsification."
        ),
    },
    "09-uncollapsed-sideband-chamber": {
        "num": "09",
        "title": "Uncollapsed Sideband, Holonomy Vortex & 16D RK4",
        "dataset": (
            "Three synchronized sideband telemetry planes: (1) `depth` Mind vs. Mouth & Curvature Kink (Qwen3 36 layers: "
            "deconfounded L20 Mind epistemic peak 0.6894 vs L33 Mouth somatotopy readout collapse 0.1278; geodesic curvature "
            "kink x* = 0.9206 with 3.90x peak ratio); (2) `horizon` Online OPTIMA Early-Abort Pareto across prefix horizons "
            "tau in {0.25, 0.50, 0.75, 1.00} (P5 Platonic Bivector Kink Guard peaks at mid-search vorticity tau=0.50, 72.2% "
            "both-completed vs 47.3% TF-IDF, saving tokens via early abort); (3) `rk4` 240-episode (60 unseen) 16D RK4 "
            "closed-loop crisis tournament (P5 LEACE + State-Dependent Bilinear M_ctx: 93.33% Top-1 stabilization, 6.67% "
            "backfire, AUROC vs P3 Context-Free 1D Marginal: 36.67% stab / 63.33% iatrogenic backfire at Michaud reserve cliff)."
        ),
        "geometry": (
            "Isometric glass chamber with 18-tile token stream floor track and sliding translucent laser playhead slice at p. "
            "In `depth`, three Z-ridges trace Rear Magenta Curvature Kink, Center Cyan Mind (L0..L35), Front Amber Mouth. "
            "In `horizon`, a 5-arm holonomy vortex centers at tau=0.50 with 4 policy Pareto curves. In `rk4`, safe cyan P5 "
            "trajectories lift onto the stabilized terrace while crimson P3 trajectories plunge over the reserve cliff."
        ),
        "mechanistic_focus": (
            "Proves internal manifold telemetry detects epistemic crisis, reasoning curvature kinks, and unstable control "
            "regimes well before the readout head emits surface text, enabling early abort and state-dependent stabilization."
        ),
    },
    "10-grassmannian-keystone-arches": {
        "num": "10",
        "title": "Twin 3D Keystone Arches: Live Rank-2 Schur Solver",
        "dataset": (
            "Exact live browser Rank-2 Schur ridge-leverage algebra l_i = z_i^T (Z^T Z + lambda I)^(-1) z_i after Rank-2 "
            "positional carrier removal, modeling noisy repository+CI KV caches with k redundant boilerplate clones (1D cosine "
            "0.92), 4 orthogonal anchors, and 1 quiet orthogonal missing-link keystone (1D score 0.38)."
        ),
        "geometry": (
            "Left Arch (x = -0.70): 1D Cosine/Attention Top-B selection; orange stacked clone slabs flood the budget and "
            "evict the keystone once k >= B, fracturing the arch crown into crimson debris. Right Arch (x = +0.70): Rank-2 "
            "Schur leverage splits k redundant clones by 1/k (fanned attenuated petals), retains the 4 magenta orthogonal "
            "anchor pillars, and locks the incandescent cyan-gold keystone prism into the intact arch crown."
        ),
        "mechanistic_focus": (
            "Explains mathematically why 1D attention/cosine Top-K eviction (e.g., SnapKV) suffers catastrophic long-context "
            "amnesia under repetitive logs, whereas Gram-matrix ridge leverage protects orthogonal missing-link tokens."
        ),
    },
    "11-long-context-128k-ribbons": {
        "num": "11",
        "title": "3D 16K-128K Long-Context Recall Elevation Landscape (MLX-GTKV v1.3)",
        "dataset": (
            "Apple M4 Pro MLX-GTKV v1.3 noisy repo+CI stream benchmark across 5 context lengths (16K, 32K, 64K, 96K, 128K): "
            "MLX-GTKV 4D-Parity (SO(4) R_64 + Rank-2 Schur, 575.9 MiB, 80.0% @128K, 82.67% overall), MLX-GTKV 4D-Ultra "
            "(162.0 MiB, 113.8x compression vs 18.4 GiB FP16, 66.67% @128K), SnapKV 4-bit NoRotor (575.9 MiB, 0.0% @128K; "
            "SO(4) rotor cuts 16K KL dramatically and lowers L0 Key crest factor & quant MSE), and 16-bit SnapKV (576 MiB, 0.0% @128K). "
            "Also paired with Quotient Atlas zero-jargon cross-domain twin retrieval (76.56% Top-1 / 89.84% Top-3)."
        ),
        "geometry": (
            "X-axis = context length 16K..128K; Y-axis = recall accuracy 0%..100%; Z-axis = policy track (uniform or "
            "memory-Pareto depth bringing 162 MiB Ultra forward). Sliding cyan glass horizon slice intersects all 4 policy "
            "ribbons; all 20 (4 policies x 5 lengths) measured checkpoints plus slice intersections are selectable."
        ),
        "mechanistic_focus": (
            "Demonstrates that combining SO(4) block-rotor smoothing (eliminating outlier crest spikes for 4-bit KV quant) "
            "with Rank-2 Schur leverage (preventing clone crowding) rescues 128K recall from 0% to 66.7%-80.0%."
        ),
    },
    "12-dark-continuum-synthesizer": {
        "num": "12",
        "title": "Optical Erasure Plane & 8D Dark Continuum Mandala",
        "dataset": (
            "Wave 10.1-L2 P_human^perp 85-confound orthogonal erasure cascade (48 domain/TF-IDF lexical axes + 18 Meadows "
            "systems archetypes + 19 BPE/norm/NLL artifacts) across Qwen3-4B, Granite-3.1-2B, and Mamba-2.8B: Granite's "
            "spurious raw BPE torus collapses from z = +6.27 (Gate #6 R^2 = 0.3697) to z = +0.06, while the 3-species "
            "8D Dark Continuum holds isotropic PR = 7.7562 / 8.00, field entropy H_12 = 0.9991, Gate #6 nonlinear R^2 = 0.0000, "
            "and W10.1-L4 unconditional 2D+2D Abelian torus z = +3.729. Candid Wave 11 (0/7 Hopf SU(2)) and Wave 11.1 "
            "cleanroom 12D (0/3, Gate #8 z: +11.55 -> +0.12) falsifications bound the true geometry."
        ),
        "geometry": (
            "Left half: 3D confound solids (Lexical Cube, Archetype Cone, BPE Grid) fade as the frosted cyan optical erasure "
            "plane sweeps across 0..85 erased confounds. Right half: radiant 8-lobed Dark Continuum mandala at x=0.56 with "
            "8 canonical mode nodes connected by a 28-chord lattice, 3 volumetric species alignment beams (Mamba Amber, "
            "Granite Magenta, Qwen3 Cyan), and Granite's rose-amber outer BPE halo dissolving cleanly from Stage 0 to Stage 3."
        ),
        "mechanistic_focus": (
            "Shows that after rigorous nonlinear deconfounding (Gate #6 R^2=0.0000), three architecturally distinct neural "
            "species still converge on an isotropic 8D continuum invisible to human lexical categories or 3D projections."
        ),
    },
}


def _summarize_bundle_anchors(bundles: dict[str, Any], view_slug: str) -> str:
    """Extract concise locked empirical numbers relevant to `view_slug` directly from the cached JSON bundle."""
    bi = bundles.get("brain_imaging") or {}
    meta = bi.get("meta") or {}
    lines: list[str] = []
    if meta:
        lines.append(
            f"- Locked Archive Provenance: SDK v{meta.get('sdk_version', '6.0.0')}, "
            f"{meta.get('manifests_verified', 37)} SHA-256 manifests ({meta.get('files_verified', 282)} files, 0 mismatches), "
            f"tier={meta.get('tier', 'public')}."
        )

    ch0 = bi.get("ch0") or {}
    ch1 = bi.get("ch1") or {}
    ch2 = bi.get("ch2") or {}
    ch3 = bi.get("ch3") or {}
    ch4 = bi.get("ch4") or {}
    ch5 = bi.get("ch5") or {}
    ch6 = bi.get("ch6") or {}

    if view_slug in ("01-undulating-manifold", "02-double-shadow-collapse", "03-grassmannian-4d-cloud"):
        sp = (ch0.get("w10_1_l1") or {}).get("species") or {}
        if sp:
            q, g, m = sp.get("qwen3", {}), sp.get("granite", {}), sp.get("mamba", {})
            lines.append(
                f"- W10.1-L1 Mid-Trunk Expansion: Qwen3 {q.get('expansion_factor')}x "
                f"(PR {q.get('pr_expansion')}), Granite {g.get('expansion_factor')}x "
                f"(PR {g.get('pr_expansion')}), Mamba {m.get('expansion_factor')}x "
                f"(PR {m.get('pr_expansion')})."
            )
        lines.append(
            f"- 4D Grassmannian Blocks: {ch0.get('n_blocks_total', 16)} locked blocks, "
            f"{ch0.get('n_z4_vectors_total', 3849)} train z4 vectors, {ch0.get('n_val_vectors_total', 1568)} val vectors."
        )
        dc = ch6.get("dark_continuum") or {}
        if dc:
            lines.append(
                f"- W10.1-L2 8D Continuum: PR={dc.get('pr_8d')}/8.00, H_12={dc.get('h_12_entropy')}, "
                f"Gate #6 R^2={dc.get('gate6_max_r2')}."
            )
    elif view_slug in ("04-mri-eval-gyro-gantry", "05-spectral-pulse-landscape"):
        b1 = ch1.get("track_b1") or {}
        pc = b1.get("predictive_correlations") or {}
        if pc:
            comp_r = (pc.get("mri_composite_health_index") or {}).get("vs_holdout_choice_acc") or {}
            p5_r = (pc.get("pulse5_step_corruption_sensitivity") or {}).get("vs_holdout_choice_acc") or {}
            s0_r = (pc.get("1d_bpb_s0_boilerplate_neg") or {}).get("vs_holdout_choice_acc") or {}
            lines.append(
                f"- Track B1 Holdout Correlations (N=36): MRI Composite r={comp_r.get('pearson_r')} (p={comp_r.get('pearson_p')}), "
                f"Pulse 5 StepSens r={p5_r.get('pearson_r')}, 1D S0 BPB r={s0_r.get('pearson_r')} (NS)."
            )
        ho = b1.get("holdout") or {}
        tomos = b1.get("tomograms") or {}
        for rk in ("none", "iso-2p5-so4-midtrunk", "iso-2p5-naive-norotor", "kv-4bit-so4", "kv-4bit-norotor"):
            if rk in ho and rk in tomos:
                lines.append(
                    f"- Regime `{rk}`: choice_acc={ho[rk].get('choice_accuracy')}, "
                    f"greedy_acc={ho[rk].get('greedy_accuracy')}, "
                    f"MRI_health={tomos[rk]['composite'].get('overall_health_index')}, "
                    f"P5_step_sens={tomos[rk]['pulse5'].get('step_corruption_nll_sensitivity')}, "
                    f"S0_bpb={tomos[rk]['pulse6'].get('bpb_s0_boilerplate')}, "
                    f"S2_bpb={tomos[rk]['pulse6'].get('bpb_s2_high_holonomy')}."
                )
    elif view_slug == "06-shortcut-angiography-crystals":
        gs0 = ch2.get("gate_s0") or {}
        g5 = ch2.get("gate5_scaling") or {}
        pp = ch2.get("parkinsons_placebo") or {}
        lines.append(
            f"- Gate S0: {gs0.get('arithmetic_poisoned')}/{gs0.get('positive_total')} "
            f"({gs0.get('poisoned_pct')}%) arithmetic-poisoned positives; Live Pilot verdict={(ch2.get('live_pilot') or {}).get('verdict')}."
        )
        lines.append(
            f"- Gate #5 Brownian: raw O(m^2) {g5.get('raw_allpairs_wr')} -> clean LEACE {g5.get('brownian_leace_wr')}; "
            f"TF-IDF within-OPTIMA {g5.get('tfidf_within_optima_wr')} vs mid-search tau=0.50 {g5.get('platonic_p50_optima_wr')} "
            f"(both-completed {g5.get('platonic_p50_both_completed_wr')})."
        )
        lines.append(
            f"- LEACE Varnish Erasure: Parkinson's A {pp.get('v1_unconditional_wr')} -> {pp.get('v11_varnish_free_wr')} (NS); "
            f"unseen OPTIMA Eng {pp.get('v11_optima_engineering_wr')}, SW {pp.get('v11_optima_software_wr')}, Grid {pp.get('v11_optima_powergrid_wr')}."
        )
    elif view_slug in ("07-so4-hopf-geodesic-bridge", "08-gate1-hollow-donut-null"):
        pl = ch3.get("platonic_law") or {}
        g1 = ch3.get("gate1_clifford") or {}
        tb = ch6.get("torus_and_bpe_trap") or {}
        lines.append(
            f"- Platonic White-Box Law: {pl.get('n_weights_whitebox')} weights ({pl.get('compression_ratio_x')}x vs 4608-D), "
            f"{pl.get('recovery_pct')}% recovery, zero-shot Q->G {pl.get('zeroshot_q2g_wr')} (+{pl.get('zeroshot_q2g_lift_pp')} pp)."
        )
        lines.append(
            f"- Gate #1 Audit (128 blocks): CellGemma {g1.get('cellgemma_naive_fdr05')} -> {g1.get('cellgemma_cond_fdr05')}; "
            f"Qwen3 {g1.get('qwen_naive_fdr05')} -> {g1.get('qwen_cond_fdr05')}; "
            f"Unconditional W10.1-L4 2D+2D Abelian Torus z=+{tb.get('tier1_qgm_z')}."
        )
    elif view_slug == "09-uncollapsed-sideband-chamber":
        mm = ch4.get("mind_vs_mouth") or {}
        kn = ch4.get("kink") or {}
        rk = ch4.get("rk4_tournament") or {}
        lines.append(
            f"- Mind vs Mouth: L20 Mind={mm.get('epi_l20_agreement')} vs L33 Mouth={mm.get('body_l33_agreement')}; "
            f"Kink x*={kn.get('x_star')} ({kn.get('peak_ratio')}x)."
        )
        pols = rk.get("policies") or []
        if len(pols) >= 4:
            lines.append(
                f"- 16D RK4 (N={rk.get('n_unseen')} unseen/{rk.get('n_episodes_total')} total): "
                f"P5 stab={pols[0].get('stab_rate')} / backfire={pols[0].get('backfire_rate')} (AUROC {pols[0].get('auroc')}) vs "
                f"P3 stab={pols[3].get('stab_rate')} / backfire={pols[3].get('backfire_rate')}."
            )
    elif view_slug in ("10-grassmannian-keystone-arches", "11-long-context-128k-ribbons"):
        kvp = ch5.get("kv_policies") or []
        for pol in kvp[:4]:
            lines.append(
                f"- KV Policy `{pol.get('label')}`: @128K={pol.get('acc_128k')}, overall={pol.get('overall_accuracy')}, "
                f"cap={pol.get('cap_mib')} MiB, by_length(16K..128K)={pol.get('by_length')}."
            )
        qa = ch5.get("quotient_atlas") or {}
        lines.append(
            f"- Quotient Atlas Zero-Jargon Twin Retrieval: Top-1={qa.get('top1_quotient_consensus')}, "
            f"Top-3={qa.get('top3_quotient_consensus')} (vs TF-IDF {qa.get('top1_tfidf')})."
        )
    elif view_slug == "12-dark-continuum-synthesizer":
        dc = ch6.get("dark_continuum") or {}
        tb = ch6.get("torus_and_bpe_trap") or {}
        w11 = ch6.get("wave11_falsifications") or {}
        lines.append(
            f"- 8D Dark Continuum ({dc.get('n_confounds_erased', 85)} confounds erased): PR={dc.get('pr_8d')}/8.00, "
            f"SR={dc.get('sr_8d')}, H_12={dc.get('h_12_entropy')}, Gate #6 R^2={dc.get('gate6_max_r2')}."
        )
        pairs = dc.get("pairs") or {}
        for pk, pv in pairs.items():
            lines.append(f"  - Pair `{pk}`: mean_r={pv.get('mean_r')}, z_perm=+{pv.get('z_perm')}, per_mode_r={pv.get('per_mode_r')}")
        lines.append(
            f"- Granite BPE Mirage: raw z=+{tb.get('granite_raw_bpe_z')} (G6 R^2={tb.get('granite_raw_bpe_g6')}) -> "
            f"clean z=+{tb.get('granite_clean_z')}; Cleanroom 12D Gate #8 z: +{w11.get('tagged_gate8_z')} -> +{w11.get('cleanroom_gate8_z')}."
        )

    return "\n".join(lines)


def _format_selection_block(context: dict[str, Any]) -> str:
    """Format the active view state, highlighted point(s), cohort telemetry, and background contrast."""
    view_slug = str(context.get("viewSlug") or "unknown")
    view_num = str(context.get("viewNum") or "")
    view_title = str(context.get("viewTitle") or view_slug)
    chapter_tag = str(context.get("chapterTag") or "")
    stage_state = context.get("stageState") or {}
    stage_metrics = context.get("stageMetrics") or []
    total_probes = int(context.get("totalProbesInView") or 0)
    selected_points = context.get("selectedPoints") or []
    selected_count = int(context.get("selectedCount") or len(selected_points))
    cohort = context.get("cohortSummary") or {}
    unselected = context.get("unselectedSummary") or {}

    parts: list[str] = [
        f"Active View: View {view_num} · {view_title} (`{view_slug}`)",
    ]
    if chapter_tag:
        parts.append(f"Chapter Tag: {chapter_tag}")
    if stage_state:
        parts.append(f"Active Stage Parameters: {json.dumps(stage_state, sort_keys=True)}")
    if stage_metrics:
        m_str = "; ".join(f"{m.get('label', '')}: {m.get('value', '')}" for m in stage_metrics[:8])
        parts.append(f"Live Stage Telemetry Cards: {m_str}")

    parts.append(
        f"Point Selection Status: {selected_count} highlighted point(s) out of {total_probes} selectable 3D points in this view."
    )

    if selected_count == 0:
        parts.append("Mode: Whole-stage analysis (no individual points highlighted yet).")
        if unselected:
            parts.append(f"Full-View Population Summary: {json.dumps(unselected, sort_keys=True)}")
        return "\n".join(parts)

    if cohort:
        parts.append("\n### Highlighted Selection Cohort Statistics")
        if cohort.get("groups"):
            parts.append(f"- Group / Category Breakdown: {json.dumps(cohort['groups'], sort_keys=True)}")
        if cohort.get("centroid3D") is not None:
            parts.append(
                f"- 3D Manifold Centroid: {cohort['centroid3D']} | RMS Spread (sigma_3D): {cohort.get('rmsSpread3D')}"
            )
        if cohort.get("numericMetrics"):
            parts.append(
                f"- Highlighted Numeric Telemetry (mean / min / max): {json.dumps(cohort['numericMetrics'], sort_keys=True)}"
            )
        if cohort.get("percentilesVsView"):
            parts.append(
                f"- Percentile Ranks vs. Full View Population: {json.dumps(cohort['percentilesVsView'], sort_keys=True)}"
            )
        if cohort.get("nearestUnselected"):
            parts.append(
                f"- Nearest Unselected Neighbors in 3D: {json.dumps(cohort['nearestUnselected'], sort_keys=True)}"
            )

    if unselected:
        parts.append("\n### Unselected Background Population (for Contrast)")
        parts.append(json.dumps(unselected, sort_keys=True))

    # Verbatim point telemetry (capped cleanly at MAX_VERBATIM_POINTS)
    shown = selected_points[:MAX_VERBATIM_POINTS]
    parts.append(
        f"\n### Highlighted Point Telemetry ({len(shown)} of {selected_count} shown verbatim):"
    )
    for idx, pt in enumerate(shown, start=1):
        pid = pt.get("id", f"pt_{idx}")
        lbl = pt.get("label", "Point")
        grp = pt.get("group", "")
        badge = pt.get("badge", "")
        xyz = pt.get("xyz")
        details = pt.get("details") or {}
        if isinstance(details, list):
            det_str = "; ".join(f"{d.get('k', '')}={d.get('v', '')}" for d in details)
        elif isinstance(details, dict):
            det_str = "; ".join(f"{k}={v}" for k, v in details.items())
        else:
            det_str = str(details)
        xyz_str = (
            f"({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})"
            if isinstance(xyz, (list, tuple)) and len(xyz) == 3
            else str(xyz)
        )
        line = f"{idx}. [{pid}] {lbl}"
        if grp:
            line += f" | group={grp}"
        if badge:
            line += f" | {badge}"
        line += f" | xyz={xyz_str}"
        if det_str:
            line += f" | {det_str}"
        parts.append(line)

    if selected_count > len(shown):
        parts.append(
            f"... ({selected_count - len(shown)} additional highlighted points summarized in Cohort Statistics above)."
        )

    return "\n".join(parts)


def build_analyst_prompt(
    question: str,
    context: dict[str, Any],
    *,
    is_followup: bool = False,
    root: Path | str = ROOT,
) -> str:
    """Build a crisp, deeply grounded scientific prompt for `gemini-4-neon-medium`."""
    clean_q = str(question or "").strip()[:MAX_QUESTION_CHARS]
    ctx = context if isinstance(context, dict) else {}
    view_slug = str(ctx.get("viewSlug") or "01-undulating-manifold")
    guide = VIEW_GUIDES.get(view_slug) or VIEW_GUIDES["01-undulating-manifold"]
    bundles = get_cached_bundles(str(root))

    if is_followup:
        selection_changed = bool(ctx.get("selectionChanged", True))
        if selection_changed:
            sel_block = _format_selection_block(ctx)
            return (
                "[FOLLOW-UP TURN · UPDATED POINT SELECTION / VIEW CONTEXT]\n"
                "Remember: remain strictly read-only (do NOT edit files or run mutating commands) and answer "
                "directly from the telemetry below and prior context in warm, crystal-clear, jargon-free everyday English "
                "(no math equations or academic acronyms unless the user explicitly asks for them).\n\n"
                f"{sel_block}\n\n"
                f"### User Follow-Up Question\n{clean_q}\n"
            )
        return (
            f"[FOLLOW-UP TURN · Active View: `{view_slug}` · "
            f"Highlighted Points: {int(ctx.get('selectedCount') or 0)} (unchanged)]\n"
            "Remember: remain strictly read-only, stay faithful to the exact measured numbers in the dossier, "
            "and write in warm, everyday plain English with zero unexplained technical jargon.\n\n"
            f"### User Follow-Up Question\n{clean_q}\n"
        )

    anchors = _summarize_bundle_anchors(bundles, view_slug)
    sel_block = _format_selection_block(ctx)

    return f"""# Role & Operating Instructions
You are a warm, crystal-clear **AI Visual Guide** embedded inside the interactive 3D **"Inside an AI's Mind"** observatory (like a great science-museum guide or NYT/Quanta explainer).

Follow these rules strictly:
1. **PLAIN EVERYDAY ENGLISH FIRST:** Write for an intelligent, curious everyday reader with zero background in AI, math, physics, or coding. Translate every technical concept from the dossier below into concrete everyday words and analogies (e.g., say "thinking width" instead of "participation ratio", "how closely two AIs agree" instead of "canonical correlation", "curved safe path" instead of "SO(4) geodesic", "copy-paste clutter" instead of "collinear tokens", "empty dead zone" instead of "origin void", "word-chopping quirk" instead of "BPE artifact", "surface style filter" instead of "LEACE"). Never drop unexplained math symbols, equations, or academic jargon (`manifold`, `Grassmannian`, `holonomy`, `bivector`, `somatotopy`, `chi-squared`, `NLL`, `BPB`, `Schur`, `RK4`, `LEACE`, `W10.1`, etc.) unless the user explicitly asks for the technical math!
2. **STAY 100% TRUTHFUL TO THE REAL NUMBERS:** Ground EVERY explanation in the exact measured telemetry of the user's highlighted point(s), the active view controls, and the verified dossier below. Quote real percentages, ratios, group names, and clear plain-English comparisons against the unselected points whenever points are highlighted.
3. **CRISP, SCANNABLE STRUCTURE:** Use clean Markdown with short friendly headings, bold key takeaways, brief bullet points, and compact comparison tables when contrasting a highlighted group against the rest of the picture. Keep answers focused, lively, and easy to skim.
4. **STRICT READ-ONLY & FAST-RESPONSE RULE:** Do NOT edit, write, create, delete, or run any mutating commands in the workspace. Answer directly from this comprehensive dossier and telemetry so your response returns quickly (~3–6s). Only call a read-only file tool if the user explicitly asks about source implementation details absent from this dossier.

# Core Observatory Thesis & Project Identity
- **Double 2D Compression Bottleneck:** Neural networks compute across thousands of coupled nonlinear dimensions, collapse once into a 1D text token stream through the readout mouth, and are compressed a second time into 2D scalar benchmark plots—creating **2D Crossover Illusions** where distinct or broken internal geometries tie or invert true reasoning.
- **Models & Substrates Imaged (37 locked SHA-256 archives, 0 mismatches):** Frozen `Qwen3-4B` (36 GQA Attn layers), `Granite-3.1-2B` (dense Attn), `Granite-4.0-H-Micro/Small` (36 Mamba-2 + 4 interleaved full-attention hybrid), `Mamba-2.8B` (pure SSM), and `CellGemma-E4B` (42 layers, 19,881 HGNC human genes).
- **9-Gate Conditional-Null Falsification Discipline:** Every claimed manifold law must survive exact conditional nulls (Gate #1 Top-K chi_d hollow-donut null, Gate #2 isotropic skew null, Gate #3 3-regime order-asymmetry triad, Gate #4 trans-chromosomal GLS, Gate #5 Brownian 1/sqrt(m-1) bivector step scaling, Gate #6 out-of-fold GBDT/RBF nonlinear nuisance R^2 = 0.0000, Gate #7 candid Hopf SU(2) rejection, Gate #8 candid cleanroom 12D tag-artifact rejection, Gate #9 candid Live-GeoKV pilot kill-criterion rejection).

# Active View Mathematical & Empirical Guide ({guide['num']} · {guide['title']})
- **Locked Dataset & Tensors:** {guide['dataset']}
- **3D Coordinate & Visual Encoding:** {guide['geometry']}
- **Mechanistic Significance:** {guide['mechanistic_focus']}

## Locked Quantitative Anchors From Observatory Bundle
{anchors}

# Live Interactive Stage & User Selection Telemetry
{sel_block}

# User Question
{clean_q}
"""


def build_agy_command(
    agy_bin: str,
    prompt_text: str,
    conversation_id: str | None = None,
) -> list[str]:
    """Construct the safe non-shell `agy` CLI argument list pinned to `gemini-4-neon-medium`."""
    cmd = [
        agy_bin,
        "--model",
        MODEL_ID,
        "--effort",
        EFFORT_LEVEL,
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--output-format",
        "stream-json",
        "--print",
        prompt_text,
    ]
    if conversation_id and is_valid_uuid(conversation_id):
        cmd[1:1] = ["--conversation", conversation_id.strip()]
    return cmd


def _terminate_process(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=2.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
    except Exception:
        pass


def stream_neon_query(
    question: str,
    context: dict[str, Any],
    *,
    conversation_id: str | None = None,
    root: Path | str = ROOT,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> Iterator[dict[str, Any]]:
    """Invoke `agy --model gemini-4-neon-medium --effort medium` and yield clean NDJSON event dicts."""
    clean_q = str(question or "").strip()
    if not clean_q:
        yield {"type": "error", "ok": False, "error": "Question must not be empty."}
        return

    conv_in: str | None = None
    if conversation_id:
        if not is_valid_uuid(conversation_id):
            yield {"type": "error", "ok": False, "error": "Invalid conversationId UUID format."}
            return
        conv_in = conversation_id.strip()

    agy_bin = find_agy_binary()
    if not agy_bin:
        yield {
            "type": "error",
            "ok": False,
            "error": "Local `agy` CLI not found on PATH or /Users/scasella/.local/bin/agy.",
        }
        return

    prompt_text = build_analyst_prompt(
        clean_q,
        context,
        is_followup=bool(conv_in),
        root=root,
    )
    cmd = build_agy_command(agy_bin, prompt_text, conversation_id=conv_in)

    yield {
        "type": "status",
        "message": "Starting AI Visual Guide..." if not conv_in else "Continuing AI Visual Guide chat...",
        "model": MODEL_ID,
        "effort": EFFORT_LEVEL,
    }

    t0 = time.monotonic()
    proc: subprocess.Popen[str] | None = None
    timed_out = threading.Event()
    timer: threading.Timer | None = None
    captured_conv_id: str | None = conv_in
    accumulated_text: list[str] = []
    emitted_result = False

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            shell=False,
        )

        def _on_timeout() -> None:
            timed_out.set()
            _terminate_process(proc)

        timer = threading.Timer(timeout_seconds, _on_timeout)
        timer.daemon = True
        timer.start()

        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = ev.get("event")
            if ev_type == "init":
                cid = ev.get("conversation_id")
                if is_valid_uuid(cid):
                    captured_conv_id = cid
                yield {
                    "type": "status",
                    "message": "AI Visual Guide is reading your selection...",
                    "conversationId": captured_conv_id,
                }
            elif ev_type == "step_update":
                su = ev.get("step_update") or {}
                cid = su.get("conversation_id")
                if is_valid_uuid(cid):
                    captured_conv_id = cid
                step_type = str(su.get("step_type") or "")
                delta = su.get("text_delta")
                if isinstance(delta, str) and delta:
                    accumulated_text.append(delta)
                    yield {
                        "type": "delta",
                        "delta": delta,
                        "conversationId": captured_conv_id,
                    }
                elif step_type and step_type not in ("user_input", "agent_response"):
                    yield {
                        "type": "status",
                        "message": "AI Visual Guide is checking the numbers...",
                        "conversationId": captured_conv_id,
                    }
            elif ev_type == "result":
                res = ev.get("result") or {}
                cid = res.get("conversation_id") or captured_conv_id
                if is_valid_uuid(cid):
                    captured_conv_id = cid
                status = str(res.get("status") or "")
                response_text = str(res.get("response") or "".join(accumulated_text)).strip()
                dur = float(res.get("duration_seconds") or (time.monotonic() - t0))
                emitted_result = True
                if status.upper() == "SUCCESS" and response_text:
                    yield {
                        "type": "result",
                        "ok": True,
                        "conversationId": captured_conv_id,
                        "answer": response_text,
                        "model": MODEL_ID,
                        "effort": EFFORT_LEVEL,
                        "durationSeconds": round(dur, 3),
                    }
                else:
                    err_msg = str(res.get("error") or f"agy exited with status={status or 'UNKNOWN'}")
                    yield {
                        "type": "error",
                        "ok": False,
                        "conversationId": captured_conv_id,
                        "error": err_msg,
                    }

        rc = proc.wait(timeout=5.0)
        if timed_out.is_set():
            if not emitted_result:
                yield {
                    "type": "error",
                    "ok": False,
                    "conversationId": captured_conv_id,
                    "error": f"Gemini 4 Neon (Medium) request timed out after {int(timeout_seconds)}s.",
                }
        elif not emitted_result:
            fallback_text = "".join(accumulated_text).strip()
            if fallback_text and rc == 0:
                yield {
                    "type": "result",
                    "ok": True,
                    "conversationId": captured_conv_id,
                    "answer": fallback_text,
                    "model": MODEL_ID,
                    "effort": EFFORT_LEVEL,
                    "durationSeconds": round(time.monotonic() - t0, 3),
                }
            else:
                stderr_tail = ""
                if proc.stderr is not None:
                    try:
                        stderr_tail = proc.stderr.read().strip()[-400:]
                    except Exception:
                        stderr_tail = ""
                yield {
                    "type": "error",
                    "ok": False,
                    "conversationId": captured_conv_id,
                    "error": f"agy subprocess failed (rc={rc}): {stderr_tail or 'no response emitted'}",
                }
    except Exception as exc:
        yield {
            "type": "error",
            "ok": False,
            "conversationId": captured_conv_id,
            "error": f"Backend error invoking Gemini 4 Neon (Medium): {exc}",
        }
    finally:
        if timer is not None:
            timer.cancel()
        _terminate_process(proc)


def run_neon_query(
    question: str,
    context: dict[str, Any],
    *,
    conversation_id: str | None = None,
    root: Path | str = ROOT,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run a non-streaming query and return the final result or error dict."""
    final: dict[str, Any] = {"ok": False, "error": "No response produced."}
    for ev in stream_neon_query(
        question,
        context,
        conversation_id=conversation_id,
        root=root,
        timeout_seconds=timeout_seconds,
    ):
        if ev.get("type") in ("result", "error"):
            final = ev
    return final
