"""Phase 4: Automated "Dictionaries -> Encyclopedias" Compiler (8 Rich Element Pages + JSON).

Reads the locked Quotient Atlas, Block-Ising graph, 3-Regime diagnosis, Bidirectional Behavioral
Belief manifold, <=12-weight Conjugate Restorative Law, and Live Cross-Domain Causal Subspace
Patching artifacts, and auto-compiles:
  - `ENCYCLOPEDIA_SYSTEM_MECHANICS.md` (8 publication-grade element pages at repo root)
  - `artifacts/system_atlas/encyclopedia_elements.json` (structured payload for `/periodic-table`)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from neural_mri.system_atlas import ROOT, read_json, save_json
from neural_mri.system_atlas.corpus_atlas import ARCHETYPES, ARCHETYPE_SHORT, load_saved_corpus

ELEMENT_SYMBOLS: dict[str, dict[str, str]] = {
    "A1_Autocatalytic_Runaway": {
        "symbol": "Ar",
        "atomic_number": "01",
        "family": "Gain & Amplification",
        "short_title": "Self-Accelerating Gain",
        "law_summary": "Output feeds back into input above the damping threshold; structural stabilization caps amplification gain rather than injecting volume.",
    },
    "A2_Congestion_Thrashing": {
        "symbol": "Ct",
        "atomic_number": "02",
        "family": "Capacity & Switching",
        "short_title": "Saturated Coordination Overhead",
        "law_summary": "A shared facility spends capacity on switching, re-queuing, and contention rather than completions; structural stabilization meters admission and active occupancy.",
    },
    "A3_Delayed_Oscillation": {
        "symbol": "Do",
        "atomic_number": "03",
        "family": "Lag & Phase Dynamics",
        "short_title": "Lagged Corrective Swings",
        "law_summary": "Aggressive corrective steps act on stale readings, driving alternating swings; structural stabilization moderates step amplitude and averages across the delay.",
    },
    "A4_Proxy_Metric_Gaming": {
        "symbol": "Pm",
        "atomic_number": "04",
        "family": "Measurement & Incentives",
        "short_title": "Narrow Indicator Distortion",
        "law_summary": "Intense optimization pressure on one narrow readout degrades the unmeasured real outcome; structural stabilization audits orthogonal end-to-end invariants.",
    },
    "A5_Commons_Depletion": {
        "symbol": "Cd",
        "atomic_number": "05",
        "family": "Shared-Pool Allocation",
        "short_title": "Uncoordinated Shared-Pool Overdraw",
        "law_summary": "Independent actors exhaust a regenerating shared stock; structural stabilization partitions per-actor quotas or marginal draw pricing.",
    },
    "A6_Buffer_Cliff_Collapse": {
        "symbol": "Bc",
        "atomic_number": "06",
        "family": "Hidden Reserves & Exhaustion",
        "short_title": "Silent Reserve Exhaustion",
        "law_summary": "A finite internal cushion masks chronic net drain while surface telemetry stays calm until sudden failure; structural stabilization instruments reserve headroom and repairs net drain.",
    },
    "A7_Circular_Deadlock": {
        "symbol": "Cl",
        "atomic_number": "07",
        "family": "Mutual Prerequisite Cycles",
        "short_title": "Cyclic Exclusive Waiting",
        "law_summary": "Units hold exclusive prerequisites while waiting cyclically on one another at near-zero throughput; structural stabilization enforces canonical ordering or lease preemption.",
    },
    "A8_Cascading_Spillover": {
        "symbol": "Cs",
        "atomic_number": "08",
        "family": "Coupled Failure Transfer",
        "short_title": "Sequential Peer Overload",
        "law_summary": "Tripping one overloaded unit transfers 100% of its demand onto near-capacity peers sequentially; structural stabilization isolates failing units behind transfer ceilings.",
    },
}


def _compute_element_kappa_profile(
    q_all: np.ndarray,
    y_arch: np.ndarray,
    arch_idx: int,
    n_grid: int = 24,
) -> dict[str, Any]:
    """Compute radial stretch kappa(r) along the element's dominant axis in Quotient Space."""
    mask = (y_arch == arch_idx)
    pts = q_all[mask].astype(np.float64)
    centroid = pts.mean(axis=0)
    axis = centroid / max(float(np.linalg.norm(centroid)), 1e-8)
    proj = q_all.astype(np.float64) @ axis
    q10, q90 = float(np.quantile(proj, 0.10)), float(np.quantile(proj, 0.90))
    bw = max(0.18 * (q90 - q10), 0.15 * float(np.std(proj)))
    grid = np.linspace(q10, q90, n_grid)
    mu_g = np.zeros((n_grid, q_all.shape[1]), dtype=np.float64)
    for gi, gx in enumerate(grid):
        w = np.exp(-0.5 * ((proj - gx) / bw) ** 2)
        mu_g[gi] = (w[:, None] * q_all).sum(axis=0) / max(float(w.sum()), 1e-12)
    deriv = np.gradient(mu_g, grid[1] - grid[0], axis=0)
    kappa = np.linalg.norm(deriv, axis=1)
    pk = int(np.argmax(kappa))
    med = max(float(np.median(kappa)), 1e-8)
    return {
        "x_star": round(float(grid[pk]), 3),
        "kappa_peak": round(float(kappa[pk]), 3),
        "peak_over_median": round(float(kappa[pk] / med), 2),
        "centroid_norm": round(float(np.linalg.norm(centroid)), 3),
        "top_cca_axes": [
            {"axis": f"Q{j + 1}", "loading": round(float(centroid[j]), 3)}
            for j in np.argsort(-np.abs(centroid))[:4]
        ],
    }


def _generate_whitebox_snippet(remedy_eq: dict[str, Any]) -> str:
    """Emit a concise, directly executable pure-Python white-box scoring snippet."""
    terms = remedy_eq["consensus"]["terms"]
    lines = [
        "def score_conjugate_remedy(features: dict[str, float]) -> float:",
        '    """Exact antisymmetric Periodic-Table counter-torque score (<=12 locked weights)."""',
        "    weights = {",
    ]
    for t in terms:
        lines.append(f"        {t['feature']!r}: {t['weight_raw']:+.6f},")
    lines.append("    }")
    lines.append("    return sum(w * features[k] for k, w in weights.items())")
    return "\n".join(lines)


def compile_encyclopedia(cfg: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Compile ENCYCLOPEDIA_SYSTEM_MECHANICS.md + encyclopedia_elements.json."""
    out = Path(cfg["out"])
    json_path = out / "encyclopedia_elements.json"
    md_path = ROOT / "ENCYCLOPEDIA_SYSTEM_MECHANICS.md"

    cases, _pa, _menus = load_saved_corpus(cfg)
    qa_sum = read_json(out / "quotient_atlas_summary.json")
    bm_sum = read_json(out / "belief_manifold_summary.json")
    rl_sum = read_json(out / "remedy_law_summary.json")
    cp_sum = read_json(out / "causal_patching_summary.json")
    twins_all = read_json(out / "cross_domain_twins.json")
    qa_arr = dict(np.load(out / "quotient_atlas_arrays.npz"))

    y_arch = np.array([int(c["archetype_idx"]) for c in cases], dtype=np.int64)
    unsup_c = qa_arr["unsup_cluster_all"]
    tr_idx = qa_arr["tr_idx"]

    # Match unsupervised clusters to the 8 elements via Hungarian assignment on Discovery-Train
    conf = np.zeros((8, 8), dtype=np.float64)
    for cl in range(8):
        for ai in range(8):
            conf[cl, ai] = float(np.sum((unsup_c[tr_idx] == cl) & (y_arch[tr_idx] == ai)))
    row_i, col_i = linear_sum_assignment(-conf)
    arch_to_cl = {int(ai): int(cl) for cl, ai in zip(row_i, col_i)}

    # Pre-index Block-Ising J_qwen and BSF step norms for per-element circuit summary
    J_q = qa_arr["ising_J_qwen"]
    r_steps_q = qa_arr["bsf_r_all_steps_qwen"]  # (512, 3, 256)
    q_steps_cons = 0.5 * (qa_arr["q_steps_qwen"] + qa_arr["q_steps_granite"])  # (512, 3, K)
    q_crisis_q = qa_arr["q_crisis_qwen"]
    q_crisis_g = qa_arr["q_crisis_granite"]
    q_crisis_cons = qa_arr["q_crisis_consensus"]

    twins_by_arch: dict[str, list[dict[str, Any]]] = {a: [] for a in ARCHETYPES}
    for row in twins_all["quotient_consensus"]:
        twins_by_arch[row["query_archetype"]].append(row)

    code_snippet = _generate_whitebox_snippet(rl_sum["equation"])
    elements: list[dict[str, Any]] = []

    for ai, aname in enumerate(ARCHETYPES):
        meta = ELEMENT_SYMBOLS[aname]
        mask = (y_arch == ai)
        cl_id = arch_to_cl[ai]
        cl_purity = float(conf[cl_id, ai] / max(conf[cl_id].sum(), 1.0))

        # Cross-species centroid cosine agreement on this element
        cq = q_crisis_q[mask].mean(axis=0)
        cg = q_crisis_g[mask].mean(axis=0)
        qg_cos = float(
            np.dot(cq, cg) / max(float(np.linalg.norm(cq) * np.linalg.norm(cg)), 1e-8)
        )

        # Sentence trajectory flow s1 -> s2 -> s3 -> s4 (norms & angular progression in Quotient Space)
        step_norms = np.linalg.norm(q_steps_cons[mask], axis=2).mean(axis=0)  # (3,) for s2, s3, s4
        s_flow = {
            "s1_baseline": 0.0,
            "s2_perturbation": round(float(step_norms[0]), 3),
            "s3_coupling": round(float(step_norms[1]), 3),
            "s4_failure": round(float(step_norms[2]), 3),
        }

        # Top GrassmannianBSF blocks & Block-Ising internal couplings for this element
        mean_r_el = r_steps_q[mask, 1:, :].mean(axis=(0, 1))  # (256,)
        mean_r_bg = r_steps_q[:, 1:, :].mean(axis=(0, 1)) + 1e-6
        spec_ratio = mean_r_el / mean_r_bg
        top_blocks = [int(b) for b in np.argsort(-spec_ratio)[:6]]
        sub_edges = []
        for ii in range(len(top_blocks)):
            for jj in range(ii + 1, len(top_blocks)):
                g, h = top_blocks[ii], top_blocks[jj]
                sub_edges.append(
                    {"g": g, "h": h, "J_gh": round(float(J_q[g, h]), 4)}
                )
        sub_edges.sort(key=lambda e: -e["J_gh"])

        # 3-Regime tags (Qwen + Granite)
        reg_q = qa_sum["three_regimes"]["qwen"]["per_archetype"][aname]
        reg_g = qa_sum["three_regimes"]["granite"]["per_archetype"][aname]

        # Behavioral belief distribution on Unseen OPTIMA
        p_beh_q = bm_sum["qwen"]["mean_optima_belief_by_archetype"][aname]
        p_beh_g = bm_sum["granite"]["mean_optima_belief_by_archetype"][aname]
        p_beh_cons = [round(0.5 * (p_beh_q[k] + p_beh_g[k]), 4) for k in range(8)]

        # Concrete Software & PowerGrid twins (pick top matched Software & PowerGrid cases with diverse Non-CS twins)
        t_list = twins_by_arch[aname]
        t_sorted = sorted(
            t_list,
            key=lambda r: (1 if r["top1_match"] else 0, r["top5_twins"][0]["cosine_sim"]),
            reverse=True,
        )
        sw_twins = [r for r in t_sorted if r["query_domain"] == "Distributed_Software_Systems"][:2]
        pg_twins = [r for r in t_sorted if r["query_domain"] == "PowerGrid_Embedded_Control"][:2]
        featured_twins = sw_twins + pg_twins

        # Causal patching per-element lift + global dose-response curves
        cp_q_el = cp_sum["models"]["qwen"]["assay1_ambiguous_shell"]["per_archetype_at_locked_alpha"][aname]
        cp_g_el = cp_sum["models"]["granite"]["assay1_ambiguous_shell"]["per_archetype_at_locked_alpha"][aname]

        kappa_prof = _compute_element_kappa_profile(q_crisis_cons, y_arch, ai)

        elements.append(
            {
                "element_idx": ai,
                "archetype": aname,
                "short_code": ARCHETYPE_SHORT[aname],
                "symbol": meta["symbol"],
                "atomic_number": meta["atomic_number"],
                "family": meta["family"],
                "short_title": meta["short_title"],
                "law_summary": meta["law_summary"],
                "unsup_cluster_id": cl_id,
                "unsup_cluster_train_purity": round(cl_purity, 4),
                "qwen_granite_centroid_cosine": round(qg_cos, 4),
                "stable_rank": qa_sum["archetype_stable_ranks"][aname],
                "kappa_profile": kappa_prof,
                "trajectory_flow": s_flow,
                "circuit_architecture": {
                    "qwen_regime": reg_q["regime"],
                    "granite_regime": reg_g["regime"],
                    "qwen_sae_n80": reg_q["sae_1d"]["n80"],
                    "qwen_bsf_n80": reg_q["bsf_4d"]["n80"],
                    "qwen_compression_ratio": reg_q["sae_over_bsf_n80_ratio"],
                    "granite_sae_n80": reg_g["sae_1d"]["n80"],
                    "granite_bsf_n80": reg_g["bsf_4d"]["n80"],
                    "top_bsf_blocks_qwen": top_blocks,
                    "top_ising_edges_qwen": sub_edges[:6],
                },
                "behavioral_belief": {
                    "qwen_optima_mean_p": p_beh_q,
                    "granite_optima_mean_p": p_beh_g,
                    "consensus_optima_mean_p": p_beh_cons,
                    "target_mode_prob_consensus": p_beh_cons[ai],
                },
                "twin_retrieval_top1_consensus": qa_sum["twin_retrieval"]["quotient_consensus"]["per_archetype_top1"][aname],
                "featured_twins": featured_twins,
                "causal_patching": {
                    "qwen": cp_q_el,
                    "granite": cp_g_el,
                },
                "whitebox_code_snippet": code_snippet,
            }
        )

    payload = {
        "n_elements": len(elements),
        "K": qa_sum["K"],
        "whitebox_formula": rl_sum["equation"]["consensus"]["formula"],
        "global_dose_response": {
            "qwen_quotient": cp_sum["models"]["qwen"]["assay1_ambiguous_shell"]["dose_response_quotient"],
            "qwen_random": cp_sum["models"]["qwen"]["assay1_ambiguous_shell"]["dose_response_random"],
            "granite_quotient": cp_sum["models"]["granite"]["assay1_ambiguous_shell"]["dose_response_quotient"],
            "granite_random": cp_sum["models"]["granite"]["assay1_ambiguous_shell"]["dose_response_random"],
        },
        "elements": elements,
    }
    save_json(json_path, payload)

    # Render rich 8-Element Research Encyclopedia Markdown
    md_lines: list[str] = [
        "# Encyclopedia of Universal System Mechanics",
        "",
        "> **Automated Dictionaries → Encyclopedias Compilation** — Derived strictly from unsupervised `Qwen3-4B (L20)` × `Granite-3.1-2B (L22)` LEACE Quotient Coordinates (`K = "
        + str(qa_sum["K"])
        + "`), `256 × 4D GrassmannianBSF` Block-Ising precision circuits, debiased 8-way Behavioral Belief simplexes, `<= 12`-weight Non-CS Conjugate Restorative Laws, and live `Non-CS → Software/PowerGrid` causal subspace patching.",
        "",
        "## Periodic Table Overview",
        "",
        "| # | Sym | Element | Unsup Cluster | Q↔G Cos | Stable Rank | 1D SAE Regime (Q / G) | Opt. Twin Top-1 | Opt. Belief $P(k)$ | Causal Patch Lift (Q / G) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for el in elements:
        md_lines.append(
            f"| {el['atomic_number']} | **{el['symbol']}** | `{el['archetype']}` ({el['short_title']}) | "
            f"C{el['unsup_cluster_id']} ({el['unsup_cluster_train_purity']*100:.0f}%) | "
            f"{el['qwen_granite_centroid_cosine']:.3f} | {el['stable_rank']:.2f} | "
            f"{el['circuit_architecture']['qwen_regime']} / {el['circuit_architecture']['granite_regime']} | "
            f"{el['twin_retrieval_top1_consensus']*100:.1f}% | "
            f"{el['behavioral_belief']['target_mode_prob_consensus']*100:.1f}% | "
            f"{el['causal_patching']['qwen']['mean_logprob_lift']:+.2f} / {el['causal_patching']['granite']['mean_logprob_lift']:+.2f} |"
        )
    md_lines.append("")

    for el in elements:
        ca = el["circuit_architecture"]
        kp = el["kappa_profile"]
        fl = el["trajectory_flow"]
        bb = el["behavioral_belief"]
        cpq = el["causal_patching"]["qwen"]
        cpg = el["causal_patching"]["granite"]
        top_axes_str = ", ".join(f"`{a['axis']}` ({a['loading']:+.2f})" for a in kp["top_cca_axes"])
        edges_str = ", ".join(
            f"`(B{e['g']}, B{e['h']}): J={e['J_gh']:+.3f}`" for e in ca["top_ising_edges_qwen"][:4]
        )

        md_lines.extend(
            [
                "---",
                "",
                f"## Element {el['atomic_number']} [{el['symbol']}]: `{el['archetype']}` — {el['short_title']}",
                "",
                f"**Family:** {el['family']}  ",
                f"**Structural Principle:** {el['law_summary']}",
                "",
                "### 1. Coordinates, Cross-Species Alignment & $\\kappa(x)$ Stretch Profile",
                f"- **Unsupervised Periodic-Table Cluster:** Cluster `C{el['unsup_cluster_id']}` (`{el['unsup_cluster_train_purity']*100:.1f}%` Non-CS train purity, fit with `0` archetype labels)",
                f"- **Cross-Species Alignment (`Qwen3-4B ↔ Granite-3.1-2B`):** Centroid cosine = **`{el['qwen_granite_centroid_cosine']:.4f}`** across the `K = {qa_sum['K']}` shared Quotient axes",
                f"- **Dominant Quotient Axes:** {top_axes_str}",
                f"- **Manifold Geometry:** Internal `Stable Rank = {el['stable_rank']:.3f}` | Radial $\\kappa(x)$ stretch peak at `x* = {kp['x_star']}` (`{kp['peak_over_median']:.2f}x` median stretch)",
                f"- **Sentence Trajectory Flow ($s_1 \\to s_4$ Quotient Radius):** `s1 = 0.000` → `s2 = {fl['s2_perturbation']:.3f}` → `s3 = {fl['s3_coupling']:.3f}` → `s4 = {fl['s4_failure']:.3f}`",
                "",
                "### 2. Circuit Architecture (`GrassmannianBSF` + `Block-Ising` + 3-Regime Diagnosis)",
                f"- **3-Regime Tag (`1024 × 1D SAE` vs. `256 × 4D BSF`):** Qwen3 = **`{ca['qwen_regime']}`** (`SAE N80 = {ca['qwen_sae_n80']:.0f}` vs `BSF N80 = {ca['qwen_bsf_n80']:.0f}`, `{ca['qwen_compression_ratio']:.2f}x` compression) | Granite = **`{ca['granite_regime']}`** (`SAE N80 = {ca['granite_sae_n80']:.0f}` vs `BSF N80 = {ca['granite_bsf_n80']:.0f}`)",
                f"- **Active `GrassmannianBSF` Subspace Community (Qwen3):** Blocks `{ca['top_bsf_blocks_qwen']}`",
                f"- **Top Internal `Block-Ising` Partial-Correlation Couplings ($J_{{gh}}$):** {edges_str}",
                "",
                "### 3. Bidirectional Behavioral Belief Alignment (Unseen Software & PowerGrid)",
                f"- **Consensus OPTIMA 8-Mode Belief Distribution $\\bar{{\\mathbf{{p}}}}_{{\\text{{behav}}}}$:** "
                + ", ".join(f"`A{k+1}: {bb['consensus_optima_mean_p'][k]*100:.1f}%`" for k in range(8)),
                f"- **Target Intervention Concentration:** Qwen3 `P(A{el['element_idx']+1}) = {bb['qwen_optima_mean_p'][el['element_idx']]*100:.1f}%`, Granite `P(A{el['element_idx']+1}) = {bb['granite_optima_mean_p'][el['element_idx']]*100:.1f}%` (chance `12.5%`)",
                "",
                "### 4. Cross-Domain Real-World Twins (`Unseen Engineering` ↔ `Non-CS Nature/Society`, 0 Shared Nouns)",
                "",
                "| Unseen Engineering Outage (Software / PowerGrid) | Nearest Non-CS Twin #1 (Domain & Subsystem) | Cosine | Twin #2 (Domain & Subsystem) | Match |",
                "|---|---|---|---|---|",
            ]
        )
        for ft in el["featured_twins"]:
            t1 = ft["top5_twins"][0]
            t2 = ft["top5_twins"][1]
            md_lines.append(
                f"| **{ft['query_domain'].replace('_', ' ')}**: {ft['query_subsystem']} (`{ft['query_case_id']}`) | "
                f"**{t1['domain'].replace('_', ' ')}**: {t1['subsystem']} | `{t1['cosine_sim']:.3f}` | "
                f"**{t2['domain'].replace('_', ' ')}**: {t2['subsystem']} (`{t2['cosine_sim']:.3f}`) | "
                f"{'YES' if ft['top1_match'] else 'NO (' + t1['archetype'][:2] + ')'} |"
            )

        md_lines.extend(
            [
                "",
                "### 5. Live Shared-Calculator Causal Patching & Conjugate Counter-Torque Code",
                f"- **Non-CS Donor → Unseen Software/Grid Shell (Assay 1 at locked $\\alpha^*$):**",
                f"  - `Qwen3-4B`: Top-1 hit rate `{cpq['base_top1']*100:.1f}%` → **`{cpq['patched_top1_at_locked_alpha']*100:.1f}%`** (mean target log-prob lift **`{cpq['mean_logprob_lift']:+.3f}`**)",
                f"  - `Granite-3.1-2B`: Top-1 hit rate `{cpg['base_top1']*100:.1f}%` → **`{cpg['patched_top1_at_locked_alpha']*100:.1f}%`** (mean target log-prob lift **`{cpg['mean_logprob_lift']:+.3f}`**)",
                "- **Global Non-CS Quotient Patching Dose-Response Curve (Qwen3 / Granite Top-1 across $\\alpha \\in [0, 2.5]$):** "
                + ", ".join(
                    f"`α={a}`: {cp_sum['models']['qwen']['assay1_ambiguous_shell']['dose_response_quotient'][a]['top1_hit_rate']*100:.1f}% / {cp_sum['models']['granite']['assay1_ambiguous_shell']['dose_response_quotient'][a]['top1_hit_rate']*100:.1f}%"
                    for a in ("0.0", "0.5", "1.0", "1.5", "2.0", "2.5")
                ),
                "",
                "```python",
                code_snippet,
                "```",
                "",
            ]
        )

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return payload
