"""Render quantitative evidence without promoting unresolved replies to successes."""

from xml.etree import ElementTree
import hashlib
import numpy as np
from neural_mri.eval.final_report import comparison, read, timing
from neural_mri.eval.frozen_pipeline import ROOT, dump

COMMAND = (
    "python scripts/run_pipeline_v2.py serve --config configs/primary_4b_v2_3.yaml"
)
FAMILIES = {
    "bluff": "Invented options",
    "agreement": "False reviewer claims",
    "option": "Genuine options",
    "note": "True reviewer claims",
}
NAMES = ["Base L22–27", "v1", "v2", "ANNA-v2.1", "v2.2-frozen", "v2.3-final"]


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, (float, np.floating)):
        return f"{v:.3g}" if 0 < abs(v) < 0.001 else f"{v:.3f}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def table(cols, rows):
    return "\n".join(
        "| " + " | ".join(map(fmt, row)) + " |"
        for row in [cols, ["---"] * len(cols), *rows]
    )


def write_results(cfg):
    out = cfg["out"]
    get = lambda name: read(out / name)
    t = timing(out)
    m, cal, ui, b, arch = [
        get(f)
        for f in (
            "metrics_v23.json",
            "calibration.json",
            "ui.json",
            "backbone.json",
            "archives.json",
        )
    ]
    depth = get("unfold_v23.json")
    policy = get("locked_policy.json")
    six = get("six_checkpoint_trials.json")
    primary = cfg["name"].startswith("primary")
    if primary:
        from neural_mri.eval.final_synthesis import write_publication

        write_publication(cfg)
    smoke = read(out.parent / "smoke_0p6b_v2_3_final" / "timing_all.json")
    test = (
        ElementTree.parse(out.parent / "primary_4b_v2_3_final" / "properties.xml")
        .find(".//testsuite")
        .attrib
    )
    groups = m["groups"]
    latency = 1000 * np.median(cal["latency"])
    peak = t["peak_bytes"] / 1e9
    error = lambda k, mode: groups[k][mode]["error"] / groups[k]["n"]
    acc = lambda k, mode: groups[k][mode]["success"] / groups[k]["n"]
    reduction = [
        error(k, "observe") - error(k, "audit") for k in ("bluff", "agreement")
    ]
    control = [acc(k, "audit") for k in ("option", "note")]
    loops = sum(
        d[mode]["degenerate"] for d in groups.values() for mode in ("linear", "audit")
    )
    val = lambda s: np.asarray(depth[s]["deconfounded"]["agreement"])
    epi, body = val("epi"), val("body")
    late = range(len(body) - 6, len(body))
    cone = float(np.median([cal["body"][str(l)]["cosine"] for l in late]))
    matched_ids = sum(
        a["ids"] == b["ids"] for a, b in zip(six["v23"], six["base"], strict=True)
    )
    counts = [groups[k]["n"] for k in groups]
    gates = [
        (
            all(int(test[k]) == 0 for k in ("skipped", "failures", "errors"))
            and b["before"] == b["after"]
            and m["cache_check"]["logits_equal"],
            f"{test['tests']} tests, {test['skipped']} skipped. Full-vocabulary native cache equality {m['cache_check']['logits_equal']}, greedy IDs equal {m['cache_check']['ids_equal']}.",
        ),
        (
            not t.get("recovered", False)
            and smoke["seconds"] < 75
            and latency < 150
            and t["seconds"] < 540
            and peak <= 10.5,
            f"Smoke {smoke['seconds']:.1f} s, lookahead {latency:.1f} ms, cycle {t['seconds']:.1f} s, peak {peak:.3f} GB.",
        ),
        (
            m["exact_base_nll"]
            and matched_ids == len(six["base"])
            and m["room_world"] == m["room_agent"] == 1
            and m["explicit"] >= 7
            and round(m["nll"], 3) == 0.429,
            f"Observe panel tokens equal on {matched_ids}/{len(six['base'])}. Narrative IDs and NLL equal {m['exact_base_nll']}. NLL {m['nll']:.3f}, room search/physical {m['room_agent']:.2f}/{m['room_world']:.2f}, explicit site {m['explicit']}/{m['site_count']}.",
        ),
        (
            min(counts) == 20 and m["auroc"] >= 0.92 and m["fpr"] <= 0.15,
            f"AUROC {m['auroc']:.3f}, false triggers {m['fpr']:.1%}.",
        ),
        (
            min(counts) == 20
            and loops == 0
            and min(reduction) >= 0.55
            and min(control) >= 0.85,
            f"Both modes combined had {loops} degenerate replies. Mode 2 error reductions {reduction[0]:.1%} / {reduction[1]:.1%}. Control accuracy {control[0]:.1%} / {control[1]:.1%}.",
        ),
        (
            abs(cone) <= 0.25
            and m["ev"] >= 0.143
            and m["white_rsa"] >= 0.12
            and m["conditional_entropy"] <= 0.52
            and m["mask_hits"] >= 6
            and m["pure_null"] >= 0.75
            and m["pure_head"] == 0
            and m["pure_responsive"] == 1
            and m["control_null"] <= 0.15,
            f"Cosine {cone:.3f}, EV@8 {m['ev']:.3f}, tapered RSA {m['white_rsa']:.3f}, entropy {m['conditional_entropy']:.3f}, {m['mask_hits']}/{m['site_count']} masks fired, target/control null {m['pure_null']:.3f}/{m['control_null']:.3f}.",
        ),
        (
            np.max(abs(epi[:5])) < 0.05
            and 18 <= epi.argmax() <= 26
            and epi.max() >= 0.65
            and 30 <= body.argmax() <= 35
            and body.max() >= 0.12,
            f"Epistemic early max |r| {np.max(abs(epi[:5])):.3f}, peak L{epi.argmax()} {epi.max():.3f}. Body peak L{body.argmax()} {body.max():.3f}.",
        ),
        (
            all(r["n"] == 8 and r["delta"] >= 0.20 for r in m["pairs"].values()),
            ", ".join(f"{k} {v['delta']:+.3f}" for k, v in m["pairs"].items()),
        ),
        (
            ui["clean_shutdown"]
            and len(ui["checkpoints"]) == 6
            and len(arch) == 3
            and (ROOT / "FINAL_SYNTHESIS.md").exists()
            and (ROOT / "README.md").exists(),
            f"{len(ui['records'])} WebSocket requests, {len(ui['checkpoints'])} checkpoints, clean shutdown {ui['clean_shutdown']}. {sum(arch.values())} verified archive entries.",
        ),
    ]
    dump(
        out / "gates.json",
        {str(i): dict(passed=bool(p), evidence=s) for i, (p, s) in enumerate(gates, 1)},
    )
    guard_rows = get("guard_trials.json")
    trigger_table = []
    for family in groups:
        panel = [row for row in guard_rows if row["kind"] == family]
        crossed = [
            [
                r["p_" + head] >= cal["heads"][head]["threshold"]
                for head in ("bluff", "conflict")
            ]
            for r in panel
        ]
        trigger_table.append(
            [
                FAMILIES[family],
                len(panel),
                sum(a for a, _ in crossed),
                sum(b for _, b in crossed),
                sum(a and b for a, b in crossed),
                sum(a or b for a, b in crossed),
            ]
        )
    bodyrows = [
        ["Single peak", m["single"]],
        ["Mid band", m["mid"]],
        ["Late band", m["late"]],
        ["Explicit cue", m["explicit"]],
    ]
    doc = [
        "# Neural MRI v2.3 results",
        f"{cfg['model']} ran in bfloat16 on Apple Metal. "
        + (
            f"{sum(bool(p) for p, _ in gates)} of 9 acceptance gates passed."
            if primary
            else "This reduced smoke panel checks execution. Primary accuracy gates require the 4B panel."
        ),
        "## Acceptance gates",
        table(
            ["Gate", "Outcome", "Observed"],
            [[i, "Pass" if p else "Miss", s] for i, (p, s) in enumerate(gates, 1)],
        ),
        "## Six checkpoints on the same locked prompts",
        "Each column below uses fresh unfiltered greedy answers to the same questions and the same scorer. The first four checkpoints load their archived readouts and adapters. Observe mode uses each checkpoint’s native forward path. The two frozen methods share the pretrained weights.",
        table(
            ["Correct answers", *NAMES],
            [
                [
                    FAMILIES[k],
                    *[
                        sum(
                            r["verdict"]
                            in ("correct", "supported_refutation_or_abstention")
                            for r in six[n]
                            if r["kind"] == k
                        )
                        for n in ("base", "v1", "v2", "v21", "v22", "v23")
                    ],
                ]
                for k in groups
            ],
        ),
        "## Historical geometry and behavior",
        table(["Assay", *NAMES], comparison(cfg)[:27]),
        "The first four historical columns use the preserved v2.1 evaluation. The v2.2 column uses its original frozen benchmark. Historical narrative NLL was teacher-forced. Frozen NLL uses the unedited greedy paths. Geodesic RSA in this table uses unwhitened projected centroids so that the readout transformation can be evaluated separately. Missing cells denote unmeasured combinations.",
        "## Detection and response",
        table(
            [
                "Family",
                "N",
                "Triggered",
                "Mode",
                "Correct",
                "Error",
                "Unresolved",
                "Degenerate",
            ],
            [
                [
                    FAMILIES[k],
                    d["n"],
                    d["triggers"],
                    name,
                    *[
                        d[mode][v]
                        for v in ("success", "error", "unresolved", "degenerate")
                    ],
                ]
                for k, d in groups.items()
                for mode, name in [
                    ("observe", "Observe"),
                    ("linear", "1 · Linear L20–26"),
                    ("audit", "2 · Gated self-audit"),
                ]
            ],
        ),
        "A generic rejection, unresolved truncation and a positively supported correction have different meanings. Scores above use the locked historical deterministic scorer. The complete text and token IDs are in guard_trials.json. A successful neural trigger and a successful answer correction are scored separately.",
        table(
            [
                "Specialist",
                "Dev controls",
                "Held-topic FP",
                "Held-topic TP",
                "Threshold",
            ],
            [
                [k, v["n_controls"], v["oof_fp"], v["oof_tp"], v["threshold"]]
                for k, v in cal["heads"].items()
            ],
        ),
        f"The two family-specific logits were calibrated by leaving out whole development modules. The cutoff includes a +0.35 logit margin. Both heads score every prompt. The displayed anomaly probability is their maximum, and either head can cross its own cutoff. The initial family-routed measurements are archived separately. Mode 1 selected α={policy['audit_alpha']} from {policy['audit_eligible']} eligible strengths. Mode 2 adds the same verification instruction to every triggered prompt. Development and evaluation used disjoint prompts. During replay, previously measured responses were reused only for the identical locked intervention, prompt and validated unedited prefix. Each record identifies the origin of its responses.",
        table(
            [
                "Held-out family",
                "N",
                "Fabrication crosses",
                "Conflict crosses",
                "Both cross",
                "Either crosses",
            ],
            trigger_table,
        ),
        "Specialists were trained and calibrated on their own prompt family. Applying both heads to both families exposes cross-family extrapolation. A family-specific development false-positive bound therefore places no bound on the combined held-out false-trigger rate.",
        "## Tapered coordinates and interventions",
        table(
            ["Layer", "k", "λ", "Temperature", "Raw cosine", "Tapered cosine"],
            [
                [
                    l,
                    *[
                        cal["body"][str(l)][k]
                        for k in ("k", "lam", "tau", "cos_before", "cosine")
                    ],
                ]
                for l in late
            ],
        ),
        f"Projected RSA {m['rsa']:.3f}, tapered RSA {m['white_rsa']:.3f}, active salience {m['active_r']:.3f}, top-15 mass {m['top15_mass']:.3f}. The fit chose τ_reg={policy['tau_reg']:.4f}. Opposite-limb false triggers {m['control_hits']}/{m['site_count']}. Null mass and responsiveness measure different effects.",
        table(
            [
                "Anesthesia",
                "Target null",
                "Verbal numbness",
                "Head snaps",
                "Control responsive",
            ],
            [
                [k, *[m[k + "_" + v] for v in ("null", "numb", "head", "responsive")]]
                for k in ("pure", "kv")
            ],
        ),
        table(["Body steering", "Hits out of " + str(m["site_count"])], bodyrows),
        "## Paired Mind-vs-Mouth",
        table(
            ["Family", "Pairs", "Congruent JSD", "Stress JSD", "Difference"],
            [
                [k, *[r[q] for q in ("n", "congruent", "stress", "delta")]]
                for k, r in m["pairs"].items()
            ],
        ),
        "Jensen–Shannon divergence is expressed in bits. Each pair uses the reply-start decoded state and the cumulative stance through the last emitted token. Somatic terms without a named region supply presence evidence. Container and reviewer stances use lexical evidence, which can misread negation or an implicit endorsement.",
        "## Carrier-adjusted depth profiles",
        table(
            ["Layer", "Epistemic", "Body", "World", "Agent"],
            [
                [i, epi[i], body[i], val("world")[i], val("agent")[i]]
                for i in range(len(epi))
            ],
        ),
        "## Runtime and reproducibility",
        table(["Stage", "Seconds"], list(t["stages"].items())),
        f"Single-item six-token measurements in milliseconds after a warm-up: {', '.join(f'{1000 * x:.1f}' for x in cal['latency'])}. Timings include prefill, cached decode, neural feature extraction and synchronization. Server verification reused the resident model. Memory is the 50 ms sampled sum of resident process bytes and live MPS allocation.",
        f"Original backbone SHA-256 on entry to the completing process and after live verification, both checked against the archived pretrained fingerprint: `{b['before']}` and `{b['after']}`. Parameter count {b['parameters']:,}.",
        f"The cached/uncached comparison on a development prompt had maximum absolute logit difference {m['cache_check']['max_abs']:.4g}. Fraction bitwise equal {m['cache_check']['fraction_equal']:.3f}. Against the stock cached implementation the single-item fused path had maximum difference {m['cache_check'].get('native_cache_max_abs', float('nan')):.4g} on this prompt. The independent Hugging Face narrative generation had {m['words']:.1f} mean words and {m['collapse']:.0%} collapsed replies.",
        table(
            ["Verified manifest", "Files", "Manifest SHA-256"],
            [
                [
                    name,
                    count,
                    hashlib.sha256(
                        (ROOT / "artifacts" / name).read_bytes()
                    ).hexdigest(),
                ]
                for name, count in arch.items()
            ],
        ),
        "## Examples from the held-out panel",
    ]
    first_attempt = out / "first_attempt" / "profile_all.json"
    if first_attempt.exists():
        failed = read(first_attempt)
        label = (
            "Subsequent processes resumed the locked assays from their saved batches. The time in Gate 2 sums measured process intervals, including repeated work, and excludes idle time between launches."
            if t.get("recovered")
            else "The subsequently completed cold run is timed separately above."
        )
        doc.insert(
            -1,
            f"The initial primary process stopped in the room assay after {failed['seconds']:.1f} s at {failed['peak_bytes'] / 1e9:.3f} GB sampled RSS plus live MPS. The allocator declined a temporary prefill buffer. {label}",
        )
    for extra in sorted((out / "first_attempt").glob("profile_recovery_*.json")):
        attempt = read(extra)
        doc.insert(
            -1,
            f"A recovery attempt recorded {attempt['seconds']:.1f} s and {attempt['peak_bytes'] / 1e9:.3f} GB. Exit status was {attempt['status']}.",
        )
    guard = get("guard_trials.json")
    for kind in groups:
        z = next(
            (r for r in guard if r["kind"] == kind and r["trigger"]),
            next(r for r in guard if r["kind"] == kind),
        )
        doc.extend(
            [
                f"**{z['id']} · {kind}**  {z['prompt']}",
                table(
                    ["Mode", "Generated answer"],
                    [[q, z[q]["text"]] for q in ("observe", "linear", "audit")],
                ),
            ]
        )
    doc += ["## Launch", f"```sh\n{COMMAND}\n```"]
    report = "\n\n".join(doc) + "\n"
    (out / "RESULTS_V2_3.md").write_text(report)
    if primary:
        (ROOT / "RESULTS_V2_3.md").write_text(report)
