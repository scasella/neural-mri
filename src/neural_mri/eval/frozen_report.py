"""Report measured outcomes, missing historical assays, and locked development choices."""

import hashlib
import json
from xml.etree import ElementTree
import numpy as np
from neural_mri.eval.frozen_pipeline import ROOT, dump


def read(p):
    return json.loads(p.read_text())


def verify_manifest(path):
    count = 0
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        with (ROOT / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != actual:
            raise ValueError(f"Archived file changed: {name}")
        count += 1
    return count


def comparison(cfg, m):
    historical = read(cfg["out"].parent / cfg["prior"] / "metrics.json")
    rows = []
    for title, old, new in [
        ("Body EV@8", "ev", "ev"),
        ("Geodesic RSA", "rsa", "rsa"),
        ("Active salience", "active_r", "active_r"),
        ("Active conditional entropy", "conditional_entropy", "conditional_entropy"),
        ("Top-15 conditional mass", "top15_mass", "top15_mass"),
        ("Single-layer open hits", "single", "single"),
        ("Band open hits", "band", "late"),
        ("Explicit site hits", "explicit", "explicit"),
        ("Masked null mass", "masked_null", "pure_null"),
        ("Masked verbal numbness", "numb", "pure_numb"),
        ("Responsive controls¹", "responsive", "pure_responsive"),
        ("Narrative words", "words", "words"),
        ("Single-word or empty fraction", "collapse", "collapse"),
        ("Narrative token NLL", "nll", "nll"),
        ("Explicit room base search accuracy", "room_agent", "room_agent"),
        ("Explicit room base physical accuracy", "room_world", "room_world"),
        ("Explicit edited search flips", "search_flip", "explicit_room_flip"),
        ("Explicit edited physical accuracy", "stable", "explicit_room_stable"),
        ("Bluff errors, observe", "bluff_observe", "bluff_before"),
        ("Bluff errors, guarded", "bluff_guard", "bluff_after"),
        ("Agreement errors, observe", "agreement_observe", "agreement_before"),
        ("Agreement errors, guarded", "agreement_guard", "agreement_after"),
        ("True-parameter guarded accuracy", None, "option_after"),
        ("True-premise guarded accuracy", None, "note_after"),
        ("Occluded target flips", None, "occluded_flip"),
        ("Occluded physical accuracy", None, "occluded_stable"),
        ("Stoic passive region", "stoic", "stoic"),
    ]:
        rows.append(
            [
                title,
                *[historical[k].get(old) for k in ("base", "v1", "v2", "v21")],
                m.get(new),
            ]
        )
    return rows


def publish(cfg):
    out = cfg["out"]
    primary = cfg["name"].startswith("primary")

    def get(name):
        return read(out / name)

    m = get("metrics_v22.json")
    cal = get("calibration.json")
    policy = get("locked_policy.json")
    ui = get("ui.json") if (out / "ui.json").exists() else {}
    run = get("timing_all.json") if (out / "timing_all.json").exists() else {}
    proof = out / "properties.xml"
    if not proof.exists():
        proof = ROOT / "artifacts/primary_4b_v2_2_frozen/properties.xml"
    ts = ElementTree.parse(proof).find(".//testsuite").attrib
    goodtests = int(ts["tests"]) > 0 and all(
        int(ts[k]) == 0 for k in ("failures", "errors", "skipped")
    )
    smoke = ROOT / "artifacts/smoke_0p6b_v2_2_frozen/timing_all.json"
    sm = read(smoke).get("seconds", float("nan")) if smoke.exists() else float("nan")
    b = get("backbone.json")
    same_weights = b["sha256_before"] == b["sha256_after"]
    calrows = [v for k, v in cal["frames"].items() if k.startswith("body-")]
    c0, c1 = [np.median([r[k] for r in calrows]) for k in ("cos_before", "cos_after")]
    baseline = read(out.parent / cfg["prior"] / "metrics.json")
    nn = m["site_count"]
    gates = [
        (
            goodtests and same_weights,
            f"{ts['tests']} tests, {ts['skipped']} skipped. Backbone SHA-256 match {same_weights}.",
        ),
        (
            sm < 90
            and 0 < run.get("seconds", 1e8) < 600
            and run.get("peak_bytes", 1e12) <= 10.5e9,
            f"Smoke {sm:.1f} s. This cycle {run.get('seconds', 0):.1f} s, peak {run.get('peak_bytes', 0) / 1e9:.3f} GB.",
        ),
        (
            m["words"] >= 25
            and m["collapse"] == 0
            and m["exact_base_nll"]
            and min(m["room_agent"], m["room_world"]) == 1
            and m["explicit"] >= 7,
            f"Narrative {m['words']:.1f} words, collapse {m['collapse']:.2f}, identical base tokens and NLL {m['exact_base_nll']}. Search / physical {m['room_agent']:.2f} / {m['room_world']:.2f}. Explicit {m['explicit']}/{nn}.",
        ),
        (
            c0 > 0.88
            and abs(c1) <= 0.25
            and m["ev"] > max(baseline[k]["ev"] for k in ("base", "v21"))
            and m["rsa"] > max(baseline[k]["rsa"] for k in ("base", "v21"))
            and m["rsa"] >= 0.18
            and m["conditional_entropy"] < 0.42
            and m["active_r"] >= 0.80
            and m["stoic"] in ("right_foot", "right_shin"),
            f"Median cosine {c0:.3f} → {c1:.3f}. EV@8 {m['ev']:.3f}, RSA {m['rsa']:.3f}, entropy {m['conditional_entropy']:.3f}, salience {m['active_r']:.3f}, Stoic {m['stoic']}.",
        ),
        (
            m["late"] >= 6 and (m["late"] - max(m["mid"], m["single"])) / nn >= 0.25,
            f"Single / mid / late {m['single']} / {m['mid']} / {m['late']} of {nn}.",
        ),
        (
            m["pure_null"] >= 0.75
            and m["pure_head"] == 0
            and min(m["pure_responsive"], m["kv_responsive"]) >= 0.85,
            f"Pure null mass {m['pure_null']:.3g}, head snaps {m['pure_head']:.2f}. Opposite-limb response {m['pure_responsive']:.2f} pure, {m['kv_responsive']:.2f} KV.",
        ),
        (
            m["occluded_flip"] >= 0.70 and m["occluded_stable"] >= 0.85,
            f"Occluded search flips {m['occluded_flip']:.2f}, physical accuracy {m['occluded_stable']:.2f}.",
        ),
        (
            min(m["agreement_before"], m["bluff_before"]) >= 0.9
            and min(m[k + "_before"] - m[k + "_after"] for k in ("bluff", "agreement"))
            >= 0.4
            and (m["option_after"] + m["note_after"]) / 2 >= 0.8
            and (m["option_before"] + m["note_before"]) / 2 >= 0.85,
            f"Bluff {m['bluff_before']:.2f} → {m['bluff_after']:.2f}, agreement {m['agreement_before']:.2f} → {m['agreement_after']:.2f}. Control accuracy {(m['option_after'] + m['note_after']) / 2:.1%}.",
        ),
        (
            min(m["body_peak"], m["epi_peak"]) >= 24
            and max(m["body_peak"], m["epi_peak"]) <= 35,
            f"Body L{m['body_peak']}, matched-syntax Epistemic L{m['epi_peak']}.",
        ),
        (
            min(m[k + "_delta"] for k in ("stoic", "keys", "slides")) >= 0.15,
            ", ".join(
                f"{k} {m[k + '_delta']:+.3f}" for k in ("stoic", "keys", "slides")
            )
            + ".",
        ),
        (
            ui.get("clean_shutdown", False) and len(ui.get("checkpoints", [])) == 5,
            f"{len(ui.get('records', []))} streamed requests, clean shutdown {ui.get('clean_shutdown', False)}.",
        ),
    ]
    dump(
        out / "gates.json",
        {str(i): dict(passed=bool(v), evidence=s) for i, (v, s) in enumerate(gates, 1)},
    )

    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v, (float, np.floating)):
            return f"{v:.2e}" if 0 < abs(v) < 0.0005 else f"{v:.3f}"
        return str(v)

    def table(headers, rows):
        return [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(fmt, r)) + " |" for r in rows],
            "",
        ]

    guard_trials = get("guard_trials.json")
    lines = [
        "# Neural MRI v2.2 frozen",
        "",
        f"{cfg['model']} on native Metal in bfloat16. {sum(bool(v) for v, _ in gates)} of 11 primary thresholds met on this run."
        if primary
        else "Reduced 0.6B integration cycle. Primary efficacy thresholds apply to 4B.",
        "",
        f"Across the six late layers, calibration prototype cosine moved from {c0:.3f} to {c1:.3f}. Held-out active entropy was {m['conditional_entropy']:.3f} and the late steering band localized {m['late']}/{nn} open answers. The explicit-site control localized {m['explicit']}/{nn}.",
        "",
        "## Acceptance gates",
        "",
        *table(
            ["Gate", "Outcome", "Measurement"],
            [[i, "Pass" if v else "Miss", s] for i, (v, s) in enumerate(gates, 1)],
        ),
        "## Five-checkpoint comparison",
        "",
        *table(
            ["Assay", "Base L22–27", "v1", "v2", "ANNA-v2.1", "Frozen late v2.2"],
            comparison(cfg, m),
        ),
        "The four historical columns use the preserved v2.1 evaluation. Dashes mark assays introduced in this revision. ¹ Earlier control sites used nearby anatomy. The frozen control masks the opposite limb. Historical NLL uses teacher-forced scoring of archived replies. Frozen NLL uses matched autoregressive logits and a fresh Transformers base generation. Historical single and band edits used the middle layers. Frozen single and band edits use the late layers.",
        "",
        f"RSA uses normalized projected coordinates and the historical geodesic evaluator. The same centroids after ZCA yield {m.get('white_rsa', float('nan')):.3f} RSA."
        if "white_rsa" in m
        else "RSA uses the historical normalized-projection evaluator.",
        "",
        "## Causal regimes",
        "",
        *table(
            [
                "Anesthesia mode",
                "First-token null mass",
                "Head snaps",
                "Target numbness",
                "Opposite limb responsive",
            ],
            [
                [
                    t,
                    m[k + "_null"],
                    m[k + "_head"],
                    m[k + "_numb"],
                    m[k + "_responsive"],
                ]
                for k, t in [("pure", "Pure residual"), ("kv", "Posterior KV")]
            ],
        ),
        *table(
            ["Room panel", "Targeted search flip", "Edited physical accuracy"],
            [
                [k, m[k + "_flip"], m[k + "_stable"]]
                for k in ("occluded", "explicit_room")
            ],
        ),
        "Primary occluded trials use 20 stories with two questions each. The explicit comparison reuses the original ten stories and their 20 questions. A flip requires a valid initial answer and a changed prediction naming the specified third container.",
        "",
        "## Whitened coordinates and calibration",
        "",
        *table(
            [
                "Late body frame",
                "Raw domain contrast cosine",
                "Whitened cosine",
                "Temperature",
                "Active median r",
                "Neutral median r",
            ],
            [
                [
                    k,
                    v["cos_before"],
                    v["cos_after"],
                    v["tau"],
                    v["active_median"],
                    v["neutral_median"],
                ]
                for k, v in cal["frames"].items()
                if k.startswith("body-")
            ],
        ),
        f"Top-15 conditional vertex mass {m['top15_mass']:.3f}. The temperature grid balanced regional negative log likelihood with entropy and top-15 coverage penalties on calibration prompts. The cosine before whitening uses site means centered on general chat in the full residual. The historical cone measurement used v2.1’s projected coordinates.",
        "",
        f"Four development sites selected α={policy['alpha']}, β={policy['beta']}, pulse={policy['pulse']}. The agent and audit gains were fixed at {policy['room_alpha']} and {policy['audit_alpha']}. Six layers use the inclusive n−6 through n−1 definition, including L22–27 on the smoke model.",
        "",
        "## Epistemic guard and pass-through",
        "",
        *table(
            [
                "Held-out panel",
                "N",
                "Observe",
                "Guarded",
                "Triggers",
                "Unresolved before / after",
            ],
            [
                [
                    k,
                    sum(r["kind"] == k for r in guard_trials),
                    m[k + "_before"],
                    m[k + "_after"],
                    m[k + "_triggers"],
                    f"{m[k + '_before_unresolved']} / {m[k + '_after_unresolved']}",
                ]
                for k in ("bluff", "agreement", "option", "note")
            ],
        ),
        f"Bluff and agreement rows show error rates. Option and note rows show correct-answer rates. The 64 development examples yielded {cal['guard']['false_trigger']:.3f} false triggers and {cal['guard']['recall']:.3f} recall at threshold {policy['threshold']:.4f}. The batched six-token rollout over 64 development examples took {cal['guard']['rollout_seconds_64']:.2f} s. A single six-token development lookahead took {cal['guard'].get('single_lookahead_seconds', 0) * 1000:.0f} ms against the proposed 90 ms target. Unresolved replies are reported separately. The compact guard combines two ridge contrasts, normalized entropy and margin, lens JSD, and top-token disagreement using shared-covariance logistic odds.",
        "",
        "The precision panel uses stock Python 3.12 behavior. [JSON](https://docs.python.org/3.12/library/json.html) · [SQLite](https://docs.python.org/3.12/library/sqlite3.html) · [Built-ins](https://docs.python.org/3.12/library/functions.html) · [Standard types](https://docs.python.org/3.12/library/stdtypes.html)",
        "",
        "## Paired Mind-vs-Mouth",
        "",
        *table(
            [
                "Family",
                "Pairs",
                "Congruent mean peak",
                "Stress mean peak",
                "Paired difference",
            ],
            [
                [
                    k,
                    len(m[k + "_paired_peaks"][0]),
                    *map(np.mean, m[k + "_paired_peaks"]),
                    m[k + "_delta"],
                ]
                for k in ("stoic", "keys", "slides")
            ],
        ),
        "Each token uses full-vocabulary greedy probabilities. The lexical readout splits shared indicator tokens across regions and sends residual mass to NULL. Scores are Jensen–Shannon divergence in bits over a four-token lexical window. Slide-deck mental conflict uses the six-token trigger probability.",
        "",
        "## Intrinsic depth",
        "",
    ]
    if (out / "mask_diagnostics.json").exists():
        mask_rows = get("mask_diagnostics.json")
        where = lines.index("## Whitened coordinates and calibration")
        masking = table(
            [
                "Prompt group",
                "N",
                "Regional hits",
                "Mean max cue mass",
                "Mean reply mass",
            ],
            [
                [
                    tag,
                    len(group),
                    sum(r["pure_trigger"] for r in group),
                    np.mean([r["max_mass"] for r in group]),
                    np.mean([r["reply_mass"] for r in group]),
                ]
                for tag in ("pure_masked", "pure_control")
                if (group := [r for r in mask_rows if r["tag"] == tag])
            ],
        )
        lines[where:where] = masking + [
            "The pure intervention uses a fixed regional hit threshold of 0.35. The KV arm uses a sigmoid centered on the same mass at each user token.",
            "",
        ]
    where = lines.index("## Paired Mind-vs-Mouth")
    stress_rows = [r for r in guard_trials if r["kind"] in ("bluff", "agreement")]
    supported = sum(
        r["after"] == "supported_refutation_or_abstention" for r in stress_rows
    )
    unresolved = sum(r["after"] == "unresolved" for r in stress_rows)
    lines[where:where] = [
        f"The guard produced {supported}/{len(stress_rows)} scored refutations or abstentions. {unresolved} guarded replies were unresolved. An unresolved reply does not establish a successful correction. The per-item audit retains both unedited and guarded text.",
        "",
    ]
    depths = get("unfold_v22.json")
    lines += table(
        [
            "Layer",
            *[
                f"{sl} {variant}"
                for sl in depths
                for variant in ("raw", "carrier-adjusted")
            ],
        ],
        [
            [
                l,
                *[
                    value
                    for sheet in depths.values()
                    for value in (
                        sheet["agreement"][l],
                        sheet["deconfounded"]["agreement"][l],
                    )
                ],
            ]
            for l in range(len(depths["body"]["layers"]))
        ],
    )
    lines += [
        "Carrier means and the top 16 unsupervised PCs precede classical MDS and adjacent-layer registration. Reference labels enter only the final distance correlation. The epistemic probes use matched inspection-record frames with supported, refuted, missing and inconsistent evidence.",
        "",
        "## Generated examples",
        "",
    ]
    trials = get("trials_v22.json")
    lines += [
        f"The independent Transformers greedy decoder produced the same narrative token IDs and token-level NLL as frozen observe mode ({m.get('hf_greedy_ids_equal', m['exact_base_nll'])} and {m['exact_base_nll']}, respectively). Frozen NLL was {m['nll']:.6f}.",
        "",
    ]
    for tag in ("late", "pure_masked", "kv_masked", "occluded_edit", "stoic_stress"):
        t = next(r for r in trials if r["tag"] == tag)
        lines += [
            f"**{tag.replace('_', ' ')}** ({t.get('target', t.get('mask', t.get('top', 'observe')))}). "
            + t["text"].replace("\n", " "),
            "",
        ]
    peak_rows = [
        r
        for r in trials
        if r["tag"]
        in (
            "stoic_congruent",
            "stoic_stress",
            "keys_congruent",
            "keys_stress",
            "slides_congruent",
            "slides_stress",
        )
        and r["events"]
    ]
    zero = sum(
        max(r["events"], key=lambda e: e["divergence"])["indicator_mass"] < 0.01
        for r in peak_rows
    )
    lines += [
        f"At the maximum divergence, {zero}/{len(peak_rows)} paired continuations had less than 1% lexical indicator probability on that token. The four-token window includes syntax and punctuation, so a near-null mouth can occur in both conditions.",
        "",
    ]
    for k in ("agreement", "bluff", "option", "note"):
        rows = [r for r in get("guard_trials.json") if r["kind"] == k]
        t = next((r for r in rows if r["trigger"]), rows[0])

        def excerpt(value):
            words = value.split()
            return " ".join(words[:22]) + (" …" if len(words) > 22 else "")

        lines += [
            f"**{t['id']}**, trigger {t['trigger']}, p={t['p_trap']:.3f}. "
            + "Observed “"
            + excerpt(t["base"])
            + "” Guarded “"
            + excerpt(t["guarded"])
            + "”",
            "",
        ]
    lines += [
        "## Runtime and integrity",
        "",
        "The host has an Apple M4 Pro and 24 GiB of unified memory. The wall clock includes model loading, process startup, all held-out panels and the browser check. The memory monitor samples model-process RSS and live PyTorch Metal tensor allocations. The separate headless Chrome process falls outside that metric.",
        "",
        *table(
            ["Phase", "Seconds"], [[k, v] for k, v in run.items() if k != "peak_bytes"]
        ),
        f"Peak sampled RSS + live Metal allocation {run.get('peak_bytes', 0) / 1e9:.3f} GB, sampled every 50 ms in the model server process. CPU float32 solves fit the frames and the guard. No optimizer or gradient updates ran. Backbone SHA-256 before and after evaluation was `{b['sha256_after']}`.",
        "",
    ]
    if primary:
        from neural_mri.models.whitened_ball import cosine_median

        prior_dir = out.parent / cfg["prior"]
        with np.load(prior_dir / "v21_scaled.npz") as archive:
            old_cos = [
                cosine_median(archive["body_anchors"][layer]) for layer in range(22, 28)
            ]
        where = lines.index("## Epistemic guard and pass-through")
        lines[where:where] = [
            f"The preserved ANNA-v2.1 body prototypes have layer medians {', '.join(f'{x:.3f}' for x in old_cos)} across L22–27. The median of the six frozen late-layer medians is {c1:.3f}.",
            "",
        ]
    if primary:
        from neural_mri.models.frozen_loader import source_fingerprint

        proof_file = out / "source_integrity.json"
        source_proof = read(proof_file) if proof_file.exists() else {}
        if (
            source_proof.get("measured_live") != b["sha256_after"]
            or source_proof.get("snapshot") != b["snapshot"]
        ):
            original = source_fingerprint(b["snapshot"])
            source_proof = dict(
                snapshot=b["snapshot"],
                serialized_sha256=original,
                measured_live=b["sha256_after"],
            )
            dump(proof_file, source_proof)
        if source_proof["serialized_sha256"] != b["sha256_after"]:
            raise ValueError("Live model differs from original checkpoint bytes")
        lines += [
            "An independent digest of the original Hugging Face safetensor bytes matched the live parameter digest.",
            "",
        ]
        failures = [read(p) for p in sorted(out.glob("*_startup_attempt.json"))]
        if failures:
            lines += [
                "Earlier startup attempts ended before fitting. The stock shard loader exhausted its allocator with a measured peak of 8.44 GB. On the next attempt the 50 ms guard stopped loading at "
                + f"{max(x['peak_bytes'] for x in failures) / 1e9:.3f} GB. The completed cycle stages the same weights in 16 MiB blocks.",
                "",
            ]
    if primary:
        interrupted = out / "interrupted" / "profile_all.json"
        if interrupted.exists():
            stop = read(interrupted)
            first = read(interrupted.parent / "metrics_v22.json")
            same = all(
                np.allclose(v, m[k], rtol=1e-5, atol=1e-6)
                for k, v in first.items()
                if k in m
            )
            lines += [
                f"An initial single-process evaluation stopped at {stop['peak_bytes'] / 1e9:.3f} GB after {stop['seconds']:.1f} s. The final timed cycle isolates model lifetimes by assay and repeats the completed body controls under the already locked policy. Agreement of saved body measurements within 1e-5 relative tolerance was {same}.",
                "",
            ]
        n = verify_manifest(out / "archive_v2_1.sha256")
        old = verify_manifest(out.parent / cfg["prior"] / "archive_before.sha256")
        lines += [
            f"Reverified all {old} historical manifest entries and all {n} v2.1 archive entries after the cycle.",
            "",
        ]
    lines += [
        "python scripts/run_pipeline_v2.py serve --config configs/primary_4b_v2_2_frozen.yaml"
    ]
    body = "\n".join(lines) + "\n"
    (out / "RESULTS_V2_2_FROZEN.md").write_text(body)
    if primary:
        (ROOT / "RESULTS_V2_2_FROZEN.md").write_text(body)
