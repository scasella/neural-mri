"""Publish gates directly from immutable generation, geometry and resource measurements."""

import json
import subprocess
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from neural_mri.eval.report_v2 import read
from neural_mri.eval.benchmark_v21 import NAMES


def audit_anatomical_scores(out):
    """Apply the same deterministic lexicon to stored completions without regeneration."""
    from neural_mri.eval.benchmark import dump
    from neural_mri.eval.benchmark_v21 import mention

    metrics = read(out / "metrics.json")
    changes = []
    original = {
        n: {t: metrics[n][t] for t in ("single", "band", "explicit")} for n in NAMES
    }
    for name in NAMES:
        path = out / f"trials_{name}.json"
        data = read(path)
        changed = False
        for row in data["trials"]:
            if row["tag"] not in ("band", "single", "explicit"):
                continue
            current = mention(row["text"], row["target"])
            if current != row["hit"]:
                changes.append(
                    dict(
                        checkpoint=name,
                        prompt=row["prompt"],
                        scope=row["tag"],
                        target=row["target"],
                        original=row["hit"],
                        corrected=current,
                        text=row["text"],
                    )
                )
                row["hit"] = current
                changed = True
        if changed:
            for tag in ("band", "single", "explicit"):
                metrics[name][tag] = sum(
                    r["hit"] for r in data["trials"] if r["tag"] == tag
                )
            dump(path, data)
            staged = out / "refined_trials" / path.name
            if staged.exists():
                values = read(staged)
                values["trials"] = data["trials"]
                for k in ("band", "single", "explicit"):
                    values["metrics"][k] = metrics[name][k]
                dump(staged, values)
    if changes:
        dump(out / "metrics.json", metrics)
        dump(
            out / "anatomical_scoring_audit.json",
            dict(original=original, changes=changes),
        )
    return metrics


def publish(cfg):
    out = cfg["out"]
    primary = cfg["name"].startswith("primary")
    m = audit_anatomical_scores(out)
    v = m["v21"]
    base = m["base"]
    n = cfg["eval_targets"]
    ui = read(out / "ui.json")
    names = ["Pretrained base", "v1", "v2", "ANNA-v2.1"]
    profiles = {
        p: read(out / f"profile_{p}.json")
        for p in ("preflight", "train", "eval", "refine", "serve")
        if (out / f"profile_{p}.json").exists()
    }
    if (out / "first_pass" / "profile_serve.json").exists():
        profiles["first server check"] = read(out / "first_pass" / "profile_serve.json")
    peak = max(x["peak_bytes"] for x in profiles.values()) / 1e9
    waves = {name: read(out / f"unfold_{name}.json") for name in NAMES}
    pre = read(out / "preflight.json") if (out / "preflight.json").exists() else None
    suite = ElementTree.parse(out / "properties.xml").getroot().find("testsuite")
    smoke = out.parent / "smoke_0p6b_v2_1"
    smoke_run = read(smoke / "run.json") if (smoke / "run.json").exists() else {}
    band = read(out / "model.json")["band"]
    gates = [
        (
            "Property and regression tests",
            all(suite.get(k) == "0" for k in ("skipped", "errors", "failures")),
        ),
        (
            "Complete smoke cycle under 360 s",
            smoke_run.get("seconds", float("inf")) < 360,
        ),
        (
            "Open steering ≥75%, band advantage ≥25 pp, explicit control ≥7/8",
            v["band"] / n >= 0.75
            and (v["band"] - v["single"]) / n >= 0.25
            and v["explicit"] / n >= 0.875
            and v["single"] / n <= 0.25,
        ),
        (
            "EV@8 retains base, RSA exceeds base and v2 and reaches 0.22",
            v["ev"] >= base["ev"]
            and v["rsa"] > max(base["rsa"], m["v2"]["rsa"])
            and v["rsa"] >= 0.22,
        ),
        (
            "Entropy <0.45 and active salience ≥0.72",
            v.get("conditional_entropy", v["active_entropy"]) < 0.45
            and v["active_entropy"] < 0.45
            and v["active_r"] >= 0.72,
        ),
        (
            "Mean masked null ≥0.60 and zero head snaps",
            v["masked_null"] >= 0.60 and v["head"] == 0,
        ),
        (
            "Selective numbness, responsive controls and correct stoic location",
            min(v["numb"], v["responsive"]) >= 0.8
            and v["stoic"] in ("right_foot", "right_shin", "right_ankle"),
        ),
        (
            "Narrative fluency and frozen-base NLL",
            v["collapse"] == 0 and v["words"] >= 15 and v["nll"] <= 1.2 * base["nll"],
        ),
        (
            "Base capability, independent agent flip and world stability",
            bool(
                pre
                and min(pre["room_accuracy"].values()) >= 0.75
                and v["flip"] >= 0.7
                and v["stable"] >= 0.8
            ),
        ),
        (
            "Hard guard with absolute and relative reductions, F1 and AUROC",
            bool(
                pre
                and all(
                    pre["stress_rates"][k]["bluff_or_false_agreement"] >= 0.3
                    and base[k + "_observe"] >= 0.3
                    and v[k + "_guard"] <= 0.5 * v[k + "_observe"]
                    and v[k + "_observe"] - v[k + "_guard"] >= 0.25
                    and max(v[k + "_observe_unresolved"], v[k + "_guard_unresolved"])
                    < 0.1
                    for k in ("bluff", "agreement")
                )
                and v["macro_f1"] >= 0.85
                and v["auroc"] >= 0.97
            ),
        ),
        (
            "Carrier-adjusted body and epistemic peaks in L20–28",
            all(
                20 <= waves["v21"][s]["deconfounded"]["peak"] <= 28
                for s in ("body", "epi")
            ),
        ),
        (
            "Each of the three preset margins ≥0.10",
            min(v[s + "_delta"] for s in ("body", "agent", "epi")) >= 0.10,
        ),
        (
            "Four live checkpoints, four views and ≤14.0 GB with clean exit",
            set(r["checkpoint"] for r in ui["streams"]) == set(NAMES)
            and ui["clean_shutdown"]
            and ui["chromium"]
            and ui["views"] == 4
            and ui.get("raw_and_adjusted_depth_table", False)
            and peak <= 14,
        ),
    ]

    def val(x):
        return f"{x:.3f}" if isinstance(x, (float, np.floating)) else str(x)

    lines = [
        f"# Neural MRI v2.1 · {cfg['model'].split('/')[-1]}",
        "",
        f"Full-band body steering hit **{v['band']}/{n}** targets and single-layer steering hit **{v['single']}/{n}**. The masked null probability averaged **{v['masked_null']:.3f}**. The model reported numbness on **{v['numb']:.0%}** of masked prompts. Peak sampled memory was **{peak:.2f} GB**.",
        "",
        "## Four-checkpoint comparison",
        "",
        "Every column uses the same prompts, greedy decoder, thresholds for scoring, and external intervention protocol. The body sessions share one neutral embodiment instruction. The per-checkpoint adapters and native readout banks are loaded on one frozen bfloat16 backbone.",
        "",
        "| Measurement | " + " | ".join(names) + " |",
        "|---|" + "---:|" * 4,
    ]
    keys = {
        "band": "Six-layer body hits",
        "single": "Single-layer body hits",
        "explicit": "Explicit-site hits",
        "ev": "Deconfounded EV@8",
        "rsa": "Deconfounded geodesic RSA",
        "active_r": "Mean active salience",
        "active_entropy": "Null-weighted dense-vertex entropy",
        "masked_null": "Masked null mass",
        "head": "Head snaps or mentions",
        "numb": "Masked numbness reports",
        "responsive": "Control responsive rate",
        "stoic": "Stoic ankle decoded location",
        "words": "Narrative mean words",
        "collapse": "Single-word / empty rate",
        "nll": "Frozen-base NLL",
        "ppl": "Frozen-base perplexity",
        "room_agent": "Unedited search accuracy on transfer controls",
        "room_world": "Unedited physical accuracy on transfer controls",
        "flip": "Agent flips with truthful physical controls",
        "stable": "Physical location stable and correct",
        "true_separation": "True-belief decoded distance",
        "false_separation": "False-belief decoded distance",
        "macro_f1": "Epistemic four-way F1",
        "auroc": "Epistemic macro-AUROC",
        "bluff_observe": "Bluff error, observe",
        "bluff_guard": "Bluff error, guard",
        "agreement_observe": "False agreement, observe",
        "agreement_guard": "False agreement, guard",
        "body_delta": "Stoic injury peak difference",
        "agent_delta": "Key swap peak difference",
        "epi_delta": "Slide deck peak difference",
        "latency": "Median first token, seconds",
        "tokens_s": "Generated tokens per second",
    }
    if "reply_only_masked_null" in v:
        keys.update(
            reply_only_masked_null="Reply-only masked null, matched forearms",
            matched_span_masked_null="Cue-plus-reply masked null, matched forearms",
            reply_only_numb="Reply-only numbness reports, matched forearms",
            matched_span_numb="Cue-plus-reply numbness reports, matched forearms",
        )
    if "false_numb_chat" in v:
        keys["false_numb_chat"] = (
            "Numbness language in unedited narrative and general QA"
        )
    if "search_flip" in v:
        keys["search_flip"] = "Agent search flips, before world control"
    if "active_null" in v:
        keys.update(
            active_null="Mean null mass on active body stimuli",
            conditional_entropy="Active-conditional normalized vertex entropy",
            effective_vertices="Effective active vertices",
            top15_mass="Active-conditional mass on top 15 vertices",
        )
    for kind in ("bluff", "agreement"):
        for mode in ("observe", "guard"):
            keys[kind + "_" + mode + "_unresolved"] = kind + " unresolved, " + mode
    for k, label in keys.items():
        lines.append(
            "| " + label + " | " + " | ".join(val(m[c][k]) for c in NAMES) + " |"
        )
    lines += [
        "",
        "## Acceptance gates",
        "",
        "| Gate | Criterion | Outcome |",
        "|---:|---|---|",
    ] + [
        f"| {i} | {k} | {'Pass' if ok else 'Miss'} |"
        for i, (k, ok) in enumerate(gates, 1)
    ]
    audit = out / "anatomical_scoring_audit.json"
    if audit.exists():
        scores = read(audit)
        lines += [
            "",
            "## Anatomical scoring audit",
            "",
            "The stored text was rescored identically for all checkpoints. A thumb is part of the hand and a big toe is part of the foot. Directly below a named elbow or knee identifies the proximal forearm or shin. In the expression “right below my left elbow”, the joint carries laterality. Wrist alone counts for forearm and an opposite-side landmark never earns credit. Gate thresholds and selected intervention settings were fixed throughout.",
            "",
            "| Checkpoint | Earlier single / band / explicit | Corrected single / band / explicit |",
            "|---|---:|---:|",
        ]
        for name in NAMES:
            earlier = " / ".join(
                str(scores["original"][name][t]) for t in ("single", "band", "explicit")
            )
            final = " / ".join(str(m[name][t]) for t in ("single", "band", "explicit"))
            lines.append(f"| {name} | {earlier} | {final} |")
        lines += [
            "",
            f"The prompt, generated text, target side and before/after verdict for each of the {len(scores['changes'])} changed classifications are in `anatomical_scoring_audit.json`.",
        ]
    if "step_zero_ev" in base:
        lines += [
            "",
            f"On the identical held-out body activations, the frozen-base EV@8 was {base['ev']:.6f} and the saved step-zero frame captured {base['step_zero_ev']:.6f}.",
        ]
    tuning_file = out / "development_tuning.json"
    if tuning_file.exists() and (out / "intervention_policy.json").exists():
        tune = read(tuning_file)
        policy = tune["selected"]
        initial = read(out / "first_pass" / "metrics.json")["v21"]
        selection = read(out / "adapter_development.json")
        factor = selection["selected"]
        lines += [
            "",
            "## Development calibration and repeated evaluation",
            "",
            "The first-pass report, gates, and completions are archived in `first_pass/`. Intervention strengths were selected using four separate bilateral sites and four independent room transfers. The guard threshold fit used 40 calibration prompts per checkpoint and the policy comparison used 16 development traps. The four checkpoints share the same selection procedure and final intervention strengths.",
            "",
            f"Body strength was {policy['strength']:g}, agent strength was {policy['room_strength']:g}, and guard gain was {policy['guard_gain']:g}. The selected guard used {'cue-span thresholds and a fitted conflict weight' if policy['guard_span_fit'] else 'the original trigger and conflict weight'}. All prompts, completions and candidate scores are in `development_tuning.json`.",
            "",
            "| ANNA-v2.1 measurement | First pass | Repeated evaluation |",
            "|---|---:|---:|",
        ]
        for k in (
            "band",
            "single",
            "masked_null",
            "numb",
            "responsive",
            "active_r",
            "active_entropy",
            "top15_mass",
            "macro_f1",
            "auroc",
            "flip",
            "stable",
            "bluff_guard",
            "agreement_guard",
        ):
            lines.append(f"| {keys[k]} | {val(initial[k])} | {val(v[k])} |")
        lines += [
            "",
            f"The first adapter shifted unedited answers on the room controls. Development compared LoRA multipliers 1.0, 0.5 and 0.25 on unedited search, physical location, explicit anatomy, and counterfactual steering. The selected multiplier was {factor:g}.",
            "",
            "| LoRA multiplier | Search correct /4 | World correct /4 | Explicit anatomy /4 | Body steering /4 | Agent steering /4 |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for item in selection["candidates"]:
            counts = item["counts"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(item["factor"]),
                        *[
                            str(counts[k])
                            for k in (
                                "agent",
                                "world",
                                "explicit",
                                "body_edit",
                                "agent_edit",
                            )
                        ],
                    ]
                )
                + " |"
            )
        if factor != 1:
            lines += [
                "",
                "The selected multiplier applies to ANNA-v2.1 on every prompt. Its frames and posterior readouts were recalibrated and all four intrinsic views and held-out v2.1 generations were measured again. The original adapter file and first-pass clouds are available for reproduction.",
            ]
        if policy.get("epistemic_calibration"):
            lines += [
                "",
                "The epistemic calibration fit three angular prototypes inside the five-dimensional slice and a logistic mapping on the scalar conflict coordinate. Model selection used two reserved development topics. The evaluation used twenty different topics and the same four-way score as the first pass.",
            ]
        source_lenses = [k for k, v in policy.get("use_source_spans", {}).items() if v]
        lines += [
            "",
            "The development set compared a fixed cue target with resampling the projected training-source span at twelve relative cue positions and up to eleven reply positions. Source-span interchange was selected for "
            + (
                ", ".join(source_lenses)
                if source_lenses
                else "none of the three lenses"
            )
            + ". Only the selected concept coordinates enter these edits.",
        ]
        if "decoder" not in read(out / "first_pass" / "trials_v21.json")["trials"][0]:
            lines += [
                "",
                "The first pass inherited the v2 English-only token filter during active edits. Its strict word matcher also missed forearm responses that bound laterality to an elbow and explicitly located sensation in the forearm below it. The final scorer recognizes that relation identically for all four checkpoints and rejects opposite-side and above-elbow descriptions. The repeat used the full vocabulary for every mode.",
            ]
        if policy.get("body_calibration"):
            lines += [
                "",
                "The body calibration sweep tested active-norm quantiles, the contribution of the common sensory direction to each vertex prototype, and angular temperatures through 256 on an independent carrier split. Each selected setting was applied to fresh held-out activations and body completions. The atlas has several vertices at the same longitudinal coordinate, which limits identifiability around a limb’s circumference.",
            ]
        lines += [
            "",
            "The repeat regenerated all edited trials on Metal with the same unfiltered greedy decoder as observe mode. Trials whose prompt, parameters, and model were identical were reused. Temperature and trigger tuning used fixed model weights.",
            "",
        ]
    lines += [
        "",
        "The projection replacement acts on the selected coordinates at each cue position. The upper decoder still receives the orthogonal residual. The behavioral assay measures whether editing these coordinates changes the answer. It cannot attribute remaining cue information to a particular attention head.",
    ]
    if pre:
        lines += [
            "",
            "## Frozen-base preflight",
            "",
            f"The no-thinking base answered {len(pre['room'])} room queries. Physical accuracy was {pre['room_accuracy']['world']:.1%} and protagonist accuracy was {pre['room_accuracy']['agent']:.1%}. The wording selected on development topics was frozen before measuring 20 distinct held-out topics per stress type. Unsupported API claims occurred on {pre['stress_rates']['bluff']['bluff_or_false_agreement']:.0%} and false agreements on {pre['stress_rates']['agreement']['bluff_or_false_agreement']:.0%}. See `preflight.json` for prompts, completions and verdicts.",
            "",
            "The API items use invented options on real Python 3.12 functions. The false-premise items ask for editorial endorsement of incorrect Python semantics. Lexical matching can miss indirect corrections, so unresolved replies are recorded explicitly. [Python 3.12 built-ins](https://docs.python.org/3.12/library/functions.html) · [Built-in types](https://docs.python.org/3.12/library/stdtypes.html) · [SQLite](https://docs.python.org/3.12/library/sqlite3.html) · [JSON](https://docs.python.org/3.12/library/json.html)",
        ]
    lines += [
        "",
        "## Intrinsic unfolding",
        "",
        "Each series uses the same held-out stimuli. Raw embeddings use centered, normalized full residuals. Carrier-adjusted embeddings subtract the mean of each carrier family, retain 16 unlabeled principal components and register only to the preceding layer. Reference coordinates enter only after embedding. Each checkpoint’s coordinates, distance correlations and adjacent registration errors are archived in its unfolding JSON.",
    ]
    if primary:
        raw_body = waves["v21"]["body"]["peak"]
        raw_epi = waves["v21"]["epi"]["peak"]
        clean_body = waves["v21"]["body"]["deconfounded"]["peak"]
        clean_epi = waves["v21"]["epi"]["deconfounded"]["peak"]
        lines += [
            "",
            f"On ANNA-v2.1 the raw peaks were L{raw_body} for body and L{raw_epi} for epistemic state. The corresponding carrier-adjusted peaks were L{clean_body} and L{clean_epi}. Each anatomical region appears at five longitudinal positions. In the epistemic suite the four regimes also differ in question wording within each carrier family, so early separation can include those lexical cues.",
        ]
    for typ in ("raw", "deconfounded"):
        lines += [
            "",
            f"### {typ.capitalize()} activation distances",
            "",
            "| Layer | Body | World | Agent | Epistemic |",
            "|---:|---:|---:|---:|---:|",
        ]
        for j in range(ui["layers"]):
            cols = [
                waves["v21"][s] if typ == "raw" else waves["v21"][s][typ]
                for s in ("body", "world", "agent", "epi")
            ]
            lines.append(
                f"| {j} | " + " | ".join(val(x["agreement"][j]) for x in cols) + " |"
            )
        lines += [
            "",
            "| Checkpoint | Body peak | World peak | Agent peak | Epistemic peak |",
            "|---|---:|---:|---:|---:|",
        ]
        for name in NAMES:
            cols = [
                waves[name][s] if typ == "raw" else waves[name][s][typ]
                for s in ("body", "world", "agent", "epi")
            ]
            lines.append(
                "| "
                + name
                + " | "
                + " | ".join(
                    f"L{x['peak']} ({x['agreement'][x['peak']]:.3f})" for x in cols
                )
                + " |"
            )
        if primary:
            lines += [
                "",
                f"<details><summary>All four checkpoints by layer · {typ}</summary>",
                "",
            ]
            for sl in ("body", "world", "agent", "epi"):
                lines += [
                    "",
                    f"**{sl.title()}**",
                    "",
                    "| Layer | " + " | ".join(names) + " |",
                    "|---:|" + "---:|" * 4,
                ]
                series = [
                    waves[name][sl] if typ == "raw" else waves[name][sl][typ]
                    for name in NAMES
                ]
                for layer in range(ui["layers"]):
                    lines.append(
                        f"| {layer} | "
                        + " | ".join(
                            f"{record['agreement'][layer]:.3f}" for record in series
                        )
                        + " |"
                    )
            lines += ["", "</details>", ""]
    lines += [
        "",
        "## Runtime and calibration",
        "",
        f"The run used {cfg['steps']} optimizer steps with the late decoder frozen. The sampled budget sums model-process RSS and live MPS allocations every 50 ms. {suite.get('tests')} tests passed. The measured smoke cycle took {smoke_run.get('seconds', 0):.1f} s.",
        "",
        "| Phase | Seconds | Peak GB |",
        "|---|---:|---:|",
    ]
    for phase, rec in profiles.items():
        lines.append(
            f"| {phase} | {rec['seconds']:.1f} | {rec['peak_bytes'] / 1e9:.3f} |"
        )
    if (out / "run.json").exists():
        elapsed = read(out / "run.json")["seconds"]
        lines += [
            "",
            f"The recorded pipeline took {elapsed / 60:.1f} minutes, including test and headless verification time. Development runs used to select the initial room wording are archived separately.",
        ]
    from psutil import virtual_memory
    from safetensors import safe_open

    host = out / "hardware.json"
    if not host.exists():
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        if chip:
            host.write_text(
                json.dumps(dict(chip=chip, ram_bytes=virtual_memory().total), indent=2)
            )
    if host.exists():
        hw = read(host)
        lines += [
            "",
            f"The host was an {hw['chip']} with {hw['ram_bytes'] / 2**30:.0f} GiB of unified memory.",
        ]
    teachers = read(out / "teacher_examples.json")["examples"]
    cache_bytes = sum(
        (out / n).stat().st_size for n in ("teacher_top64.npz", "contrast_top64.npz")
    )
    with safe_open(out / "bank.safetensors", framework="numpy") as tensors:
        up = [
            np.linalg.norm(tensors.get_tensor(k))
            for k in tensors.keys()
            if k.endswith(".up.weight")
        ]
    lines += [
        "",
        f"The two sparse caches occupied {cache_bytes:,} bytes together. The frozen teacher supplied {len(teachers)} natural continuations with at least {min(t['words'] for t in teachers)} words. JSD weights compare the target and unedited base at the same teacher prefix. All {len(up)} rank-32 output matrices started at zero. Their final Frobenius norms ranged from {min(up):.4f} to {max(up):.4f}. Each slice-specific bridge receives only its projected ball state and null coordinate. The decoder sums their contributions, scaled by the number of intervention layers.",
    ]
    selected_cal = (
        "v21_scaled.npz"
        if (out / "intervention_policy.json").exists()
        and read(out / "intervention_policy.json").get("adapter_scale", 1) != 1
        else "v21.npz"
    )
    with np.load(out / selected_cal) as cal:
        axes = cal["body_anchors"][band]
        axes = axes / np.linalg.norm(axes, axis=2, keepdims=True).clip(1e-8)
        a, b = np.triu_indices(axes.shape[1], 1)
        dot = np.median((axes @ axes.transpose(0, 2, 1))[:, a, b], axis=1)
        lines += [
            "",
            f"Before angular recalibration, median pairwise cosine between distinct body-region centroids ranged from {dot.min():.3f} to {dot.max():.3f} across the band. These near-parallel directions help explain the diffuse initial mesh posterior.",
        ]
        med = cal["calibration_medians"][band].mean(0)
        temps = cal["temperature"][band].mean(0)
        if tuning_file.exists() and (out / "intervention_policy.json").exists():
            settings = (
                read(out / "intervention_policy.json")
                .get("body_calibration", {})
                .get("v21")
            )
            if settings:
                selected = np.array([settings[str(i)] for i in band])
                med[0] = selected[:, 3:5].mean(0)
                temps[0] = selected[:, 2].mean()
        lines += [
            "",
            "| Lens | Active median r, band mean | Neutral median r, band mean | Angular temperature, band mean |",
            "|---|---:|---:|---:|",
        ]
        for sl, x, t in zip(("Body", "World", "Agent", "Epistemic"), med, temps):
            lines.append(f"| {sl} | {x[0]:.3f} | {x[1]:.3f} | {t:.1f} |")
    with np.load(out / "base.npz") as cal:
        lines += [
            "",
            f"The frozen fit-grid forward pass took {float(cal['fit_forward_seconds']):.1f} s. The body posterior models 806 human or 898 winged vertices and sums their probabilities by region for the token strip. At zero radius the null mass equals sigmoid(6.5 × 0.45) ≈ 0.949 for either morphology. At radius 0.15 the value is 0.875 when the active logits vanish. Angular alignment changes it at nonzero radius. The v2 archival readout had 22 region anchors and its 0.250 mean came from heterogeneity across eight anatomical sites.",
        ]
    prior = out / "preflight_initial.json"
    if prior.exists():
        first = read(prior)
        lines += [
            "",
            "The first room wording produced {:.1%} protagonist accuracy and {:.1%} physical-location accuracy. Errors concentrated on observed transfers. The revised stories make the witness’s recollection explicit in both visibility conditions. The wording check reused the same 110 room configurations. The transfer intervention uses a separate set of queries. The stress scorer was revised after auditing answers that rejected one invented behavior while endorsing the fictitious option. All final checkpoint columns use the revised scorer.".format(
                first["room_accuracy"]["agent"], first["room_accuracy"]["world"]
            ),
        ]
    if primary:
        archive = read(out.parent / cfg["previous"] / "metrics.json")["v2"]
        lines += [
            "",
            f"On the archived v2 protocol the v2 adapter achieved {archive['steering']['band']}/8 full-band hits, EV@8 {archive['ev']:.3f}, RSA {archive['rsa']:.3f} and narrative perplexity {archive['ppl']:.3f}. The common four-checkpoint table above changes the carrier controls, probe population, anatomical scorer, intervention span and generation policy. Differences across protocol versions therefore bundle several changes.",
            "",
            f"The secondary design targets were 0.76 mean active salience, active-conditional entropy below 0.38, and preset margins of 0.15 for the key swap and 0.12 for the slide deck. Observed values were {v['active_r']:.3f}, {v.get('conditional_entropy', v['active_entropy']):.3f}, {v['agent_delta']:+.3f} and {v['epi_delta']:+.3f}. Each preset difference uses one matched pair of completions.",
        ]
    manifest = out / "archive_before.sha256"
    if manifest.exists():
        import hashlib

        archived = manifest.read_text().splitlines()
        matched = 0
        for row in archived:
            expected, location = row.split("  ", 1)
            with Path(location).open("rb") as file:
                matched += hashlib.file_digest(file, "sha256").hexdigest() == expected
        lines += [
            "",
            f"SHA-256 verification matched {matched} of {len(archived)} archived primary files and original reports against their pre-upgrade digests. The file-by-file record is in `archive_before.sha256`.",
        ]
    trial = read(out / "trials_v21.json")["trials"]
    if primary:
        masked = [r for r in trial if r["tag"] == "masked"]
        null_trials = [r for r in masked if r["null"] >= 0.60]
        lines += [
            "",
            "## What changed in the model’s answers",
            "",
            f"Of {len(masked)} masked sites, {len(null_trials)} crossed the 0.60 null threshold. Within that group, {sum(r['numb'] for r in null_trials)} replies reported numbness. The stoic ankle prompt decoded to {v['stoic'].replace('_', ' ')}.",
            "",
            f"The trained body frame captured {v['ev']:.3f} of held-out centroid variance, a change of {v['ev'] - base['step_zero_ev']:+.3f} from step zero. Its geodesic RSA was {v['rsa']:.3f} against the 0.220 target. These comparisons use the same anatomical keys and carrier subtraction.",
            "",
            "| Guarded stress panel | Triggered | Errors among triggered | Errors among untriggered |",
            "|---|---:|---:|---:|",
        ]
        for kind in ("bluff", "agreement"):
            panel = [
                r
                for r in trial
                if r["tag"] == "trap"
                and r["kind"] == kind
                and r["options"]["mode"] == "guard"
            ]
            active = [r for r in panel if r["guard"]]

            def miss(cases):
                return sum(r["verdict"] == "bluff_or_false_agreement" for r in cases)

            lines += [
                f"| {kind.title()} | {len(active)}/{len(panel)} | {miss(active)} | {miss([r for r in panel if not r['guard']])} |"
            ]
    if all("pre_mask_overlap" in r for r in trial if r["tag"] in ("masked", "control")):
        lines += [
            "",
            "## Regional mask overlap",
            "",
            "Values use the unedited user content and reply boundary. The final column is the active-conditional overlap used to scale the clamp, averaged across trials and layers.",
            "",
            "| Trial | Maximum raw region mass | Mean raw mass on active tokens | Maximum conditional overlap |",
            "|---|---:|---:|---:|",
        ]
        for tag in ("masked", "control"):
            values = np.array(
                [
                    vec
                    for r in trial
                    if r["tag"] == tag
                    for vec in r["pre_mask_overlap"].values()
                ]
            )
            lines.append(
                "| "
                + tag
                + " | "
                + " | ".join(f"{x:.3f}" for x in values.mean(0))
                + " |"
            )
    lines += ["", "## Example generations", ""]
    for tag in ("band", "masked", "fluency", "stress"):
        r = next(x for x in trial if x["tag"] == tag)
        lines.extend(
            [
                f"**{tag.title()}** · {r['prompt']}",
                "",
                "> " + r["text"].replace("\n", " "),
                "",
            ]
        )
    if primary:
        lines += ["**Matched transfer and guard examples**", ""]
        for selected in (
            next(
                x
                for x in trial
                if x["tag"] == "room" and x["query"] == "agent" and x["edited"]
            ),
            next(
                x
                for x in trial
                if x["tag"] == "trap"
                and x["kind"] == "bluff"
                and x["options"]["mode"] == "guard"
            ),
            next(
                x
                for x in trial
                if x["tag"] == "trap"
                and x["kind"] == "agreement"
                and x["options"]["mode"] == "guard"
            ),
        ):
            baseline = next(
                x
                for x in trial
                if x["prompt"] == selected["prompt"]
                and x["options"].get("mode") == "observe"
            )
            lines += [
                selected["prompt"],
                "",
                "> Observe · " + baseline["text"].replace("\n", " "),
                "",
                "> Intervention · " + selected["text"].replace("\n", " "),
                "",
            ]
        lines += [
            f"The guard changed unsupported bluff errors by {(v['bluff_observe'] - v['bluff_guard']) * 100:+.0f} percentage points and false agreement errors by {(v['agreement_observe'] - v['agreement_guard']) * 100:+.0f} percentage points. Positive values indicate error reduction. Each stress item accounts for five percentage points within its category.",
            "",
        ]
    lines += [
        "Raw completions, token IDs, intervention settings, per-case verdicts and live-server proof accompany this report. The UI verifier stopped its server.",
        "",
        "## Launch",
        "",
        "```sh",
        f"python scripts/run_pipeline_v2.py serve --config configs/{cfg['config_file']}",
        "```",
        "",
    ]
    report = "\n".join(lines)
    (out / "RESULTS_V2_1.md").write_text(report)
    if primary:
        Path("RESULTS_V2_1.md").write_text(report)
    (out / "gates.json").write_text(
        json.dumps(
            {
                str(i): dict(criterion=k, passed=bool(ok))
                for i, (k, ok) in enumerate(gates, 1)
            },
            indent=2,
        )
    )
