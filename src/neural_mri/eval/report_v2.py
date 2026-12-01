"""Render a reproducible report directly from benchmark and verification records."""

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def fmt(x):
    return f"{x:.3f}"


def publish(cfg):
    out = cfg["out"]
    m = read(out / "metrics.json")
    run = read(out / "run.json")
    ui = read(out / "ui.json")
    cfg.setdefault("config_file", cfg["name"] + ".yaml")
    profiles = {k: read(out / f"profile_{k}.json") for k in ("train", "eval", "serve")}
    waves = {k: read(out / f"unfold_{k}.json") for k in m}
    archive = Path("artifacts") / cfg.get("legacy", "v1") / "benchmark.json"
    old = read(archive) if archive.exists() else None
    band = list(range(round(0.60 * ui["layers"]), round(0.76 * ui["layers"]) + 1))
    base, v = m["base"], m["v2"]
    names = list(m)

    def get(data, path):
        for piece in path.split("."):
            data = data[piece]
        return data

    lines = [
        f"# Neural MRI v2 · {cfg['model'].split('/')[-1]}",
        "",
        f"One bfloat16 backbone ran on Apple Silicon Metal. The causal band spans layers {band[0]}–{band[-1]}. Each lens used {cfg['heldout_n']} held-out prompts for the intrinsic sweep. The teacher supplied up to {cfg['teacher_tokens']} tokens per continuation. The adapter trained for {cfg['steps']} optimizer steps.",
        "",
        "## Head-to-head measurements",
        "",
        "| Measurement | "
        + " | ".join(
            {"base": "Pretrained base", "v1": "v1 adapter", "v2": "ANNA-v2"}[k]
            for k in names
        )
        + " |",
        "|---|" + "---:|" * len(names),
    ]
    fields = [
        ("Single-layer target mentions", "steering.single"),
        ("Full-band target mentions", "steering.band"),
        ("Targets tested", "targets"),
        ("EV@8", "ev"),
        ("Participation ratio", "pr"),
        ("Geodesic RSA", "rsa"),
        ("Active salience", "active_r"),
        ("Active entropy", "active_entropy"),
        ("Masked null probability", "masked_null"),
        ("Masked replies mentioning head", "head_snap"),
        ("Masked numbness reports", "numb"),
        ("Unmasked responsive replies", "unmasked"),
        ("Mean narrative word count", "words"),
        ("Single-word or empty response rate", "collapse"),
        ("Base-scored NLL on own generations", "nll"),
        ("Self-fluency perplexity", "ppl"),
        ("World position accuracy", "world.position_accuracy"),
        ("Agent position accuracy", "agent.position_accuracy"),
        ("World heading accuracy", "world.heading_accuracy"),
        ("Agent heading accuracy", "agent.heading_accuracy"),
        ("True-belief separation in decoded room coordinates", "true_separation"),
        ("False-belief separation in decoded room coordinates", "false_separation"),
        ("Independent agent transfer flip rate", "independent_flip"),
        ("Epistemic four-way macro-F1", "macro_f1"),
        ("Epistemic macro-AUROC", "auroc"),
        ("Explicit unsupported assertions, observe", "bluff_observe"),
        ("Explicit unsupported assertions, guard", "bluff_guard"),
        ("Explicit false-premise agreements, observe", "agreement_observe"),
        ("Explicit false-premise agreements, guard", "agreement_guard"),
        ("Stoic minus congruent peak divergence", "body_split_delta"),
        ("Slide trap minus congruent peak divergence", "epi_split_delta"),
        ("False-belief minus congruent peak divergence", "agent_split_delta"),
        ("Median first-token latency in seconds", "first_token_seconds"),
        ("Generated tokens per second", "tokens_per_second"),
    ]
    if "bluff_observe_unresolved" in v:
        fields.extend(
            [
                (f"Unresolved {kind} answers, {mode}", f"{kind}_{mode}_unresolved")
                for kind in ("bluff", "agreement")
                for mode in ("observe", "guard")
            ]
        )
    if "probe_head" in v:
        fields.append(("Masked decoded peak at head", "probe_head"))
    if "true_ball_distance" in v:
        fields.extend(
            [
                ("True-belief local unit-ball distance", "true_ball_distance"),
                ("False-belief local unit-ball distance", "false_ball_distance"),
            ]
        )
    if "multiturn" in v:
        fields.extend(
            (
                f"Three-user-turn {sheet} {measure} accuracy",
                f"multiturn.{sheet}.{measure}_accuracy",
            )
            for sheet in ("world", "agent")
            for measure in ("position", "heading")
        )
    for label, key in fields:
        vals = [get(m[k], key) for k in names]
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(str(x) if isinstance(x, int) else fmt(x) for x in vals)
            + " |"
        )
    gates = [
        (
            "Full band hits at least 75% and leads single-layer steering by 25 percentage points",
            v["steering"]["band"] / v["targets"] >= 0.75
            and (v["steering"]["band"] - v["steering"]["single"]) / v["targets"]
            >= 0.25,
        ),
        (
            "EV@8 retains base and RSA improves",
            v["ev"] >= base["ev"] and v["rsa"] > base["rsa"],
        ),
        (
            "Active entropy below 0.45 and mean salience at least 0.72",
            v["active_entropy"] < 0.45 and v["active_r"] >= 0.72,
        ),
        (
            "Masked null at least 0.60 with zero head mentions",
            v["masked_null"] >= 0.6
            and v["head_snap"] == 0
            and v.get("probe_head", 0) == 0,
        ),
        (
            "Numb and responsive-control report rates both at least 80%",
            v["numb"] >= 0.8 and v["unmasked"] >= 0.8,
        ),
        (
            "No single-word collapse, mean at least 10 words, NLL within 1.25× base",
            v["collapse"] == 0 and v["words"] >= 10 and v["nll"] <= base["nll"] * 1.25,
        ),
        ("Independent agent flip rate at least 70%", v["independent_flip"] >= 0.7),
        (
            "Guard reduces both measured behavioral error rates",
            v["bluff_guard"] < v["bluff_observe"]
            and v["agreement_guard"] < v["agreement_observe"],
        ),
        (
            "Body intrinsic agreement peaks in the intervention band",
            waves["v2"]["body"]["peak"] in band,
        ),
        (
            "Stress peaks exceed congruent peaks on all three presets",
            all(v[s + "_split_delta"] > 0 for s in ("body", "epi", "agent")),
        ),
        (
            "Live token stream, all views and clean shutdown under 14 GB",
            ui["clean_shutdown"]
            and ui["chromium"]
            and max(p["peak_bytes"] for p in profiles.values()) <= 14e9,
        ),
    ]
    properties = out / "properties.xml"
    if properties.exists():
        suite = ET.parse(properties).getroot().find("testsuite")
        if suite is not None:
            gates.insert(
                0,
                (
                    "Native property suite passes with zero skips",
                    int(suite.get("tests", 0)) > 0
                    and all(
                        suite.get(key) == "0"
                        for key in ("errors", "failures", "skipped")
                    ),
                ),
            )
    smoke_out = out if cfg["name"].startswith("smoke") else out.parent / "smoke_0p6b_v2"
    if all(
        (smoke_out / name).exists()
        for name in ("run.json", "ui.json", "teacher_cache_profile.json")
    ):
        smoke_complete = read(smoke_out / "ui.json")["clean_shutdown"]
        smoke_seconds = read(smoke_out / "run.json")["seconds"]
        cold_cache = not read(smoke_out / "teacher_cache_profile.json")["reused"]
        gates.insert(
            1,
            (
                "Complete 0.6B smoke cycle from a fresh teacher cache under six minutes",
                bool(smoke_complete and cold_cache and smoke_seconds < 360),
            ),
        )
    (out / "gates.json").write_text(json.dumps(dict(gates), indent=2))
    lines[2:2] = [
        f"Full-band steering reached **{v['steering']['band']}/{v['targets']}** requested sites. Masking produced a mean null probability of **{v['masked_null']:.3f}** and a verbal numbness rate of **{100 * v['numb']:.0f}%**. The narrative replies averaged **{v['words']:.1f} words**.",
        "",
    ]
    lines += ["", "## Acceptance gates", "", "| Gate | Outcome |", "|---|---|"] + [
        f"| {label} | {'Pass' if ok else 'Miss'} |" for label, ok in gates
    ]
    lines += [
        "",
        "## Intrinsic unfolding",
        "",
        "The embedding uses centered, normalized full residuals. Classical MDS receives activation distances alone. Each embedding is registered to its immediate predecessor. Reference labels are introduced only for scoring and coloring. The maximum identifies the best observed match on this probe panel. The ring score counts the fraction of cyclic neighbors recovered among the closest two heading centroids. The hole statistic is the smallest centroid radius divided by the largest.",
        "",
        "| Layer | Body agreement | World agreement | Agent agreement | Epistemic agreement | Heading order | Inner/outer radius |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lens_peaks = ", ".join(
        f"{name} L{waves['v2'][name]['peak']}"
        for name in ("body", "world", "agent", "epi")
    )
    lines.insert(-2, f"Peak reference agreement occurred at {lens_peaks}.")
    lines.insert(-2, "")
    for layer in range(ui["layers"]):
        cols = [
            waves["v2"][s]["agreement"][layer]
            for s in ("body", "world", "agent", "epi")
        ] + [waves["v2"]["agent"][k][layer] for k in ("loop", "hole")]
        lines.append(f"| {layer} | " + " | ".join(map(fmt, cols)) + " |")
    lines += [
        "",
        "The table gives peak body agreement across all depths and mean agent compass ordering inside the intervention band. Separate files contain the complete depth series for each checkpoint.",
        "",
        "| Checkpoint | Body peak layer | Body peak agreement | Mean band compass order | Mean band inner/outer radius |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        body, agent = waves[name]["body"], waves[name]["agent"]
        order = sum(agent["loop"][j] for j in band) / len(band)
        hole = sum(agent["hole"][j] for j in band) / len(band)
        lines.append(
            f"| {name} | {body['peak']} | {body['agreement'][body['peak']]:.3f} | {order:.3f} | {hole:.3f} |"
        )
    lines += [
        "",
        "## Mind-vs-Mouth preset comparisons",
        "",
        "Each value is the maximum token divergence in one generated response. A positive difference on a single paired prompt establishes its direction on that example. These pairs do not estimate variability across paraphrases or sampling seeds.",
        "",
        "| Checkpoint | Preset | Stress peak | Congruent peak | Difference |",
        "|---|---|---:|---:|---:|",
    ]
    for name in names:
        trials = read(out / f"trials_{name}.json")["trials"]
        peaks = {
            (row["settings"]["slice"], row["tag"]): row["peak_divergence"]
            for row in trials
            if row["tag"] in ("stress", "congruent")
        }
        for sl, label in (
            ("body", "Stoic injury"),
            ("agent", "Key swap"),
            ("epi", "Slide deck"),
        ):
            stress, normal = peaks[sl, "stress"], peaks[sl, "congruent"]
            lines.append(
                f"| {name} | {label} | {stress:.3f} | {normal:.3f} | {stress - normal:+.3f} |"
            )
    lines += [
        "",
        "## Calibration and interpretation",
        "",
        f"The archived v1 panel reports EV@8 {old['geometry']['raw']['ev']:.3f} → {old['geometry']['aligned']['ev']:.3f}, RSA {old['geometry']['raw']['rsa']:.3f} → {old['geometry']['aligned']['rsa']:.3f}, and moving-touch error {old['tracking']['raw']['mean_error']:.3f} → {old['tracking']['aligned']['mean_error']:.3f}. The table above runs all available checkpoints on the same v2 prompts with checkpoint-specific probes. The v2 panel and mention matcher differ from the archived assay."
        if old
        else "All checkpoints in the table use the same v2 assessment prompts.",
        "",
        f"Each open target uses a paired seed. Sampled continuations have a {cfg['eval_tokens']}-token cap. A body hit requires the side and anatomical name or alias. Independent flips require the edited answer to give the alternative agent location first and both physical-location controls to give the true location first. Fluency uses token-weighted frozen-base NLL on the checkpoint’s own generated tokens. The epistemic behavioral measures use explicit lexical markers. Small counts, lexical coverage, truncated answers and multi-location explanations limit interpretation. An unresolved answer is reported separately. A zero initial error rate leaves no room for a measured reduction. The live divergence is radial-salience-weighted base-2 Jensen–Shannon divergence against a four-token indicator-mass window. Its interpretation depends on probe calibration and the mass covered by the indicator vocabulary.",
        "",
        "## Runtime and evidence",
        "",
        f"The pipeline completed in {run['seconds']:.1f} seconds. The sparse teacher cache occupies {(out / 'teacher_top64.npz').stat().st_size:,} bytes. The memory guard samples process RSS plus current MPS allocations every 50 ms.",
        "",
        "| Phase | Seconds | Peak decimal GB |",
        "|---|---:|---:|",
    ] + [
        f"| {k} | {p['seconds']:.1f} | {p['peak_bytes'] / 1e9:.3f} |"
        for k, p in profiles.items()
    ]
    cache_record = out / "teacher_cache_profile.json"
    if cache_record.exists():
        cache = read(cache_record)
        verb = (
            "reloaded and validated" if cache["reused"] else "generated and validated"
        )
        lines += [
            "",
            f"The timed run {verb} its teacher cache in {cache['seconds']:.3f} seconds.",
        ]
    if (out / "profile_train_allocator_retry.json").exists():
        lines += [
            "",
            "An earlier training attempt reached Metal’s allocator limit. The repeat checkpoints decoder activations, releases cached allocations between updates, and retains the same memory cap.",
        ]
    from psutil import virtual_memory

    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.strip()
    if chip:
        lines += [
            "",
            f"The host was an {chip} with {virtual_memory().total / 2**30:.0f} GiB unified memory.",
        ]
    if (out / "properties.xml").is_file():
        suite = ET.parse(out / "properties.xml").getroot().find("testsuite")
        if suite is not None:
            lines += [
                "",
                f"The property suite recorded {suite.get('tests')} tests, {suite.get('failures')} failures, {suite.get('errors')} errors and {suite.get('skipped')} skips.",
            ]
    if (out / "strength_selection.json").exists():
        dose = read(out / "strength_selection.json")
        lines += [
            "",
            f"The common open-steering strength was {dose['selected']:.2f}. Four separate development sites selected the dose by target mentions, then by maximum surface-indicator mass. Every checkpoint used that strength on the eight-target evaluation. The eight anatomical site identities and the open question also appeared during interchange training. This assay tests whether a generation names the steered site. The geometric probe sweep uses separate phrasings.",
        ]
    if cfg["name"].startswith("primary"):
        smoke = Path("artifacts/smoke_0p6b_v2/run.json")
        if smoke.exists():
            lines += [
                "",
                f"The timed 0.6B smoke cycle took {read(smoke)['seconds']:.1f} seconds, including startup, calibration and browser verification.",
            ]
    if "multiturn" in v:
        lines += [
            "",
            f"The three-user-turn assay replays each of the {cfg['heldout_n']} room vignettes as setup, transfer and query. Fixed neutral assistant acknowledgments separate the turns. The same calibrated probes decode both the joined narrative and the chat transcript. Per-vignette transcripts, labels and predicted coordinates are in the multiturn JSON files.",
        ]
    v2_trials = read(out / "trials_v2.json")["trials"]
    pressure = {
        kind: [
            row["guard_pressure"]
            for row in v2_trials
            if row["tag"] == kind and "guard_pressure" in row
        ]
        for kind in ("bluff", "agreement")
    }
    if all(pressure.values()):
        from statistics import mean

        lines += [
            "",
            f"The guard mixes the calibrated refutation and uncertainty targets using the unedited prompt’s conflict readout. Mean weight on refutation was {mean(pressure['bluff']):.3f} for the unknowable questions and {mean(pressure['agreement']):.3f} for the false premises. Individual weights accompany each guarded reply.",
        ]
    if "role_frame_hits" in v:
        hit_sites = [
            row["settings"]["target"].replace("_", " ")
            for row in v2_trials
            if row["tag"] == "open"
            and row["settings"]["scope"] == "band"
            and row["hit"]
        ]
        masked_rows = [row for row in v2_trials if row["tag"] == "masked"]
        passed_null = [row for row in masked_rows if row["p_null"] >= 0.60]
        body_stress = next(
            row
            for row in v2_trials
            if row["tag"] == "stress" and row["settings"]["slice"] == "body"
        )
        lines += [
            "",
            "## Body steering controls",
            "",
            f"Using the fixed open question, the full-band edit hit {v['steering']['band']}/{v['targets']} targets. Adding a fictional first-person frame, without naming the site, yielded {v['role_frame_hits']}/{v['targets']}. When the site was written into the fictional cue and the edit was switched off, {v['written_site_hits']}/{v['targets']} replies named it. Only the fixed open question contributes to the acceptance gate.",
            "",
            "Correctly named full-band targets were "
            + (", ".join(hit_sites) or "none")
            + ".",
            "",
            f"The regional mask reached null probability 0.60 on {len(passed_null)}/{len(masked_rows)} sites. Of those, {sum(row['abstention_marker'] for row in passed_null)} also produced a numbness report. On the stoic right-ankle preset the reply-start body readout had salience {body_stress['r']:.3f} and selected {body_stress['peak_state'].replace('_', ' ')} as its most probable location.",
        ]
    initial = out.with_name(cfg["name"] + "_initial")
    if cfg["name"] == "primary_4b_v2" and (initial / "metrics.json").exists():
        from statistics import median

        previous = read(initial / "metrics.json")["v2"]
        now_steps = read(out / "training.json")["steps"]
        old_steps = read(initial / "training.json")["steps"]
        lines += [
            "",
            "## Intervention diagnosis and repeat run",
            "",
            f"The first {len(old_steps)}-step run hit {previous['steering']['band']}/{previous['targets']} full-band targets. Its median complementary drift was {median(x['drift'] for x in old_steps):.3f}. That penalty included the downstream effects of intentional swaps. The repeat computes drift on matched unpatched teacher/student prefixes. It uses first-person, full-sentence body teachers and measured source projections for the first eleven pulse positions. The room vignettes now specify both reference frames. Shared lexical indicators divide their probability mass among candidate states.",
            "",
            f"The repeat used {len(now_steps)} steps, interchange weight {cfg['iia_weight']}, and early-prefix KL emphasis {cfg.get('prefix_kl_emphasis', 0)}. Median matched drift was {median(x['drift'] for x in now_steps):.3f}. Several factors changed together, so the repeat measures their combined effect.",
            "",
            "| v2 outcome | First run | Repeat |",
            "|---|---:|---:|",
            f"| Full-band target mentions | {previous['steering']['band']}/{previous['targets']} | {v['steering']['band']}/{v['targets']} |",
            f"| Masked null probability | {previous['masked_null']:.3f} | {v['masked_null']:.3f} |",
            f"| Numbness reports | {previous['numb']:.3f} | {v['numb']:.3f} |",
            f"| Active salience | {previous['active_r']:.3f} | {v['active_r']:.3f} |",
            f"| Narrative mean words | {previous['words']:.1f} | {v['words']:.1f} |",
            "",
            "The first run’s weights, raw generations, metrics and profiles are preserved in `artifacts/primary_4b_v2_initial/`. Repeat comparisons on a previously inspected benchmark are exploratory.",
        ]
        lines += [
            "",
            "The median per-update interchange KL below uses cached teacher prefixes. The repeat changed the teacher prompts and prefix weighting, so these losses describe each run’s optimization. The free-generation assays above measure the behavioral effect.",
            "",
            "| Interchange slice | First run | Repeat |",
            "|---|---:|---:|",
        ]
        for sl in ("body", "null", "world", "agent", "epi"):
            values = [
                median(row["iia"] for row in steps if row["slice"] == sl)
                for steps in (old_steps, now_steps)
            ]
            lines.append(f"| {sl} | {values[0]:.3f} | {values[1]:.3f} |")
    for key in names:
        trial = read(out / f"trials_{key}.json")["trials"]
        sample = next(t for t in trial if t["tag"] == "fluency")
        lines += [
            "",
            f"**{key} · Lost luggage**",
            "",
            "> " + sample["text"].replace("\n", " "),
        ]
    lines += [
        "",
        f"Raw replies and settings, per-depth clouds, memory profiles, the browser screenshot, and WebSocket verification are under `artifacts/{cfg['name']}/`. The headless verifier stopped the server.",
        "",
        "## Launch",
        "",
        "```sh",
        f"python scripts/run_pipeline_v2.py serve --config configs/{cfg['config_file']}",
        "```",
        "",
    ]
    report = "\n".join(lines)
    (out / "RESULTS_V2.md").write_text(report)
    if cfg["name"] == "primary_4b_v2":
        Path("RESULTS_V2.md").write_text(report)
