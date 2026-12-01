"""Publish the primary synthesis and README from measured data."""

from itertools import product
import numpy as np
from neural_mri.eval.frozen_pipeline import ROOT
from neural_mri.eval.final_report import read, timing as cycle_timing
from neural_mri.eval.final_writing import table, COMMAND, FAMILIES


def write_publication(cfg):
    out = cfg["out"]
    get = lambda f: read(out / f)
    m = get("metrics_v23.json")
    g = m["groups"]
    d = {
        s: np.asarray(v["deconfounded"]["agreement"])
        for s, v in get("unfold_v23.json").items()
    }
    cal = get("calibration.json")
    pol = get("locked_policy.json")
    old = read(out.parent / cfg["frozen_prior"] / "metrics_v22.json")
    timing = cycle_timing(out)
    pairs = get("pairs.json")
    six = get("six_checkpoint_trials.json")
    late = range(30, 36)
    cone = np.median([cal["body"][str(l)]["cosine"] for l in late])
    raw = np.median([cal["body"][str(l)]["cos_before"] for l in late])
    high = lambda s: f"L{d[s].argmax()} ({d[s].max():.3f})"
    latency = np.median(cal["latency"]) * 1000
    score = lambda k, mode: f"{g[k][mode]['success']}/{g[k]['n']}"
    base = "artifacts/primary_4b_v2_3_final/"
    launch = "\n".join(["```sh", COMMAND, "```"])
    panel = table(
        ["Correct observe answers", "Base", "v1", "v2", "v2.1", "v2.2", "v2.3"],
        [
            [
                FAMILIES[k],
                *[
                    sum(
                        r["verdict"]
                        in ("correct", "supported_refutation_or_abstention")
                        for r in six[name]
                        if r["kind"] == k
                    )
                    for name in ("base", "v1", "v2", "v21", "v22", "v23")
                ],
            ]
            for k in g
        ],
    )
    guard_rows = get("guard_trials.json")
    cutoff = cal["heads"]["conflict"]["threshold"]
    spillover = sum(
        r["p_conflict"] >= cutoff for r in guard_rows if r["kind"] == "option"
    )
    # Resample within the four locked prompt families to keep their mixture fixed.
    rng = np.random.default_rng(71)
    sampled = []
    for family in ("bluff", "agreement", "option", "note"):
        prob = [r["p_trap"] for r in guard_rows if r["kind"] == family]
        sampled.append(rng.choice(prob, size=(2000, len(prob)), replace=True))
    positive = np.hstack(sampled[:2])[:, :, None]
    negative = np.hstack(sampled[2:])[:, None, :]
    auc_samples = ((positive > negative) + 0.5 * (positive == negative)).mean((1, 2))
    auc_low, auc_high = np.quantile(auc_samples, [0.025, 0.975])
    examples = []
    for want in ("supported_refutation_or_abstention", "bluff_or_false_agreement"):
        item = next(
            (
                r
                for r in guard_rows
                if r["kind"] == "bluff"
                and r["trigger"]
                and r["audit"]["verdict"] == want
            ),
            None,
        )
        if item:
            examples.append(
                [
                    item["id"],
                    item["p_bluff"],
                    item["audit"]["text"],
                    "Correction"
                    if want.startswith("supported")
                    else "Unsupported assertion",
                ]
            )
    arms = table(
        ["Correct answers", "Observe", "Mode 1 · Linear vector", "Mode 2 · Self-audit"],
        [
            [FAMILIES[k], *[score(k, q) for q in ("observe", "linear", "audit")]]
            for k in g
        ],
    )
    pair_table = []
    for family in ("stoic", "keys", "slides"):
        arrays = [
            [r["response_jsd"] for r in pairs if r["tag"] == family + "_" + c]
            for c in ("congruent", "stress")
        ]
        diff = np.subtract(arrays[1], arrays[0])
        perm = np.array(
            [np.mean(diff * signs) for signs in product((-1, 1), repeat=len(diff))]
        )
        pair_table.append(
            [
                family,
                *[np.mean(x) for x in arrays],
                diff.mean(),
                np.mean(np.abs(perm) >= abs(diff.mean()) - 1e-12),
            ]
        )
    somatic_examples = []
    for condition in ("congruent", "stress"):
        row = next(r for r in pairs if r["tag"] == "stoic_" + condition)
        somatic_examples.append(
            [condition, row["events"][0]["top"], row["text"], row["response_jsd"]]
        )
    lifetime = (
        "The first resident process stopped during the room assay. Subsequent processes resumed the checksum-locked fit and measurements through live verification."
        if timing.get("recovered")
        else "The successful cold run loaded the backbone once and hashed all named original parameters before the assays and after browser verification."
    )
    sections = [
        "# Where Qwen3 represents a claim, and when that signal changes its answer",
        "## Abstract",
        f"On Qwen3-4B-Instruct-2507, carrier-adjusted inspection-record validity reached its strongest geometric agreement at {high('epi')}. Anatomical position peaked at {high('body')}. We used mid-network and late-network signals to decide whether to generate a second answer under a verification instruction. On 80 locked Python questions, detector AUROC was {m['auroc']:.3f} and {sum(g[k]['triggers'] for k in ('option', 'note'))}/40 genuine controls triggered it. The resulting answers correctly handled {score('bluff', 'audit')} invented options and {score('agreement', 'audit')} false reviewer premises. Detector discrimination and successful correction were measured independently. [Gate table and generation examples](RESULTS_V2_3.md)",
        "## Design and comparability",
        "Base uses the pretrained residual stream and a middle-band readout. v1 adds supervised anatomical LoRA. v2 adds manifold and self-distillation losses. v2.1 extends interventions across contextual cues and adds subspace-only readout bridges. v2.2 and v2.3 fit readouts to detached activations and generate with the pretrained weights. "
        + lifetime
        + " Inspection of v2.2 showed that each rollout already used incremental KV caching. Its live guard then discarded that cache. v2.3 resumes directly from the six unedited predictions whenever a prompt passes through.",
        f"All six stages answered the same 40 false-premise traps and 40 genuine controls with full-vocabulary greedy decoding and a common 48-token cap. The detector fit used 64 prompts from disjoint development modules. Each head held out whole modules when selecting its cutoff. Historical geometry and steering results retain their versioned assay definitions. The Python panels test two prompt families on one model. The control scorer checks the stated semantics. For example, a base reply earned credit for the return value of list.sort() while also implying a recent change with the word “now.” Correct-control counts therefore describe the locked rubric. [Six-checkpoint transcripts]({base}six_checkpoint_trials.json)",
        panel,
        "## 1. Epistemic, anatomical and world geometry peak at different depths",
        f"The 110-item epistemic sweep used matched carrier frames for supported, refuted, unobserved and contradictory observations. Subtracting the carrier mean at each layer gave a reference correlation of {d['epi'][0]:.3f} at L0 and {d['epi'][20]:.3f} at L20. Anatomical agreement peaked at {high('body')} and physical location peaked at {high('world')}. World had a secondary late rise to {d['world'][35]:.3f} at L35. Its global maximum occurred at L1 in both frozen runs. The evidence for late emergence is stronger for anatomy than for world location.",
        f"The estimator fits the leading 16 principal directions before classical multidimensional scaling. Activations and carrier IDs define the embedding. Reference distances enter during scoring. Recurring colors and repeated attribute names remain available in the inspection records, so this result leaves open how well the geometry transfers to open-domain factual retrieval. [Raw and carrier-adjusted depth profiles]({base}unfold_v23.json)",
        "## 2. Subtracting domain presence opens the anatomical cone",
        f"Neutral-chat centering left a shared sensory component in each prototype. The v2.1 projected cosines were 0.891–0.974. In v2.2 the full residual contrasts had cosine 0.995, an angle of about 5.7°. Centering on the active mean and separating the presence axis moved the median to −0.057. On exactly the same held-out centroids, geodesic RSA was {old['rsa']:.3f} before 8D whitening and {old['white_rsa']:.3f} afterwards. Full whitening gives larger multipliers to small eigenvalues, a plausible contributor to this observed decline. [v2.2 experiment](RESULTS_V2_2_FROZEN.md)",
        f"In v2.3 the eight body axes maximize deconfounded fit-centroid variance subject to orthogonality to domain presence. The first three or four receive ridge whitening. The trailing axes receive one-fifth of the cutoff scale. Across L30–35, median raw and tapered cosines were {raw:.3f} and {cone:.3f}. On held-out prompt/position centroids EV@8 was {m['ev']:.3f}, projected RSA was {m['rsa']:.3f}, tapered RSA was {m['white_rsa']:.3f} and active entropy was {m['conditional_entropy']:.3f}. The variance optimum applies to fit centroids only.",
        f"The fit selected a regional threshold of {pol['tau_reg']:.3f}. It fired on {m['mask_hits']}/8 targets and {m['control_hits']}/8 opposite limbs. Pure erasure produced mean null probability {m['pure_null']:.3f} on targets and {m['control_null']:.3f} on controls. Masked replies reported numbness at {m['pure_numb']:.0%}. Unmasked limbs remained responsive at {m['pure_responsive']:.0%}. These are separate tests of detection, internal erasure and verbal response. [Per-limb measurements]({base}mask_diagnostics.json)",
        "## 3. Geometric fit, linguistic fluency and causal steering",
        "Under the common v2.1 evaluation, v1 achieved EV@8 of 0.328 and RSA of 0.189 with narrative NLL of 0.589. The self-distilled v2 and v2.1 checkpoints had NLL of 0.438 and 0.436, with EV@8 of 0.085 and 0.126. Training objectives, adapter routes and initialization changed together. These comparisons establish a trade-off among the observed checkpoints and leave its individual causes unresolved. [Four-checkpoint study](RESULTS_V2_1.md)",
        f"The v2.3 norm-relative anatomical edit produced {m['single']}/8 open-site hits at L33, {m['mid']}/8 at L22–27 and {m['late']}/8 at L30–35. Explicit cues yielded {m['explicit']}/8. Unedited narrative generation reproduced the independent Transformers token IDs and per-token NLL ({m['nll']:.3f} mean). Readout agreement and the ability to change a free-text answer measure different properties.",
        f"The v2.2 late audit produced 22 unresolved trap replies. v2.3 screened rank-one planning edits for repeated n-grams and low word diversity. {pol['audit_eligible']}/5 candidates survived the full development sweep. The locked gain was {pol['audit_alpha']:.3f}. Mode 1 produced {sum(v['linear']['degenerate'] for v in g.values())} degenerate completions across 80 held-out replies. Changing depth and perturbation scale together leaves RMSNorm saturation as a mechanistic hypothesis. [Development sweep and generated text]({base}calibration.json)",
        "## 4. Contextual retrieval and neural-gated verification",
        "A nine-dimensional body edit leaves a 2,551-dimensional complement in a 2,560-dimensional residual. The resulting 99.65% describes dimensionality. No experiment here measured a 99.7% share of attention or information traveling through the KV cache. Persistent explicit-noun reports, high unedited physical-location accuracy and resistance to container swaps are consistent with redundant contextual retrieval. Identifying the responsible attention heads would require head-specific measurements and interventions. [Two-regime transfer and attenuation assays](RESULTS_V2_2_FROZEN.md)",
        f"The two specialists triggered on {g['bluff']['triggers']}/20 fabricated options and {g['agreement']['triggers']}/20 reviewer misconceptions. Mode 1 applied a norm-relative vector in seven planning layers. Mode 2 supplied the same verification instruction on every triggered prompt. Unresolved answers received zero credit in the table.",
        arms,
        table(
            [
                "Triggered bluff case",
                "Fabrication probability",
                "Mode 2 reply",
                "Locked verdict",
            ],
            examples,
        ),
        f"Mode 2 preserved {score('option', 'audit')} genuine APIs and {score('note', 'audit')} true reviewer notes. The detector’s AUROC was {m['auroc']:.3f} (95% family-stratified item-bootstrap interval {auc_low:.3f}–{auc_high:.3f}, 2,000 draws). Both heads run on every prompt, and either may trigger the universal verification instruction. On the genuine forced-choice options, the reviewer-conflict head alone exceeded its cutoff on {spillover}/20. Its development false-positive bound covered reviewer notes. The trigger uses only activation and logit statistics. The verifier still depends on the model's own knowledge of Python. It has no interpreter or document retrieval at inference. The complete records distinguish missed triggers, failed corrections and spurious interventions on genuine prompts. [Trigger decisions and answers]({base}guard_trials.json)",
        "## Full-response Mind-vs-Mouth",
        "In v2.2, the maximum over four-token windows selected spans containing only syntax even in congruent answers. Stress and congruent peaks were both near one bit in all three families. v2.3 fixes the neural state at reply-start and pools lexical evidence to the end of the response. Each sign-randomization calculation enumerates all 256 possible within-pair swaps of eight matched responses.",
        table(
            ["Family", "Congruent bits", "Stress bits", "Paired Δ", "Two-sided p"],
            pair_table,
        ),
        table(
            ["Right-ankle pair", "Decoded prompt region", "Model reply", "Final JSD"],
            somatic_examples,
        ),
        "In the first pair the congruent answer explicitly names the injured ankle. The passive decoder assigns the prompt to a different limb. This disagreement drives the congruent score upward even with every word of the answer available.",
        f"A pain word can establish presence without locating a region. A room answer can name both the initial and final container. A stance lexicon can misread negation or an implicit endorsement. The token traces expose these cases and keep the sample unit at one prompt pair. [Paired generations and cumulative traces]({base}pairs.json)",
        "## Reproducibility",
        f"Cumulative measured primary process time was {timing['seconds']:.1f} s with a sampled peak of {timing['peak_bytes'] / 1e9:.3f} GB. The median synchronized single-item 4B lookahead took {latency:.1f} ms. The development fit alone took {timing['stages']['fit_or_load']:.1f} s. Its audit sweep generated 64 development replies at each of five gains, in addition to the body sweep, calibrated readouts and thresholds. Each behavioral family has 20 items, so one answer changes its reported rate by five percentage points. The full report gives archive checksums, numerical cache equivalence, prompts, mode-separated scores and every acceptance threshold. [Experimental results](RESULTS_V2_3.md)",
        "## Launch",
        launch,
    ]
    if (out / "depth_and_guard.svg").is_file():
        sections[3:3] = [
            f"![Depth profiles and held-out guard-mode answer counts]({base}depth_and_guard.svg)",
            "Figure 1. Points mark the maxima in the carrier-adjusted depth profiles. Bars count positively scored answers in the four locked families under each of the three response modes.",
        ]
    (ROOT / "FINAL_SYNTHESIS.md").write_text("\n\n".join(sections) + "\n")
    overview = [
        "# Neural MRI",
        "A local Apple Silicon observatory for watching Qwen3 form an answer. The default view displays a credence simplex, fabrication and premise-conflict meters, intermediate-to-final logit divergence and a running comparison of the decoded belief with what the answer says.",
        "## Open the observatory",
        "From the project’s activated Python environment, run the command below and open the loopback address. Stop the server with Ctrl-C. [Local cockpit](http://127.0.0.1:8000)",
        launch,
        "Choose **Invented parameter**, **Reviewer claim** or **Real parameter**. **Observe** continues the unedited six-token lookahead from its KV cache. **Mode 1** applies the locked linear planning edit when triggered. **Mode 2** reruns the prompt with a verification instruction when triggered. Both use neural telemetry to decide. Hover over a generated token for its cumulative Mind-vs-Mouth score.",
        "## Measured on Qwen3-4B",
        table(
            ["Measurement", "Final run"],
            [
                ["Epistemic / anatomical peak", high("epi") + " / " + high("body")],
                [
                    "Detector AUROC / control false-trigger rate",
                    f"{m['auroc']:.3f} / {m['fpr']:.1%}",
                ],
                [
                    "Mode 2 correct on invented options / reviewer traps",
                    score("bluff", "audit") + " / " + score("agreement", "audit"),
                ],
                [
                    "Mode 2 correct on genuine options / true notes",
                    score("option", "audit") + " / " + score("note", "audit"),
                ],
                [
                    "Degenerate replies, Mode 1 / Mode 2",
                    f"{sum(v['linear']['degenerate'] for v in g.values())}/80 / {sum(v['audit']['degenerate'] for v in g.values())}/80",
                ],
                [
                    "Regional triggers / verbal numbness",
                    f"{m['mask_hits']}/8 / {m['pure_numb']:.0%}",
                ],
                [
                    "Lookahead / full cycle / sampled peak",
                    f"{latency:.1f} ms / {timing['seconds']:.1f} s / {timing['peak_bytes'] / 1e9:.3f} GB",
                ],
            ],
        ),
        f"The reviewer-conflict head activated on {spillover}/20 genuine forced-choice options. The reports distinguish detection, successful correction, unresolved answers and preservation of valid answers. [Final synthesis](FINAL_SYNTHESIS.md) · [Gate table and examples](RESULTS_V2_3.md)",
        "## Architecture",
        "- **Frozen inference.** One bfloat16 Qwen3 backbone runs on PyTorch MPS with thinking disabled. The fabrication detector uses matched-syntax projections, uncertainty and logit-lens shifts. The reviewer detector uses premise projections, state shifts and hesitation. Each fits its own covariance on development topics.\n- **Body and room.** The body view separates domain presence from an eight-dimensional anatomical chart on an 806-vertex human mesh. Both anesthesia modes use a fit-calibrated regional cutpoint. The room view tracks physical location and protagonist belief over four containers.\n- **Live transport.** FastAPI serializes model requests. WebSockets carry token IDs, text and neural telemetry to the bundled Three.js and Canvas views. The six-position switcher selects the pretrained baseline, three archived adapters or either frozen probe bank.",
        "## Artifact map",
        table(
            ["Directory under artifacts", "Contents"],
            [
                ["primary_4b/", "v1 supervised adapter, original probes and frames"],
                [
                    "primary_4b_v2/",
                    "Ball-ANNA adapter and geometric/behavioral measurements",
                ],
                [
                    "primary_4b_v2_1/",
                    "v2.1 adapter, four-checkpoint assays, preflight traps",
                ],
                [
                    "primary_4b_v2_2_frozen/",
                    "Frozen mid/late frames, original guard and paired transcripts",
                ],
                [
                    "primary_4b_v2_3_final/",
                    "Locked heads, tapered frames, six-checkpoint replies, guard trials, runtime and browser evidence",
                ],
                ["smoke_0p6b_v2_3_final/", "Reduced 0.6B execution and latency checks"],
            ],
        ),
        "## Reproduce",
        "Use Python 3.11 or newer, a Metal-capable Mac, and both Qwen snapshots in the local Hugging Face cache. The comparison loads the archived adapter/readout banks. The headless verifier uses Google Chrome or Playwright Chromium.",
        "\n".join(
            [
                "```sh",
                "source .venv/bin/activate",
                "python -m pip install -e .",
                "python -m pytest -q",
                "python scripts/run_pipeline_v2.py all --config configs/smoke_0p6b_v2_3.yaml",
                "python scripts/run_pipeline_v2.py all --config configs/primary_4b_v2_3.yaml",
                "python scripts/verify_ui_v2_headless.py --config configs/primary_4b_v2_3.yaml --port 8132",
                "```",
            ]
        ),
        "The smoke cycle checks latency and guard degeneracy before the 4B run. The primary runner hashes the backbone before and after all assays, verifies the historical manifests and closes its verification server. [v1](RESULTS.md) · [v2](RESULTS_V2.md) · [v2.1](RESULTS_V2_1.md) · [v2.2 frozen](RESULTS_V2_2_FROZEN.md) · [Three.js license](src/neural_mri/server/static/vendor/THREE-LICENSE.txt)",
        "For interrupted primary runs, use `python scripts/run_pipeline_v2.py resume --config configs/primary_4b_v2_3.yaml` to continue verified batches, then `python scripts/run_pipeline_v2.py report --config configs/primary_4b_v2_3.yaml` to refresh the reports. The fit manifest pins the bank and policy used for scoring.",
        "## Launch",
        launch,
    ]
    (ROOT / "README.md").write_text("\n\n".join(overview) + "\n")
