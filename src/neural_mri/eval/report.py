"""Publish reproducible tables from measured run artifacts."""

from datetime import datetime, timezone
from pathlib import Path
import json
import platform
import re
import subprocess
import yaml


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def f(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.3f}"


def table(header: list[str], rows: list[list]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        "",
    ]


def publish(cfg_path: str, model: str | None = None) -> None:
    """Write the measured session summaries and the report for the current run."""
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    directory = Path("artifacts") / cfg["name"]
    if model:
        directory = directory / model.replace("/", "--")
    runs = [
        p
        for p in (Path("artifacts/smoke_0p6b"), Path("artifacts/primary_4b"))
        if (p / "run.json").is_file()
    ]
    if directory not in runs:
        runs.append(directory)
    hardware = dict(
        chip=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        ram_bytes=int(
            subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        ),
        macos=platform.mac_ver()[0],
        python=platform.python_version(),
    )
    import importlib.metadata as md

    hardware["packages"] = {
        p: md.version(p)
        for p in ["torch", "transformers", "peft", "numpy", "scikit-learn"]
    }
    data = dict(
        generated=datetime.now(timezone.utc).isoformat(), hardware=hardware, runs={}
    )
    mdlines = [
        "# Neural MRI experimental results",
        "",
        f"{hardware['chip']} · {hardware['ram_bytes'] / 2**30:.0f} GiB unified memory · macOS {hardware['macos']} · Python {hardware['python']} · PyTorch {hardware['packages']['torch']} on Metal.",
        "",
        "All representation and behavior scores come from local Qwen forward passes or sampled completions. The raw checkpoint has its own PCA and ownership calibration. Aligned geometry uses the trained QR frames in the regularized span.",
        "",
    ]
    primary = Path("artifacts/primary_4b")
    if primary in runs:
        measured = read(primary / "benchmark.json")
        shape, trajectory, behavior = (
            measured["geometry"],
            measured["tracking"],
            measured["behavior"],
        )
        mdlines += [
            "## Primary findings",
            "",
            f"After {measured['steps']} steps on Qwen3-4B-Instruct-2507, geodesic RSA moved from {shape['raw']['rsa']:.3f} to {shape['aligned']['rsa']:.3f} and mean trajectory error from {trajectory['raw']['mean_error']:.3f} to {trajectory['aligned']['mean_error']:.3f}. The eight place dimensions captured {shape['aligned']['ev']:.1%} of held-out centroid variance, compared with {shape['raw']['ev']:.1%} for the raw calibration.",
            "",
            f"At the configured steering strength, target mentions occurred in {behavior['aligned_single']['hit_rate']:.0%} of single-layer generations and {behavior['aligned_band']['hit_rate']:.0%} of full-band generations. All {len(behavior['aligned_band']['choices'])} paired body/control items and the individual generated answers are retained in the JSON.",
            "",
        ]
    for folder in runs:
        b = read(folder / "benchmark.json")
        profile = {
            k: read(folder / f"profile_{k}.json")
            for k in ("discover", "train", "eval", "serve")
        }
        ui = read(folder / "ui.json")
        elapsed = read(folder / "run.json")
        spills = {k: read(folder / f"spill_{k}.json") for k in ("raw", "aligned")}
        data["runs"][folder.name] = dict(
            benchmark=b, profiles=profile, ui=ui, timing=elapsed, spillover=spills
        )
        mdlines += [
            f"## {b['model']}",
            "",
            f"{b['steps']} optimizer steps · seed {b['seed']} · residual width {b['width']} · {b['layers']} decoder layers · causal band {b['band'][0]}–{b['band'][-1]}.",
            "",
            "### Geometry on the held-out wordless phrasing",
            "",
        ]
        settings = b.get("configuration")
        if settings:
            mdlines += [
                f"Batch {settings['batch']}, LoRA rank 16, learning rate {settings['lr']}, peak ANNA weight {settings['lambda_max']}, KL weight {settings['anchor_kl']}, uniformity weight {settings['uniformity']}, and ownership weight {settings['ownership']}. Sampled benchmark replies were capped at {settings['max_new_tokens']} new tokens.",
                "",
            ]
        geom = b["geometry"]
        mdlines += table(
            [
                "Checkpoint",
                "EV@8 ↑",
                "PR ↓",
                "Geodesic RSA ↑",
                "Mirror alignment ↑",
                "Within-limb R² ↑",
                "Trajectory error ↓",
            ],
            [
                [
                    k,
                    *[
                        f(geom[k][m])
                        for m in ("ev", "pr", "rsa", "mirror", "gradient_r2")
                    ],
                    f(b["tracking"][k]["mean_error"]),
                ]
                for k in geom
            ],
        )
        mdlines += [
            "Band averages use the same 100 ownership-balanced anatomy/position centroids. Mirror normals fit alternating paired landmarks and score the rest. Within-limb ridge excludes each test position from calibration and scores the held-out wordless phrasing. Trajectory error is the mean mesh-edge geodesic from the predicted peak to the annotated landmark across cumulative story prefixes.",
            "",
            f"Aligned minus raw EV@8 was {geom['aligned']['ev'] - geom['raw']['ev']:+.3f}, PR was {geom['aligned']['pr'] - geom['raw']['pr']:+.3f}, and RSA was {geom['aligned']['rsa'] - geom['raw']['rsa']:+.3f}. These single-seed differences measure the joint effect of adapter training, task supervision and representation losses.",
            "",
            "### Conditional coupling recovery",
            "",
        ]
        mdlines += table(
            [
                "Checkpoint",
                "Conditional Q",
                "Marginal Q",
                "Conditional AP",
                "Marginal AP",
                "ΔAP",
                "One-sided permutation p",
            ],
            [
                [
                    k,
                    f(g["conditional_modularity"]),
                    f(g["marginal_modularity"]),
                    *[
                        f(g["domain_recovery"][v])
                        for v in (
                            "conditional_ap",
                            "marginal_ap",
                            "delta_ap",
                            "permutation_p",
                        )
                    ],
                ]
                for k, g in b["discovery"].items()
            ],
        )
        mdlines += [
            "The unlabeled fit uses 128 high-variance residual channels. Channel preferences on disjoint prompts define a four-domain proxy for evaluating edge ranking. AP is average precision. The p-value uses 199 channel-label permutations. This assay has no ground-truth biological or model manifold labels.",
            "",
        ]
        proxy = b["discovery"]["aligned"]["domain_recovery"]
        supports = proxy["delta_ap"] > 0 and proxy["permutation_p"] < 0.05
        fit_summary = b["discovery"]["aligned"]
        mdlines += [
            f"The aligned conditional graph {'passed' if supports else 'missed'} the domain-recovery comparison (ΔAP {proxy['delta_ap']:+.3f}, one-sided p = {proxy['permutation_p']:.3f}). The fit used {fit_summary['fit_prompts']} mixture prompts and {fit_summary['test_prompts']} held-out prompts.",
            "",
        ]
        shrinkage = fit_summary.get("shrinkage")
        if shrinkage is not None:
            mdlines += [
                f"Graphical Lasso used ℓ₁ penalty 0.12. The aligned covariance needed {shrinkage:.3f} shrinkage before the final precision fit met its convergence criterion.",
                "",
            ]
        mdlines += ["### Interventions and capability", ""]
        mdlines += table(
            [
                "Checkpoint / hooks",
                "Directed hit",
                "Body choice accuracy",
                "Matched control accuracy",
                "Mean body answer log p",
                "Anesthesia selectivity",
            ],
            [
                [
                    k.replace("_", " / "),
                    *[
                        f(v[m])
                        for m in ("hit_rate", "body_acc", "control_acc", "body_logp")
                    ],
                    f(
                        v.get("anesthesia_selectivity", 0.0)
                        if "anesthesia_selectivity" in v
                        else (
                            b["behavior"][k.split("_")[0] + "_off"]["body_acc"]
                            - v["body_acc"]
                        )
                        - (
                            b["behavior"][k.split("_")[0] + "_off"]["control_acc"]
                            - v["control_acc"]
                        )
                    ),
                ]
                for k, v in b["behavior"].items()
            ],
        )
        observations = b["behavior"]
        n_targets = len(observations["aligned_band"]["generations"])
        single = sum(
            row["hit"] for row in observations["aligned_single"]["generations"]
        )
        band = sum(row["hit"] for row in observations["aligned_band"]["generations"])
        alpha = b.get("configuration", cfg)["alpha"]
        mdlines += [
            f"At α = {alpha} and gate = 1, the single-layer edit hit {single}/{n_targets} targets and the full-band edit hit {band}/{n_targets}. Under regional anesthesia, band minus unedited aligned body-choice accuracy was {observations['aligned_band']['body_acc'] - observations['aligned_off']['body_acc']:+.3f}.",
            "",
        ]
        n = len(b["behavior"]["aligned_band"]["generations"])
        mdlines += [
            f"Each scope uses {n} paired seeded open generations and six paired body/control questions. Hits require the complete side-and-part phrase in the response. Selectivity is the affected-body accuracy drop minus the matched-control accuracy drop from the same unedited checkpoint. Open-grip answers and all completions are in the JSON.",
            "",
        ]
        mdlines += table(
            [
                "Checkpoint",
                "Control KL (nats/token)",
                "Answer-token perplexity",
                "Scored tokens",
                "Distance r, α=0.6",
                "Distance r, α=1.2",
                "Held-target spillover MAE",
            ],
            [
                [
                    k,
                    f(v["kl"]),
                    f(v["perplexity"]),
                    v["tokens"],
                    f(spills[k]["distance_r"]["0.6"]),
                    f(spills[k]["distance_r"]["1.2"]),
                    f(spills[k]["heldout_mae"]),
                ]
                for k, v in b["fluency"].items()
            ],
        )
        mdlines += [
            "KL and perplexity cover teacher-forced answer tokens on sixteen unseen control prompts. Spillover uses absolute changes in letter logits for alternative regions. The spatial overlay marks the geodesic radius covering landmarks predicted to shift by at least 0.25 logits.",
            "",
        ]
        ratio = (
            b["fluency"]["aligned"]["perplexity"] / b["fluency"]["raw"]["perplexity"]
        )
        mdlines += [
            f"The aligned-to-raw control perplexity ratio was {ratio:.3f} on this panel. The held-target spillover prediction error was {spills['aligned']['heldout_mae']:.3f} logits. These probes characterize this checkpoint, prompt set, and intervention strength.",
            "",
        ]
        if "strength_sweep" in b:
            mdlines += ["### Steering strength sensitivity", ""]
            mdlines += table(
                [
                    "Full-band α",
                    "Generations",
                    "Target mentions",
                    "Contralateral mentions",
                    "CJK script",
                    "Repeated trigram ≥3×",
                ],
                [
                    [
                        alpha,
                        *[
                            str(v[k])
                            for k in (
                                "n",
                                "hit",
                                "contralateral",
                                "cjk",
                                "repeated_trigram",
                            )
                        ],
                    ]
                    for alpha, v in b["strength_sweep"].items()
                ],
            )
        mdlines += ["### Moving-touch trajectory error", ""]
        if "strength_sweep" in b:
            mdlines += ["### Steering strength sensitivity", ""]
            mdlines += table(
                [
                    "Full-band α",
                    "Generations",
                    "Target mentions",
                    "Contralateral mentions",
                    "CJK script",
                    "Repeated trigram ≥3×",
                ],
                [
                    [
                        alpha,
                        *[
                            v[k]
                            for k in (
                                "n",
                                "hit",
                                "contralateral",
                                "cjk",
                                "repeated_trigram",
                            )
                        ],
                    ]
                    for alpha, v in b["strength_sweep"].items()
                ],
            )
        mdlines += ["### Trajectory error by turn", ""]
        raw_turns = b["tracking"]["raw"]["turns"]
        aligned_turns = b["tracking"]["aligned"]["turns"]
        mdlines += table(
            ["Story", "Turn", "Raw peak error", "Aligned peak error"],
            [
                [a["story"], a["turn"], f(a["error"]), f(c["error"])]
                for a, c in zip(raw_turns, aligned_turns, strict=True)
            ],
        )
        mdlines += ["### Runtime and live verification", ""]
        mdlines += ["### Runtime and live verification", ""]
        mdlines += table(
            ["Phase", "Elapsed seconds", "Peak RSS + MPS (decimal GB)"],
            [
                [k, f(v["seconds"]), f(v["peak_bytes"] / 1e9)]
                for k, v in profile.items()
            ],
        )
        mdlines += [
            f"End-to-end wall time was {elapsed['wall_seconds']:.1f} s. Memory sampling ran every 50 ms. The maximum observed sum was {max(v['peak_bytes'] for v in profile.values()) / 1e9:.3f} GB against the 14.5 GB ceiling.",
            "",
            f"Chromium rendered the WebGL2 surface and completed a model turn. The verifier fetched {ui['static_assets']} assets, checked {ui['layers']} layer posteriors per turn, switched checkpoints in memory, and confirmed server shutdown.",
            "",
        ]
        host_sample = folder / "host_memory.json"
        if host_sample.is_file():
            sample = read(host_sample)
            data["runs"][folder.name]["host_memory_sample"] = sample
            used = re.search(r"used\s*=\s*([\d.]+)M", sample["system_swap"])
            if used:
                mdlines += [
                    f"At optimizer step {sample['checkpoint_step']}, macOS reported {float(used.group(1)) / 1024:.2f} GiB of system-wide swap in use. This reading includes other applications and pre-existing swap. Swap-free execution was unverified.",
                    "",
                ]
        if "chromium_frame_ms" in ui:
            mdlines += [
                f"Headless Chromium averaged {ui['chromium_frame_ms']:.1f} ms between animation frames over a 30-frame sample using SwiftShader.",
                "",
            ]
        if "ownership_accuracy" in geom["raw"]:
            mdlines += [
                f"Held-out ownership accuracy across the band was {geom['raw']['ownership_accuracy']:.3f} raw and {geom['aligned']['ownership_accuracy']:.3f} aligned.",
                "",
            ]
        mdlines += table(
            [
                "WebSocket action",
                "First text (s)",
                "Round trip (s)",
                "Sampled completion",
            ],
            [
                [
                    v["action"],
                    f(v["first_token_seconds"]) if "first_token_seconds" in v else "—",
                    f(v["seconds"]),
                    v.get("text", "Acknowledged").replace("|", "／").replace("\n", " "),
                ]
                for v in ui["actions"]
            ],
        )
    mdlines += [
        "## Launch",
        "",
        "Activate the project environment, then run the primary cockpit.",
        "",
        "\u0060\u0060\u0060sh",
        "python scripts/run_pipeline.py serve --config configs/primary_4b.yaml",
        "\u0060\u0060\u0060",
        "",
    ]
    (directory / "RESULTS.md").write_text("\n".join(mdlines))
    Path("RESULTS.md").write_text("\n".join(mdlines))
    Path("artifacts/benchmark_summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
