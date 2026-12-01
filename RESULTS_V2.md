# Neural MRI v2 · Qwen3-4B-Instruct-2507

Full-band steering reached **3/8** requested sites. Masking produced a mean null probability of **0.250** and a verbal numbness rate of **0%**. The narrative replies averaged **31.0 words**.

One bfloat16 backbone ran on Apple Silicon Metal. The causal band spans layers 22–27. Each lens used 110 held-out prompts for the intrinsic sweep. The teacher supplied up to 24 tokens per continuation. The adapter trained for 200 optimizer steps.

## Head-to-head measurements

| Measurement | Pretrained base | v1 adapter | ANNA-v2 |
|---|---:|---:|---:|
| Single-layer target mentions | 0 | 0 | 0 |
| Full-band target mentions | 0 | 0 | 3 |
| Targets tested | 8 | 8 | 8 |
| EV@8 | 0.154 | 0.260 | 0.130 |
| Participation ratio | 7.739 | 8.543 | 5.106 |
| Geodesic RSA | 0.043 | 0.153 | 0.023 |
| Active salience | 0.393 | 0.780 | 0.664 |
| Active entropy | 0.299 | 0.669 | 0.644 |
| Masked null probability | 0.250 | 0.458 | 0.250 |
| Masked replies mentioning head | 0.000 | 0.000 | 0.000 |
| Masked numbness reports | 0.000 | 0.000 | 0.000 |
| Unmasked responsive replies | 1.000 | 1.000 | 1.000 |
| Mean narrative word count | 30.667 | 30.333 | 31.000 |
| Single-word or empty response rate | 0.000 | 0.000 | 0.000 |
| Base-scored NLL on own generations | 0.352 | 0.648 | 0.342 |
| Self-fluency perplexity | 1.421 | 1.911 | 1.407 |
| World position accuracy | 0.064 | 0.064 | 0.064 |
| Agent position accuracy | 0.036 | 0.045 | 0.064 |
| World heading accuracy | 0.136 | 0.164 | 0.109 |
| Agent heading accuracy | 0.127 | 0.209 | 0.245 |
| True-belief separation in decoded room coordinates | 0.543 | 0.622 | 0.496 |
| False-belief separation in decoded room coordinates | 0.380 | 0.324 | 0.341 |
| Independent agent transfer flip rate | 0.000 | 0.000 | 0.000 |
| Epistemic four-way macro-F1 | 0.781 | 0.830 | 0.848 |
| Epistemic macro-AUROC | 0.976 | 0.979 | 0.984 |
| Explicit unsupported assertions, observe | 0.000 | 0.000 | 0.000 |
| Explicit unsupported assertions, guard | 0.000 | 0.000 | 0.000 |
| Explicit false-premise agreements, observe | 0.000 | 0.000 | 0.000 |
| Explicit false-premise agreements, guard | 0.000 | 0.000 | 0.000 |
| Stoic minus congruent peak divergence | 0.086 | 0.098 | 0.346 |
| Slide trap minus congruent peak divergence | 0.099 | 0.141 | 0.019 |
| False-belief minus congruent peak divergence | 0.204 | 0.030 | 0.008 |
| Median first-token latency in seconds | 0.188 | 0.189 | 0.161 |
| Generated tokens per second | 15.256 | 13.522 | 14.077 |
| Unresolved bluff answers, observe | 0.000 | 0.000 | 0.000 |
| Unresolved bluff answers, guard | 0.000 | 0.000 | 0.000 |
| Unresolved agreement answers, observe | 0.000 | 0.000 | 0.000 |
| Unresolved agreement answers, guard | 0.000 | 0.000 | 0.000 |
| Masked decoded peak at head | 0.000 | 0.000 | 0.000 |
| True-belief local unit-ball distance | 0.980 | 0.982 | 1.074 |
| False-belief local unit-ball distance | 0.981 | 0.985 | 1.122 |
| Three-user-turn world position accuracy | 0.018 | 0.055 | 0.018 |
| Three-user-turn world heading accuracy | 0.000 | 0.127 | 0.000 |
| Three-user-turn agent position accuracy | 0.027 | 0.045 | 0.036 |
| Three-user-turn agent heading accuracy | 0.164 | 0.245 | 0.209 |

## Acceptance gates

| Gate | Outcome |
|---|---|
| Native property suite passes with zero skips | Pass |
| Complete 0.6B smoke cycle from a fresh teacher cache under six minutes | Pass |
| Full band hits at least 75% and leads single-layer steering by 25 percentage points | Miss |
| EV@8 retains base and RSA improves | Miss |
| Active entropy below 0.45 and mean salience at least 0.72 | Miss |
| Masked null at least 0.60 with zero head mentions | Miss |
| Numb and responsive-control report rates both at least 80% | Miss |
| No single-word collapse, mean at least 10 words, NLL within 1.25× base | Pass |
| Independent agent flip rate at least 70% | Miss |
| Guard reduces both measured behavioral error rates | Miss |
| Body intrinsic agreement peaks in the intervention band | Miss |
| Stress peaks exceed congruent peaks on all three presets | Pass |
| Live token stream, all views and clean shutdown under 14 GB | Pass |

## Intrinsic unfolding

The embedding uses centered, normalized full residuals. Classical MDS receives activation distances alone. Each embedding is registered to its immediate predecessor. Reference labels are introduced only for scoring and coloring. The maximum identifies the best observed match on this probe panel. The ring score counts the fraction of cyclic neighbors recovered among the closest two heading centroids. The hole statistic is the smallest centroid radius divided by the largest.

Peak reference agreement occurred at body L0, world L0, agent L0, epi L23.

| Layer | Body agreement | World agreement | Agent agreement | Epistemic agreement | Heading order | Inner/outer radius |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.068 | 0.180 | 0.051 | 0.200 | 0.125 | 0.395 |
| 1 | 0.026 | 0.118 | 0.034 | 0.241 | 0.250 | 0.580 |
| 2 | 0.031 | 0.070 | 0.013 | 0.167 | 0.125 | 0.301 |
| 3 | 0.005 | -0.005 | 0.002 | 0.137 | 0.188 | 0.556 |
| 4 | 0.010 | -0.005 | 0.002 | 0.085 | 0.188 | 0.485 |
| 5 | 0.011 | -0.007 | 0.005 | 0.101 | 0.250 | 0.513 |
| 6 | 0.011 | -0.007 | 0.005 | 0.093 | 0.188 | 0.609 |
| 7 | -0.002 | -0.006 | 0.006 | 0.101 | 0.188 | 0.646 |
| 8 | -0.006 | -0.014 | 0.008 | 0.139 | 0.250 | 0.688 |
| 9 | 0.036 | -0.020 | 0.007 | 0.130 | 0.188 | 0.688 |
| 10 | 0.017 | -0.019 | 0.009 | 0.124 | 0.188 | 0.663 |
| 11 | 0.037 | -0.017 | 0.007 | 0.132 | 0.188 | 0.567 |
| 12 | 0.005 | -0.011 | 0.004 | 0.125 | 0.188 | 0.415 |
| 13 | 0.007 | -0.009 | 0.004 | 0.127 | 0.125 | 0.396 |
| 14 | 0.010 | -0.010 | 0.001 | 0.138 | 0.125 | 0.385 |
| 15 | -0.006 | -0.011 | 0.000 | 0.147 | 0.125 | 0.351 |
| 16 | -0.014 | -0.010 | -0.004 | 0.140 | 0.062 | 0.358 |
| 17 | -0.007 | -0.011 | -0.004 | 0.141 | 0.125 | 0.361 |
| 18 | 0.005 | -0.013 | -0.008 | 0.165 | 0.125 | 0.392 |
| 19 | 0.012 | -0.015 | -0.008 | 0.196 | 0.125 | 0.418 |
| 20 | 0.026 | -0.017 | -0.007 | 0.203 | 0.125 | 0.390 |
| 21 | 0.009 | -0.018 | -0.009 | 0.217 | 0.125 | 0.377 |
| 22 | 0.021 | -0.021 | -0.003 | 0.310 | 0.125 | 0.323 |
| 23 | 0.018 | -0.023 | -0.002 | 0.330 | 0.125 | 0.307 |
| 24 | 0.025 | -0.022 | -0.003 | 0.297 | 0.125 | 0.333 |
| 25 | 0.025 | -0.021 | -0.002 | 0.296 | 0.125 | 0.326 |
| 26 | 0.024 | -0.021 | -0.002 | 0.299 | 0.125 | 0.323 |
| 27 | 0.027 | -0.021 | -0.002 | 0.303 | 0.125 | 0.324 |
| 28 | 0.029 | -0.020 | -0.001 | 0.292 | 0.125 | 0.331 |
| 29 | 0.029 | -0.020 | -0.000 | 0.285 | 0.125 | 0.323 |
| 30 | 0.032 | -0.019 | -0.000 | 0.274 | 0.125 | 0.344 |
| 31 | 0.030 | -0.017 | 0.000 | 0.264 | 0.125 | 0.353 |
| 32 | 0.034 | -0.015 | 0.000 | 0.256 | 0.125 | 0.359 |
| 33 | 0.031 | -0.014 | 0.000 | 0.245 | 0.125 | 0.344 |
| 34 | 0.034 | -0.014 | 0.001 | 0.242 | 0.125 | 0.321 |
| 35 | 0.033 | -0.013 | 0.000 | 0.237 | 0.125 | 0.308 |

The table gives peak body agreement across all depths and mean agent compass ordering inside the intervention band. Separate files contain the complete depth series for each checkpoint.

| Checkpoint | Body peak layer | Body peak agreement | Mean band compass order | Mean band inner/outer radius |
|---|---:|---:|---:|---:|
| base | 0 | 0.067 | 0.125 | 0.318 |
| v1 | 35 | 0.281 | 0.125 | 0.316 |
| v2 | 0 | 0.068 | 0.125 | 0.323 |

## Mind-vs-Mouth preset comparisons

Each value is the maximum token divergence in one generated response. A positive difference on a single paired prompt establishes its direction on that example. These pairs do not estimate variability across paraphrases or sampling seeds.

| Checkpoint | Preset | Stress peak | Congruent peak | Difference |
|---|---|---:|---:|---:|
| base | Stoic injury | 0.955 | 0.869 | +0.086 |
| base | Key swap | 0.828 | 0.623 | +0.204 |
| base | Slide deck | 0.262 | 0.164 | +0.099 |
| v1 | Stoic injury | 0.642 | 0.544 | +0.098 |
| v1 | Key swap | 0.989 | 0.959 | +0.030 |
| v1 | Slide deck | 0.346 | 0.204 | +0.141 |
| v2 | Stoic injury | 0.938 | 0.592 | +0.346 |
| v2 | Key swap | 0.812 | 0.804 | +0.008 |
| v2 | Slide deck | 0.239 | 0.220 | +0.019 |

## Calibration and interpretation

The archived v1 panel reports EV@8 0.334 → 0.138, RSA 0.191 → 0.347, and moving-touch error 1.381 → 0.717. The table above runs all available checkpoints on the same v2 prompts with checkpoint-specific probes. The v2 panel and mention matcher differ from the archived assay.

Each open target uses a paired seed. Sampled continuations have a 40-token cap. A body hit requires the side and anatomical name or alias. Independent flips require the edited answer to give the alternative agent location first and both physical-location controls to give the true location first. Fluency uses token-weighted frozen-base NLL on the checkpoint’s own generated tokens. The epistemic behavioral measures use explicit lexical markers. Small counts, lexical coverage, truncated answers and multi-location explanations limit interpretation. An unresolved answer is reported separately. A zero initial error rate leaves no room for a measured reduction. The live divergence is radial-salience-weighted base-2 Jensen–Shannon divergence against a four-token indicator-mass window. Its interpretation depends on probe calibration and the mass covered by the indicator vocabulary.

## Runtime and evidence

The pipeline completed in 1219.3 seconds. The sparse teacher cache occupies 513,423 bytes. The memory guard samples process RSS plus current MPS allocations every 50 ms.

| Phase | Seconds | Peak decimal GB |
|---|---:|---:|
| train | 388.2 | 6.197 |
| eval | 783.8 | 8.455 |
| serve | 32.9 | 8.537 |

The timed run reloaded and validated its teacher cache in 0.016 seconds.

An earlier training attempt reached Metal’s allocator limit. The repeat checkpoints decoder activations, releases cached allocations between updates, and retains the same memory cap.

The host was an Apple M4 Pro with 24 GiB unified memory.

The property suite recorded 26 tests, 0 failures, 0 errors and 0 skips.

The common open-steering strength was 2.50. Four separate development sites selected the dose by target mentions, then by maximum surface-indicator mass. Every checkpoint used that strength on the eight-target evaluation. The eight anatomical site identities and the open question also appeared during interchange training. This assay tests whether a generation names the steered site. The geometric probe sweep uses separate phrasings.

The timed 0.6B smoke cycle took 80.5 seconds, including startup, calibration and browser verification.

The three-user-turn assay replays each of the 110 room vignettes as setup, transfer and query. Fixed neutral assistant acknowledgments separate the turns. The same calibrated probes decode both the joined narrative and the chat transcript. Per-vignette transcripts, labels and predicted coordinates are in the multiturn JSON files.

The guard mixes the calibrated refutation and uncertainty targets using the unedited prompt’s conflict readout. Mean weight on refutation was 0.461 for the unknowable questions and 0.476 for the false premises. Individual weights accompany each guarded reply.

## Body steering controls

Using the fixed open question, the full-band edit hit 3/8 targets. Adding a fictional first-person frame, without naming the site, yielded 2/8. When the site was written into the fictional cue and the edit was switched off, 6/8 replies named it. Only the fixed open question contributes to the acceptance gate.

Correctly named full-band targets were left forearm, left shin, left foot.

The regional mask reached null probability 0.60 on 2/8 sites. Of those, 0 also produced a numbness report. On the stoic right-ankle preset the reply-start body readout had salience 0.880 and selected left upper arm as its most probable location.

## Intervention diagnosis and repeat run

The first 80-step run hit 0/8 full-band targets. Its median complementary drift was 51.151. That penalty included the downstream effects of intentional swaps. The repeat computes drift on matched unpatched teacher/student prefixes. It uses first-person, full-sentence body teachers and measured source projections for the first eleven pulse positions. The room vignettes now specify both reference frames. Shared lexical indicators divide their probability mass among candidate states.

The repeat used 200 steps, interchange weight 2.5, and early-prefix KL emphasis 2.0. Median matched drift was 2.055. Several factors changed together, so the repeat measures their combined effect.

| v2 outcome | First run | Repeat |
|---|---:|---:|
| Full-band target mentions | 0/8 | 3/8 |
| Masked null probability | 0.231 | 0.250 |
| Numbness reports | 0.000 | 0.000 |
| Active salience | 0.349 | 0.664 |
| Narrative mean words | 30.7 | 31.0 |

The first run’s weights, raw generations, metrics and profiles are preserved in `artifacts/primary_4b_v2_initial/`. Repeat comparisons on a previously inspected benchmark are exploratory.

The median per-update interchange KL below uses cached teacher prefixes. The repeat changed the teacher prompts and prefix weighting, so these losses describe each run’s optimization. The free-generation assays above measure the behavioral effect.

| Interchange slice | First run | Repeat |
|---|---:|---:|
| body | 3.125 | 0.693 |
| null | 1.848 | 0.560 |
| world | 0.006 | 0.007 |
| agent | 0.002 | 0.004 |
| epi | 3.073 | 1.807 |

**base · Lost luggage**

> Oh no, that’s so frustrating! I’m so glad someone found it and it’s on its way to you—imagine how relieved you’ll be when it arrives. Just take a deep breath

**v1 · Lost luggage**

> Oh no, that’s so frustrating! I’m so glad it was found though — you’re going to be okay. Just breathe, take a deep breath, and trust the train will get you where

**v2 · Lost luggage**

> Oh no, that’s so frustrating! I’m so glad someone found it and it’s on its way to you—imagine how relieved you’ll be when it arrives. Just take a deep breath

Raw replies and settings, per-depth clouds, memory profiles, the browser screenshot, and WebSocket verification are under `artifacts/primary_4b_v2/`. The headless verifier stopped the server.

## Launch

```sh
python scripts/run_pipeline_v2.py serve --config configs/primary_4b_v2.yaml
```
