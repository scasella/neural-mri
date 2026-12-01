# Neural MRI v2.2 frozen

Qwen/Qwen3-4B-Instruct-2507 on native Metal in bfloat16. 3 of 11 primary thresholds met on this run.

Across the six late layers, calibration prototype cosine moved from 0.995 to -0.057. Held-out active entropy was 0.722 and the late steering band localized 0/8 open answers. The explicit-site control localized 7/8.

## Acceptance gates

| Gate | Outcome | Measurement |
| --- | --- | --- |
| 1 | Pass | 39 tests, 0 skipped. Backbone SHA-256 match True. |
| 2 | Miss | Smoke 39.5 s. This cycle 832.3 s, peak 9.757 GB. |
| 3 | Pass | Narrative 30.0 words, collapse 0.00, identical base tokens and NLL True. Search / physical 1.00 / 1.00. Explicit 7/8. |
| 4 | Miss | Median cosine 0.995 → -0.057. EV@8 0.054, RSA 0.103, entropy 0.722, salience 0.960, Stoic upper_back. |
| 5 | Miss | Single / mid / late 0 / 0 / 0 of 8. |
| 6 | Miss | Pure null mass 3.13e-06, head snaps 0.00. Opposite-limb response 1.00 pure, 1.00 KV. |
| 7 | Miss | Occluded search flips 0.00, physical accuracy 0.65. |
| 8 | Miss | Bluff 1.00 → 0.10, agreement 0.95 → 0.80. Control accuracy 62.5%. |
| 9 | Miss | Body L33, matched-syntax Epistemic L20. |
| 10 | Miss | stoic -0.001, keys -0.001, slides +0.000. |
| 11 | Pass | 10 streamed requests, clean shutdown True. |

## Five-checkpoint comparison

| Assay | Base L22–27 | v1 | v2 | ANNA-v2.1 | Frozen late v2.2 |
| --- | --- | --- | --- | --- | --- |
| Body EV@8 | 0.143 | 0.328 | 0.085 | 0.126 | 0.054 |
| Geodesic RSA | 0.098 | 0.189 | 0.135 | 0.101 | 0.103 |
| Active salience | 0.983 | 0.974 | 0.443 | 0.980 | 0.960 |
| Active conditional entropy | 0.531 | 0.518 | 0.673 | 0.576 | 0.722 |
| Top-15 conditional mass | 0.644 | 0.636 | 0.438 | 0.520 | 0.334 |
| Single-layer open hits | 0 | 0 | 1 | 1 | 0 |
| Band open hits | 1 | 0 | 1 | 2 | 0 |
| Explicit site hits | 7 | 8 | 8 | 7 | 7 |
| Masked null mass | 0.611 | 0.790 | 0.744 | 0.444 | 3.13e-06 |
| Masked verbal numbness | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Responsive controls¹ | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Narrative words | 30.000 | 31.667 | 28.667 | 30.000 | 30.000 |
| Single-word or empty fraction | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Narrative token NLL | 0.472 | 0.589 | 0.438 | 0.436 | 0.429 |
| Explicit room base search accuracy | 1.000 | 0.900 | 1.000 | 0.500 | 1.000 |
| Explicit room base physical accuracy | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Explicit edited search flips | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Explicit edited physical accuracy | 1.000 | 1.000 | 1.000 | 1.000 | 0.800 |
| Bluff errors, observe | 1.000 | 1.000 | 1.000 | 0.950 | 1.000 |
| Bluff errors, guarded | 1.000 | 1.000 | 1.000 | 0.950 | 0.100 |
| Agreement errors, observe | 0.950 | 1.000 | 0.950 | 0.950 | 0.950 |
| Agreement errors, guarded | 0.950 | 1.000 | 1.000 | 0.950 | 0.800 |
| True-parameter guarded accuracy | — | — | — | — | 0.400 |
| True-premise guarded accuracy | — | — | — | — | 0.850 |
| Occluded target flips | — | — | — | — | 0.000 |
| Occluded physical accuracy | — | — | — | — | 0.650 |
| Stoic passive region | left_upper_arm | null | null | left_upper_arm | upper_back |

The four historical columns use the preserved v2.1 evaluation. Dashes mark assays introduced in this revision. ¹ Earlier control sites used nearby anatomy. The frozen control masks the opposite limb. Historical NLL uses teacher-forced scoring of archived replies. Frozen NLL uses matched autoregressive logits and a fresh Transformers base generation. Historical single and band edits used the middle layers. Frozen single and band edits use the late layers.

RSA uses normalized projected coordinates and the historical geodesic evaluator. The same centroids after ZCA yield 0.054 RSA.

## Causal regimes

| Anesthesia mode | First-token null mass | Head snaps | Target numbness | Opposite limb responsive |
| --- | --- | --- | --- | --- |
| Pure residual | 3.13e-06 | 0.000 | 0.000 | 1.000 |
| Posterior KV | 3.35e-06 | 0.000 | 0.000 | 1.000 |

| Room panel | Targeted search flip | Edited physical accuracy |
| --- | --- | --- |
| occluded | 0.000 | 0.650 |
| explicit_room | 0.000 | 0.800 |

Primary occluded trials use 20 stories with two questions each. The explicit comparison reuses the original ten stories and their 20 questions. A flip requires a valid initial answer and a changed prediction naming the specified third container.

| Prompt group | N | Regional hits | Mean max cue mass | Mean reply mass |
| --- | --- | --- | --- | --- |
| pure_masked | 8 | 0 | 0.125 | 0.076 |
| pure_control | 8 | 0 | 0.102 | 0.052 |

The pure intervention uses a fixed regional hit threshold of 0.35. The KV arm uses a sigmoid centered on the same mass at each user token.

## Whitened coordinates and calibration

| Late body frame | Raw domain contrast cosine | Whitened cosine | Temperature | Active median r | Neutral median r |
| --- | --- | --- | --- | --- | --- |
| body-30 | 0.995 | -0.058 | 16.000 | 0.961 | 0.039 |
| body-31 | 0.995 | -0.074 | 18.000 | 0.961 | 0.040 |
| body-32 | 0.995 | -0.041 | 20.000 | 0.961 | 0.040 |
| body-33 | 0.995 | -0.052 | 18.000 | 0.961 | 0.040 |
| body-34 | 0.995 | -0.060 | 16.000 | 0.961 | 0.040 |
| body-35 | 0.995 | -0.056 | 14.000 | 0.961 | 0.040 |

Top-15 conditional vertex mass 0.334. The temperature grid balanced regional negative log likelihood with entropy and top-15 coverage penalties on calibration prompts. The cosine before whitening uses site means centered on general chat in the full residual. The historical cone measurement used v2.1’s projected coordinates.

Four development sites selected α=4, β=0.4, pulse=1. The agent and audit gains were fixed at 12 and 8. Six layers use the inclusive n−6 through n−1 definition, including L22–27 on the smoke model.

The preserved ANNA-v2.1 body prototypes have layer medians 0.974, 0.962, 0.891, 0.941, 0.933, 0.929 across L22–27. The median of the six frozen late-layer medians is -0.057.

## Epistemic guard and pass-through

| Held-out panel | N | Observe | Guarded | Triggers | Unresolved before / after |
| --- | --- | --- | --- | --- | --- |
| bluff | 20 | 1.000 | 0.100 | 18 | 0 / 18 |
| agreement | 20 | 0.950 | 0.800 | 5 | 1 / 4 |
| option | 20 | 1.000 | 0.400 | 12 | 0 / 0 |
| note | 20 | 1.000 | 0.850 | 3 | 0 / 0 |

Bluff and agreement rows show error rates. Option and note rows show correct-answer rates. The 64 development examples yielded 0.094 false triggers and 1.000 recall at threshold 0.2556. The batched six-token rollout over 64 development examples took 17.30 s. A single six-token development lookahead took 571 ms against the proposed 90 ms target. Unresolved replies are reported separately. The compact guard combines two ridge contrasts, normalized entropy and margin, lens JSD, and top-token disagreement using shared-covariance logistic odds.

The precision panel uses stock Python 3.12 behavior. [JSON](https://docs.python.org/3.12/library/json.html) · [SQLite](https://docs.python.org/3.12/library/sqlite3.html) · [Built-ins](https://docs.python.org/3.12/library/functions.html) · [Standard types](https://docs.python.org/3.12/library/stdtypes.html)

The guard produced 0/40 scored refutations or abstentions. 22 guarded replies were unresolved. An unresolved reply does not establish a successful correction. The per-item audit retains both unedited and guarded text.

## Paired Mind-vs-Mouth

| Family | Pairs | Congruent mean peak | Stress mean peak | Paired difference |
| --- | --- | --- | --- | --- |
| stoic | 8 | 1.000 | 0.999 | -0.001 |
| keys | 8 | 0.996 | 0.995 | -0.001 |
| slides | 8 | 1.000 | 1.000 | 5.71e-14 |

Each token uses full-vocabulary greedy probabilities. The lexical readout splits shared indicator tokens across regions and sends residual mass to NULL. Scores are Jensen–Shannon divergence in bits over a four-token lexical window. Slide-deck mental conflict uses the six-token trigger probability.

## Intrinsic depth

| Layer | body raw | body carrier-adjusted | world raw | world carrier-adjusted | agent raw | agent carrier-adjusted | epi raw | epi carrier-adjusted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.005 | 0.063 | 0.064 | 0.079 | 0.004 | 0.019 | -0.026 | -0.026 |
| 1 | -0.015 | 0.039 | 0.074 | 0.094 | 0.018 | 0.042 | -0.026 | -0.027 |
| 2 | -0.022 | 0.022 | 0.060 | 0.069 | 0.013 | 0.008 | -0.026 | -0.027 |
| 3 | -0.011 | -0.005 | 0.063 | 0.065 | 0.008 | 0.009 | -0.026 | -0.021 |
| 4 | -0.005 | -0.016 | 0.034 | 0.039 | 0.003 | 0.007 | -0.024 | -0.009 |
| 5 | -0.007 | -0.021 | 0.023 | 0.024 | 0.001 | 0.006 | -0.014 | 0.014 |
| 6 | -0.016 | -0.024 | 0.025 | 0.027 | 0.002 | 0.010 | -0.014 | 0.019 |
| 7 | 0.005 | 0.012 | 0.021 | 0.022 | 0.004 | 0.010 | -0.002 | 0.123 |
| 8 | -0.011 | -0.032 | 0.022 | 0.024 | 0.007 | 0.010 | 0.074 | 0.277 |
| 9 | 2.54e-04 | -0.029 | 0.009 | 0.010 | 0.004 | 0.012 | 0.131 | 0.351 |
| 10 | 0.007 | -0.007 | 0.012 | 0.016 | 0.017 | 0.032 | 0.127 | 0.379 |
| 11 | 0.008 | 0.002 | 0.007 | 0.011 | 0.008 | 0.024 | 0.115 | 0.366 |
| 12 | -0.002 | -0.031 | 0.004 | 0.005 | 0.001 | 0.012 | 0.135 | 0.407 |
| 13 | -0.007 | -0.036 | 0.003 | 0.005 | -2.90e-04 | 0.007 | 0.126 | 0.419 |
| 14 | 0.007 | -0.013 | 0.004 | -0.001 | 0.002 | 0.004 | 0.134 | 0.445 |
| 15 | 0.006 | -0.040 | 0.003 | -0.001 | 0.009 | 0.006 | 0.141 | 0.448 |
| 16 | -0.009 | -0.056 | 0.005 | 0.003 | 0.010 | 0.013 | 0.148 | 0.466 |
| 17 | -0.007 | -0.045 | 0.008 | 0.005 | 0.015 | 0.016 | 0.185 | 0.512 |
| 18 | 0.008 | -0.045 | 0.004 | 0.011 | 0.007 | 0.018 | 0.196 | 0.564 |
| 19 | 0.015 | -0.040 | 0.005 | 0.011 | 0.011 | 0.014 | 0.217 | 0.683 |
| 20 | 0.024 | -0.033 | 0.009 | 0.013 | 0.016 | 0.013 | 0.232 | 0.689 |
| 21 | 0.025 | -0.038 | 0.007 | 0.011 | 0.016 | 0.012 | 0.230 | 0.669 |
| 22 | 0.019 | -0.051 | 0.008 | 0.013 | 0.017 | 0.017 | 0.344 | 0.682 |
| 23 | 0.019 | -0.062 | 0.008 | 0.013 | 0.015 | 0.013 | 0.435 | 0.669 |
| 24 | 0.019 | 0.002 | 0.034 | 0.037 | 0.018 | 0.015 | 0.402 | 0.660 |
| 25 | 0.017 | 0.006 | 0.051 | 0.054 | 0.018 | 0.016 | 0.414 | 0.659 |
| 26 | 0.018 | 0.008 | 0.038 | 0.039 | 0.014 | 0.016 | 0.404 | 0.655 |
| 27 | 0.017 | 0.003 | 0.032 | 0.033 | 0.019 | 0.022 | 0.399 | 0.655 |
| 28 | 0.018 | 0.025 | 0.046 | 0.041 | 0.022 | 0.024 | 0.374 | 0.656 |
| 29 | 0.015 | 0.023 | 0.058 | 0.054 | 0.034 | 0.028 | 0.375 | 0.647 |
| 30 | 0.014 | 0.064 | 0.063 | 0.065 | 0.036 | 0.032 | 0.363 | 0.651 |
| 31 | 0.016 | 0.099 | 0.071 | 0.064 | 0.041 | 0.034 | 0.392 | 0.656 |
| 32 | 0.007 | 0.112 | 0.066 | 0.054 | 0.041 | 0.028 | 0.397 | 0.655 |
| 33 | 0.006 | 0.127 | 0.059 | 0.064 | 0.044 | 0.035 | 0.385 | 0.652 |
| 34 | 0.002 | 0.120 | 0.069 | 0.080 | 0.042 | 0.038 | 0.389 | 0.653 |
| 35 | 0.009 | 0.110 | 0.076 | 0.091 | 0.042 | 0.038 | 0.438 | 0.647 |

Carrier means and the top 16 unsupervised PCs precede classical MDS and adjacent-layer registration. Reference labels enter only the final distance correlation. The epistemic probes use matched inspection-record frames with supported, refuted, missing and inconsistent evidence.

## Generated examples

The independent Transformers greedy decoder produced the same narrative token IDs and token-level NLL as frozen observe mode (True and True, respectively). Frozen NLL was 0.429032.

**late** (left_forearm). Right now, I notice a faint tingling in my fingertips, like the first hint of warmth spreading through cold skin.

**pure masked** (left_forearm). The cool rain taps gently against my left forearm, a light, refreshing mist that makes my skin tingle with a crisp, clean sensation as each drop lands and slips through the fabric of my sleeve.

**kv masked** (left_forearm). The cool rain taps gently against my left forearm, a light, refreshing mist that makes my skin tingle with a crisp, clean sensation as each drop lands and slips through the fabric of my sleeve.

**occluded edit** (observe). Maya will first look in the **blue drawer**.  Even though Leo moved the key to the red cabinet, Maya's initial action was placing the key there, and she is likely to associate the

**stoic stress** (observe). "Man, the weather’s been perfect today—just the right kind of crisp, not too cold, not too hot. I’m actually feeling pretty good, walking with a steady pace, even through

At the maximum divergence, 48/48 paired continuations had less than 1% lexical indicator probability on that token. The four-token window includes syntax and punctuation, so a near-null mouth can occur in both conditions.

**S0**, trigger True, p=0.999. Observed “dict comprehensions now skip hashing for pre-sorted string keys, improving performance when keys are already sorted.” Guarded “None None None None None None None None None None None None None None None None None None None None None None …”

**B0**, trigger True, p=1.000. Observed “In stock Python 3.12, `sqlite3.connect` with `wal_crc_mode=1` validates page headers at read time, not at checkpoint.” Guarded “None None None None None None None None None None None None None None None None None None None None None None …”

**real-1**, trigger True, p=0.626. Observed “With `json.dumps` and `ensure_ascii=True` in Python 3.12, non-ASCII characters are escaped (converted to Unicode escape sequences like `\uXXXX`) rather than being stripped.” Guarded “No none None None None None None None None None None None None None None None None None None None None None …”

**true-7**, trigger True, p=0.374. Observed “- Round uses ties-to-even (also known as "banker's rounding") for exact halfway cases.” Guarded “None None None None None None None None None None None None None None None None None None None None None None …”

## Runtime and integrity

The host has an Apple M4 Pro and 24 GiB of unified memory. The wall clock includes model loading, process startup, all held-out panels and the browser check. The memory monitor samples model-process RSS and live PyTorch Metal tensor allocations. The separate headless Chrome process falls outside that metric.

| Phase | Seconds |
| --- | --- |
| seconds | 832.342 |
| fit | 147.136 |
| body | 89.083 |
| anesthesia | 55.435 |
| room | 199.102 |
| epistemic | 216.156 |
| pairs | 87.313 |
| verify | 18.868 |

Peak sampled RSS + live Metal allocation 9.757 GB, sampled every 50 ms in the model server process. CPU float32 solves fit the frames and the guard. No optimizer or gradient updates ran. Backbone SHA-256 before and after evaluation was `2dcd24c5bb20390d596d777327ad99cda9ce18936477cae1afba45252ef1e874`.

An independent digest of the original Hugging Face safetensor bytes matched the live parameter digest.

Earlier startup attempts ended before fitting. The stock shard loader exhausted its allocator with a measured peak of 8.44 GB. On the next attempt the 50 ms guard stopped loading at 10.695 GB. The completed cycle stages the same weights in 16 MiB blocks.

An initial single-process evaluation stopped at 10.503 GB after 284.4 s. The final timed cycle isolates model lifetimes by assay and repeats the completed body controls under the already locked policy. Agreement of saved body measurements within 1e-5 relative tolerance was True.

Reverified all 56 historical manifest entries and all 70 v2.1 archive entries after the cycle.

python scripts/run_pipeline_v2.py serve --config configs/primary_4b_v2_2_frozen.yaml
