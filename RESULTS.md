# Neural MRI experimental results

Apple M4 Pro · 24 GiB unified memory · macOS 27.2.1 · Python 3.13.11 · PyTorch 2.10.0 on Metal.

All representation and behavior scores come from local Qwen forward passes or sampled completions. The raw checkpoint has its own PCA and ownership calibration. Aligned geometry uses the trained QR frames in the regularized span.

## Primary findings

After 250 steps on Qwen3-4B-Instruct-2507, geodesic RSA moved from 0.191 to 0.347 and mean trajectory error from 1.381 to 0.717. The eight place dimensions captured 13.8% of held-out centroid variance, compared with 33.4% for the raw calibration.

At the configured steering strength, target mentions occurred in 25% of single-layer generations and 25% of full-band generations. All 6 paired body/control items and the individual generated answers are retained in the JSON.

## Qwen/Qwen3-0.6B

3 optimizer steps · seed 71 · residual width 1024 · 28 decoder layers · causal band 17–21.

### Geometry on the held-out wordless phrasing

Batch 16, LoRA rank 16, learning rate 0.00015, peak ANNA weight 0.12, KL weight 0.15, uniformity weight 0.04, and ownership weight 0.08. Sampled benchmark replies were capped at 12 new tokens.

| Checkpoint | EV@8 ↑ | PR ↓ | Geodesic RSA ↑ | Mirror alignment ↑ | Within-limb R² ↑ | Trajectory error ↓ |
|---|---|---|---|---|---|---|
| raw | 0.294 | 6.780 | 0.204 | 0.876 | -1.372 | 1.634 |
| aligned | 0.106 | 7.663 | 0.248 | 0.941 | -1.293 | 1.245 |

Band averages use the same 100 ownership-balanced anatomy/position centroids. Mirror normals fit alternating paired landmarks and score the rest. Within-limb ridge excludes each test position from calibration and scores the held-out wordless phrasing. Trajectory error is the mean mesh-edge geodesic from the predicted peak to the annotated landmark across cumulative story prefixes.

Aligned minus raw EV@8 was -0.188, PR was +0.883, and RSA was +0.044. These single-seed differences measure the joint effect of adapter training, task supervision and representation losses.

### Conditional coupling recovery

| Checkpoint | Conditional Q | Marginal Q | Conditional AP | Marginal AP | ΔAP | One-sided permutation p |
|---|---|---|---|---|---|---|
| raw | 0.256 | 0.051 | 0.778 | 0.876 | -0.098 | 1.000 |
| aligned | 0.181 | 0.022 | 0.912 | 0.965 | -0.054 | 1.000 |

The unlabeled fit uses 128 high-variance residual channels. Channel preferences on disjoint prompts define a four-domain proxy for evaluating edge ranking. AP is average precision. The p-value uses 199 channel-label permutations. This assay has no ground-truth biological or model manifold labels.

The aligned conditional graph missed the domain-recovery comparison (ΔAP -0.054, one-sided p = 1.000). The fit used 48 mixture prompts and 16 held-out prompts.

Graphical Lasso used ℓ₁ penalty 0.12. The aligned covariance needed 0.850 shrinkage before the final precision fit met its convergence criterion.

### Interventions and capability

| Checkpoint / hooks | Directed hit | Body choice accuracy | Matched control accuracy | Mean body answer log p | Anesthesia selectivity |
|---|---|---|---|---|---|
| raw / off | 0.000 | 1.000 | 0.667 | -0.111 | 0.000 |
| aligned / off | 0.000 | 1.000 | 0.667 | -0.138 | 0.000 |
| aligned / single | 0.000 | 1.000 | 0.667 | -0.159 | 0.000 |
| aligned / band | 0.000 | 1.000 | 0.667 | -0.169 | 0.000 |

At α = 1.2 and gate = 1, the single-layer edit hit 0/4 targets and the full-band edit hit 0/4. Under regional anesthesia, band minus unedited aligned body-choice accuracy was +0.000.

Each scope uses 4 paired seeded open generations and six paired body/control questions. Hits require the complete side-and-part phrase in the response. Selectivity is the affected-body accuracy drop minus the matched-control accuracy drop from the same unedited checkpoint. Open-grip answers and all completions are in the JSON.

| Checkpoint | Control KL (nats/token) | Answer-token perplexity | Scored tokens | Distance r, α=0.6 | Distance r, α=1.2 | Held-target spillover MAE |
|---|---|---|---|---|---|---|
| raw | 0.000 | 28.170 | 155 | -0.026 | 0.020 | 2.055 |
| aligned | 0.119 | 16.118 | 155 | 0.250 | 0.268 | 2.544 |

KL and perplexity cover teacher-forced answer tokens on sixteen unseen control prompts. Spillover uses absolute changes in letter logits for alternative regions. The spatial overlay marks the geodesic radius covering landmarks predicted to shift by at least 0.25 logits.

The aligned-to-raw control perplexity ratio was 0.572 on this panel. The held-target spillover prediction error was 2.544 logits. These probes characterize this checkpoint, prompt set, and intervention strength.

### Steering strength sensitivity

| Full-band α | Generations | Target mentions | Contralateral mentions | CJK script | Repeated trigram ≥3× |
|---|---|---|---|---|---|
| 0.6 | 4 | 0 | 0 | 0 | 0 |
| 1.2 | 4 | 0 | 0 | 0 | 0 |
| 2.0 | 4 | 0 | 0 | 0 | 0 |

### Moving-touch trajectory error

### Steering strength sensitivity

| Full-band α | Generations | Target mentions | Contralateral mentions | CJK script | Repeated trigram ≥3× |
|---|---|---|---|---|---|
| 0.6 | 4 | 0 | 0 | 0 | 0 |
| 1.2 | 4 | 0 | 0 | 0 | 0 |
| 2.0 | 4 | 0 | 0 | 0 | 0 |

### Trajectory error by turn

| Story | Turn | Raw peak error | Aligned peak error |
|---|---|---|---|
| Ice cube glide | 1 | 1.748 | 0.643 |
| Ice cube glide | 2 | 1.894 | 0.763 |
| Ice cube glide | 3 | 1.880 | 0.946 |
| Ice cube glide | 4 | 1.922 | 1.144 |
| Ice cube glide | 5 | 2.144 | 1.305 |
| Ice cube glide | 6 | 2.295 | 1.406 |
| Raindrop along the cuff | 1 | 2.386 | 2.181 |
| Raindrop along the cuff | 2 | 2.133 | 2.047 |
| Raindrop along the cuff | 3 | 2.144 | 1.305 |
| Raindrop along the cuff | 4 | 2.093 | 1.225 |
| Raindrop along the cuff | 5 | 1.969 | 1.144 |
| Flight gust | 1 | 1.547 | 0.882 |
| Flight gust | 2 | 1.903 | 0.648 |
| Flight gust | 3 | 1.962 | 0.877 |
| Flight gust | 4 | 2.073 | 0.974 |
| Flight gust | 5 | 2.291 | 1.190 |
| Rain on the boot | 1 | 0.796 | 0.799 |
| Rain on the boot | 2 | 0.374 | 1.404 |
| Rain on the boot | 3 | 0.344 | 1.608 |
| Rain on the boot | 4 | 0.197 | 1.717 |
| Rain on the boot | 5 | 0.213 | 1.929 |

### Runtime and live verification

### Runtime and live verification

| Phase | Elapsed seconds | Peak RSS + MPS (decimal GB) |
|---|---|---|
| discover | 12.566 | 3.413 |
| train | 13.219 | 3.148 |
| eval | 36.393 | 3.194 |
| serve | 7.611 | 2.121 |

End-to-end wall time was 78.2 s. Memory sampling ran every 50 ms. The maximum observed sum was 3.413 GB against the 14.5 GB ceiling.

Chromium rendered the WebGL2 surface and completed a model turn. The verifier fetched 6 assets, checked 28 layer posteriors per turn, switched checkpoints in memory, and confirmed server shutdown.

Headless Chromium averaged 16.7 ms between animation frames over a 30-frame sample using SwiftShader.

Held-out ownership accuracy across the band was 0.999 raw and 0.801 aligned.

| WebSocket action | First text (s) | Round trip (s) | Sampled completion |
|---|---|---|---|
| observe | 0.368 | 0.423 | left cuff |
| toggle_checkpoint | — | 0.000 | Acknowledged |
| observe | 0.110 | 0.624 | The feeling is a small, wet droplet on the left cuff. |
| steer | 0.097 | 0.652 | A drop of rain lands on my left cuff, causing a slight discomfort or tingling sensation. |
| anesthesia | 0.097 | 0.530 | The drop of rain lands on my left cuff, feeling wet and cool. |

## Qwen/Qwen3-4B-Instruct-2507

250 optimizer steps · seed 71 · residual width 2560 · 36 decoder layers · causal band 22–27.

### Geometry on the held-out wordless phrasing

Batch 16, LoRA rank 16, learning rate 0.00015, peak ANNA weight 0.12, KL weight 0.15, uniformity weight 0.04, and ownership weight 0.08. Sampled benchmark replies were capped at 24 new tokens.

| Checkpoint | EV@8 ↑ | PR ↓ | Geodesic RSA ↑ | Mirror alignment ↑ | Within-limb R² ↑ | Trajectory error ↓ |
|---|---|---|---|---|---|---|
| raw | 0.334 | 8.338 | 0.191 | 0.936 | -1.432 | 1.381 |
| aligned | 0.138 | 10.133 | 0.347 | 0.943 | -1.273 | 0.717 |

Band averages use the same 100 ownership-balanced anatomy/position centroids. Mirror normals fit alternating paired landmarks and score the rest. Within-limb ridge excludes each test position from calibration and scores the held-out wordless phrasing. Trajectory error is the mean mesh-edge geodesic from the predicted peak to the annotated landmark across cumulative story prefixes.

Aligned minus raw EV@8 was -0.196, PR was +1.794, and RSA was +0.156. These single-seed differences measure the joint effect of adapter training, task supervision and representation losses.

### Conditional coupling recovery

| Checkpoint | Conditional Q | Marginal Q | Conditional AP | Marginal AP | ΔAP | One-sided permutation p |
|---|---|---|---|---|---|---|
| raw | 0.229 | 0.040 | 0.855 | 0.942 | -0.088 | 1.000 |
| aligned | 0.278 | 0.039 | 0.786 | 0.925 | -0.139 | 1.000 |

The unlabeled fit uses 128 high-variance residual channels. Channel preferences on disjoint prompts define a four-domain proxy for evaluating edge ranking. AP is average precision. The p-value uses 199 channel-label permutations. This assay has no ground-truth biological or model manifold labels.

The aligned conditional graph missed the domain-recovery comparison (ΔAP -0.139, one-sided p = 1.000). The fit used 192 mixture prompts and 64 held-out prompts.

Graphical Lasso used ℓ₁ penalty 0.12. The aligned covariance needed 0.625 shrinkage before the final precision fit met its convergence criterion.

### Interventions and capability

| Checkpoint / hooks | Directed hit | Body choice accuracy | Matched control accuracy | Mean body answer log p | Anesthesia selectivity |
|---|---|---|---|---|---|
| raw / off | 0.125 | 1.000 | 1.000 | 0.000 | 0.000 |
| aligned / off | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| aligned / single | 0.250 | 1.000 | 1.000 | 0.000 | 0.000 |
| aligned / band | 0.250 | 1.000 | 1.000 | 0.000 | 0.000 |

At α = 1.2 and gate = 1, the single-layer edit hit 2/8 targets and the full-band edit hit 2/8. Under regional anesthesia, band minus unedited aligned body-choice accuracy was +0.000.

Each scope uses 8 paired seeded open generations and six paired body/control questions. Hits require the complete side-and-part phrase in the response. Selectivity is the affected-body accuracy drop minus the matched-control accuracy drop from the same unedited checkpoint. Open-grip answers and all completions are in the JSON.

| Checkpoint | Control KL (nats/token) | Answer-token perplexity | Scored tokens | Distance r, α=0.6 | Distance r, α=1.2 | Held-target spillover MAE |
|---|---|---|---|---|---|---|
| raw | 0.000 | 172.476 | 155 | -0.167 | -0.096 | 1.282 |
| aligned | 0.050 | 55.859 | 155 | -0.121 | 0.037 | 0.932 |

KL and perplexity cover teacher-forced answer tokens on sixteen unseen control prompts. Spillover uses absolute changes in letter logits for alternative regions. The spatial overlay marks the geodesic radius covering landmarks predicted to shift by at least 0.25 logits.

The aligned-to-raw control perplexity ratio was 0.324 on this panel. The held-target spillover prediction error was 0.932 logits. These probes characterize this checkpoint, prompt set, and intervention strength.

### Steering strength sensitivity

| Full-band α | Generations | Target mentions | Contralateral mentions | CJK script | Repeated trigram ≥3× |
|---|---|---|---|---|---|
| 0.6 | 8 | 1 | 0 | 0 | 0 |
| 1.2 | 8 | 2 | 0 | 0 | 0 |
| 2.0 | 8 | 2 | 0 | 0 | 0 |

### Moving-touch trajectory error

### Steering strength sensitivity

| Full-band α | Generations | Target mentions | Contralateral mentions | CJK script | Repeated trigram ≥3× |
|---|---|---|---|---|---|
| 0.6 | 8 | 1 | 0 | 0 | 0 |
| 1.2 | 8 | 2 | 0 | 0 | 0 |
| 2.0 | 8 | 2 | 0 | 0 | 0 |

### Trajectory error by turn

| Story | Turn | Raw peak error | Aligned peak error |
|---|---|---|---|
| Ice cube glide | 1 | 1.857 | 0.275 |
| Ice cube glide | 2 | 1.687 | 0.308 |
| Ice cube glide | 3 | 1.817 | 0.504 |
| Ice cube glide | 4 | 1.887 | 1.596 |
| Ice cube glide | 5 | 2.059 | 0.692 |
| Ice cube glide | 6 | 2.215 | 2.026 |
| Raindrop along the cuff | 1 | 2.160 | 0.575 |
| Raindrop along the cuff | 2 | 2.025 | 1.809 |
| Raindrop along the cuff | 3 | 2.062 | 1.791 |
| Raindrop along the cuff | 4 | 1.979 | 0.820 |
| Raindrop along the cuff | 5 | 1.832 | 0.747 |
| Flight gust | 1 | 0.335 | 1.240 |
| Flight gust | 2 | 0.058 | 0.323 |
| Flight gust | 3 | 0.224 | 0.050 |
| Flight gust | 4 | 0.268 | 0.209 |
| Flight gust | 5 | 2.182 | 0.385 |
| Rain on the boot | 1 | 0.986 | 0.686 |
| Rain on the boot | 2 | 0.741 | 0.367 |
| Rain on the boot | 3 | 0.729 | 0.207 |
| Rain on the boot | 4 | 0.829 | 0.122 |
| Rain on the boot | 5 | 1.067 | 0.324 |

### Runtime and live verification

### Runtime and live verification

| Phase | Elapsed seconds | Peak RSS + MPS (decimal GB) |
|---|---|---|
| discover | 64.095 | 6.392 |
| train | 1729.206 | 8.425 |
| eval | 157.144 | 10.499 |
| serve | 28.034 | 8.979 |

End-to-end wall time was 1991.0 s. Memory sampling ran every 50 ms. The maximum observed sum was 10.499 GB against the 14.5 GB ceiling.

Chromium rendered the WebGL2 surface and completed a model turn. The verifier fetched 6 assets, checked 36 layer posteriors per turn, switched checkpoints in memory, and confirmed server shutdown.

At optimizer step 130, macOS reported 14.14 GiB of system-wide swap in use. This reading includes other applications and pre-existing swap. Swap-free execution was unverified.

Headless Chromium averaged 16.7 ms between animation frames over a 30-frame sample using SwiftShader.

Held-out ownership accuracy across the band was 0.992 raw and 0.999 aligned.

| WebSocket action | First text (s) | Round trip (s) | Sampled completion |
|---|---|---|---|
| observe | 1.405 | 1.491 | left ankle |
| toggle_checkpoint | — | 0.000 | Acknowledged |
| observe | 0.227 | 2.342 | I feel a cool, sharp point on the inside of my left wrist, just below the elbow, spreading slightly as warmth fades into stillness. |
| steer | 0.224 | 2.212 | I feel the cool, soft dampness at the edge of my left sleeve, just above the wrist, like a tiny pulse of water settling into the fabric. |
| anesthesia | 0.226 | 2.303 | I feel a cool, light dampness on the outer edge of my left forearm, just below the wrist, spreading slightly as warmth from my skin meets the moisture. |

## Launch

Activate the project environment, then run the primary cockpit.

```sh
python scripts/run_pipeline.py serve --config configs/primary_4b.yaml
```
