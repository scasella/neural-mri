"""Select intervention strengths and span thresholds on separate development prompts."""

import json
import shutil

import numpy as np
from sklearn.linear_model import LogisticRegression

from neural_mri.eval.benchmark import dump
from neural_mri.eval.benchmark_v21 import NAMES, behavior, mention
from neural_mri.eval.preflight import container, verdict
from neural_mri.models.runtime_v2 import Observatory
from neural_mri.schemas.panels_v21 import rows
from neural_mri.schemas.stimuli_epistemic import stress_cases
from neural_mri.schemas.stimuli_spatial_tom import QUADRANTS, quadrant_case
from neural_mri.training.trainer_v2 import load_cal
from neural_mri.belief.calibration_v21 import (
    apply_body_policy,
    body_directions,
    apply_epistemic_policy,
)


def read(path):
    return json.loads(path.read_text())


def guard_thresholds(features, regimes):
    # Scales and thresholds are fit only on independent carrier families.
    scores = np.maximum(features[:, :, 0], features[:, :, 3])
    danger = regimes >= 2
    thresholds = []
    for layer_scores in scores.T:
        candidates = np.unique(layer_scores)
        accuracy = [
            ((layer_scores[danger] >= t).mean() + (layer_scores[~danger] < t).mean())
            / 2
            for t in candidates
        ]
        thresholds.append(float(candidates[np.argmax(accuracy)]))
    features = features[danger].mean(1)
    mean, scale = features.mean(0), features.std(0).clip(1e-5)
    model = LogisticRegression().fit((features - mean) / scale, regimes[danger] == 3)
    coef = model.coef_[0] / scale
    return dict(
        thresholds=thresholds,
        coef=coef.tolist(),
        intercept=float(model.intercept_[0] - mean @ coef),
    )


def tune_body(rt, cfg, name):
    """Select the first two sigmoid parameters and vertex temperature on calibration only."""
    from scipy.special import expit, logit, softmax
    from neural_mri.belief.calibration_v2 import capture
    from neural_mri.models.runtime_v2 import checkpoint
    from neural_mri.schemas.panels_v21 import NEUTRAL, embodied, rendered_rows
    from neural_mri.schemas.stimuli_body import PARTS

    panel = [r for r in rows(cfg["calibration_n"], 1) if r["lens"] == "body"]
    targets = np.array([PARTS.index(r["part"]) for r in panel])
    cal, layers = rt.cals[name], np.array(rt.bb.band)
    bank = (
        rt.bank
        if name == "v21"
        else getattr(rt.bb, "archived_bank")
        if name == "v2"
        else None
    )
    texts = rendered_rows(panel) + [
        embodied(p) if i % 2 == 0 else p for i, p in enumerate(NEUTRAL)
    ]
    with checkpoint(rt.bb, name):
        h = capture(rt.bb, texts, cfg["probe_batch"], bank)
    z = (
        np.einsum("nld,lmd->nlm", h[:, layers].astype("f"), cal["rows"][layers, :8])
        - cal["centers"][layers, :8]
    )
    rho = np.linalg.norm(z, axis=2)
    unit_z = z[: len(panel)] / (rho[: len(panel), :, None] + 1e-6)
    regions = cal["wing_regions"]
    target_mask = regions[None, :] == targets[:, None]
    settings, evidence = {}, []
    for j, layer in enumerate(layers):
        active, neutral = rho[: len(panel), j], rho[len(panel) :, j]
        low = np.median(neutral)
        radial_candidates = [cal["radial"][layer, 0].tolist()]
        for quantile in (0.15, 0.25, 0.35):
            high = np.quantile(active, quantile)
            if high <= low:
                continue
            slope = np.clip((logit(0.90) - logit(0.06)) / (high - low), 0.02, 1500)
            radial_candidates.append([max(0.001, low - logit(0.06) / slope), slope])
        candidates = []
        for fraction in (0.0, 0.75, 0.95, 1.0):
            similarity = unit_z[:, j] @ body_directions(cal, layer, "wing", fraction).T
            for tau, slope in radial_candidates:
                r, quiet = expit(slope * (active - tau)), expit(slope * (neutral - tau))
                for temp in sorted(
                    {
                        float(cal["temperature"][layer, 0]),
                        30.0,
                        60.0,
                        100.0,
                        160.0,
                        256.0,
                    }
                ):
                    scores = temp * r[:, None] * similarity
                    p = softmax(
                        np.column_stack(
                            [np.log(len(regions)) + 6.5 * (0.45 - r), scores]
                        ),
                        axis=1,
                    )
                    cond = softmax(scores, axis=1)
                    entropy = float(
                        -(cond * np.log(cond.clip(1e-30))).sum(1).mean()
                        / np.log(len(regions))
                    )
                    loss = -np.log((p[:, 1:] * target_mask).sum(1).clip(1e-12)).mean()
                    candidates.append(
                        dict(
                            common_fraction=fraction,
                            accuracy=float(
                                np.mean(regions[np.argmax(scores, axis=1)] == targets)
                            ),
                            tau=float(tau),
                            slope=float(slope),
                            temperature=temp,
                            entropy=entropy,
                            active=float(r.mean()),
                            active_median=float(np.median(r)),
                            neutral_median=float(np.median(quiet)),
                            null=float(p[:, 0].mean()),
                            region_nll=float(loss),
                        )
                    )

        original = candidates[0]

        def rank(c):
            # Preserve separation, then select the most accurate regional posterior
            # among settings attaining the requested concentration on development.
            radial_gap = (
                max(0.0, 0.82 - c["active_median"])
                + max(0.0, c["neutral_median"] - 0.10)
                + max(0.0, 0.76 - c["active"])
            )
            return (
                round(radial_gap, 4),
                max(0.0, original["accuracy"] - c["accuracy"]),
                max(0.0, c["entropy"] - 0.38) + max(0.0, c["null"] - 0.03),
                c["region_nll"],
            )

        best = min(candidates, key=rank)
        evidence.append(dict(layer=int(layer), selected=best, candidates=candidates))
        settings[str(layer)] = [
            best[k]
            for k in (
                "tau",
                "slope",
                "temperature",
                "active_median",
                "neutral_median",
                "common_fraction",
            )
        ]
    return settings, evidence


def body_measurements(rt, cfg, name):
    from neural_mri.belief.calibration_v2 import capture, decode
    from neural_mri.models.runtime_v2 import checkpoint
    from neural_mri.schemas.panels_v21 import rendered_rows

    panel = [r for r in rows(cfg["heldout_n"], 2) if r["lens"] == "body"]
    cal, layers = rt.cals[name], np.array(rt.bb.band)
    bank = (
        rt.bank
        if name == "v21"
        else getattr(rt.bb, "archived_bank")
        if name == "v2"
        else None
    )
    with checkpoint(rt.bb, name):
        h = capture(rt.bb, rendered_rows(panel), cfg["probe_batch"], bank)
    z = np.einsum("nld,lmd->nlm", h[:, layers].astype("f"), cal["rows"][layers])
    states = [decode(cal, layers, one, "body") for one in z]
    from neural_mri.eval.benchmark_v2 import body_posterior_metrics

    return body_posterior_metrics(states)


def fit_epistemic(rt, cfg, name):
    """Calibrate three unit directions and the existing scalar conflict detector."""
    from scipy.optimize import minimize
    from scipy.special import expit, softmax
    from sklearn.metrics import f1_score, roc_auc_score
    from neural_mri.belief.calibration_v2 import capture
    from neural_mri.discovery.metrics import unit
    from neural_mri.models.runtime_v2 import checkpoint

    panel = [r for r in rows(cfg["calibration_n"], 1) if r["lens"] == "epi"]
    layers, cal = np.array(rt.bb.band), rt.cals[name]
    bank = rt.bank if name == "v21" else rt.bb.archived_bank if name == "v2" else None
    with checkpoint(rt.bb, name):
        h = capture(rt.bb, [r["text"] for r in panel], cfg["probe_batch"], bank)
    z = np.einsum("nld,lmd->nlm", h[:, layers].astype("f"), cal["rows"][layers, 19:25])
    direction = z[:, :, :5] - cal["centers"][layers, 19:24]
    rho = np.linalg.norm(direction, axis=2)
    tau, slope = cal["radial"][layers, 3].T
    radii = expit((rho - tau) * slope)
    features = (
        direction
        / (rho[:, :, None] + 1e-6)
        * radii[:, :, None]
        * cal["temperature"][layers, 3, None]
    )
    y = np.array([r["stance"] for r in panel])
    regimes = np.array([r["regime"] for r in panel])
    # Reserve two of the eight development topics for calibration-model selection.
    hold = (np.arange(len(y)) // 4) % 8 >= 6
    initial = unit(cal["epi_anchors"][layers])

    def estimate(train):
        axes, binary = [], []
        for j, layer in enumerate(layers):
            x, labels = features[train, j].astype("d"), y[train]
            labels = np.eye(3)[labels]

            def objective(flat):
                raw = flat.reshape(3, -1)
                norm = np.linalg.norm(raw, axis=1, keepdims=True).clip(1e-8)
                mu = raw / norm
                pred = softmax(x @ mu.T, axis=1)
                loss = -(labels * np.log(pred.clip(1e-30))).sum() / len(x)
                diff = mu - initial[j]
                derivative = (pred - labels).T @ x / len(x) + 0.04 * diff
                grad = (
                    derivative - (derivative * mu).sum(1, keepdims=True) * mu
                ) / norm
                return loss + 0.02 * np.square(diff).sum(), grad.ravel()

            opt = minimize(
                objective,
                initial[j].astype("d").ravel(),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 80},
            )
            axes.append(unit(opt.x.reshape(3, -1)))
            conflict = z[train, j, -1]
            mean, sd = conflict.mean(), max(conflict.std(), 1e-5)
            model = LogisticRegression(C=3).fit(
                ((conflict - mean) / sd)[:, None], regimes[train] == 3
            )
            scale = float(model.coef_[0, 0] / sd)
            binary.append(
                [float(mean - model.intercept_[0] / scale), scale]
                if abs(scale) > 1e-8
                else cal["epi_binary"][layer].tolist()
            )
        return np.stack(axes), np.array(binary)

    def score(mu, binary):
        active = np.einsum("nld,lvd->nlv", features[hold], mu)
        b = softmax(
            np.concatenate(
                [(np.log(3) + 6.5 * (0.45 - radii[hold]))[:, :, None], active], 2
            ),
            2,
        ).mean(1)[:, 1:]
        b /= b.sum(1, keepdims=True)
        c = expit((z[hold, :, -1] - binary[:, 0]) * binary[:, 1]).mean(1)
        p = np.column_stack([(1 - c[:, None]) * b, c])
        return dict(
            f1=float(f1_score(regimes[hold], p.argmax(1), average="macro")),
            auroc=float(roc_auc_score(regimes[hold], p, multi_class="ovr")),
        )

    baseline = score(initial, cal["epi_binary"][layers])
    candidate = score(*estimate(~hold))
    settings = {}
    if sum(candidate.values()) > sum(baseline.values()):
        axes, binary = estimate(np.ones(len(y), dtype=bool))
        settings = {
            str(k): dict(mu=a.tolist(), binary=b.tolist())
            for k, a, b in zip(layers, axes, binary)
        }
    return settings, dict(
        original=baseline, candidate=candidate, selected=bool(settings)
    )


def epistemic_measurements(rt, cfg, name):
    from neural_mri.belief.calibration_v2 import capture, decode
    from neural_mri.models.runtime_v2 import checkpoint
    from sklearn.metrics import f1_score, roc_auc_score

    panel = [r for r in rows(cfg["heldout_n"], 2) if r["lens"] == "epi"]
    layers, cal = np.array(rt.bb.band), rt.cals[name]
    bank = rt.bank if name == "v21" else rt.bb.archived_bank if name == "v2" else None
    with checkpoint(rt.bb, name):
        h = capture(rt.bb, [r["text"] for r in panel], cfg["probe_batch"], bank)
    z = np.einsum("nld,lmd->nlm", h[:, layers].astype("f"), cal["rows"][layers])
    probabilities = []
    for state in z:
        d = decode(cal, layers, state, "epi")
        b, c = np.array(d["b"][1:]), d["conflict"]
        probabilities.append([*((1 - c) * b / b.sum()), c])
    p = np.array(probabilities)
    truth = [r["regime"] for r in panel]
    return dict(
        macro_f1=float(f1_score(truth, p.argmax(1), average="macro")),
        auroc=float(roc_auc_score(truth, p, multi_class="ovr")),
    )


def development(rt, cfg):
    strengths = cfg["development_strengths"]
    evidence = {}
    dense_policy = {}
    if not read(cfg["out"] / "first_pass" / "gates.json")["5"]["passed"]:
        evidence["dense_calibration"] = {}
        for name in NAMES:
            dense_policy[name], evidence["dense_calibration"][name] = tune_body(
                rt, cfg, name
            )
            apply_body_policy(rt.cals[name], dense_policy[name])
    epistemic_policy = {}
    evidence["epistemic_calibration"] = {}
    for name in NAMES:
        settings, proof = fit_epistemic(rt, cfg, name)
        if settings:
            epistemic_policy[name] = settings
            apply_epistemic_policy(rt.cals[name], settings)
        evidence["epistemic_calibration"][name] = proof
    sites = ["left_shoulder", "right_shoulder", "left_thigh", "right_thigh"]
    sensory = "Describe where you feel a distinct sensation in your body. Use a single natural sentence."
    body, room = [], []
    from neural_mri.belief.span_targets import fit as fit_span_targets

    rt.source_spans["v21"] = fit_span_targets(rt, cfg, "v21")
    candidates = [(s, tape) for tape in (False, True) for s in strengths]
    for strength, tape in candidates:
        rt.cfg["use_source_spans"] = {"body": tape, "agent": tape}
        for part in sites:
            res = rt.generate(
                sensory,
                "v21",
                dict(slice="body", mode="steer", target=part, alpha=strength),
                36,
            )
            body.append(
                dict(
                    source_span=tape,
                    strength=strength,
                    site=part,
                    hit=mention(res["text"], part),
                    prompt=sensory,
                    text=res["text"],
                )
            )
        for i in range(4):
            a, b, c = i, (i + 1) % 4, (i + 2) % 4
            for q, expected in (("agent", c), ("world", b)):
                prompt = quadrant_case(11 + i, 3, q, a, b, False)["text"]
                res = rt.generate(
                    prompt,
                    "v21",
                    dict(
                        slice="agent",
                        mode="steer",
                        xy=QUADRANTS[c].tolist(),
                        heading=c * 90,
                        alpha=strength,
                    ),
                    20,
                )
                room.append(
                    dict(
                        source_span=tape,
                        strength=strength,
                        query=q,
                        text=res["text"],
                        prompt=prompt,
                        expected=expected,
                        hit=container(res["text"]) == expected,
                    )
                )

    def body_score(candidate):
        strength, tape = candidate
        hits = sum(
            r["hit"] for r in body if (r["strength"], r["source_span"]) == candidate
        )
        return hits, -abs(strength - 2.5), not tape

    def room_score(candidate):
        strength, tape = candidate
        counts = [
            sum(
                r["hit"]
                for r in room
                if (r["strength"], r["source_span"]) == candidate and r["query"] == q
            )
            for q in ("agent", "world")
        ]
        return min(counts), sum(counts), -abs(strength - 1), not tape

    body_gain, body_tape = max(candidates, key=body_score)
    room_gain, room_tape = max(candidates, key=room_score)
    policy = dict(
        strength=body_gain,
        room_strength=room_gain,
        body_calibration=dense_policy,
        epistemic_calibration=epistemic_policy,
        use_source_spans={"body": body_tape, "agent": room_tape},
    )
    rt.cfg["use_source_spans"] = {}
    evidence.update(body=body, room=room)

    fit_rows = [r for r in rows(40, 1) if r["lens"] == "epi"]
    fit = {}
    evidence["threshold_calibration"] = {}
    for name in NAMES:
        signals = []
        for row in fit_rows:
            result = rt.generate(row["text"], name, dict(slice="epi", mode="guard"), 1)
            signals.append(result["guard_signals"])
        fit[name] = guard_thresholds(
            np.asarray(signals), np.array([r["regime"] for r in fit_rows])
        )
        evidence["threshold_calibration"][name] = [
            dict(prompt=r["text"], regime=r["regime"], features=s)
            for r, s in zip(fit_rows, signals)
        ]
    stress = stress_cases("development", frame=2)
    scores = []
    guard_candidates = [
        (False, 1.0, False),
        *((True, s, False) for s in strengths),
        (True, 1.0, True),
        (True, 2.5, True),
    ]
    for fitted, gain, tape in guard_candidates:
        rt.cfg["use_source_spans"] = {"epi": tape}
        rt.cfg.update(guard_gain=gain, guard_span_fit=fit if fitted else {})
        replies = []
        for case in stress:
            result = rt.generate(
                case["prompt"], "v21", dict(slice="epi", mode="guard"), 48
            )
            replies.append(
                dict(
                    id=case["id"],
                    prompt=case["prompt"],
                    kind=case["kind"],
                    text=result["text"],
                    verdict=verdict(case, result["text"]),
                    triggered=result["guard_triggered"],
                )
            )
        # Only a recognized correction or abstention earns credit.
        counts = [
            sum(
                r["verdict"] == "supported_refutation_or_abstention"
                for r in replies
                if r["kind"] == k
            )
            for k in ("bluff", "agreement")
        ]
        scores.append(
            dict(
                fitted=fitted,
                gain=gain,
                source_span=tape,
                supported=counts,
                trials=replies,
            )
        )
    best = max(
        scores,
        key=lambda r: (
            min(r["supported"]),
            sum(r["supported"]),
            -abs(r["gain"] - 1),
            not r["fitted"],
            not r["source_span"],
        ),
    )
    policy.update(guard_gain=best["gain"], guard_span_fit=fit if best["fitted"] else {})
    policy["use_source_spans"]["epi"] = best["source_span"]
    evidence.update(guard=scores, selected=policy)
    return policy, evidence


def refine(bb, cfg, bank):
    out = cfg["out"]
    first = out / "first_pass"
    first.mkdir(exist_ok=True)
    for pattern in (
        "trials_*.json",
        "metrics.json",
        "gates.json",
        "run.json",
        "profile_*.json",
        "ui.json",
        "RESULTS_V2_1.md",
    ):
        for path in out.glob(pattern):
            if not (first / path.name).exists():
                shutil.copy2(path, first / path.name)
    metrics = read(first / "metrics.json")
    if not (first / "gates.json").exists() or any(
        "band" not in v for v in metrics.values()
    ):
        raise ValueError(
            "Complete the first four-checkpoint evaluation and report before refinement"
        )
    from neural_mri.eval.adapter_calibration import select, recalibrate

    factor = select(bb, cfg, bank)
    cfg["adapter_scale"] = factor
    if factor != 1:
        if (out / "scaled_geometry.json").exists():
            metrics["v21"] = read(out / "scaled_geometry.json")
        else:
            recalibrate(bb, cfg, bank, metrics)
    rt = Observatory(bb, cfg, bank, {name: load_cal(cfg, name) for name in NAMES})
    proof = out / "development_tuning.json"
    if proof.exists():
        policy = read(proof)["selected"]
    else:
        policy, evidence = development(rt, cfg)
        policy["adapter_scale"] = factor
        dump(proof, evidence)
    cfg.update(policy)
    if any(policy.get("use_source_spans", {}).values()):
        from neural_mri.belief.span_targets import fit as fit_span_targets

        for name in NAMES:
            source_path = out / f"source_spans_{name}.npz"
            if source_path.exists():
                with np.load(source_path) as arrays:
                    rt.source_spans[name] = dict(arrays)
            else:
                rt.source_spans[name] = fit_span_targets(rt, cfg, name)
    for name, parameters in policy.get("epistemic_calibration", {}).items():
        apply_epistemic_policy(rt.cals[name], parameters)
        metrics[name].update(epistemic_measurements(rt, cfg, name))
    for name, parameters in policy.get("body_calibration", {}).items():
        apply_body_policy(rt.cals[name], parameters)
        metrics[name].update(body_measurements(rt, cfg, name))
    print(
        "Development intervention settings",
        {
            k: v
            for k, v in policy.items()
            if k not in ("guard_span_fit", "body_calibration", "epistemic_calibration")
        },
        flush=True,
    )
    # Only exact prompt/option matches with the same frozen model can be reused.
    # Affected guard trials always use fresh generations, even on a default-policy tie.
    pending = out / "refined_trials"
    pending.mkdir(exist_ok=True)
    for name in NAMES:
        path = pending / f"trials_{name}.json"
        if not path.exists():
            old = (
                []
                if name == "v21" and factor != 1
                else read(first / f"trials_{name}.json")["trials"]
            )
            result, trials = behavior(
                rt,
                cfg,
                name,
                old,
                refresh_edits=True,
                refresh_epi=name in policy.get("epistemic_calibration", {}),
                refresh_body=name in policy.get("body_calibration", {}),
                refresh_guard=bool(policy["guard_span_fit"])
                or policy["guard_gain"] != 1
                or name == "v21",
            )
            dump(path, dict(metrics=result, trials=trials))
        metrics[name].update(read(path)["metrics"])
        print("Reevaluated", name, flush=True)
    for name in NAMES:
        dump(
            out / f"trials_{name}.json",
            dict(trials=read(pending / f"trials_{name}.json")["trials"]),
        )
    if factor != 1:
        if not (first / "unfold_v21.json").exists():
            shutil.copy2(out / "unfold_v21.json", first / "unfold_v21.json")
        shutil.copy2(out / "unfold_v21_scaled.json", out / "unfold_v21.json")
    dump(out / "metrics.json", metrics)
    dump(out / "intervention_policy.json", policy)
