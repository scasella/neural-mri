"""Carrier-adjusted frame fitting and independent radial/angle calibration."""

import time
import numpy as np
from scipy.special import expit, softmax, logit
from neural_mri.belief.calibration_v2 import (
    capture,
    layout,
    ridge,
    signed_qr,
    heading_features,
    LABELS,
)
from neural_mri.discovery.intrinsic_unfold import warm_axes, remove_carriers
from neural_mri.discovery.metrics import unit
from neural_mri.models.subspace_bank import SLICES
from neural_mri.schemas.panels_v2 import CONTROLS
from neural_mri.schemas.panels_v21 import rows, NEUTRAL, rendered_rows, embodied
from neural_mri.schemas.stimuli_spatial_tom import QUADRANTS, CONTAINERS
from neural_mri.schemas.stimuli_body import PARTS
from neural_mri.schemas.mesh_3d import mesh

LABELS21 = {**LABELS, "world": CONTAINERS, "agent": CONTAINERS}


def geometry_inputs(info, sl):
    return np.column_stack(
        [
            QUADRANTS[[r[sl] for r in info]],
            heading_features(
                [r["agent_heading" if sl == "agent" else "heading"] for r in info]
            ),
            np.ones(len(info)),
        ]
    ).astype("f")


def warm_frame(h, group, label, examples):
    axes = []
    for sl, ss in SLICES.items():
        ix = group[sl]
        sub = h[ix]
        ls = label[sl]
        info = [examples[i] for i in ix]
        fam = [r["family"] for r in info]
        axes.extend(warm_axes(sub, fam, ls, ss.stop - ss.start))
        if sl in ("body", "epi"):
            key = "own" if sl == "body" else "conflict"
            flag = np.array([r[key] for r in info])
            clean = remove_carriers(sub, fam)
            axes.append(clean[flag == 1].mean(0) - clean[flag == 0].mean(0))
    return signed_qr(axes)


def vertices(cal, layer, wings):
    key = "wing" if wings else "human"
    return cal[key + "_unit"][layer], cal[key + "_regions"].astype(int)


def calibrate(bb, cfg, bank=None):
    started = time.monotonic()
    fit = rows(cfg["calibration_n"], 0)
    valid = rows(cfg["calibration_n"], 1)
    x = capture(
        bb,
        rendered_rows(fit)
        + [embodied(t) if i % 2 == 0 else t for i, t in enumerate(CONTROLS)],
        cfg["probe_batch"],
        bank,
    )
    fit_time = time.monotonic() - started
    y = capture(
        bb,
        rendered_rows(valid)
        + [embodied(t) if i % 2 == 0 else t for i, t in enumerate(NEUTRAL)],
        cfg["probe_batch"],
        bank,
    )
    g, lab = layout(fit)
    vg, vl = layout(valid)
    fixed = (
        {layer: q.detach().cpu().numpy() for layer, q in bank.frames().items()}
        if bank
        else {}
    )
    d = {}

    def add(k, val):
        d.setdefault(k, []).append(val)

    anatomy = {k: mesh(w) for k, w in (("human", False), ("wing", True))}
    for layer in range(bb.n):
        h = x[:, layer].astype("f")
        v = y[:, layer].astype("f")
        p = fixed[layer] if layer in fixed else warm_frame(h, g, lab, fit)
        z = h @ p.T
        cv = v @ p.T
        center = np.mean(z[len(fit) :], 0)
        add("rows", p)
        add("centers", center)
        radial = []
        temps = []
        calib = []
        for sl, ss in SLICES.items():
            ix = g[sl]
            info = [fit[i] for i in ix]
            labels = lab[sl]
            active = z[ix, ss] - center[ss]
            vals = cv[vg[sl], ss] - center[ss]
            deconf = remove_carriers(active, [r["family"] for r in info]) + active.mean(
                0
            )
            means = np.stack(
                [
                    deconf[labels == j].mean(0)
                    if np.any(labels == j)
                    else active.mean(0)
                    for j in range(len(LABELS21[sl]))
                ]
            )
            add(sl + "_anchors", means)
            neutral = np.linalg.norm(cv[len(valid) :, ss] - center[ss], axis=-1)
            rho = np.linalg.norm(vals, axis=-1)
            lo = max(float(np.median(neutral)), 0.001)
            hi = float(np.median(rho))
            slope = np.clip(
                (logit(0.87) - logit(0.075)) / max(hi - lo, 0.03 * lo), 0.02, 1500
            )
            tau = max(0.001, lo - logit(0.075) / slope)
            radial.append([tau, slope])
            r = expit(slope * (rho - tau))
            calib.append([np.median(r), np.median(expit(slope * (neutral - tau)))])
            proto = means
            target = vl[sl]
            groups = np.arange(len(means))
            if sl == "body":
                length = []
                for j, mu in enumerate(means):
                    ii = labels == j
                    along = np.asarray([row["s"] - 0.5 for row in info])[ii]
                    length.append(along @ (deconf[ii] - mu) / (along @ along + 0.05))
                length = np.asarray(length)
                add("length", length)
                for key, surface in anatomy.items():
                    group = np.array([PARTS.index(part) for part in surface.parts])
                    proto = unit(
                        means[group] + (surface.s[:, None] - 0.5) * length[group]
                    )
                    add(key + "_unit", proto)
                groups = group
            sim = unit(vals) @ unit(proto).T

            def cost(t):
                active_scores = t * r[:, None] * sim
                scores = np.column_stack(
                    [np.log(len(proto)) + 6.5 * (0.45 - r), active_scores]
                )
                b = softmax(scores, axis=1)
                target_mass = np.sum(
                    b[:, 1:] * (groups[None, :] == target[:, None]), axis=1
                )
                cond = softmax(active_scores, axis=-1)
                ent = -(cond * np.log(cond.clip(1e-25))).sum(1) / np.log(len(proto))
                return (
                    -np.log(target_mass.clip(1e-12)).mean()
                    + max(ent.mean() - 0.38, 0)
                    + max(b[:, 0].mean() - 0.03, 0)
                )

            grid = (18.0, 22.0, 26.0, 30.0) if sl == "body" else (8.0, 10.0, 12.0, 14.0)
            temp = min(grid, key=cost)
            temps.append(temp)
            if sl in ("world", "agent"):
                coord = geometry_inputs(info, sl)
                add(sl + "_encode", ridge(coord, active))
                add(
                    sl + "_decode",
                    ridge(
                        np.column_stack([active, np.ones(len(active))]), coord[:, :4]
                    ),
                )
            else:
                axis = 8 if sl == "body" else 24
                flag = np.array(
                    [r["own" if sl == "body" else "conflict"] for r in info]
                )
                a, b = [z[ix, axis][flag == k].mean() for k in (0, 1)]
                add(
                    sl + "_binary",
                    [(a + b) / 2, np.clip(4 / (b - a + 1e-8), -100, 100)],
                )
                if sl == "epi":
                    conflict = expit(
                        (cv[vg[sl], axis] - (a + b) / 2)
                        * np.clip(4 / (b - a + 1e-8), -100, 100)
                    )
                    bval = softmax(
                        np.column_stack(
                            [np.log(3) + 6.5 * (0.45 - r), temp * r[:, None] * sim]
                        ),
                        axis=1,
                    )
                    score = np.maximum(conflict, bval[:, 3])
                    truth = np.asarray([valid[i]["regime"] in (2, 3) for i in vg[sl]])
                    add(
                        "guard_threshold",
                        max(
                            np.linspace(0.15, 0.85, 15),
                            key=lambda t: ((score >= t) == truth).mean(),
                        ),
                    )
        add("radial", radial)
        add("temperature", temps)
        add("calibration_medians", calib)
    out = {k: np.asarray(v, dtype="f") for k, v in d.items()}
    for key, surf in anatomy.items():
        out[key + "_regions"] = np.array(
            [PARTS.index(p) for p in surf.parts], dtype="i"
        )
    out["xy"] = QUADRANTS
    out["fit_forward_seconds"] = np.array(fit_time)
    return out


def body_directions(cal, layer, key, common_fraction):
    regions = cal[key + "_regions"]
    positions = mesh(key == "wing").s[:, None] - 0.5
    anchors = cal["body_anchors"][layer]
    # Carrier-adjusted anatomical centroids still contain the shared sensation
    # direction. Calibrate its contribution to the angular atlas separately from radius.
    return unit(
        anchors[regions]
        + positions * cal["length"][layer, regions]
        - common_fraction * anchors.mean(0)
    )


def apply_body_policy(cal, settings):
    for layer, (tau, slope, temp, active, neutral, common_fraction) in settings.items():
        k = int(layer)
        cal["radial"][k, 0] = tau, slope
        cal["temperature"][k, 0] = temp
        cal["calibration_medians"][k, 0] = active, neutral
        for key in ("human", "wing"):
            cal[key + "_unit"][k] = body_directions(cal, k, key, common_fraction)


def apply_epistemic_policy(cal, settings):
    if settings:
        cal["epi_unit"] = unit(cal["epi_anchors"])
        for layer, record in settings.items():
            cal["epi_unit"][int(layer)] = record["mu"]
            cal["epi_binary"][int(layer)] = record["binary"]
