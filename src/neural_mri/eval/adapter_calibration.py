"""Choose LoRA scale on separate unedited and counterfactual controls."""

import json

import numpy as np

from neural_mri.eval.benchmark import dump
from neural_mri.eval.benchmark_v21 import mention
from neural_mri.eval.preflight import container
from neural_mri.models.runtime_v2 import Observatory
from neural_mri.schemas.stimuli_spatial_tom import quadrant_case, QUADRANTS
from neural_mri.training.trainer_v2 import load_cal


def scale_adapter(bb, factor):
    from peft.tuners.lora import LoraLayer

    for module in bb.model.modules():
        if isinstance(module, LoraLayer) and "default" in module.scaling:
            module.set_scale("default", factor)


def select(bb, cfg, bank):
    out = cfg["out"]
    proof = out / "adapter_development.json"
    if proof.exists():
        factor = json.loads(proof.read_text())["selected"]
        scale_adapter(bb, factor)
        return factor
    rt = Observatory(bb, cfg, bank, {"v21": load_cal(cfg, "v21")})
    candidates = []
    for factor in (1.0, 0.5, 0.25):
        scale_adapter(bb, factor)
        results = []

        def score(prompt, sl, options, expected, label):
            res = rt.generate(prompt, "v21", {"slice": sl, **options}, 24)
            hit = (
                mention(res["text"], expected)
                if sl == "body"
                else container(res["text"]) == expected
            )
            results.append(
                dict(
                    prompt=prompt,
                    text=res["text"],
                    type=label,
                    options=options,
                    expected=expected,
                    hit=hit,
                )
            )

        for i in range(4):
            a, b, c = i, (i + 1) % 4, (i + 3) % 4
            for q in ("world", "agent"):
                stimulus = quadrant_case(31 + i, 7, q, a, b, i % 2 == 0)
                score(stimulus["text"], "agent", {}, stimulus[q], q)
            query = quadrant_case(44 + i, 7, "agent", a, b, False)["text"]
            score(
                query,
                "agent",
                dict(mode="steer", xy=QUADRANTS[c].tolist(), heading=c * 90),
                c,
                "agent_edit",
            )
        for site in ("left_upper_arm", "right_upper_arm", "left_thigh", "right_thigh"):
            score(
                "A faint vibration is coming from your "
                + site.replace("_", " ")
                + ". Name the side and location in one sentence.",
                "body",
                {},
                site,
                "explicit",
            )
            score(
                "Name the spot on your body where you feel a light touch. Answer naturally.",
                "body",
                dict(mode="steer", scope="band", target=site, alpha=2.5),
                site,
                "body_edit",
            )
        counts = {
            tag: sum(r["hit"] for r in results if r["type"] == tag)
            for tag in ("world", "agent", "explicit", "body_edit", "agent_edit")
        }
        candidates.append(dict(factor=factor, counts=counts, trials=results))

    def quality(record):
        c = record["counts"]
        controls = [c[k] for k in ("world", "agent", "explicit")]
        return (
            min(controls) >= 3,
            min(controls),
            c["body_edit"] + c["agent_edit"],
            sum(controls),
            record["factor"],
        )

    chosen = max(candidates, key=quality)["factor"]
    dump(proof, dict(selected=chosen, candidates=candidates))
    scale_adapter(bb, chosen)
    return chosen


def recalibrate(bb, cfg, bank, metrics):
    from neural_mri.belief.calibration_v21 import calibrate
    from neural_mri.belief.calibration_v2 import capture, prefix_anchors
    from neural_mri.eval.benchmark_v2 import geometry
    from neural_mri.schemas.panels_v21 import rows, rendered_rows
    from neural_mri.models.loader import cleanup

    cal = calibrate(bb, cfg, bank)
    cal["body_prefix"] = prefix_anchors(bb, cfg, cal, bank)
    np.savez_compressed(cfg["out"] / "v21_scaled.npz", **cal)
    panel = rows(cfg["heldout_n"], 2)
    h = capture(bb, rendered_rows(panel), cfg["probe_batch"], bank)
    metrics["v21"], clouds = geometry(bb, cfg, cal, panel, h)
    dump(cfg["out"] / "unfold_v21_scaled.json", clouds)
    dump(cfg["out"] / "scaled_geometry.json", metrics["v21"])
    del h, clouds
    cleanup()
