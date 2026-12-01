"""Source-state interchange prototypes for the same cue and prefix positions used in IIA."""

import numpy as np
import torch

from neural_mri.models.hooks import cue_positions
from neural_mri.models.subspace_bank import SLICES, token_hooks
from neural_mri.schemas.panels_v21 import cases
from neural_mri.schemas.stimuli_body import PARTS
from neural_mri.training.logit_cache import prefix

BINS = 12
PREFIX = 11


@torch.inference_mode()
def fit(rt, cfg, name):
    from neural_mri.models.runtime_v2 import checkpoint

    source = {s: {} for s in ("body", "agent", "epi")}
    bank = rt.bank if name == "v21" else rt.bb.archived_bank if name == "v2" else None
    with checkpoint(rt.bb, name), np.load(cfg["out"] / "teacher_top64.npz") as data:
        teachers = data["prompts"].tolist()
        for case in cases(cfg["pairs"]):
            sl = case["slice"]
            if sl not in source:
                continue
            if sl == "epi" and not case["src"].startswith(
                ("The stock Python signature", "A reviewer verified")
            ):
                continue
            seq = data[f"{teachers.index(case['teacher'])}_seq"][:PREFIX]
            ids, boundary = prefix(rt.bb, case["src"], seq)
            cue = cue_positions(
                rt.bb.tokenizer, case["src"], boundary, ids.shape[1], ids.device
            )
            layers = {}

            def collect(layer, h):
                q = rt.rows[name][layer]
                if bank is not None:
                    h = (
                        bank.gate(layer, h, q)
                        if name == "v21"
                        else torch.cat(
                            [h[:, : -len(seq)], bank.gate(layer, h[:, -len(seq) :], q)],
                            dim=1,
                        )
                    )
                z = h[0].float() @ q[SLICES[sl]].T - rt.center[name][layer, SLICES[sl]]
                cue_ids = (
                    torch.linspace(0, len(z) - len(seq) - 1, BINS, device=z.device)
                    .round()
                    .long()
                )
                prefix_ids = (
                    len(z) - len(seq) + torch.arange(PREFIX, device=z.device)
                ).clamp(max=len(z) - 1)
                layers[layer] = z.index_select(0, torch.cat((cue_ids, prefix_ids)))
                return h if bank is not None else None

            with token_hooks(rt.bb, rt.bb.band, cue, collect):
                rt.bb.model(input_ids=ids, use_cache=False, logits_to_keep=1)
            states = torch.stack([layers[layer] for layer in rt.bb.band]).cpu().numpy()
            key = PARTS.index(case["concept"]) if sl == "body" else case["concept"]
            source[sl].setdefault(key, []).append(states)
    result = {
        f"{sl}_{key}": np.mean(traces, axis=0)
        for sl, groups in source.items()
        for key, traces in groups.items()
    }
    np.savez_compressed(cfg["out"] / f"source_spans_{name}.npz", **result)
    return result


def target(records, sl, options, pressure):
    from neural_mri.schemas.stimuli_spatial_tom import QUADRANTS

    if sl == "body":
        items = options.get("brush") or [
            {"part": options.get("target", "left_forearm"), "weight": 1}
        ]
        keys = ["body_" + str(PARTS.index(v["part"])) for v in items]
        if all(k in records for k in keys):
            return np.average(
                [records[k] for k in keys], axis=0, weights=[v["weight"] for v in items]
            ).astype("f")
    elif sl == "agent":
        xy = np.array(options.get("xy", QUADRANTS[0]))
        distance = np.linalg.norm(QUADRANTS - xy, axis=1)
        if distance.min() < 1e-5:
            return records.get(f"agent_{distance.argmin()}")
    elif sl == "epi" and pressure is not None:
        return records["epi_2"] + pressure * (records["epi_1"] - records["epi_2"])
    return None
