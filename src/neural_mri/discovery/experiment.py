"""Model-backed discovery on disjoint mixtures of four prompt families."""

from neural_mri.models.loader import Backbone
import json
import numpy as np
from neural_mri.belief.tracker import capture, calibrate
from neural_mri.discovery.ising_finder import discover, domain_recovery
from neural_mri.schemas.stimuli_body import PARTS, cue, GENERAL
from neural_mri.schemas.stimuli_affect import AFFECT, EPISTEMIC


def mixture(n: int) -> tuple[list[str], np.ndarray]:
    affect = [s for story in AFFECT for s, _ in story]
    texts, labels = [], []
    for i in range((n + 3) // 4):
        contexts = (
            "At dawn",
            "After lunch",
            "At closing time",
            "A little later",
            "On Monday",
            "By evening",
            "Before the meeting",
            "Near the end",
            "The next morning",
        )
        prefix = contexts[(i // 7) % len(contexts)] + ", the record continues. "
        batch = [
            cue(PARTS[i % len(PARTS)], (i % 5) / 4, i % 6, i % 2).text,
            prefix + affect[i % len(affect)],
            prefix + EPISTEMIC[i % len(EPISTEMIC)][0],
            prefix + GENERAL[i % len(GENERAL)],
        ]
        texts.extend(batch)
        labels.extend(range(4))
    return texts[:n], np.array(labels[:n])


def graph_for(bb: Backbone, cfg: dict) -> dict:
    """Fit a conditional graph, then evaluate it using disjoint prompt rows."""
    texts, domains = mixture(cfg["discovery_samples"])
    h = capture(bb, texts, cfg["probe_batch"], bb.band)
    # Center each layer independently before averaging over depth.
    test = (np.arange(len(texts)) // 4) % 4 == 3
    x = (h - h[~test].mean(0)).mean(1)
    graph = discover(x[~test])
    graph["domain_recovery"] = domain_recovery(graph, x[test], domains[test])
    graph["fit_prompts"] = int((~test).sum())
    graph["test_prompts"] = int(test.sum())
    return graph


def run(bb: Backbone, cfg: dict) -> None:
    graph = graph_for(bb, cfg)
    (cfg["out"] / "graph_raw.json").write_text(json.dumps(graph, allow_nan=False))
    tracker, _, _ = calibrate(bb, cfg)
    np.savez(cfg["out"] / "raw.npz", **tracker.a)
    print("Raw discovery and calibration complete", flush=True)
