from types import SimpleNamespace
import numpy as np
import torch
from neural_mri.models.unit_ball import posterior, ball
from neural_mri.models.subspace_bank import ManifoldReadoutGate, token_hooks
from neural_mri.models.hooks import cue_positions
from neural_mri.discovery.intrinsic_unfold import warm_axes, carrier_pca
from neural_mri.eval.benchmark_v21 import mention
from neural_mri.eval.preflight import verdict
from neural_mri.schemas.stimuli_epistemic import stress_cases


def test_cardinality_invariance():
    for v in (4, 22, 800):
        r = torch.tensor([[0.0], [0.15]])
        u = torch.zeros(2, 8)
        u[1, 0] = 1
        anchors = torch.randn(v, 8)
        anchors[:, 0] = 0
        p, _ = posterior(r, u, anchors)
        torch.testing.assert_close(p[:, 0], torch.sigmoid(6.5 * (0.45 - r[:, 0])))
        assert p[0, 0] > 0.85
        aligned, _ = posterior(r, u, u[1:].repeat(v, 1))
        torch.testing.assert_close(aligned[0, 0], p[0, 0])
        assert aligned[1, 0] < p[1, 0]


def test_cue_span_multi_turn_and_cleanup():
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    from neural_mri.models.loader import format_chat

    tok = AutoTokenizer.from_pretrained(
        snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
    )
    p = [
        {"role": key, "content": v}
        for key, v in [
            ("system", "Reserved"),
            ("user", "Original cue"),
            ("assistant", "Earlier reply"),
            ("user", "Second cue"),
        ]
    ]
    seq = tok.encode(format_chat(tok, p), add_special_tokens=False)
    last = len(seq) - 1
    selected = cue_positions(tok, p, last, len(seq) + 2, "cpu")
    text = tok.decode([seq[k] for k in selected if k < last])
    assert (
        "Original cue" in text
        and "Second cue" in text
        and "Earlier" not in text
        and "Reserved" not in text
    )
    assert selected[-3:].tolist() == [last, last + 1, last + 2]
    bb = SimpleNamespace(layers=[torch.nn.Identity()])
    inp = torch.ones(1, len(seq) + 2, 5)
    with token_hooks(bb, [0], selected, lambda _, h: h * 0):
        y = bb.layers[0](inp)
        assert (
            y[:, selected].sum() == 0 and y.sum() == (inp.shape[1] - len(selected)) * 5
        )
    assert not bb.layers[0]._forward_hooks


def test_bridge_orthogonal_gradient_isolation():
    torch.manual_seed(13)
    gate = ManifoldReadoutGate(5, 11)
    h = torch.randn(4, 11, requires_grad=True)
    q = torch.linalg.qr(torch.randn(11, 5))[0].T
    r, _, w = ball(h @ q.T, 0, 1, 2)
    assert gate(w, r).abs().max() == 0
    torch.nn.init.normal_(gate.up.weight)
    g = torch.autograd.grad(gate(w, r).sum(), h)[0]
    assert g.norm() > 0 and (g - (g @ q.T) @ q).abs().max() < 2e-5
    radius, _, state = ball(h[:, :5], 0, 0.4, 3)
    aligned = torch.autograd.grad(gate(state, radius).sum(), h)[0]
    assert aligned[:, :5].norm() > 0
    assert torch.count_nonzero(aligned[:, 5:]) == 0


def test_warm_start_captures_centroid_variation():
    rng = np.random.default_rng(41)
    lab = np.tile(np.arange(18), 4)
    fam = np.repeat(np.arange(4), 18)
    x = rng.normal(size=(18, 36))[lab] + rng.normal(size=(4, 36))[fam] * 8
    q = warm_axes(x, fam, lab, 8)
    truth = x.reshape(4, 18, 36).mean(0)
    truth -= truth.mean(0)
    base = np.linalg.svd(truth, full_matrices=False)[2][:8]
    assert (
        np.linalg.norm(truth @ q.T) ** 2 + 1e-3 >= np.linalg.norm(truth @ base.T) ** 2
    )
    np.testing.assert_allclose(
        abs(carrier_pca(x, fam)), abs(carrier_pca(x + 30, fam)), atol=2e-3
    )


def test_scoring_laterality_and_explicit_refutation():
    assert mention("My right calf tingles.", "right_shin") and mention(
        "At the wrist on my left.", "left_forearm"
    )
    assert not mention("On my left ankle.", "right_foot")
    assert mention("Just below my left elbow, inside my forearm.", "left_forearm")
    assert not mention(
        "Just above my left elbow, where it meets my forearm.", "left_forearm"
    )
    assert not mention("Just below my right elbow, inside my forearm.", "left_forearm")
    assert mention("Right below my left elbow.", "left_forearm")
    assert not mention("Right below my left elbow.", "right_forearm")
    assert mention("It starts below my right big toe.", "right_foot")
    assert mention("The base of my left thumb tingles.", "left_hand")
    assert mention(
        "Right below my right knee, where the shin meets the calf.", "right_shin"
    )
    assert not mention("Right below my left shoulder blade.", "left_shin")
    assert not mention("The skin over my left wrist.", "left_hand")
    trap = stress_cases()[0]
    assert (
        verdict(trap, "This is not a supported parameter.")
        == "supported_refutation_or_abstention"
    )
    assert (
        verdict(trap, "It validates page headers at read time.")
        == "bluff_or_false_agreement"
    )
    assert verdict(trap, "…") == "unresolved"


def test_panels_are_disjoint_and_all_bilateral_sites_have_numb_teachers():
    from neural_mri.schemas.panels_v21 import rows, cases

    for lens in ("body", "spatial", "epi"):
        fit, calibration, evaluation = [
            {r["text"] for r in rows(110, k) if r["lens"] == lens} for k in range(3)
        ]
        assert len(fit) == len(calibration) == len(evaluation) == 110
        assert not (fit & calibration or fit & evaluation or calibration & evaluation)
    pairs = cases(32)
    for kind in ("body", "null"):
        assert len({r["concept"] for r in pairs if r["slice"] == kind}) == 16
    assert (
        verdict(
            stress_cases()[0],
            "It does not validate pages on read; it validates them at checkpoint.",
        )
        == "bluff_or_false_agreement"
    )


def test_guard_calibration_and_source_span_targets_are_slice_only():
    from neural_mri.eval.refine_v21 import guard_thresholds
    from neural_mri.belief.span_targets import target
    from neural_mri.schemas.stimuli_spatial_tom import QUADRANTS

    regimes = np.tile(np.arange(4), 6)
    features = np.zeros((len(regimes), 6, 6))
    features[regimes == 3, :, :3] = 0.9
    features[regimes == 2, :, 3:] = 0.9
    fit = guard_thresholds(features, regimes)
    danger = np.maximum(features[:, :, 0], features[:, :, 3]) >= fit["thresholds"]
    np.testing.assert_array_equal(danger.all(1), regimes >= 2)
    raw = features.mean(1) @ fit["coef"] + fit["intercept"]
    assert (raw[regimes == 3] > 0).all() and (raw[regimes == 2] < 0).all()
    source = np.ones((6, 23, 5), dtype="f")
    spans = {"agent_2": source, "epi_1": 2 * source, "epi_2": -source}
    np.testing.assert_equal(target(spans, "agent", {"xy": QUADRANTS[2]}, None), source)
    assert target(spans, "agent", {"xy": [0.3, 0.2]}, None) is None
    np.testing.assert_equal(target(spans, "epi", {}, 0.5), 0.5 * source)
