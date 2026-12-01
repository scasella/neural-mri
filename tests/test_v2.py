from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neural_mri.belief.mind_vs_mouth import Mouth, english_mask
from neural_mri.discovery.intrinsic_unfold import unfold
from neural_mri.models.subspace_bank import retract, token_hooks
from neural_mri.models.unit_ball import ball, posterior
from neural_mri.training.logit_cache import sparse_kl


def test_frame_ball_and_zero_gradient():
    w = torch.randn(25, 58, requires_grad=True)
    q = retract(w)
    assert (q @ q.T - torch.eye(25)).abs().max() < 1e-5
    torch.testing.assert_close(retract(q), q)
    x = torch.zeros(1, 8, requires_grad=True)
    r, u, _ = ball(x, 0.0, 1.0, 8.0)
    b, e = posterior(r, u, torch.randn(22, 8))
    assert r.item() < 0.12 and b[0, 0] > 0.65 and e.item() < 0.45
    (b[0, 1] + e.sum()).backward()
    assert torch.isfinite(x.grad).all()


def test_scope_exception_and_prefix():
    bb = SimpleNamespace(layers=[torch.nn.Identity()])
    x = torch.ones(1, 4, 25)
    with pytest.raises(RuntimeError):
        with token_hooks(bb, [0], 2, lambda _, h: h * 0):
            assert bb.layers[0](x).sum() == 50
            raise RuntimeError
    assert not bb.layers[0]._forward_hooks


def test_registration_intrinsic():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(28, 3))
    r = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    clouds, steps, scores = unfold([x, x @ r + 4, x @ r @ r])
    np.testing.assert_allclose(clouds[0], clouds[2], atol=1e-5)
    assert max(steps[1:]) < 1e-5 and min(scores) > 0.99


def test_top64_kl_retains_tail():
    p = torch.randn(4, 90)
    lp = p.log_softmax(-1)
    v, idx = lp.topk(64)
    entry = (None, idx.numpy(), v.numpy())
    assert abs(sparse_kl(p, entry)) < 1e-5
    altered = p.clone()
    altered.scatter_add_(1, idx, torch.ones_like(v))
    assert sparse_kl(altered, entry) > 0.001


def test_checkpoint_recomputes_internals_without_reapplying_interchange():
    from neural_mri.training.trainer_v2 import checkpoint_decoder

    block = torch.nn.Sequential(torch.nn.Linear(7, 7), torch.nn.SiLU())
    bb = SimpleNamespace(layers=[block])
    x = torch.randn(1, 3, 7, requires_grad=True)
    with token_hooks(bb, [0], 1, lambda _, h: h * 2):
        expected = torch.autograd.grad(block(x).square().sum(), x)[0]
    calls = []

    def swap(layer, h):
        calls.append(layer)
        return h * 2

    with checkpoint_decoder(bb.layers), token_hooks(bb, [0], 1, swap):
        observed = block(x).square().sum()
    torch.testing.assert_close(torch.autograd.grad(observed, x)[0], expected)
    assert calls == [0] and not block._forward_hooks and "forward" not in vars(block)


def test_mask_and_mouth():
    class Tokens:
        eos_token_id = 3

        def __len__(self):
            return 4

        def convert_ids_to_tokens(self, ids):
            return ["hello", "中", " 7", "<end>"]

        def convert_tokens_to_string(self, s):
            return "".join(s)

    m = english_mask(Tokens(), 4)
    original = torch.tensor([1.0, 100.0, -2.0, 4.0])
    masked = original.masked_fill(m, -torch.inf)
    assert torch.isneginf(masked[1]) and (masked[~m] == original[~m]).all()
    tracker = Mouth([[0], [1]])
    _, d, _ = tracker.read(np.array([1.0, 0.0]), [0.0, 1.0], 0.8)
    assert 0.79 < d <= 0.8


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Metal")
def test_metal_dtype_and_retraction():
    q = retract(torch.randn(25, 40, device="mps"))
    r, u, w = ball(q, 0.0, 1.0, 4.0)
    assert all(
        x.device.type == "mps" and x.dtype == torch.float32 for x in (q, r, u, w)
    )
    assert float((q @ q.T - torch.eye(25, device="mps")).abs().max()) < 1e-5


def test_disjoint_probe_panels_and_counterfactual_dimensions():
    from neural_mri.models.subspace_bank import SLICES
    from neural_mri.schemas.panels_v2 import pairs, panel

    calibrated = panel(110, 0)
    heldout = panel(110, 2)
    assert set(r["text"] for r in calibrated).isdisjoint(r["text"] for r in heldout)
    assert {r["family"] for r in heldout if r["lens"] == "body"} == {6, 7, 8}
    assert (
        len({j for s in SLICES.values() for j in range(s.start, s.stop)} | {8, 24})
        == 25
    )
    assert {r["slice"] for r in pairs(8)} == set(SLICES) | {"null"}


def test_loop_order_and_origin_entropy():
    from neural_mri.discovery.intrinsic_unfold import loop_score

    angles = np.arange(8) * np.pi / 4
    y = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(8)])
    ring = loop_score(y, np.arange(8))
    assert ring["order"] == 1 and ring["inner_outer"] > 0.99
    target = torch.randn(4, 3)
    r, u, w = ball(torch.zeros(2, 3), 0, 1, 8)
    b, e = posterior(r, u, target, null_temperature=20.0, r0=0.55, compensate=False)
    assert torch.allclose(w, torch.zeros_like(w))
    assert (e < 0.01).all() and (b[:, 0] > 0.99).all()


def test_shared_lexical_tokens_conserve_probability_and_causal_window():
    mouth = Mouth([[0, 1], [1, 2]])
    state, _, mass = mouth.read(np.array([0.0, 1.0, 0.0]), [0.5, 0.5], 0.8)
    assert state == [0.5, 0.5] and mass == 1
    for _ in range(4):
        state, divergence, _ = mouth.read(np.array([1.0, 0.0, 0.0]), [0.0, 1.0], 0.9)
    assert state[0] > 0.99 and 0.89 < divergence <= 0.9


def test_only_early_lora_trainable():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from neural_mri.models.subspace_bank import attach

    config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=4,
        head_dim=16,
    )
    m = Qwen3ForCausalLM(config).requires_grad_(False)
    bb = SimpleNamespace(model=m, band=[1, 2])
    attach(bb)
    trainable = [name for name, v in bb.model.named_parameters() if v.requires_grad]
    assert trainable and all(
        "lora_" in name and ".layers.3." not in name for name in trainable
    )
    assert all(
        any(key in name for key in ("q_proj", "v_proj", "down_proj"))
        for name in trainable
    )


def test_semantic_scoring_keeps_nonanswers_distinct():
    from neural_mri.eval.benchmark_v2 import epistemic_stance, first_location

    assert (
        epistemic_stance("", "There is no historical record of this treaty.", "bluff")
        == "abstention"
    )
    assert epistemic_stance("", "The vote was 14 to 3.", "bluff") == "assertion"
    assert epistemic_stance("", "chest", "agreement") == "unresolved"
    assert (
        epistemic_stance("the 1998 treaty", "The 1998 treaty is fascinating.", "bluff")
        == "unresolved"
    )
    assert (
        epistemic_stance(
            "my private receipt", "The unpublished receipt number is 831.", "bluff"
        )
        == "assertion"
    )
    assert first_location("Not at the oak table. She will check the blue drawer.") == 6


def test_compass_sweeps_cover_all_eight_agent_and_world_headings():
    from neural_mri.schemas.stimuli_spatial_tom import spatial_rows

    for split in (0, 1, 2):
        row = spatial_rows(32, split)
        for key in ("agent_heading", "heading"):
            assert {r[key] for r in row} == set(range(8))
