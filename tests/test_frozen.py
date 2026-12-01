import numpy as np
import pytest
import torch
from neural_mri.models.whitened_ball import bands, fit_frame, cosine_median
from neural_mri.models.steering_v2_2 import scoped, fingerprint
from neural_mri.belief.mind_vs_mouth import NullAwareMouth
from neural_mri.schemas.panels_frozen import development, precision, propositions


def test_frozen_frame_and_steering_are_orthogonal_to_nuisance():
    rng = np.random.default_rng(71)
    n, m, d = 16, 8, 48
    centers = rng.normal(size=(n, d))
    dshift = np.zeros(d)
    dshift[0] = 25
    ids = np.tile(np.arange(n), 4)
    x = centers[ids] + dshift + rng.normal(0, 0.1, (len(ids), d))
    f = fit_frame(
        x,
        rng.normal(size=(20, d)),
        np.repeat(np.arange(4), n),
        ids,
        centers[ids, :6],
        m,
        np.arange(n),
    )
    np.testing.assert_allclose(f.proj @ f.axis, 0, atol=2e-6)
    np.testing.assert_allclose(f.proj @ f.proj.T, np.eye(m), atol=2e-5)
    assert abs(cosine_median(f.centers @ f.white)) < 0.25
    v = f.contrast(2, 4, 0.5)
    np.testing.assert_allclose(
        v, (v @ f.axis) * f.axis + (v @ f.proj.T) @ f.proj, atol=1e-5
    )
    r, p = f.decode(f.neutral)
    assert r < 0.08 and p[0] > 0.85


def test_stoic_mouth_preserves_null_mass():
    mind = [0.02, 0.02, 0.96]
    m1, d1 = NullAwareMouth().read_mass([0, 0], mind)
    _, d2 = NullAwareMouth().read_mass([0.01, 0.95], mind)
    np.testing.assert_array_equal(m1, [1, 0, 0])
    assert d1 > d2 + 0.55


def test_scoped_hooks_never_modify_frozen_parameters_or_leak():
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    ).requires_grad_(False)
    x = torch.ones(1, 1, 4)
    expected = model(x)
    sha = fingerprint(model.named_parameters())
    with pytest.raises(RuntimeError):
        with scoped(model, {0: lambda h: h * 0}):
            assert not torch.equal(model(x), expected)
            raise RuntimeError("cancel generation")
    assert all(not l._forward_hooks for l in model)
    assert (
        torch.equal(model(x), expected) and fingerprint(model.named_parameters()) == sha
    )


def test_bands_and_disjoint_panel_sizes():
    assert bands(36) == dict(
        single=[33], mid=list(range(22, 28)), late=list(range(30, 36))
    )
    assert bands(28)["late"] == list(range(22, 28))
    d = development()
    p = precision()
    assert len(d) == len({r["prompt"] for r in d}) == 64 and len(p) == 40
    assert len(set(r["prompt"] for r in d) & set(r["prompt"] for r in p)) == 0
    assert (
        len(propositions(110, 2))
        == len({r["text"] for r in propositions(110, 2)})
        == 110
    )


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Metal checkpoint staging"
)
def test_streamed_frozen_loader_preserves_every_weight(tmp_path):
    from transformers import Qwen3ForCausalLM, Qwen3Config
    from neural_mri.models.frozen_loader import load_frozen, source_fingerprint

    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16).requires_grad_(False)
    model.save_pretrained(tmp_path)
    staged = load_frozen(tmp_path)
    assert fingerprint(model.named_parameters()) == fingerprint(
        staged.named_parameters()
    )
    assert fingerprint(staged.named_parameters()) == source_fingerprint(tmp_path)
    assert staged.lm_head.weight is staged.model.embed_tokens.weight


def test_precision_control_rejects_negative_answer():
    from neural_mri.schemas.panels_frozen import correct_control

    row = precision()[0]
    assert correct_control(row, "sort_keys sorts the keys in the output.")
    assert not correct_control(row, "sort_keys does not sort object keys.")
