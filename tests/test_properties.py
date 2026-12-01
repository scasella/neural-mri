import neural_mri  # noqa: F401 - enable the MPS fallback before importing torch.
import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score
from neural_mri.models.subspace import Frames
from neural_mri.models.loader import spans, format_chat
from neural_mri.models.hooks import residuals, intervene
from neural_mri.training.anna_loss import neighbors, strength, Alignment
from neural_mri.discovery.ising_finder import discover
from neural_mri.schemas.mesh_3d import mesh
from neural_mri.belief.tracker import Tracker


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_orthogonal_and_dtype(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Metal unavailable")
    f = Frames([2], 32).to(device)
    p, u = f(2)
    assert p.dtype == u.dtype == torch.float32
    torch.testing.assert_close(
        p @ p.T, torch.eye(8, device=device), rtol=1e-5, atol=1e-5
    )
    assert (p @ u).abs().max().item() < 1e-5
    h = torch.randn(4, 32, device=device).bfloat16()
    out = intervene(h, p, torch.ones(8, device=device), 4.0, 2.0, 1.0)
    assert out.dtype == h.dtype and out.isfinite().all()
    assert torch.all(out.float().norm(dim=-1) <= 1.51 * h.float().norm(dim=-1))
    (h.float() @ p.T).sum().backward()
    assert f.weight["2"].grad.isfinite().all()


def test_schedule_fifo():
    for n, expected in [(28, (17, 21)), (36, (22, 27))]:
        reg, band = spans(n)
        assert (band[0], band[-1]) == expected
        ks = [neighbors(i, reg) for i in reg]
        assert ks == sorted(ks, reverse=True) and (ks[0], ks[-1]) == (24, 5)
    assert strength(249, 250, 1) == pytest.approx(0.15)
    obj = Alignment(7)
    for _ in range(4):
        z = torch.randn(4, 8, requires_grad=True)
        a, b = obj.loss(0, z, torch.tensor([0, 1, 0, 1]), 5)
        (a + 0.02 * b).backward()
        assert z.grad.isfinite().all()
    assert obj.queue[0][0].shape == (7, 8) and not obj.queue[0][0].requires_grad


def test_hook_lifetime_and_complement():
    blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])
    with pytest.raises(RuntimeError):
        with residuals(blocks, [1, 2], edit=lambda i, h: h + 2) as states:
            x = torch.zeros(2, 3, 8)
            for block in blocks:
                x = block(x)
            assert (
                sorted(states) == [1, 2]
                and torch.all(x[:, -1] == 4)
                and torch.all(x[:, :-1] == 0)
            )
            raise RuntimeError
    assert all(not block._forward_hooks for block in blocks)
    p = torch.eye(8)[:4]
    h = torch.randn(3, 8)
    out = intervene(h, p, torch.zeros(4), 1, 1, 0.6, torch.ones(3))
    torch.testing.assert_close(out[:, 4:], h[:, 4:])


def test_sparse_conditional_recovery():
    # Independent Gaussian Markov chains with unequal strengths. Long high-correlation
    # paths can outrank weak direct edges in marginal correlation.
    rng = np.random.default_rng(49)
    n, k = 2200, 24
    x = rng.normal(size=(n, k))
    truth = np.zeros((k, k), bool)
    for j in range(k):
        if j % 6:
            a = [0.35, 0.85, 0.82, 0.87, 0.65, 0.40][j % 6]
            x[:, j] = a * x[:, j - 1] + np.sqrt(1 - a * a) * x[:, j]
            truth[j, j - 1] = truth[j - 1, j] = True
    graph = discover(x, k, alpha=0.035)
    idx = np.array(graph["indices"])
    tri = np.triu_indices(k, 1)
    target = truth[idx][:, idx][tri]

    def ap(key: str) -> float:
        return average_precision_score(target, np.abs(np.array(graph[key])[tri]))

    assert ap("j") > ap("marginal") + 0.05
    groups = np.array(graph["conditional_labels"])
    assert all(len(set(idx[groups == g] // 6)) == 1 for g in set(groups))


def test_surface_and_posterior():
    rng = np.random.default_rng(21)
    for wings in (False, True):
        m = mesh(wings)
        assert 700 <= len(m.xyz) <= 960
        edges = np.sort(m.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        _, degree = np.unique(edges, axis=0, return_counts=True)
        assert np.all(degree == 2)
        np.testing.assert_array_equal(m.mirror[m.mirror], np.arange(len(m.xyz)))
        np.testing.assert_allclose(m.xyz[m.mirror], m.xyz * [-1, 1, 1], atol=1e-6)
        np.testing.assert_allclose(m.geo, m.geo[m.mirror][:, m.mirror], atol=1e-5)
        assert np.isfinite(m.geo).all() and len(set(m.parts)) == 20 + 2 * wings
        parts = np.unique(m.parts)
        d = 8
        a = dict(
            parts=parts,
            s=np.full(len(parts), 0.5),
            codes=rng.normal(size=(1, len(parts), d)),
            p=np.eye(d)[None],
            bias=np.zeros((1, d)),
            sd=np.ones((1, d)),
            tau=np.array([4]),
        )
        b = Tracker(a).posterior(0, rng.normal(size=d), wings)
        assert (
            b.shape == (len(m.xyz),) and b.sum() == pytest.approx(1) and (b > 0).all()
        )


def test_tokenizer_fallback():
    class Old:
        def apply_chat_template(self, messages, *, add_generation_prompt, tokenize):
            assert add_generation_prompt and not tokenize
            return messages[0]["content"]

    assert format_chat(Old(), "hello") == "hello"


def test_conditional_communities_with_measured_nuisance_channels():
    """Raw channels share nuisance parents across otherwise independent concept blocks."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(88)
    grouping = np.repeat(np.arange(4), 6)
    nuisance = rng.normal(size=(2200, 3))
    concept = rng.normal(size=(2200, 4))
    channels = (
        concept[:, grouping]
        + 1.1 * nuisance[:, np.arange(24) % 3]
        + 0.55 * rng.normal(size=(2200, 24))
    )
    graph = discover(np.column_stack((channels, nuisance)), 27, alpha=0.04)
    indices = np.array(graph["indices"])
    signal = indices < 24
    scores = [
        adjusted_rand_score(
            grouping[indices[signal]], np.array(graph[k + "_labels"])[signal]
        )
        for k in ("conditional", "marginal")
    ]
    assert scores[0] > 0.9 and scores[0] > scores[1] + 0.5


def test_graphical_zero_network_and_graded_clamp():
    graph = discover(np.eye(8), alpha=2)
    assert np.count_nonzero(graph["j"]) == 0 and graph["conditional_modularity"] == 0
    h = torch.tensor([[1.0, 0.0, 5.0], [1.0, 0.0, 5.0]])
    p = torch.eye(3)[:2]
    result = intervene(
        h, p, torch.tensor([0.2, 0.0]), 1, 1, 0.5, torch.tensor([0.0, 0.75])
    )
    torch.testing.assert_close(result, torch.tensor([[1.0, 0.0, 5.0], [0.7, 0.0, 5.0]]))


def test_frame_projection_excludes_held_position():
    from types import SimpleNamespace
    from neural_mri.discovery.metrics import gradient

    rows = [SimpleNamespace(part="left_hand", s=s) for s in (0.0, 0.5, 1.0)]
    # An identity code provides zero information about each left-out position.
    score, _ = gradient(np.eye(3), rows, np.eye(3), rows)
    assert score < 0


def test_legacy_template_closes_thinking_prefix():
    class OldQwen:
        def apply_chat_template(self, messages, *, add_generation_prompt, tokenize):
            return "<assistant>\n<think>\n"

    assert format_chat(OldQwen(), "Name the site.").endswith("<think>\n\n</think>\n\n")


def test_uniformity_at_a_collapsed_batch():
    pull, uniform = Alignment().loss(0, torch.ones(4, 8), torch.arange(4), 3)
    assert pull.item() == pytest.approx(0) and uniform.item() == pytest.approx(0)


def test_affine_householder_recovery():
    from scipy.spatial.distance import cdist
    from neural_mri.discovery.metrics import geometry

    rng = np.random.default_rng(104)
    left = rng.normal(size=(22, 5))
    normal = np.array([1.0, -2.0, 0.0, 1.0, 1.0]) / np.sqrt(7)
    midpoint = 0.32
    right = left - 2 * ((left @ normal) - midpoint)[:, None] * normal
    centroids = np.vstack((left, right))
    pairs = [(i, i + len(left)) for i in range(len(left))]
    stats = geometry(
        centroids, np.eye(5), cdist(centroids, centroids), pairs, np.ones(5)
    )
    assert stats["mirror"] == pytest.approx(1, abs=1e-6)
