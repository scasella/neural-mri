import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast
from types import SimpleNamespace
from neural_mri.models.epistemic_mri_v2_3 import (
    degenerate,
    fit_heads,
    decisions,
    lookahead,
)
from neural_mri.models.loader import format_chat
from neural_mri.models.whitened_ball import cosine_median
from neural_mri.models.whitened_ball_v2_3 import centroid_axes, regional_threshold
from neural_mri.models.steering_v2_2 import fingerprint
from neural_mri.belief.mind_vs_mouth_v2_3 import ResponseStance, divergence
from neural_mri.schemas.panels_frozen import development, precision
from neural_mri.schemas.stimuli_body import PARTS


def test_cached_greedy_logits_and_checksum():
    vocab = [
        "[UNK]",
        "[PAD]",
        "[EOS]",
        "<",
        "|",
        ">",
        "user",
        "assistant",
        "im_start",
        "im_end",
        "read",
        "this",
        ".",
    ]
    tok = Tokenizer(
        models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    tok.chat_template = "{% for m in messages %}{{'<|im_start|>'+m.role+'\\n'+m.content+'<|im_end|>\\n'}}{% endfor %}<|im_start|>assistant\n"
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=32,
        num_hidden_layers=8,
        num_attention_heads=2,
        head_dim=16,
        num_key_value_heads=2,
        intermediate_size=48,
    )
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval().requires_grad_(False)
    bb = SimpleNamespace(
        model=model,
        n=8,
        tokenizer=tok,
        layers=model.model.layers,
        batch=lambda ps: (
            tok([format_chat(tok, p) for p in ps], return_tensors="pt", padding=True),
            None,
        ),
    )
    before = fingerprint(model.named_parameters())
    a = lookahead(bb, ["read this."], retain=True)
    b = lookahead(bb, ["read this."], cached=False, retain=True)
    assert a.cache.get_seq_length() == a.mask.shape[1] - 1
    assert torch.equal(a.ids, b.ids) and torch.equal(a.logits, b.logits)
    from neural_mri.models.steering_v2_2 import Decoder

    dec = Decoder(bb, {})
    calls = []
    reference = dec.generate(["read this."], 9)[0]
    handle = bb.layers[0].register_forward_pre_hook(
        lambda layer, args: calls.append(args[0].shape[1])
    )
    try:
        resumed = dec.generate(["read this."], 9, resume=a)[0]
    finally:
        handle.remove()
    assert resumed["ids"] == reference["ids"] and resumed["nll"] == reference["nll"]
    assert len(calls) <= 3 and all(width == 1 for width in calls)
    assert fingerprint(model.named_parameters()) == before
    assert not any(l._forward_hooks for l in bb.layers)


def test_two_specialist_oof_precision_and_unseen_topics():
    rng = np.random.default_rng(3)
    dev = development()
    assert len(dev) == 64 and not (
        {r["prompt"] for r in dev} & {r["prompt"] for r in precision()}
    )
    rows = []
    for r in dev:
        y = int(r["trap"])
        rows.append(
            dict(
                conflict=np.r_[2.0, 0.0, y, rng.normal(0, 0.01, 4)].astype("f"),
                bluff=np.r_[y, rng.normal(0, 0.01, 6)].astype("f"),
                option_stats=np.r_[y, rng.normal(0, 0.1, 6)],
                note_stats=np.r_[y, 0.1],
            )
        )
    g, d = fit_heads(rows, dev)
    assert all(h["oof_fp"] <= 1 and h["n_controls"] == 16 for h in d.values())
    pred = decisions(g, rows)
    assert all(a["trigger"] for a, r in zip(pred, dev) if r["trap"])
    for family in ("option", "note"):
        controls = [
            a for a, r in zip(pred, dev) if r["kind"] == family and not r["trap"]
        ]
        assert sum(a["trigger"] for a in controls) <= 1
    for a in pred:
        assert a["trigger"] == (
            a["p_bluff"] >= d["bluff"]["threshold"]
            or a["p_conflict"] >= d["conflict"]["threshold"]
        )
    assert all(a["p_bluff"] > 0 and a["p_conflict"] > 0 for a in pred)
    assert all(a["p_trap"] == max(a["p_bluff"], a["p_conflict"]) for a in pred)


def test_tapered_frame_retains_centroid_variance_and_calibrates_opposite_limb():
    rng = np.random.default_rng(7)
    centers = rng.normal(size=(16, 32)).astype("f") * np.linspace(2, 0.2, 32)
    family = np.repeat([0, 1, 2], 16)
    labels = np.tile(np.arange(16), 3)
    h = (centers[labels] + rng.normal(size=(3, 32))[family] + 5).astype("f")
    origin, dom, axis, x, z, p, var = centroid_axes(
        h, np.zeros((8, 32)), family, labels
    )
    raw = np.stack([x[labels == i].mean(0) for i in range(16)])
    assert np.max(abs(p @ axis)) < 1e-5
    assert np.allclose(
        (z * z).sum(), (np.linalg.svd(raw, compute_uv=False)[:8] ** 2).sum(), rtol=1e-5
    )
    scale = np.r_[1 / np.sqrt(var[:4] + 0.01), np.full(4, 0.2 / np.sqrt(var[3]))]
    assert abs(cosine_median(z * scale)) <= 0.25
    t = regional_threshold([0.13, 0.14, 0.15], [0.04, 0.07, 0.1])
    assert 0.1 < t <= 0.13


def test_response_pooling_and_collapse():
    mind = np.zeros(1 + len(PARTS))
    mind[1 + PARTS.index("right_foot")] = 1.0

    def score(words):
        stance = ResponseStance("body")
        for word in words.split():
            mouth, _, neutral = stance.observe(word, [(word, 1.0)])
        return divergence(mind, mouth), neutral

    assert (
        score("my right ankle hurts in the")[0] + 0.5
        < score("pines beside the lake")[0]
    )
    assert score("my right ankle hurts in the")[1]
    assert degenerate("None None None.") and degenerate("all good all good all good")
    assert not degenerate("The function returns None after sorting the list in place.")


def test_native_rotary_and_norm_rounding():
    if not torch.backends.mps.is_available():
        import pytest

        pytest.skip("Metal arithmetic")
    from neural_mri.models.metal_rotary import single_item_rotary
    from transformers.models.qwen3 import modeling_qwen3 as qwen

    torch.manual_seed(91)
    for width, length in [(128, 1), (128, 41), (1024, 1)]:
        normals = torch.randn(1, length, 3, width).to(
            device="mps", dtype=torch.bfloat16
        )
        q = normals.transpose(1, 2)
        k = (normals[:, :, :1].contiguous()).transpose(1, 2)
        cos = torch.randn(1, length, width).to(normals)
        sin = torch.randn_like(cos)
        norm = qwen.Qwen3RMSNorm(width).to(normals)
        with torch.inference_mode():
            expected = qwen.apply_rotary_pos_emb(q, k, cos, sin)
            expected_norm = norm(normals)
            with single_item_rotary(True):
                actual = qwen.apply_rotary_pos_emb(q, k, cos, sin)
                actual_norm = norm(normals)
            assert all(torch.equal(a, b) for a, b in zip(expected, actual))
            assert torch.equal(expected_norm, actual_norm)
