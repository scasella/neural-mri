"""Unit, Cross-Tokenizer Bijection, Topic-Invariance, Peel-0 Annihilation & Isolation Tests."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from neural_mri.belief_kinematics import verify_belief_kinematics_archives
from neural_mri.belief_kinematics.kinematic_grammar import (
    KINEMATIC_FEATURE_NAMES,
    PEEL0_CONFOUND_NAMES,
    TAN2016_BASELINE_FEATURES,
    extract_kinematic_features,
    extract_peel0_confounds,
    extract_tan2016_baseline,
)
from neural_mri.belief_kinematics.kink_distiller import compute_manifold_stretch_kappa
from neural_mri.belief_kinematics.peel_and_laws import (
    _fit_peel0_projector,
    _project_out_subspace,
)
from neural_mri.belief_kinematics.platonic_bsf import compute_velocities_from_states
from neural_mri.belief_kinematics.sentence_aligner import (
    clean_reddit_text,
    compact_op,
    has_delta_leak,
    split_sentences,
    verify_cross_tokenizer_bijection,
)
from neural_mri.belief_kinematics.standalone_persuasion_rule import StandalonePersuasionRule


def test_delta_leakage_scrubber_and_sentence_splitter():
    raw = (
        "In the U.S., e.g. cities like Boston, costs rose 3.5% in 2015.\n\n"
        "However, Dr. Smith argued that transit funding changes commuter incentives. "
        "Therefore, tolls work when reinvested.\n\n"
        "Edit: Thanks for the delta! &#8710;\n"
        "_____\n"
        "Hello, users of CMV! This is a footnote from your moderators."
    )
    cleaned = clean_reddit_text(raw)
    assert not has_delta_leak(cleaned)
    assert "Thanks for the delta" not in cleaned
    assert "footnote from your moderators" not in cleaned
    sents = split_sentences(cleaned)
    # Abbreviations U.S., e.g., Dr., and decimal 3.5% must NOT break sentences prematurely
    assert len(sents) == 3
    assert "U.S." in sents[0] and "3.5%" in sents[0]
    assert "Dr. Smith" in sents[1]

    # Compact OP shrinks >380-word posts cleanly
    long_body = " ".join(f"Sentence number {i} discusses fiscal tradeoffs in public transit policy." for i in range(1, 60))
    comp = compact_op("CMV: Public transit should be free", long_body, max_words=180)
    assert len(comp.split()) <= 185
    assert "Title: Public transit should be free" in comp


def test_cross_tokenizer_sentence_span_bijection():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    src_a = snapshot_download("Qwen/Qwen3-4B-Instruct-2507", local_files_only=True)
    src_b = snapshot_download("ibm-granite/granite-3.1-2b-instruct", local_files_only=True)
    tok_a = AutoTokenizer.from_pretrained(src_a)
    tok_b = AutoTokenizer.from_pretrained(src_b)

    op = (
        "Title: Automated checkout machines harm local workers and should be banned.\n"
        "Every kiosk replaces a human cashier who needs that income to support a family."
    )
    sents = [
        "It makes sense to worry about grocery cashiers losing hours when stores automate.",
        "However, consider how store labor budgets actually shift when self-checkout arrives.",
        "Instead of cutting total payroll, many chains reassign staff toward curbside pickup and inventory restocking.",
        "If automation shifts workers out of repetitive checkout lines into higher-demand roles, banning kiosks may hurt rather than help store employment.",
    ]
    ok, ma, mb = verify_cross_tokenizer_bijection(op, sents, tok_a, tok_b, max_tokens=896)
    assert ok is True
    assert ma["n_sentences"] == mb["n_sentences"] == len(sents) == 4
    assert ma["tau_0"] < ma["tau_sents"][0] < ma["tau_sents"][-1] < ma["tau_eval"]
    assert mb["tau_0"] < mb["tau_sents"][0] < mb["tau_sents"][-1] < mb["tau_eval"]


def test_velocity_topic_offset_invariance():
    rng = np.random.default_rng(7)
    N, d = 6, 32
    lens = [4, 5, 6, 4, 7, 5]
    offsets = np.zeros(N + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(lens)
    H0 = rng.normal(size=(N, d)).astype(np.float32)
    Hs = rng.normal(size=(int(offsets[-1]), d)).astype(np.float32)

    V_orig = compute_velocities_from_states(H0, Hs, offsets)

    # Add arbitrary per-debate static topic offset mu_topic[i] to h_0 and every h_t
    H0_shift = H0.copy()
    Hs_shift = Hs.copy()
    for i in range(N):
        mu_topic = rng.normal(scale=25.0, size=(d,)).astype(np.float32)
        H0_shift[i] += mu_topic
        Hs_shift[offsets[i] : offsets[i + 1]] += mu_topic

    V_shift = compute_velocities_from_states(H0_shift, Hs_shift, offsets)
    assert float(np.max(np.abs(V_orig - V_shift))) < 1e-4


def test_peel0_and_peel1_to_5_exact_annihilation():
    rng = np.random.default_rng(13)
    N, d = 300, 64
    C = rng.normal(size=(N, len(PEEL0_CONFOUND_NAMES)))
    W_true = rng.normal(size=(len(PEEL0_CONFOUND_NAMES), d))
    X = C @ W_true + 0.5 * rng.normal(size=(N, d))

    P0, resid_tr = _fit_peel0_projector(X, C, alpha=1.0)
    assert P0.shape == (d, len(PEEL0_CONFOUND_NAMES))
    assert float(np.max(np.abs(P0.T @ P0 - np.eye(len(PEEL0_CONFOUND_NAMES))))) < 1e-10
    assert resid_tr < 1e-5

    X0 = _project_out_subspace(X, P0)
    assert float(np.max(np.abs(X0.astype(np.float64) @ P0))) < 1e-5

    # Sequential 5-step orthonormal 4D block deflation
    cur = X0.astype(np.float64)
    for _ in range(5):
        Q_blk, _ = np.linalg.qr(rng.normal(size=(d, 4)), mode="reduced")
        cur = cur - (cur @ Q_blk) @ Q_blk.T
        assert float(np.max(np.abs(cur @ Q_blk))) < 1e-10


def test_kappa_manifold_stretch_recovers_planted_kink():
    rng = np.random.default_rng(99)
    N = 900
    x = rng.uniform(0.0, 1.0, size=N)
    # Plant sharp phase transition right at x* = 0.62 in both 4D subspaces
    sig = 1.0 / (1.0 + np.exp(-(x - 0.62) / 0.04))
    Za = np.column_stack([2.0 * sig, -1.5 * sig, 0.8 * sig, 0.2 * x]) + 0.08 * rng.normal(size=(N, 4))
    Zb = np.column_stack([-1.8 * sig, 1.6 * sig, 0.9 * sig, -0.1 * x]) + 0.08 * rng.normal(size=(N, 4))

    res = compute_manifold_stretch_kappa(x, Za, Zb, n_grid=64, bw_frac=0.12)
    assert abs(res["kink_x"] - 0.62) < 0.06
    assert res["peak_ratio"] > 1.8


def test_grammar_segregation_and_standalone_rule_validation():
    assert len(TAN2016_BASELINE_FEATURES) == 12
    assert len(KINEMATIC_FEATURE_NAMES) >= 80
    assert not (set(TAN2016_BASELINE_FEATURES) & set(KINEMATIC_FEATURE_NAMES))

    op = "Title: Cities should ban private cars downtown.\nCars create traffic and pollution everywhere."
    sents = [
        "Traffic and air pollution downtown are real problems that harm residents.",
        "However, consider how delivery trucks and disabled commuters depend on street access.",
        "If cities separate freight zones and transit corridors instead of total bans, pollution falls without stranding deliveries.",
        "Therefore, targeted congestion pricing addresses the pollution premise more effectively than an absolute ban.",
    ]
    kf = extract_kinematic_features(op, sents)
    fast_nf = frozenset({
        "chain_lag1_vs_lag3_ratio",
        "concrete_rise_arc",
        "op_univ_to_reply_cond_shift",
        "scope_narrowing_velocity",
        "causal_rise_arc",
    })
    kf_fast = extract_kinematic_features(op, sents, needed_features=fast_nf)
    for k in fast_nf:
        assert abs(kf_fast[k] - kf[k]) < 1e-12, f"Fast-path mismatch on {k}: {kf_fast[k]} vs {kf[k]}"
    tf = extract_tan2016_baseline(op, " ".join(sents), sents)
    p0 = extract_peel0_confounds(op, " ".join(sents), sents, mean_tok_entropy=2.1)
    assert len(kf) == len(KINEMATIC_FEATURE_NAMES)
    assert all(np.isfinite(v) for v in kf.values())
    assert len(tf) == 12
    assert len(p0) == 6

    # StandalonePersuasionRule must reject forbidden Tan2016 baseline features
    bad_spec = {
        "intercept": 0.0,
        "peel_terms": [
            {"peel": 1, "feature": "politeness_gratitude_rate", "kink_x": 0.02, "scale": 0.01, "weight": 1.0}
        ],
        "interactions": [],
    }
    with pytest.raises(ValueError, match="Forbidden Tan2016"):
        StandalonePersuasionRule(bad_spec)

    # Valid rule scores cleanly
    good_spec = {
        "intercept": -0.2,
        "peel_terms": [
            {"peel": 1, "feature": KINEMATIC_FEATURE_NAMES[0], "kink_x": 0.1, "scale": 0.1, "weight": 0.8},
            {"peel": 2, "feature": KINEMATIC_FEATURE_NAMES[10], "kink_x": 0.2, "scale": 0.1, "weight": 0.6},
        ],
        "interactions": [{"peel_a": 1, "peel_b": 2, "weight": 0.3}],
    }
    rule = StandalonePersuasionRule(good_spec)
    out = rule.score_argument(op, sentences=sents, include_details=True)
    assert 0.0 <= out["prob"] <= 1.0
    assert len(out["sentences"]) == 4


def test_zero_torch_zero_numpy_import_isolation_subprocess():
    code = r"""
import sys
from neural_mri.belief_kinematics.standalone_persuasion_rule import StandalonePersuasionRule
from neural_mri.belief_kinematics.kinematic_grammar import KINEMATIC_FEATURE_NAMES
assert "torch" not in sys.modules
assert "numpy" not in sys.modules
assert "scipy" not in sys.modules
assert "sklearn" not in sys.modules
rule = StandalonePersuasionRule({
    "intercept": 0.0,
    "peel_terms": [{"peel": 1, "feature": KINEMATIC_FEATURE_NAMES[0], "kink_x": 0.1, "scale": 0.1, "weight": 1.0}],
    "interactions": [],
})
res = rule.score_argument("Title: Test view.\nBody text.", "First sentence engages view. Second sentence reframes it. Third adds causal link. Fourth closes loop.")
assert 0.0 <= res["prob"] <= 1.0
assert "torch" not in sys.modules and "numpy" not in sys.modules
print("ISOLATION_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ISOLATION_OK" in proc.stdout


def test_historical_sha256_manifests_intact():
    counts = verify_belief_kinematics_archives()
    assert len(counts) >= 7
    assert sum(counts.values()) >= 900
