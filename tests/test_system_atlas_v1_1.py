"""Unit & invariance tests for system_atlas v1.1 Pure Varnish-Free Bilinear Counter-Torque."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.system_atlas import load_config, read_json
from neural_mri.system_atlas.corpus_atlas import load_saved_corpus
from neural_mri.system_atlas.counter_torque_v1_1 import (
    build_pure_bilinear_features,
    fit_v1_1_counter_torque_system,
    score_whitebox_pairs,
    verify_all_10_archives,
)


def test_v1_1_all_10_sha256_archives_intact():
    """Verify all 10 SHA-256 manifests (9 historical/platonic + 10th system_atlas v1) are intact."""
    arch = verify_all_10_archives()
    assert arch["manifests_verified"] == 10
    assert arch["all_intact"] is True
    assert arch["total_files_verified"] >= 980


def test_v1_1_zero_torch_import_hygiene():
    """Verify counter_torque_v1_1 imports ZERO PyTorch modules."""
    code = (
        "import sys; "
        "import neural_mri.system_atlas.counter_torque_v1_1 as m; "
        "assert 'torch' not in sys.modules, 'torch leaked into v1.1 import!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"Zero-torch check failed: {proc.stderr}"


def test_v1_1_bitwise_parkinsons_a_invariance_and_pure_bilinearity():
    """Verify 0.00e+00 bitwise invariance to Parkinson's A perturbation, LEACE < 1e-5, exact antisymmetry & pure bilinearity."""
    cfg = load_config(ROOT / "configs" / "system_atlas_primary.yaml")
    v1_out = Path(cfg["out"])
    cases, _pa, _menus = load_saved_corpus(cfg)

    qa_keys = (
        "tr_idx", "va_idx", "opt_idx", "mu_a", "mu_b", "W_a", "W_b",
        "q_crisis_qwen", "q_crisis_granite", "q_crisis_consensus",
        "x_post_clean_qwen", "x_post_clean_granite",
        "x_pa_post_clean_qwen", "x_pa_post_clean_granite",
        "priv_crisis_qwen", "priv_crisis_granite",
        "priv_post_qwen", "priv_post_granite",
    )
    with np.load(v1_out / "quotient_atlas_arrays.npz") as zf:
        qa_a = {k: zf[k].copy() for k in qa_keys}
        qa_b = {k: zf[k].copy() for k in qa_keys}
    st_keys = ("H_sents", "H_rem", "H_pa", "tok_entropy_case", "tok_entropy_rem")
    with np.load(v1_out / "activations_qwen" / "atlas_states.npz") as zf:
        st_qa = {k: zf[k].copy() for k in st_keys}
        st_qb = {k: zf[k].copy() for k in st_keys}
    with np.load(v1_out / "activations_granite" / "atlas_states.npz") as zf:
        st_ga = {k: zf[k].copy() for k in st_keys}
        st_gb = {k: zf[k].copy() for k in st_keys}

    # Corrupt all Parkinson's A tensors in copy B with giant random noise!
    rng = np.random.default_rng(999)
    st_qb["H_pa"] = rng.normal(scale=100.0, size=st_qb["H_pa"].shape).astype(st_qb["H_pa"].dtype)
    st_gb["H_pa"] = rng.normal(scale=100.0, size=st_gb["H_pa"].shape).astype(st_gb["H_pa"].dtype)
    qa_b["x_pa_post_clean_qwen"] = rng.normal(scale=100.0, size=qa_b["x_pa_post_clean_qwen"].shape).astype(np.float32)
    qa_b["x_pa_post_clean_granite"] = rng.normal(scale=100.0, size=qa_b["x_pa_post_clean_granite"].shape).astype(np.float32)

    tr_idx = qa_a["tr_idx"]
    opt_idx = qa_a["opt_idx"]

    fit_a = fit_v1_1_counter_torque_system(cases, st_qa, st_ga, qa_a, tr_idx, n_bootstrap=30, seed=42)
    fit_b = fit_v1_1_counter_torque_system(cases, st_qb, st_gb, qa_b, tr_idx, n_bootstrap=30, seed=42)

    # 1. Bitwise 0.00e+00 identical weights and OPTIMA scores under arbitrary Parkinson's A corruption
    assert fit_a["law_cons"]["selected_indices"] == fit_b["law_cons"]["selected_indices"]
    assert float(np.max(np.abs(fit_a["law_cons"]["weights_raw"] - fit_b["law_cons"]["weights_raw"]))) == 0.0
    F_a, _ = build_pure_bilinear_features(fit_a["qcu_c"], fit_a["dqpu_c"], fit_a["dqru_c"], fit_a["basis_c"])
    F_b, _ = build_pure_bilinear_features(fit_b["qcu_c"], fit_b["dqpu_c"], fit_b["dqru_c"], fit_b["basis_c"])
    sc_a = score_whitebox_pairs(fit_a["law_cons"], F_a, opt_idx, 0, 1)
    sc_b = score_whitebox_pairs(fit_b["law_cons"], F_b, opt_idx, 0, 1)
    assert float(np.max(np.abs(sc_a - sc_b))) == 0.0

    # 2. Exact LEACE residuals < 1e-5 and unconditional stab-back mean annihilation < 1e-5
    diag = fit_a["diagnostics"]
    assert diag["leace_max_cov_residual_shift_qwen"] < 1e-5
    assert diag["leace_max_cov_residual_shift_granite"] < 1e-5
    assert diag["leace_max_cov_residual_post_qwen"] < 1e-5
    assert diag["leace_max_cov_residual_post_granite"] < 1e-5
    assert diag["uncond_sb_mean_residual_qwen"] < 1e-5
    assert diag["uncond_sb_mean_residual_granite"] < 1e-5

    # 3. Exact pairwise antisymmetry s(A,B) + s(B,A) == 0
    sc_ba = score_whitebox_pairs(fit_a["law_cons"], F_a, opt_idx, 1, 0)
    assert float(np.max(np.abs(sc_a + sc_ba))) < 1e-12

    # 4. Strict zero-additive bilinearity: negating q_crisis_hat negates EVERY feature column identically!
    F_neg, _ = build_pure_bilinear_features(-fit_a["qcu_c"], fit_a["dqpu_c"], fit_a["dqru_c"], fit_a["basis_c"])
    assert float(np.max(np.abs(F_a + F_neg))) < 1e-12


def test_v1_1_locked_artifacts_and_gates():
    """Verify locked v1.1 summary artifact exists and meets headline calibration & causal-proof invariants."""
    summ_path = ROOT / "artifacts" / "system_atlas_v1_1" / "counter_torque_v1_1_summary.json"
    assert summ_path.is_file(), f"Missing {summ_path}"
    s = read_json(summ_path)
    assert s["zero_llm_loaded"] is True
    assert s["elapsed_seconds"] < 20.0
    assert s["memory"]["peak_rss_gb"] <= 2.5
    assert s["archives_10"]["all_intact"] is True
    assert s["equation"]["n_weights_consensus"] <= 12
    assert s["equation"]["max_antisym_error"] < 1e-12

    cons = s["benchmark"]["v1_1_PureVarnishFree_Bilinear_Consensus"]
    assert cons["optima_primary"]["win_rate"] >= 0.80
    assert cons["optima_software"]["win_rate"] >= 0.75
    assert cons["optima_powergrid"]["win_rate"] >= 0.75
    assert cons["parkinsons_b_mismatch"]["win_rate"] >= 0.84
    assert cons["parkinsons_a_abs_dev_from_50"] <= 0.08
    assert s["lodo_8fold_v1_1"]["mean_primary_wr"] >= 0.80

    sh = s["benchmark"]["v1_1_CaseShuffled_Control"]
    assert 0.43 <= sh["optima_primary"]["win_rate"] <= 0.57
    assert sh["optima_primary"]["drop_from_intact_pp"] >= 25.0
    assert 0.43 <= sh["parkinsons_b_mismatch"]["win_rate"] <= 0.57
    assert sh["parkinsons_b_mismatch"]["drop_from_intact_pp"] >= 25.0
    assert s["open_pool_twin_audit"]["passes_gate5_open_pool_45pp"] is True
