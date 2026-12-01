"""Unit and mathematical property tests for Model-to-Rule Distillation (Stage 0 + Track A)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pytest

from neural_mri.distill import ROOT, verify_distill_archives
from neural_mri.distill.ast_primitives import (
    ast_structural_signature,
    compute_literature_baselines,
    extract_ast_biomarker_features,
    strip_comments_and_docstrings,
)
from neural_mri.distill.onion_peel import (
    block_orthogonality_error,
    compute_manifold_stretch,
    excess_auroc_retention,
    orthogonal_deflate,
    paired_bootstrap_auroc_diff,
    run_onion_peeling,
)
from neural_mri.distill.standalone_rule import (
    DEFAULT_STRETCH_CUTOFFS,
    extract_biomarker_features_fast,
    score_function_source,
)


def _make_orthonormal_blocks(n_blocks: int, d: int, b: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    D = np.zeros((n_blocks, d, b), dtype=np.float64)
    for g in range(n_blocks):
        q, _ = np.linalg.qr(rng.standard_normal((d, b)))
        D[g] = q
    return D


def test_orthogonal_deflation_exact_annihilation_single_and_multiview() -> None:
    """Verify h^(p) = (I - D_g D_g^T) h^(p-1) annihilates D_g^T h^(p) to < 1e-12 in both 1-view and 3-view spaces."""
    rng = np.random.default_rng(7)
    D = _make_orthonormal_blocks(16, 64, 4, seed=7)
    assert block_orthogonality_error(D) < 1e-12

    # Single-view (N, d)
    H = rng.standard_normal((120, 64))
    H_next, resid = orthogonal_deflate(H, D[3], tol=1e-5)
    assert resid < 1e-12
    assert float(np.max(np.abs(H_next @ D[3]))) < 1e-12
    lhs = float(np.sum(H_next * H_next))
    rhs = float(np.sum(H * H) - np.sum((H @ D[3]) ** 2))
    assert abs(lhs - rhs) < 1e-9

    # Multi-view (N, 3 * d) representing [mean, p90, reply]
    H3 = rng.standard_normal((80, 192))
    H3_next, resid3 = orthogonal_deflate(H3, D[5], tol=1e-5)
    assert resid3 < 1e-12
    for v in range(3):
        view = H3_next[:, v * 64 : (v + 1) * 64]
        assert float(np.max(np.abs(view @ D[5]))) < 1e-12


def test_onion_peeling_recovers_planted_blocks_in_order() -> None:
    """When two orthogonal blocks carry distinct SNR for y, peeling step 1 removes block A and step 2 exposes block B."""
    rng = np.random.default_rng(11)
    d, b = 48, 4
    Q, _ = np.linalg.qr(rng.standard_normal((d, 24)))
    D = np.stack([Q[:, i * b : (i + 1) * b] for i in range(6)], axis=0)

    n_tr, n_va = 240, 80
    y_tr = np.array([0] * (n_tr // 2) + [1] * (n_tr // 2), dtype=np.int64)
    y_va = np.array([0] * (n_va // 2) + [1] * (n_va // 2), dtype=np.int64)
    sgn_tr = (2 * y_tr - 1).astype(np.float64)
    sgn_va = (2 * y_va - 1).astype(np.float64)

    H_tr = 0.25 * rng.standard_normal((n_tr, d))
    H_va = 0.25 * rng.standard_normal((n_va, d))
    H_tr += 2.2 * sgn_tr[:, None] * D[2, :, 0][None, :] + 0.9 * sgn_tr[:, None] * D[5, :, 1][None, :]
    H_va += 2.2 * sgn_va[:, None] * D[2, :, 0][None, :] + 0.9 * sgn_va[:, None] * D[5, :, 1][None, :]

    res = run_onion_peeling(H_tr, y_tr, H_va, y_va, D, n_peels=2, c_grid=[0.5, 2.0], seed=11)
    assert res["peeled_blocks"] == [2, 5]
    assert res["steps"][1]["max_deflation_residual"] < 1e-12
    assert res["steps"][2]["max_deflation_residual"] < 1e-12
    assert res["steps"][0]["val_auroc"] > 0.98
    assert res["steps"][1]["val_auroc"] > 0.90
    assert res["steps"][2]["val_auroc"] < 0.72


def test_manifold_stretch_flat_vs_sigmoidal_kink() -> None:
    """Linear embedding yields flat kappa (peak_ratio ~ 1.0); sigmoid phase transition peaks at x*."""
    rng = np.random.default_rng(19)
    x = np.linspace(0.0, 1.0, 400)
    v = np.array([1.0, -0.5, 0.25, 0.75])
    Z_lin = x[:, None] * v[None, :] + 0.01 * rng.standard_normal((len(x), 4))
    st_lin = compute_manifold_stretch(x, Z_lin, n_grid=50, bw_frac=0.14)
    assert 0.95 <= st_lin["peak_ratio"] <= 1.15

    s = 1.0 / (1.0 + np.exp(-18.0 * (x - 0.62)))
    Z_kink = s[:, None] * v[None, :] + 0.01 * rng.standard_normal((len(x), 4))
    st_kink = compute_manifold_stretch(x, Z_kink, n_grid=60, bw_frac=0.12)
    assert st_kink["peak_ratio"] >= 2.0
    assert abs(st_kink["x_star"] - 0.62) <= 0.05


def test_standalone_rule_zero_torch_zero_numpy_subprocess() -> None:
    """Verify standalone_rule.py runs end-to-end with neither torch nor numpy imported into sys.modules."""
    code = f"""
import json, sys
sys.path.insert(0, {str(ROOT / 'src' / 'neural_mri' / 'distill')!r})
import standalone_rule as sr
assert "torch" not in sys.modules
assert "numpy" not in sys.modules
dummy_rule = {{
    "feature_names": ["unguarded_subscript_ratio", "swallowed_except_ratio", "implicit_fallthrough_ratio"],
    "stretch_cutoffs": sr.DEFAULT_STRETCH_CUTOFFS,
    "scaler_mean": [0.5, 0.1, 0.1],
    "scaler_scale": [0.4, 0.3, 0.3],
    "weights": [0.8, 0.6, 0.5],
    "intercept": -0.2,
}}
sample = '''
def parse_header(raw, table):
    try:
        key = raw.split(":")[0]
        return table[key]
    except Exception:
        pass
'''
res = sr.score_function_source(sample, dummy_rule, return_evidence=True)
assert 0.0 <= res["probability"] <= 1.0
assert "torch" not in sys.modules
assert "numpy" not in sys.modules
print(json.dumps({{"prob": res["probability"], "torch": "torch" in sys.modules, "numpy": "numpy" in sys.modules}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout)
    assert out["torch"] is False and out["numpy"] is False
    assert 0.0 <= out["prob"] <= 1.0


def test_ast_comment_docstring_and_type_annotation_invariance() -> None:
    """Verify exact 0.0 invariance under comments, docstrings, blank lines, and heavy PEP-484/526 type annotations."""
    bare_src = """
def resolve_item(items, key, fallback):
    if key in items:
        val = items[key]
        if val is not None:
            return val
    return fallback
"""
    annotated_commented_src = """
def resolve_item(
    items: dict[str, list[tuple[int, str]] | None],
    key: str,
    fallback: list[tuple[int, str]] | None = None,
) -> list[tuple[int, str]] | None:
    \"\"\"Extensive multi-line docstring explaining resolve_item.

    Args:
        items: mapping from string keys to optional payload lists.
        key: lookup key.
        fallback: default return value.
    \"\"\"
    # FIXME: make sure comments never affect biomarker scores!
    val: list[tuple[int, str]] | None
    if key in items:
        # Look up value safely
        val = items[key]
        if val is not None:
            return val
    return fallback
"""
    # Comment/docstring stripping removes comments & docstring cleanly
    stripped = strip_comments_and_docstrings(annotated_commented_src)
    assert "FIXME" not in stripped
    assert "Extensive multi-line docstring" not in stripped

    fn_bare = ast.parse(bare_src).body[0]
    fn_ann = ast.parse(annotated_commented_src).body[0]
    assert isinstance(fn_bare, ast.FunctionDef) and isinstance(fn_ann, ast.FunctionDef)

    # All 55 biomarker features must be bit-for-bit identical (max diff == 0.0)
    f_bare = extract_biomarker_features_fast(fn_bare, cutoffs=DEFAULT_STRETCH_CUTOFFS)
    f_ann = extract_biomarker_features_fast(fn_ann, cutoffs=DEFAULT_STRETCH_CUTOFFS)
    assert isinstance(f_bare, dict) and isinstance(f_ann, dict)
    assert len(f_bare) >= 45
    max_diff = max(abs(f_bare[k] - f_ann[k]) for k in f_bare)
    assert max_diff == 0.0, f"Type annotations/comments perturbed biomarker features by {max_diff}"

    # Meanwhile, Literature Static Complexity Baseline DOES inflate on the annotated version!
    lit_bare = compute_literature_baselines(fn_bare, strip_comments_and_docstrings(bare_src))
    lit_ann = compute_literature_baselines(fn_ann, stripped)
    assert lit_ann["lit_total_ast_nodes"] > lit_bare["lit_total_ast_nodes"] + 15
    assert lit_ann["lit_halstead_volume"] > lit_bare["lit_halstead_volume"]


def test_structural_diff_filter_and_ast_hazard_detectors() -> None:
    """Verify structural diff filter rejects literal/typing/rename edits and AST primitives flag real hazards."""
    f1 = ast.parse("def f(x):\n    msg = 'hello'\n    return x + 1\n").body[0]
    f2 = ast.parse("def f(y: int) -> int:\n    label = 'world'\n    return y + 42\n").body[0]
    f3 = ast.parse("def f(x):\n    if x is None:\n        return 0\n    return x + 1\n").body[0]
    assert isinstance(f1, ast.FunctionDef) and isinstance(f2, ast.FunctionDef) and isinstance(f3, ast.FunctionDef)
    assert ast_structural_signature(f1) == ast_structural_signature(f2)
    assert ast_structural_signature(f1) != ast_structural_signature(f3)

    hazard_src = """
def risky(data, items=[]):
    f = open("a.txt")
    if type(data) == dict:
        m = data.get("x").strip()
        if data == None:
            return m
    try:
        out = items[0]
    except Exception:
        pass
    fns = [lambda: i for i in range(3)]
"""
    fn_h = ast.parse(hazard_src).body[0]
    assert isinstance(fn_h, ast.FunctionDef)
    feats = extract_ast_biomarker_features(fn_h)
    assert isinstance(feats, dict)
    assert feats["mutable_default_arg_flag"] == 1.0
    assert feats["resource_outside_with_flag"] == 1.0
    assert feats["type_eq_instead_of_isinstance"] == 1.0
    assert feats["eq_none_antipattern_flag"] == 1.0
    assert feats["unguarded_get_or_regex_deref_rate"] > 0.0
    assert feats["bare_or_broad_except_flag"] == 1.0
    assert feats["swallowed_except_ratio"] == 1.0
    assert feats["implicit_fallthrough_ratio"] == 1.0


def test_bootstrap_and_retention_helpers() -> None:
    rng = np.random.default_rng(23)
    y = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    strong = y + 0.4 * rng.standard_normal(200)
    weak = 0.2 * y + 0.8 * rng.standard_normal(200)
    boot = paired_bootstrap_auroc_diff(y, strong, weak, n_resamples=400, seed=23)
    assert boot["diff"] > 0.20
    assert boot["p_value_one_sided"] < 0.01
    assert abs(excess_auroc_retention(0.80, 0.90) - 0.75) < 1e-9


def test_historical_and_telescope_archives_intact() -> None:
    counts = verify_distill_archives()
    assert len(counts) >= 5
    assert all(c > 0 for c in counts.values())
