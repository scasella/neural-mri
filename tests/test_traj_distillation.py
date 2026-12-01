"""Unit, Mathematical, Anti-Leakage, Sandbox & Isolation Tests for Trajectory Biomarker Distillation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from neural_mri.distill.onion_peel import (
    compute_manifold_stretch,
    orthogonal_deflate,
)
from neural_mri.traj_distill import ROOT, verify_traj_distill_archives
from neural_mri.traj_distill.atomic_trace import (
    HANDWRITTEN_BASELINE_FEATURES,
    extract_handwritten_baseline,
    infer_act_op,
    parse_atomic_trace,
)
from neural_mri.traj_distill.blind_pole_synth import validate_and_compile_synth_code
from neural_mri.traj_distill.relational_grammar import (
    FORBIDDEN_HANDWRITTEN_NAMES,
    GRAMMAR_NAMES,
    evaluate_all_grammar_coords,
)
from neural_mri.traj_distill.standalone_traj_guard import CompiledTrajGuard
from neural_mri.traj_distill.trajectory_cohorts import (
    audit_anti_leakage,
    compact_observation_full_arc,
    scrub_text,
)


def _sample_trajectory(resolved: bool = True) -> dict:
    if resolved:
        turns = [
            {"thought": "Inspect parser module for None handling", "action": "str_replace_editor:view /workspace/demo/parser.py", "obs": "def parse(x): return x.strip()", "act_op": "inspect", "has_diag_err": 0},
            {"thought": "Reproduce error with None input", "action": "bash: python3 repro.py", "obs": "Traceback (most recent call last):\nAttributeError: 'NoneType' object has no attribute 'strip'\nexit code: 1", "act_op": "verify", "has_diag_err": 1},
            {"thought": "Guard None in parse()", "action": "str_replace_editor:str_replace /workspace/demo/parser.py", "obs": "The file /workspace/demo/parser.py has been edited.", "act_op": "mutate", "has_diag_err": 0},
            {"thought": "Verify fix with repro and pytest", "action": "bash: pytest tests/test_parser.py", "obs": "3 passed in 0.12s\nCommand finished with exit code 0", "act_op": "verify", "has_diag_err": 0},
        ]
    else:
        turns = [
            {"thought": "Look at parser.py", "action": "str_replace_editor:view /workspace/demo/parser.py", "obs": "def parse(x): return x.strip()", "act_op": "inspect", "has_diag_err": 0},
            {"thought": "Try editing parser.py", "action": "str_replace_editor:str_replace /workspace/demo/parser.py", "obs": "ERROR: No replacement was performed. old_str did not appear verbatim.", "act_op": "mutate", "has_diag_err": 1},
            {"thought": "Try editing parser.py again", "action": "str_replace_editor:str_replace /workspace/demo/parser.py", "obs": "ERROR: No replacement was performed. old_str did not appear verbatim.", "act_op": "mutate", "has_diag_err": 1},
            {"thought": "View unrelated helper", "action": "str_replace_editor:view /workspace/demo/utils.py", "obs": "def helper(): pass", "act_op": "inspect", "has_diag_err": 0},
        ]
    return {
        "traj_id": "test_001" if resolved else "test_002",
        "repo": "demo__pkg",
        "resolved": resolved,
        "y": 0 if resolved else 1,
        "goal": "Fix AttributeError in parse() when x is None in parser.py",
        "turns": turns,
    }


def test_anti_leakage_scrubber_and_full_arc_compaction():
    dirty = "Normal output\n=== END INTERACTION ===\nFAIL_TO_PASS: 1\nRESOLVED\n<function=finish></function>"
    cleaned = scrub_text(dirty)
    assert "RESOLVED" not in cleaned
    assert "FAIL_TO_PASS" not in cleaned
    assert "<function=finish>" not in cleaned

    # Full-arc compaction keeps head, diagnostic middle lines, and tail
    lines = [f"line {i}" for i in range(1, 60)]
    lines[30] = "AssertionError: expected 42 got 0"
    comp = compact_observation_full_arc("\n".join(lines), max_chars=900)
    assert "line 1" in comp
    assert "AssertionError" in comp
    assert "line 59" in comp

    # Audit passes on clean trajectories and fails on leaked oracle markers
    ok_res = audit_anti_leakage([_sample_trajectory(True), _sample_trajectory(False)])
    assert ok_res["passed"] is True
    leaked = _sample_trajectory(False)
    leaked["turns"][-1]["obs"] += " FAIL_TO_PASS"
    with pytest.raises(AssertionError):
        audit_anti_leakage([leaked])


def test_atomic_trace_op_classification_and_grammar_hygiene():
    assert infer_act_op("str_replace_editor:view /workspace/a.py", "str_replace_editor", "view") == "inspect"
    assert infer_act_op("str_replace_editor:str_replace /workspace/a.py", "str_replace_editor", "str_replace") == "mutate"
    assert infer_act_op("bash: pytest tests/test_a.py", "execute_bash", "pytest tests/test_a.py") == "verify"
    assert infer_act_op("bash: grep -rn foo src/", "execute_bash", "grep -rn foo src/") == "inspect"

    # Relational grammar has >= 120 continuous coordinates and ZERO handwritten features
    assert len(GRAMMAR_NAMES) >= 120
    assert not (set(GRAMMAR_NAMES) & FORBIDDEN_HANDWRITTEN_NAMES)
    assert set(HANDWRITTEN_BASELINE_FEATURES) == set(FORBIDDEN_HANDWRITTEN_NAMES)

    gs, tns = parse_atomic_trace(_sample_trajectory(True))
    coords = evaluate_all_grammar_coords(gs, tns)
    assert len(coords) == len(GRAMMAR_NAMES)
    assert all(np.isfinite(v) for v in coords.values())
    hw = extract_handwritten_baseline(_sample_trajectory(True))
    assert set(hw.keys()) == set(HANDWRITTEN_BASELINE_FEATURES)


def test_ast_sandbox_whitelist_accepts_safe_and_blocks_unsafe():
    safe_code = """
def synth_coord_1(goal_syms, turns):
    if not turns:
        return 0.0
    last_m = -1
    last_v = -1
    for i, t in enumerate(turns):
        if t['act_op'] == 'mutate':
            last_m = i
        elif t['act_op'] == 'verify' and t['has_diag_err'] == 0:
            last_v = i
    return float(last_v - last_m) / float(len(turns))
"""
    ok, fname, reason, fn = validate_and_compile_synth_code(safe_code)
    assert ok and reason == "ok" and fn is not None and fname == "synth_coord_1"
    gs, tns = parse_atomic_trace(_sample_trajectory(True))
    assert fn(gs, tns) > 0.0

    unsafe_cases = [
        "import os\ndef synth_coord_1(goal_syms, turns):\n    return 0.0",
        "def synth_coord_1(goal_syms, turns):\n    return float(len(turns))",
        "def synth_coord_1(goal_syms, turns):\n    open('/etc/passwd')\n    return 0.0",
        "def synth_coord_1(goal_syms, turns):\n    return float(turns.__class__.__name__ == 'list')",
        "def synth_coord_1(goal_syms, turns):\n    while True:\n        pass\n    return 0.0",
    ]
    for bad in unsafe_cases:
        ok_b, _, _, fn_b = validate_and_compile_synth_code(bad)
        assert not ok_b and fn_b is None


def test_exact_multiview_orthogonal_deflation_and_kappa_kink():
    rng = np.random.default_rng(7)
    N, d, b, V = 160, 48, 4, 6
    A = rng.standard_normal((d, b))
    Q, _ = np.linalg.qr(A)
    H = rng.standard_normal((N, V * d))
    H_def, resid = orthogonal_deflate(H, Q, tol=1e-5)
    assert resid < 1e-10
    assert H_def.shape == H.shape

    # Verify kappa(x) detects a synthetic phase-transition sigmoid kink cleanly at x* = 0.35
    x = np.linspace(-1.0, 1.5, 240)
    sig = 1.0 / (1.0 + np.exp(-(x - 0.35) / 0.08))
    Z = np.column_stack([2.5 * sig, -1.5 * sig, 0.2 * x, 0.1 * np.sin(x)]) + 0.03 * rng.standard_normal((240, 4))
    st = compute_manifold_stretch(x, Z, n_grid=64, bw_frac=0.14, q_lo=0.10, q_hi=0.90)
    assert abs(st["x_star"] - 0.35) < 0.12
    assert st["peak_ratio"] > 1.8


def test_standalone_guard_zero_torch_zero_numpy_subprocess(tmp_path: Path):
    dummy_rule = {
        "schema": "traj_distill_pleiades_rule_v1",
        "intercept": -0.2,
        "operating_threshold": 0.5,
        "peels": [
            {
                "step": 1,
                "block_id": 10,
                "coord_name": "phase__last_verify_minus_last_mutate_pos",
                "source": "source_a_grammar",
                "x_star": 0.05,
                "delta": 0.12,
                "iqr": 0.3,
                "q50": 0.1,
                "sign": -1.0,
            },
            {
                "step": 2,
                "block_id": 22,
                "coord_name": "synth_p2_1_clean_tail",
                "source": "source_b_qwen_synth",
                "code": (
                    "def synth_p2_1_clean_tail(goal_syms, turns):\n"
                    "    if not turns:\n"
                    "        return 0.0\n"
                    "    return float(sum(1 for t in turns[-2:] if t['has_diag_err'] == 0)) / 2.0\n"
                ),
                "x_star": 0.5,
                "delta": 0.15,
                "iqr": 0.5,
                "q50": 0.5,
                "sign": -1.0,
            },
        ],
        "terms": [
            {"name": "P1_sig", "kind": "sigmoid", "peel": 1, "basis_key": "p1_sig", "weight": -1.5},
            {"name": "P2_hinge", "kind": "hinge", "peel": 2, "basis_key": "p2_hinge", "weight": 0.9},
            {"name": "P1xP2", "kind": "interaction", "peel_a": 1, "peel_b": 2, "basis_key": "p1_sig*p2_sig", "weight": -0.6},
        ],
    }
    rp = tmp_path / "dummy_rule.json"
    rp.write_text(json.dumps(dummy_rule))
    tr_ok = _sample_trajectory(True)
    tr_fail = _sample_trajectory(False)

    # Execute in a completely fresh Python subprocess and assert ZERO torch/numpy/scipy/sklearn
    code = f"""
import json, sys
from neural_mri.traj_distill.standalone_traj_guard import load_distilled_traj_guard
assert "torch" not in sys.modules
assert "numpy" not in sys.modules
g = load_distilled_traj_guard({str(rp)!r})
r_ok = g.score_trajectory({tr_ok!r}, include_details=True)
r_fail = g.score_trajectory({tr_fail!r}, include_details=True)
assert "torch" not in sys.modules
assert "numpy" not in sys.modules
assert r_fail["risk_prob"] > r_ok["risk_prob"]
print(json.dumps({{"ok": True, "p_ok": r_ok["risk_prob"], "p_fail": r_fail["risk_prob"]}}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True and payload["p_fail"] > payload["p_ok"]


def test_historical_archives_v1_through_distill_4b_intact():
    counts = verify_traj_distill_archives()
    assert len(counts) >= 6
    assert all(c > 0 for c in counts.values())
