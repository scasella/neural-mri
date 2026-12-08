"""Unit & Integration Tests for the M4 Pro ``Live-GeoKV`` Decision-Forcing Pilot."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mlx_gtkv.live_geokv import (
    TokenBudgetLedger,
    apply_so4_kick_np,
    build_so4_coordinate_basis,
    build_so4_coordinate_kick,
    check_step_arithmetic_equalities,
    evaluate_kill_criteria,
    trace_has_corrupted_arithmetic,
)
from neural_mri.platonic_engine import fit_symmetrized_group_cca, leace_erase


def test_safe_ast_microchecker_catches_scot0000_and_preserves_valid() -> None:
    # Exact scot_0000 & scot_0001 corrupted steps from Wave 6B search_cot_rollouts.jsonl
    bad_1 = check_step_arithmetic_equalities("Start with 7: (2 * 4) * 5 = 26 - This works. 2.")
    assert len(bad_1) == 1
    assert bad_1[0].is_valid is False
    assert bad_1[0].true_lhs_str == "40"
    assert bad_1[0].claimed_rhs == 26.0
    assert bad_1[0].elapsed_us < 2000.0

    bad_2 = check_step_arithmetic_equalities("First, let's try 2 + 4 * 5 - 7: 2 + 20 - 7 = 25. Not 26.")
    assert any(not c.is_valid and c.true_lhs_str == "15" for c in bad_2)

    # Valid Countdown & rounded decimal steps
    ok_1 = check_step_arithmetic_equalities("Try (8 + 2) * 4 = 40, 40 - 7 = 33 -> yes!")
    assert len(ok_1) == 2
    assert all(c.is_valid for c in ok_1)

    ok_div = check_step_arithmetic_equalities("Divide 40 / 3 = 13.333 (approximately).")
    assert len(ok_div) == 1
    assert ok_div[0].is_valid is True

    # Malicious / non-numeric expressions safely ignored with zero eval()
    mal = check_step_arithmetic_equalities("__import__('os').system('echo bad') = 0 and x + 2 = 5")
    assert mal == []

    has_bad, n_bad = trace_has_corrupted_arithmetic(
        ["Try 7 * 5 = 35.", "Start with 7: (2 * 4) * 5 = 26 - This works."]
    )
    assert has_bad is True and n_bad == 1


def test_token_budget_ledger_hard_cap_enforced() -> None:
    led = TokenBudgetLedger(max_tokens=1080)
    led.charge_decode(1070)
    assert led.remaining == 10
    assert led.charge_injection(8) is True
    assert led.remaining == 2
    assert led.charge_injection(3) is False
    with pytest.raises(RuntimeError):
        led.charge_decode(3)


def test_so4_coordinate_kick_exact_norm_and_carrier_orthogonality() -> None:
    rng = np.random.default_rng(42)
    n, d = 96, 64
    X_a = rng.standard_normal((n, d))
    X_b = rng.standard_normal((n, d))
    C_p0 = rng.standard_normal((n, 4))
    C_pref = rng.standard_normal((n, 5))

    lp0_b = leace_erase(X_b, C_p0, X_b)
    lpref_b = leace_erase(lp0_b.X_splits[0], C_pref, lp0_b.X_splits[0])
    cca = fit_symmetrized_group_cca(
        X_a[:40], X_a[40:80], lpref_b.X_splits[0][:40], lpref_b.X_splits[0][40:80],
        n_pca=16, ridge=0.1, max_modes=8,
    )
    U_4 = build_so4_coordinate_basis(lp0_b, lpref_b, cca)
    assert U_4.shape == (d, 4)
    assert np.max(np.abs(U_4.T @ U_4 - np.eye(4))) < 1e-13
    # Strictly orthogonal to erased confound subspaces!
    assert np.max(np.abs(U_4.T @ lp0_b.Q)) < 1e-13
    assert np.max(np.abs(U_4.T @ lpref_b.Q)) < 1e-13

    for slot in range(4):
        R_4, dR_4 = build_so4_coordinate_kick(U_4, t_frac=0.15, branch_slot=slot)
        assert np.max(np.abs(R_4.T @ R_4 - np.eye(4))) < 1e-13
        assert abs(float(np.linalg.det(R_4)) - 1.0) < 1e-12

        d_vec = rng.standard_normal((5, d))
        d_rot = apply_so4_kick_np(d_vec, U_4, dR_4)
        # Exact Euclidean norm preservation
        np.testing.assert_allclose(np.linalg.norm(d_rot, axis=1), np.linalg.norm(d_vec, axis=1), rtol=1e-12, atol=1e-12)
        # Exact zero leakage into U_4^perp (including all erased carrier directions)
        diff = d_rot - d_vec
        proj_diff = (diff @ U_4) @ U_4.T
        np.testing.assert_allclose(diff, proj_diff, atol=1e-13)


def test_kill_criteria_evaluator_enforces_both_gates() -> None:
    def _mk_prob(pid: int, a0: int, a1: int, a2: int, a3a: int, a3b: int) -> dict:
        def _arm(ok: int, k_chk: int = 0, k_cat: int = 0, e_chk: int = 0, e_cat: int = 0) -> dict:
            return {
                "is_correct": ok,
                "tokens_spent": 920,
                "used_extended_horizon": bool(ok),
                "winning_trace_sound": bool(ok),
                "elapsed_s": 1.0,
                "micro_checks_run": k_chk,
                "micro_checks_caught": k_cat,
                "ent_trigger_checks": e_chk,
                "ent_trigger_caught": e_cat,
            }

        return {
            "problem_id": f"p_{pid:02d}",
            "domain": "state_machine_reachability",
            "split": "optima",
            "expected": 5,
            "arms": {
                "Arm0_Uncontrolled": _arm(a0),
                "Arm1_Static_P5_Rule": _arm(a1),
                "Arm2_Live_Scalar_P2": _arm(a2),
                "Arm3a_Live_GeoKV_Pure": _arm(a3a),
                "Arm3b_Live_GeoKV_MicroCheck": _arm(a3b, k_chk=2, k_cat=1, e_chk=4, e_cat=1),
            },
        }

    # Case 1: Arm 3a ties Arm 2 -> MUST BE KILLED even if it beats Arm 1!
    tie_probs = [_mk_prob(i, int(i < 10), int(i < 10), int(i < 14), int(i < 14), int(i < 15)) for i in range(30)]
    res_kill = evaluate_kill_criteria(tie_probs)
    assert res_kill["kill_criteria_audit"]["arm3a_pure_geokv"]["survives"] is False

    # Case 2: Arm 3a beats both Arm 1 & Arm 2 by >= +3 problems with 0 slow-burn losses -> SURVIVES_GO
    win_probs = [_mk_prob(i, int(i < 10), int(i < 11), int(i < 12), int(i < 15), int(i < 16)) for i in range(30)]
    res_go = evaluate_kill_criteria(win_probs)
    assert res_go["kill_criteria_audit"]["arm3a_pure_geokv"]["survives"] is True
    assert res_go["kill_criteria_audit"]["arm3b_epistemic_microcheck"]["survives"] is True


def test_real_pilot_summary_if_present() -> None:
    summary_path = ROOT / "artifacts" / "live_geokv_pilot_m4pro" / "pilot_summary.json"
    if not summary_path.is_file():
        pytest.skip("pilot_summary.json not generated yet")
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    assert doc["telemetry"]["total_elapsed_min"] < 30.0
    assert doc["telemetry"]["archives_30_intact_exit"] is True
    assert doc["svg_audit"]["n_overlaps"] == 0
    for ak, av in doc["evaluation"]["arm_summary"].items():
        assert av["max_tokens_spent"] <= doc["budget_tokens_per_problem"], f"{ak} violated token cap"

    import hashlib

    man_path = ROOT / "artifacts" / "live_geokv_pilot_m4pro" / "archive_live_geokv_pilot_m4pro.sha256"
    assert man_path.is_file(), "Missing archive_live_geokv_pilot_m4pro.sha256"
    lines = [ln.strip() for ln in man_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4
    for ln in lines:
        expected_hex, rel_file = ln.split(None, 1)
        fp = ROOT / rel_file.strip()
        assert fp.is_file(), f"Missing locked pilot file: {rel_file}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected_hex, f"SHA-256 mismatch on {rel_file}"
    assert "file://" not in (ROOT / "RESULTS_LIVE_GEOKV_PILOT_M4PRO.md").read_text(encoding="utf-8")
