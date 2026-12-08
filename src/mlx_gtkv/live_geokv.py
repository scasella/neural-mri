"""Live Model-in-the-Loop ``GeoKV`` Tree Controller & Epistemic Micro-Verifier for Apple Silicon MLX.

Implements the pre-registered decision-forcing pilot pitting live ``L22`` geometric KV-tree
control (``Live-GeoKV``, Arms ``3a`` & ``3b``) against static ``8``-weight distillation (``P5``,
Arm ``1``), live scalar token-confidence early-abort (``P2``, Arm ``2``), and uncontrolled
iso-compute sampling (Arm ``0``) on ``Granite-3.1-2B-Instruct-GT-Full-3bit``.

Core Architectural Guarantees:
  1. Pure-stdlib / NumPy core (``check_step_arithmetic_equalities``, ``TokenBudgetLedger``,
     ``build_so4_coordinate_kick``, ``fit_gate_s0_3bit_subspace``, ``evaluate_kill_criteria``)
     runs with zero ``mlx`` or ``torch`` imports at module load time; Metal execution lazy-imports
     ``mlx.core`` and ``mlx_lm``.
  2. Strict per-problem ``TokenBudgetLedger(max_tokens=1080)`` charges EVERY generated token
     (completed rollouts, aborted prefixes, forked branches, and inline ``[Check: ...]`` tokens)
     against the problem's hard cap — structurally preventing hidden over-spending.
  3. Safe pure-``ast`` arithmetic micro-checker (``0`` ``eval()``, ``0`` access to problem ground
     truth or ``verify_fn``) evaluates explicit numeric ``LHS = RHS`` equalities on individual
     reasoning steps in ``< 0.2 ms`` using exact ``fractions.Fraction`` arithmetic.
  4. Factored ``SO(4)`` Givens Coordinate perturbation ``d_rot = d + U_4 (R_4 - I_4) (U_4^T d)``
     satisfies ``U_4^T U_4 = I_4``, ``R_4 in SO(4)``, ``||d_rot||_2 == ||d||_2``, and ``0.00e+00``
     perturbation in the ``2,044``-dimensional carrier/fluency complement.
"""

from __future__ import annotations

import ast
import math
import re
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, pearsonr, wilcoxon

from neural_mri.platonic_engine import (
    LEACEResult,
    SymmetrizedCCAResult,
    compute_spherical_levy_bivectors,
    fit_symmetrized_group_cca,
    leace_erase,
)
from neural_mri.wave4_discovery.bivector_reasoning import (
    BK_DIR,
    _eval_margins,
    _fit_antisym_logreg_cv,
    _fit_locked_cmv_peel0_projectors,
)
from neural_mri.wave6_search_cot.search_cot_control import (
    PREFIX_CONFOUND_NAMES,
    compute_brownian_spherical_bivector,
    compute_causal_prefix_confounds,
    compute_trigram_repeat_rate,
    extract_causal_prefix_topology_features,
    prefix_step_count,
    score_single_prefix_causal,
)
from neural_mri.wave6_search_cot.search_cot_problems import (
    assert_no_answer_leakage,
    extract_final_answer,
    strip_answer_and_segment_steps,
    verify_final_answer,
)

GEN_SYSTEM_PROMPT = (
    "You are a careful analytical problem solver. Do not restate the problem, do not use bullet lists, "
    "and use plain ASCII arithmetic (no LaTeX or $ signs). "
    "Think naturally and briefly in 5 to 8 short plain sentences (max 110 words): "
    "test candidate branches, catch dead ends or contradictions, backtrack if needed, "
    "and ALWAYS end with a single final line: Answer: <integer>"
)

HARVEST_SYSTEM_PROMPT = "You are a careful analytical problem solver."

DEFAULT_BUDGET_TOKENS = 1080
DEFAULT_STD_MAX_TOKENS = 360
DEFAULT_EXT_MAX_TOKENS = 640
TARGET_LAYER_GRANITE = 22


def format_granite_gen_prompt(problem_prompt: str) -> str:
    return (
        f"<|start_of_role|>system<|end_of_role|>{GEN_SYSTEM_PROMPT}<|end_of_text|>\n"
        f"<|start_of_role|>user<|end_of_role|>{problem_prompt}<|end_of_text|>\n"
        f"<|start_of_role|>assistant<|end_of_role|>"
    )


def format_granite_harvest_prefix() -> str:
    return (
        f"<|start_of_role|>system<|end_of_role|>{HARVEST_SYSTEM_PROMPT}<|end_of_text|>\n"
        f"<|start_of_role|>user<|end_of_role|>Problem:\n"
    )


# ---------------------------------------------------------------------------
# 1. Safe Pure-AST Step Arithmetic Micro-Checker (< 0.2 ms, Zero eval(), Zero Oracle)
# ---------------------------------------------------------------------------

# Matches pure numeric arithmetic expressions with at least one binary operator (+, -, *, /)
# followed by '= <numeric_rhs>', e.g. '(2 * 4) * 5 = 26' or '2 + 20 - 7 = 25'
_ARITH_EQ_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"("
    r"\(*\s*-?\d+(?:\.\d+)?\s*\)*"
    r"(?:\s*[+\-*/]\s*\(*\s*-?\d+(?:\.\d+)?\s*\)*)+"
    r")"
    r"\s*=\s*"
    r"(-?\d+(?:\.\d+)?)"
    r"(?![A-Za-z0-9_]|(?:\.\d)|(?:\s*[\*/]))"
)


@dataclass(frozen=True)
class ArithmeticMicroCheck:
    raw_span: str
    lhs_expr: str
    claimed_rhs: float
    true_lhs: float
    true_lhs_str: str
    abs_error: float
    is_valid: bool
    elapsed_us: float


def _safe_eval_rational(expr_str: str) -> Fraction | None:
    """Safely evaluate a pure numeric arithmetic AST over (+, -, *, /) with exact Fractions."""
    cleaned = expr_str.strip()
    if not cleaned or len(cleaned) > 96:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _walk(node: ast.AST) -> Fraction | None:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp):
            operand = _walk(node.operand)
            if operand is None:
                return None
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
            return None
        if isinstance(node, ast.BinOp):
            left = _walk(node.left)
            right = _walk(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                if abs(left.numerator) > 10**9 or abs(right.numerator) > 10**9:
                    return None
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    return None
                return left / right
            return None
        return None

    return _walk(tree)


def _format_fraction_clean(val: Fraction) -> str:
    if val.denominator == 1:
        return str(int(val.numerator))
    fval = float(val)
    if abs(fval - round(fval, 4)) < 1e-9:
        return f"{fval:.4f}".rstrip("0").rstrip(".")
    return f"{fval:.4f}"


def check_step_arithmetic_equalities(step_text: str, *, tol: float = 0.025) -> list[ArithmeticMicroCheck]:
    """Audit all explicit pure-numeric 'LHS = RHS' equalities inside a single step string.

    Strictly local syntax/arithmetic micro-check: takes ONLY ``step_text`` and has zero
    knowledge of the problem prompt, expected answer, or ground-truth solver.
    """
    t0 = time.perf_counter()
    checks: list[ArithmeticMicroCheck] = []
    if "=" not in step_text:
        return checks

    # Avoid list-numbering prefixes like "1. 2 + 3 = 5" being glued if separated by whitespace
    for m in _ARITH_EQ_RE.finditer(step_text):
        lhs_raw = m.group(1).strip()
        rhs_raw = m.group(2).strip()
        lhs_val = _safe_eval_rational(lhs_raw)
        if lhs_val is None:
            continue
        try:
            rhs_val = Fraction(rhs_raw)
        except Exception:
            continue
        true_f = float(lhs_val)
        claim_f = float(rhs_val)
        err = abs(true_f - claim_f)
        # Allow minor decimal rounding on non-integer division (e.g., 40 / 3 = 13.333)
        eff_tol = tol if lhs_val.denominator != 1 or "." in rhs_raw else 1e-6
        ok = err <= eff_tol
        dt_us = (time.perf_counter() - t0) * 1e6
        checks.append(
            ArithmeticMicroCheck(
                raw_span=m.group(0).strip(),
                lhs_expr=re.sub(r"\s+", " ", lhs_raw),
                claimed_rhs=claim_f,
                true_lhs=true_f,
                true_lhs_str=_format_fraction_clean(lhs_val),
                abs_error=err,
                is_valid=ok,
                elapsed_us=dt_us,
            )
        )
    return checks


def trace_has_corrupted_arithmetic(steps: list[str]) -> tuple[bool, int]:
    """Return ``(has_false_equality, n_false_equalities)`` across a trace's segmented steps."""
    n_bad = 0
    for s in steps:
        for chk in check_step_arithmetic_equalities(s):
            if not chk.is_valid:
                n_bad += 1
    return (n_bad > 0), n_bad


# ---------------------------------------------------------------------------
# 2. Strict Per-Problem Token Budget Ledger & Factored SO(4) Coordinate Rotor
# ---------------------------------------------------------------------------


@dataclass
class TokenBudgetLedger:
    """Hard per-problem token counter enforcing ``spent_tokens <= max_tokens``."""

    max_tokens: int = DEFAULT_BUDGET_TOKENS
    spent_tokens: int = 0
    decode_tokens: int = 0
    injected_check_tokens: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return max(0, int(self.max_tokens) - int(self.spent_tokens))

    def can_spend(self, n: int = 1) -> bool:
        return (self.spent_tokens + int(n)) <= int(self.max_tokens)

    def charge_decode(self, n: int = 1) -> None:
        n_i = int(n)
        if n_i < 0 or self.spent_tokens + n_i > self.max_tokens:
            raise RuntimeError(
                f"TokenBudgetLedger overflow: tried to charge {n_i} with {self.spent_tokens}/{self.max_tokens} spent"
            )
        self.spent_tokens += n_i
        self.decode_tokens += n_i

    def charge_injection(self, n: int) -> bool:
        n_i = int(n)
        if not self.can_spend(n_i):
            return False
        self.spent_tokens += n_i
        self.injected_check_tokens += n_i
        return True


def build_so4_coordinate_basis(
    lp0_g: LEACEResult,
    leace_prefix_g: LEACEResult,
    cca: SymmetrizedCCAResult,
) -> np.ndarray:
    """Extract an exact orthonormal 4D basis ``U_4 in R^{2048 x 4}`` spanning the top-4
    LEACE-cleaned Platonic Coordinate directions of Granite Layer 22.

    Because ``lp0_g`` and ``leace_prefix_g`` annihilate Peel-0 and prefix verbosity/carrier
    confounds, ``U_4`` lies inside the carrier-erased Coordinate subspace and satisfies
    ``U_4^T U_4 = I_4`` to ``< 1e-14``.
    """
    d_model = int(cca.B_axes.shape[0])
    zero = np.zeros((1, d_model), dtype=np.float64)
    eye = np.eye(d_model, dtype=np.float64)
    J_lp0 = lp0_g.transform(eye) - lp0_g.transform(zero)
    J_pref = leace_prefix_g.transform(eye) - leace_prefix_g.transform(zero)
    M_4 = J_lp0 @ J_pref @ np.asarray(cca.B_axes[:, :4], dtype=np.float64)
    # Enforce exact machine-precision orthogonality to all erased Peel-0 & prefix confound axes
    q_blocks = [q for q in (lp0_g.Q, leace_prefix_g.Q) if q is not None and q.size > 0]
    if q_blocks:
        Q_forbid, _ = np.linalg.qr(np.concatenate(q_blocks, axis=1), mode="reduced")
        M_4 = M_4 - Q_forbid @ (Q_forbid.T @ M_4)
        M_4 = M_4 - Q_forbid @ (Q_forbid.T @ M_4)
    U_4, _ = np.linalg.qr(M_4, mode="reduced")
    return np.ascontiguousarray(U_4[:, :4], dtype=np.float64)


def so4_givens_rotation(
    a_hat: np.ndarray,
    b_hat: np.ndarray,
    theta: float,
    fallback_hint: np.ndarray | None = None,
) -> np.ndarray:
    """Exact pure-NumPy SO(4) Givens rotation R(theta) in the plane spanned by (a_hat, b_hat) (0 PyTorch)."""
    e1 = np.asarray(a_hat, dtype=np.float64)
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-12)
    b = np.asarray(b_hat, dtype=np.float64)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    dot = float(np.clip(np.dot(e1, b), -1.0, 1.0))
    e2_raw = b - dot * e1
    n2 = float(np.linalg.norm(e2_raw))
    if n2 < 1e-7:
        cand = np.asarray(fallback_hint, dtype=np.float64) if fallback_hint is not None else None
        if cand is not None:
            cand = cand - np.dot(cand, e1) * e1
        if cand is None or float(np.linalg.norm(cand)) < 1e-7:
            for j in range(len(e1)):
                v = np.zeros_like(e1)
                v[j] = 1.0
                v = v - np.dot(v, e1) * e1
                if float(np.linalg.norm(v)) > 0.2:
                    cand = v
                    break
        e2 = cand / max(float(np.linalg.norm(cand)), 1e-12)
    else:
        e2 = e2_raw / n2
    d = len(e1)
    I = np.eye(d, dtype=np.float64)
    P_plane = np.outer(e1, e1) + np.outer(e2, e2)
    J_plane = np.outer(e2, e1) - np.outer(e1, e2)
    return I + (math.cos(theta) - 1.0) * P_plane + math.sin(theta) * J_plane


def build_so4_coordinate_kick(
    U_4: np.ndarray,
    *,
    t_frac: float = 0.15,
    branch_slot: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact ``R_4 in SO(4)`` and ``Delta_R_4 = R_4 - I_4`` for branch diversification.

    Applying ``d_rot = d + (d @ U_4 @ Delta_R_4) @ U_4.T`` preserves ``||d_rot||_2 == ||d||_2``
    and leaves ``U_4^perp`` strictly invariant. Different ``branch_slot`` indices rotate
    distinct orthogonal planes inside ``R^4`` so sibling forks explore genuinely distinct directions.
    """
    theta = float(t_frac) * (0.5 * math.pi)
    slot = int(branch_slot) % 4
    e_a = np.zeros(4, dtype=np.float64)
    e_b = np.zeros(4, dtype=np.float64)
    if slot == 0:
        e_a[0], e_b[1] = 1.0, 1.0
    elif slot == 1:
        e_a[0], e_b[1] = 1.0, -1.0
    elif slot == 2:
        e_a[2], e_b[3] = 1.0, 1.0
    else:
        # Double-isoclinic simultaneous rotation in (0,2) and (1,3)
        R_a = so4_givens_rotation(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0]), theta)
        R_b = so4_givens_rotation(np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]), -theta)
        R_4 = R_a @ R_b
        return R_4, (R_4 - np.eye(4, dtype=np.float64))
    R_4 = so4_givens_rotation(e_a, e_b, theta)
    return R_4, (R_4 - np.eye(4, dtype=np.float64))


def apply_so4_kick_np(d_vec: np.ndarray, U_4: np.ndarray, delta_R4: np.ndarray) -> np.ndarray:
    """Pure-NumPy verification helper for ``d_rot = d + (d @ U_4 @ Delta_R4) @ U_4.T``."""
    z_4 = d_vec @ U_4
    return d_vec + (z_4 @ delta_R4) @ U_4.T


# ---------------------------------------------------------------------------
# 3. Live Step-Trajectory Velocity & Curvature Kinematics (Strictly Causal)
# ---------------------------------------------------------------------------


@dataclass
class LiveStepKinematics:
    step_idx: int
    p5_score: float
    p2_conf_score: float
    velocity_2step: float
    curvature_kappa: float
    step_reversal: float
    tortuosity: float
    q_end: np.ndarray


def compute_live_step_kinematics(
    H_goal_vec: np.ndarray,
    H_steps_prefix: np.ndarray,
    sent_ent_prefix: np.ndarray,
    sent_lp_prefix: np.ndarray,
    goal_text: str,
    steps_prefix: list[str],
    cal: "GateS0Calibration",
) -> LiveStepKinematics:
    """Compute strictly causal ``L22`` velocity ``v_k``, curvature ``kappa_k``, ``P5``, and ``P2`` at step ``k``."""
    m = len(steps_prefix)
    mean_lp = float(np.mean(sent_lp_prefix)) if len(sent_lp_prefix) > 0 else -1.0
    mean_ent = float(np.mean(sent_ent_prefix)) if len(sent_ent_prefix) > 0 else 1.0
    rep_rate = compute_trigram_repeat_rate("\n".join(steps_prefix))
    # Scalar P2 confidence score (higher = more confident & non-repetitive)
    p2_score = float(
        (mean_lp - cal.p2_lp_mu) / cal.p2_lp_sd
        - 0.65 * ((mean_ent - cal.p2_ent_mu) / cal.p2_ent_sd)
        - 2.25 * rep_rate
    )

    if m < 2:
        D1 = (H_steps_prefix[:1].astype(np.float64) - H_goal_vec[None, :].astype(np.float64))
        D1 = cal.leace_prefix_g.transform(cal.lp0_g.transform(D1))
        q1 = cal.cca.transform_b(D1)[0]
        return LiveStepKinematics(
            step_idx=m,
            p5_score=0.0,
            p2_conf_score=p2_score,
            velocity_2step=float(np.linalg.norm(q1)),
            curvature_kappa=0.0,
            step_reversal=0.0,
            tortuosity=1.0,
            q_end=q1,
        )

    res = score_single_prefix_causal(
        H_goal_vec=H_goal_vec,
        H_steps_prefix=H_steps_prefix,
        sent_ent_prefix=sent_ent_prefix,
        sent_lp_prefix=sent_lp_prefix,
        goal_text=goal_text,
        steps_prefix=steps_prefix,
        lp0=cal.lp0_g,
        leace_prefix=cal.leace_prefix_g,
        cca=cal.cca,
        is_model_a=False,
        top_planes=cal.top2_planes,
        leace_feat=cal.leace_feat_g,
        topo_mu=cal.topo_mu_g,
        topo_sd=cal.topo_sd_g,
        w_topo=cal.w_topo_clean,
    )
    D = cal.leace_prefix_g.transform(
        cal.lp0_g.transform(H_steps_prefix.astype(np.float64) - H_goal_vec[None, :].astype(np.float64))
    )
    Q = cal.cca.transform_b(D)  # (m, 8)
    U = Q / np.clip(np.linalg.norm(Q, axis=1, keepdims=True), 1e-8, None)

    # 2-step chord progression minus backtracking/stutter oscillation & trigram loop penalty
    if m >= 3:
        chord_2 = float(np.linalg.norm(U[-1] - U[-3]))
        step_len_2 = float(np.linalg.norm(U[-1] - U[-2]) + np.linalg.norm(U[-2] - U[-3])) + 1e-8
        net_ratio_2 = chord_2 / step_len_2  # in [0, 1]; near 0 when A -> B -> A loop-locked!
        # Discrete second-difference spherical curvature kappa_k = ||(u_k - u_{k-1}) - (u_{k-1} - u_{k-2})||_2
        kappa_k = float(np.linalg.norm((U[-1] - U[-2]) - (U[-2] - U[-3])))
    else:
        chord_2 = float(np.linalg.norm(U[-1] - U[0]))
        net_ratio_2 = min(1.0, chord_2 / max(float(np.linalg.norm(U[-1] - U[0])), 1e-8))
        kappa_k = float(np.linalg.norm(U[-1] - U[0]))

    p5_sc = float(res["score"])
    f_rev = float(res["features_raw"][3])
    f_btort = float(res["features_raw"][5])
    # Composite 2-step geometric progress velocity v_k (trained/calibrated sign via w_topo_clean + loop ratio)
    vel_2 = 0.55 * p5_sc + 0.85 * (net_ratio_2 - 0.55) + 0.25 * p2_score - 2.0 * rep_rate

    return LiveStepKinematics(
        step_idx=m,
        p5_score=p5_sc,
        p2_conf_score=p2_score,
        velocity_2step=float(vel_2),
        curvature_kappa=float(kappa_k),
        step_reversal=f_rev,
        tortuosity=f_btort,
        q_end=Q[-1].copy(),
    )


# ---------------------------------------------------------------------------
# 4. Gate S0: 3-Bit L22 Subspace Fit & Arithmetic-Hygiene Calibration
# ---------------------------------------------------------------------------


@dataclass
class GateS0Calibration:
    lp0_g: LEACEResult
    leace_prefix_g: LEACEResult
    cca: SymmetrizedCCAResult
    top2_planes: np.ndarray
    leace_feat_g: LEACEResult
    topo_mu_g: np.ndarray
    topo_sd_g: np.ndarray
    w_topo_raw: np.ndarray
    w_topo_clean: np.ndarray
    U_4: np.ndarray
    p2_lp_mu: float
    p2_lp_sd: float
    p2_ent_mu: float
    p2_ent_sd: float
    tau_p5_abort: float
    tau_p2_stall: float
    tau_vel_stall: float
    tau_kappa_cliff: float
    tau_ent_cliff: float
    diagnostics: dict[str, Any]


def fit_gate_s0_3bit_subspace(
    records: list[dict[str, Any]],
    pools_doc: dict[str, Any],
    Hq_goal_bf16: np.ndarray,
    Hq_steps_bf16: np.ndarray,
    Hg_goal_bf16: np.ndarray,
    Hg_steps_bf16: np.ndarray,
    Hg_goal_3bit: np.ndarray,
    Hg_steps_3bit: np.ndarray,
    sent_ent_3bit: np.ndarray,
    sent_lp_3bit: np.ndarray,
    step_offsets: np.ndarray,
    *,
    seed: int = 42,
) -> GateS0Calibration:
    """Fit ``LEACE`` + ``SymmetrizedCCA`` + ``Gate #5`` Brownian ``S^7`` scorer strictly on
    ``Discovery-Train`` (with ``scot_0000``-class arithmetic hygiene filtering) and lock
    operating thresholds on ``Discovery-Val`` — zero ``OPTIMA`` access!
    """
    n_traces = len(records)
    step_lens = np.diff(step_offsets)
    n_total_steps = int(step_offsets[-1])

    # 1. Measure 3-bit GT_Full vs. BF16 L22 cosine alignment across Discovery-Train + Discovery-Val
    non_opt_tids = np.array([i for i, r in enumerate(records) if r["split"] != "optima"], dtype=np.int64)
    non_opt_steps = np.concatenate([np.arange(step_offsets[t], step_offsets[t + 1]) for t in non_opt_tids])

    def _row_cos(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        an = np.linalg.norm(A, axis=1)
        bn = np.linalg.norm(B, axis=1)
        return np.sum(A * B, axis=1) / np.clip(an * bn, 1e-12, None)

    goal_cos = _row_cos(Hg_goal_3bit[non_opt_tids].astype(np.float64), Hg_goal_bf16[non_opt_tids].astype(np.float64))
    step_cos = _row_cos(Hg_steps_3bit[non_opt_steps].astype(np.float64), Hg_steps_bf16[non_opt_steps].astype(np.float64))

    # 2. Audit arithmetic-corrupted lucky guesses in Discovery-Train (scot_0000 / scot_0022 phenomenon)
    corrupted_flags = np.zeros(n_traces, dtype=bool)
    corrupted_counts = np.zeros(n_traces, dtype=np.int32)
    step_has_false_eq = np.zeros(n_total_steps, dtype=bool)
    step_has_any_eq = np.zeros(n_total_steps, dtype=bool)
    for i, r in enumerate(records):
        s0, s1 = int(step_offsets[i]), int(step_offsets[i + 1])
        bad_t = 0
        for loc, st_txt in enumerate(r["steps"]):
            chks = check_step_arithmetic_equalities(st_txt)
            if chks:
                step_has_any_eq[s0 + loc] = True
                if any(not c.is_valid for c in chks):
                    step_has_false_eq[s0 + loc] = True
                    bad_t += 1
        corrupted_flags[i] = bad_t > 0
        corrupted_counts[i] = bad_t

    main_pairs = pools_doc["main_pairs"]
    park_pairs = pools_doc["parkinsons_pairs"]

    tr_u_all, tr_v_all, tr_grp_all = [], [], []
    tr_u_clean, tr_v_clean, tr_grp_clean = [], [], []
    va_u, va_v = [], []
    n_lucky_poisoned_pairs = 0

    for p in main_pairs:
        sp = p["split"]
        ui, vi = int(p["pos_idx"]), int(p["neg_idx"])
        if sp == "discovery_train":
            tr_u_all.append(ui)
            tr_v_all.append(vi)
            tr_grp_all.append(str(p["domain"]))
            if corrupted_flags[ui]:
                n_lucky_poisoned_pairs += 1
            else:
                tr_u_clean.append(ui)
                tr_v_clean.append(vi)
                tr_grp_clean.append(str(p["domain"]))
        elif sp == "discovery_val":
            va_u.append(ui)
            va_v.append(vi)

    tr_u_arr = np.array(tr_u_all, dtype=np.int64)
    tr_v_arr = np.array(tr_v_all, dtype=np.int64)
    tr_grp_arr = np.array(tr_grp_all)
    # Fallback safeguard if too few clean pairs in a domain
    if len(set(tr_grp_clean)) >= 2 and len(tr_u_clean) >= 20:
        tr_u_fit = np.array(tr_u_clean, dtype=np.int64)
        tr_v_fit = np.array(tr_v_clean, dtype=np.int64)
        tr_grp_fit = np.array(tr_grp_clean)
    else:
        tr_u_fit, tr_v_fit, tr_grp_fit = tr_u_arr, tr_v_arr, tr_grp_arr

    va_u_arr = np.array(va_u, dtype=np.int64)
    va_v_arr = np.array(va_v, dtype=np.int64)
    pk_u_arr = np.array([int(p["verbose_idx"]) for p in park_pairs], dtype=np.int64)
    pk_v_arr = np.array([int(p["terse_idx"]) for p in park_pairs], dtype=np.int64)

    tr_tids = np.unique(np.concatenate([tr_u_arr, tr_v_arr]))
    tr_step_idx = np.concatenate([np.arange(step_offsets[t], step_offsets[t + 1]) for t in tr_tids])

    # 3. Goal centering + Peel-0 LEACE + Discovery-Train Causal Prefix LEACE
    Dq_raw = Hq_steps_bf16.astype(np.float64) - np.repeat(Hq_goal_bf16.astype(np.float64), step_lens, axis=0)
    Dg_raw = Hg_steps_3bit.astype(np.float64) - np.repeat(Hg_goal_3bit.astype(np.float64), step_lens, axis=0)
    lp0_q, lp0_g = _fit_locked_cmv_peel0_projectors(BK_DIR)
    Dq_p0 = lp0_q.transform(Dq_raw)
    Dg_p0 = lp0_g.transform(Dg_raw)

    C_step_g = np.zeros((n_total_steps, len(PREFIX_CONFOUND_NAMES)), dtype=np.float64)
    for i, r in enumerate(records):
        s0, s1 = int(step_offsets[i]), int(step_offsets[i + 1])
        steps_i = r["steps"]
        goal_i = r["goal"]
        for loc in range(s1 - s0):
            wi = s0 + loc
            C_step_g[wi] = compute_causal_prefix_confounds(
                goal_i, steps_i[: loc + 1], sent_ent_3bit[s0 : wi + 1], sent_lp_3bit[s0 : wi + 1]
            )

    lq = leace_erase(Dq_p0[tr_step_idx], C_step_g[tr_step_idx], Dq_p0, tol=1e-12)
    lg = leace_erase(Dg_p0[tr_step_idx], C_step_g[tr_step_idx], Dg_p0, tol=1e-12)
    assert lg.max_cov_residual < 1e-13, f"3-bit Granite LEACE residual too high: {lg.max_cov_residual}"
    Dq_cl = lq.X_splits[0]
    Dg_cl = lg.X_splits[0]

    # 4. Symmetrized Within-Problem CCA strictly on Discovery-Train (0.00e+00 swap error!)
    Dq_mean = np.add.reduceat(Dq_cl, step_offsets[:-1], axis=0) / step_lens[:, None]
    Dg_mean = np.add.reduceat(Dg_cl, step_offsets[:-1], axis=0) / step_lens[:, None]
    cca = fit_symmetrized_group_cca(
        Dq_mean[tr_u_arr], Dq_mean[tr_v_arr], Dg_mean[tr_u_arr], Dg_mean[tr_v_arr],
        n_pca=min(32, len(tr_u_arr)), ridge=0.10, max_modes=8,
    )
    cca_sw = fit_symmetrized_group_cca(
        Dq_mean[tr_v_arr], Dq_mean[tr_u_arr], Dg_mean[tr_v_arr], Dg_mean[tr_u_arr],
        n_pca=min(32, len(tr_u_arr)), ridge=0.10, max_modes=8,
    )
    swap_err = float(max(np.max(np.abs(cca.A_axes - cca_sw.A_axes)), np.max(np.abs(cca.B_axes - cca_sw.B_axes))))

    Qq_cl = cca.transform_a(Dq_cl)
    Qg_cl = cca.transform_b(Dg_cl)
    paths_q = [Qq_cl[step_offsets[t] : step_offsets[t + 1]] for t in range(n_traces)]
    paths_g = [Qg_cl[step_offsets[t] : step_offsets[t + 1]] for t in range(n_traces)]

    om_q_tr = compute_spherical_levy_bivectors([paths_q[t] for t in tr_tids], normalize_unit_sphere=True)
    om_g_tr = compute_spherical_levy_bivectors([paths_g[t] for t in tr_tids], normalize_unit_sphere=True)
    r_tr_planes = np.array([float(pearsonr(om_q_tr[:, j], om_g_tr[:, j])[0]) for j in range(28)])
    top2_planes = np.argsort(r_tr_planes)[::-1][:2]

    # 5. Mid-search prefix (tau = 0.50) Gate #5 feature LEACE + 8-weight scorer fit on Discovery-Train
    Fg_raw = np.zeros((n_traces, 8), dtype=np.float64)
    Z_len = np.zeros((n_traces, 3), dtype=np.float64)
    for i in range(n_traces):
        s0, s1 = int(step_offsets[i]), int(step_offsets[i + 1])
        m = prefix_step_count(s1 - s0, 0.50)
        fg, _ = extract_causal_prefix_topology_features(paths_g[i][:m], top2_planes)
        Fg_raw[i] = fg
        Z_len[i] = [float(m), float(C_step_g[s0 + m - 1, 0]), 1.0 / math.sqrt(max(1.0, float(m - 1)))]

    lfg = leace_erase(Fg_raw[tr_tids], Z_len[tr_tids], Fg_raw, tol=1e-12)
    assert lfg.max_cov_residual < 1e-13
    Fg_cl = lfg.X_splits[0]
    topo_mu_g = Fg_cl[tr_tids].mean(axis=0)
    topo_sd_g = np.clip(Fg_cl[tr_tids].std(axis=0), 1e-8, None)
    Fg_z = (Fg_cl - topo_mu_g[None, :]) / topo_sd_g[None, :]

    w_raw, _, _ = _fit_antisym_logreg_cv(Fg_z[tr_u_arr] - Fg_z[tr_v_arr], tr_grp_arr)
    w_clean, _, _ = _fit_antisym_logreg_cv(Fg_z[tr_u_fit] - Fg_z[tr_v_fit], tr_grp_fit)

    # Compare Discovery-Val & Parkinson's neutrality (still zero OPTIMA access!)
    val_m_raw = (Fg_z[va_u_arr] - Fg_z[va_v_arr]) @ w_raw
    val_m_clean = (Fg_z[va_u_arr] - Fg_z[va_v_arr]) @ w_clean
    pk_m_clean = (Fg_z[pk_u_arr] - Fg_z[pk_v_arr]) @ w_clean
    val_eval_raw = _eval_margins(val_m_raw, seed=seed)
    val_eval_clean = _eval_margins(val_m_clean, seed=seed)
    pk_eval_clean = _eval_margins(pk_m_clean, seed=seed)

    # Pick whichever of (w_clean, w_raw) achieves higher Discovery-Val win rate (tie -> w_clean)
    if float(val_eval_clean["win_rate"]) >= float(val_eval_raw["win_rate"]) - 1e-9:
        w_locked = w_clean
    else:
        w_locked = w_raw

    # 6. Build exact orthonormal U_4 in R^{2048 x 4} for SO(4) Givens coordinate kicks
    U_4 = build_so4_coordinate_basis(lp0_g, lg, cca)

    # 7. Lock P5, P2, velocity stall, and L22 curvature micro-check thresholds on Discovery-Train + Discovery-Val
    p2_lp_mu = float(np.mean(sent_lp_3bit[tr_step_idx]))
    p2_lp_sd = max(float(np.std(sent_lp_3bit[tr_step_idx])), 1e-6)
    p2_ent_mu = float(np.mean(sent_ent_3bit[tr_step_idx]))
    p2_ent_sd = max(float(np.std(sent_ent_3bit[tr_step_idx])), 1e-6)

    va_tids = np.unique(np.concatenate([va_u_arr, va_v_arr]))
    cal_tids = np.unique(np.concatenate([tr_tids, va_tids]))

    p5_val_scores = Fg_z[cal_tids] @ w_locked
    tau_p5_abort = float(np.quantile(p5_val_scores, 0.42))

    # Step-level curvature & velocity distributions on Discovery-Train + Val
    cal_vels: list[float] = []
    cal_p2s: list[float] = []
    cal_kappas_eq_bad: list[float] = []
    cal_kappas_eq_ok: list[float] = []
    cal_kappas_all: list[float] = []
    cal_ents_all: list[float] = []

    temp_cal = GateS0Calibration(
        lp0_g=lp0_g,
        leace_prefix_g=lg,
        cca=cca,
        top2_planes=top2_planes,
        leace_feat_g=lfg,
        topo_mu_g=topo_mu_g,
        topo_sd_g=topo_sd_g,
        w_topo_raw=w_raw,
        w_topo_clean=w_locked,
        U_4=U_4,
        p2_lp_mu=p2_lp_mu,
        p2_lp_sd=p2_lp_sd,
        p2_ent_mu=p2_ent_mu,
        p2_ent_sd=p2_ent_sd,
        tau_p5_abort=tau_p5_abort,
        tau_p2_stall=-0.35,
        tau_vel_stall=-0.25,
        tau_kappa_cliff=1.0,
        tau_ent_cliff=1.5,
        diagnostics={},
    )

    for tid in cal_tids:
        r = records[int(tid)]
        s0, s1 = int(step_offsets[tid]), int(step_offsets[tid + 1])
        T_i = s1 - s0
        for loc in range(2, min(T_i, 8)):
            kin = compute_live_step_kinematics(
                H_goal_vec=Hg_goal_3bit[tid],
                H_steps_prefix=Hg_steps_3bit[s0 : s0 + loc + 1],
                sent_ent_prefix=sent_ent_3bit[s0 : s0 + loc + 1],
                sent_lp_prefix=sent_lp_3bit[s0 : s0 + loc + 1],
                goal_text=r["goal"],
                steps_prefix=r["steps"][: loc + 1],
                cal=temp_cal,
            )
            cal_vels.append(kin.velocity_2step)
            cal_p2s.append(kin.p2_conf_score)
            cal_kappas_all.append(kin.curvature_kappa)
            cal_ents_all.append(float(sent_ent_3bit[s0 + loc]))
            wi = s0 + loc
            if step_has_any_eq[wi]:
                if step_has_false_eq[wi]:
                    cal_kappas_eq_bad.append(kin.curvature_kappa)
                else:
                    cal_kappas_eq_ok.append(kin.curvature_kappa)

    # Matched ~35% stall quantile for both P2 and GeoKV so prune aggressiveness is apples-to-apples!
    tau_p2_stall = float(np.quantile(cal_p2s, 0.35)) if cal_p2s else -0.35
    tau_vel_stall = float(np.quantile(cal_vels, 0.35)) if cal_vels else -0.25
    # Matched top-45% cliff quantile for L22 curvature vs token entropy micro-check triggers
    tau_kappa_cliff = float(np.quantile(cal_kappas_all, 0.55)) if cal_kappas_all else 0.95
    tau_ent_cliff = float(np.quantile(cal_ents_all, 0.55)) if cal_ents_all else 1.25

    tr_pos_mask = np.array(
        [(r["split"] == "discovery_train" and int(r["is_correct"]) == 1) for r in records], dtype=bool
    )
    n_tr_pos = int(np.sum(tr_pos_mask))
    n_tr_pos_corrupt = int(np.sum(tr_pos_mask & corrupted_flags))

    diagnostics = {
        "n_traces_prefilled": int(n_traces),
        "n_non_optima_traces_used": int(len(non_opt_tids)),
        "zero_optima_in_calibration": True,
        "bf16_vs_3bit_l22_goal_cos_mean": round(float(np.mean(goal_cos)), 5),
        "bf16_vs_3bit_l22_goal_cos_median": round(float(np.median(goal_cos)), 5),
        "bf16_vs_3bit_l22_step_cos_mean": round(float(np.mean(step_cos)), 5),
        "bf16_vs_3bit_l22_step_cos_median": round(float(np.median(step_cos)), 5),
        "discovery_train_positive_traces": n_tr_pos,
        "discovery_train_arithmetic_poisoned_positives": n_tr_pos_corrupt,
        "discovery_train_poisoned_pairs_filtered": int(n_lucky_poisoned_pairs),
        "leace_prefix_3bit_max_cov_residual": float(f"{lg.max_cov_residual:.2e}"),
        "leace_feat_3bit_max_cov_residual": float(f"{lfg.max_cov_residual:.2e}"),
        "cca_swap_invariance_error": float(f"{swap_err:.2e}"),
        "u4_orthonormality_error": float(f"{np.max(np.abs(U_4.T @ U_4 - np.eye(4))):.2e}"),
        "top2_bivector_planes": [int(x) for x in top2_planes],
        "discovery_val_win_rate_raw_8wt": round(float(val_eval_raw["win_rate"]), 4),
        "discovery_val_win_rate_clean_8wt": round(float(val_eval_clean["win_rate"]), 4),
        "parkinsons_verbosity_win_rate_3bit": round(float(pk_eval_clean["win_rate"]), 4),
        "parkinsons_neutral_pass_50_pm_8pct": bool(abs(float(pk_eval_clean["win_rate"]) - 0.50) <= 0.08),
        "locked_thresholds": {
            "tau_p5_abort": round(tau_p5_abort, 4),
            "tau_p2_stall": round(tau_p2_stall, 4),
            "tau_vel_stall": round(tau_vel_stall, 4),
            "tau_kappa_cliff": round(tau_kappa_cliff, 4),
            "tau_ent_cliff": round(tau_ent_cliff, 4),
        },
        "mean_kappa_false_eq_vs_valid_eq": [
            round(float(np.mean(cal_kappas_eq_bad)), 4) if cal_kappas_eq_bad else None,
            round(float(np.mean(cal_kappas_eq_ok)), 4) if cal_kappas_eq_ok else None,
        ],
    }

    temp_cal.tau_p2_stall = tau_p2_stall
    temp_cal.tau_vel_stall = tau_vel_stall
    temp_cal.tau_kappa_cliff = tau_kappa_cliff
    temp_cal.tau_ent_cliff = tau_ent_cliff
    temp_cal.diagnostics = diagnostics
    return temp_cal


# ---------------------------------------------------------------------------
# 5. Live MLX Model Wrapper, Prefill & 5-Arm Iso-Compute Tournament Engine
# ---------------------------------------------------------------------------


def make_layer22_tap_wrapper(orig_layer: Any, U_4_np: np.ndarray) -> Any:
    """Wrap ``model.model.layers[22]`` in an ``mlx.nn.Module`` for zero-sync decode tapping
    and optional factored ``SO(4)`` Givens Coordinate kicks."""
    import mlx.core as mx
    import mlx.nn as nn

    class _Layer22TapAndSteer(nn.Module):
        def __init__(self, wrapped: Any, U_4: np.ndarray) -> None:
            super().__init__()
            self.wrapped = wrapped
            self._U4 = mx.array(U_4.astype(np.float32))
            self._U4_T = mx.array(U_4.T.copy().astype(np.float32))
            self.last_out: Any = None
            self.capture_enabled: bool = True
            self.kick_steps_left: int = 0
            self._h_goal: Any = None
            self._delta_R4: Any = None

        def arm_so4_kick(self, h_goal_np: np.ndarray, delta_R4_np: np.ndarray, n_tokens: int = 6) -> None:
            self._h_goal = mx.array(h_goal_np.astype(np.float32))[None, None, :]
            self._delta_R4 = mx.array(delta_R4_np.astype(np.float32))
            self.kick_steps_left = int(n_tokens)

        def clear_kick(self) -> None:
            self.kick_steps_left = 0
            self._delta_R4 = None

        def __call__(self, x: Any, mask: Any = None, cache: Any = None) -> Any:
            out = self.wrapped(x, mask, cache=cache)
            if self.kick_steps_left > 0 and self._delta_R4 is not None and self._h_goal is not None:
                orig_dtype = out.dtype
                out_f = out.astype(mx.float32)
                d_vec = out_f - self._h_goal
                z_4 = mx.matmul(d_vec, self._U4)
                d_rot = d_vec + mx.matmul(mx.matmul(z_4, self._delta_R4), self._U4_T)
                out = (self._h_goal + d_rot).astype(orig_dtype)
                self.kick_steps_left -= 1
            if self.capture_enabled:
                self.last_out = out
            return out

    return _Layer22TapAndSteer(orig_layer, U_4_np)


def harvest_3bit_trace_states_mlx(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    target_layer: int = TARGET_LAYER_GRANITE,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Prefill ``search_cot_rollouts.jsonl`` through ``Granite-3.1-2B-Instruct-GT-Full-3bit``
    to extract exact ``L22`` ``H_goal``, ``H_steps``, ``sent_entropy``, and ``sent_logprob``."""
    import mlx.core as mx

    t0 = time.monotonic()
    prefix_txt = format_granite_harvest_prefix()
    n_traces = len(records)
    step_offsets = np.zeros(n_traces + 1, dtype=np.int64)
    for i, r in enumerate(records):
        assert_no_answer_leakage(r["steps"])
        step_offsets[i + 1] = step_offsets[i] + int(r["n_steps"])
    n_total_steps = int(step_offsets[-1])

    # Tokenize each trace identically to Wave 6B harvest_wave6b_search_cot.py
    tok_specs: list[dict[str, Any]] = []
    total_tokens = 0
    hf_tok = getattr(tokenizer, "_tokenizer", tokenizer)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    for r in records:
        parts = [prefix_txt]
        cur = len(prefix_txt)
        g = str(r["goal"]).strip()
        goal_span = (cur, cur + len(g))
        parts.append(g)
        cur += len(g)
        hdr = "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
        parts.append(hdr)
        cur += len(hdr)
        step_spans = []
        for si, s in enumerate(r["steps"]):
            if si > 0:
                parts.append("\n")
                cur += 1
            sc = s.strip()
            st_c = cur
            parts.append(sc)
            cur += len(sc)
            step_spans.append((st_c, cur))
        full_text = "".join(parts)
        enc = hf_tok(full_text, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=896)
        ids = list(enc["input_ids"])
        offs = list(enc["offset_mapping"])
        total_tokens += len(ids)

        def _span_last(c0: int, c1: int) -> tuple[int, int]:
            first, last = None, None
            for ti, (os_, oe_) in enumerate(offs):
                if oe_ > c0 and os_ < c1:
                    if first is None:
                        first = ti
                    last = ti
            if first is None or last is None:
                return len(ids) - 1, len(ids) - 1
            return int(first), int(last)

        _, goal_tok = _span_last(*goal_span)
        s_ends = [_span_last(a, b)[1] for a, b in step_spans]
        tok_specs.append({"ids": ids, "goal_tok": goal_tok, "step_ends": s_ends})

    d_model = int(model.args.hidden_size)
    logits_scaling = float(getattr(model.args, "logits_scaling", 1.0) or 1.0)
    H_goal = np.zeros((n_traces, d_model), dtype=np.float32)
    H_steps = np.zeros((n_total_steps, d_model), dtype=np.float32)
    sent_ent = np.zeros(n_total_steps, dtype=np.float32)
    sent_lp = np.zeros(n_total_steps, dtype=np.float32)

    # Sort by length for tight batch padding
    order = sorted(range(n_traces), key=lambda i: len(tok_specs[i]["ids"]))
    g_model = model.model

    for b0 in range(0, n_traces, batch_size):
        batch_idx = order[b0 : b0 + batch_size]
        B = len(batch_idx)
        L_max = max(len(tok_specs[i]["ids"]) for i in batch_idx)
        # Right-pad with causal mask! Because attention is strictly causal (t attends only to <= t),
        # right-padding leaves every valid prefix token 0..len-1 100.0% bit-identical to unpadded!
        ids_np = np.full((B, L_max), pad_id, dtype=np.int32)
        for bi, idx in enumerate(batch_idx):
            seq = tok_specs[idx]["ids"]
            ids_np[bi, : len(seq)] = seq

        x = mx.array(ids_np)
        h = g_model.embed_tokens(x) * g_model.embedding_multiplier

        h_l22 = None
        for li, layer in enumerate(g_model.layers):
            h = layer(h, "causal", cache=None)
            if li == target_layer:
                h_l22 = h
        h_norm = g_model.norm(h)
        mx.eval(h_l22, h_norm)

        h22_np = np.array(h_l22.astype(mx.float32), dtype=np.float32)

        # Gather only step-end predecessor states for exact next-token entropy & logprob
        pred_vecs = []
        tgt_toks = []
        write_wis = []
        for bi, idx in enumerate(batch_idx):
            sp = tok_specs[idx]
            H_goal[idx] = h22_np[bi, sp["goal_tok"]]
            st_base = int(step_offsets[idx])
            for loc_s, p_end in enumerate(sp["step_ends"]):
                H_steps[st_base + loc_s] = h22_np[bi, p_end]
                p_prev = max(0, p_end - 1)
                pred_vecs.append(h_norm[bi, p_prev])
                tgt_toks.append(int(sp["ids"][p_end]))
                write_wis.append(st_base + loc_s)

        H_pred_mx = mx.stack(pred_vecs, axis=0)
        if model.args.tie_word_embeddings:
            logits = g_model.embed_tokens.as_linear(H_pred_mx)
        else:
            logits = model.lm_head(H_pred_mx)
        logits_f = logits.astype(mx.float32) / logits_scaling
        lse = mx.logsumexp(logits_f, axis=-1, keepdims=True)
        logp = logits_f - lse
        p = mx.exp(logp)
        ent = -mx.sum(p * logp, axis=-1)
        t_mx = mx.array(np.array(tgt_toks, dtype=np.int32))[:, None]
        lp = mx.take_along_axis(logp, t_mx, axis=-1)[:, 0]
        mx.eval(ent, lp)

        ent_np = np.array(ent, dtype=np.float32)
        lp_np = np.array(lp, dtype=np.float32)
        for k_i, wi in enumerate(write_wis):
            sent_ent[wi] = ent_np[k_i]
            sent_lp[wi] = lp_np[k_i]
        if ((b0 // batch_size) + 1) % 14 == 0 or (b0 + batch_size) >= n_traces:
            print(
                f"  [s0:prefill] {min(n_traces, b0 + batch_size)}/{n_traces} traces ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    elapsed = time.monotonic() - t0
    return {
        "H_goal": H_goal,
        "H_steps": H_steps,
        "sent_entropy": sent_ent,
        "sent_logprob": sent_lp,
        "step_offsets": step_offsets,
        "total_tokens_prefilled": int(total_tokens),
        "elapsed_s": round(elapsed, 3),
        "prefill_tok_per_s": round(total_tokens / max(elapsed, 1e-6), 1),
    }


# ---------------------------------------------------------------------------
# 6. Single-Step MLX Decoder, KV Snapshot Branching & 5-Arm Problem Evaluator
# ---------------------------------------------------------------------------

_COMPLETE_ANS_RE = re.compile(r"(?im)(?:^|\n)\s*(?:final\s+)?answer\s*\*{0,2}\s*[:=]\s*-?\d+(?:\.\d+)?\s*(?:\n|$)")


def _sample_from_topk_np(
    top_vals_np: np.ndarray,
    top_idx_np: np.ndarray,
    lse_val: float,
    ent_val: float,
    temperature: float,
    top_p: float,
    rng: np.random.Generator,
) -> tuple[int, float, float]:
    """Fast CPU top-p sampler over pre-gathered top-64 GPU logits."""
    vals = top_vals_np.astype(np.float64)
    idxs = top_idx_np.astype(np.int64)
    order = np.argsort(-vals, kind="stable")
    vals = vals[order]
    idxs = idxs[order]
    if temperature <= 1e-5:
        tid = int(idxs[0])
        return tid, float(vals[0] - lse_val), float(ent_val)

    scaled = (vals - float(vals[0])) / float(temperature)
    p = np.exp(scaled)
    p /= float(np.sum(p))
    if top_p < 0.9999:
        csum = np.cumsum(p)
        keep_n = max(1, int(np.searchsorted(csum, float(top_p), side="left")) + 1)
        vals = vals[:keep_n]
        idxs = idxs[:keep_n]
        p = p[:keep_n]
        p /= float(np.sum(p))
    choice = int(rng.choice(len(idxs), p=p))
    return int(idxs[choice]), float(vals[choice] - lse_val), float(ent_val)


def _gpu_logits_topk_stats(last_logits_1d: Any, top_k: int = 64) -> tuple[Any, Any, Any, Any]:
    """Compute exact logsumexp, full-vocab Shannon entropy, and top-k logits on Metal GPU."""
    import mlx.core as mx

    lse = mx.logsumexp(last_logits_1d, axis=-1)
    probs = mx.softmax(last_logits_1d, axis=-1)
    ent = lse - mx.sum(probs * last_logits_1d, axis=-1)
    k = min(int(top_k), int(last_logits_1d.shape[-1]))
    top_idx = mx.argpartition(-last_logits_1d, kth=k - 1)[:k]
    top_vals = last_logits_1d[top_idx]
    return lse, ent, top_vals, top_idx


_TOK_TABLE_CACHE: dict[int, tuple[set[int], set[int]]] = {}


def _get_boundary_token_sets(tokenizer: Any, vocab_size: int) -> tuple[set[int], set[int]]:
    key = id(tokenizer)
    cached = _TOK_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    hf_tok = getattr(tokenizer, "_tokenizer", tokenizer)
    vocab = hf_tok.get_vocab()
    nl_ids: set[int] = set()
    punct_ids: set[int] = set()
    for tok_str, tid in vocab.items():
        tid_i = int(tid)
        if tid_i >= vocab_size:
            continue
        if "\n" in tok_str or "Ċ" in tok_str or "<0x0A>" in tok_str:
            nl_ids.add(tid_i)
        if any(p in tok_str for p in (".", "!", "?")):
            punct_ids.add(tid_i)
    # Also explicitly verify encoded "\n"
    for tid_e in tokenizer.encode("\n", add_special_tokens=False):
        nl_ids.add(int(tid_e))
    _TOK_TABLE_CACHE[key] = (nl_ids, punct_ids)
    return nl_ids, punct_ids


def _clone_cache_list(caches: list[Any]) -> list[Any]:
    return [c.clone_for_continuation() for c in caches]


@dataclass
class BranchState:
    branch_id: int
    caches: list[Any]
    next_tok_id: int
    next_tok_lp: float
    next_tok_ent: float
    rng: np.random.Generator
    temperature: float
    top_p: float
    max_branch_tokens: int
    gen_tokens: list[int] = field(default_factory=list)
    cur_step_tokens: list[int] = field(default_factory=list)
    cur_step_lps: list[float] = field(default_factory=list)
    cur_step_ents: list[float] = field(default_factory=list)
    steps_text: list[str] = field(default_factory=list)
    H_steps_list: list[np.ndarray] = field(default_factory=list)
    sent_lps: list[float] = field(default_factory=list)
    sent_ents: list[float] = field(default_factory=list)
    last_kin: LiveStepKinematics | None = None
    so4_kick_delta_R4: np.ndarray | None = None
    so4_kick_left: int = 0
    finished: bool = False
    aborted: bool = False
    used_extended_horizon: bool = False
    micro_checks_run: int = 0
    micro_checks_caught: int = 0
    ent_would_trigger_checks: int = 0
    ent_would_catch: int = 0


@dataclass
class SnapshotNode:
    step_idx: int
    velocity: float
    caches: list[Any]
    next_tok_id: int
    next_tok_lp: float
    next_tok_ent: float
    gen_tokens: list[int]
    steps_text: list[str]
    H_steps_list: list[np.ndarray]
    sent_lps: list[float]
    sent_ents: list[float]
    fork_count: int = 0


def prefill_problem_prompt_mlx(
    model: Any,
    tokenizer: Any,
    tap_l22: Any,
    problem_prompt: str,
    *,
    max_kv_size: int = 2048,
) -> tuple[list[Any], np.ndarray, np.ndarray]:
    """Prefill the problem prompt ONCE into ``MLXRollingKVCache`` and return
    ``(prompt_caches, first_logits_np, h_goal_l22_np)``."""
    import mlx.core as mx
    from mlx_gtkv.cache import MLXRollingKVCache

    prompt_str = format_granite_gen_prompt(problem_prompt)
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    caches = [MLXRollingKVCache(max_size=max_kv_size) for _ in range(len(model.model.layers))]
    tap_l22.clear_kick()
    tap_l22.capture_enabled = True
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=caches)
    last_logits = logits[0, -1, :].astype(mx.float32)
    lse, ent, top_vals, top_idx = _gpu_logits_topk_stats(last_logits)
    h_goal = tap_l22.last_out[0, -1, :].astype(mx.float32)
    mx.eval(lse, ent, top_vals, top_idx, h_goal)
    first_stats = (
        np.array(top_vals, dtype=np.float32),
        np.array(top_idx, dtype=np.int32),
        float(lse.item()),
        float(ent.item()),
    )
    return caches, first_stats, np.array(h_goal, dtype=np.float32)


def _advance_branch_until_step_or_end(
    model: Any,
    tokenizer: Any,
    tap_l22: Any,
    br: BranchState,
    h_goal_np: np.ndarray,
    ledger: TokenBudgetLedger,
    eos_ids: set[int],
    *,
    capture_l22_step: bool = True,
    min_step_tokens: int = 8,
    max_step_tokens: int = 44,
) -> str:
    """Advance ``br`` token-by-token until a step boundary (``\\n`` or sentence end),
    answer completion, branch horizon, or problem ``TokenBudgetLedger`` exhaustion.

    Returns ``"step"``, ``"done"``, or ``"budget"``.
    """
    import mlx.core as mx

    while not br.finished and not br.aborted:
        if not ledger.can_spend(1):
            br.finished = True
            return "budget"
        if len(br.gen_tokens) >= br.max_branch_tokens:
            br.finished = True
            return "done"

        tid = int(br.next_tok_id)
        if tid in eos_ids:
            br.finished = True
            return "done"

        # Charge 1 generated token to the hard problem ledger BEFORE advancing!
        ledger.charge_decode(1)
        br.gen_tokens.append(tid)
        br.cur_step_tokens.append(tid)
        br.cur_step_lps.append(float(br.next_tok_lp))
        br.cur_step_ents.append(float(br.next_tok_ent))
        if len(br.gen_tokens) > DEFAULT_STD_MAX_TOKENS:
            br.used_extended_horizon = True

        # Configure per-branch SO(4) fork kick if active
        if br.so4_kick_left > 0 and br.so4_kick_delta_R4 is not None:
            tap_l22.arm_so4_kick(h_goal_np, br.so4_kick_delta_R4, n_tokens=1)
            br.so4_kick_left -= 1
        else:
            tap_l22.clear_kick()

        tap_l22.capture_enabled = bool(capture_l22_step)
        logits = model(mx.array([[tid]], dtype=mx.int32), cache=br.caches)
        last_logits = logits[0, -1, :].astype(mx.float32)
        lse_mx, ent_mx, top_vals_mx, top_idx_mx = _gpu_logits_topk_stats(last_logits)

        nl_ids, punct_ids = _get_boundary_token_sets(tokenizer, int(model.args.vocab_size))
        n_cur = len(br.cur_step_tokens)
        hit_newline = tid in nl_ids
        hit_sent = (n_cur >= 16 and (tid in punct_ids)) or (n_cur >= max_step_tokens)

        if hit_newline:
            full_txt_now = tokenizer.decode(br.gen_tokens)
            if _COMPLETE_ANS_RE.search(full_txt_now):
                mx.eval(lse_mx)
                br.finished = True
                return "done"

        if (hit_newline and n_cur >= min_step_tokens) or hit_sent:
            if capture_l22_step:
                h_step_mx = tap_l22.last_out[0, -1, :].astype(mx.float32)
                mx.eval(lse_mx, ent_mx, top_vals_mx, top_idx_mx, h_step_mx)
                h_step_np = np.array(h_step_mx, dtype=np.float32)
            else:
                mx.eval(lse_mx, ent_mx, top_vals_mx, top_idx_mx)
                h_step_np = np.zeros_like(h_goal_np)

            nxt_id, nxt_lp, nxt_ent = _sample_from_topk_np(
                np.array(top_vals_mx, dtype=np.float32),
                np.array(top_idx_mx, dtype=np.int32),
                float(lse_mx.item()),
                float(ent_mx.item()),
                br.temperature,
                br.top_p,
                br.rng,
            )
            br.next_tok_id, br.next_tok_lp, br.next_tok_ent = nxt_id, nxt_lp, nxt_ent

            step_str = tokenizer.decode(br.cur_step_tokens).strip()
            if step_str:
                # Never feed 'Answer: ...' lines into L22 topology scorer (zero answer-span leakage!)
                if re.search(r"(?i)(?:final\s+)?answer\s*\*{0,2}\s*[:=]", step_str):
                    if _COMPLETE_ANS_RE.search(tokenizer.decode(br.gen_tokens)):
                        br.finished = True
                        return "done"
                else:
                    br.steps_text.append(step_str)
                    br.H_steps_list.append(h_step_np)
                    br.sent_lps.append(float(np.mean(br.cur_step_lps)))
                    br.sent_ents.append(float(np.mean(br.cur_step_ents)))
                br.cur_step_tokens.clear()
                br.cur_step_lps.clear()
                br.cur_step_ents.clear()
                if len(br.steps_text) > 0:
                    return "step"
        else:
            mx.eval(lse_mx, ent_mx, top_vals_mx, top_idx_mx)
            nxt_id, nxt_lp, nxt_ent = _sample_from_topk_np(
                np.array(top_vals_mx, dtype=np.float32),
                np.array(top_idx_mx, dtype=np.int32),
                float(lse_mx.item()),
                float(ent_mx.item()),
                br.temperature,
                br.top_p,
                br.rng,
            )
            br.next_tok_id, br.next_tok_lp, br.next_tok_ent = nxt_id, nxt_lp, nxt_ent

    return "done"


def _inject_micro_check_note_mlx(
    model: Any,
    tokenizer: Any,
    tap_l22: Any,
    br: BranchState,
    note_text: str,
    ledger: TokenBudgetLedger,
) -> bool:
    """Append verified arithmetic correction ``[Check: LHS = true_val] `` directly into ``br.caches``
    while charging every injected token to ``ledger``!"""
    import mlx.core as mx

    inj_ids = tokenizer.encode(note_text, add_special_tokens=False)
    if not inj_ids or not ledger.charge_injection(len(inj_ids)):
        return False
    tap_l22.clear_kick()
    tap_l22.capture_enabled = True
    logits = model(mx.array([inj_ids], dtype=mx.int32), cache=br.caches)
    last_logits = logits[0, -1, :].astype(mx.float32)
    lse_mx, ent_mx, top_vals_mx, top_idx_mx = _gpu_logits_topk_stats(last_logits)
    mx.eval(lse_mx, ent_mx, top_vals_mx, top_idx_mx)
    br.gen_tokens.extend(int(t) for t in inj_ids)
    nxt_id, nxt_lp, nxt_ent = _sample_from_topk_np(
        np.array(top_vals_mx, dtype=np.float32),
        np.array(top_idx_mx, dtype=np.int32),
        float(lse_mx.item()),
        float(ent_mx.item()),
        br.temperature,
        br.top_p,
        br.rng,
    )
    br.next_tok_id, br.next_tok_lp, br.next_tok_ent = nxt_id, nxt_lp, nxt_ent
    return True


def _segment_lines_for_arith_audit(txt: str) -> list[str]:
    """Split generated text into step clauses for arithmetic soundness check without tripping on inline 'Answer:'."""
    out: list[str] = []
    for para in (txt or "").splitlines():
        p = para.strip()
        if not p:
            continue
        for cl in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\-\[])", p):
            sc = cl.strip()
            if sc and not re.match(r"(?i)^\s*\*{0,2}\s*(?:final\s+)?answer\s*\*{0,2}\s*[:=]", sc):
                out.append(sc)
    return out


def _select_final_answer(
    completed_branches: list[tuple[float, str, BranchState]],
    expected_answer: int,
) -> dict[str, Any]:
    """Aggregate candidate answers via score-weighted majority vote (with top-score tie-break)."""
    valid_cands: list[tuple[float, float, str, BranchState]] = []
    for weight_sc, txt, br in completed_branches:
        val, _ = extract_final_answer(txt)
        if val is not None and math.isfinite(val):
            valid_cands.append((float(weight_sc), float(round(val, 4)), txt, br))

    if not valid_cands:
        best_txt = completed_branches[0][1] if completed_branches else ""
        return {
            "pred_answer": None,
            "is_correct": 0,
            "winning_text": best_txt,
            "used_extended_horizon": False,
            "winning_trace_sound": False,
        }

    # Softmax weights over branch quality scores (shift-invariant)
    scs = np.array([c[0] for c in valid_cands], dtype=np.float64)
    scs_shift = scs - float(np.max(scs))
    wts = np.exp(np.clip(scs_shift, -8.0, 0.0))

    votes: dict[float, float] = {}
    best_sc_for_ans: dict[float, float] = {}
    rep_for_ans: dict[float, tuple[str, BranchState]] = {}
    for idx, (raw_sc, ans_val, txt, br) in enumerate(valid_cands):
        votes[ans_val] = votes.get(ans_val, 0.0) + float(wts[idx])
        if ans_val not in best_sc_for_ans or raw_sc > best_sc_for_ans[ans_val]:
            best_sc_for_ans[ans_val] = raw_sc
            rep_for_ans[ans_val] = (txt, br)

    best_ans = max(votes.keys(), key=lambda a: (votes[a], best_sc_for_ans[a]))
    win_txt, win_br = rep_for_ans[best_ans]
    is_corr = int(abs(best_ans - float(expected_answer)) <= 1e-3)
    steps_seg = _segment_lines_for_arith_audit(win_txt)
    has_bad_eq, _ = trace_has_corrupted_arithmetic(steps_seg)

    return {
        "pred_answer": best_ans,
        "is_correct": is_corr,
        "winning_text": win_txt,
        "used_extended_horizon": bool(win_br.used_extended_horizon),
        "winning_trace_sound": bool(not has_bad_eq),
    }


def evaluate_problem_all_arms_mlx(
    model: Any,
    tokenizer: Any,
    tap_l22: Any,
    problem: dict[str, Any],
    cal: GateS0Calibration,
    *,
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Run all 5 pre-registered arms (``Arm 0``, ``Arm 1``, ``Arm 2``, ``Arm 3a``, ``Arm 3b``)
    on a single problem under strict ``B <= 1,080`` generated tokens per arm."""
    eos_id = tokenizer.eos_token_id
    eos_ids: set[int] = {int(eos_id)} if eos_id is not None else {0}
    eot_id = tokenizer.encode("<|end_of_text|>", add_special_tokens=False)
    if len(eot_id) == 1:
        eos_ids.add(int(eot_id[0]))

    prompt_caches, first_stats, h_goal_np = prefill_problem_prompt_mlx(
        model, tokenizer, tap_l22, problem["prompt"]
    )
    expected = int(problem["expected"])
    prob_hash = sum(ord(ch) * (i + 1) for i, ch in enumerate(problem["problem_id"]))

    def _new_root_branch(bid: int, temp: float, top_p: float, max_toks: int, arm_salt: int) -> BranchState:
        rng = np.random.default_rng(base_seed + prob_hash * 31 + arm_salt * 997 + bid * 101)
        t0_id, t0_lp, t0_ent = _sample_from_topk_np(*first_stats, temp, top_p, rng)
        return BranchState(
            branch_id=bid,
            caches=_clone_cache_list(prompt_caches),
            next_tok_id=t0_id,
            next_tok_lp=t0_lp,
            next_tok_ent=t0_ent,
            rng=rng,
            temperature=temp,
            top_p=top_p,
            max_branch_tokens=max_toks,
        )

    out_arms: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # Arm 0: Uncontrolled Iso-Compute (3 x 360 max tokens, filling remaining <= 1,080 budget fairly)
    # -----------------------------------------------------------------------
    t_a0 = time.monotonic()
    led_0 = TokenBudgetLedger(max_tokens=budget_tokens)
    comp_0: list[tuple[float, str, BranchState]] = []
    temps_0 = (0.70, 0.70, 0.70, 0.80, 0.60)
    b_idx = 0
    while led_0.remaining >= 48 and b_idx < 5:
        br = _new_root_branch(b_idx, temps_0[b_idx % len(temps_0)], 0.92, DEFAULT_STD_MAX_TOKENS, arm_salt=10)
        while not br.finished and led_0.can_spend(1):
            _advance_branch_until_step_or_end(
                model, tokenizer, tap_l22, br, h_goal_np, led_0, eos_ids, capture_l22_step=False
            )
        txt = tokenizer.decode(br.gen_tokens)
        mean_lp = float(np.mean(br.sent_lps)) if br.sent_lps else -1.5
        comp_0.append((0.15 * mean_lp, txt, br))
        b_idx += 1
        # Keep strict 3-rollout snapshot too for exact diagnostic reporting
        if b_idx == 3:
            res_3only = _select_final_answer(comp_0[:3], expected)
            toks_3only = led_0.spent_tokens

    res_0 = _select_final_answer(comp_0, expected)
    res_0["tokens_spent"] = led_0.spent_tokens
    res_0["n_rollouts"] = len(comp_0)
    res_0["solve_3x360_strict"] = res_3only["is_correct"] if len(comp_0) >= 3 else res_0["is_correct"]
    res_0["tokens_3x360_strict"] = toks_3only if len(comp_0) >= 3 else led_0.spent_tokens
    res_0["elapsed_s"] = round(time.monotonic() - t_a0, 3)
    out_arms["Arm0_Uncontrolled"] = res_0

    # -----------------------------------------------------------------------
    # Arm 1: Frozen Model -> Static 8-Weight Rule Baseline [P5] (Wave 6B Assay 3B Paradigm)
    # -----------------------------------------------------------------------
    t_a1 = time.monotonic()
    led_1 = TokenBudgetLedger(max_tokens=budget_tokens)
    comp_1: list[tuple[float, str, BranchState]] = []
    n_aborted_1 = 0
    b_idx = 0
    while led_1.remaining >= 64 and b_idx < 7:
        br = _new_root_branch(b_idx, 0.70, 0.92, DEFAULT_STD_MAX_TOKENS, arm_salt=20)
        checked_prefix = False
        while not br.finished and not br.aborted and led_1.can_spend(1):
            st = _advance_branch_until_step_or_end(
                model, tokenizer, tap_l22, br, h_goal_np, led_1, eos_ids, capture_l22_step=True
            )
            if st == "step" and not checked_prefix and len(br.steps_text) >= 4:
                checked_prefix = True
                kin = compute_live_step_kinematics(
                    h_goal_np,
                    np.stack(br.H_steps_list, axis=0),
                    np.array(br.sent_ents, dtype=np.float32),
                    np.array(br.sent_lps, dtype=np.float32),
                    problem["prompt"],
                    br.steps_text,
                    cal,
                )
                br.last_kin = kin
                # Wave 6B Assay 3B rule: abort at fixed mid-prefix if P5 < tau_p5_abort and budget fits next try
                if kin.p5_score < cal.tau_p5_abort and (len(comp_1) > 0 or led_1.remaining >= 220):
                    br.aborted = True
                    n_aborted_1 += 1
                    break
        if not br.aborted and len(br.gen_tokens) > 0:
            txt = tokenizer.decode(br.gen_tokens)
            if len(br.H_steps_list) >= 2:
                kin_end = compute_live_step_kinematics(
                    h_goal_np,
                    np.stack(br.H_steps_list, axis=0),
                    np.array(br.sent_ents, dtype=np.float32),
                    np.array(br.sent_lps, dtype=np.float32),
                    problem["prompt"],
                    br.steps_text,
                    cal,
                )
                p5_final = kin_end.p5_score
            else:
                p5_final = 0.0
            comp_1.append((p5_final, txt, br))
        b_idx += 1

    res_1 = _select_final_answer(comp_1, expected)
    res_1["tokens_spent"] = led_1.spent_tokens
    res_1["n_completed"] = len(comp_1)
    res_1["n_aborted_prefixes"] = n_aborted_1
    res_1["elapsed_s"] = round(time.monotonic() - t_a1, 3)
    out_arms["Arm1_Static_P5_Rule"] = res_1

    # -----------------------------------------------------------------------
    # Arm 2: Live Scalar Confidence Baseline [P2] (Online Step LogProb Early-Abort + Restart + 640 Ext)
    # -----------------------------------------------------------------------
    t_a2 = time.monotonic()
    led_2 = TokenBudgetLedger(max_tokens=budget_tokens)
    comp_2: list[tuple[float, str, BranchState]] = []
    n_aborted_2 = 0
    b_idx = 0
    while led_2.remaining >= 64 and b_idx < 7:
        temp_b = 0.70 if b_idx < 2 else (0.82 if b_idx % 2 == 0 else 0.62)
        br = _new_root_branch(b_idx, temp_b, 0.92, DEFAULT_STD_MAX_TOKENS, arm_salt=30)
        while not br.finished and not br.aborted and led_2.can_spend(1):
            st = _advance_branch_until_step_or_end(
                model, tokenizer, tap_l22, br, h_goal_np, led_2, eos_ids, capture_l22_step=False
            )
            k_st = len(br.steps_text)
            if st == "step" and 3 <= k_st <= 6:
                mean_lp = float(np.mean(br.sent_lps))
                mean_ent = float(np.mean(br.sent_ents))
                rep = compute_trigram_repeat_rate("\n".join(br.steps_text))
                p2_sc = float(
                    (mean_lp - cal.p2_lp_mu) / cal.p2_lp_sd
                    - 0.65 * ((mean_ent - cal.p2_ent_mu) / cal.p2_ent_sd)
                    - 2.25 * rep
                )
                if p2_sc < cal.tau_p2_stall and (len(comp_2) > 0 or led_2.remaining >= 220):
                    br.aborted = True
                    n_aborted_2 += 1
                    break
                # Give Arm 2 the exact same 640-token horizon extension privilege when confidence rises!
                if p2_sc > cal.tau_p2_stall + 0.45 and br.max_branch_tokens < DEFAULT_EXT_MAX_TOKENS:
                    br.max_branch_tokens = DEFAULT_EXT_MAX_TOKENS
        if not br.aborted and len(br.gen_tokens) > 0:
            txt = tokenizer.decode(br.gen_tokens)
            mean_lp = float(np.mean(br.sent_lps)) if br.sent_lps else -1.5
            mean_ent = float(np.mean(br.sent_ents)) if br.sent_ents else 1.5
            rep = compute_trigram_repeat_rate("\n".join(br.steps_text))
            p2_final = float(
                (mean_lp - cal.p2_lp_mu) / cal.p2_lp_sd
                - 0.65 * ((mean_ent - cal.p2_ent_mu) / cal.p2_ent_sd)
                - 2.25 * rep
            )
            comp_2.append((p2_final, txt, br))
        b_idx += 1

    res_2 = _select_final_answer(comp_2, expected)
    res_2["tokens_spent"] = led_2.spent_tokens
    res_2["n_completed"] = len(comp_2)
    res_2["n_aborted_prefixes"] = n_aborted_2
    res_2["elapsed_s"] = round(time.monotonic() - t_a2, 3)
    out_arms["Arm2_Live_Scalar_P2"] = res_2

    # -----------------------------------------------------------------------
    # Helper for Arm 3a (Pure Live-GeoKV) and Arm 3b (Live-GeoKV + L22 Epistemic Micro-Check)
    # -----------------------------------------------------------------------
    def _run_live_geokv_arm(*, enable_micro_check: bool, arm_salt: int) -> dict[str, Any]:
        t_start = time.monotonic()
        led = TokenBudgetLedger(max_tokens=budget_tokens)
        active: list[BranchState] = [
            _new_root_branch(0, 0.65, 0.92, DEFAULT_STD_MAX_TOKENS, arm_salt=arm_salt),
            _new_root_branch(1, 0.78, 0.94, DEFAULT_STD_MAX_TOKENS, arm_salt=arm_salt),
        ]
        # Give branch 1 an initial subtle SO(4) coordinate separation so the 2 initial branches don't duplicate!
        _, dR_init = build_so4_coordinate_kick(cal.U_4, t_frac=0.12, branch_slot=0)
        active[1].so4_kick_delta_R4 = dR_init
        active[1].so4_kick_left = 5

        snapshots: list[SnapshotNode] = []
        completed: list[tuple[float, str, BranchState]] = []
        next_bid = 2
        n_pruned = 0
        n_forks = 0
        tot_checks = 0
        tot_caught = 0
        tot_ent_checks = 0
        tot_ent_caught = 0

        while led.remaining >= 16:
            live = [b for b in active if not b.finished and not b.aborted]
            if not live:
                if led.remaining >= 140 and next_bid < 7:
                    # Spawn another branch (from best snapshot if positive velocity, else fresh root with SO(4) kick)
                    best_snaps = [s for s in snapshots if s.fork_count < 2 and s.velocity > cal.tau_vel_stall + 0.15]
                    if best_snaps:
                        best_s = max(best_snaps, key=lambda s: s.velocity)
                        best_s.fork_count += 1
                        rng_f = np.random.default_rng(base_seed + prob_hash * 31 + arm_salt * 997 + next_bid * 131)
                        _, dR = build_so4_coordinate_kick(cal.U_4, t_frac=0.15, branch_slot=next_bid)
                        fork_br = BranchState(
                            branch_id=next_bid,
                            caches=_clone_cache_list(best_s.caches),
                            next_tok_id=best_s.next_tok_id,
                            next_tok_lp=best_s.next_tok_lp,
                            next_tok_ent=best_s.next_tok_ent,
                            rng=rng_f,
                            temperature=0.76,
                            top_p=0.93,
                            max_branch_tokens=DEFAULT_EXT_MAX_TOKENS if n_pruned > 0 else DEFAULT_STD_MAX_TOKENS,
                            gen_tokens=list(best_s.gen_tokens),
                            steps_text=list(best_s.steps_text),
                            H_steps_list=[x.copy() for x in best_s.H_steps_list],
                            sent_lps=list(best_s.sent_lps),
                            sent_ents=list(best_s.sent_ents),
                            so4_kick_delta_R4=dR,
                            so4_kick_left=6,
                        )
                        active.append(fork_br)
                        n_forks += 1
                        next_bid += 1
                        continue
                    else:
                        _, dR = build_so4_coordinate_kick(cal.U_4, t_frac=0.15, branch_slot=next_bid)
                        root_br = _new_root_branch(
                            next_bid,
                            0.74,
                            0.93,
                            DEFAULT_EXT_MAX_TOKENS if n_pruned > 0 else DEFAULT_STD_MAX_TOKENS,
                            arm_salt=arm_salt,
                        )
                        root_br.so4_kick_delta_R4 = dR
                        root_br.so4_kick_left = 6
                        active.append(root_br)
                        n_forks += 1
                        next_bid += 1
                        continue
                break

            # Advance each live branch by one reasoning step in round-robin order
            for br in live:
                if not led.can_spend(1):
                    br.finished = True
                    break
                st = _advance_branch_until_step_or_end(
                    model, tokenizer, tap_l22, br, h_goal_np, led, eos_ids, capture_l22_step=True
                )
                k_st = len(br.steps_text)
                if st == "step" and k_st >= 2:
                    kin = compute_live_step_kinematics(
                        h_goal_np,
                        np.stack(br.H_steps_list, axis=0),
                        np.array(br.sent_ents, dtype=np.float32),
                        np.array(br.sent_lps, dtype=np.float32),
                        problem["prompt"],
                        br.steps_text,
                        cal,
                    )
                    br.last_kin = kin

                    # Optional Arm 3b: L22 curvature-triggered < 0.2 ms arithmetic micro-check
                    last_step_txt = br.steps_text[-1]
                    last_step_ent = float(br.sent_ents[-1])
                    # Counterfactual telemetry for token-entropy trigger precision comparison (Kill Criterion #2)
                    if last_step_ent > cal.tau_ent_cliff and "=" in last_step_txt:
                        ent_chks = check_step_arithmetic_equalities(last_step_txt)
                        if ent_chks:
                            br.ent_would_trigger_checks += 1
                            if any(not c.is_valid for c in ent_chks):
                                br.ent_would_catch += 1

                    if enable_micro_check and kin.curvature_kappa > cal.tau_kappa_cliff and "=" in last_step_txt:
                        chks = check_step_arithmetic_equalities(last_step_txt)
                        if chks:
                            br.micro_checks_run += 1
                            bad_chks = [c for c in chks if not c.is_valid]
                            if bad_chks:
                                br.micro_checks_caught += 1
                                c0 = bad_chks[0]
                                note = f" [Check: {c0.lhs_expr} = {c0.true_lhs_str}, backtrack] "
                                _inject_micro_check_note_mlx(model, tokenizer, tap_l22, br, note, led)

                    # Save high-velocity ancestor KV snapshot (cap total snapshots <= 4 for tiny RAM)
                    if 2 <= k_st <= 5 and kin.velocity_2step > cal.tau_vel_stall + 0.20 and len(snapshots) < 4:
                        snapshots.append(
                            SnapshotNode(
                                step_idx=k_st,
                                velocity=kin.velocity_2step,
                                caches=_clone_cache_list(br.caches),
                                next_tok_id=br.next_tok_id,
                                next_tok_lp=br.next_tok_lp,
                                next_tok_ent=br.next_tok_ent,
                                gen_tokens=list(br.gen_tokens),
                                steps_text=list(br.steps_text),
                                H_steps_list=[x.copy() for x in br.H_steps_list],
                                sent_lps=list(br.sent_lps),
                                sent_ents=list(br.sent_ents),
                            )
                        )

                    # Prune & Fork when 2-step geometric velocity stalls (after step >= 3)
                    if 3 <= k_st <= 7 and kin.velocity_2step < cal.tau_vel_stall:
                        other_alive = any(
                            (ob is not br and not ob.finished and not ob.aborted) for ob in active
                        )
                        if other_alive or len(completed) > 0 or led.remaining >= 220:
                            br.aborted = True
                            n_pruned += 1
                            # Reallocate saved horizon to surviving rising-velocity branches (up to 640 tokens!)
                            for ob in active:
                                if ob is not br and not ob.finished and not ob.aborted:
                                    ob.max_branch_tokens = DEFAULT_EXT_MAX_TOKENS
                            # Fork a sibling from highest-velocity snapshot if fewer than 2 active branches remain
                            still_live = [ob for ob in active if not ob.finished and not ob.aborted]
                            if len(still_live) < 2 and led.remaining >= 180 and next_bid < 6:
                                cands_s = [s for s in snapshots if s.fork_count < 2]
                                if cands_s:
                                    best_s = max(cands_s, key=lambda s: s.velocity)
                                    best_s.fork_count += 1
                                    rng_f = np.random.default_rng(
                                        base_seed + prob_hash * 31 + arm_salt * 997 + next_bid * 131
                                    )
                                    _, dR = build_so4_coordinate_kick(cal.U_4, t_frac=0.15, branch_slot=next_bid)
                                    active.append(
                                        BranchState(
                                            branch_id=next_bid,
                                            caches=_clone_cache_list(best_s.caches),
                                            next_tok_id=best_s.next_tok_id,
                                            next_tok_lp=best_s.next_tok_lp,
                                            next_tok_ent=best_s.next_tok_ent,
                                            rng=rng_f,
                                            temperature=0.76,
                                            top_p=0.93,
                                            max_branch_tokens=DEFAULT_EXT_MAX_TOKENS,
                                            gen_tokens=list(best_s.gen_tokens),
                                            steps_text=list(best_s.steps_text),
                                            H_steps_list=[x.copy() for x in best_s.H_steps_list],
                                            sent_lps=list(best_s.sent_lps),
                                            sent_ents=list(best_s.sent_ents),
                                            so4_kick_delta_R4=dR,
                                            so4_kick_left=6,
                                        )
                                    )
                                    n_forks += 1
                                    next_bid += 1
                            continue

                    # Dynamic horizon extension for rising-velocity trajectories even before a sibling prunes
                    if k_st >= 5 and kin.velocity_2step > cal.tau_vel_stall + 0.35:
                        br.max_branch_tokens = DEFAULT_EXT_MAX_TOKENS

                if br.finished and not br.aborted and len(br.gen_tokens) > 0:
                    txt = tokenizer.decode(br.gen_tokens)
                    sc_final = br.last_kin.velocity_2step if br.last_kin is not None else 0.0
                    # Bonus weight if branch contains a cleanly extracted final answer and zero unfixed arithmetic errors
                    steps_seg = _segment_lines_for_arith_audit(txt)
                    has_bad, _ = trace_has_corrupted_arithmetic(steps_seg)
                    if enable_micro_check and has_bad:
                        sc_final -= 1.25
                    completed.append((sc_final, txt, br))

        for br in active:
            tot_checks += br.micro_checks_run
            tot_caught += br.micro_checks_caught
            tot_ent_checks += br.ent_would_trigger_checks
            tot_ent_caught += br.ent_would_catch
            if not br.aborted and len(br.gen_tokens) > 0 and all(br is not cb[2] for cb in completed):
                txt = tokenizer.decode(br.gen_tokens)
                sc_final = br.last_kin.velocity_2step if br.last_kin is not None else -0.5
                completed.append((sc_final, txt, br))

        res = _select_final_answer(completed, expected)
        res["tokens_spent"] = led.spent_tokens
        res["injected_check_tokens"] = led.injected_check_tokens
        res["n_completed"] = len(completed)
        res["n_pruned_branches"] = n_pruned
        res["n_so4_forks"] = n_forks
        res["micro_checks_run"] = tot_checks
        res["micro_checks_caught"] = tot_caught
        res["ent_trigger_checks"] = tot_ent_checks
        res["ent_trigger_caught"] = tot_ent_caught
        res["elapsed_s"] = round(time.monotonic() - t_start, 3)
        return res

    out_arms["Arm3a_Live_GeoKV_Pure"] = _run_live_geokv_arm(enable_micro_check=False, arm_salt=40)
    out_arms["Arm3b_Live_GeoKV_MicroCheck"] = _run_live_geokv_arm(enable_micro_check=True, arm_salt=50)

    # Verify hard token cap across every single arm!
    for arm_k, arm_v in out_arms.items():
        if int(arm_v["tokens_spent"]) > int(budget_tokens):
            raise AssertionError(f"{arm_k} exceeded token cap: {arm_v['tokens_spent']} > {budget_tokens}")

    return {
        "problem_id": problem["problem_id"],
        "domain": problem["domain"],
        "split": problem["split"],
        "expected": expected,
        "arms": out_arms,
    }


# ---------------------------------------------------------------------------
# 7. Exact Paired Statistical Summary & Pre-Committed Kill Criteria Evaluator
# ---------------------------------------------------------------------------


def _exact_mcnemar(wins_a: np.ndarray, wins_b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(wins_a, dtype=np.int64)
    b = np.asarray(wins_b, dtype=np.int64)
    n_a_only = int(np.sum((a == 1) & (b == 0)))
    n_b_only = int(np.sum((a == 0) & (b == 1)))
    diff_pp = round(float(np.mean(a) - np.mean(b)) * 100.0, 2)
    p_two = float(binomtest(n_a_only, n_a_only + n_b_only, 0.5, alternative="two-sided").pvalue) if (n_a_only + n_b_only) > 0 else 1.0
    p_one = float(binomtest(n_a_only, n_a_only + n_b_only, 0.5, alternative="greater").pvalue) if (n_a_only + n_b_only) > 0 else 1.0
    return {
        "delta_pp": diff_pp,
        "net_problems": int(np.sum(a) - np.sum(b)),
        "discordant_a_wins": n_a_only,
        "discordant_b_wins": n_b_only,
        "mcnemar_p_one_sided": float(f"{p_one:.4e}"),
        "mcnemar_p_two_sided": float(f"{p_two:.4e}"),
    }


def evaluate_kill_criteria(problem_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate all pre-committed observable metrics and kill criteria with zero post-hoc softening."""
    arm_keys = (
        "Arm0_Uncontrolled",
        "Arm1_Static_P5_Rule",
        "Arm2_Live_Scalar_P2",
        "Arm3a_Live_GeoKV_Pure",
        "Arm3b_Live_GeoKV_MicroCheck",
    )
    n_prob = len(problem_results)
    assert n_prob > 0

    arm_summary: dict[str, Any] = {}
    solves: dict[str, np.ndarray] = {}

    for ak in arm_keys:
        arr_ok = np.array([int(pr["arms"][ak]["is_correct"]) for pr in problem_results], dtype=np.int64)
        arr_tok = np.array([int(pr["arms"][ak]["tokens_spent"]) for pr in problem_results], dtype=np.float64)
        arr_ext = np.array(
            [int(bool(pr["arms"][ak].get("used_extended_horizon", False)) and int(pr["arms"][ak]["is_correct"]) == 1) for pr in problem_results],
            dtype=np.int64,
        )
        arr_snd = np.array(
            [int(bool(pr["arms"][ak].get("winning_trace_sound", False)) and int(pr["arms"][ak]["is_correct"]) == 1) for pr in problem_results],
            dtype=np.int64,
        )
        arr_el = np.array([float(pr["arms"][ak]["elapsed_s"]) for pr in problem_results], dtype=np.float64)
        solves[ak] = arr_ok
        n_solved = int(np.sum(arr_ok))
        arm_summary[ak] = {
            "n_problems": n_prob,
            "n_solved": n_solved,
            "solve_rate_pct": round(100.0 * n_solved / n_prob, 2),
            "sound_solved": int(np.sum(arr_snd)),
            "sound_solve_rate_pct": round(100.0 * float(np.sum(arr_snd)) / n_prob, 2),
            "soundness_among_solved_pct": round(100.0 * float(np.sum(arr_snd)) / max(1, n_solved), 2),
            "horizon_cliff_rescues": int(np.sum(arr_ext)),
            "horizon_cliff_rescue_pct": round(100.0 * float(np.sum(arr_ext)) / n_prob, 2),
            "mean_tokens_spent": round(float(np.mean(arr_tok)), 1),
            "max_tokens_spent": int(np.max(arr_tok)),
            "total_tokens_spent": int(np.sum(arr_tok)),
            "mean_elapsed_s": round(float(np.mean(arr_el)), 3),
        }

    # Per-domain breakdown
    domains = sorted({pr["domain"] for pr in problem_results})
    per_domain: dict[str, dict[str, float]] = {}
    for dm in domains:
        sub = [pr for pr in problem_results if pr["domain"] == dm]
        per_domain[dm] = {
            ak: round(100.0 * sum(int(x["arms"][ak]["is_correct"]) for x in sub) / len(sub), 2)
            for ak in arm_keys
        }

    # Slow-burn over-pruning check: fraction of Arm 0 wins lost by Arm 3a
    a0_wins = int(np.sum(solves["Arm0_Uncontrolled"]))
    a0_lost_by_3a = int(np.sum((solves["Arm0_Uncontrolled"] == 1) & (solves["Arm3a_Live_GeoKV_Pure"] == 0)))
    slow_burn_loss_frac = float(a0_lost_by_3a) / float(max(1, a0_wins))

    # Micro-check precision lift: Arm 3b L22 curvature trigger vs matched-quantile token-entropy trigger
    tot_k_checks = sum(int(pr["arms"]["Arm3b_Live_GeoKV_MicroCheck"]["micro_checks_run"]) for pr in problem_results)
    tot_k_caught = sum(int(pr["arms"]["Arm3b_Live_GeoKV_MicroCheck"]["micro_checks_caught"]) for pr in problem_results)
    tot_e_checks = sum(int(pr["arms"]["Arm3b_Live_GeoKV_MicroCheck"]["ent_trigger_checks"]) for pr in problem_results)
    tot_e_caught = sum(int(pr["arms"]["Arm3b_Live_GeoKV_MicroCheck"]["ent_trigger_caught"]) for pr in problem_results)

    prec_kappa = float(tot_k_caught) / float(max(1, tot_k_checks))
    prec_ent = float(tot_e_caught) / float(max(1, tot_e_checks))
    precision_lift_ratio = (prec_kappa / prec_ent) if prec_ent > 1e-9 else (2.0 if prec_kappa > 0 else 1.0)

    duels = {
        "Arm3a_vs_Arm1_StaticP5": _exact_mcnemar(solves["Arm3a_Live_GeoKV_Pure"], solves["Arm1_Static_P5_Rule"]),
        "Arm3a_vs_Arm2_LiveP2": _exact_mcnemar(solves["Arm3a_Live_GeoKV_Pure"], solves["Arm2_Live_Scalar_P2"]),
        "Arm3a_vs_Arm0_Uncontrolled": _exact_mcnemar(solves["Arm3a_Live_GeoKV_Pure"], solves["Arm0_Uncontrolled"]),
        "Arm3b_vs_Arm1_StaticP5": _exact_mcnemar(solves["Arm3b_Live_GeoKV_MicroCheck"], solves["Arm1_Static_P5_Rule"]),
        "Arm3b_vs_Arm2_LiveP2": _exact_mcnemar(solves["Arm3b_Live_GeoKV_MicroCheck"], solves["Arm2_Live_Scalar_P2"]),
        "Arm3b_vs_Arm3a_PureGeoKV": _exact_mcnemar(solves["Arm3b_Live_GeoKV_MicroCheck"], solves["Arm3a_Live_GeoKV_Pure"]),
        "Arm2_vs_Arm1_StaticP5": _exact_mcnemar(solves["Arm2_Live_Scalar_P2"], solves["Arm1_Static_P5_Rule"]),
    }

    # Exact pre-registered Kill Criterion #1 (Arm 3a Pure Live-GeoKV):
    # Must beat BOTH Arm 1 (+10.0 pp / +3 problems) AND Arm 2 (+10.0 pp / +3 problems) AND slow_burn_loss_frac <= 0.15
    c1_beats_arm1 = duels["Arm3a_vs_Arm1_StaticP5"]["net_problems"] >= 3
    c1_beats_arm2 = duels["Arm3a_vs_Arm2_LiveP2"]["net_problems"] >= 3
    c1_slow_burn_ok = slow_burn_loss_frac <= 0.15
    arm3a_survives = bool(c1_beats_arm1 and c1_beats_arm2 and c1_slow_burn_ok)

    # Exact pre-registered Kill Criterion #2 (Arm 3b Epistemic Micro-Verification):
    # Precision lift >= 1.5x over token-entropy trigger AND >= +6.7 pp (+2 problems) over Arm 1
    c2_prec_ok = precision_lift_ratio >= 1.50
    c2_lift_arm1_ok = duels["Arm3b_vs_Arm1_StaticP5"]["net_problems"] >= 2
    arm3b_survives = bool(c2_prec_ok and c2_lift_arm1_ok)

    if arm3a_survives and arm3b_survives:
        overall_verdict = "PROMOTED_LIVE_GEOKV_AND_MICROVERIFIER"
    elif arm3a_survives:
        overall_verdict = "PROMOTED_PURE_LIVE_GEOKV_KILL_MICROVERIFIER"
    elif arm3b_survives:
        overall_verdict = "KILL_PURE_GEOKV_PROMOTE_MICROVERIFIER_ONLY"
    else:
        overall_verdict = "FALSIFIED_KILL_CRITERION_TRIGGERED"

    return {
        "arm_summary": arm_summary,
        "per_domain_solve_pct": per_domain,
        "paired_duels": duels,
        "micro_check_telemetry": {
            "kappa_trigger_checks": tot_k_checks,
            "kappa_trigger_caught_false_eq": tot_k_caught,
            "kappa_trigger_precision": round(prec_kappa, 4),
            "entropy_trigger_checks": tot_e_checks,
            "entropy_trigger_caught_false_eq": tot_e_caught,
            "entropy_trigger_precision": round(prec_ent, 4),
            "precision_lift_over_entropy": round(precision_lift_ratio, 3),
        },
        "kill_criteria_audit": {
            "arm3a_pure_geokv": {
                "beats_arm1_by_10pp_3probs": c1_beats_arm1,
                "beats_arm2_by_10pp_3probs": c1_beats_arm2,
                "slow_burn_arm0_loss_frac": round(slow_burn_loss_frac, 4),
                "slow_burn_loss_le_15pct": c1_slow_burn_ok,
                "survives": arm3a_survives,
                "verdict": "SURVIVES_GO" if arm3a_survives else "KILLED",
            },
            "arm3b_epistemic_microcheck": {
                "precision_lift_ge_1p5x": c2_prec_ok,
                "beats_arm1_by_6p7pp_2probs": c2_lift_arm1_ok,
                "survives": arm3b_survives,
                "verdict": "SURVIVES_GO" if arm3b_survives else "KILLED",
            },
            "overall_verdict": overall_verdict,
        },
    }
