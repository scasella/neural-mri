"""ZERO-DEPENDENCY Standalone Multi-Turn Trajectory Biomarker Guardrail.

STRICT ISOLATION GUARANTEE:
  - Imports ONLY Python standard library (`ast`, `json`, `math`, `pathlib`, `time`, `typing`)
    plus pure-stdlib `atomic_trace` and `relational_grammar`.
  - ZERO `torch`, ZERO `numpy`, ZERO `scipy`, ZERO `sklearn`.
  - Executes all locked peel coordinates (both Source-A relational grammar and AST-sandboxed
    Source-B blind Qwen3-4B synthesized Python functions), applies the locked manifold-stretch
    kappa_p(x) sigmoid/hinge kink basis + pairwise kink conjunctions, and emits failure risk
    probabilities in < 150 us/trajectory (> 6,500 trajectories/sec).
"""

from __future__ import annotations

import ast
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

from neural_mri.traj_distill.atomic_trace import parse_atomic_trace
from neural_mri.traj_distill.relational_grammar import evaluate_grammar_coord

# Duplicate minimal AST sandbox locally so this module NEVER imports blind_pole_synth (which imports numpy!)
_SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "float": float,
    "int": int,
    "bool": bool,
    "set": set,
    "frozenset": frozenset,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "any": any,
    "all": all,
    "sorted": sorted,
    "reversed": reversed,
    "pow": pow,
    "log": math.log,
    "exp": math.exp,
    "sqrt": math.sqrt,
}
_SAFE_METHODS: frozenset[str] = frozenset(
    {
        "get",
        "keys",
        "values",
        "items",
        "union",
        "intersection",
        "difference",
        "symmetric_difference",
        "update",
        "add",
        "append",
        "extend",
        "count",
        "lower",
        "startswith",
        "endswith",
        "split",
    }
)
_FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFor,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Raise,
    ast.Try,
    ast.Delete,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.Lambda,
    ast.While,
)


def compile_sandboxed_coord(code: str) -> Callable[[set[str], list[dict[str, Any]]], float]:
    """Compile a verified pure-stdlib Python coordinate function inside a strict AST sandbox."""
    tree = ast.parse(code.strip())
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Synthesized coordinate must be a single FunctionDef")
    fdef = tree.body[0]
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise ValueError(f"Disallowed AST node: {type(node).__name__}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in _SAFE_METHODS:
                raise ValueError(f"Disallowed attribute: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Disallowed dunder: {node.id}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in _SAFE_BUILTINS:
                raise ValueError(f"Disallowed call: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr not in _SAFE_METHODS:
                raise ValueError(f"Disallowed method: {node.func.attr}")

    ns: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS)}
    exec(compile(tree, filename=f"<guard:{fdef.name}>", mode="exec"), ns, ns)
    raw_fn = ns[fdef.name]

    def _wrapped(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
        try:
            v = float(raw_fn(goal_syms, turns))
            return v if math.isfinite(v) else 0.0
        except Exception:
            return 0.0

    return _wrapped


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


class CompiledTrajGuard:
    """Zero-dependency compiled trajectory biomarker guardrail."""

    def __init__(self, rule_dict: dict[str, Any]):
        self.rule = rule_dict
        self.intercept = float(rule_dict["intercept"])
        self.threshold = float(rule_dict.get("operating_threshold", 0.5))
        self.peels: list[dict[str, Any]] = list(rule_dict["peels"])
        self.terms: list[dict[str, Any]] = list(rule_dict["terms"])

        # Pre-bind fast coordinate evaluators per peel
        self._coord_fns: dict[int, Callable[[set[str], list[dict[str, Any]]], float]] = {}
        self._peel_meta: dict[int, dict[str, Any]] = {}
        for p in self.peels:
            step = int(p["step"])
            self._peel_meta[step] = p
            if p["source"] == "source_b_qwen_synth":
                self._coord_fns[step] = compile_sandboxed_coord(str(p["code"]))
            else:
                cname = str(p["coord_name"])
                self._coord_fns[step] = (
                    lambda gs, tns, _cn=cname: evaluate_grammar_coord(_cn, gs, tns)
                )

        # Identify strictly active peel steps referenced by self.terms for zero-waste fast scoring
        active_steps: set[int] = set()
        for term in self.terms:
            if term["kind"] == "interaction":
                active_steps.add(int(term["peel_a"]))
                active_steps.add(int(term["peel_b"]))
            elif term.get("peel") is not None:
                active_steps.add(int(term["peel"]))
        self._active_steps: tuple[int, ...] = tuple(sorted(active_steps))

        # Auto-detect the exact set of atomic fields referenced by active peels for maximum throughput
        needed: set[str] = set()
        for p in self.peels:
            if int(p["step"]) not in active_steps:
                continue
            if p["source"] == "source_b_qwen_synth":
                code_s = str(p.get("code") or "")
                for fld in ("goal_syms", "thought_syms", "act_syms", "target_paths", "obs_syms", "obs_diag_syms"):
                    if fld in code_s:
                        needed.add(fld)
            else:
                cn = str(p["coord_name"])
                if "goal" in cn:
                    needed.add("goal_syms")
                if "th_" in cn or "_th" in cn or "thought" in cn or "mutate_target_goal" in cn:
                    needed.add("thought_syms")
                if "act_" in cn or "act_syms" in cn or "mutate_target_goal" in cn or "post_err_diag_to_next_act" in cn:
                    needed.add("act_syms")
                if "path" in cn:
                    needed.add("target_paths")
                if "_obs" in cn or "obs_" in cn:
                    if "diag" in cn:
                        needed.add("obs_diag_syms")
                    else:
                        needed.add("obs_syms")
                if "diag" in cn:
                    needed.add("obs_diag_syms")
        self._needed_fields: frozenset[str] = frozenset(needed)

    def _compute_peel_basis(
        self,
        goal_syms: set[str],
        turns: list[dict[str, Any]],
        *,
        active_only: bool = False,
    ) -> tuple[dict[int, float], dict[str, float]]:
        raw_x: dict[int, float] = {}
        basis: dict[str, float] = {}
        steps_iter = self._active_steps if active_only else tuple(self._coord_fns.keys())
        for step in steps_iter:
            fn = self._coord_fns[step]
            pm = self._peel_meta[step]
            x_val = float(fn(goal_syms, turns))
            raw_x[step] = x_val
            x_star = float(pm["x_star"])
            delta = max(float(pm["delta"]), 1e-6)
            iqr = max(float(pm["iqr"]), 1e-6)
            sgn = float(pm["sign"])
            sig = _sigmoid((x_val - x_star) / delta)
            hinge = max(0.0, sgn * (x_val - x_star) / iqr)
            basis[f"p{step}_sig"] = sig
            basis[f"p{step}_hinge"] = hinge
        return raw_x, basis

    def score_parsed(
        self,
        goal_syms: set[str],
        turns: list[dict[str, Any]],
        *,
        include_details: bool = False,
    ) -> dict[str, Any]:
        raw_x, basis = self._compute_peel_basis(
            goal_syms, turns, active_only=(not include_details)
        )
        logit = self.intercept
        contribs: list[dict[str, Any]] = []
        for term in self.terms:
            kind = term["kind"]
            w = float(term["weight"])
            if kind == "interaction":
                p_a = int(term["peel_a"])
                p_b = int(term["peel_b"])
                b_val = basis[f"p{p_a}_sig"] * basis[f"p{p_b}_sig"]
            else:
                b_val = basis[term["basis_key"]]
            c = w * b_val
            logit += c
            if include_details:
                contribs.append(
                    {
                        "name": term["name"],
                        "kind": kind,
                        "peel": term.get("peel"),
                        "basis_value": round(b_val, 5),
                        "weight": round(w, 5),
                        "contribution": round(c, 5),
                    }
                )
        prob = _sigmoid(logit)
        if not include_details:
            return {"risk_prob": prob, "logit": logit, "flagged": prob >= self.threshold}

        contribs.sort(key=lambda r: abs(r["contribution"]), reverse=True)
        return {
            "risk_prob": round(prob, 5),
            "logit": round(logit, 5),
            "flagged": bool(prob >= self.threshold),
            "threshold": round(self.threshold, 5),
            "peel_coords": {
                str(step): {
                    "coord_name": self._peel_meta[step]["coord_name"],
                    "source": self._peel_meta[step]["source"],
                    "value": round(raw_x[step], 5),
                    "x_star": round(float(self._peel_meta[step]["x_star"]), 5),
                    "phi_sig": round(basis[f"p{step}_sig"], 5),
                    "phi_hinge": round(basis[f"p{step}_hinge"], 5),
                }
                for step in sorted(raw_x)
            },
            "contributions": contribs,
        }

    def score_trajectory(
        self,
        traj: dict[str, Any],
        *,
        max_turns_prefix: int | None = None,
        include_details: bool = False,
        fast_mode: bool = True,
    ) -> dict[str, Any]:
        goal_syms, turns = parse_atomic_trace(
            traj,
            max_turns_prefix=max_turns_prefix,
            fast_mode=fast_mode,
            needed_fields=self._needed_fields if fast_mode else None,
        )
        return self.score_parsed(goal_syms, turns, include_details=include_details)

    def score_trajectory_prefix_curve(self, traj: dict[str, Any]) -> list[dict[str, Any]]:
        """Score a trajectory turn-by-turn (t = 1..T) for live Trajectory Inspector visualization."""
        raw_turns = traj.get("turns") or []
        T = len(raw_turns)
        curve: list[dict[str, Any]] = []
        for t in range(1, T + 1):
            res = self.score_trajectory(traj, max_turns_prefix=t, include_details=True, fast_mode=False)
            tn = raw_turns[t - 1]
            curve.append(
                {
                    "turn": t,
                    "norm_pos": round(t / max(T, 1), 4),
                    "act_op": tn.get("act_op", "other"),
                    "has_diag_err": int(tn.get("has_diag_err", 0)),
                    "action_preview": str(tn.get("action") or "")[:120],
                    "obs_preview": str(tn.get("obs") or "")[:160],
                    "thought_preview": str(tn.get("thought") or "")[:140],
                    "risk_prob": res["risk_prob"],
                    "logit": res["logit"],
                    "peel_coords": res["peel_coords"],
                    "contributions": res["contributions"],
                }
            )
        return curve


def load_distilled_traj_guard(rule_path: str | Path) -> CompiledTrajGuard:
    data = json.loads(Path(rule_path).read_text(encoding="utf-8"))
    return CompiledTrajGuard(data)


def benchmark_guard_throughput(
    guard: CompiledTrajGuard,
    trajectories: list[dict[str, Any]],
    n_repeats: int = 5,
) -> dict[str, Any]:
    """Measure pure-stdlib throughput (trajectories/sec and us/trajectory) on real trajectories."""
    if not trajectories:
        return {"n_trajectories": 0, "trajs_per_sec": 0.0, "us_per_traj": 0.0}
    # Warmup once
    for tr in trajectories[: min(10, len(trajectories))]:
        guard.score_trajectory(tr, fast_mode=True)

    t0 = time.perf_counter()
    probs: list[float] = []
    for rep in range(max(1, int(n_repeats))):
        for tr in trajectories:
            res = guard.score_trajectory(tr, fast_mode=True)
            if rep == 0:
                probs.append(float(res["risk_prob"]))
    elapsed = time.perf_counter() - t0
    total_evals = len(trajectories) * max(1, int(n_repeats))
    tps = total_evals / max(elapsed, 1e-9)
    us = elapsed / total_evals * 1e6
    return {
        "n_trajectories": len(trajectories),
        "n_repeats": max(1, int(n_repeats)),
        "total_evals": total_evals,
        "elapsed_seconds": round(elapsed, 5),
        "trajs_per_sec": round(tps, 1),
        "us_per_traj": round(us, 2),
        "probs": probs,
    }


def scan_jsonl_file(
    guard: CompiledTrajGuard,
    path: str | Path,
) -> list[dict[str, Any]]:
    """Scan a JSONL trajectory file and return risk reports sorted by highest risk first."""
    p = Path(path)
    results: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            tr = json.loads(s)
            scored = guard.score_trajectory(tr, include_details=True, fast_mode=True)
            results.append(
                {
                    "index": idx,
                    "traj_id": tr.get("traj_id", f"row_{idx}"),
                    "repo": tr.get("repo", "unknown"),
                    "n_turns": len(tr.get("turns") or []),
                    "risk_prob": scored["risk_prob"],
                    "flagged": scored["flagged"],
                    "top_term": scored["contributions"][0]["name"] if scored["contributions"] else "",
                    "top_contribution": scored["contributions"][0]["contribution"] if scored["contributions"] else 0.0,
                }
            )
    results.sort(key=lambda r: r["risk_prob"], reverse=True)
    return results
