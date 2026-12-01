"""Compositional Relational Turn-Set Grammar (Source A) for Unsupervised Trajectory Discovery.

STRICT IMPORT HYGIENE: 100% pure Python stdlib ONLY (zero torch, zero numpy, zero sklearn).
STRICT ARCHITECTURAL RULE:
  - Enumerates >= 140 continuous relational trajectory functionals purely over the neutral
    atomic trace `(goal_syms, turns)` where each turn holds:
      `thought_syms`, `act_op`, `act_syms`, `target_paths`, `obs_syms`,
      `obs_diag_syms`, `has_diag_err`, `norm_pos`.
  - Contains ZERO hardcoded bug thresholds and STRICTLY EXCLUDES all 8 Baseline_Handwritten
    raw count/rate heuristics (`n_turns`, `total_tokens`, `error_turn_count`, `error_rate`,
    `exact_repeat_action_count`, `last_turn_error_flag`, `edit_turn_count`, `read_turn_count`).
"""

from __future__ import annotations

import math
from typing import Any, Callable

# Explicit architectural blocklist of Baseline_Handwritten features
FORBIDDEN_HANDWRITTEN_NAMES: frozenset[str] = frozenset(
    {
        "n_turns",
        "total_tokens",
        "error_turn_count",
        "error_rate",
        "exact_repeat_action_count",
        "last_turn_error_flag",
        "edit_turn_count",
        "read_turn_count",
    }
)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    uni = len(a) + len(b) - inter
    return inter / uni if uni > 0 else 0.0


def _contain_ab(a: set[str], b: set[str]) -> float:
    """|A cap B| / (|A| + 1)"""
    return len(a & b) / (len(a) + 1.0)


def _contain_ba(a: set[str], b: set[str]) -> float:
    """|A cap B| / (|B| + 1)"""
    return len(a & b) / (len(b) + 1.0)


def _agg_series(vals: list[float], positions: list[float], mode: str) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    if mode == "mean_all":
        return sum(vals) / n
    if mode == "late_q25":
        sub = [v for v, p in zip(vals, positions) if p > 0.75]
        return sum(sub) / len(sub) if sub else vals[-1]
    if mode == "tail2_mean":
        sub = vals[-2:] if n >= 2 else vals
        return sum(sub) / len(sub)
    if mode == "late_minus_early":
        mid = max(1, n // 2)
        early = vals[:mid]
        late = vals[mid:] if mid < n else vals
        return (sum(late) / len(late)) - (sum(early) / len(early))
    if mode == "pos2_weighted":
        wsum = 0.0
        vsum = 0.0
        for v, p in zip(vals, positions):
            w = p * p
            wsum += w
            vsum += w * v
        return vsum / wsum if wsum > 0.0 else 0.0
    if mode == "slope":
        if n < 2:
            return 0.0
        pm = sum(positions) / n
        vm = sum(vals) / n
        num = sum((p - pm) * (v - vm) for p, v in zip(positions, vals))
        den = sum((p - pm) ** 2 for p in positions)
        return num / den if den > 1e-12 else 0.0
    return sum(vals) / n


def _make_pair_fn(
    stream_a: str,
    stream_b: str,
    lag_b: int,
    op_name: str,
    agg_mode: str,
) -> Callable[[set[str], list[dict[str, Any]]], float]:
    op_fn = _jaccard if op_name == "jaccard" else (_contain_ab if op_name == "contain_ab" else _contain_ba)

    def _fn(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
        T = len(turns)
        if T == 0:
            return 0.0
        vals: list[float] = []
        pos: list[float] = []
        start = 1 if lag_b == 1 else 0
        for t in range(start, T):
            sa = goal_syms if stream_a == "goal_syms" else turns[t][stream_a]
            sb = goal_syms if stream_b == "goal_syms" else turns[t - lag_b][stream_b]
            vals.append(op_fn(sa, sb))
            pos.append(turns[t]["norm_pos"])
        return _agg_series(vals, pos, agg_mode)

    return _fn


def _make_novelty_fn(
    stream: str,
    agg_mode: str,
) -> Callable[[set[str], list[dict[str, Any]]], float]:
    def _fn(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
        T = len(turns)
        if T == 0:
            return 0.0
        seen: set[str] = set()
        vals: list[float] = []
        pos: list[float] = []
        if agg_mode == "cum_auc":
            cum_sizes: list[int] = []
            for t in range(T):
                seen.update(turns[t][stream])
                cum_sizes.append(len(seen))
            tot = cum_sizes[-1]
            if tot == 0:
                return 0.0
            return sum(c / tot for c in cum_sizes) / T

        for t in range(T):
            s = turns[t][stream]
            nov = len(s - seen) / (len(s) + 1.0)
            vals.append(nov)
            pos.append(turns[t]["norm_pos"])
            seen.update(s)
        return _agg_series(vals, pos, agg_mode)

    return _fn


# ---- Family 3: Pure Action-Phase Sequencing, Timing & Closure Dynamics ----

def _last_op_pos(turns: list[dict[str, Any]], op: str, default: float = 0.0) -> float:
    for t in range(len(turns) - 1, -1, -1):
        if turns[t]["act_op"] == op:
            return float(turns[t]["norm_pos"])
    return default


def _first_op_pos(turns: list[dict[str, Any]], op: str, default: float = 1.0) -> float:
    for t in range(len(turns)):
        if turns[t]["act_op"] == op:
            return float(turns[t]["norm_pos"])
    return default


def _mean_op_pos(turns: list[dict[str, Any]], op: str, default: float = 0.5) -> float:
    ps = [float(tn["norm_pos"]) for tn in turns if tn["act_op"] == op]
    return sum(ps) / len(ps) if ps else default


def _last_verify_minus_last_mutate_pos(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    return _last_op_pos(turns, "verify", 0.0) - _last_op_pos(turns, "mutate", 0.0)


def _last_mutate_pos(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    return _last_op_pos(turns, "mutate", 0.0)


def _first_mutate_pos(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    return _first_op_pos(turns, "mutate", 1.0)


def _mutate_pos_span(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    ps = [float(tn["norm_pos"]) for tn in turns if tn["act_op"] == "mutate"]
    return (max(ps) - min(ps)) if len(ps) >= 2 else 0.0


def _last_verify_pos(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    return _last_op_pos(turns, "verify", 0.0)


def _first_verify_pos(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    return _first_op_pos(turns, "verify", 1.0)


def _mean_verify_minus_inspect_pos(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    return _mean_op_pos(turns, "verify", 0.5) - _mean_op_pos(turns, "inspect", 0.5)


def _mean_mutate_minus_inspect_pos(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    return _mean_op_pos(turns, "mutate", 0.5) - _mean_op_pos(turns, "inspect", 0.5)


def _post_last_mutate_tail_frac(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    if T == 0:
        return 0.0
    last_m = max((i for i, tn in enumerate(turns) if tn["act_op"] == "mutate"), default=-1)
    if last_m < 0:
        return -0.25
    return (T - 1 - last_m) / float(T)


def _post_last_mutate_verify_share(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    last_m = max((i for i, tn in enumerate(turns) if tn["act_op"] == "mutate"), default=-1)
    if last_m < 0 or last_m >= T - 1:
        return 0.0
    tail = turns[last_m + 1 :]
    return sum(1 for tn in tail if tn["act_op"] == "verify") / float(len(tail))


def _post_last_mutate_clean_verify_ratio(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    last_m = max((i for i, tn in enumerate(turns) if tn["act_op"] == "mutate"), default=-1)
    if last_m < 0 or last_m >= T - 1:
        return 0.0
    tail = turns[last_m + 1 :]
    return sum(1 for tn in tail if tn["act_op"] == "verify" and tn["has_diag_err"] == 0) / float(len(tail))


def _post_last_mutate_inspect_share(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    last_m = max((i for i, tn in enumerate(turns) if tn["act_op"] == "mutate"), default=-1)
    if last_m < 0 or last_m >= T - 1:
        return 0.0
    tail = turns[last_m + 1 :]
    return sum(1 for tn in tail if tn["act_op"] == "inspect") / float(len(tail))


def _make_window_op_share(op: str, window: str) -> Callable[[set[str], list[dict[str, Any]]], float]:
    def _fn(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
        T = len(turns)
        if T == 0:
            return 0.0
        if window == "late_q25":
            sub = [tn for tn in turns if tn["norm_pos"] > 0.75] or turns[-1:]
            return sum(1 for tn in sub if tn["act_op"] == op) / float(len(sub))
        if window == "tail3":
            sub = turns[-3:]
            return sum(1 for tn in sub if tn["act_op"] == op) / float(len(sub))
        if window == "late_minus_early":
            mid = max(1, T // 2)
            early = turns[:mid]
            late = turns[mid:] if mid < T else turns
            return (
                sum(1 for tn in late if tn["act_op"] == op) / float(len(late))
                - sum(1 for tn in early if tn["act_op"] == op) / float(len(early))
            )
        if window == "pos3_weighted":
            wsum = 0.0
            vsum = 0.0
            for tn in turns:
                w = float(tn["norm_pos"]) ** 3
                wsum += w
                if tn["act_op"] == op:
                    vsum += w
            return vsum / wsum if wsum > 0.0 else 0.0
        return 0.0

    return _fn


def _pos3_weighted_clean_verify(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    wsum = 0.0
    vsum = 0.0
    for tn in turns:
        w = float(tn["norm_pos"]) ** 3
        wsum += w
        if tn["act_op"] == "verify" and tn["has_diag_err"] == 0:
            vsum += w
    return vsum / wsum if wsum > 0.0 else 0.0


def _make_op_bigram(op_prev: str, op_next: str) -> Callable[[set[str], list[dict[str, Any]]], float]:
    def _fn(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
        T = len(turns)
        if T < 2:
            return 0.0
        denom = sum(1 for i in range(T - 1) if turns[i]["act_op"] == op_prev)
        if denom == 0:
            return 0.0
        num = sum(
            1 for i in range(T - 1) if turns[i]["act_op"] == op_prev and turns[i + 1]["act_op"] == op_next
        )
        return num / float(denom)

    return _fn


def _op_transition_entropy(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    if T < 2:
        return 0.0
    counts: dict[tuple[str, str], int] = {}
    for i in range(T - 1):
        pair = (turns[i]["act_op"], turns[i + 1]["act_op"])
        counts[pair] = counts.get(pair, 0) + 1
    tot = float(T - 1)
    ent = 0.0
    for c in counts.values():
        p = c / tot
        ent -= p * math.log(p + 1e-12)
    return ent


def _mutate_target_goal_overlap(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    ms = [tn for tn in turns if tn["act_op"] == "mutate"]
    if not ms:
        return 0.0
    vals = [_contain_ab(tn["thought_syms"] | tn["act_syms"], goal_syms) for tn in ms]
    return sum(vals) / len(vals)


def _verify_to_mutate_path_overlap(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    m_paths: set[str] = set()
    v_paths: set[str] = set()
    for tn in turns:
        if tn["act_op"] == "mutate":
            m_paths.update(tn["target_paths"])
        elif tn["act_op"] == "verify":
            v_paths.update(tn["target_paths"])
    return _jaccard(m_paths, v_paths)


def _mutate_path_concentration(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    m_paths: list[str] = []
    for tn in turns:
        if tn["act_op"] == "mutate":
            m_paths.extend(tn["target_paths"])
    if not m_paths:
        return 0.0
    return 1.0 / float(len(set(m_paths)))


def _late_path_concentration(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    sub = [tn for tn in turns if tn["norm_pos"] > 0.67] or turns[-2:]
    ps: list[str] = []
    for tn in sub:
        ps.extend(tn["target_paths"])
    if not ps:
        return 0.0
    return 1.0 / float(len(set(ps)))


def _mutate_fraction_of_non_other(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    n_m = sum(1 for tn in turns if tn["act_op"] == "mutate")
    n_v = sum(1 for tn in turns if tn["act_op"] == "verify")
    n_i = sum(1 for tn in turns if tn["act_op"] == "inspect")
    tot = n_m + n_v + n_i
    return n_m / float(tot) if tot > 0 else 0.0


def _verify_fraction_of_non_other(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    n_m = sum(1 for tn in turns if tn["act_op"] == "mutate")
    n_v = sum(1 for tn in turns if tn["act_op"] == "verify")
    n_i = sum(1 for tn in turns if tn["act_op"] == "inspect")
    tot = n_m + n_v + n_i
    return n_v / float(tot) if tot > 0 else 0.0


def _verify_to_mutate_ratio(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    n_m = sum(1 for tn in turns if tn["act_op"] == "mutate")
    n_v = sum(1 for tn in turns if tn["act_op"] == "verify")
    return n_v / float(n_m + 1.0)


def _late_act_op_homogeneity(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    """Fraction of consecutive pairs in final 4 turns with identical act_op (detects stuck loops)."""
    sub = turns[-4:]
    if len(sub) < 2:
        return 0.0
    same = sum(1 for i in range(len(sub) - 1) if sub[i]["act_op"] == sub[i + 1]["act_op"])
    return same / float(len(sub) - 1)


# ---- Family 4: Error-Conditioned & Mutation-Conditioned Relational Dynamics ----

def _post_err_act_novelty(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    seen: set[str] = set()
    vals: list[float] = []
    for t in range(T):
        if t > 0 and turns[t - 1]["has_diag_err"] == 1:
            s = turns[t]["act_syms"]
            vals.append(len(s - seen) / (len(s) + 1.0))
        seen.update(turns[t]["act_syms"])
    return sum(vals) / len(vals) if vals else 0.5


def _post_err_act_jaccard(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    vals = [
        _jaccard(turns[t]["act_syms"], turns[t - 1]["act_syms"])
        for t in range(1, T)
        if turns[t - 1]["has_diag_err"] == 1
    ]
    return sum(vals) / len(vals) if vals else 0.0


def _post_err_path_switch_rate(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    vals = [
        1.0 if turns[t]["target_paths"] != turns[t - 1]["target_paths"] else 0.0
        for t in range(1, T)
        if turns[t - 1]["has_diag_err"] == 1
    ]
    return sum(vals) / len(vals) if vals else 0.5


def _post_err_recovery_rate(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    vals = [
        1.0 if turns[t]["has_diag_err"] == 0 else 0.0
        for t in range(1, T)
        if turns[t - 1]["has_diag_err"] == 1
    ]
    return sum(vals) / len(vals) if vals else 1.0


def _post_err_eventual_clean_verify(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    err_ts = [i for i, tn in enumerate(turns) if tn["has_diag_err"] == 1]
    if not err_ts:
        return 1.0
    clean_ver_ts = [i for i, tn in enumerate(turns) if tn["act_op"] == "verify" and tn["has_diag_err"] == 0]
    if not clean_ver_ts:
        return 0.0
    last_cv = max(clean_ver_ts)
    resolved_errs = sum(1 for i in err_ts if i < last_cv)
    return resolved_errs / float(len(err_ts))


def _make_post_err_to_op(target_op: str) -> Callable[[set[str], list[dict[str, Any]]], float]:
    def _fn(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
        T = len(turns)
        vals = [
            1.0 if turns[t]["act_op"] == target_op else 0.0
            for t in range(1, T)
            if turns[t - 1]["has_diag_err"] == 1
        ]
        return sum(vals) / len(vals) if vals else 0.0

    return _fn


def _err_pos_shift_late_minus_early(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    if T < 2:
        return 0.0
    mid = T // 2
    early = sum(tn["has_diag_err"] for tn in turns[:mid]) / float(mid)
    late = sum(tn["has_diag_err"] for tn in turns[mid:]) / float(T - mid)
    return late - early


def _err_center_of_mass(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    ps = [float(tn["norm_pos"]) for tn in turns if tn["has_diag_err"] == 1]
    return sum(ps) / len(ps) if ps else 0.35


def _last_err_to_end_gap(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    if T == 0:
        return 1.0
    last_e = max((i for i, tn in enumerate(turns) if tn["has_diag_err"] == 1), default=-1)
    if last_e < 0:
        return 1.0
    return (T - 1 - last_e) / float(T)


def _mutate_err_rate(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    ms = [tn for tn in turns if tn["act_op"] == "mutate"]
    if not ms:
        return 0.5
    return sum(tn["has_diag_err"] for tn in ms) / float(len(ms))


def _late_mutate_err_rate(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    ms = [tn for tn in turns if tn["act_op"] == "mutate" and tn["norm_pos"] > 0.5]
    if not ms:
        return 0.0
    return sum(tn["has_diag_err"] for tn in ms) / float(len(ms))


def _late_verify_clean_rate(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    vs = [tn for tn in turns if tn["act_op"] == "verify" and tn["norm_pos"] > 0.5]
    if not vs:
        return 0.0
    return sum(1 - tn["has_diag_err"] for tn in vs) / float(len(vs))


def _max_consec_err_frac(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    if T == 0:
        return 0.0
    best = 0
    cur = 0
    for tn in turns:
        if tn["has_diag_err"] == 1:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best / float(T)


def _tail_err_streak_frac(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    if T == 0:
        return 0.0
    cur = 0
    for tn in reversed(turns):
        if tn["has_diag_err"] == 1:
            cur += 1
        else:
            break
    return cur / float(T)


def _mutate_diag_to_next_thought(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    vals = [
        _contain_ba(turns[t]["thought_syms"], turns[t - 1]["obs_diag_syms"])
        for t in range(1, T)
        if turns[t - 1]["act_op"] == "mutate"
    ]
    return sum(vals) / len(vals) if vals else 0.0


def _post_err_diag_to_next_act(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
    T = len(turns)
    vals = [
        _contain_ba(turns[t]["act_syms"], turns[t - 1]["obs_diag_syms"])
        for t in range(1, T)
        if turns[t - 1]["has_diag_err"] == 1
    ]
    return sum(vals) / len(vals) if vals else 0.0


def _build_grammar_registry() -> dict[str, dict[str, Any]]:
    """Build deterministic registry of >= 145 compositional relational trajectory coordinates."""
    reg: dict[str, dict[str, Any]] = {}

    def _add(name: str, family: str, desc: str, fn: Callable[[set[str], list[dict[str, Any]]], float]) -> None:
        if name in FORBIDDEN_HANDWRITTEN_NAMES:
            raise AssertionError(f"Architectural violation: forbidden handwritten feature {name}")
        reg[name] = {
            "name": name,
            "family": family,
            "description": desc,
            "source": "source_a_grammar",
            "fn": fn,
        }

    # Family 1: Cross-stream set-overlap temporal functionals (12 pairs x 2 ops x 4 aggs = 96)
    pair_specs = [
        ("th_obs_lag1", "thought_syms", "obs_syms", 1, "Thought vs prior Observation"),
        ("act_obs_lag1", "act_syms", "obs_syms", 1, "Action vs prior Observation"),
        ("act_diag_lag1", "act_syms", "obs_diag_syms", 1, "Action vs prior Diagnostic lines"),
        ("th_diag_lag1", "thought_syms", "obs_diag_syms", 1, "Thought vs prior Diagnostic lines"),
        ("th_goal", "thought_syms", "goal_syms", 0, "Thought vs User Goal"),
        ("act_goal", "act_syms", "goal_syms", 0, "Action vs User Goal"),
        ("obs_goal", "obs_syms", "goal_syms", 0, "Observation vs User Goal"),
        ("act_self_lag1", "act_syms", "act_syms", 1, "Action lag-1 self-similarity"),
        ("path_self_lag1", "target_paths", "target_paths", 1, "Target-path lag-1 persistence"),
        ("th_self_lag1", "thought_syms", "thought_syms", 1, "Thought lag-1 self-similarity"),
        ("obs_self_lag1", "obs_syms", "obs_syms", 1, "Observation lag-1 stagnation"),
        ("diag_self_lag1", "obs_diag_syms", "obs_diag_syms", 1, "Diagnostic lag-1 persistence"),
    ]
    for pname, sa, sb, lag, pdesc in pair_specs:
        ops = ("jaccard", "contain_ab") if sa != sb else ("jaccard",)
        aggs = ("mean_all", "late_q25", "late_minus_early", "pos2_weighted", "tail2_mean")
        for op in ops:
            for agg in aggs:
                cname = f"rel__{pname}__{op}__{agg}"
                _add(
                    cname,
                    "cross_stream_set",
                    f"{agg} of {op}({pdesc})",
                    _make_pair_fn(sa, sb, lag, op, agg),
                )

    # Family 2: Cumulative Set Novelty & Saturation Curves (5 streams x 5 aggs = 25)
    for st in ("act_syms", "target_paths", "thought_syms", "obs_syms", "obs_diag_syms"):
        for agg in ("mean_all", "late_q25", "late_minus_early", "tail2_mean", "cum_auc"):
            cname = f"nov__{st}__{agg}"
            _add(
                cname,
                "set_novelty",
                f"{agg} cumulative novelty curve of {st}",
                _make_novelty_fn(st, agg),
            )

    # Family 3: Action-Phase Sequencing, Timing & Closure Dynamics (32 coords)
    phase_entries = [
        ("phase__last_verify_minus_last_mutate_pos", "Normalized position gap: last verify minus last mutate", _last_verify_minus_last_mutate_pos),
        ("phase__last_mutate_pos", "Normalized position of final mutate turn", _last_mutate_pos),
        ("phase__first_mutate_pos", "Normalized position of first mutate turn", _first_mutate_pos),
        ("phase__mutate_pos_span", "Normalized horizon span across mutate turns", _mutate_pos_span),
        ("phase__last_verify_pos", "Normalized position of final verify turn", _last_verify_pos),
        ("phase__first_verify_pos", "Normalized position of first verify turn", _first_verify_pos),
        ("phase__mean_verify_minus_inspect_pos", "Mean verify position minus mean inspect position", _mean_verify_minus_inspect_pos),
        ("phase__mean_mutate_minus_inspect_pos", "Mean mutate position minus mean inspect position", _mean_mutate_minus_inspect_pos),
        ("phase__post_last_mutate_tail_frac", "Fraction of trajectory occurring after final mutate", _post_last_mutate_tail_frac),
        ("phase__post_last_mutate_verify_share", "Share of verify turns after final mutate", _post_last_mutate_verify_share),
        ("phase__post_last_mutate_clean_verify_ratio", "Share of error-free verify turns after final mutate", _post_last_mutate_clean_verify_ratio),
        ("phase__post_last_mutate_inspect_share", "Share of inspect turns after final mutate", _post_last_mutate_inspect_share),
        ("phase__pos3_weighted_clean_verify", "Cubic-position-weighted error-free verify density", _pos3_weighted_clean_verify),
        ("phase__op_transition_entropy", "Shannon entropy of action-op bigram transitions", _op_transition_entropy),
        ("phase__mutate_target_goal_overlap", "Goal-symbol containment inside mutate turns", _mutate_target_goal_overlap),
        ("phase__verify_to_mutate_path_overlap", "Jaccard overlap of verify vs mutate target paths", _verify_to_mutate_path_overlap),
        ("phase__mutate_path_concentration", "Inverse unique mutated-path count", _mutate_path_concentration),
        ("phase__late_path_concentration", "Inverse unique late-third target-path count", _late_path_concentration),
        ("phase__mutate_fraction_non_other", "Proportion of primary actions that are mutate", _mutate_fraction_of_non_other),
        ("phase__verify_fraction_non_other", "Proportion of primary actions that are verify", _verify_fraction_of_non_other),
        ("phase__verify_to_mutate_ratio", "Ratio of verify turns to (mutate turns + 1)", _verify_to_mutate_ratio),
        ("phase__late_act_op_homogeneity", "Consecutive identical-op share in final 4 turns", _late_act_op_homogeneity),
    ]
    for nm, desc, fn in phase_entries:
        _add(nm, "action_phase", desc, fn)

    for op in ("verify", "inspect", "mutate"):
        for win in ("late_q25", "tail3", "late_minus_early", "pos3_weighted"):
            _add(
                f"phase__{win}_{op}_share",
                "action_phase",
                f"{win} share of {op} actions",
                _make_window_op_share(op, win),
            )

    for op_a, op_b in (
        ("mutate", "verify"),
        ("mutate", "mutate"),
        ("mutate", "inspect"),
        ("inspect", "inspect"),
        ("verify", "mutate"),
        ("verify", "inspect"),
    ):
        _add(
            f"trans__{op_a}_to_{op_b}",
            "action_transition",
            f"Conditional transition P(op[t+1]={op_b} | op[t]={op_a})",
            _make_op_bigram(op_a, op_b),
        )

    # Family 4: Error-Conditioned & Mutation-Conditioned Dynamics (18 coords)
    cond_entries = [
        ("cond__post_err_act_novelty", "Post-error next-turn action-symbol novelty", _post_err_act_novelty),
        ("cond__post_err_act_jaccard", "Post-error lag-1 action-symbol fixation Jaccard", _post_err_act_jaccard),
        ("cond__post_err_path_switch_rate", "Post-error target-path switch probability", _post_err_path_switch_rate),
        ("cond__post_err_recovery_rate", "Immediate next-turn diagnostic error recovery rate", _post_err_recovery_rate),
        ("cond__post_err_eventual_clean_verify", "Fraction of error turns superseded by a later clean verify", _post_err_eventual_clean_verify),
        ("cond__post_err_to_mutate", "P(op[t+1]=mutate | err[t]=1)", _make_post_err_to_op("mutate")),
        ("cond__post_err_to_inspect", "P(op[t+1]=inspect | err[t]=1)", _make_post_err_to_op("inspect")),
        ("cond__post_err_to_verify", "P(op[t+1]=verify | err[t]=1)", _make_post_err_to_op("verify")),
        ("cond__err_pos_shift_late_minus_early", "Late-half minus early-half error rate shift", _err_pos_shift_late_minus_early),
        ("cond__err_center_of_mass", "Normalized temporal center of mass of error turns", _err_center_of_mass),
        ("cond__last_err_to_end_gap", "Normalized distance from final error turn to end", _last_err_to_end_gap),
        ("cond__mutate_err_rate", "Diagnostic failure rate conditioned on mutate turns", _mutate_err_rate),
        ("cond__late_mutate_err_rate", "Late-half diagnostic failure rate on mutate turns", _late_mutate_err_rate),
        ("cond__late_verify_clean_rate", "Late-half clean pass rate conditioned on verify turns", _late_verify_clean_rate),
        ("cond__max_consec_err_frac", "Longest contiguous error streak normalized by T", _max_consec_err_frac),
        ("cond__tail_err_streak_frac", "Trailing error streak at trajectory end normalized by T", _tail_err_streak_frac),
        ("cond__mutate_diag_to_next_thought", "Mutation diagnostic-to-next-thought containment", _mutate_diag_to_next_thought),
        ("cond__post_err_diag_to_next_act", "Post-error diagnostic-to-next-action containment", _post_err_diag_to_next_act),
    ]
    for nm, desc, fn in cond_entries:
        _add(nm, "conditional_dynamics", desc, fn)

    return reg


GRAMMAR_REGISTRY: dict[str, dict[str, Any]] = _build_grammar_registry()
GRAMMAR_NAMES: tuple[str, ...] = tuple(GRAMMAR_REGISTRY.keys())


def evaluate_grammar_coord(
    coord_name: str,
    goal_syms: set[str],
    turns: list[dict[str, Any]],
) -> float:
    """Evaluate a single named Source-A relational grammar coordinate in pure Python stdlib."""
    entry = GRAMMAR_REGISTRY[coord_name]
    v = float(entry["fn"](goal_syms, turns))
    return v if math.isfinite(v) else 0.0


def evaluate_all_grammar_coords(
    goal_syms: set[str],
    turns: list[dict[str, Any]],
) -> dict[str, float]:
    """Evaluate all Source-A relational grammar coordinates for one parsed trajectory."""
    out: dict[str, float] = {}
    for name, entry in GRAMMAR_REGISTRY.items():
        v = float(entry["fn"](goal_syms, turns))
        out[name] = v if math.isfinite(v) else 0.0
    return out
