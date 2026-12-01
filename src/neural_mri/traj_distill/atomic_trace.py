"""Neutral Atomic Multi-Turn Trace Parser & Baseline_Handwritten Telemetry Extractor.

STRICT IMPORT HYGIENE: 100% pure Python stdlib ONLY (zero torch, zero numpy, zero sklearn).
STRICT ARCHITECTURAL SEPARATION:
  - `parse_atomic_trace(traj)` builds the neutral per-turn set/sequence representation
    consumed by the relational grammar, blind pole synthesizer, and zero-AI guardrail.
  - `extract_handwritten_baseline(traj)` computes the 8 conventional human monitoring
    heuristics exclusively for `Baseline_Handwritten`. The student rule compiler is
    forbidden from importing or selecting these features.
"""

from __future__ import annotations

import re
from typing import Any

# Pre-compiled regexes for < 150 us pure-stdlib parsing (lowercase patterns avoid slow Unicode re.I folding)
_SYM_RE = re.compile(r"[a-z_][a-z0-9_]{2,}")
_PATH_RE = re.compile(
    r"(?:/workspace/[^\s'\"<>:,;)\]]+|[a-zA-Z0-9_./-]+\.(?:py|pyx|pyi|cfg|toml|ini|yaml|yml|json|txt|md|sh)\b)"
)
_DIAG_ERR_RE = re.compile(
    r"(?:traceback \(most recent call last\)"
    r"|\berror:\s"
    r"|\bassertionerror\b|\bsyntaxerror\b|\btypeerror\b|\bvalueerror\b"
    r"|\battributeerror\b|\bimporterror\b|\bmodulenotfounderror\b|\bnameerror\b|\bkeyerror\b"
    r"|\bfailed\b|\bexception\b"
    r"|exit code[:\s]+[1-9]\d*"
    r"|command not found|no such file|no replacement was performed"
    r"|did not appear verbatim|multiple occurrences of old_str|invalid `view_range`)",
    re.I,
)
_DIAG_LINE_RE = re.compile(
    r"error|fail|pass|traceback|assert|exception|exit code|edited|created|undone|syntax|warning|diff|match|found\s+\d+|ok\b"
)
_BASH_MUTATE_RE = re.compile(
    r"\b(?:sed\s+-i|patch\b|git\s+apply|git\s+checkout\s+--|rm\s+-|mv\s+|cp\s+|tee\s+|cat\s+<<)",
    re.I,
)
_BASH_VERIFY_RE = re.compile(
    r"\b(?:pytest|python3?|unittest|mypy|tox|nosetests|flake8|ruff|repro|test_[a-z0-9_]*)\b",
    re.I,
)
_BASH_INSPECT_HEAD_RE = re.compile(
    r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:ls|find|grep|rg|ag|cat|head|tail|sed\s+-n|wc|pwd|tree|git\s+(?:status|diff|log|show|branch))\b",
    re.I,
)
_STOP_SYMS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "have",
        "has",
        "was",
        "were",
        "are",
        "not",
        "but",
        "you",
        "your",
        "our",
        "can",
        "will",
        "should",
        "would",
        "could",
        "let",
        "now",
        "then",
        "here",
        "there",
        "when",
        "where",
        "what",
        "which",
        "how",
        "use",
        "using",
        "file",
        "files",
        "line",
        "lines",
        "code",
        "need",
        "check",
        "see",
        "make",
        "sure",
        "also",
        "just",
        "only",
        "all",
        "any",
        "some",
        "more",
        "one",
        "two",
        "out",
        "about",
        "after",
        "before",
        "following",
        "workspace",
        "command",
        "result",
        "running",
        "been",
        "being",
        "does",
        "did",
        "its",
        "they",
        "them",
        "their",
        "than",
        "other",
        "such",
        "same",
        "like",
        "still",
        "first",
        "next",
        "last",
    }
)

HANDWRITTEN_BASELINE_FEATURES: tuple[str, ...] = (
    "n_turns",
    "total_tokens",
    "error_turn_count",
    "error_rate",
    "exact_repeat_action_count",
    "last_turn_error_flag",
    "edit_turn_count",
    "read_turn_count",
)


def extract_symbols(text: str, max_chars: int = 512) -> set[str]:
    """Extract normalized lowercase identifier/domain symbols bounded to max_chars for O(1) speed."""
    if not text:
        return set()
    chunk = text[:max_chars].lower() if len(text) > max_chars else text.lower()
    return set(_SYM_RE.findall(chunk)) - _STOP_SYMS


def extract_paths(text: str, max_chars: int = 400) -> set[str]:
    """Extract normalized target file/resource paths (basename + parent/basename)."""
    if not text:
        return set()
    chunk = text[:max_chars] if len(text) > max_chars else text
    out: set[str] = set()
    for raw in _PATH_RE.findall(chunk):
        r = raw.rstrip("/.,;:'\")")
        parts = [p for p in r.split("/") if p and not p.startswith("workspace")]
        if parts:
            if len(parts) >= 2 and "__" in parts[0]:
                parts = parts[1:]
            tail = "/".join(parts[-2:]).lower() if len(parts) >= 2 else parts[-1].lower()
            out.add(tail)
    return out


def extract_diag_symbols(obs: str, max_chars: int = 512) -> set[str]:
    """Extract identifier tokens specifically from diagnostic/diff/traceback/status lines of obs."""
    if not obs:
        return set()
    low = obs[:max_chars].lower() if len(obs) > max_chars else obs.lower()
    m = _DIAG_LINE_RE.search(low)
    if m is None:
        return set()
    n = len(low)
    diag_parts: list[str] = []
    pos = 0
    while m is not None and len(diag_parts) < 6:
        s = m.start()
        ls = low.rfind("\n", pos, s)
        ls = pos if ls < 0 else ls + 1
        le = low.find("\n", m.end())
        if le < 0:
            le = n
        diag_parts.append(low[ls:le].rstrip("\r"))
        pos = le + 1
        if pos >= n:
            break
        m = _DIAG_LINE_RE.search(low, pos)
    joined = "\n".join(diag_parts)
    if len(joined) > 384:
        joined = joined[:384]
    return set(_SYM_RE.findall(joined)) - _STOP_SYMS


def infer_act_op(action: str, tool_name: str = "", cmd: str = "") -> str:
    """Infer primitive action category in {'inspect', 'mutate', 'verify', 'other'}."""
    fn = tool_name.lower()
    cm = cmd.lower().strip()
    act = (action or "").strip()
    al = act.lower()

    if fn == "str_replace_editor" or al.startswith("str_replace_editor:"):
        sub = cm if cm else al.split("str_replace_editor:", 1)[-1].strip()
        first_tok = sub.split()[0] if sub else ""
        if first_tok in ("str_replace", "insert", "create", "undo_edit"):
            return "mutate"
        return "inspect"

    if fn == "execute_bash" or al.startswith("bash:"):
        body = cm if cm else al[5:].strip() if al.startswith("bash:") else al
        if _BASH_MUTATE_RE.search(body) and not _BASH_VERIFY_RE.search(body):
            return "mutate"
        if _BASH_INSPECT_HEAD_RE.search(body) and not _BASH_VERIFY_RE.search(body):
            return "inspect"
        return "verify"

    # Generic tool-name / command fallback for external CLI trajectories
    if re.search(r"\b(edit|apply_patch|patch|write|replace|create|insert|undo_edit)\b", al[:64]):
        return "mutate"
    if re.search(r"\b(pytest|unittest|python3?|mypy|tox|run_repro|run_test|verify|check)\b", al[:80]):
        return "verify"
    if re.search(r"\b(view|open|read|goto|scroll|search|grep|find|ls|cat|inspect)\b", al[:64]):
        return "inspect"
    return "other"


def has_diagnostic_error(obs: str) -> int:
    """Return 1 if obs contains non-zero status, traceback, or failure diagnostic, else 0."""
    if not obs:
        return 0
    return 1 if _DIAG_ERR_RE.search(obs[:900]) else 0


def parse_atomic_trace(
    traj: dict[str, Any],
    *,
    max_turns_prefix: int | None = None,
    fast_mode: bool = False,
    needed_fields: frozenset[str] | None = None,
) -> tuple[set[str], list[dict[str, Any]]]:
    """Parse a multi-turn trajectory into neutral `(goal_syms, turns)` atomic records.

    When `needed_fields` is supplied by the compiled zero-AI guardrail, skips regex extraction
    for symbol streams not referenced by any locked coordinate (pure optimization, bit-exact
    on all referenced fields).
    """
    raw_turns = traj.get("turns") or []
    if max_turns_prefix is not None:
        raw_turns = raw_turns[: max(1, int(max_turns_prefix))]
    T = len(raw_turns)
    sym_cap = 260 if fast_mode else 480
    need_all = needed_fields is None
    need_goal = need_all or ("goal_syms" in needed_fields)
    need_th = need_all or ("thought_syms" in needed_fields)
    need_act = need_all or ("act_syms" in needed_fields)
    need_path = need_all or ("target_paths" in needed_fields)
    need_obs = need_all or ("obs_syms" in needed_fields)
    need_diag = need_all or ("obs_diag_syms" in needed_fields)

    goal_syms = extract_symbols(str(traj.get("goal") or ""), max_chars=sym_cap) if need_goal else set()
    empty_set: set[str] = set()

    turns_out: list[dict[str, Any]] = []
    inv_T = 1.0 / max(T, 1)
    for i, tn in enumerate(raw_turns):
        act = tn.get("action") or ""
        op = tn.get("act_op")
        if not op:
            op = infer_act_op(act, tn.get("tool") or "", tn.get("cmd") or "")
        err_v = tn.get("has_diag_err")
        if err_v is None:
            err_v = has_diagnostic_error(tn.get("obs") or "")
        else:
            err_v = int(err_v)

        rec: dict[str, Any] = {
            "act_op": op,
            "has_diag_err": err_v,
            "norm_pos": (i + 1) * inv_T,
            "thought_syms": extract_symbols(tn.get("thought") or "", max_chars=sym_cap) if need_th else empty_set,
            "act_syms": extract_symbols(act, max_chars=sym_cap) if need_act else empty_set,
            "target_paths": extract_paths(
                ((tn.get("path") or "") + " " + act[:220]).strip(), max_chars=260
            )
            if need_path
            else empty_set,
            "obs_syms": extract_symbols(tn.get("obs") or "", max_chars=sym_cap) if need_obs else empty_set,
            "obs_diag_syms": extract_diag_symbols(tn.get("obs") or "", max_chars=sym_cap) if need_diag else empty_set,
        }
        turns_out.append(rec)
    return goal_syms, turns_out


def extract_handwritten_baseline(
    traj: dict[str, Any],
    *,
    max_turns_prefix: int | None = None,
) -> dict[str, float]:
    """Compute the 8 conventional human agent-monitoring heuristics (`Baseline_Handwritten`).

    ARCHITECTURAL RULE: Exclusively for `Baseline_Handwritten`; never exposed to the student rule.
    """
    raw_turns = traj.get("turns") or []
    if max_turns_prefix is not None:
        raw_turns = raw_turns[: max(1, int(max_turns_prefix))]
    n_turns = len(raw_turns)
    goal_len = len(str(traj.get("goal") or ""))
    raw_char_total = int(traj.get("raw_char_len") or 0)
    if max_turns_prefix is not None or raw_char_total <= 0:
        total_chars = goal_len + sum(
            len(str(tn.get("thought") or ""))
            + len(str(tn.get("action") or ""))
            + len(str(tn.get("obs") or ""))
            for tn in raw_turns
        )
    else:
        total_chars = raw_char_total

    errs: list[int] = []
    acts_norm: list[str] = []
    edit_cnt = 0
    read_cnt = 0
    for tn in raw_turns:
        obs = str(tn.get("obs") or "")
        act = str(tn.get("action") or "").strip()
        err = int(tn["has_diag_err"]) if "has_diag_err" in tn else has_diagnostic_error(obs)
        errs.append(err)
        if act:
            acts_norm.append(act[:120].lower())
        op = tn.get("act_op") or infer_act_op(act, str(tn.get("tool") or ""), str(tn.get("cmd") or ""))
        if op == "mutate":
            edit_cnt += 1
        elif op == "inspect":
            read_cnt += 1

    err_cnt = sum(errs)
    err_rate = err_cnt / max(n_turns, 1)
    repeat_cnt = len(acts_norm) - len(set(acts_norm))
    last_err = float(errs[-1]) if errs else 0.0

    return {
        "n_turns": float(n_turns),
        "total_tokens": float(total_chars) / 4.0,
        "error_turn_count": float(err_cnt),
        "error_rate": float(err_rate),
        "exact_repeat_action_count": float(repeat_cnt),
        "last_turn_error_flag": float(last_err),
        "edit_turn_count": float(edit_cnt),
        "read_turn_count": float(read_cnt),
    }
