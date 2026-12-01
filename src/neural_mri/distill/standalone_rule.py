"""Standalone ZERO-DEPENDENCY Pure-Stdlib Python AST Bug Biomarker Classifier.

Imports ONLY Python standard library modules (`ast`, `json`, `math`, `pathlib`, `time`, `typing`).
Never imports `torch`, `numpy`, `scipy`, `sklearn`, or any external linter.

Guarantees:
  - Exact 0.0 invariance under comments, docstrings, blank lines, and PEP-484/526/695 type annotations.
  - Ultra-fast single-pass AST analysis (> 5,000 functions/sec, < 200 us/function on CPU).
  - Exact line-level AST evidence reporting for interactive UI and CLI code audits.
"""

from __future__ import annotations

import ast
import json
import math
import time
from pathlib import Path
from typing import Any

DEFAULT_STRETCH_CUTOFFS: dict[str, float] = {
    "tau_rel_depth": 0.35,
    "tau_nesting": 2.0,
    "tau_deref_guard": 2.0,
    "tau_try_span": 5.0,
    "tau_reuse_dist": 0.30,
}

_FALSY_PRONE_NAMES: frozenset[str] = frozenset(
    {
        "count", "cnt", "index", "idx", "i", "j", "k", "n", "num", "port",
        "timeout", "size", "length", "offset", "step", "limit", "code", "status",
        "value", "val", "default", "data", "key", "text", "body", "content",
        "pos", "start", "end", "width", "height", "depth", "level", "weight",
        "score", "rate", "delay", "retries", "max_retries", "ttl", "flag",
    }
)
_SHADOW_BUILTINS: frozenset[str] = frozenset(
    {
        "id", "type", "list", "dict", "set", "str", "bytes", "len", "format",
        "input", "open", "filter", "map", "next", "min", "max", "sum", "hash",
        "object", "dir", "range", "slice", "iter", "all", "any", "file",
    }
)
_MUTATING_METHODS: frozenset[str] = frozenset(
    {
        "append", "extend", "insert", "pop", "remove", "clear", "update",
        "setdefault", "popitem", "add", "discard", "sort", "reverse",
    }
)
_RISKY_PARSE_IO_CALLS: frozenset[str] = frozenset(
    {
        "int", "float", "open", "loads", "load", "decode", "encode", "split",
        "rsplit", "index", "remove", "pop", "strptime", "fromisoformat",
    }
)
_RESOURCE_CALLS: frozenset[str] = frozenset(
    {
        "open", "socket", "Lock", "RLock", "Semaphore", "NamedTemporaryFile",
        "TemporaryFile", "SpooledTemporaryFile", "urlopen", "connect", "Popen",
    }
)
_BROAD_EXCEPT_NAMES: frozenset[str] = frozenset({"Exception", "BaseException"})
_LOGGING_NAMES: frozenset[str] = frozenset(
    {"log", "debug", "info", "warning", "warn", "error", "exception", "critical", "print"}
)
_NULLABLE_CALLS: frozenset[str] = frozenset({"get", "search", "match", "fullmatch"})
_REGEX_CALLS: frozenset[str] = frozenset({"search", "match", "fullmatch"})
_REGEX_ATTRS: frozenset[str] = frozenset({"group", "groups", "groupdict", "start", "end"})
_DEFENSIVE_CALLS: frozenset[str] = frozenset({"isinstance", "issubclass", "hasattr", "callable"})
_COPY_CALLS: frozenset[str] = frozenset({"copy", "deepcopy"})
_PATH_STRIP_CALLS: frozenset[str] = frozenset({"startswith", "endswith", "rstrip", "lstrip", "strip"})
_PATH_SEP_LITS: frozenset[str] = frozenset({"/", "\\", "/\\"})

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "unguarded_get_or_regex_deref_rate": "Dereferences nullable .get()/re.search()/getattr(..., None) return without a dominating None check",
    "unguarded_subscript_ratio": "Fraction of subscript lookups x[k] lacking a dominating membership/length/try guard",
    "unguarded_index_zero_or_neg_ratio": "Direct literal indexing x[0]/x[-1] without dominating length or try/except guard",
    "none_guard_per_branch": "Explicit `is None` / `is not None` guard density per control-flow decision",
    "defensive_guard_ratio": "Ratio of explicit type/None/membership guards to risky dereference/parse/division ops",
    "early_guard_return_ratio": "Early-exit guard clauses (`if cond: return/raise`) in top 35% of function body",
    "chained_attr_depth_excess": "Deep chained attribute accesses (depth >= 3) without intermediate guard or try block",
    "param_unguarded_use_ratio": "Parameters subscripted, divided, or deeply dereferenced without any validation",
    "bare_or_broad_except_flag": "Bare `except:` or broad `except Exception:` / `BaseException:` handler present",
    "bare_except_flag": "Bare `except:` clause catching BaseException/SystemExit/KeyboardInterrupt",
    "swallowed_except_ratio": "Exception handlers that silently swallow errors (pass/continue/constant return, no raise/log)",
    "try_body_span_excess": "Over-wide `try:` block exceeding stretch cutoff statements (masks unrelated failures)",
    "specific_except_ratio": "Fraction of exception handlers catching specific error types with active handling/re-raise",
    "raise_from_chain_ratio": "Re-raises inside `except:` omitting `from exc`/`from None` exception chaining",
    "unhandled_io_parse_call_ratio": "Risky parse/IO calls (int/float/decode/split/open/loads/pop) outside try or type guard",
    "except_no_cleanup_or_reraise": "Try blocks that swallow exceptions without a `finally:` cleanup clause",
    "mixed_return_value_and_bare": "Mixes explicit `return value` with bare `return`/`None` or implicit fallthrough",
    "implicit_fallthrough_ratio": "Returns a value on some branch yet can fall off the end returning implicit `None`",
    "if_without_else_ratio": "Non-guard `if` statements lacking an `else:`/`elif:` branch (partial state update risk)",
    "unreachable_after_exit_flag": "Dead/unreachable statements following unconditional return/raise/break/continue",
    "return_path_variance": "Heterogeneous return expression kinds across return statements",
    "else_completeness_ratio": "Fraction of branches with complete else-handling or explicit early exit",
    "falsy_bare_if_ratio": "Bare truthiness check (`if x:`/`if not x:`) on falsy-valid variable names (0/empty string)",
    "eq_none_antipattern_flag": "Uses `== None` or `!= None` instead of identity `is None` / `is not None`",
    "is_literal_antipattern_flag": "Uses identity `is`/`is not` against non-singleton literal values",
    "type_eq_instead_of_isinstance": "Uses `type(x) == T` instead of `isinstance(x, T)` (breaks subclasses)",
    "mixed_boolop_precedence_ratio": "Complex nested `and`/`or`/`not` boolean expressions prone to precedence/De Morgan bugs",
    "negated_condition_ratio": "Fraction of branch conditions using negated logic (`not`, `!=`, `not in`, `is not`)",
    "float_eq_or_zero_div_risk": "Unguarded non-constant division/modulo or direct float `==` equality comparison",
    "boundary_comparison_ratio": "Index/length arithmetic (`len(...)`, `+/- 1`) inside inequality boundary checks",
    "mutable_default_arg_flag": "Mutable default argument (list/dict/set/call) shared across invocations",
    "mutate_param_inplace_ratio": "In-place mutation of input parameters without copying first",
    "mutate_iterated_container_flag": "Mutates the exact container currently being iterated over in a `for` loop",
    "subscript_assign_without_init_ratio": "Nested subscript write or augmented subscript assignment without key guard",
    "global_or_nonlocal_mutation_flag": "Mutates enclosing `global` or `nonlocal` state",
    "alias_without_copy_ratio": "Aliases a mutated input parameter onto an attribute without copying",
    "late_binding_closure_flag": "Closure/lambda inside loop captures loop variable without default-arg binding",
    "loop_var_post_use_flag": "Reads a `for`-loop target variable after the loop without unconditional init",
    "conditional_only_def_use_ratio": "Reads local variables only assigned inside conditional branches (UnboundLocal risk)",
    "range_len_indexing_ratio": "Uses `range(len(...))` indexing per loop (off-by-one hazard)",
    "nested_loop_break_continue_risk": "Nested loops (>= 2 deep) with inner `break`/`continue` control flow",
    "shadowed_builtin_ratio": "Fraction of assigned local names shadowing Python builtins",
    "resource_outside_with_flag": "Acquires file/socket/lock/tempfile resource outside a `with` context manager",
    "with_context_ratio": "Fraction of acquired resources properly scoped inside `with`/`async with`",
    "async_blocking_or_unawaited_risk": "Async function invoking synchronous blocking IO or lacking any `await`",
    "state_cleanup_missing_finally": "Mutates `self.<attr>` inside `try:` without a `finally:` restoration block",
    "split_index_unsafe_ratio": "Immediately subscripts or unpacks `.split()` outside `try/except`",
    "str_bytes_mix_or_decode_risk": "Unparameterized `.encode()`/`.decode()` or mixed str/bytes literals in same function",
    "regex_unchecked_group_flag": "Calls `.group()`/`.groups()` on regex match without a dominating None check",
    "manual_path_concat_flag": "Manual slash/backslash string path concatenation or prefix stripping",
    "relative_guard_position_mean": "Mean normalized statement depth of defensive guards (1.0 when guards absent)",
    "guard_depth_past_kink": "Excess guard depth past discovered manifold-stretch threshold tau_rel_depth",
    "nesting_depth_excess_kink": "Excess executable control nesting past discovered stretch threshold tau_nesting",
    "deref_to_guard_ratio_kink": "Excess risky-ops-per-guard ratio past discovered stretch threshold tau_deref_guard",
    "reuse_distance_norm_kink": "Excess normalized variable def-use distance past stretch threshold tau_reuse_dist",
    "exec_complexity_per_guard": "Size-invariant unprotected decision pressure: (decisions + risky_ops) / (1 + guards)",
    "unused_local_assign_ratio": "Fraction of assigned local variables (non-underscore) never read in the function",
    "finally_exit_swallow_flag": "Return, break, or continue inside a `finally:` block (silently swallows active exceptions)",
    "eq_bool_or_none_flag": "Uses `==`/`!=` against singleton `True`/`False`/`None` instead of `is` / direct boolean",
    "assert_tuple_or_useless_expr_flag": "Always-truthy `assert (a, b)` tuple or standalone non-call comparison/expression statement",
    "duplicate_key_or_branch_flag": "Duplicate literal dictionary key or repeated identical `if`/`elif` branch condition",
}

# Pre-bound AST class aliases for fast `type(n) is ...` dispatch in CPython
_Name = ast.Name
_Load = ast.Load
_Store = ast.Store
_Constant = ast.Constant
_Subscript = ast.Subscript
_Attribute = ast.Attribute
_Call = ast.Call
_Compare = ast.Compare
_BoolOp = ast.BoolOp
_BinOp = ast.BinOp
_UnaryOp = ast.UnaryOp
_Not = ast.Not
_Lambda = ast.Lambda
_Await = ast.Await
_If = ast.If
_For = ast.For
_AsyncFor = ast.AsyncFor
_While = ast.While
_Try = ast.Try
_With = ast.With
_AsyncWith = ast.AsyncWith
_Return = ast.Return
_Raise = ast.Raise
_Break = ast.Break
_Continue = ast.Continue
_Pass = ast.Pass
_Assign = ast.Assign
_AugAssign = ast.AugAssign
_AnnAssign = ast.AnnAssign
_Delete = ast.Delete
_Expr = ast.Expr
_Assert = ast.Assert
_Global = ast.Global
_Nonlocal = ast.Nonlocal
_FunctionDef = ast.FunctionDef
_AsyncFunctionDef = ast.AsyncFunctionDef
_Tuple = ast.Tuple
_List = ast.List
_Dict = ast.Dict
_Set = ast.Set
_Is = ast.Is
_IsNot = ast.IsNot
_Eq = ast.Eq
_NotEq = ast.NotEq
_In = ast.In
_NotIn = ast.NotIn
_Lt = ast.Lt
_LtE = ast.LtE
_Gt = ast.Gt
_GtE = ast.GtE
_Div = ast.Div
_FloorDiv = ast.FloorDiv
_Mod = ast.Mod
_Add = ast.Add
_Sub = ast.Sub
_IfExp = ast.IfExp
_DictComp = ast.DictComp
_ListComp = ast.ListComp
_SetComp = ast.SetComp
_GeneratorExp = ast.GeneratorExp
_JoinedStr = ast.JoinedStr
_FormattedValue = ast.FormattedValue
_Slice = ast.Slice
_Starred = ast.Starred
_NamedExpr = ast.NamedExpr


def _base_name(node: ast.AST) -> str | None:
    cur = node
    while True:
        t = type(cur)
        if t is _Attribute or t is _Subscript:
            cur = cur.value  # type: ignore[attr-defined]
        elif t is _Name:
            return cur.id  # type: ignore[attr-defined]
        else:
            return None


def _call_name(call: ast.Call) -> str:
    fn = call.func
    tf = type(fn)
    if tf is _Name:
        return fn.id  # type: ignore[attr-defined]
    if tf is _Attribute:
        return fn.attr  # type: ignore[attr-defined]
    return ""


def _is_none_const(node: ast.AST) -> bool:
    return type(node) is _Constant and node.value is None  # type: ignore[attr-defined]


def _is_nullable_call(expr: ast.AST) -> bool:
    if type(expr) is not _Call:
        return False
    cname = _call_name(expr)  # type: ignore[arg-type]
    if cname in _NULLABLE_CALLS:
        return True
    if cname == "getattr" and len(expr.args) >= 3 and _is_none_const(expr.args[2]):  # type: ignore[attr-defined]
        return True
    if cname == "next" and len(expr.args) >= 2 and _is_none_const(expr.args[1]):  # type: ignore[attr-defined]
        return True
    return False


def _push_expr_children(node: ast.AST, stack: list[ast.AST]) -> None:
    """Fast direct child push for common expression AST nodes (avoids ast.walk/iter_child_nodes overhead)."""
    t = type(node)
    if t is _Name or t is _Constant:
        return
    if t is _Attribute:
        stack.append(node.value)  # type: ignore[attr-defined]
    elif t is _Subscript:
        stack.append(node.value)  # type: ignore[attr-defined]
        stack.append(node.slice)  # type: ignore[attr-defined]
    elif t is _Call:
        stack.append(node.func)  # type: ignore[attr-defined]
        stack.extend(node.args)  # type: ignore[attr-defined]
        for kw in node.keywords:  # type: ignore[attr-defined]
            stack.append(kw.value)
    elif t is _BinOp:
        stack.append(node.left)  # type: ignore[attr-defined]
        stack.append(node.right)  # type: ignore[attr-defined]
    elif t is _UnaryOp:
        stack.append(node.operand)  # type: ignore[attr-defined]
    elif t is _Compare:
        stack.append(node.left)  # type: ignore[attr-defined]
        stack.extend(node.comparators)  # type: ignore[attr-defined]
    elif t is _BoolOp:
        stack.extend(node.values)  # type: ignore[attr-defined]
    elif t is _Tuple or t is _List or t is _Set:
        stack.extend(node.elts)  # type: ignore[attr-defined]
    elif t is _Dict:
        for k in node.keys:  # type: ignore[attr-defined]
            if k is not None:
                stack.append(k)
        stack.extend(node.values)  # type: ignore[attr-defined]
    elif t is _IfExp:
        stack.append(node.test)  # type: ignore[attr-defined]
        stack.append(node.body)  # type: ignore[attr-defined]
        stack.append(node.orelse)  # type: ignore[attr-defined]
    elif t is _Slice:
        if node.lower is not None:  # type: ignore[attr-defined]
            stack.append(node.lower)  # type: ignore[attr-defined]
        if node.upper is not None:  # type: ignore[attr-defined]
            stack.append(node.upper)  # type: ignore[attr-defined]
        if node.step is not None:  # type: ignore[attr-defined]
            stack.append(node.step)  # type: ignore[attr-defined]
    elif t is _Starred or t is _Await or t is _FormattedValue:
        stack.append(node.value)  # type: ignore[attr-defined]
    elif t is _JoinedStr:
        stack.extend(node.values)  # type: ignore[attr-defined]
    elif t is _NamedExpr:
        stack.append(node.target)  # type: ignore[attr-defined]
        stack.append(node.value)  # type: ignore[attr-defined]
    elif t is _Lambda:
        stack.append(node.body)  # type: ignore[attr-defined]
    elif t is _ListComp or t is _SetComp or t is _GeneratorExp:
        stack.append(node.elt)  # type: ignore[attr-defined]
        for gen in node.generators:  # type: ignore[attr-defined]
            stack.append(gen.iter)
            stack.extend(gen.ifs)
    elif t is _DictComp:
        stack.append(node.key)  # type: ignore[attr-defined]
        stack.append(node.value)  # type: ignore[attr-defined]
        for gen in node.generators:  # type: ignore[attr-defined]
            stack.append(gen.iter)
            stack.extend(gen.ifs)
    else:
        for child in ast.iter_child_nodes(node):
            stack.append(child)


def _assigned_names(target: ast.AST) -> list[str]:
    t = type(target)
    if t is _Name:
        return [target.id]  # type: ignore[attr-defined]
    out: list[str] = []
    stack: list[ast.AST] = [target]
    while stack:
        n = stack.pop()
        tn = type(n)
        if tn is _Name:
            if type(n.ctx) is _Store:  # type: ignore[attr-defined]
                out.append(n.id)  # type: ignore[attr-defined]
        elif tn is _Tuple or tn is _List:
            stack.extend(n.elts)  # type: ignore[attr-defined]
        elif tn is _Starred:
            stack.append(n.value)  # type: ignore[attr-defined]
    return out


def _collect_expr_names(expr: ast.AST) -> set[str]:
    names: set[str] = set()
    stack: list[ast.AST] = [expr]
    while stack:
        n = stack.pop()
        if type(n) is _Name:
            names.add(n.id)  # type: ignore[attr-defined]
        else:
            _push_expr_children(n, stack)
    return names


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        type(stmt) is _Expr
        and type(stmt.value) is _Constant
        and type(stmt.value.value) is str
    )


def _exec_body_stmts(body: list[ast.stmt]) -> list[ast.stmt]:
    start = 1 if (body and _is_docstring_stmt(body[0])) else 0
    return [s for s in body[start:] if not (type(s) is _AnnAssign and s.value is None)]


def _body_always_exits(stmts: list[ast.stmt]) -> bool:
    for s in stmts:
        ts = type(s)
        if ts is _Return or ts is _Raise:
            return True
        if ts is _If and s.orelse:
            if _body_always_exits(s.body) and _body_always_exits(s.orelse):
                return True
        elif ts is _Try:
            if s.finalbody and _body_always_exits(s.finalbody):
                return True
            if s.handlers and _body_always_exits(s.body) and all(
                _body_always_exits(h.body) for h in s.handlers
            ):
                return True
    return False


def _stmts_has_break_or_continue(stmts: list[ast.stmt]) -> bool:
    stack: list[ast.stmt] = list(stmts)
    while stack:
        s = stack.pop()
        ts = type(s)
        if ts is _Break or ts is _Continue:
            return True
        if ts is _If:
            stack.extend(s.body)
            stack.extend(s.orelse)
        elif ts is _Try:
            stack.extend(s.body)
            stack.extend(s.orelse)
            stack.extend(s.finalbody)
            for h in s.handlers:
                stack.extend(h.body)
        elif ts is _With or ts is _AsyncWith:
            stack.extend(s.body)
    return False


def extract_biomarker_features_fast(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    cutoffs: dict[str, float] | None = None,
    return_evidence: bool = False,
) -> dict[str, float] | tuple[dict[str, float], dict[str, list[int]]]:
    """Ultra-fast single-pass pure-stdlib extractor for all 55 annotation/comment-invariant biomarkers."""
    tau_rel = float(cutoffs["tau_rel_depth"]) if cutoffs and "tau_rel_depth" in cutoffs else 0.35
    tau_nest = float(cutoffs["tau_nesting"]) if cutoffs and "tau_nesting" in cutoffs else 2.0
    tau_dg = float(cutoffs["tau_deref_guard"]) if cutoffs and "tau_deref_guard" in cutoffs else 2.0
    tau_try = float(cutoffs["tau_try_span"]) if cutoffs and "tau_try_span" in cutoffs else 5.0
    tau_reuse = float(cutoffs["tau_reuse_dist"]) if cutoffs and "tau_reuse_dist" in cutoffs else 0.30

    fn = func_node
    exec_top = _exec_body_stmts(fn.body)
    evidence: dict[str, list[int]] = {}

    def _mark(feat: str, node: ast.AST) -> None:
        if not return_evidence:
            return
        ln = getattr(node, "lineno", 0) or 0
        if ln > 0:
            lst = evidence.get(feat)
            if lst is None:
                evidence[feat] = [ln]
            elif ln not in lst and len(lst) < 8:
                lst.append(ln)

    args_obj = fn.args
    param_names: list[str] = [
        a.arg
        for a in (args_obj.posonlyargs + args_obj.args + args_obj.kwonlyargs)
        if a.arg != "self" and a.arg != "cls"
    ]
    if args_obj.vararg is not None:
        param_names.append(args_obj.vararg.arg)
    if args_obj.kwarg is not None:
        param_names.append(args_obj.kwarg.arg)
    param_set = set(param_names)

    mutable_default_flag = 0.0
    for d in args_obj.defaults:
        td = type(d)
        if td is _List or td is _Dict or td is _Set or td is _Call:
            mutable_default_flag = 1.0
            break
    if mutable_default_flag == 0.0:
        for d in args_obj.kw_defaults:
            if d is not None:
                td = type(d)
                if td is _List or td is _Dict or td is _Set or td is _Call:
                    mutable_default_flag = 1.0
                    break
    if mutable_default_flag > 0.0:
        _mark("mutable_default_arg_flag", fn)

    # State trackers
    nullable_vars: set[str] = set()
    regex_vars: set[str] = set()
    guarded_none_vars: set[str] = set()
    guarded_any_vars: set[str] = set()
    guarded_in_vars: set[str] = set()
    guarded_type_len_vars: set[str] = set()
    copied_params: set[str] = set()
    mutated_params: set[str] = set()
    used_risky_params: set[str] = set()
    validated_params: set[str] = set()
    aliased_params: set[str] = set()

    uncond_defined: set[str] = set(param_names) | {"self", "cls"}
    cond_only_defined: set[str] = set()
    completed_loop_vars: set[str] = set()
    first_def_step: dict[str, int] = {p: 0 for p in param_names}
    reuse_steps: list[int] = []
    guard_steps: list[int] = []
    assigned_all: set[str] = set()
    read_all: set[str] = set()
    finally_exit_flag = 0.0
    eq_bool_or_none_flag = 0.0
    assert_tuple_or_useless_flag = 0.0
    dup_key_or_branch_flag = 0.0

    stmt_count = 0
    max_nest = 0
    cond_only_reads = 0
    total_local_reads = 0

    nullable_total = 0
    nullable_unguarded_deref = 0
    subscript_read_total = 0
    subscript_unguarded = 0
    lit_idx_total = 0
    lit_idx_unguarded = 0
    none_cmp_count = 0
    decision_count = 0
    defensive_guard_count = 0
    risky_op_count = 0
    chained_attr_total = 0
    chained_attr_excess = 0

    except_total = 0
    bare_except_cnt = 0
    bare_or_broad_except = 0
    swallowed_except = 0
    specific_good_except = 0
    max_try_span = 0
    raise_in_except_total = 0
    raise_missing_from = 0
    try_total = 0
    try_no_finally_swallow = 0
    io_parse_total = 0
    io_parse_unhandled = 0

    ret_kind_set: set[str] = set()
    ret_count = 0
    has_value_return = False
    has_bare_or_none_return = False
    if_total = 0
    if_no_else_non_exit = 0
    if_complete = 0
    unreachable_flag = 0.0

    falsy_check_total = 0
    falsy_bare_if = 0
    eq_none_flag = 0.0
    is_literal_flag = 0.0
    type_eq_flag = 0.0
    boolop_total = 0
    mixed_boolop = 0
    negated_cond_count = 0
    div_total = 0
    div_unguarded = 0
    float_eq_count = 0
    cmp_total = 0
    boundary_cmp_count = 0

    mutate_iterated_flag = 0.0
    subscript_assign_total = 0
    subscript_assign_uninit = 0
    global_nonlocal_flag = 0.0

    late_binding_flag = 0.0
    loop_var_post_use = 0.0
    loop_total = 0
    range_len_count = 0
    nested_loop_bc_flag = 0.0

    resource_total = 0
    resource_in_with = 0
    resource_outside_with = 0
    async_blocking_flag = 0.0
    state_no_finally_flag = 0.0

    split_total = 0
    split_unsafe = 0
    encode_decode_risk = 0
    has_str_lit = False
    has_bytes_lit = False
    regex_group_unchecked = 0.0
    manual_path_flag = 0.0

    top_n = len(exec_top)
    early_cutoff = max(1, math.ceil(0.35 * top_n))
    early_guard_returns = 0
    for s in exec_top[:early_cutoff]:
        if type(s) is _If and not s.orelse and s.body:
            tlast = type(s.body[-1])
            if tlast is _Return or tlast is _Raise or tlast is _Break or tlast is _Continue:
                early_guard_returns += 1

    is_async_fn = type(fn) is _AsyncFunctionDef
    has_await = False

    def _inspect_expr(
        expr: ast.AST,
        in_try: bool,
        in_with_item: bool,
        active_loops: set[str],
        collect_guards: bool = False,
    ) -> tuple[set[str], set[str], set[str], set[str], bool]:
        nonlocal nullable_total, nullable_unguarded_deref, subscript_read_total, subscript_unguarded
        nonlocal lit_idx_total, lit_idx_unguarded, none_cmp_count, defensive_guard_count, risky_op_count
        nonlocal chained_attr_total, chained_attr_excess, io_parse_total, io_parse_unhandled
        nonlocal eq_none_flag, is_literal_flag, type_eq_flag, boolop_total, mixed_boolop
        nonlocal div_total, div_unguarded, float_eq_count, cmp_total, boundary_cmp_count
        nonlocal late_binding_flag, loop_var_post_use, total_local_reads, cond_only_reads
        nonlocal resource_total, resource_in_with, resource_outside_with, async_blocking_flag
        nonlocal split_total, split_unsafe, encode_decode_risk, has_str_lit, has_bytes_lit
        nonlocal regex_group_unchecked, manual_path_flag, range_len_count, has_await, mutate_iterated_flag
        nonlocal eq_bool_or_none_flag, dup_key_or_branch_flag

        ng: set[str] = set()
        tg: set[str] = set()
        ig: set[str] = set()
        tlg: set[str] = set()
        has_neg = False

        cur_step = stmt_count
        stack: list[ast.AST] = [expr]
        while stack:
            n = stack.pop()
            tn = type(n)
            if tn is _Name:
                nid = n.id
                if collect_guards:
                    tg.add(nid)
                if type(n.ctx) is _Load:
                    read_all.add(nid)
                    total_local_reads += 1
                    if nid in cond_only_defined and nid not in uncond_defined:
                        cond_only_reads += 1
                        _mark("conditional_only_def_use_ratio", n)
                    if nid in completed_loop_vars and nid not in uncond_defined:
                        loop_var_post_use = 1.0
                        _mark("loop_var_post_use_flag", n)
                    def_st = first_def_step.get(nid)
                    if def_st is not None:
                        reuse_steps.append(cur_step - def_st)
                continue

            if tn is _Constant:
                tv = type(n.value)
                if tv is str:
                    has_str_lit = True
                elif tv is bytes:
                    has_bytes_lit = True
                continue

            if tn is _Await:
                has_await = True
                stack.append(n.value)
                continue

            if tn is _Subscript:
                stack.append(n.value)
                stack.append(n.slice)
                if type(n.ctx) is _Load:
                    subscript_read_total += 1
                    risky_op_count += 1
                    bn = _base_name(n.value)
                    if bn in param_set:
                        used_risky_params.add(bn)
                    guarded = in_try or (
                        bn is not None
                        and (bn in guarded_in_vars or bn in guarded_type_len_vars or bn in guarded_any_vars)
                    )
                    if not guarded:
                        subscript_unguarded += 1
                        _mark("unguarded_subscript_ratio", n)
                    if (
                        bn is not None
                        and bn in nullable_vars
                        and bn not in guarded_none_vars
                        and bn not in guarded_any_vars
                        and not in_try
                    ):
                        nullable_unguarded_deref += 1
                        _mark("unguarded_get_or_regex_deref_rate", n)
                    sl = n.slice
                    if type(sl) is _Constant and type(sl.value) is int and sl.value in (0, 1, -1):
                        lit_idx_total += 1
                        if not guarded:
                            lit_idx_unguarded += 1
                            _mark("unguarded_index_zero_or_neg_ratio", n)
                    nv = n.value
                    if type(nv) is _Call:
                        if type(nv.func) is _Attribute and nv.func.attr in ("split", "rsplit"):
                            split_total += 1
                            if not in_try:
                                split_unsafe += 1
                                _mark("split_index_unsafe_ratio", n)
                        if _is_nullable_call(nv) and not in_try:
                            nullable_total += 1
                            nullable_unguarded_deref += 1
                            _mark("unguarded_get_or_regex_deref_rate", n)
                continue

            if tn is _Attribute:
                stack.append(n.value)
                nv = n.value
                tnv = type(nv)
                if tnv is _Attribute:
                    depth = 2
                    cur = nv.value
                    while type(cur) is _Attribute:
                        depth += 1
                        cur = cur.value
                    chained_attr_total += 1
                    bn = _base_name(nv)
                    if bn in param_set:
                        used_risky_params.add(bn)
                    if (
                        depth >= 3
                        and not in_try
                        and (bn is None or (bn not in guarded_none_vars and bn not in guarded_type_len_vars))
                    ):
                        chained_attr_excess += 1
                        risky_op_count += 1
                        _mark("chained_attr_depth_excess", n)
                elif tnv is _Name:
                    vname = nv.id
                    if (
                        vname in nullable_vars
                        and vname not in guarded_none_vars
                        and vname not in guarded_any_vars
                        and not in_try
                    ):
                        nullable_unguarded_deref += 1
                        _mark("unguarded_get_or_regex_deref_rate", n)
                    if (
                        vname in regex_vars
                        and n.attr in _REGEX_ATTRS
                        and vname not in guarded_none_vars
                        and vname not in guarded_any_vars
                        and not in_try
                    ):
                        regex_group_unchecked = 1.0
                        _mark("regex_unchecked_group_flag", n)
                elif tnv is _Call and not in_try:
                    if _is_nullable_call(nv):
                        nullable_total += 1
                        nullable_unguarded_deref += 1
                        _mark("unguarded_get_or_regex_deref_rate", n)
                    if _call_name(nv) in _REGEX_CALLS and n.attr in _REGEX_ATTRS:
                        regex_group_unchecked = 1.0
                        _mark("regex_unchecked_group_flag", n)
                continue

            if tn is _Call:
                stack.append(n.func)
                stack.extend(n.args)
                for kw in n.keywords:
                    stack.append(kw.value)
                cname = _call_name(n)
                if cname in _NULLABLE_CALLS or (
                    (cname == "getattr" and len(n.args) >= 3 and _is_none_const(n.args[2]))
                    or (cname == "next" and len(n.args) >= 2 and _is_none_const(n.args[1]))
                ):
                    nullable_total += 1
                    if cname == "get":
                        defensive_guard_count += 1
                if cname in _DEFENSIVE_CALLS:
                    defensive_guard_count += 1
                    if collect_guards and n.args:
                        bn = _base_name(n.args[0])
                        if bn:
                            tlg.add(bn)
                elif cname == "getattr" and len(n.args) >= 3:
                    defensive_guard_count += 1
                if cname in _COPY_CALLS or (cname in ("list", "dict", "set") and n.args):
                    if n.args and type(n.args[0]) is _Name and n.args[0].id in param_set:
                        copied_params.add(n.args[0].id)
                    elif type(n.func) is _Attribute and type(n.func.value) is _Name and n.func.value.id in param_set:
                        copied_params.add(n.func.value.id)
                if cname in _MUTATING_METHODS and type(n.func) is _Attribute:
                    bn = _base_name(n.func.value)
                    if bn in param_set and bn not in copied_params:
                        mutated_params.add(bn)
                        _mark("mutate_param_inplace_ratio", n)
                    if bn in active_loops:
                        mutate_iterated_flag = 1.0
                        _mark("mutate_iterated_container_flag", n)
                if cname in _RISKY_PARSE_IO_CALLS:
                    io_parse_total += 1
                    risky_op_count += 1
                    if not in_try and not (
                        n.args
                        and (_base_name(n.args[0]) in guarded_type_len_vars or _base_name(n.args[0]) in guarded_none_vars)
                    ):
                        io_parse_unhandled += 1
                        _mark("unhandled_io_parse_call_ratio", n)
                if cname in _RESOURCE_CALLS:
                    resource_total += 1
                    if in_with_item:
                        resource_in_with += 1
                    else:
                        resource_outside_with += 1
                        _mark("resource_outside_with_flag", n)
                if (cname == "encode" or cname == "decode") and not n.args and not n.keywords:
                    encode_decode_risk += 1
                    _mark("str_bytes_mix_or_decode_risk", n)
                if cname in _PATH_STRIP_CALLS and n.args:
                    a0 = n.args[0]
                    if type(a0) is _Constant and a0.value in _PATH_SEP_LITS:
                        manual_path_flag = 1.0
                        _mark("manual_path_concat_flag", n)
                if cname == "range" and n.args:
                    for a in n.args:
                        ta = type(a)
                        if ta is _Call and _call_name(a) == "len":
                            range_len_count += 1
                            _mark("range_len_indexing_ratio", n)
                            break
                        if ta is _BinOp and (
                            (type(a.left) is _Call and _call_name(a.left) == "len")
                            or (type(a.right) is _Call and _call_name(a.right) == "len")
                        ):
                            range_len_count += 1
                            _mark("range_len_indexing_ratio", n)
                            break
                if is_async_fn:
                    if cname in ("sleep", "open", "urlopen") or (
                        type(n.func) is _Attribute
                        and type(n.func.value) is _Name
                        and n.func.value.id == "requests"
                    ):
                        async_blocking_flag = 1.0
                        _mark("async_blocking_or_unawaited_risk", n)
                continue

            if tn is _Compare:
                stack.append(n.left)
                stack.extend(n.comparators)
                cmp_total += 1
                left = n.left
                is_type_call = type(left) is _Call and _call_name(left) == "type"
                for op, comp in zip(n.ops, n.comparators):
                    top = type(op)
                    if top is _Is or top is _IsNot:
                        if top is _IsNot and not (_is_none_const(comp) or _is_none_const(left)):
                            has_neg = True
                        if _is_none_const(comp):
                            none_cmp_count += 1
                            defensive_guard_count += 1
                            if collect_guards and type(left) is _Name:
                                ng.add(left.id)
                        elif _is_none_const(left):
                            none_cmp_count += 1
                            defensive_guard_count += 1
                            if collect_guards and type(comp) is _Name:
                                ng.add(comp.id)
                        elif type(comp) is _Constant and type(comp.value) is not bool and comp.value is not None:
                            is_literal_flag = 1.0
                            _mark("is_literal_antipattern_flag", n)
                        if is_type_call:
                            type_eq_flag = 1.0
                            _mark("type_eq_instead_of_isinstance", n)
                    elif top is _Eq or top is _NotEq:
                        if top is _NotEq:
                            has_neg = True
                        if _is_none_const(comp) or _is_none_const(left):
                            eq_none_flag = 1.0
                            eq_bool_or_none_flag = 1.0
                            _mark("eq_none_antipattern_flag", n)
                            _mark("eq_bool_or_none_flag", n)
                        if (type(comp) is _Constant and type(comp.value) is bool) or (
                            type(left) is _Constant and type(left.value) is bool
                        ):
                            eq_bool_or_none_flag = 1.0
                            _mark("eq_bool_or_none_flag", n)
                        if is_type_call:
                            type_eq_flag = 1.0
                            _mark("type_eq_instead_of_isinstance", n)
                        if (type(comp) is _Constant and type(comp.value) is float) or (
                            type(left) is _Constant and type(left.value) is float
                        ):
                            float_eq_count += 1
                            _mark("float_eq_or_zero_div_risk", n)
                        if collect_guards:
                            for side in (left, comp):
                                if type(side) is _Call and _call_name(side) == "len" and side.args:
                                    bn = _base_name(side.args[0])
                                    if bn:
                                        tlg.add(bn)
                    elif top is _In or top is _NotIn:
                        if top is _NotIn:
                            has_neg = True
                        if collect_guards:
                            bn = _base_name(comp)
                            if bn:
                                ig.add(bn)
                            if type(left) is _Name:
                                ig.add(left.id)
                    elif top is _Lt or top is _LtE or top is _Gt or top is _GtE:
                        for side in (left, comp):
                            ts = type(side)
                            if ts is _Call and _call_name(side) == "len":
                                boundary_cmp_count += 1
                                _mark("boundary_comparison_ratio", n)
                                if collect_guards and side.args:
                                    bn = _base_name(side.args[0])
                                    if bn:
                                        tlg.add(bn)
                                break
                            if ts is _BinOp and (type(side.op) is _Add or type(side.op) is _Sub):
                                boundary_cmp_count += 1
                                _mark("boundary_comparison_ratio", n)
                                break
                continue

            if tn is _BoolOp:
                stack.extend(n.values)
                boolop_total += 1
                op_t = type(n.op)
                n_vals = len(n.values)
                mixed = False
                for v in n.values:
                    tv = type(v)
                    if tv is _BoolOp and type(v.op) is not op_t:
                        mixed = True
                        break
                    if n_vals >= 3 and tv is _UnaryOp and type(v.op) is _Not:
                        mixed = True
                        break
                if mixed:
                    mixed_boolop += 1
                    _mark("mixed_boolop_precedence_ratio", n)
                continue

            if tn is _UnaryOp:
                if type(n.op) is _Not:
                    has_neg = True
                stack.append(n.operand)
                continue

            if tn is _BinOp:
                stack.append(n.left)
                stack.append(n.right)
                top = type(n.op)
                if top is _Div or top is _FloorDiv or top is _Mod:
                    div_total += 1
                    risky_op_count += 1
                    if type(n.right) is not _Constant:
                        bn = _base_name(n.right)
                        if bn in param_set:
                            used_risky_params.add(bn)
                        if not in_try and (bn is None or (bn not in guarded_any_vars and bn not in guarded_type_len_vars)):
                            div_unguarded += 1
                            _mark("float_eq_or_zero_div_risk", n)
                elif top is _Add:
                    for side in (n.left, n.right):
                        if type(side) is _Constant and type(side.value) is str and ("/" in side.value or "\\" in side.value):
                            manual_path_flag = 1.0
                            _mark("manual_path_concat_flag", n)
                            break
                continue

            if tn is _Lambda:
                stack.append(n.body)
                if active_loops:
                    bound = {a.arg for a in n.args.args} | {a.arg for a in n.args.kwonlyargs}
                    if (_collect_expr_names(n.body) & active_loops) - bound:
                        late_binding_flag = 1.0
                        _mark("late_binding_closure_flag", n)
                continue

            if tn is _Dict:
                seen_k: set[Any] = set()
                for k in n.keys:
                    if k is not None:
                        stack.append(k)
                        if type(k) is _Constant and type(k.value) in (str, int, bytes):
                            if k.value in seen_k:
                                dup_key_or_branch_flag = 1.0
                                _mark("duplicate_key_or_branch_flag", n)
                            else:
                                seen_k.add(k.value)
                stack.extend(n.values)
                continue

            _push_expr_children(n, stack)

        return ng, tg, ig, tlg, has_neg

    def _walk_stmts(
        stmts: list[ast.stmt],
        in_try: bool,
        in_branch: bool,
        active_loops: set[str],
        loop_depth: int,
        ctrl_depth: int,
        in_except: bool,
    ) -> None:
        nonlocal stmt_count, max_nest, decision_count, defensive_guard_count, if_total
        nonlocal if_no_else_non_exit, if_complete, unreachable_flag, falsy_check_total, falsy_bare_if
        nonlocal negated_cond_count, has_value_return, has_bare_or_none_return, ret_count
        nonlocal except_total, bare_except_cnt, bare_or_broad_except, swallowed_except, specific_good_except
        nonlocal max_try_span, raise_in_except_total, raise_missing_from, try_total
        nonlocal try_no_finally_swallow, mutate_iterated_flag, subscript_assign_total
        nonlocal subscript_assign_uninit, global_nonlocal_flag, late_binding_flag, loop_total
        nonlocal nested_loop_bc_flag, state_no_finally_flag, split_total, split_unsafe
        nonlocal finally_exit_flag, assert_tuple_or_useless_flag, dup_key_or_branch_flag

        if ctrl_depth > max_nest:
            max_nest = ctrl_depth

        exited = False
        for stmt in stmts:
            ts = type(stmt)
            if ts is _AnnAssign and stmt.value is None:
                continue

            cur_step = stmt_count
            stmt_count += 1

            if exited:
                unreachable_flag = 1.0
                _mark("unreachable_after_exit_flag", stmt)
            if ts is _Return or ts is _Raise or ts is _Break or ts is _Continue:
                exited = True

            if ts is _Return:
                ret_count += 1
                val = stmt.value
                if val is None or _is_none_const(val):
                    has_bare_or_none_return = True
                    ret_kind_set.add("None")
                    _mark("mixed_return_value_and_bare", stmt)
                else:
                    has_value_return = True
                    ret_kind_set.add(type(val).__name__)
                    _inspect_expr(val, in_try, False, active_loops)
            elif ts is _Assign or ts is _AugAssign or ts is _AnnAssign:
                val = stmt.value
                assert val is not None
                _inspect_expr(val, in_try, False, active_loops)
                targets = stmt.targets if ts is _Assign else (stmt.target,)
                is_aug = ts is _AugAssign
                val_is_nullable = _is_nullable_call(val)
                val_is_regex = val_is_nullable and _call_name(val) in _REGEX_CALLS  # type: ignore[arg-type]
                val_is_none = _is_none_const(val)
                val_is_split = (
                    type(val) is _Call
                    and type(val.func) is _Attribute
                    and val.func.attr in ("split", "rsplit")
                )
                for tgt in targets:
                    tt = type(tgt)
                    if val_is_split and (tt is _Tuple or tt is _List):
                        split_total += 1
                        if not in_try:
                            split_unsafe += 1
                            _mark("split_index_unsafe_ratio", stmt)
                    if tt is _Subscript:
                        subscript_assign_total += 1
                        bn = _base_name(tgt.value)
                        if bn in param_set and bn not in copied_params:
                            mutated_params.add(bn)
                            _mark("mutate_param_inplace_ratio", stmt)
                        if bn in active_loops:
                            mutate_iterated_flag = 1.0
                            _mark("mutate_iterated_container_flag", stmt)
                        if (type(tgt.value) is _Subscript or is_aug) and (
                            bn is None or bn not in guarded_in_vars
                        ) and not in_try:
                            subscript_assign_uninit += 1
                            _mark("subscript_assign_without_init_ratio", stmt)
                    elif tt is _Attribute:
                        bn = _base_name(tgt.value)
                        if bn in param_set and bn not in copied_params:
                            mutated_params.add(bn)
                            _mark("mutate_param_inplace_ratio", stmt)
                        if type(val) is _Name and val.id in param_set and val.id not in copied_params:
                            aliased_params.add(val.id)
                    names = _assigned_names(tgt)
                    for nm in names:
                        assigned_all.add(nm)
                        if nm not in first_def_step:
                            first_def_step[nm] = stmt_count
                        if in_branch:
                            if nm not in uncond_defined:
                                cond_only_defined.add(nm)
                        else:
                            uncond_defined.add(nm)
                        if val_is_nullable:
                            nullable_vars.add(nm)
                            if val_is_regex:
                                regex_vars.add(nm)
                        elif nm in nullable_vars and not val_is_none:
                            nullable_vars.discard(nm)
            elif ts is _If:
                if_total += 1
                decision_count += 1
                ng, tg, ig, tlg, has_neg = _inspect_expr(
                    stmt.test, in_try, False, active_loops, collect_guards=True
                )
                if param_set:
                    validated_params.update((ng | tg | ig | tlg) & param_set)
                if ng or tlg or ig:
                    guard_steps.append(cur_step)

                falsy_check_total += 1
                bare_name = None
                ttest = type(stmt.test)
                if ttest is _Name:
                    bare_name = stmt.test.id
                elif ttest is _UnaryOp and type(stmt.test.op) is _Not and type(stmt.test.operand) is _Name:
                    bare_name = stmt.test.operand.id
                if bare_name is not None and bare_name.lower() in _FALSY_PRONE_NAMES:
                    falsy_bare_if += 1
                    _mark("falsy_bare_if_ratio", stmt)

                if has_neg:
                    negated_cond_count += 1
                    _mark("negated_condition_ratio", stmt)

                is_guard_exit = False
                if stmt.body:
                    tlast = type(stmt.body[-1])
                    is_guard_exit = (
                        tlast is _Return or tlast is _Raise or tlast is _Break or tlast is _Continue
                    )
                if not stmt.orelse:
                    if not is_guard_exit:
                        if_no_else_non_exit += 1
                        _mark("if_without_else_ratio", stmt)
                    else:
                        if_complete += 1
                        guard_steps.append(cur_step)
                else:
                    if_complete += 1

                if not stmt.orelse and is_guard_exit:
                    guarded_none_vars.update(ng)
                    guarded_any_vars.update(tg)
                    guarded_in_vars.update(ig)
                    guarded_type_len_vars.update(tlg)
                    _walk_stmts(stmt.body, in_try, True, active_loops, loop_depth, ctrl_depth + 1, in_except)
                else:
                    added_ng = ng - guarded_none_vars
                    added_tg = tg - guarded_any_vars
                    added_ig = ig - guarded_in_vars
                    added_tlg = tlg - guarded_type_len_vars
                    guarded_none_vars.update(added_ng)
                    guarded_any_vars.update(added_tg)
                    guarded_in_vars.update(added_ig)
                    guarded_type_len_vars.update(added_tlg)
                    _walk_stmts(stmt.body, in_try, True, active_loops, loop_depth, ctrl_depth + 1, in_except)
                    if stmt.orelse:
                        or_depth = ctrl_depth if (len(stmt.orelse) == 1 and type(stmt.orelse[0]) is _If) else ctrl_depth + 1
                        _walk_stmts(stmt.orelse, in_try, True, active_loops, loop_depth, or_depth, in_except)
                    if added_ng:
                        guarded_none_vars.difference_update(added_ng)
                    if added_tg:
                        guarded_any_vars.difference_update(added_tg)
                    if added_ig:
                        guarded_in_vars.difference_update(added_ig)
                    if added_tlg:
                        guarded_type_len_vars.difference_update(added_tlg)
            elif ts is _Expr:
                ev = stmt.value
                tev = type(ev)
                if tev is _Compare or tev is _BinOp or tev is _BoolOp or tev is _Subscript or tev is _Name:
                    assert_tuple_or_useless_flag = 1.0
                    _mark("assert_tuple_or_useless_expr_flag", stmt)
                _inspect_expr(ev, in_try, False, active_loops)
            elif ts is _For or ts is _AsyncFor:
                loop_total += 1
                decision_count += 1
                _inspect_expr(stmt.iter, in_try, False, active_loops)
                ltargets = _assigned_names(stmt.target)
                assigned_all.update(ltargets)
                iter_base = _base_name(stmt.iter)
                next_loops = set(active_loops)
                if iter_base:
                    next_loops.add(iter_base)
                next_loops.update(ltargets)
                if loop_depth >= 1 and _stmts_has_break_or_continue(stmt.body):
                    nested_loop_bc_flag = 1.0
                    _mark("nested_loop_break_continue_risk", stmt)
                _walk_stmts(stmt.body, in_try, True, next_loops, loop_depth + 1, ctrl_depth + 1, in_except)
                if stmt.orelse:
                    _walk_stmts(stmt.orelse, in_try, True, active_loops, loop_depth, ctrl_depth + 1, in_except)
                completed_loop_vars.update(ltargets)
            elif ts is _While:
                loop_total += 1
                decision_count += 1
                _inspect_expr(stmt.test, in_try, False, active_loops)
                if loop_depth >= 1 and _stmts_has_break_or_continue(stmt.body):
                    nested_loop_bc_flag = 1.0
                    _mark("nested_loop_break_continue_risk", stmt)
                _walk_stmts(stmt.body, in_try, True, active_loops, loop_depth + 1, ctrl_depth + 1, in_except)
                if stmt.orelse:
                    _walk_stmts(stmt.orelse, in_try, True, active_loops, loop_depth, ctrl_depth + 1, in_except)
            elif ts is _Try:
                try_total += 1
                try_exec_len = sum(1 for s in stmt.body if not (type(s) is _AnnAssign and s.value is None))
                if try_exec_len > max_try_span:
                    max_try_span = try_exec_len
                if try_exec_len > tau_try:
                    _mark("try_body_span_excess", stmt)
                if not stmt.finalbody:
                    for s in stmt.body:
                        t_s = type(s)
                        if (t_s is _Assign or t_s is _AugAssign or t_s is _AnnAssign) and getattr(s, "value", None) is not None:
                            tgts = s.targets if t_s is _Assign else (s.target,)
                            for t_item in tgts:
                                if type(t_item) is _Attribute and type(t_item.value) is _Name and t_item.value.id == "self":
                                    state_no_finally_flag = 1.0
                                    _mark("state_cleanup_missing_finally", s)
                                    break
                _walk_stmts(stmt.body, True, True, active_loops, loop_depth, ctrl_depth + 1, in_except)
                local_swallow = False
                for h in stmt.handlers:
                    except_total += 1
                    ht = h.type
                    is_broad = (
                        ht is None
                        or (type(ht) is _Name and ht.id in _BROAD_EXCEPT_NAMES)
                        or (
                            type(ht) is _Tuple
                            and any(type(e) is _Name and e.id in _BROAD_EXCEPT_NAMES for e in ht.elts)
                        )
                    )
                    if ht is None:
                        bare_except_cnt += 1
                        _mark("bare_except_flag", h)
                    if is_broad:
                        bare_or_broad_except += 1
                        _mark("bare_or_broad_except_flag", h)
                    has_raise = False
                    has_log = False
                    is_trivial = True
                    for hs in h.body:
                        ths = type(hs)
                        if ths is _Raise:
                            has_raise = True
                            is_trivial = False
                        elif ths is _Expr:
                            if type(hs.value) is _Call and _call_name(hs.value) in _LOGGING_NAMES:
                                has_log = True
                                is_trivial = False
                            elif type(hs.value) is not _Constant:
                                is_trivial = False
                        elif ths is _Return:
                            if hs.value is not None and type(hs.value) is not _Constant:
                                is_trivial = False
                        elif ths is not _Pass and ths is not _Continue:
                            is_trivial = False
                    if is_trivial and not has_raise and not has_log:
                        swallowed_except += 1
                        local_swallow = True
                        _mark("swallowed_except_ratio", h)
                    elif not is_broad and (has_raise or has_log or not is_trivial):
                        specific_good_except += 1
                    _walk_stmts(h.body, in_try, True, active_loops, loop_depth, ctrl_depth + 1, True)
                if local_swallow and not stmt.finalbody:
                    try_no_finally_swallow += 1
                    _mark("except_no_cleanup_or_reraise", stmt)
                if stmt.orelse:
                    _walk_stmts(stmt.orelse, in_try, True, active_loops, loop_depth, ctrl_depth + 1, in_except)
                if stmt.finalbody:
                    for fs in stmt.finalbody:
                        tfs = type(fs)
                        if tfs is _Return or tfs is _Break or tfs is _Continue:
                            finally_exit_flag = 1.0
                            _mark("finally_exit_swallow_flag", fs)
                    _walk_stmts(stmt.finalbody, in_try, in_branch, active_loops, loop_depth, ctrl_depth + 1, in_except)
            elif ts is _With or ts is _AsyncWith:
                for item in stmt.items:
                    _inspect_expr(item.context_expr, in_try, True, active_loops)
                    if item.optional_vars is not None:
                        names = _assigned_names(item.optional_vars)
                        assigned_all.update(names)
                        if not in_branch:
                            uncond_defined.update(names)
                _walk_stmts(stmt.body, in_try, in_branch, active_loops, loop_depth, ctrl_depth + 1, in_except)
            elif ts is _Raise:
                if in_except and stmt.exc is not None:
                    raise_in_except_total += 1
                    if stmt.cause is None:
                        raise_missing_from += 1
                        _mark("raise_from_chain_ratio", stmt)
                if stmt.exc is not None:
                    _inspect_expr(stmt.exc, in_try, False, active_loops)
                if stmt.cause is not None:
                    _inspect_expr(stmt.cause, in_try, False, active_loops)
            elif ts is _Assert:
                if type(stmt.test) is _Tuple and len(stmt.test.elts) >= 1:
                    assert_tuple_or_useless_flag = 1.0
                    _mark("assert_tuple_or_useless_expr_flag", stmt)
                defensive_guard_count += 1
                ng, tg, ig, tlg, _ = _inspect_expr(stmt.test, in_try, False, active_loops, collect_guards=True)
                if param_set:
                    validated_params.update((ng | tg | ig | tlg) & param_set)
                guarded_none_vars.update(ng)
                guarded_any_vars.update(tg)
                guarded_in_vars.update(ig)
                guarded_type_len_vars.update(tlg)
                guard_steps.append(cur_step)
            elif ts is _Delete:
                for tgt in stmt.targets:
                    bn = _base_name(tgt)
                    if bn in param_set and bn not in copied_params:
                        mutated_params.add(bn)
                    if bn in active_loops:
                        mutate_iterated_flag = 1.0
                        _mark("mutate_iterated_container_flag", stmt)
            elif ts is _Global or ts is _Nonlocal:
                global_nonlocal_flag = 1.0
                _mark("global_or_nonlocal_mutation_flag", stmt)
            elif ts is _FunctionDef or ts is _AsyncFunctionDef:
                if active_loops:
                    inner_params = {a.arg for a in stmt.args.args} | {a.arg for a in stmt.args.kwonlyargs}
                    used_inner: set[str] = set()
                    for is_stmt in _exec_body_stmts(stmt.body):
                        for node_i in ast.walk(is_stmt):
                            if type(node_i) is _Name:
                                used_inner.add(node_i.id)
                    if (used_inner & active_loops) - inner_params:
                        late_binding_flag = 1.0
                        _mark("late_binding_closure_flag", stmt)

    _walk_stmts(exec_top, False, False, set(), 0, 0, False)

    total_stmts = max(stmt_count, 1)
    always_exits = _body_always_exits(exec_top)
    implicit_fallthrough = float(has_value_return and not always_exits)
    mixed_return = float(has_value_return and (has_bare_or_none_return or not always_exits))
    if implicit_fallthrough > 0.0 and exec_top:
        _mark("implicit_fallthrough_ratio", exec_top[-1])
        _mark("mixed_return_value_and_bare", exec_top[-1])
    ret_variance = float(max(0, len(ret_kind_set) - 1)) / float(max(ret_count, 1))

    exec_max_nest = float(max_nest)
    raw_deref_per_guard = float(risky_op_count) / float(1.0 + defensive_guard_count)
    mean_guard_depth = (
        float(sum(guard_steps)) / float(len(guard_steps) * total_stmts)
        if guard_steps
        else 1.0
    )
    mean_reuse_dist = (
        float(sum(reuse_steps)) / float(len(reuse_steps) * total_stmts)
        if reuse_steps
        else 0.0
    )

    shadowed = len(assigned_all & _SHADOW_BUILTINS)
    non_under_assigned = [nm for nm in assigned_all if not nm.startswith("_")]
    unused_assigned = sum(1 for nm in non_under_assigned if nm not in read_all)
    if is_async_fn and not has_await:
        async_blocking_flag = max(async_blocking_flag, 0.5)
        _mark("async_blocking_or_unawaited_risk", fn)

    feats: dict[str, float] = {
        "unguarded_get_or_regex_deref_rate": float(nullable_unguarded_deref) / float(max(nullable_total, 1)),
        "unguarded_subscript_ratio": float(subscript_unguarded) / float(max(subscript_read_total, 1)),
        "unguarded_index_zero_or_neg_ratio": float(lit_idx_unguarded) / float(max(lit_idx_total, 1)),
        "none_guard_per_branch": float(none_cmp_count) / float(max(decision_count, 1)),
        "defensive_guard_ratio": float(defensive_guard_count) / float(1.0 + risky_op_count),
        "early_guard_return_ratio": float(early_guard_returns) / float(max(early_cutoff, 1)),
        "chained_attr_depth_excess": float(chained_attr_excess) / float(max(chained_attr_total, 1)),
        "param_unguarded_use_ratio": float(len(used_risky_params - validated_params)) / float(max(len(param_set), 1)),
        "bare_or_broad_except_flag": float(bare_or_broad_except > 0),
        "bare_except_flag": float(bare_except_cnt > 0),
        "swallowed_except_ratio": float(swallowed_except) / float(max(except_total, 1)),
        "try_body_span_excess": max(0.0, float(max_try_span) - tau_try) / float(max(max_try_span, 1)),
        "specific_except_ratio": float(specific_good_except) / float(max(except_total, 1)),
        "raise_from_chain_ratio": float(raise_missing_from) / float(max(raise_in_except_total, 1)),
        "unhandled_io_parse_call_ratio": float(io_parse_unhandled) / float(max(io_parse_total, 1)),
        "except_no_cleanup_or_reraise": float(try_no_finally_swallow) / float(max(try_total, 1)),
        "mixed_return_value_and_bare": mixed_return,
        "implicit_fallthrough_ratio": implicit_fallthrough,
        "if_without_else_ratio": float(if_no_else_non_exit) / float(max(if_total, 1)),
        "unreachable_after_exit_flag": unreachable_flag,
        "return_path_variance": ret_variance,
        "else_completeness_ratio": float(if_complete) / float(max(if_total, 1)),
        "falsy_bare_if_ratio": float(falsy_bare_if) / float(max(falsy_check_total, 1)),
        "eq_none_antipattern_flag": eq_none_flag,
        "is_literal_antipattern_flag": is_literal_flag,
        "type_eq_instead_of_isinstance": type_eq_flag,
        "mixed_boolop_precedence_ratio": float(mixed_boolop) / float(max(boolop_total, 1)),
        "negated_condition_ratio": float(negated_cond_count) / float(max(if_total, 1)),
        "float_eq_or_zero_div_risk": float(div_unguarded + float_eq_count) / float(max(div_total + cmp_total, 1)),
        "boundary_comparison_ratio": float(boundary_cmp_count) / float(max(cmp_total, 1)),
        "mutable_default_arg_flag": mutable_default_flag,
        "mutate_param_inplace_ratio": float(len(mutated_params)) / float(max(len(param_set), 1)),
        "mutate_iterated_container_flag": mutate_iterated_flag,
        "subscript_assign_without_init_ratio": float(subscript_assign_uninit) / float(max(subscript_assign_total, 1)),
        "global_or_nonlocal_mutation_flag": global_nonlocal_flag,
        "alias_without_copy_ratio": float(len(aliased_params & mutated_params)) / float(max(len(param_set), 1)),
        "late_binding_closure_flag": late_binding_flag,
        "loop_var_post_use_flag": loop_var_post_use,
        "conditional_only_def_use_ratio": float(cond_only_reads) / float(max(total_local_reads, 1)),
        "range_len_indexing_ratio": float(range_len_count) / float(max(loop_total, 1)),
        "nested_loop_break_continue_risk": nested_loop_bc_flag,
        "shadowed_builtin_ratio": float(shadowed) / float(max(len(assigned_all), 1)),
        "resource_outside_with_flag": float(resource_outside_with > 0),
        "with_context_ratio": float(resource_in_with) / float(max(resource_total, 1)),
        "async_blocking_or_unawaited_risk": async_blocking_flag,
        "state_cleanup_missing_finally": state_no_finally_flag,
        "split_index_unsafe_ratio": float(split_unsafe) / float(max(split_total, 1)),
        "str_bytes_mix_or_decode_risk": float(encode_decode_risk > 0 or (has_str_lit and has_bytes_lit)),
        "regex_unchecked_group_flag": regex_group_unchecked,
        "manual_path_concat_flag": manual_path_flag,
        "relative_guard_position_mean": mean_guard_depth,
        "guard_depth_past_kink": max(0.0, mean_guard_depth - tau_rel),
        "nesting_depth_excess_kink": max(0.0, exec_max_nest - tau_nest),
        "deref_to_guard_ratio_kink": max(0.0, raw_deref_per_guard - tau_dg),
        "reuse_distance_norm_kink": max(0.0, mean_reuse_dist - tau_reuse),
        "exec_complexity_per_guard": float(decision_count + risky_op_count) / float(1.0 + defensive_guard_count),
        "unused_local_assign_ratio": float(unused_assigned) / float(max(len(non_under_assigned), 1)),
        "finally_exit_swallow_flag": finally_exit_flag,
        "eq_bool_or_none_flag": eq_bool_or_none_flag,
        "assert_tuple_or_useless_expr_flag": assert_tuple_or_useless_flag,
        "duplicate_key_or_branch_flag": dup_key_or_branch_flag,
    }
    if return_evidence:
        return feats, evidence
    return feats


DEFAULT_RULE_PATH = Path(__file__).resolve().parents[3] / "artifacts" / "distill_4b" / "distilled_rule.json"


def load_distilled_rule(path: str | Path | None = None) -> dict[str, Any]:
    """Load the frozen <=10-weight pure-AST biomarker rule JSON (stdlib json only)."""
    rule_path = Path(path) if path is not None else DEFAULT_RULE_PATH
    return json.loads(rule_path.read_text(encoding="utf-8"))


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def score_function_node(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    rule: dict[str, Any],
    return_evidence: bool = True,
) -> dict[str, Any]:
    """Score a parsed AST FunctionDef/AsyncFunctionDef using the frozen distilled pure-AST rule."""
    cutoffs = rule.get("stretch_cutoffs", DEFAULT_STRETCH_CUTOFFS)
    out = extract_biomarker_features_fast(func_node, cutoffs=cutoffs, return_evidence=return_evidence)
    if return_evidence:
        feats, evidence = out  # type: ignore[misc]
    else:
        feats = out  # type: ignore[assignment]
        evidence = {}

    fnames: list[str] = rule["feature_names"]
    means: list[float] = rule["scaler_mean"]
    scales: list[float] = rule["scaler_scale"]
    weights: list[float] = rule["weights"]
    logit = float(rule["intercept"])
    contribs: list[dict[str, Any]] = []
    for name, mu, sc, w in zip(fnames, means, scales, weights):
        val = float(feats[name])
        z = (val - float(mu)) / (float(sc) if abs(float(sc)) > 1e-12 else 1.0)
        delta = float(w) * z
        logit += delta
        if return_evidence:
            contribs.append(
                {
                    "feature": name,
                    "value": round(val, 4),
                    "weight": round(float(w), 4),
                    "logit_contribution": round(delta, 4),
                    "lines": evidence.get(name, []),
                    "description": FEATURE_DESCRIPTIONS.get(name, name),
                }
            )
    prob = _sigmoid(logit)
    if return_evidence:
        contribs.sort(key=lambda c: c["logit_contribution"], reverse=True)
    tier = "HIGH" if prob >= 0.65 else ("ELEVATED" if prob >= 0.50 else "LOW")
    return {
        "probability": round(prob, 5),
        "logit": round(logit, 5),
        "risk_tier": tier,
        "contributions": contribs,
    }


def score_function_source(
    source: str,
    rule: dict[str, Any],
    return_evidence: bool = True,
) -> dict[str, Any]:
    """Parse a standalone Python function string and score it with zero neural dependencies."""
    tree = ast.parse(source)
    for node in tree.body:
        if type(node) is _FunctionDef or type(node) is _AsyncFunctionDef:
            res = score_function_node(node, rule, return_evidence=return_evidence)
            res["name"] = node.name
            res["lineno"] = int(getattr(node, "lineno", 1) or 1)
            res["end_lineno"] = int(getattr(node, "end_lineno", res["lineno"]) or res["lineno"])
            return res
    raise ValueError("No top-level function definition found in source")


def score_batch_fast(
    sources: list[str],
    rule: dict[str, Any],
) -> tuple[list[float], dict[str, float]]:
    """Fast batch scoring + throughput benchmark for Gate 7 (>= 5,000 functions/sec on CPU)."""
    cutoffs = rule.get("stretch_cutoffs", DEFAULT_STRETCH_CUTOFFS)
    fnames: list[str] = rule["feature_names"]
    means: list[float] = rule["scaler_mean"]
    scales: list[float] = [float(s) if abs(float(s)) > 1e-12 else 1.0 for s in rule["scaler_scale"]]
    weights: list[float] = [float(w) for w in rule["weights"]]
    intercept = float(rule["intercept"])
    params = list(zip(fnames, means, scales, weights))

    probs: list[float] = []
    t0 = time.perf_counter()
    for src in sources:
        tree = ast.parse(src)
        fn = tree.body[0]
        feats = extract_biomarker_features_fast(fn, cutoffs=cutoffs, return_evidence=False)  # type: ignore[arg-type]
        logit = intercept
        for name, mu, sc, w in params:
            logit += w * ((feats[name] - mu) / sc)  # type: ignore[index]
        probs.append(_sigmoid(logit))
    dt = max(time.perf_counter() - t0, 1e-9)
    n = len(sources)
    return probs, {
        "n_functions": n,
        "elapsed_seconds": round(dt, 5),
        "functions_per_sec": round(n / dt, 1),
        "us_per_function": round((dt / max(n, 1)) * 1e6, 2),
    }


_SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".ruff_cache", "build", "dist"}


def scan_python_file(
    file_path: str | Path,
    rule: dict[str, Any],
    min_loc: int = 5,
) -> list[dict[str, Any]]:
    """Scan all functions/methods in a Python file and return ranked biomarker findings."""
    p = Path(file_path)
    try:
        src = p.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []

    def _visit(body: list[ast.stmt], prefix: str) -> None:
        for stmt in body:
            ts = type(stmt)
            if ts is ast.ClassDef:
                cls_p = f"{prefix}.{stmt.name}" if prefix else stmt.name
                _visit(stmt.body, cls_p)
            elif ts is _FunctionDef or ts is _AsyncFunctionDef:
                lno = int(getattr(stmt, "lineno", 1) or 1)
                end_lno = int(getattr(stmt, "end_lineno", lno) or lno)
                if (end_lno - lno + 1) < min_loc:
                    continue
                qname = f"{prefix}.{stmt.name}" if prefix else stmt.name
                scored = score_function_node(stmt, rule, return_evidence=True)
                findings.append(
                    {
                        "file": p.as_posix(),
                        "qualname": qname,
                        "lineno": lno,
                        "end_lineno": end_lno,
                        "loc": end_lno - lno + 1,
                        "probability": scored["probability"],
                        "logit": scored["logit"],
                        "risk_tier": scored["risk_tier"],
                        "top_biomarkers": [
                            c for c in scored["contributions"] if c["logit_contribution"] > 0.05
                        ][:4],
                    }
                )

    _visit(tree.body, "")
    return findings


def scan_path(
    target: str | Path,
    rule: dict[str, Any],
    min_loc: int = 5,
) -> dict[str, Any]:
    """Scan a .py file or directory recursively and rank all functions by biomarker risk."""
    p = Path(target)
    t0 = time.perf_counter()
    py_files: list[Path] = []
    if p.is_file():
        py_files = [p]
    elif p.is_dir():
        for f in sorted(p.rglob("*.py")):
            if any(part in _SKIP_DIRS for part in f.parts):
                continue
            py_files.append(f)
    else:
        raise FileNotFoundError(f"Path not found: {target}")

    all_findings: list[dict[str, Any]] = []
    for f in py_files:
        all_findings.extend(scan_python_file(f, rule, min_loc=min_loc))
    all_findings.sort(key=lambda r: r["probability"], reverse=True)
    dt = max(time.perf_counter() - t0, 1e-9)
    n_funcs = len(all_findings)
    return {
        "target": str(target),
        "files_scanned": len(py_files),
        "functions_scanned": n_funcs,
        "elapsed_seconds": round(dt, 4),
        "functions_per_sec": round(n_funcs / dt, 1) if n_funcs else 0.0,
        "findings": all_findings,
    }
