"""Pure-stdlib Python AST structural & dataflow-lite biomarker primitives + Literature complexity baselines.

Zero third-party dependencies (imports only Python standard library + standalone_rule).
Guarantees:
  1. Exact comment & docstring invariance via canonical AST docstring removal.
  2. Exact type-annotation invariance for all 55 semantic biomarker features (delegated to standalone_rule).
  3. Parameterizable manifold-stretch cutoff thresholds learned strictly on Discovery Train.
  4. Exact AST node-span lookup mapping character offsets to enclosing AST node types & line ranges.
"""

from __future__ import annotations

import ast
import copy
import math
from typing import Any

from neural_mri.distill.standalone_rule import (
    DEFAULT_STRETCH_CUTOFFS,
    FEATURE_DESCRIPTIONS,
    _exec_body_stmts,
    extract_biomarker_features_fast,
)

# Built-in / standard semantic names preserved in structural diff signatures
_SEMANTIC_NAMES: frozenset[str] = frozenset(
    {
        "get", "pop", "items", "keys", "values", "copy", "deepcopy", "append",
        "extend", "update", "remove", "clear", "discard", "setdefault", "close",
        "read", "write", "encode", "decode", "split", "rsplit", "strip", "lstrip",
        "rstrip", "join", "startswith", "endswith", "replace", "partition",
        "search", "match", "fullmatch", "group", "groups", "isinstance",
        "issubclass", "hasattr", "getattr", "setattr", "delattr", "callable",
        "len", "range", "enumerate", "zip", "open", "super", "type", "iter",
        "next", "any", "all", "min", "max", "sum", "int", "float", "str", "bytes",
        "list", "dict", "set", "tuple", "bool", "Exception", "BaseException",
        "ValueError", "TypeError", "KeyError", "IndexError", "AttributeError",
        "OSError", "IOError", "RuntimeError", "StopIteration", "LookupError",
        "ZeroDivisionError", "UnicodeError", "UnicodeDecodeError", "UnicodeEncodeError",
    }
)

LITERATURE_BASELINE_FEATURES: list[str] = [
    "lit_loc",
    "lit_mccabe",
    "lit_max_nesting",
    "lit_halstead_volume",
    "lit_total_ast_nodes",
    "lit_branch_density",
    "lit_param_count",
]


def _remove_docstrings_inplace(node: ast.AST) -> None:
    """Recursively remove leading string-literal docstrings from modules, classes, and functions."""
    for child in ast.walk(node):
        if isinstance(
            child,
            (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            body = getattr(child, "body", None)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                if len(body) > 1:
                    body.pop(0)
                else:
                    body[0] = ast.Pass()


def strip_comments_and_docstrings(source: str) -> str:
    """Deterministically strip all '#' comments and docstrings while preserving runtime AST & type hints."""
    tree = ast.parse(source)
    _remove_docstrings_inplace(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def parse_single_function(source: str) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]:
    """Parse a function source string, strip comments/docstrings, and return (func_node, canonical_src)."""
    clean_src = strip_comments_and_docstrings(source)
    tree = ast.parse(clean_src)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node, clean_src
    raise ValueError("Source does not contain a top-level FunctionDef or AsyncFunctionDef")


def strip_annotations_copy(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Return a deep copy of func_node with all PEP-484/526/695 type annotations removed."""
    fn = copy.deepcopy(func_node)

    class _AnnStripper(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            node.returns = None
            if hasattr(node, "type_params"):
                node.type_params = []
            for a in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                a.annotation = None
            if node.args.vararg is not None:
                node.args.vararg.annotation = None
            if node.args.kwarg is not None:
                node.args.kwarg.annotation = None
            return self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
            node.returns = None
            if hasattr(node, "type_params"):
                node.type_params = []
            for a in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                a.annotation = None
            if node.args.vararg is not None:
                node.args.vararg.annotation = None
            if node.args.kwarg is not None:
                node.args.kwarg.annotation = None
            return self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
            self.generic_visit(node)
            if node.value is not None:
                return ast.copy_location(
                    ast.Assign(targets=[node.target], value=node.value),
                    node,
                )
            return ast.copy_location(ast.Pass(), node)

    stripped = _AnnStripper().visit(fn)
    ast.fix_missing_locations(stripped)
    return stripped


def ast_structural_signature(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Canonical anonymized AST structural signature for filtering non-structural diffs."""
    fn = strip_annotations_copy(func_node)
    fn.name = "__FUNC__"
    fn.decorator_list = []

    class _Anon(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            v = node.value
            if v is None or isinstance(v, bool):
                return node
            if isinstance(v, str):
                return ast.Constant(value="__STR__")
            if isinstance(v, bytes):
                return ast.Constant(value=b"__B__")
            if isinstance(v, int):
                return ast.Constant(value=0)
            if isinstance(v, float):
                return ast.Constant(value=0.0)
            return ast.Constant(value="__CONST__")

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id not in _SEMANTIC_NAMES:
                node.id = "__VAR__"
            return node

        def visit_arg(self, node: ast.arg) -> ast.AST:
            node.arg = "__ARG__"
            node.annotation = None
            return node

        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            self.generic_visit(node)
            if node.attr not in _SEMANTIC_NAMES:
                node.attr = "__ATTR__"
            return node

        def visit_keyword(self, node: ast.keyword) -> ast.AST:
            self.generic_visit(node)
            if node.arg is not None and node.arg not in _SEMANTIC_NAMES:
                node.arg = "__KW__"
            return node

    anon = _Anon().visit(fn)
    return ast.dump(anon, include_attributes=False)


def classify_structural_diff_category(
    before_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    after_fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> str:
    """Post-hoc audit label for what structural AST mechanism changed between before and after."""
    b_fn = strip_annotations_copy(before_fn)
    a_fn = strip_annotations_copy(after_fn)

    def _counts(fn: ast.AST) -> dict[str, int]:
        c: dict[str, int] = {
            "try": 0, "except": 0, "with": 0, "return": 0, "if": 0,
            "none_cmp": 0, "subscript": 0, "boolop": 0, "cmp": 0, "loop": 0,
            "isinstance": 0, "get_call": 0,
        }
        for n in ast.walk(fn):
            if isinstance(n, ast.Try):
                c["try"] += 1
            elif isinstance(n, ast.ExceptHandler):
                c["except"] += 1
            elif isinstance(n, (ast.With, ast.AsyncWith)):
                c["with"] += 1
            elif isinstance(n, ast.Return):
                c["return"] += 1
            elif isinstance(n, (ast.If, ast.IfExp)):
                c["if"] += 1
            elif isinstance(n, ast.Subscript):
                c["subscript"] += 1
            elif isinstance(n, ast.BoolOp):
                c["boolop"] += 1
            elif isinstance(n, ast.Compare):
                c["cmp"] += 1
                if any(isinstance(op, (ast.Is, ast.IsNot)) for op in n.ops) and any(
                    isinstance(cp, ast.Constant) and cp.value is None for cp in n.comparators
                ):
                    c["none_cmp"] += 1
            elif isinstance(n, (ast.For, ast.AsyncFor, ast.While)):
                c["loop"] += 1
            elif isinstance(n, ast.Call):
                if isinstance(n.func, ast.Name) and n.func.id in ("isinstance", "hasattr", "getattr"):
                    c["isinstance"] += 1
                elif isinstance(n.func, ast.Attribute) and n.func.attr == "get":
                    c["get_call"] += 1
        return c

    bc, ac = _counts(b_fn), _counts(a_fn)
    if ac["try"] != bc["try"] or ac["except"] != bc["except"]:
        return "exception_handling"
    if ac["none_cmp"] != bc["none_cmp"]:
        return "none_guard"
    if ac["isinstance"] != bc["isinstance"]:
        return "type_or_attr_guard"
    if ac["with"] != bc["with"]:
        return "resource_context"
    if ac["get_call"] != bc["get_call"] or ac["subscript"] != bc["subscript"]:
        return "subscript_or_lookup"
    if ac["return"] != bc["return"]:
        return "return_path"
    if ac["if"] != bc["if"] or ac["boolop"] != bc["boolop"]:
        return "control_flow_guard"
    if ac["loop"] != bc["loop"]:
        return "loop_or_scoping"
    return "operator_or_expression"


def _max_control_nesting(node: ast.AST, depth: int = 0) -> int:
    ctrl = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)
    best = depth
    for child in ast.iter_child_nodes(node):
        next_d = depth + 1 if isinstance(child, ctrl) else depth
        sub = _max_control_nesting(child, next_d)
        if sub > best:
            best = sub
    return best


def _max_exec_control_nesting(stmts: list[ast.stmt], depth: int = 0) -> int:
    best = depth
    for s in stmts:
        if isinstance(s, ast.AnnAssign) and s.value is None:
            continue
        if isinstance(s, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            best = max(best, _max_exec_control_nesting(s.body, depth + 1))
            if s.orelse:
                if len(s.orelse) == 1 and isinstance(s.orelse[0], ast.If):
                    best = max(best, _max_exec_control_nesting(s.orelse, depth))
                else:
                    best = max(best, _max_exec_control_nesting(s.orelse, depth + 1))
        elif isinstance(s, ast.Try):
            best = max(best, _max_exec_control_nesting(s.body, depth + 1))
            for h in s.handlers:
                best = max(best, _max_exec_control_nesting(h.body, depth + 1))
            if s.orelse:
                best = max(best, _max_exec_control_nesting(s.orelse, depth + 1))
            if s.finalbody:
                best = max(best, _max_exec_control_nesting(s.finalbody, depth + 1))
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            best = max(best, _max_exec_control_nesting(s.body, depth + 1))
    return best


def compute_literature_baselines(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    canonical_src: str,
) -> dict[str, float]:
    """Compute standard textbook static complexity baselines on the function (preserving annotations)."""
    lines = [ln for ln in canonical_src.splitlines() if ln.strip()]
    loc = max(len(lines), 1)

    mccabe = 1
    branches = 0
    total_nodes = 0
    operators: list[str] = []
    operands: list[str] = []

    for n in ast.walk(func_node):
        total_nodes += 1
        if isinstance(n, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp)):
            mccabe += 1
            branches += 1
        elif isinstance(n, (ast.With, ast.AsyncWith)):
            mccabe += 1
        elif isinstance(n, ast.comprehension):
            mccabe += len(n.ifs)
            branches += len(n.ifs)
        elif isinstance(n, ast.BoolOp):
            mccabe += max(0, len(n.values) - 1)
            branches += 1
            operators.append(type(n.op).__name__)
        elif isinstance(n, (ast.BinOp, ast.UnaryOp, ast.AugAssign)):
            operators.append(type(n.op).__name__)
        elif isinstance(n, ast.Compare):
            for op in n.ops:
                operators.append(type(op).__name__)
        elif isinstance(n, (ast.Call, ast.Subscript, ast.Attribute, ast.Return, ast.Assign, ast.AnnAssign)):
            operators.append(type(n).__name__)
        elif isinstance(n, ast.Name):
            operands.append(n.id)
        elif isinstance(n, ast.Constant):
            operands.append(f"C:{type(n.value).__name__}:{repr(n.value)[:24]}")

    n1 = len(operators)
    n2 = len(operands)
    eta1 = len(set(operators))
    eta2 = len(set(operands))
    vocab = max(eta1 + eta2, 2)
    halstead_vol = float((n1 + n2) * math.log2(vocab))

    max_nest = _max_control_nesting(func_node, 0)
    args = func_node.args
    n_params = (
        len(args.posonlyargs)
        + len(args.args)
        + len(args.kwonlyargs)
        + (1 if args.vararg else 0)
        + (1 if args.kwarg else 0)
    )

    return {
        "lit_loc": float(loc),
        "lit_mccabe": float(mccabe),
        "lit_max_nesting": float(max_nest),
        "lit_halstead_volume": round(halstead_vol, 4),
        "lit_total_ast_nodes": float(total_nodes),
        "lit_branch_density": round(float(branches) / float(loc), 5),
        "lit_param_count": float(n_params),
    }


def extract_ast_biomarker_features(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    cutoffs: dict[str, float] | None = None,
    return_evidence: bool = False,
) -> dict[str, float] | tuple[dict[str, float], dict[str, list[int]]]:
    """Delegate directly to standalone_rule.extract_biomarker_features_fast for bit-exact parity."""
    return extract_biomarker_features_fast(
        func_node, cutoffs=cutoffs, return_evidence=return_evidence
    )


BIOMARKER_FEATURE_NAMES: list[str] = list(FEATURE_DESCRIPTIONS.keys())


def extract_all_features_from_source(
    source: str,
    cutoffs: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float], str]:
    """Parse raw function source, strip comments/docstrings, and return (biomarkers, literature_baselines, clean_src)."""
    fn, clean_src = parse_single_function(source)
    bio = extract_ast_biomarker_features(fn, cutoffs=cutoffs)
    assert isinstance(bio, dict)
    lit = compute_literature_baselines(fn, clean_src)
    return bio, lit, clean_src


def extract_stretch_axes_from_source(source: str) -> dict[str, float]:
    """Extract continuous structural axes x for Manifold Capacity Stretch kappa(x) computation."""
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    bio = extract_biomarker_features_fast(fn, cutoffs=DEFAULT_STRETCH_CUTOFFS)
    assert isinstance(bio, dict)
    exec_top = _exec_body_stmts(fn.body)
    max_try = max(
        (
            sum(1 for s in n.body if not (isinstance(s, ast.AnnAssign) and s.value is None))
            for n in ast.walk(fn)
            if isinstance(n, ast.Try)
        ),
        default=0,
    )
    return {
        "rel_guard_depth": float(bio["relative_guard_position_mean"]),
        "exec_max_nesting": float(_max_exec_control_nesting(exec_top, 0)),
        "deref_to_guard_ratio": float(bio["exec_complexity_per_guard"]),
        "try_body_span": float(max_try),
        "reuse_distance_norm": float(bio["reuse_distance_norm_kink"] + DEFAULT_STRETCH_CUTOFFS["tau_reuse_dist"]),
        "unguarded_subscript_ratio": float(bio["unguarded_subscript_ratio"]),
        "defensive_guard_ratio": float(bio["defensive_guard_ratio"]),
        "if_without_else_ratio": float(bio["if_without_else_ratio"]),
    }


def build_ast_char_span_index(source: str) -> list[dict[str, Any]]:
    """Build a sorted list of (char_start, char_end, lineno, end_lineno, col_offset, node_type) for a function."""
    lines = source.splitlines(keepends=True)
    line_starts: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln)
    line_starts.append(pos)

    tree = ast.parse(source)
    spans: list[dict[str, Any]] = []
    for n in ast.walk(tree):
        lno = getattr(n, "lineno", None)
        col = getattr(n, "col_offset", None)
        end_lno = getattr(n, "end_lineno", None)
        end_col = getattr(n, "end_col_offset", None)
        if lno is None or col is None or end_lno is None or end_col is None:
            continue
        if 1 <= lno <= len(lines) and 1 <= end_lno <= len(lines):
            c_start = line_starts[lno - 1] + col
            c_end = line_starts[end_lno - 1] + end_col
            if c_end > c_start:
                spans.append(
                    {
                        "char_start": int(c_start),
                        "char_end": int(c_end),
                        "lineno": int(lno),
                        "end_lineno": int(end_lno),
                        "col_offset": int(col),
                        "node_type": type(n).__name__,
                        "span_len": int(c_end - c_start),
                    }
                )
    spans.sort(key=lambda s: s["span_len"])
    return spans


def map_offset_to_ast_node(
    char_start: int,
    char_end: int,
    spans: list[dict[str, Any]],
) -> dict[str, Any]:
    """Map a tokenizer character span (char_start, char_end) to the tightest enclosing AST node."""
    mid = (char_start + char_end) // 2
    for sp in spans:
        if sp["char_start"] <= mid < sp["char_end"]:
            return {
                "lineno": sp["lineno"],
                "end_lineno": sp["end_lineno"],
                "col_offset": sp["col_offset"],
                "node_type": sp["node_type"],
            }
    return {"lineno": 1, "end_lineno": 1, "col_offset": 0, "node_type": "Module"}
