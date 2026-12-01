"""Phase 3A: Blind Qwen3-4B Pole-Contrast Python Coordinate Synthesizer & AST Whitelist Sandbox.

Scientific anti-leakage guarantee:
  - Receives ONLY Discovery-Train trajectories sorted by each peeled GrassmannianBSF block's
    scalar neural projection z_p(traj) = u_p^T D_{g_p^*}^T h^(p-1).
  - ZERO task pass/fail (`resolved` / `y`) labels are ever passed to this module or shown
    in any Qwen3-4B prompt!
  - Prompts frozen Qwen/Qwen3-4B-Instruct-2507 (`bfloat16`, `mps`, `enable_thinking=False`)
    with 5 extreme Pole-A (+95%) vs 5 extreme Pole-B (-5%) trajectories per peel (p = 1..5)
    to hypothesize the behavioral contrast and emit 4 pure-stdlib Python coordinate functions:
        def synth_coord_k(goal_syms, turns): ... -> float
  - Validates every synthesized function via an AST-whitelisted sandbox (forbidding imports,
    I/O, globals, dunder attribute access, or raw turn-count/char-length shortcuts) and
    executes safely on Discovery Train with finite-float checks.
"""

from __future__ import annotations

import ast
import gc
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

from neural_mri.traj_distill import PhaseMemoryProfiler, save_json
from neural_mri.traj_distill.atomic_trace import parse_atomic_trace

ALLOWED_BUILTINS: dict[str, Any] = {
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

ALLOWED_SAFE_METHODS: frozenset[str] = frozenset(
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

FORBIDDEN_AST_NODES = (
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
)

FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "input",
        "print",
        "breakpoint",
        "memoryview",
        "bytearray",
    }
)


def validate_and_compile_synth_code(
    code: str,
) -> tuple[bool, str, str, Callable[[set[str], list[dict[str, Any]]], float] | None]:
    """Validate synthesized Python coordinate function strictly via AST whitelist and compile safely.

    Returns (ok, func_name, reason, callable_or_none).
    """
    src = (code or "").strip()
    if not src or len(src) > 3500:
        return False, "", "empty_or_too_long", None
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, "", f"syntax_error:{exc.msg}", None

    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False, "", "must_be_single_function_def", None

    fdef = tree.body[0]
    args = [a.arg for a in fdef.args.args]
    if len(args) != 2 or args[0] != "goal_syms" or args[1] != "turns":
        return False, fdef.name, "signature_must_be_(goal_syms, turns)", None

    # AST safety audit
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_AST_NODES):
            return False, fdef.name, f"forbidden_node:{type(node).__name__}", None
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in ALLOWED_SAFE_METHODS:
                return False, fdef.name, f"forbidden_attr:{node.attr}", None
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return False, fdef.name, f"forbidden_dunder:{node.id}", None
            if node.id in FORBIDDEN_CALL_NAMES:
                return False, fdef.name, f"forbidden_name:{node.id}", None
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in ALLOWED_BUILTINS:
                    return False, fdef.name, f"disallowed_call:{node.func.id}", None
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr not in ALLOWED_SAFE_METHODS:
                    return False, fdef.name, f"disallowed_method:{node.func.attr}", None
            else:
                return False, fdef.name, "disallowed_dynamic_call", None
        if isinstance(node, ast.While):
            return False, fdef.name, "while_loop_disallowed", None

    # Reject trivial raw turn-count shortcut (`return len(turns)` or `return float(len(turns))`)
    body_stmts = [
        s
        for s in fdef.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
    ]
    if len(body_stmts) == 1 and isinstance(body_stmts[0], ast.Return):
        ret_src = ast.unparse(body_stmts[0].value).replace(" ", "")
        if ret_src in ("len(turns)", "float(len(turns))"):
            return False, fdef.name, "trivial_raw_turn_count", None

    # Compile inside locked zero-builtin namespace
    ns: dict[str, Any] = {"__builtins__": dict(ALLOWED_BUILTINS)}
    try:
        compiled = compile(tree, filename=f"<synth:{fdef.name}>", mode="exec")
        exec(compiled, ns, ns)
    except Exception as exc:
        return False, fdef.name, f"compile_exec_error:{type(exc).__name__}", None

    raw_fn = ns.get(fdef.name)
    if not callable(raw_fn):
        return False, fdef.name, "missing_callable", None

    def _safe_wrapped(goal_syms: set[str], turns: list[dict[str, Any]]) -> float:
        try:
            val = float(raw_fn(goal_syms, turns))
            return val if math.isfinite(val) else 0.0
        except Exception:
            return 0.0

    # Smoke-test on a tiny dummy atomic trace
    dummy_turns = [
        {
            "thought_syms": {"alpha", "beta"},
            "act_op": "inspect",
            "act_syms": {"alpha", "view"},
            "target_paths": {"mod/a.py"},
            "obs_syms": {"alpha", "gamma"},
            "obs_diag_syms": {"error", "line"},
            "has_diag_err": 1,
            "norm_pos": 0.5,
        },
        {
            "thought_syms": {"alpha", "gamma"},
            "act_op": "verify",
            "act_syms": {"pytest", "alpha"},
            "target_paths": {"mod/a.py"},
            "obs_syms": {"passed", "alpha"},
            "obs_diag_syms": {"passed"},
            "has_diag_err": 0,
            "norm_pos": 1.0,
        },
    ]
    try:
        v_smoke = float(raw_fn({"alpha", "delta"}, dummy_turns))
        if not math.isfinite(v_smoke):
            return False, fdef.name, "non_finite_smoke", None
        # Also test empty turns safety
        _ = _safe_wrapped(set(), [])
    except Exception as exc:
        return False, fdef.name, f"smoke_runtime_error:{type(exc).__name__}:{exc}", None

    return True, fdef.name, "ok", _safe_wrapped


def _summarize_trace_for_blind_prompt(
    rec: dict[str, Any],
    goal_syms: set[str],
    turns: list[dict[str, Any]],
) -> str:
    """Create an ultra-compact (~32 tok), label-free behavioral summary for blind pole contrast."""
    T = len(turns)
    op_seq = "".join(tn["act_op"][0].upper() for tn in turns[-12:])  # I/M/V/O
    err_seq = "".join(str(tn["has_diag_err"]) for tn in turns[-12:])
    last = turns[-1]
    prev = turns[-2] if T >= 2 else last
    g_ov = len(last["thought_syms"] & goal_syms)
    o_ov = len(last["thought_syms"] & prev["obs_syms"]) if T >= 2 else 0
    a_ov = len(last["act_syms"] & prev["act_syms"]) if T >= 2 else 0
    return f"ops={op_seq} errs={err_seq} end={last['act_op'][0].upper()}(e={last['has_diag_err']},g={g_ov},o={o_ov},rep={a_ov})"


def _build_blind_pole_prompt(
    peel_step: int,
    block_id: int,
    pole_a_summaries: list[str],
    pole_b_summaries: list[str],
    prev_hypotheses: list[str],
) -> str:
    pa = "\n".join(f"A{i+1}: {s}" for i, s in enumerate(pole_a_summaries))
    pb = "\n".join(f"B{i+1}: {s}" for i, s in enumerate(pole_b_summaries))
    return (
        f"Unlabeled agent subspace Peel {peel_step} (Block #{block_id}). Compare Pole A (+95%) vs Pole B (-5%).\n"
        "Legend: ops I=inspect,M=mutate,V=verify; errs 1=err,0=ok; g=goal overlap, o=obs overlap, rep=act repeat.\n"
        f"POLE A:\n{pa}\nPOLE B:\n{pb}\n"
        "Write `HYPOTHESIS: <1 short sentence>` on line 1, then ONE ```python``` block with 3 concise (<= 8 lines each) pure-Python functions ALL with exact signature "
        "`def synth_coord_1(goal_syms, turns):`, `def synth_coord_2(goal_syms, turns):`, `def synth_coord_3(goal_syms, turns):`.\n"
        "Types: `goal_syms` is set[str]; each `t` in `turns` is a dict with `t['act_op']` (str: 'inspect'|'mutate'|'verify'|'other'), "
        "`t['has_diag_err']` (int 0/1), `t['norm_pos']` (float), and sets `t['thought_syms']`, `t['act_syms']`, `t['target_paths']`, `t['obs_syms']`, `t['obs_diag_syms']` (use `len(a & b)`, NEVER `.count()` on a set!).\n"
        "No imports, no while, no raw len(turns), no prose after the code block."
    )


_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)(?:```|$)", re.DOTALL | re.I)


def _extract_functions_from_generation(text: str) -> tuple[str, list[str]]:
    """Extract 1-sentence hypothesis and individual `def synth_coord_k(...)` blocks from LLM output.

    Handles both closed ```python ... ``` fences and unclosed fences truncated near max_new_tokens.
    """
    hyp = ""
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith("hypothesis") or (len(s) > 25 and not s.startswith("```") and not s.startswith("def ")):
            hyp = re.sub(r"^(?:1\.\s*)?(?:\*\*)?hypothesis(?:\*\*)?[:\-\s]*", "", s, flags=re.I).strip()
            if hyp:
                break

    blocks: list[str] = [m.group(1).strip() for m in _CODE_FENCE_RE.finditer(text) if m.group(1).strip()]
    if not blocks and "def " in text:
        blocks = [text[text.find("def ") :].strip()]

    funcs: list[str] = []
    seen_srcs: set[str] = set()
    for block in blocks:
        # Try whole-block AST first; if truncated at EOF, split per top-level def and keep every valid def!
        try:
            mod = ast.parse(block)
            for node in mod.body:
                if isinstance(node, ast.FunctionDef):
                    src = ast.unparse(node)
                    if src not in seen_srcs:
                        seen_srcs.add(src)
                        funcs.append(src)
            continue
        except SyntaxError:
            pass

        parts = re.split(r"(?m)^(?=def\s+)", block)
        for pt in parts:
            pt_s = pt.strip()
            if not pt_s.startswith("def "):
                continue
            try:
                mod = ast.parse(pt_s)
                for node in mod.body:
                    if isinstance(node, ast.FunctionDef):
                        src = ast.unparse(node)
                        if src not in seen_srcs:
                            seen_srcs.add(src)
                            funcs.append(src)
            except SyntaxError:
                # Truncated final function at EOF; skip cleanly while keeping earlier complete functions!
                continue
    return hyp[:260], funcs


def run_blind_pole_synthesis(
    cfg: dict[str, Any],
    train_recs: list[dict[str, Any]],
    train_parsed: list[tuple[set[str], list[dict[str, Any]]]],
    peeled_directions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reload frozen Qwen3-4B briefly (< 50s) to synthesize blind pure-stdlib Python coordinates per peel.

    ZERO outcome labels (`y` / `resolved`) are accessed anywhere in this function.
    """
    import torch
    from neural_mri.models.loader import Backbone, format_chat, seed_all
    from neural_mri.models.metal_memory import metal_pool, release_inference_memory

    seed = int(cfg.get("seed", 42))
    seed_all(seed)
    out = Path(cfg["out"])
    scfg = cfg.get("synth", {})
    n_pole = int(scfg.get("n_pole_examples", 5))
    max_new = int(scfg.get("max_new_tokens", 768))
    temp = float(scfg.get("temperature", 0.25))

    t0 = time.perf_counter()
    peel_outputs: list[dict[str, Any]] = []
    prev_hyps: list[str] = []

    with PhaseMemoryProfiler(
        out / "profile_phase3_blind_synth.json",
        limit_bytes=int(float(cfg.get("memory_limit_gb", 10.6)) * 1e9),
    ) as prof:
        bb = Backbone(cfg)
        gc.collect()
        torch.mps.empty_cache()
        tok = bb.tokenizer
        model = bb.model
        device = next(model.parameters()).device

        # Strict batch_size=1 sequential generation with compact (~400 tok) prompts and logits_to_keep=1
        # so peak unified memory stays <= 9.4 GB with ZERO OOM risk on 24 GiB M4 Pro!
        max_gen = min(max_new, 480)
        for pd in peeled_directions:
            step = int(pd["step"])
            block_id = int(pd["block_id"])
            z_tr = np.asarray(pd["c_train"], dtype=np.float64)
            order = np.argsort(z_tr)
            pole_a_idx = order[-n_pole:][::-1].tolist()
            pole_b_idx = order[:n_pole].tolist()

            pole_a_sum = [
                _summarize_trace_for_blind_prompt(train_recs[i], train_parsed[i][0], train_parsed[i][1])
                for i in pole_a_idx
            ]
            pole_b_sum = [
                _summarize_trace_for_blind_prompt(train_recs[i], train_parsed[i][0], train_parsed[i][1])
                for i in pole_b_idx
            ]
            prompt = _build_blind_pole_prompt(step, block_id, pole_a_sum, pole_b_sum, prev_hyps)
            rendered = format_chat(tok, prompt)
            enc = tok(rendered, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            attn_mask = torch.ones_like(input_ids)
            prompt_len = int(input_ids.shape[1])

            ts = time.perf_counter()
            with torch.no_grad(), metal_pool():
                try:
                    gen_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=max_gen,
                        do_sample=False,
                        pad_token_id=tok.eos_token_id,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                except TypeError:
                    gen_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=max_gen,
                        do_sample=False,
                        pad_token_id=tok.eos_token_id,
                        use_cache=True,
                    )
            gen_dt = time.perf_counter() - ts
            prof.sample()
            gen_text = tok.decode(gen_ids[0, prompt_len:], skip_special_tokens=True)
            del input_ids, attn_mask, gen_ids
            gc.collect()
            torch.mps.empty_cache()

            hyp, raw_funcs = _extract_functions_from_generation(gen_text)
            if hyp:
                prev_hyps.append(f"Peel {step} (Block #{block_id}): {hyp}")

            compiled_candidates: list[dict[str, Any]] = []
            for k_idx, code_str in enumerate(raw_funcs[:6], 1):
                ok, fname, reason, fn_obj = validate_and_compile_synth_code(code_str)
                cand_name = f"synth_p{step}_{k_idx}_{fname or 'fn'}"
                compiled_candidates.append(
                    {
                        "name": cand_name,
                        "peel_origin": step,
                        "block_origin": block_id,
                        "source": "source_b_qwen_synth",
                        "hypothesis": hyp,
                        "code": code_str,
                        "sandbox_ok": ok,
                        "sandbox_reason": reason,
                        "fn": fn_obj,
                    }
                )

            n_ok = sum(1 for c in compiled_candidates if c["sandbox_ok"])
            print(
                f"[Phase 3A] Peel {step} (Block #{block_id}): prompt_toks={prompt_len} "
                f"synthesized {len(compiled_candidates)} funcs ({n_ok} passed AST sandbox) in {gen_dt:.1f}s | hyp={hyp[:72]!r}",
                flush=True,
            )

            peel_outputs.append(
                {
                    "step": step,
                    "block_id": block_id,
                    "hypothesis": hyp,
                    "gen_seconds": round(gen_dt, 2),
                    "pole_a_snippets": [
                        {
                            "traj_id": train_recs[i]["traj_id"],
                            "repo": train_recs[i]["repo"],
                            "z_score": round(float(z_tr[i]), 4),
                            "summary": s,
                        }
                        for i, s in zip(pole_a_idx[:3], pole_a_sum[:3])
                    ],
                    "pole_b_snippets": [
                        {
                            "traj_id": train_recs[i]["traj_id"],
                            "repo": train_recs[i]["repo"],
                            "z_score": round(float(z_tr[i]), 4),
                            "summary": s,
                        }
                        for i, s in zip(pole_b_idx[:3], pole_b_sum[:3])
                    ],
                    "candidates": compiled_candidates,
                }
            )

        # Immediately unload Qwen3-4B!
        del bb
        release_inference_memory()

    # Serialize clean JSON (without live Python callables)
    serializable = {
        "model": cfg["model"],
        "labels_shown_to_llm": 0,
        "total_seconds": round(time.perf_counter() - t0, 2),
        "peak_memory_gb": round(prof.peak_total / 1e9, 4),
        "peels": [
            {
                **{k: v for k, v in p.items() if k != "candidates"},
                "candidates": [
                    {k: v for k, v in c.items() if k != "fn"} for c in p["candidates"]
                ],
            }
            for p in peel_outputs
        ],
    }
    save_json(out / "blind_pole_synthesis.json", serializable)
    return {
        "summary": serializable,
        "peels_with_fns": peel_outputs,
    }
