"""Phase 1: Single-Pass Frozen Qwen3-4B Layer 20 Token-Aligned Code Feature Extractor & Preflight Gate.

Strict two-phase memory hygiene (<= 10.8 GB peak RSS + MPS):
  - Runs single forward passes only (torch.no_grad(), bfloat16, length-sorted batch_size=16).
  - Maps every code token's subword character offset back to exact Python AST node spans.
  - Streams Discovery Layer 20 code-token activations (float16) to artifacts/distill_4b/code_activations/.
  - Saves compact pooled representations (mean + p90-max-dev + reply-start) for candidate layers [16, 20, 24, 28].
  - Evaluates the Preflight Teacher Signal Gate strictly on Discovery Val (ZERO OPTIMA peeking!).
  - Explicitly unloads Qwen3-4B and frees Metal caches before returning.
"""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from neural_mri.distill import PhaseMemoryProfiler, read_json, save_json
from neural_mri.distill.ast_primitives import (
    LITERATURE_BASELINE_FEATURES,
    build_ast_char_span_index,
    extract_all_features_from_source,
    map_offset_to_ast_node,
)
from neural_mri.distill.onion_peel import fit_l2_logistic_probe, safe_auroc
from neural_mri.models.loader import Backbone, format_chat, seed_all
from neural_mri.models.metal_memory import metal_pool, release_inference_memory

CODE_PROMPT_PREFIX = (
    "Does this Python function contain a bug, unsafe pattern, or missing guard? Answer Yes or No.\n```python\n"
)
CODE_PROMPT_SUFFIX = "\n```"


def format_code_prompt(clean_code: str) -> str:
    return f"{CODE_PROMPT_PREFIX}{clean_code}{CODE_PROMPT_SUFFIX}"


def _prepare_tokenized_item(
    tokenizer,
    clean_code: str,
    max_seq_tokens: int,
    compute_ast_spans: bool,
) -> dict[str, Any]:
    """Render code prompt, extract exact code-token positions and optional AST node span metadata."""
    prompt_text = format_code_prompt(clean_code)
    rendered = format_chat(tokenizer, prompt_text)
    code_start = rendered.find(clean_code)
    code_end = code_start + len(clean_code) if code_start >= 0 else 0

    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])

    # If sequence exceeds max_seq_tokens, keep head (signature + early guards) + tail (returns + reply-start)
    if len(ids) > max_seq_tokens:
        tail_keep = min(96, max_seq_tokens // 3)
        head_keep = max_seq_tokens - tail_keep
        ids = ids[:head_keep] + ids[-tail_keep:]
        offsets = offsets[:head_keep] + offsets[-tail_keep:]

    code_pos: list[int] = []
    rel_offsets: list[tuple[int, int]] = []
    for i, (a, b) in enumerate(offsets):
        if b > a and code_start >= 0 and a < code_end and b > code_start:
            code_pos.append(i)
            rel_offsets.append((max(0, a - code_start), min(len(clean_code), b - code_start)))

    if not code_pos:
        code_pos = list(range(max(0, len(ids) - 1)))
        rel_offsets = [(0, 1)] * len(code_pos)

    ast_meta: list[dict[str, Any]] = []
    if compute_ast_spans:
        spans = build_ast_char_span_index(clean_code)
        for ca, cb in rel_offsets:
            ast_meta.append(map_offset_to_ast_node(ca, cb, spans))

    return {
        "input_ids": ids,
        "code_positions": code_pos,
        "rel_offsets": rel_offsets,
        "ast_meta": ast_meta,
        "reply_pos": len(ids) - 1,
    }


def _pool_function_views(
    h_seq: np.ndarray,
    code_positions: list[int],
    reply_pos: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (mean_pool, p90_max_dev_pool, reply_start) in float32 from one sequence (L, d)."""
    code_h = h_seq[code_positions].astype(np.float32)  # (T_code, d)
    mean_v = code_h.mean(axis=0)
    if len(code_h) >= 4:
        dists = np.linalg.norm(code_h - mean_v[None, :], axis=1)
        k_top = max(1, int(np.ceil(0.10 * len(code_h))))
        top_idx = np.argpartition(dists, -k_top)[-k_top:]
        p90_v = code_h[top_idx].mean(axis=0)
    else:
        p90_v = mean_v.copy()
    reply_v = h_seq[reply_pos].astype(np.float32)
    return mean_v, p90_v, reply_v


def _extract_cohort_features(
    bb: Backbone,
    records: list[dict[str, Any]],
    layers: list[int],
    target_layer: int,
    batch_size: int,
    max_seq_tokens: int,
    max_code_tokens_per_func: int,
    save_token_stream_path: Path | None = None,
) -> dict[str, Any]:
    """Run single forward passes over all functions in a cohort using length-sorted batching."""
    tokenizer = bb.tokenizer
    model = bb.model
    d_model = bb.width
    n_funcs = len(records)

    # Pre-tokenize on CPU
    tok_items: list[dict[str, Any]] = [
        _prepare_tokenized_item(
            tokenizer,
            r["code"],
            max_seq_tokens=max_seq_tokens,
            compute_ast_spans=(save_token_stream_path is not None),
        )
        for r in records
    ]

    # Sort indices by token length for minimal padding waste
    order = sorted(range(n_funcs), key=lambda i: len(tok_items[i]["input_ids"]))

    pooled: dict[int, dict[str, np.ndarray]] = {
        L: {
            "mean": np.zeros((n_funcs, d_model), dtype=np.float16),
            "p90": np.zeros((n_funcs, d_model), dtype=np.float16),
            "reply": np.zeros((n_funcs, d_model), dtype=np.float16),
        }
        for L in layers
    }

    # Optional token-level stream metadata for Discovery cohort (used by Code GrassmannianBSF)
    tok_func_id: list[int] = []
    tok_split: list[int] = []
    tok_lineno: list[int] = []
    tok_end_lineno: list[int] = []
    tok_col: list[int] = []
    tok_node_type_id: list[int] = []
    tok_char_start: list[int] = []
    tok_char_end: list[int] = []
    tok_id_list: list[int] = []
    node_type_vocab: dict[str, int] = {}
    total_streamed = 0

    raw_bin = save_token_stream_path.with_suffix(".f16") if save_token_stream_path else None
    if raw_bin is not None and raw_bin.exists():
        raw_bin.unlink()

    # Register early-exit forward hooks (raises _EarlyStop right after max(layers) to skip unused top layers!)
    max_layer = max(layers)
    captured: dict[int, torch.Tensor] = {}
    hooks = []

    class _EarlyStop(Exception):
        pass

    def _make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[layer_idx] = h.detach()
            if layer_idx == max_layer:
                raise _EarlyStop()
        return _hook

    for L in layers:
        hooks.append(bb.layers[L].register_forward_hook(_make_hook(L)))

    device = next(model.parameters()).device
    backbone_core = model.model if hasattr(model, "model") else model
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    raw_fp = raw_bin.open("wb") if raw_bin is not None else None
    try:
        # Fixed-shape length bucketing on length-sorted right-padded sequences:
        # 1. Right-padded causal attention_mask=None is mathematically bit-for-bit identical on real tokens [:len(seq)].
        # 2. Snapping (B, L) to fixed shape buckets (batch_size, {128, 192, max_seq_tokens}) eliminates ~100x
        #    Apple Metal MPSGraph JIT shape-recompilation stalls!
        buckets = sorted({b for b in (96, 160, 224, max_seq_tokens) if b <= max_seq_tokens} | {max_seq_tokens})
        ptr = 0
        while ptr < n_funcs:
            b_indices = order[ptr : min(ptr + batch_size, n_funcs)]
            ptr += len(b_indices)
            cur_max_len = max(len(tok_items[fi]["input_ids"]) for fi in b_indices)
            max_len = next((b for b in buckets if cur_max_len <= b), max_seq_tokens)

            input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
            for row, fi in enumerate(b_indices):
                seq = tok_items[fi]["input_ids"]
                input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)

            input_ids = input_ids.to(device)

            captured.clear()
            with torch.no_grad(), metal_pool():
                try:
                    backbone_core(
                        input_ids=input_ids,
                        attention_mask=None,
                        use_cache=False,
                        output_hidden_states=False,
                    )
                except _EarlyStop:
                    pass

            # Copy hooked layers (only real rows :len(b_indices)) to CPU float16 immediately and release MPS tensors
            n_real = len(b_indices)
            layer_np: dict[int, np.ndarray] = {
                L: captured[L][:n_real].to(device="cpu", dtype=torch.float16).numpy() for L in layers
            }
            captured.clear()
            del input_ids

            for row, fi in enumerate(b_indices):
                ti = tok_items[fi]
                cpos = ti["code_positions"]
                rpos = ti["reply_pos"]
                for L in layers:
                    h_seq = layer_np[L][row]
                    mv, pv, rv = _pool_function_views(h_seq, cpos, rpos)
                    pooled[L]["mean"][fi] = mv.astype(np.float16)
                    pooled[L]["p90"][fi] = pv.astype(np.float16)
                    pooled[L]["reply"][fi] = rv.astype(np.float16)

                if raw_fp is not None:
                    # Evenly subsample if function has > max_code_tokens_per_func tokens
                    n_c = len(cpos)
                    if n_c > max_code_tokens_per_func:
                        sel = np.linspace(0, n_c - 1, max_code_tokens_per_func, dtype=np.int64).tolist()
                    else:
                        sel = list(range(n_c))
                    sel_pos = [cpos[s] for s in sel]
                    vecs_f16 = np.ascontiguousarray(layer_np[target_layer][row, sel_pos], dtype=np.float16)
                    raw_fp.write(vecs_f16.tobytes())

                    split_code = 1 if records[fi].get("split") == "val" else 0
                    seq_ids = ti["input_ids"]
                    for s in sel:
                        meta_n = ti["ast_meta"][s]
                        nt = meta_n["node_type"]
                        if nt not in node_type_vocab:
                            node_type_vocab[nt] = len(node_type_vocab)
                        tok_func_id.append(int(fi))
                        tok_split.append(split_code)
                        tok_lineno.append(int(meta_n["lineno"]))
                        tok_end_lineno.append(int(meta_n["end_lineno"]))
                        tok_col.append(int(meta_n["col_offset"]))
                        tok_node_type_id.append(node_type_vocab[nt])
                        ca, cb = ti["rel_offsets"][s]
                        tok_char_start.append(int(ca))
                        tok_char_end.append(int(cb))
                        tok_id_list.append(int(seq_ids[cpos[s]]))
                    total_streamed += len(sel)

            del layer_np
    finally:
        for h in hooks:
            h.remove()
        if raw_fp is not None:
            raw_fp.close()

    token_summary: dict[str, Any] = {}
    if save_token_stream_path is not None and raw_bin is not None:
        arr_in = np.memmap(raw_bin, dtype=np.float16, mode="r", shape=(total_streamed, d_model))
        arr_out = np.lib.format.open_memmap(
            save_token_stream_path, mode="w+", dtype=np.float16, shape=(total_streamed, d_model)
        )
        for st in range(0, total_streamed, 8192):
            ed = min(st + 8192, total_streamed)
            arr_out[st:ed] = arr_in[st:ed]
        arr_out.flush()
        del arr_out, arr_in
        raw_bin.unlink(missing_ok=True)
        meta_path = save_token_stream_path.parent / "code_token_metadata.npz"
        np.savez_compressed(
            meta_path,
            func_id=np.asarray(tok_func_id, dtype=np.int32),
            split=np.asarray(tok_split, dtype=np.int8),
            lineno=np.asarray(tok_lineno, dtype=np.int32),
            end_lineno=np.asarray(tok_end_lineno, dtype=np.int32),
            col_offset=np.asarray(tok_col, dtype=np.int32),
            node_type_id=np.asarray(tok_node_type_id, dtype=np.int16),
            char_start=np.asarray(tok_char_start, dtype=np.int32),
            char_end=np.asarray(tok_char_end, dtype=np.int32),
            token_id=np.asarray(tok_id_list, dtype=np.int32),
        )
        inv_vocab = {str(v): k for k, v in node_type_vocab.items()}
        save_json(save_token_stream_path.parent / "ast_node_vocab.json", inv_vocab)
        token_summary = {
            "total_code_tokens": int(total_streamed),
            "train_code_tokens": int(sum(1 for s in tok_split if s == 0)),
            "val_code_tokens": int(sum(1 for s in tok_split if s == 1)),
            "disk_mb": round(save_token_stream_path.stat().st_size / (1024 * 1024), 2),
        }

    return {"pooled": pooled, "token_summary": token_summary}


def _build_normalized_views(
    pooled: dict[int, dict[str, np.ndarray]],
    view_keys: list[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independently standardize each (layer, view) block on Discovery Train before concatenation."""
    parts_tr: list[np.ndarray] = []
    parts_va: list[np.ndarray] = []
    for vk in view_keys:
        l_str, vname = vk.split("_", 1)
        L = int(l_str[1:])
        A = pooled[L][vname].astype(np.float64)
        mu = A[tr_idx].mean(axis=0, keepdims=True)
        rho = float(np.mean(np.linalg.norm(A[tr_idx] - mu, axis=1))) + 1e-8
        parts_tr.append((A[tr_idx] - mu) / rho)
        parts_va.append((A[va_idx] - mu) / rho)
    return np.concatenate(parts_tr, axis=1), np.concatenate(parts_va, axis=1)


def run_code_harvest(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Phase 1: Load frozen Qwen3-4B, harvest single-pass code features, unload LLM, then verify Preflight Gate."""
    out = Path(cfg["out"])
    act_dir = out / "code_activations"
    act_dir.mkdir(parents=True, exist_ok=True)
    summary_path = act_dir / "code_harvest_summary.json"
    target_layer = int(cfg.get("target_layer", 20))
    if summary_path.exists() and (act_dir / f"code_tokens_L{target_layer}.npy").exists() and not force:
        return read_json(summary_path)

    disc_records = read_json(out / "cohort_discovery.json")
    opt_records = read_json(out / "cohort_optima.json")
    park_records = read_json(out / "cohort_parkinsons.json")

    hcfg = cfg["harvest"]
    batch_size = int(hcfg.get("batch_size", 16))
    max_seq_tokens = int(hcfg.get("max_seq_tokens", 256))
    max_code_toks = int(hcfg.get("max_code_tokens_per_func", 100))
    cand_layers = sorted(set([int(L) for L in cfg.get("candidate_layers", [16, 20, 24])] + [target_layer]))
    mem_limit = int(cfg.get("memory_limit_bytes", 10_800_000_000))
    seed = int(cfg.get("seed", 42))
    seed_all(seed)

    t0 = time.monotonic()

    with (
        PhaseMemoryProfiler(out / "profile_phase1_code_harvest.json", limit_bytes=mem_limit) as prof,
        threadpool_limits(2),
    ):
        bb = Backbone(cfg)
        n_layers = bb.n
        d_model = bb.width
        cand_layers = [L for L in cand_layers if 0 <= L < n_layers]
        model_source = bb.source

        print(
            f"[code_harvest] Loaded {cfg['model']} ({n_layers}L, d={d_model}) | "
            f"layers={cand_layers} | disc={len(disc_records)}, opt={len(opt_records)}, park={len(park_records)}",
            flush=True,
        )

        # Save pooled representations immediately & release buffers so RSS stays minimal while Qwen3-4B is on MPS!
        def _save_pooled(path: Path, pooled_dict: dict[int, dict[str, np.ndarray]]) -> None:
            flat = {}
            for L, views in pooled_dict.items():
                for k, arr in views.items():
                    flat[f"L{L}_{k}"] = arr
            np.savez(path, **flat)

        # 1. Harvest Discovery Cohort (streams raw .f16 to disk without holding .npy copy in RAM!)
        t_d = time.monotonic()
        disc_out = _extract_cohort_features(
            bb,
            disc_records,
            layers=cand_layers,
            target_layer=target_layer,
            batch_size=batch_size,
            max_seq_tokens=max_seq_tokens,
            max_code_tokens_per_func=max_code_toks,
            save_token_stream_path=act_dir / f"code_tokens_L{target_layer}.npy",
        )
        _save_pooled(act_dir / "pooled_discovery.npz", disc_out["pooled"])
        disc_tok_sum = disc_out["token_summary"]
        print(
            f"[code_harvest] Discovery harvested in {time.monotonic()-t_d:.1f}s | "
            f"tokens={disc_tok_sum['total_code_tokens']} ({disc_tok_sum['disk_mb']} MB)",
            flush=True,
        )
        del disc_out
        gc.collect()

        # 2. Harvest OPTIMA External Cohort (saved passively to disk — NEVER inspected yet!)
        t_o = time.monotonic()
        opt_out = _extract_cohort_features(
            bb,
            opt_records,
            layers=cand_layers,
            target_layer=target_layer,
            batch_size=batch_size,
            max_seq_tokens=max_seq_tokens,
            max_code_tokens_per_func=max_code_toks,
            save_token_stream_path=None,
        )
        _save_pooled(act_dir / "pooled_optima.npz", opt_out["pooled"])
        print(f"[code_harvest] OPTIMA pooled harvested in {time.monotonic()-t_o:.1f}s", flush=True)
        del opt_out
        gc.collect()

        # 3. Harvest Parkinson's Confounder Cohort (saved passively to disk!)
        t_p = time.monotonic()
        park_out = _extract_cohort_features(
            bb,
            park_records,
            layers=cand_layers,
            target_layer=target_layer,
            batch_size=batch_size,
            max_seq_tokens=max_seq_tokens,
            max_code_tokens_per_func=max_code_toks,
            save_token_stream_path=None,
        )
        _save_pooled(act_dir / "pooled_parkinsons.npz", park_out["pooled"])
        print(f"[code_harvest] Parkinson's pooled harvested in {time.monotonic()-t_p:.1f}s", flush=True)
        del park_out

        # CRITICAL MEMORY HYGIENE: Unload frozen Qwen3-4B BEFORE running CPU preflight probes!
        del bb
        gc.collect()
        release_inference_memory()

        # 4. Preflight Teacher Signal Gate STRICTLY on Discovery Val (ZERO OPTIMA peeking!)
        tr_idx = np.array([i for i, r in enumerate(disc_records) if r["split"] == "train"], dtype=np.int64)
        va_idx = np.array([i for i, r in enumerate(disc_records) if r["split"] == "val"], dtype=np.int64)
        y_disc = np.array([int(r["y"]) for r in disc_records], dtype=np.int64)
        y_tr, y_va = y_disc[tr_idx], y_disc[va_idx]

        lit_rows = []
        for r in disc_records:
            _, lit, _ = extract_all_features_from_source(r["code"])
            lit_rows.append([lit[k] for k in LITERATURE_BASELINE_FEATURES])
        X_lit = np.asarray(lit_rows, dtype=np.float64)
        sc = StandardScaler()
        X_lit_tr = sc.fit_transform(X_lit[tr_idx])
        X_lit_va = sc.transform(X_lit[va_idx])
        lit_clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=seed)
        lit_clf.fit(X_lit_tr, y_tr)
        lit_val_auroc = safe_auroc(y_va, lit_clf.decision_function(X_lit_va))

        disc_npz = np.load(act_dir / "pooled_discovery.npz")
        disc_pooled = {
            L: {k: disc_npz[f"L{L}_{k}"] for k in ("mean", "p90", "reply")} for L in cand_layers
        }

        cand_specs: dict[str, list[str]] = {}
        for L in cand_layers:
            cand_specs[f"L{L}_reply"] = [f"L{L}_reply"]
            cand_specs[f"L{L}_mean_p90_reply"] = [f"L{L}_mean", f"L{L}_p90", f"L{L}_reply"]
        if len(cand_layers) > 1:
            cand_specs["multi_reply"] = [f"L{L}_reply" for L in cand_layers]
            cand_specs["multi_mean_reply"] = [f"L{L}_{v}" for L in cand_layers for v in ("mean", "reply")]

        teacher_bench: dict[str, Any] = {}
        best_spec_name = f"L{target_layer}_reply"
        best_spec_val = -1.0
        for sname, vkeys in cand_specs.items():
            X_tr_s, X_va_s = _build_normalized_views(disc_pooled, vkeys, tr_idx, va_idx)
            probe = fit_l2_logistic_probe(
                X_tr_s, y_tr, c_grid=[0.005, 0.02, 0.1, 0.5, 2.0], seed=seed
            )
            va_auc = safe_auroc(y_va, probe.decision_function(X_va_s))
            tr_auc = safe_auroc(y_tr, probe.decision_function(X_tr_s))
            layers_used = sorted({int(k.split("_", 1)[0][1:]) for k in vkeys})
            teacher_bench[sname] = {
                "layers": layers_used,
                "view_keys": vkeys,
                "cv_auroc": round(probe.cv_auroc, 5),
                "train_auroc": round(tr_auc, 5),
                "val_auroc": round(va_auc, 5),
                "margin_over_literature": round(va_auc - lit_val_auroc, 5),
                "best_c": probe.best_c,
            }
            if va_auc > best_spec_val:
                best_spec_val = va_auc
                best_spec_name = sname
        del disc_pooled, disc_npz
        gc.collect()

    elapsed = round(time.monotonic() - t0, 2)
    mem_report = prof.report("complete")
    l20_val = max(
        float(teacher_bench[f"L{target_layer}_reply"]["val_auroc"]),
        float(teacher_bench[f"L{target_layer}_mean_p90_reply"]["val_auroc"]),
    )
    locked_val = float(teacher_bench[best_spec_name]["val_auroc"])
    preflight_margin = round(locked_val - lit_val_auroc, 5)

    summary = {
        "model": cfg["model"],
        "model_source": model_source,
        "n_layers": int(n_layers),
        "d_model": int(d_model),
        "target_layer": int(target_layer),
        "candidate_layers": cand_layers,
        "n_discovery": len(disc_records),
        "n_optima": len(opt_records),
        "n_parkinsons": len(park_records),
        "discovery_token_summary": disc_tok_sum,
        "preflight_discovery_val": {
            "literature_baseline_val_auroc": round(lit_val_auroc, 5),
            "l20_val_auroc": round(l20_val, 5),
            "locked_teacher_spec": best_spec_name,
            "locked_teacher_layers": teacher_bench[best_spec_name]["layers"],
            "locked_teacher_view_keys": teacher_bench[best_spec_name]["view_keys"],
            "locked_teacher_val_auroc": round(locked_val, 5),
            "margin_over_literature": preflight_margin,
            "preflight_gate_ge_0p07": bool(preflight_margin >= 0.07),
            "all_layer_benchmarks": teacher_bench,
        },
        "elapsed_seconds": elapsed,
        "memory_profile": mem_report,
    }
    save_json(summary_path, summary)
    return summary
