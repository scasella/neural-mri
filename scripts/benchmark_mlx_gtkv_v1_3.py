#!/usr/bin/env python3
"""Dual-Regime Apple Silicon M4 Pro Benchmark Suite for ``mlx-gtkv v1.3``.

Benchmarks ``SO(4)`` 4-bit Rotor KV Quantization (``MLX_GTKV_4D_Ultra`` @ 162.0 MiB &
``MLX_GTKV_4D_Parity`` @ 575.86 MiB <= 576.0 MiB), ``83.3%`` Coordinate-First Obs Skip,
and ``96K -> 128K`` cliff fixes head-to-head against ``Full_KVCache``,
``MLX_RotatingKVCache``, ``Chunked_SnapKV``, ``MLX_QuantizedSnapKV_4bit_NoRotor``,
and ``MLX_GTKV_v1_2_16bit`` across TWO explicitly separated regimes:

  - Regime 1 (Agentic Coding/Log Stream, ``4K -> 128K``):
    Whole-repo + ``wild_corpus_v2`` + CI-log stream at ``16K, 32K, 64K, 96K, 128K``
    (3 contexts x 5 depths = 15 Qs/length = 75 Qs/policy; reuses immutable v1.2 baseline
    cells cleanly while executing all v1.3 policies and 96K/128K extensions fresh on Metal).
  - Regime 2 (100%-Unique Dense Non-Repetitive Contexts, ``16K & 32K``, 0% clutter):
    Strictly unique repo files + unique ``wild_corpus_v2`` postmortems with multi-depth QA +
    5-hop RULER variable tracking (VT), Teacher-Forced Logit ``KL(Full || Policy)`` &
    Perplexity Audit, and layer-by-layer ``SO(4)`` Outlier-Smoothing Crest/Kurtosis Audit.

Resumable and incrementally checkpointed to:
  ``artifacts/mlx_gtkv_v1_3/m4pro_v1_3_benchmark_results.json``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mlx.core as mx  # noqa: E402

from mlx_gtkv import (  # noqa: E402
    DEFAULT_4BIT_PARITY_SLOTS,
    DEFAULT_4BIT_ULTRA_SLOTS,
    LOCKED_LAW_SHA256,
    MLXGTKVConfig,
    PolicyName,
    check_safe_working_set,
    clear_metal_memory,
    compute_kl_divergence_metrics,
    compute_teacher_forced_logprobs,
    extract_xray_telemetry,
    generate_greedy,
    get_active_metal_bytes,
    get_metal_device_info,
    load_local_qwen3,
    measure_so4_smoothing_stats,
    prefill_prefix,
    prefill_query_turn,
    projected_kv_bytes,
    resolve_policy_config,
    total_cache_nbytes,
)
from mlx_gtkv.corpus import (  # noqa: E402
    DEPTH_ZONES,
    build_dense_unique_benchmark,
    build_repo_audit_bundle,
    format_audit_query_prompt,
    load_real_repo_sources,
    score_answer_exact,
)

V1_2_BASELINE_JSON = ROOT / "artifacts" / "mlx_gtkv_m4pro" / "m4pro_benchmark_results.json"
DEFAULT_OUT_JSON = ROOT / "artifacts" / "mlx_gtkv_v1_3" / "m4pro_v1_3_benchmark_results.json"
DEFAULT_SVG_PATH = ROOT / "artifacts" / "mlx_gtkv_v1_3" / "figures" / "fig_m4pro_mlx_gtkv_v1_3.svg"

SCALING_LENGTHS: tuple[int, ...] = (4096, 8192, 16384, 32768, 65536, 98304, 131072)
REGIME1_LENGTHS: tuple[int, ...] = (16384, 32768, 65536, 98304, 131072)
REGIME2_LENGTHS: tuple[int, ...] = (16384, 32768)

REGIME1_POLICIES: tuple[PolicyName, ...] = (
    "Full_KVCache",
    "MLX_RotatingKVCache",
    "Chunked_SnapKV",
    "MLX_QuantizedSnapKV_4bit_NoRotor",
    "MLX_GTKV_v1_2_16bit",
    "MLX_GTKV_4D_Ultra",
    "MLX_GTKV_4D_Parity",
)

REGIME2_POLICIES: tuple[PolicyName, ...] = (
    "Full_KVCache",
    "MLX_RotatingKVCache",
    "Chunked_SnapKV",
    "MLX_QuantizedSnapKV_4bit_NoRotor",
    "MLX_GTKV_v1_2_16bit",
    "MLX_GTKV_4D_Ultra",
    "MLX_GTKV_4D_Parity",
)

KL_EXTRA_POLICIES: tuple[PolicyName, ...] = (
    "MLX_GTKV_4bit_NoRotor_Parity",
)

POLICY_META: dict[str, dict[str, Any]] = {
    "Full_KVCache": {"label": "Full KV (16-bit Oracle)", "bits": 16, "rotor": False, "slots": None, "cap_mib": None},
    "MLX_RotatingKVCache": {"label": "mlx-lm Rotating (16-bit)", "bits": 16, "rotor": False, "slots": 4096, "cap_mib": 576.0},
    "Chunked_SnapKV": {"label": "Chunked SnapKV (16-bit)", "bits": 16, "rotor": False, "slots": 4096, "cap_mib": 576.0},
    "MLX_QuantizedSnapKV_4bit_NoRotor": {"label": "SnapKV 4-bit NoRotor", "bits": 4, "rotor": False, "slots": DEFAULT_4BIT_PARITY_SLOTS, "cap_mib": 575.86},
    "MLX_GTKV_v1_2_16bit": {"label": "MLX-GTKV v1.2 (16-bit)", "bits": 16, "rotor": False, "slots": 4096, "cap_mib": 576.0},
    "MLX_GTKV_4D_Ultra": {"label": "MLX-GTKV 4D-Ultra (SO4)", "bits": 4, "rotor": True, "slots": DEFAULT_4BIT_ULTRA_SLOTS, "cap_mib": 162.0},
    "MLX_GTKV_4D_Parity": {"label": "MLX-GTKV 4D-Parity (SO4)", "bits": 4, "rotor": True, "slots": DEFAULT_4BIT_PARITY_SLOTS, "cap_mib": 575.86},
    "MLX_GTKV_4bit_NoRotor_Parity": {"label": "MLX-GTKV 4-bit NoRotor", "bits": 4, "rotor": False, "slots": DEFAULT_4BIT_PARITY_SLOTS, "cap_mib": 575.86},
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _seed_from_v1_2_baseline(results: dict[str, Any]) -> None:
    """Import untouched immutable v1.2 baseline cells (strictly read-only)."""
    if not V1_2_BASELINE_JSON.is_file():
        return
    base = json.loads(V1_2_BASELINE_JSON.read_text(encoding="utf-8"))
    pol_map = {
        "Full_KVCache": "Full_KVCache",
        "MLX_RotatingKVCache": "MLX_RotatingKVCache",
        "Chunked_SnapKV": "Chunked_SnapKV",
        "MLX_GTKV": "MLX_GTKV_v1_2_16bit",
    }

    for k, row in base.get("scaling_runs", {}).items():
        old_pol = row.get("policy")
        if old_pol not in pol_map:
            continue
        new_pol = pol_map[old_pol]
        length = int(row.get("target_tokens", 0))
        new_key = f"{length}_{new_pol}"
        if new_key not in results["scaling_runs"]:
            cloned = dict(row)
            cloned["policy"] = new_pol
            cloned["source"] = "v1_2_immutable_baseline"
            cloned.setdefault("quantize_bits", 16)
            cloned.setdefault("use_so4_rotor", False)
            results["scaling_runs"][new_key] = cloned

    for k, row in base.get("recall_runs", {}).items():
        old_pol = row.get("policy")
        if old_pol not in pol_map:
            continue
        new_pol = pol_map[old_pol]
        length = int(row.get("target_tokens", 0))
        ctx_i = int(row.get("context_idx", 0))
        new_key = f"{length}_ctx{ctx_i}_{new_pol}"
        if new_key not in results["regime1_recall_runs"]:
            cloned = dict(row)
            cloned["policy"] = new_pol
            cloned["source"] = "v1_2_immutable_baseline"
            results["regime1_recall_runs"][new_key] = cloned

    for k, snap in base.get("xray_snapshots", {}).items():
        parts = k.split("_", 1)
        if len(parts) != 2:
            continue
        length_s, old_pol = parts
        if old_pol in pol_map:
            new_key = f"{length_s}_{pol_map[old_pol]}"
            if new_key not in results["xray_snapshots"]:
                results["xray_snapshots"][new_key] = snap


def run_so4_outlier_smoothing_audit(model: Any, tokenizer: Any, sources: list[tuple[str, str, str]]) -> dict[str, Any]:
    """Measure pre- vs. post-SO(4) crest factor, excess kurtosis, and 4-bit MSE across Qwen3 layers."""
    sample_chunks = []
    for _, _, txt in sources[:4]:
        sample_chunks.append(txt[:1600])
    ids = tokenizer.encode("\n".join(sample_chunks), add_special_tokens=False)[:1024]
    inp = mx.array(ids, dtype=mx.int32)[None, :]

    qwen = model.model
    h = qwen.embed_tokens(inp)
    bsz, seq_len, _ = h.shape
    probe_layers = [0, 4, 8, 12, 16, 18, 20, 24, 28, 32, 35]
    per_layer: list[dict[str, Any]] = []

    for li, layer in enumerate(qwen.layers):
        x_norm = layer.input_layernorm(h)
        attn = layer.self_attn
        q = attn.q_norm(attn.q_proj(x_norm).reshape(bsz, seq_len, attn.n_heads, -1)).transpose(0, 2, 1, 3)
        k = attn.k_norm(attn.k_proj(x_norm).reshape(bsz, seq_len, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = attn.v_proj(x_norm).reshape(bsz, seq_len, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q = attn.rope(q)
        k = attn.rope(k)

        if li in probe_layers:
            k_st = measure_so4_smoothing_stats(k, group_size=64, bits=4)
            v_st = measure_so4_smoothing_stats(v, group_size=64, bits=4)
            per_layer.append(
                {
                    "layer": li,
                    "depth_z": round(li / float(max(1, len(qwen.layers) - 1)), 3),
                    "K": k_st,
                    "V": v_st,
                }
            )

        out_a = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask="causal")
        h = h + attn.o_proj(out_a.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        if (li + 1) % 6 == 0:
            mx.eval(h)

    mx.eval(h)
    del h
    clear_metal_memory()

    def _avg(tensor_key: str, field: str) -> float:
        vals = [row[tensor_key][field] for row in per_layer]
        return round(sum(vals) / float(max(1, len(vals))), 4)

    return {
        "n_tokens": len(ids),
        "group_size": 64,
        "bits": 4,
        "probe_layers": probe_layers,
        "per_layer": per_layer,
        "summary": {
            "K_crest_raw_p95": _avg("K", "crest_raw_p95"),
            "K_crest_so4_p95": _avg("K", "crest_so4_p95"),
            "K_kurt_raw_mean": _avg("K", "kurtosis_raw_mean"),
            "K_kurt_so4_mean": _avg("K", "kurtosis_so4_mean"),
            "K_mse_reduction_pct": _avg("K", "quant_mse_reduction_pct"),
            "K_snr_raw_db": _avg("K", "snr_raw_db"),
            "K_snr_so4_db": _avg("K", "snr_so4_db"),
            "V_crest_raw_p95": _avg("V", "crest_raw_p95"),
            "V_crest_so4_p95": _avg("V", "crest_so4_p95"),
            "V_kurt_raw_mean": _avg("V", "kurtosis_raw_mean"),
            "V_kurt_so4_mean": _avg("V", "kurtosis_so4_mean"),
            "V_mse_reduction_pct": _avg("V", "quant_mse_reduction_pct"),
            "V_snr_raw_db": _avg("V", "snr_raw_db"),
            "V_snr_so4_db": _avg("V", "snr_so4_db"),
        },
    }


def _evaluate_bundle_and_scaling(
    model: Any,
    tokenizer: Any,
    bundle: Any,
    policy: PolicyName,
    *,
    weights_bytes: int,
    measure_scaling_decode: bool,
    decode_tokens: int = 64,
    query_max_new: int = 48,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Run prefix prefill once, optionally measure 64-tok scaling decode, and evaluate all 5 queries."""
    target_len = int(bundle.target_tokens)
    cfg = resolve_policy_config(policy, None)

    if policy == "Full_KVCache":
        proj_kv = projected_kv_bytes(target_len)
        ok, mem_chk = check_safe_working_set(proj_kv, active_weights_bytes=weights_bytes, safety_fraction=0.82)
        if not ok:
            guard = {
                "status": "EXCEEDS_M4PRO_SAFE_WORKING_SET",
                "policy": policy,
                "target_tokens": target_len,
                "context_idx": int(bundle.context_idx),
                "projected_kv_gb": mem_chk["projected_kv_gb"],
                "projected_total_gb": mem_chk["projected_total_gb"],
                "safe_limit_gb": mem_chk["safe_limit_gb"],
                "max_recommended_gb": mem_chk["max_recommended_gb"],
            }
            return guard, (dict(guard) if measure_scaling_decode else None), None

    clear_metal_memory()
    cache, last_logits, pstats = prefill_prefix(
        model,
        bundle.prefix_token_ids,
        policy,
        config=cfg,
        seal_nonuniform=True,
        reset_peak=True,
    )

    scaling_rec: dict[str, Any] | None = None
    if measure_scaling_decode and last_logits is not None:
        if policy == "Full_KVCache" and target_len >= 32768:
            # Trim in-place after decode to avoid cloning a 5-10 GB cache
            before_off = cache[0].offset
            dec = generate_greedy(model, tokenizer, cache, last_logits, max_new_tokens=decode_tokens, stop_on_eos=False)
            n_added = cache[0].offset - before_off
            if n_added > 0:
                for c in cache:
                    c.trim(n_added)
        else:
            dec_cache = [c.clone_for_continuation() for c in cache]
            dec = generate_greedy(model, tokenizer, dec_cache, last_logits, max_new_tokens=decode_tokens, stop_on_eos=False)
            del dec_cache
        scaling_rec = {
            "status": "OK",
            "source": "v1_3_fresh",
            "policy": policy,
            "target_tokens": target_len,
            "actual_tokens": bundle.actual_tokens,
            "quantize_bits": pstats["quantize_bits"],
            "use_so4_rotor": pstats["use_so4_rotor"],
            "max_kv_size": pstats["max_kv_size"],
            "kv_cache_bytes": pstats["kv_cache_bytes"],
            "kv_cache_mb": pstats["kv_cache_mb"],
            "kv_cache_gb": pstats["kv_cache_gb"],
            "peak_metal_gb": pstats["peak_metal_gb"],
            "active_metal_gb": pstats["active_metal_gb"],
            "prefill_sec": pstats["prefill_sec"],
            "prefill_tok_per_sec": pstats["prefill_tok_per_sec"],
            "total_compaction_ms": pstats["total_compaction_ms"],
            "n_compactions": pstats["n_compactions"],
            "mean_obs_skip_pct": pstats["mean_obs_skip_pct"],
            "decode_tokens": dec["n_generated"],
            "t_first_token_ms": dec["t_first_token_ms"],
            "decode_sec": dec["decode_sec"],
            "decode_tok_per_sec": dec["decode_tok_per_sec"],
            "overall_tok_per_sec": dec["overall_tok_per_sec"],
            "per_layer_budgets": pstats["per_layer_budgets"],
            "final_offset": pstats["final_offset"],
            "last_compaction": pstats["last_compaction"],
        }

    xray = extract_xray_telemetry(
        cache,
        total_prefix_tokens=bundle.actual_tokens,
        file_spans=bundle.file_spans,
        target_spans=[q.to_dict() for q in bundle.questions],
        n_bins=64,
    )

    q_results: list[dict[str, Any]] = []
    n_correct = 0
    n_survived = 0
    decode_tps_list: list[float] = []

    for qi, q in enumerate(bundle.questions):
        q_ids = tokenizer.encode(format_audit_query_prompt(q.question), add_special_tokens=False)
        if policy == "Full_KVCache" and target_len >= 32768:
            before_off = cache[0].offset
            wc, q_logits, q_info = prefill_query_turn(model, cache, q_ids, policy, config=cfg, clone=False)
            gen = generate_greedy(model, tokenizer, wc, q_logits, max_new_tokens=query_max_new, stop_on_eos=True)
            n_added = cache[0].offset - before_off
            if n_added > 0:
                for c in cache:
                    c.trim(n_added)
        else:
            wc, q_logits, q_info = prefill_query_turn(model, cache, q_ids, policy, config=cfg, clone=True)
            gen = generate_greedy(model, tokenizer, wc, q_logits, max_new_tokens=query_max_new, stop_on_eos=True)
            del wc

        pred = str(gen["text"]).strip()
        ok_ans = score_answer_exact(pred, q.answer)
        n_correct += int(ok_ans)
        t_span = xray["target_spans"][qi] if qi < len(xray["target_spans"]) else {}
        survived = bool(t_span.get("survived", False))
        n_survived += int(survived)
        decode_tps_list.append(float(gen["decode_tok_per_sec"]))

        q_results.append(
            {
                "id": q.id,
                "depth_label": q.depth_label,
                "depth_pct": q.depth_pct,
                "kind": q.kind,
                "file_name": q.file_name,
                "ground_truth": q.answer,
                "prediction": pred,
                "correct": ok_ans,
                "decode_tok_per_sec": gen["decode_tok_per_sec"],
                "t_first_token_ms": gen["t_first_token_ms"],
                "query_prefill_ms": q_info["query_prefill_ms"],
                "query_obs_skip_pct": q_info.get("obs_skip_pct"),
                "target_retained_density": t_span.get("retained_density", 0.0),
                "target_coord_density": t_span.get("coord_density", 0.0),
                "target_survived": survived,
            }
        )

    recall_rec = {
        "status": "OK",
        "source": "v1_3_fresh",
        "policy": policy,
        "target_tokens": target_len,
        "context_idx": int(bundle.context_idx),
        "bundle_id": bundle.bundle_id,
        "quantize_bits": pstats["quantize_bits"],
        "use_so4_rotor": pstats["use_so4_rotor"],
        "max_kv_size": pstats["max_kv_size"],
        "kv_cache_bytes": pstats["kv_cache_bytes"],
        "kv_cache_mb": pstats["kv_cache_mb"],
        "kv_cache_gb": pstats["kv_cache_gb"],
        "peak_metal_gb": pstats["peak_metal_gb"],
        "prefill_sec": pstats["prefill_sec"],
        "prefill_tok_per_sec": pstats["prefill_tok_per_sec"],
        "total_compaction_ms": pstats["total_compaction_ms"],
        "n_compactions": pstats["n_compactions"],
        "mean_obs_skip_pct": pstats["mean_obs_skip_pct"],
        "accuracy": round(n_correct / float(max(1, len(q_results))), 4),
        "correct": n_correct,
        "total": len(q_results),
        "survival_rate": round(n_survived / float(max(1, len(q_results))), 4),
        "mean_decode_tps": round(sum(decode_tps_list) / float(max(1, len(decode_tps_list))), 2),
        "last_compaction": pstats["last_compaction"],
        "queries": q_results,
    }

    del cache
    clear_metal_memory()
    return recall_rec, scaling_rec, xray


def _aggregate_regime(recall_runs: dict[str, Any], lengths: tuple[int, ...], policies: tuple[PolicyName, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pol in policies:
        by_len: dict[str, Any] = {}
        overall_c, overall_t = 0, 0
        early_c, early_t = 0, 0
        surv_c, surv_t = 0, 0
        for length in lengths:
            rows = [
                r
                for r in recall_runs.values()
                if r.get("policy") == pol and int(r.get("target_tokens", 0)) == length and r.get("status") == "OK"
            ]
            if not rows:
                guarded = [
                    r
                    for r in recall_runs.values()
                    if r.get("policy") == pol
                    and int(r.get("target_tokens", 0)) == length
                    and r.get("status") == "EXCEEDS_M4PRO_SAFE_WORKING_SET"
                ]
                if guarded:
                    proj_gb = guarded[0].get("projected_total_gb") or (guarded[0].get("guard") or {}).get("projected_total_gb")
                    by_len[str(length)] = {"status": "EXCEEDS_M4PRO_SAFE_WORKING_SET", "projected_total_gb": proj_gb}
                continue
            c_sum = sum(int(r["correct"]) for r in rows)
            t_sum = sum(int(r["total"]) for r in rows)
            by_depth: dict[str, Any] = {}
            for d_lbl, _ in DEPTH_ZONES:
                dq = [q for r in rows for q in r["queries"] if q["depth_label"] == d_lbl]
                dc = sum(int(q["correct"]) for q in dq)
                dt = len(dq)
                d_ret = sum(float(q.get("target_retained_density", 0.0)) for q in dq) / float(max(1, dt))
                by_depth[d_lbl] = {
                    "correct": dc,
                    "total": dt,
                    "accuracy": round(dc / float(max(1, dt)), 4) if dt else 0.0,
                    "mean_retained_density": round(d_ret, 4),
                }
                if d_lbl in ("10%", "30%"):
                    early_c += dc
                    early_t += dt
            overall_c += c_sum
            overall_t += t_sum
            for r in rows:
                for q in r["queries"]:
                    surv_c += int(bool(q.get("target_survived", False)))
                    surv_t += 1
            by_len[str(length)] = {
                "status": "OK",
                "n_contexts": len(rows),
                "correct": c_sum,
                "total": t_sum,
                "accuracy": round(c_sum / float(max(1, t_sum)), 4) if t_sum else 0.0,
                "kv_cache_mb": round(sum(float(r["kv_cache_mb"]) for r in rows) / len(rows), 2),
                "peak_metal_gb": round(max(float(r["peak_metal_gb"]) for r in rows), 3),
                "mean_prefill_sec": round(sum(float(r["prefill_sec"]) for r in rows) / len(rows), 2),
                "mean_decode_tps": round(sum(float(r["mean_decode_tps"]) for r in rows) / len(rows), 2),
                "by_depth": by_depth,
            }
        out[pol] = {
            "overall_correct": overall_c,
            "overall_total": overall_t,
            "overall_accuracy": round(overall_c / float(max(1, overall_t)), 4) if overall_t else None,
            "early_10_30_correct": early_c,
            "early_10_30_total": early_t,
            "early_10_30_accuracy": round(early_c / float(max(1, early_t)), 4) if early_t else None,
            "survival_rate": round(surv_c / float(max(1, surv_t)), 4) if surv_t else None,
            "by_length": by_len,
        }
    return out


def render_v1_3_summary_svg(results: dict[str, Any], out_path: Path) -> Path:
    """Render a crisp 4-panel publication SVG summarizing v1.3 results (zero matplotlib dependency)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1360, 760
    colors = {
        "Full_KVCache": "#94a3b8",
        "MLX_RotatingKVCache": "#ef4444",
        "Chunked_SnapKV": "#f59e0b",
        "MLX_QuantizedSnapKV_4bit_NoRotor": "#fb923c",
        "MLX_GTKV_v1_2_16bit": "#38bdf8",
        "MLX_GTKV_4D_Ultra": "#a78bfa",
        "MLX_GTKV_4D_Parity": "#10b981",
    }
    labels = {
        "Full_KVCache": "Full KV (Oracle)",
        "MLX_RotatingKVCache": "Rotating (576M)",
        "Chunked_SnapKV": "SnapKV 16b (576M)",
        "MLX_QuantizedSnapKV_4bit_NoRotor": "SnapKV 4b NoRotor",
        "MLX_GTKV_v1_2_16bit": "GT-KV v1.2 (576M)",
        "MLX_GTKV_4D_Ultra": "GT-KV 4D-Ultra (162M)",
        "MLX_GTKV_4D_Parity": "GT-KV 4D-Parity (576M)",
    }

    r1 = results.get("aggregates", {}).get("regime1", {})
    r2 = results.get("aggregates", {}).get("regime2", {})
    kl_audit = results.get("kl_audit", {})
    so4_sum = results.get("so4_smoothing_audit", {}).get("summary", {})
    scaling = results.get("scaling_runs", {})

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "text { font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', Inter, sans-serif; fill: #e2e8f0; }",
        ".title { font-size: 20px; font-weight: 700; }",
        ".sub { font-size: 12px; fill: #94a3b8; }",
        ".ptitle { font-size: 14px; font-weight: 700; fill: #f8fafc; }",
        ".axis { font-size: 11px; fill: #94a3b8; }",
        ".val { font-size: 10.5px; font-weight: 700; }",
        ".card { fill: #111827; stroke: #1e293b; stroke-width: 1.2; rx: 12; }",
        ".grid { stroke: #1e293b; stroke-width: 1; stroke-dasharray: 3 3; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#0b1120"/>',
        '<text x="28" y="34" class="title">mlx-gtkv v1.3 · SO(4) 4-Bit Rotor KV Compression on 24 GB Apple M4 Pro (4K → 128K)</text>',
        '<text x="28" y="54" class="sub">Qwen3-4B-Instruct-2507-6bit · Locked 8-Weight GT-KV Law (0 New Weights) · 4D-Ultra 162.0 MiB (113.8x @ 128K) · 4D-Parity 575.9 MiB (14,560 Slots)</text>',
    ]

    # Panel A (Top-Left): Regime 1 Recall Scaling 16K -> 128K
    px, py, pw, ph = 24, 74, 646, 315
    svg.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" class="card"/>')
    svg.append(f'<text x="{px+16}" y="{py+26}" class="ptitle">A. Regime 1 Agentic Coding Stream Recall (16K → 128K)</text>')
    gx, gy, gw, gh = px + 56, py + 48, pw - 90, ph - 98
    for pct in (0, 25, 50, 75, 100):
        yy = gy + gh - (pct / 100.0) * gh
        svg.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" class="axis">{pct}%</text>')
    r1_lens = [16384, 32768, 65536, 98304, 131072]
    for i, ln in enumerate(r1_lens):
        xx = gx + (i / float(len(r1_lens) - 1)) * gw
        svg.append(f'<text x="{xx:.1f}" y="{gy+gh+18}" text-anchor="middle" class="axis">{ln//1024}K</text>')
    for pol in REGIME1_POLICIES:
        pts = []
        by_l = r1.get(pol, {}).get("by_length", {})
        for i, ln in enumerate(r1_lens):
            cell = by_l.get(str(ln), {})
            if cell.get("status") == "OK":
                xx = gx + (i / float(len(r1_lens) - 1)) * gw
                yy = gy + gh - float(cell["accuracy"]) * gh
                pts.append((xx, yy))
        if len(pts) >= 2:
            d_path = " ".join(f"{'M' if j == 0 else 'L'} {x:.1f} {y:.1f}" for j, (x, y) in enumerate(pts))
            sw = 3.0 if pol in ("MLX_GTKV_4D_Parity", "MLX_GTKV_4D_Ultra") else 1.8
            dash = ' stroke-dasharray="5 4"' if pol == "Full_KVCache" else ""
            svg.append(f'<path d="{d_path}" fill="none" stroke="{colors[pol]}" stroke-width="{sw}"{dash}/>')
        for x, y in pts:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[pol]}"/>')
    # Compact legend inside bottom of Panel A
    for idx, pol in enumerate(REGIME1_POLICIES):
        lx = px + 18 + (idx % 4) * 158
        ly = py + ph - 26 + (idx // 4) * 15
        svg.append(f'<rect x="{lx}" y="{ly-8}" width="10" height="3.5" fill="{colors[pol]}" rx="1.5"/>')
        svg.append(f'<text x="{lx+14}" y="{ly-3}" class="axis" style="font-size:9.5px">{labels[pol]}</text>')

    # Panel B (Top-Right): Regime 2 100%-Unique Dense Context Recall (16K & 32K, 0% Clutter)
    px, py, pw, ph = 690, 74, 646, 315
    svg.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" class="card"/>')
    svg.append(f'<text x="{px+16}" y="{py+26}" class="ptitle">B. Regime 2: 100%-Unique Dense Code + 5-Hop VT (0% Clutter, 576 MiB Parity)</text>')
    gx, gy, gw, gh = px + 56, py + 48, pw - 86, ph - 98
    for pct in (0, 25, 50, 75, 100):
        yy = gy + gh - (pct / 100.0) * gh
        svg.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" class="axis">{pct}%</text>')
    n_p = len(REGIME2_POLICIES)
    bar_grp_w = gw / float(n_p)
    for pi, pol in enumerate(REGIME2_POLICIES):
        by_l = r2.get(pol, {}).get("by_length", {})
        bx0 = gx + pi * bar_grp_w + 8
        bw = max(12.0, (bar_grp_w - 22) / 2.0)
        for li, (ln, alpha) in enumerate(((16384, "0.95"), (32768, "0.55"))):
            acc = float(by_l.get(str(ln), {}).get("accuracy", 0.0))
            bh = acc * gh
            bx = bx0 + li * (bw + 4)
            by = gy + gh - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{colors[pol]}" fill-opacity="{alpha}" rx="3"/>')
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{max(gy+10, by-4):.1f}" text-anchor="middle" class="val" style="font-size:9.5px">{int(round(acc*100))}%</text>')
        short_lbl = labels[pol].replace(" (576M)", "").replace(" (162M)", "").replace(" (Oracle)", "")
        svg.append(f'<text x="{bx0+bw+2:.1f}" y="{gy+gh+16}" text-anchor="middle" class="axis" style="font-size:9px">{short_lbl[:14]}</text>')
    svg.append(f'<text x="{px+pw-18}" y="{py+ph-12}" text-anchor="end" class="axis">Solid bar = 16K Dense · Translucent bar = 32K Dense</text>')

    # Panel C (Bottom-Left): KV Cache Footprint & Peak Metal 4K -> 128K
    px, py, pw, ph = 24, 410, 646, 325
    svg.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" class="card"/>')
    svg.append(f'<text x="{px+16}" y="{py+26}" class="ptitle">C. Peak Metal GPU Memory Cliff (4K → 128K on 24 GB M4 Pro)</text>')
    gx, gy, gw, gh = px + 56, py + 48, pw - 90, ph - 98
    max_gb = 24.0
    for gb in (0, 6, 12, 18, 24):
        yy = gy + gh - (gb / max_gb) * gh
        svg.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" class="grid"/>')
        svg.append(f'<text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" class="axis">{gb} GB</text>')
    # 82% safe working set line (15.64 GB)
    y_safe = gy + gh - (15.64 / max_gb) * gh
    svg.append(f'<line x1="{gx}" y1="{y_safe:.1f}" x2="{gx+gw}" y2="{y_safe:.1f}" stroke="#ef4444" stroke-width="1.4" stroke-dasharray="6 4"/>')
    svg.append(f'<text x="{gx+gw-4}" y="{y_safe-5:.1f}" text-anchor="end" class="axis" style="fill:#f87171">82% M4 Pro Safe Limit (15.64 GB)</text>')
    for i, ln in enumerate(SCALING_LENGTHS):
        xx = gx + (i / float(len(SCALING_LENGTHS) - 1)) * gw
        svg.append(f'<text x="{xx:.1f}" y="{gy+gh+18}" text-anchor="middle" class="axis">{ln//1024}K</text>')
    for pol in ("Full_KVCache", "MLX_GTKV_v1_2_16bit", "MLX_GTKV_4D_Parity", "MLX_GTKV_4D_Ultra"):
        pts = []
        for i, ln in enumerate(SCALING_LENGTHS):
            row = scaling.get(f"{ln}_{pol}", {})
            gb_v = row.get("peak_metal_gb") if row.get("status") == "OK" else row.get("projected_total_gb")
            if gb_v is not None:
                xx = gx + (i / float(len(SCALING_LENGTHS) - 1)) * gw
                yy = gy + gh - min(max_gb, float(gb_v)) / max_gb * gh
                pts.append((xx, yy, row.get("status") == "OK"))
        if len(pts) >= 2:
            d_path = " ".join(f"{'M' if j == 0 else 'L'} {x:.1f} {y:.1f}" for j, (x, y, _) in enumerate(pts))
            sw = 3.0 if "4D" in pol else 2.0
            dash = ' stroke-dasharray="5 4"' if pol == "Full_KVCache" else ""
            svg.append(f'<path d="{d_path}" fill="none" stroke="{colors[pol]}" stroke-width="{sw}"{dash}/>')
        for x, y, is_ok in pts:
            if is_ok:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[pol]}"/>')
            else:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="none" stroke="#ef4444" stroke-width="2"/>')

    # Panel D (Bottom-Right): SO(4) Outlier Smoothing + Teacher-Forced KL(Full || Policy) Audit
    px, py, pw, ph = 690, 410, 646, 325
    svg.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" class="card"/>')
    svg.append(f'<text x="{px+16}" y="{py+26}" class="ptitle">D. SO(4) Outlier Smoothing &amp; Teacher-Forced Logit KL(Full || Policy)</text>')
    # Left sub-table: SO(4) smoothing summary
    svg.append(f'<text x="{px+20}" y="{py+56}" class="axis" style="fill:#38bdf8;font-weight:700">SO(4) R_64 Channel Smoothing (Qwen3-4B)</text>')
    sm_rows = [
        ("Key P95 Crest", f"{so4_sum.get('K_crest_raw_p95', 0):.2f} → {so4_sum.get('K_crest_so4_p95', 0):.2f}"),
        ("Key Kurtosis", f"{so4_sum.get('K_kurt_raw_mean', 0):.2f} → {so4_sum.get('K_kurt_so4_mean', 0):.2f}"),
        ("Key 4-bit MSE", f"-{so4_sum.get('K_mse_reduction_pct', 0):.1f}% (SNR {so4_sum.get('K_snr_raw_db', 0):.1f}→{so4_sum.get('K_snr_so4_db', 0):.1f} dB)"),
        ("Val P95 Crest", f"{so4_sum.get('V_crest_raw_p95', 0):.2f} → {so4_sum.get('V_crest_so4_p95', 0):.2f}"),
        ("Val Kurtosis", f"{so4_sum.get('V_kurt_raw_mean', 0):.2f} → {so4_sum.get('V_kurt_so4_mean', 0):.2f}"),
        ("Val 4-bit MSE", f"-{so4_sum.get('V_mse_reduction_pct', 0):.1f}% (SNR {so4_sum.get('V_snr_raw_db', 0):.1f}→{so4_sum.get('V_snr_so4_db', 0):.1f} dB)"),
    ]
    for ri, (k_txt, v_txt) in enumerate(sm_rows):
        yy = py + 82 + ri * 34
        svg.append(f'<text x="{px+20}" y="{yy}" class="axis">{k_txt}</text>')
        svg.append(f'<text x="{px+128}" y="{yy}" class="val" style="fill:#10b981">{v_txt}</text>')

    # Right sub-bars: Dense 16K KL(Full || Policy) (lower is better)
    kl_16k = kl_audit.get("16384", {})
    svg.append(f'<text x="{px+350}" y="{py+56}" class="axis" style="fill:#a78bfa;font-weight:700">16K Dense KL(Full || Policy) ↓</text>')
    kl_order = [
        ("MLX_GTKV_4D_Parity", "GT-KV 4D-Parity (SO4)"),
        ("MLX_GTKV_4bit_NoRotor_Parity", "GT-KV 4b NoRotor"),
        ("MLX_QuantizedSnapKV_4bit_NoRotor", "SnapKV 4b NoRotor"),
        ("MLX_GTKV_4D_Ultra", "GT-KV 4D-Ultra (162M)"),
        ("MLX_GTKV_v1_2_16bit", "GT-KV v1.2 (16b)"),
        ("Chunked_SnapKV", "SnapKV (16b)"),
    ]
    max_kl = max([float(kl_16k.get(p, {}).get("kl_full_to_policy", 0.01)) for p, _ in kl_order] + [0.05])
    for ri, (pol, lbl) in enumerate(kl_order):
        yy = py + 76 + ri * 38
        val = float(kl_16k.get(pol, {}).get("kl_full_to_policy", 0.0))
        bw = min(210.0, (val / max_kl) * 200.0)
        col = colors.get(pol, "#64748b")
        svg.append(f'<text x="{px+350}" y="{yy}" class="axis" style="font-size:10px">{lbl}</text>')
        svg.append(f'<rect x="{px+350}" y="{yy+5}" width="{max(4.0, bw):.1f}" height="12" fill="{col}" rx="3"/>')
        svg.append(f'<text x="{px+356+max(4.0, bw):.1f}" y="{yy+15}" class="val" style="font-size:10px">{val:.4f}</text>')

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run mlx-gtkv v1.3 Dual-Regime M4 Pro Benchmark Suite.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--svg", type=Path, default=DEFAULT_SVG_PATH)
    parser.add_argument("--n-contexts", type=int, default=3)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--fresh", action="store_true", default=False)
    parser.add_argument("--skip-regime1", action="store_true", default=False)
    parser.add_argument("--skip-regime2", action="store_true", default=False)
    args = parser.parse_args(argv)

    t_bench_start = time.perf_counter()
    model, tokenizer, snap_path = load_local_qwen3()
    weights_bytes = get_active_metal_bytes()
    hw = get_metal_device_info()
    sources, incidents = load_real_repo_sources()

    # Warm up Metal fused 4-bit SDPA shader once so first decode measurement has zero JIT compile skew
    from mlx_lm.models.base import quantized_scaled_dot_product_attention

    _wq = mx.zeros((1, 32, 1, 128), dtype=mx.bfloat16)
    _wk = mx.quantize(mx.zeros((1, 8, 64, 128), dtype=mx.bfloat16), group_size=64, bits=4)
    _wv = mx.quantize(mx.zeros((1, 8, 64, 128), dtype=mx.bfloat16), group_size=64, bits=4)
    _wo = quantized_scaled_dot_product_attention(_wq, _wk, _wv, scale=128**-0.5, mask=None, group_size=64, bits=4)
    mx.eval(_wo)
    del _wq, _wk, _wv, _wo
    clear_metal_memory()

    print(
        f"[mlx-gtkv v1.3] Loaded offline Qwen3-4B ({weights_bytes/1e9:.3f} GB weights) on "
        f"{hw['device_name']} ({hw['memory_size_gib']} GiB, 82% guard={hw['safe_working_set_82pct_gb']} GB)",
        flush=True,
    )

    if args.out.is_file() and args.resume and (not args.fresh):
        results = json.loads(args.out.read_text(encoding="utf-8"))
        print(f"[resume] Loaded existing checkpoint from {args.out}", flush=True)
    else:
        results = {
            "benchmark": "mlx_gtkv_v1_3_m4pro_dual_regime",
            "version": "1.3.0",
            "created_utc": _now_iso(),
            "model_id": "mlx-community/Qwen3-4B-Instruct-2507-6bit",
            "model_snapshot_hash": snap_path.name,
            "locked_law_sha256": LOCKED_LAW_SHA256,
            "policy_meta": POLICY_META,
            "config_ultra": MLXGTKVConfig.v1_3_4d_ultra().to_dict(),
            "config_parity": MLXGTKVConfig.v1_3_4d_parity().to_dict(),
            "hardware": {**hw, "model_weights_bytes": weights_bytes, "model_weights_gb": round(weights_bytes / 1e9, 3)},
            "so4_smoothing_audit": {},
            "scaling_runs": {},
            "regime1_recall_runs": {},
            "regime2_dense_runs": {},
            "kl_audit": {},
            "xray_snapshots": {},
            "dense_xray_snapshots": {},
            "bundle_catalog": {},
            "aggregates": {},
        }

    # Always import immutable v1.2 baseline cells that aren't already present
    _seed_from_v1_2_baseline(results)
    _save_json(args.out, results)

    # -------------------------------------------------------------------------
    # Stage 0: Layer-by-Layer SO(4) Outlier Smoothing Audit (K & V)
    # -------------------------------------------------------------------------
    if not results.get("so4_smoothing_audit"):
        print("\n=== Stage 0: SO(4) Outlier-Smoothing Audit (Qwen3-4B K & V) ===", flush=True)
        results["so4_smoothing_audit"] = run_so4_outlier_smoothing_audit(model, tokenizer, sources)
        s0 = results["so4_smoothing_audit"]["summary"]
        print(
            f"  K: P95 crest {s0['K_crest_raw_p95']} -> {s0['K_crest_so4_p95']}, "
            f"MSE -{s0['K_mse_reduction_pct']}% | "
            f"V: P95 crest {s0['V_crest_raw_p95']} -> {s0['V_crest_so4_p95']}, "
            f"MSE -{s0['V_mse_reduction_pct']}%",
            flush=True,
        )
        _save_json(args.out, results)

    # -------------------------------------------------------------------------
    # Stage 1: Short-Context Scaling Curve (4K, 8K) for New v1.3 4-Bit Policies
    # -------------------------------------------------------------------------
    print("\n=== Stage 1: Short-Context Scaling (4K, 8K) for v1.3 4-Bit Policies ===", flush=True)
    for length in (4096, 8192):
        bundle = build_repo_audit_bundle(tokenizer, target_tokens=length, context_idx=0, sources=sources, incidents=incidents)
        for pol in ("MLX_QuantizedSnapKV_4bit_NoRotor", "MLX_GTKV_4D_Ultra", "MLX_GTKV_4D_Parity"):
            skey = f"{length}_{pol}"
            if skey in results["scaling_runs"]:
                continue
            cfg = resolve_policy_config(pol, None)
            clear_metal_memory()
            cache, last_logits, pstats = prefill_prefix(model, bundle.prefix_token_ids, pol, config=cfg, seal_nonuniform=True, reset_peak=True)
            assert last_logits is not None
            dec = generate_greedy(model, tokenizer, cache, last_logits, max_new_tokens=args.decode_tokens, stop_on_eos=False)
            results["scaling_runs"][skey] = {
                "status": "OK",
                "source": "v1_3_fresh",
                "policy": pol,
                "target_tokens": length,
                "actual_tokens": bundle.actual_tokens,
                "quantize_bits": pstats["quantize_bits"],
                "use_so4_rotor": pstats["use_so4_rotor"],
                "max_kv_size": pstats["max_kv_size"],
                "kv_cache_bytes": pstats["kv_cache_bytes"],
                "kv_cache_mb": pstats["kv_cache_mb"],
                "kv_cache_gb": pstats["kv_cache_gb"],
                "peak_metal_gb": pstats["peak_metal_gb"],
                "prefill_sec": pstats["prefill_sec"],
                "prefill_tok_per_sec": pstats["prefill_tok_per_sec"],
                "total_compaction_ms": pstats["total_compaction_ms"],
                "n_compactions": pstats["n_compactions"],
                "mean_obs_skip_pct": pstats["mean_obs_skip_pct"],
                "decode_tokens": dec["n_generated"],
                "t_first_token_ms": dec["t_first_token_ms"],
                "decode_tok_per_sec": dec["decode_tok_per_sec"],
            }
            print(
                f"  [{skey}] kv={pstats['kv_cache_mb']} MiB peak={pstats['peak_metal_gb']} GB "
                f"prefill={pstats['prefill_sec']}s dec={dec['decode_tok_per_sec']} tok/s",
                flush=True,
            )
            del cache
            clear_metal_memory()
            _save_json(args.out, results)

    # -------------------------------------------------------------------------
    # Stage 2: Regime 2 — 100%-Unique Dense Non-Repetitive Contexts (16K & 32K) + KL Audit
    # -------------------------------------------------------------------------
    if not args.skip_regime2:
        print("\n=== Stage 2: Regime 2 — 100%-Unique Dense Contexts (16K & 32K, 0% Clutter) + KL Audit ===", flush=True)
        for length in REGIME2_LENGTHS:
            l_str = str(length)
            bundle0 = build_dense_unique_benchmark(
                tokenizer, target_tokens=length, context_idx=0, sources=sources, incidents=incidents
            )
            results["bundle_catalog"][f"dense_{length}"] = bundle0.to_metadata()
            if l_str not in results["kl_audit"]:
                results["kl_audit"][l_str] = {}

            # 2A + ctx0 combined: run prefix ONCE per policy for BOTH KL Audit and ctx0 QA + X-Ray!
            kl_policies = list(REGIME2_POLICIES) + list(KL_EXTRA_POLICIES)
            need_any_kl = any(p not in results["kl_audit"][l_str] for p in kl_policies)
            ref_lp: mx.array | None = None
            ref_ppl: float = 0.0

            if need_any_kl:
                print(f"  [KL + ctx0 @ {length//1024}K Dense] Prefilling Full_KVCache reference...", flush=True)
                cfg_full = resolve_policy_config("Full_KVCache", None)
                clear_metal_memory()
                c_ref, _, ps_ref = prefill_prefix(
                    model, bundle0.prefix_token_ids, "Full_KVCache", config=cfg_full, reset_peak=True
                )
                before_off = c_ref[0].offset
                ref_lp, ref_ppl = compute_teacher_forced_logprobs(
                    model, c_ref, bundle0.kl_eval_token_ids, "Full_KVCache", config=cfg_full, clone=False
                )
                n_added = c_ref[0].offset - before_off
                if n_added > 0:
                    for c in c_ref:
                        c.trim(n_added)
                results["kl_audit"][l_str]["Full_KVCache"] = {
                    "kl_full_to_policy": 0.0,
                    "kl_max_token": 0.0,
                    "top1_agreement": 1.0,
                    "perplexity": round(ref_ppl, 4),
                    "kv_cache_mb": ps_ref["kv_cache_mb"],
                    "n_eval_tokens": int(ref_lp.shape[0]),
                }
                # Also score Full_KVCache ctx0 dense QA while cache is hot!
                rkey_full0 = f"dense_{length}_ctx0_Full_KVCache"
                if rkey_full0 not in results["regime2_dense_runs"]:
                    xray_f = extract_xray_telemetry(
                        c_ref,
                        total_prefix_tokens=bundle0.actual_tokens,
                        file_spans=bundle0.file_spans,
                        target_spans=[q.to_dict() for q in bundle0.questions],
                    )
                    q_res_f: list[dict[str, Any]] = []
                    nc_f, dtps_f = 0, []
                    for qi, q in enumerate(bundle0.questions):
                        q_ids = tokenizer.encode(format_audit_query_prompt(q.question), add_special_tokens=False)
                        b_off = c_ref[0].offset
                        wc, q_logits, q_info = prefill_query_turn(
                            model, c_ref, q_ids, "Full_KVCache", config=cfg_full, clone=False
                        )
                        gen = generate_greedy(model, tokenizer, wc, q_logits, max_new_tokens=32, stop_on_eos=True)
                        n_add = c_ref[0].offset - b_off
                        if n_add > 0:
                            for c in c_ref:
                                c.trim(n_add)
                        pred = str(gen["text"]).strip()
                        ok_a = score_answer_exact(pred, q.answer)
                        nc_f += int(ok_a)
                        dtps_f.append(float(gen["decode_tok_per_sec"]))
                        q_res_f.append(
                            {
                                "id": q.id,
                                "depth_label": q.depth_label,
                                "depth_pct": q.depth_pct,
                                "kind": q.kind,
                                "file_name": q.file_name,
                                "ground_truth": q.answer,
                                "prediction": pred,
                                "correct": ok_a,
                                "decode_tok_per_sec": gen["decode_tok_per_sec"],
                                "t_first_token_ms": gen["t_first_token_ms"],
                                "query_prefill_ms": q_info["query_prefill_ms"],
                                "target_retained_density": 1.0,
                                "target_coord_density": 1.0,
                                "target_survived": True,
                            }
                        )
                    results["regime2_dense_runs"][rkey_full0] = {
                        "status": "OK",
                        "source": "v1_3_fresh",
                        "policy": "Full_KVCache",
                        "target_tokens": length,
                        "context_idx": 0,
                        "bundle_id": bundle0.bundle_id,
                        "quantize_bits": 16,
                        "use_so4_rotor": False,
                        "max_kv_size": length,
                        "kv_cache_bytes": ps_ref["kv_cache_bytes"],
                        "kv_cache_mb": ps_ref["kv_cache_mb"],
                        "kv_cache_gb": ps_ref["kv_cache_gb"],
                        "peak_metal_gb": ps_ref["peak_metal_gb"],
                        "prefill_sec": ps_ref["prefill_sec"],
                        "prefill_tok_per_sec": ps_ref["prefill_tok_per_sec"],
                        "total_compaction_ms": 0.0,
                        "n_compactions": 0,
                        "mean_obs_skip_pct": 0.0,
                        "accuracy": round(nc_f / float(max(1, len(q_res_f))), 4),
                        "correct": nc_f,
                        "total": len(q_res_f),
                        "survival_rate": 1.0,
                        "mean_decode_tps": round(sum(dtps_f) / float(max(1, len(dtps_f))), 2),
                        "last_compaction": None,
                        "queries": q_res_f,
                    }
                    results["dense_xray_snapshots"][f"{length}_Full_KVCache"] = xray_f
                    print(
                        f"  [{rkey_full0:48s}] acc={nc_f}/{len(q_res_f)} PPL={ref_ppl:.3f} "
                        f"kv={ps_ref['kv_cache_mb']} MiB dec={results['regime2_dense_runs'][rkey_full0]['mean_decode_tps']} tok/s",
                        flush=True,
                    )
                del c_ref
                clear_metal_memory()
                _save_json(args.out, results)

                for pol in kl_policies:
                    if pol == "Full_KVCache":
                        continue
                    rkey0 = f"dense_{length}_ctx0_{pol}"
                    need_kl = pol not in results["kl_audit"][l_str]
                    need_r0 = (pol in REGIME2_POLICIES) and (rkey0 not in results["regime2_dense_runs"])
                    if (not need_kl) and (not need_r0):
                        continue
                    cfg_p = resolve_policy_config(pol, None)
                    clear_metal_memory()
                    c_p, _, ps_p = prefill_prefix(
                        model, bundle0.prefix_token_ids, pol, config=cfg_p, seal_nonuniform=True, reset_peak=True
                    )
                    if need_kl and ref_lp is not None:
                        pol_lp, pol_ppl = compute_teacher_forced_logprobs(
                            model, c_p, bundle0.kl_eval_token_ids, pol, config=cfg_p, clone=True
                        )
                        kl_m = compute_kl_divergence_metrics(ref_lp, pol_lp)
                        results["kl_audit"][l_str][pol] = {
                            **kl_m,
                            "perplexity": round(pol_ppl, 4),
                            "ppl_delta": round(pol_ppl - ref_ppl, 4),
                            "kv_cache_mb": ps_p["kv_cache_mb"],
                            "max_kv_size": ps_p["max_kv_size"],
                            "quantize_bits": ps_p["quantize_bits"],
                            "use_so4_rotor": ps_p["use_so4_rotor"],
                        }
                        print(
                            f"    KL@{length//1024}K [{pol:32s}]: KL={kl_m['kl_full_to_policy']:.5f}, "
                            f"PPL={pol_ppl:.3f} (ref {ref_ppl:.3f}), top1={kl_m['top1_agreement']:.3f}",
                            flush=True,
                        )
                        del pol_lp
                    if need_r0:
                        xray_p = extract_xray_telemetry(
                            c_p,
                            total_prefix_tokens=bundle0.actual_tokens,
                            file_spans=bundle0.file_spans,
                            target_spans=[q.to_dict() for q in bundle0.questions],
                        )
                        q_res_p: list[dict[str, Any]] = []
                        nc_p, ns_p, dtps_p = 0, 0, []
                        for qi, q in enumerate(bundle0.questions):
                            q_ids = tokenizer.encode(format_audit_query_prompt(q.question), add_special_tokens=False)
                            wc, q_logits, q_info = prefill_query_turn(
                                model, c_p, q_ids, pol, config=cfg_p, clone=True
                            )
                            gen = generate_greedy(model, tokenizer, wc, q_logits, max_new_tokens=32, stop_on_eos=True)
                            del wc
                            pred = str(gen["text"]).strip()
                            ok_a = score_answer_exact(pred, q.answer)
                            nc_p += int(ok_a)
                            ts = xray_p["target_spans"][qi] if qi < len(xray_p["target_spans"]) else {}
                            surv = bool(ts.get("survived", False))
                            ns_p += int(surv)
                            dtps_p.append(float(gen["decode_tok_per_sec"]))
                            q_res_p.append(
                                {
                                    "id": q.id,
                                    "depth_label": q.depth_label,
                                    "depth_pct": q.depth_pct,
                                    "kind": q.kind,
                                    "file_name": q.file_name,
                                    "ground_truth": q.answer,
                                    "prediction": pred,
                                    "correct": ok_a,
                                    "decode_tok_per_sec": gen["decode_tok_per_sec"],
                                    "t_first_token_ms": gen["t_first_token_ms"],
                                    "query_prefill_ms": q_info["query_prefill_ms"],
                                    "query_obs_skip_pct": q_info.get("obs_skip_pct"),
                                    "target_retained_density": ts.get("retained_density", 0.0),
                                    "target_coord_density": ts.get("coord_density", 0.0),
                                    "target_survived": surv,
                                }
                            )
                        results["regime2_dense_runs"][rkey0] = {
                            "status": "OK",
                            "source": "v1_3_fresh",
                            "policy": pol,
                            "target_tokens": length,
                            "context_idx": 0,
                            "bundle_id": bundle0.bundle_id,
                            "quantize_bits": ps_p["quantize_bits"],
                            "use_so4_rotor": ps_p["use_so4_rotor"],
                            "max_kv_size": ps_p["max_kv_size"],
                            "kv_cache_bytes": ps_p["kv_cache_bytes"],
                            "kv_cache_mb": ps_p["kv_cache_mb"],
                            "kv_cache_gb": ps_p["kv_cache_gb"],
                            "peak_metal_gb": ps_p["peak_metal_gb"],
                            "prefill_sec": ps_p["prefill_sec"],
                            "prefill_tok_per_sec": ps_p["prefill_tok_per_sec"],
                            "total_compaction_ms": ps_p["total_compaction_ms"],
                            "n_compactions": ps_p["n_compactions"],
                            "mean_obs_skip_pct": ps_p["mean_obs_skip_pct"],
                            "accuracy": round(nc_p / float(max(1, len(q_res_p))), 4),
                            "correct": nc_p,
                            "total": len(q_res_p),
                            "survival_rate": round(ns_p / float(max(1, len(q_res_p))), 4),
                            "mean_decode_tps": round(sum(dtps_p) / float(max(1, len(dtps_p))), 2),
                            "last_compaction": ps_p["last_compaction"],
                            "queries": q_res_p,
                        }
                        results["dense_xray_snapshots"][f"{length}_{pol}"] = xray_p
                        print(
                            f"  [{rkey0:48s}] acc={nc_p}/{len(q_res_p)} kv={ps_p['kv_cache_mb']} MiB "
                            f"peak={ps_p['peak_metal_gb']} GB dec={results['regime2_dense_runs'][rkey0]['mean_decode_tps']} tok/s",
                            flush=True,
                        )
                    del c_p
                    clear_metal_memory()
                    _save_json(args.out, results)
                if ref_lp is not None:
                    del ref_lp
                    clear_metal_memory()

            # 2B. Remaining Dense Unique contexts (ctx1, ctx2, ...)
            for ctx_i in range(args.n_contexts):
                bundle = (
                    bundle0
                    if ctx_i == 0
                    else build_dense_unique_benchmark(
                        tokenizer, target_tokens=length, context_idx=ctx_i, sources=sources, incidents=incidents
                    )
                )
                for pol in REGIME2_POLICIES:
                    rkey = f"dense_{length}_ctx{ctx_i}_{pol}"
                    if rkey in results["regime2_dense_runs"]:
                        continue
                    rec, _, xray = _evaluate_bundle_and_scaling(
                        model,
                        tokenizer,
                        bundle,
                        pol,
                        weights_bytes=weights_bytes,
                        measure_scaling_decode=False,
                    )
                    results["regime2_dense_runs"][rkey] = rec
                    if ctx_i == 0 and xray is not None:
                        results["dense_xray_snapshots"][f"{length}_{pol}"] = xray
                    print(
                        f"  [{rkey:48s}] acc={rec.get('correct')}/{rec.get('total')} "
                        f"kv={rec.get('kv_cache_mb')} MiB peak={rec.get('peak_metal_gb')} GB "
                        f"dec={rec.get('mean_decode_tps')} tok/s",
                        flush=True,
                    )
                    _save_json(args.out, results)

    # -------------------------------------------------------------------------
    # Stage 3: Regime 1 — Agentic Coding/Log Stream (16K -> 128K) + Scaling Curve
    # -------------------------------------------------------------------------
    if not args.skip_regime1:
        print("\n=== Stage 3: Regime 1 — Agentic Coding Stream (16K → 128K) ===", flush=True)
        for length in REGIME1_LENGTHS:
            for ctx_i in range(args.n_contexts):
                bundle = build_repo_audit_bundle(
                    tokenizer, target_tokens=length, context_idx=ctx_i, sources=sources, incidents=incidents
                )
                if ctx_i == 0:
                    results["bundle_catalog"][str(length)] = bundle.to_metadata()
                for pol in REGIME1_POLICIES:
                    rkey = f"{length}_ctx{ctx_i}_{pol}"
                    skey = f"{length}_{pol}"
                    need_recall = rkey not in results["regime1_recall_runs"]
                    need_scale = (ctx_i == 0) and (skey not in results["scaling_runs"])
                    if (not need_recall) and (not need_scale):
                        continue

                    rec, srec, xray = _evaluate_bundle_and_scaling(
                        model,
                        tokenizer,
                        bundle,
                        pol,
                        weights_bytes=weights_bytes,
                        measure_scaling_decode=need_scale,
                        decode_tokens=args.decode_tokens,
                    )
                    if need_recall:
                        results["regime1_recall_runs"][rkey] = rec
                    if need_scale and srec is not None:
                        results["scaling_runs"][skey] = srec
                    if ctx_i == 0 and xray is not None:
                        results["xray_snapshots"][f"{length}_{pol}"] = xray

                    if rec.get("status") == "OK":
                        print(
                            f"  [{rkey:48s}] acc={rec['correct']}/{rec['total']} "
                            f"kv={rec['kv_cache_mb']} MiB peak={rec['peak_metal_gb']} GB "
                            f"prefill={rec['prefill_sec']}s comp={rec['total_compaction_ms']}ms "
                            f"dec={rec['mean_decode_tps']} tok/s obs_skip={rec.get('mean_obs_skip_pct')}%",
                            flush=True,
                        )
                    else:
                        print(f"  [{rkey:48s}] {rec.get('status')} (proj={rec.get('projected_total_gb')} GB)", flush=True)
                    _save_json(args.out, results)

    # -------------------------------------------------------------------------
    # Stage 4: Aggregates + Publication SVG Figure
    # -------------------------------------------------------------------------
    results["aggregates"] = {
        "regime1": _aggregate_regime(results["regime1_recall_runs"], REGIME1_LENGTHS, REGIME1_POLICIES),
        "regime2": _aggregate_regime(results["regime2_dense_runs"], REGIME2_LENGTHS, REGIME2_POLICIES),
    }
    results["completed_utc"] = _now_iso()
    results["elapsed_sec"] = round(time.perf_counter() - t_bench_start, 2)
    _save_json(args.out, results)
    svg_path = render_v1_3_summary_svg(results, args.svg)
    print(f"\n[DONE] Saved results -> {args.out} and figure -> {svg_path} ({results['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
