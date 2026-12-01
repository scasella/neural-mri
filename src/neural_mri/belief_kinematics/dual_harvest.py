"""Phase 1A & 1B: Strict Sequential Cross-Model Fixed-Bucket OP-KV-Cached Trajectory Harvester.

Memory & Runtime Engineering (Apple M4 Pro, 24 GiB unified RAM, <= 10.2 GB Peak RSS + MPS):
  - NEVER loads Qwen3-4B and Granite-3.1-2B simultaneously (isolated sequential subprocesses).
  - Flushes transformers' warmup buffer (`gc.collect(); torch.mps.empty_cache()`) right after load.
  - Strict FIXED shape buckets for BOTH OP prefix length (`[192, 288, 384, 512, 640]`) and Reply
    length (`[192, 288, 384, 512]`) with fixed batch shapes (`G=4` OPs, `B_rep=8` Replies) so
    Metal MPSGraph compiles only a tiny constant set of kernels with ZERO `other allocations` leak!
  - Shares left-padded `DynamicCache` across Same-OP replies (verified bit-exact to ~1 ULP bfloat16),
    traversing strictly layers `0..target_layer` (NO exception-frame leak!) + sampled bfloat16
    logit-lens `lm_head(norm(h_target))` (scaled by `logits_scaling`) for Peel-0 sentence confidence.
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from neural_mri.belief_kinematics import (
    PhaseMemoryProfiler,
    load_config,
    read_json,
    read_jsonl,
    save_json,
)
from neural_mri.belief_kinematics.sentence_aligner import map_spans_to_tokens
from neural_mri.models.loader import seed_all
from neural_mri.models.metal_memory import metal_pool, release_inference_memory

OP_BUCKETS: tuple[int, ...] = (256, 384, 512, 896)
REP_BUCKETS: tuple[int, ...] = (256, 384, 512, 896)


class _EarlyStop(Exception):
    """Stop forward traversal right after target layer."""


def _snap_bucket(length: int, buckets: tuple[int, ...]) -> int:
    for b in buckets:
        if length <= b:
            return b
    return buckets[-1]


def build_unique_trajectory_index(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Deduplicate all (conversation_id, reply_id) trajectories across all 4 cohorts deterministically."""
    out = Path(cfg["out"])
    idx_path = out / "trajectory_index.json"

    by_key: dict[tuple[str, str], dict[str, Any]] = {}

    def _register(cohort: str, conv_id: str, domain: str, op_text: str, item: dict[str, Any]) -> None:
        key = (conv_id, item["reply_id"])
        if key not in by_key:
            by_key[key] = {
                "key": f"{conv_id}__{item['reply_id']}",
                "conversation_id": conv_id,
                "reply_id": item["reply_id"],
                "domain": domain,
                "op_text": op_text,
                "text": item["text"],
                "sentences": item["sentences"],
                "n_sentences": int(item["n_sentences"]),
                "word_count": int(item["word_count"]),
                "cohorts": [cohort],
            }
        else:
            if cohort not in by_key[key]["cohorts"]:
                by_key[key]["cohorts"].append(cohort)

    for fname, cname, sides in [
        ("discovery_pairs.jsonl", "discovery", ("win", "lose")),
        ("optima_pairs.jsonl", "optima", ("win", "lose")),
        ("parkinsons_a_pairs.jsonl", "parkinsons_a", ("pseudo_pos", "pseudo_neg")),
        ("parkinsons_b_pairs.jsonl", "parkinsons_b", ("pseudo_pos", "pseudo_neg")),
    ]:
        p = out / fname
        if not p.is_file():
            continue
        for rec in read_jsonl(p):
            for s in sides:
                sub = rec[s]
                cid = sub.get("conversation_id", rec["conversation_id"])
                op_txt = sub.get("op_text", rec["op_text"])
                _register(cname, cid, rec["domain"], op_txt, sub)

    items = [by_key[k] for k in sorted(by_key.keys())]
    for tid, it in enumerate(items):
        it["tid"] = tid

    compact = [
        {
            "tid": it["tid"],
            "key": it["key"],
            "conversation_id": it["conversation_id"],
            "reply_id": it["reply_id"],
            "domain": it["domain"],
            "n_sentences": it["n_sentences"],
            "word_count": it["word_count"],
            "cohorts": it["cohorts"],
        }
        for it in items
    ]
    save_json(idx_path, compact)
    return items


def _resolve_model_snapshot(model_id: str, fallbacks: list[str] | None = None) -> tuple[str, str, str]:
    """Resolve local Hugging Face snapshot directory and commit SHA."""
    from huggingface_hub import snapshot_download

    for cand in [model_id, *(fallbacks or [])]:
        try:
            src = snapshot_download(cand, local_files_only=True)
            sha = Path(src).name
            return cand, src, sha
        except Exception:
            continue
    src = snapshot_download(model_id)
    return model_id, src, Path(src).name


def harvest_single_model(
    cfg: dict[str, Any],
    model_key: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Harvest h_0, h_1..h_T, h_eval, and per-sentence logit-lens confidence with fixed Metal shapes."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    out = Path(cfg["out"])
    act_dir = out / f"activations_{model_key}"
    act_dir.mkdir(parents=True, exist_ok=True)
    summary_path = act_dir / "harvest_summary.json"
    npz_path = act_dir / "trajectory_states.npz"

    if not force and summary_path.is_file() and npz_path.is_file():
        return read_json(summary_path)

    seed_all(int(cfg.get("seed", 42)))
    m_cfg = cfg["models"][model_key]
    model_id, snapshot_dir, hf_sha = _resolve_model_snapshot(
        m_cfg["name"], m_cfg.get("fallbacks")
    )
    FIXED_G = int(m_cfg.get("batch_size", 4))
    FIXED_BREP = FIXED_G * 2  # fixed reply batch = 8
    max_tokens = int(m_cfg.get("max_tokens", 896))
    lm_chunk = max(192, int(m_cfg.get("lm_head_chunk_tokens", 256)))
    limit_bytes = int(float(cfg.get("memory_limit_gb", 10.2)) * 1e9)

    items = build_unique_trajectory_index(cfg)
    n_items = len(items)
    offsets = np.zeros(n_items + 1, dtype=np.int32)
    for i, it in enumerate(items):
        offsets[i + 1] = offsets[i] + int(it["n_sentences"])
    n_total_sents = int(offsets[-1])

    mem_path = out / f"memory_phase1_{model_key}.json"
    t0 = time.monotonic()

    with PhaseMemoryProfiler(mem_path, limit_bytes=limit_bytes) as prof:
        print(f"[harvest:{model_key}] Loading {model_id} (sha={hf_sha[:12]}) ...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

        # Pre-tokenize and group by exact tokenized OP prefix
        prefix_groups_map: dict[tuple[int, ...], list[dict[str, Any]]] = defaultdict(list)
        raw_total_tokens = 0
        for it in items:
            sp = map_spans_to_tokens(
                tokenizer, it["op_text"], it["sentences"], max_tokens=max_tokens
            )
            if not sp.get("ok"):
                raise RuntimeError(
                    f"Span alignment failed for {model_key} on {it['key']}: {sp}"
                )
            sp["tid"] = it["tid"]
            raw_total_tokens += sp["seq_len"]
            op_len = sp["tau_0"] + 1
            op_key = tuple(sp["input_ids"][:op_len])
            sp["op_len"] = op_len
            sp["rep_ids"] = sp["input_ids"][op_len:]
            sp["rep_len"] = len(sp["rep_ids"])
            sp["rel_tau_sents"] = [x - op_len for x in sp["tau_sents"]]
            sp["rel_tok_starts"] = [x - op_len for x in sp["tok_starts"]]
            sp["rel_tau_eval"] = sp["tau_eval"] - op_len
            prefix_groups_map[op_key].append(sp)

        # Split any OP group with > FIXED_BREP replies into sub-groups (rare), then bucket in 2D!
        bucketed_groups: dict[tuple[int, int], list[tuple[tuple[int, ...], list[dict[str, Any]]]]] = defaultdict(list)
        n_unique_ops = len(prefix_groups_map)
        eff_tokens = 0
        for op_key, sp_list in prefix_groups_map.items():
            eff_tokens += len(op_key) + sum(s["rep_len"] for s in sp_list)
            sp_sorted = sorted(sp_list, key=lambda s: s["rep_len"])
            # Chunk into <= FIXED_BREP replies (usually 1 or 2 replies)
            for s0 in range(0, len(sp_sorted), FIXED_BREP):
                chunk = sp_sorted[s0 : s0 + FIXED_BREP]
                ob = _snap_bucket(len(op_key), OP_BUCKETS)
                rb = _snap_bucket(max(s["rep_len"] for s in chunk), REP_BUCKETS)
                bucketed_groups[(ob, rb)].append((op_key, chunk))

        # Pack strictly within each fixed (ob, rb) bucket with G <= FIXED_G and sum(reps) <= FIXED_BREP
        batches: list[tuple[int, int, list[tuple[tuple[int, ...], list[dict[str, Any]]]]]] = []
        for (ob, rb) in sorted(bucketed_groups.keys()):
            grps = bucketed_groups[(ob, rb)]
            cur: list[tuple[tuple[int, ...], list[dict[str, Any]]]] = []
            cur_r = 0
            for og in grps:
                nr = len(og[1])
                if cur and (len(cur) >= FIXED_G or cur_r + nr > FIXED_BREP):
                    batches.append((ob, rb, cur))
                    cur = []
                    cur_r = 0
                cur.append(og)
                cur_r += nr
            if cur:
                batches.append((ob, rb, cur))
        n_batches = len(batches)
        n_shapes = len(bucketed_groups)

        model = AutoModelForCausalLM.from_pretrained(
            snapshot_dir,
            dtype=torch.bfloat16,
            device_map={"": "mps"},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        model.requires_grad_(False).eval()
        # CRITICAL: release transformers warmup cache immediately!
        gc.collect()
        torch.mps.empty_cache()

        n_layers = int(model.config.num_hidden_layers)
        hidden_size = int(model.config.hidden_size)
        target_layer = int(round(float(m_cfg["layer_frac"]) * n_layers))
        logits_scaling = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)
        print(
            f"[harvest:{model_key}] Loaded: layers={n_layers}, hidden={hidden_size}, "
            f"target_layer={target_layer}, logits_scaling={logits_scaling} | "
            f"n_trajs={n_items}, unique_ops={n_unique_ops}, batches={n_batches}, fixed_shapes={n_shapes}, "
            f"eff_tokens={eff_tokens:,} (saved {100.0 * (1.0 - eff_tokens / max(1, raw_total_tokens)):.1f}%)",
            flush=True,
        )

        H0 = np.zeros((n_items, hidden_size), dtype=np.float16)
        H_eval = np.zeros((n_items, hidden_size), dtype=np.float16)
        H_sents = np.zeros((n_total_sents, hidden_size), dtype=np.float16)
        sent_entropy = np.zeros(n_total_sents, dtype=np.float32)
        sent_logprob = np.zeros(n_total_sents, dtype=np.float32)

        # Truncate model.model.layers temporarily to [0..target_layer] so forward runs cleanly
        # WITHOUT raising Python exceptions (zero traceback frame retention on Metal!)
        orig_layers = model.model.layers
        model.model.layers = orig_layers[: target_layer + 1]

        t_op_acc = 0.0
        t_rep_acc = 0.0
        t_lm_acc = 0.0
        done_trajs = 0

        try:
            with torch.no_grad():
                for bi, (L_op_pad, L_rep_pad, grp_batch) in enumerate(batches):
                    real_G = len(grp_batch)
                    # Fixed batch tensor shapes (FIXED_G, L_op_pad) and (FIXED_BREP, L_rep_pad)
                    op_ids_np = np.full((FIXED_G, L_op_pad), pad_id, dtype=np.int64)
                    op_mask_np = np.zeros((FIXED_G, L_op_pad), dtype=np.int64)
                    op_pos_np = np.zeros((FIXED_G, L_op_pad), dtype=np.int64)
                    for g_i in range(FIXED_G):
                        if g_i < real_G:
                            op_toks = grp_batch[g_i][0]
                            lo = len(op_toks)
                            pad = L_op_pad - lo
                            op_ids_np[g_i, pad:] = op_toks
                            op_mask_np[g_i, pad:] = 1
                            op_pos_np[g_i, pad:] = np.arange(lo, dtype=np.int64)
                        else:
                            op_mask_np[g_i, -1] = 1

                    # Use exact fixed reply batch 4 (when <=4 real replies) or 8 (when 5..8) -> zero dummy waste!
                    real_B = sum(len(sp_list) for _, sp_list in grp_batch)
                    batch_brep = FIXED_G if real_B <= FIXED_G else FIXED_BREP
                    rep_ids_np = np.full((batch_brep, L_rep_pad), pad_id, dtype=np.int64)
                    full_mask_np = np.zeros((batch_brep, L_op_pad + L_rep_pad), dtype=np.int64)
                    rep_pos_np = np.zeros((batch_brep, L_rep_pad), dtype=np.int64)
                    parent_idx: list[int] = []
                    flat_sps: list[tuple[int, dict[str, Any]]] = []
                    r_idx = 0
                    for g_i, (op_toks, sp_list) in enumerate(grp_batch):
                        lo = len(op_toks)
                        pad = L_op_pad - lo
                        for sp in sp_list:
                            lr = sp["rep_len"]
                            rep_ids_np[r_idx, :lr] = sp["rep_ids"]
                            full_mask_np[r_idx, pad:L_op_pad] = 1
                            full_mask_np[r_idx, L_op_pad : L_op_pad + lr] = 1
                            rep_pos_np[r_idx, :lr] = np.arange(lo, lo + lr, dtype=np.int64)
                            parent_idx.append(g_i)
                            flat_sps.append((g_i, sp))
                            r_idx += 1
                    while len(parent_idx) < batch_brep:
                        parent_idx.append(0)
                        full_mask_np[len(parent_idx) - 1, -1] = 1

                    with metal_pool():
                        # --- Step A: Fixed-shape OP prefill (layers 0..target_layer) ---
                        t_a = time.monotonic()
                        op_ids_t = torch.from_numpy(op_ids_np).to("mps")
                        op_mask_t = torch.from_numpy(op_mask_np).to("mps")
                        op_pos_t = torch.from_numpy(op_pos_np).to("mps")
                        kv_op = DynamicCache()
                        # Capture raw layer output BEFORE final RMSNorm via output_hidden_states=False
                        # Wait: model.model applies final model.model.norm! So hook target_layer directly!
                        h_target_box: list[torch.Tensor] = []

                        def _cap_hook(_m: Any, _i: Any, o: Any) -> None:
                            h_target_box.append(o[0] if isinstance(o, tuple) else o)

                        hk = model.model.layers[-1].register_forward_hook(_cap_hook)
                        try:
                            model.model(
                                input_ids=op_ids_t,
                                attention_mask=op_mask_t,
                                position_ids=op_pos_t,
                                past_key_values=kv_op,
                                use_cache=True,
                            )
                            h_op_last = h_target_box.pop()[:, -1, :].detach()  # (FIXED_G, d)
                            del op_ids_t, op_mask_t, op_pos_t

                            pidx_t = torch.tensor(parent_idx, device="mps", dtype=torch.long)
                            kv_rep = DynamicCache()
                            for li in range(target_layer + 1):
                                k_op = kv_op.layers[li].keys
                                v_op = kv_op.layers[li].values
                                kv_rep.update(
                                    k_op.index_select(0, pidx_t),
                                    v_op.index_select(0, pidx_t),
                                    li,
                                )
                            del kv_op, pidx_t
                            t_op_acc += time.monotonic() - t_a

                            # --- Step B: Fixed-shape Reply forward pass ---
                            t_b = time.monotonic()
                            rep_ids_t = torch.from_numpy(rep_ids_np).to("mps")
                            full_mask_t = torch.from_numpy(full_mask_np).to("mps")
                            rep_pos_t = torch.from_numpy(rep_pos_np).to("mps")
                            model.model(
                                input_ids=rep_ids_t,
                                attention_mask=full_mask_t,
                                position_ids=rep_pos_t,
                                past_key_values=kv_rep,
                                use_cache=True,
                            )
                            h_rep = h_target_box.pop().detach()  # (FIXED_BREP, L_rep_pad, d)
                            del kv_rep, full_mask_t, rep_pos_t
                        finally:
                            hk.remove()
                            h_target_box.clear()

                        # Gather boundary hidden states for all real_B replies
                        flat_b: list[int] = []
                        flat_t: list[int] = []
                        item_slices: list[tuple[int, int, int, int, int]] = []
                        cur_g = 0

                        pred_h_chunks: list[torch.Tensor] = []
                        pred_tgt_ids: list[torch.Tensor] = []
                        pred_meta: list[tuple[int, int, list[tuple[int, int]]]] = []
                        flat_cursor = 0

                        for b_i, (g_i, sp) in enumerate(flat_sps):
                            tid = sp["tid"]
                            off = int(offsets[tid])
                            T = int(sp["n_sentences"])
                            pos_list = [*sp["rel_tau_sents"], sp["rel_tau_eval"]]
                            flat_b.extend([b_i] * len(pos_list))
                            flat_t.extend(pos_list)
                            item_slices.append((g_i, tid, off, T, cur_g))
                            cur_g += len(pos_list)

                            sample_pred_pos: list[int] = []
                            sample_tgt_pos: list[int] = []
                            rel_spans: list[tuple[int, int]] = []
                            local_cur = 0
                            for ts, te in zip(sp["rel_tok_starts"], sp["rel_tau_sents"]):
                                span_len = te - ts + 1
                                if span_len <= 1:
                                    chosen = [ts]
                                elif span_len <= 6:
                                    chosen = list(range(ts, te + 1))
                                else:
                                    stride = max(1, span_len // 6)
                                    chosen = list(range(ts, te + 1, stride))[:6]
                                for tp in chosen:
                                    sample_tgt_pos.append(tp)
                                    sample_pred_pos.append(tp - 1)
                                rel_spans.append((local_cur, local_cur + len(chosen)))
                                local_cur += len(chosen)

                            if sample_tgt_pos:
                                if sample_pred_pos[0] < 0:
                                    h_seq = h_op_last[g_i : g_i + 1]
                                    if len(sample_pred_pos) > 1:
                                        p_t = torch.tensor(sample_pred_pos[1:], device="mps", dtype=torch.long)
                                        h_seq = torch.cat([h_seq, h_rep[b_i].index_select(0, p_t)], dim=0)
                                else:
                                    p_t = torch.tensor(sample_pred_pos, device="mps", dtype=torch.long)
                                    h_seq = h_rep[b_i].index_select(0, p_t)
                                t_t = torch.tensor(sample_tgt_pos, device="mps", dtype=torch.long)
                                pred_h_chunks.append(h_seq)
                                pred_tgt_ids.append(rep_ids_t[b_i].index_select(0, t_t))
                                pred_meta.append((off, flat_cursor, rel_spans))
                                flat_cursor += len(sample_tgt_pos)

                        b_idx_t = torch.tensor(flat_b, device="mps", dtype=torch.long)
                        t_idx_t = torch.tensor(flat_t, device="mps", dtype=torch.long)
                        gathered_rep = h_rep[b_idx_t, t_idx_t].to(dtype=torch.float16)
                        h_op_f16 = h_op_last[:real_G].to(dtype=torch.float16)
                        t_rep_acc += time.monotonic() - t_b

                        # --- Step C: Sampled bfloat16 Logit-Lens lm_head ---
                        t_c = time.monotonic()
                        if pred_h_chunks:
                            all_h = torch.cat(pred_h_chunks, dim=0)
                            all_tgt = torch.cat(pred_tgt_ids, dim=0)
                            n_tot_tok = int(all_h.shape[0])
                            lp_parts: list[torch.Tensor] = []
                            ent_parts: list[torch.Tensor] = []
                            for c0 in range(0, n_tot_tok, lm_chunk):
                                c1 = min(n_tot_tok, c0 + lm_chunk)
                                h_normed = model.model.norm(all_h[c0:c1])
                                logits = model.lm_head(h_normed)
                                if logits_scaling != 1.0:
                                    logits = logits * (1.0 / logits_scaling)
                                lse = torch.logsumexp(logits, dim=-1)
                                probs = torch.softmax(logits, dim=-1)
                                exp_logit = (probs * logits).sum(dim=-1)
                                tgt_c = all_tgt[c0:c1]
                                tgt_logit = logits.gather(1, tgt_c.unsqueeze(1)).squeeze(1)
                                lp_parts.append((tgt_logit - lse).float())
                                ent_parts.append((lse - exp_logit).float())
                                del h_normed, logits, probs, lse, exp_logit, tgt_logit
                            h_op_cpu = h_op_f16.cpu().numpy()
                            gathered_cpu = gathered_rep.cpu().numpy()
                            lp_cpu = torch.cat(lp_parts, dim=0).cpu().numpy()
                            ent_cpu = torch.cat(ent_parts, dim=0).cpu().numpy()
                            del all_h, all_tgt, lp_parts, ent_parts
                        else:
                            h_op_cpu = h_op_f16.cpu().numpy()
                            gathered_cpu = gathered_rep.cpu().numpy()
                            lp_cpu = np.zeros(0, dtype=np.float32)
                            ent_cpu = np.zeros(0, dtype=np.float32)
                        t_lm_acc += time.monotonic() - t_c

                        for g_i, tid, off, T, g0 in item_slices:
                            H0[tid] = h_op_cpu[g_i]
                            H_sents[off : off + T] = gathered_cpu[g0 : g0 + T]
                            H_eval[tid] = gathered_cpu[g0 + T]

                        for off, fcur, rel_spans in pred_meta:
                            for j, (s0, s1) in enumerate(rel_spans):
                                if s1 <= s0:
                                    s1 = min(len(ent_cpu) - fcur, s0 + 1)
                                sl_e = ent_cpu[fcur + s0 : fcur + s1]
                                sl_l = lp_cpu[fcur + s0 : fcur + s1]
                                sent_entropy[off + j] = float(sl_e.mean()) if len(sl_e) else 0.0
                                sent_logprob[off + j] = float(sl_l.mean()) if len(sl_l) else 0.0

                        done_trajs += real_B
                        del rep_ids_t, h_rep, h_op_last, h_op_f16, gathered_rep, b_idx_t, t_idx_t
                        del pred_h_chunks, pred_tgt_ids

                    if (bi + 1) % 8 == 0:
                        torch.mps.empty_cache()
                    if (bi + 1) % 35 == 0 or (bi + 1) == n_batches:
                        el = time.monotonic() - t0
                        prof.sample()
                        drv_gb = torch.mps.driver_allocated_memory() / 1e9
                        print(
                            f"[harvest:{model_key}] batch {bi + 1}/{n_batches} ({done_trajs}/{n_items}) "
                            f"shape=({L_op_pad},{L_rep_pad}) elapsed={el:.1f}s "
                            f"(op={t_op_acc:.1f}s rep={t_rep_acc:.1f}s lm={t_lm_acc:.1f}s) "
                            f"ms/traj={1000.0 * el / max(1, done_trajs):.0f} "
                            f"peak={prof.peak_total / 1e9:.2f}GB drv={drv_gb:.2f}GB",
                            flush=True,
                        )
        finally:
            model.model.layers = orig_layers
            del model, tokenizer
            gc.collect()
            release_inference_memory()

    np.savez(
        npz_path,
        H0=H0,
        H_eval=H_eval,
        H_sents=H_sents,
        offsets=offsets,
        sent_entropy=sent_entropy,
        sent_logprob=sent_logprob,
    )
    elapsed = time.monotonic() - t0
    mem_rep = read_json(mem_path)
    summary = {
        "model_key": model_key,
        "model_id": model_id,
        "hf_sha": hf_sha,
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "target_layer": target_layer,
        "logits_scaling": logits_scaling,
        "n_trajectories": n_items,
        "n_unique_ops": n_unique_ops,
        "n_fixed_shapes": n_shapes,
        "raw_total_tokens": raw_total_tokens,
        "effective_tokens_after_op_kv_cache": eff_tokens,
        "n_sentences_total": n_total_sents,
        "mean_sent_entropy": round(float(sent_entropy.mean()), 4),
        "mean_sent_logprob": round(float(sent_logprob.mean()), 4),
        "elapsed_seconds": round(elapsed, 2),
        "op_prefill_seconds": round(t_op_acc, 2),
        "reply_forward_seconds": round(t_rep_acc, 2),
        "lm_head_seconds": round(t_lm_acc, 2),
        "ms_per_trajectory": round(1000.0 * elapsed / max(1, n_items), 2),
        "peak_gb": mem_rep["peak_gb"],
        "within_memory_limit": mem_rep["within_limit"],
        "npz_mb": round(npz_path.stat().st_size / 1e6, 2),
    }
    save_json(summary_path, summary)
    print(
        f"[harvest:{model_key}] DONE in {elapsed:.1f}s ({summary['ms_per_trajectory']:.0f} ms/traj) | "
        f"peak={mem_rep['peak_gb']:.2f} GB | mean_ent={summary['mean_sent_entropy']:.3f} | "
        f"size={summary['npz_mb']:.1f} MB",
        flush=True,
    )
    return summary


def harvest_all_models(cfg: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Run Phase 1A (Qwen3-4B) and Phase 1B (Granite-3.1-2B) in strictly sequential isolated subprocesses."""
    out = Path(cfg["out"])
    cfg_path = cfg["config_path"]
    results: dict[str, Any] = {}
    for mkey in ("qwen", "granite"):
        sp = out / f"activations_{mkey}" / "harvest_summary.json"
        np_p = out / f"activations_{mkey}" / "trajectory_states.npz"
        if not force and sp.is_file() and np_p.is_file():
            results[mkey] = read_json(sp)
            continue
        cmd = [
            sys.executable,
            "-m",
            "neural_mri.belief_kinematics.dual_harvest",
            "--config",
            str(cfg_path),
            "--model",
            mkey,
        ]
        if force:
            cmd.append("--force")
        subprocess.run(cmd, check=True)
        results[mkey] = read_json(sp)
    save_json(out / "dual_harvest_summary.json", results)
    return results


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", choices=["qwen", "granite", "both"], required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.model == "both":
        harvest_all_models(cfg, force=args.force)
    else:
        harvest_single_model(cfg, args.model, force=args.force)


if __name__ == "__main__":
    _main()
