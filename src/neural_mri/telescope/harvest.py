"""Fast batched left-padded rollout & Layer 20 content-token activation harvester.

Enforces strict Phase 1 memory hygiene:
- Streams Layer l_target float16 content activations directly to disk per batch.
- Masks out chat-template wrappers (<|im_start|>, system, user, assistant, <|im_end|>, pad).
- Explicitly releases the frozen Qwen model and Metal caches before returning.
"""

from __future__ import annotations

import gc
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from neural_mri.models.loader import Backbone, format_chat, seed_all
from neural_mri.models.metal_memory import metal_pool, release_inference_memory
from neural_mri.telescope import (
    PhaseMemoryProfiler,
    read_json,
    save_json,
)
from neural_mri.telescope.corpus import generate_and_save_corpus


def _user_content_positions(tokenizer, rendered: str, n_tokens: int) -> list[int]:
    """Return unpadded token indices strictly inside <|im_start|>user\\n...<|im_end|>."""
    spans = [
        m.span(1)
        for m in re.finditer(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", rendered, re.S)
    ]
    if not spans:
        return list(range(n_tokens))
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    keep = [
        i
        for i, (a, b) in enumerate(offsets)
        if b > a and any(a < y and b > x for x, y in spans)
    ]
    return keep


def _eos_token_ids(model, tokenizer) -> set[int]:
    ids: set[int] = set()
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gen_eos, list):
        ids.update(int(x) for x in gen_eos if x is not None)
    elif gen_eos is not None:
        ids.add(int(gen_eos))
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    if tokenizer.pad_token_id is not None:
        ids.add(int(tokenizer.pad_token_id))
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0:
            ids.add(tid)
    return ids


def _special_skip_ids(tokenizer) -> set[int]:
    skip: set[int] = set(int(i) for i in getattr(tokenizer, "all_special_ids", []))
    for tok in ("<think>", "</think>", "<|im_start|>", "<|im_end|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0:
            skip.add(tid)
    return skip


def render_snippet(
    token_ids: list[int],
    seq_pos: int,
    vocab_cache: dict[str, str],
    window: int = 10,
) -> tuple[str, str]:
    """Render ±window clean text context around seq_pos highlighting the trigger as [[token]]."""
    lo = max(0, seq_pos - window)
    hi = min(len(token_ids), seq_pos + window + 1)

    def _clean(t: int) -> str:
        s = vocab_cache.get(str(t), "")
        if s.startswith("<|") or s in ("<think>", "</think>"):
            return " "
        return s

    pre = "".join(_clean(t) for t in token_ids[lo:seq_pos])
    trig = vocab_cache.get(str(token_ids[seq_pos]), "")
    post = "".join(_clean(t) for t in token_ids[seq_pos + 1 : hi])
    snippet = f"{pre}[[{trig}]]{post}".replace("\n", " ").strip()
    snippet = re.sub(r"\s{2,}", " ", snippet)
    return snippet, trig


def run_harvest(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Phase 1: Load frozen Qwen, harvest Layer l_target content activations, unload model."""
    out = Path(cfg["out"])
    act_dir = out / "activations"
    act_dir.mkdir(parents=True, exist_ok=True)
    summary_path = act_dir / "harvest_summary.json"
    if summary_path.exists() and (act_dir / "activations.npy").exists() and not force:
        return read_json(summary_path)

    # Ensure deterministic corpus exists (strictly reading public prompts only!)
    public_path = out / "corpus_prompts.json"
    if not public_path.exists() or force:
        generate_and_save_corpus(cfg)
    prompts_public = read_json(public_path)

    hcfg = cfg["harvest"]
    batch_size = int(hcfg.get("batch_size", 16))
    max_new_tokens = int(hcfg.get("max_new_tokens", 36))
    temperature = float(hcfg.get("temperature", 0.65))
    top_p = float(hcfg.get("top_p", 0.90))
    window = int(hcfg.get("snippet_window", 10))
    mem_limit = int(cfg.get("memory_limit_bytes", 11_500_000_000))

    seed_all(int(cfg.get("seed", 42)))

    t0 = time.monotonic()
    raw_bin_path = act_dir / "activations_raw.f16"
    if raw_bin_path.exists():
        raw_bin_path.unlink()

    meta_prompt_id: list[int] = []
    meta_seq_pos: list[int] = []
    meta_token_id: list[int] = []
    meta_token_role: list[int] = []
    meta_split: list[int] = []
    sequences: dict[str, dict[str, Any]] = {}
    unique_token_ids: set[int] = set()

    with (
        PhaseMemoryProfiler(out / "profile_phase1_harvest.json", limit_bytes=mem_limit) as prof,
        threadpool_limits(2),
    ):
        bb = Backbone(cfg)
        n_layers = bb.n
        d_model = bb.width
        l_target = int(cfg.get("target_layer", int(0.56 * n_layers)))
        tokenizer = bb.tokenizer
        model = bb.model
        eos_ids = _eos_token_ids(model, tokenizer)
        skip_ids = _special_skip_ids(tokenizer)
        model_source = bb.source

        # Pre-render prompts with enable_thinking=False and compute exact user content masks
        rendered_list: list[str] = []
        prompt_id_seqs: list[list[int]] = []
        user_pos_lists: list[list[int]] = []
        for item in prompts_public:
            rendered = format_chat(tokenizer, item["prompt"])
            ids = tokenizer.encode(rendered, add_special_tokens=False)
            u_pos = _user_content_positions(tokenizer, rendered, len(ids))
            rendered_list.append(rendered)
            prompt_id_seqs.append(ids)
            user_pos_lists.append(u_pos)

        n_prompts = len(prompts_public)
        total_tokens = 0
        user_tokens = 0
        asst_tokens = 0

        with raw_bin_path.open("wb") as raw_fp:
            for start in range(0, n_prompts, batch_size):
                end = min(start + batch_size, n_prompts)
                batch_items = prompts_public[start:end]
                batch_ids = prompt_id_seqs[start:end]
                batch_upos = user_pos_lists[start:end]

                # Left-pad batch
                padded = tokenizer.pad(
                    {"input_ids": batch_ids},
                    padding=True,
                    return_tensors="pt",
                )
                input_ids = padded["input_ids"].to("mps")
                attention_mask = padded["attention_mask"].to("mps")
                L_in = int(input_ids.shape[1])

                step_captures: list[torch.Tensor] = []

                def _hook(_module, _args, output):
                    h = output[0] if isinstance(output, tuple) else output
                    step_captures.append(h.detach().to(torch.float16).cpu())

                handle = bb.layers[l_target].register_forward_hook(_hook)
                try:
                    with torch.inference_mode(), metal_pool():
                        gen_out = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            temperature=temperature,
                            top_p=top_p,
                            use_cache=True,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=list(eos_ids),
                        )
                finally:
                    handle.remove()

                gen_cpu = gen_out.detach().cpu().numpy()
                h_prefill = step_captures[0].numpy()  # (B, L_in, d_model)
                decode_steps = [t[:, 0, :].numpy() for t in step_captures[1:]]  # list of (B, d_model)

                batch_act_chunks: list[np.ndarray] = []

                for bi, item in enumerate(batch_items):
                    pid = int(item["prompt_id"])
                    split_int = 1 if item["split"] == "val" else 0
                    p_ids = batch_ids[bi]
                    pad_len = L_in - len(p_ids)
                    raw_gen = gen_cpu[bi, L_in:].tolist()

                    # Truncate generated tokens at first EOS / <|im_end|>
                    clean_gen: list[int] = []
                    for tid in raw_gen:
                        if int(tid) in eos_ids:
                            break
                        clean_gen.append(int(tid))

                    full_ids = list(p_ids) + clean_gen
                    for tid in full_ids:
                        unique_token_ids.add(int(tid))

                    sequences[str(pid)] = {
                        "prompt_id": pid,
                        "split": item["split"],
                        "prompt_len": len(p_ids),
                        "gen_len": len(clean_gen),
                        "token_ids": full_ids,
                        "reply_text": tokenizer.decode(clean_gen, skip_special_tokens=True).strip(),
                    }

                    # 1. Extract user content tokens (role = 0)
                    u_positions = [
                        p for p in batch_upos[bi] if p_ids[p] not in skip_ids
                    ]
                    if u_positions:
                        shifted = [pad_len + p for p in u_positions]
                        batch_act_chunks.append(h_prefill[bi, shifted, :])
                        for p in u_positions:
                            meta_prompt_id.append(pid)
                            meta_seq_pos.append(int(p))
                            meta_token_id.append(int(p_ids[p]))
                            meta_token_role.append(0)
                            meta_split.append(split_int)
                        user_tokens += len(u_positions)

                    # 2. Extract generated assistant content tokens (role = 1)
                    # Decode step s (0-indexed in decode_steps) processed clean_gen[s]
                    n_asst_avail = min(len(clean_gen), len(decode_steps))
                    a_indices = [
                        s for s in range(n_asst_avail) if clean_gen[s] not in skip_ids
                    ]
                    if a_indices:
                        a_vecs = np.stack([decode_steps[s][bi] for s in a_indices], axis=0)
                        batch_act_chunks.append(a_vecs)
                        for s in a_indices:
                            meta_prompt_id.append(pid)
                            meta_seq_pos.append(len(p_ids) + int(s))
                            meta_token_id.append(int(clean_gen[s]))
                            meta_token_role.append(1)
                            meta_split.append(split_int)
                        asst_tokens += len(a_indices)

                if batch_act_chunks:
                    chunk = np.ascontiguousarray(
                        np.concatenate(batch_act_chunks, axis=0), dtype=np.float16
                    )
                    chunk.tofile(raw_fp)
                    total_tokens += int(chunk.shape[0])

                del step_captures, h_prefill, decode_steps, gen_out, input_ids, attention_mask
                if (start // batch_size) % 10 == 0 or end == n_prompts:
                    release_inference_memory()
                    elapsed = time.monotonic() - t0
                    print(
                        f"[harvest] {end}/{n_prompts} prompts | {total_tokens:,} tokens "
                        f"(user={user_tokens:,}, asst={asst_tokens:,}) | {elapsed:.1f}s",
                        flush=True,
                    )

        # Build fast vocab cache before unloading tokenizer
        vocab_cache = {
            str(tid): tokenizer.decode([tid], skip_special_tokens=False)
            for tid in sorted(unique_token_ids)
        }

        # Strict Phase 1 teardown: release frozen Qwen3 weights completely!
        del model, tokenizer, bb
        gc.collect()
        release_inference_memory()

    # Convert raw float16 binary into standard .npy cleanly via memmap (zero float32 RAM spike)
    npy_path = act_dir / "activations.npy"
    mmap_in = np.memmap(raw_bin_path, dtype=np.float16, mode="r", shape=(total_tokens, d_model))
    out_arr = np.lib.format.open_memmap(
        npy_path, mode="w+", dtype=np.float16, shape=(total_tokens, d_model)
    )
    chunk_rows = 16384
    for i in range(0, total_tokens, chunk_rows):
        out_arr[i : i + chunk_rows] = mmap_in[i : i + chunk_rows]
    out_arr.flush()
    del out_arr, mmap_in
    raw_bin_path.unlink(missing_ok=True)

    np.savez_compressed(
        act_dir / "metadata.npz",
        prompt_id=np.asarray(meta_prompt_id, dtype=np.int32),
        seq_pos=np.asarray(meta_seq_pos, dtype=np.int32),
        token_id=np.asarray(meta_token_id, dtype=np.int32),
        token_role=np.asarray(meta_token_role, dtype=np.int8),
        split=np.asarray(meta_split, dtype=np.int8),
    )
    save_json(act_dir / "sequences.json", sequences)
    save_json(act_dir / "vocab_cache.json", vocab_cache)

    disk_mb = round(npy_path.stat().st_size / (1024 * 1024), 2)
    summary = {
        "model": cfg["model"],
        "model_source": model_source,
        "n_layers": int(n_layers),
        "target_layer": int(l_target),
        "d_model": int(d_model),
        "n_prompts": int(n_prompts),
        "total_tokens": int(total_tokens),
        "train_tokens": int(sum(1 for s in meta_split if s == 0)),
        "val_tokens": int(sum(1 for s in meta_split if s == 1)),
        "user_tokens": int(user_tokens),
        "assistant_tokens": int(asst_tokens),
        "activations_disk_mb": disk_mb,
        "snippet_window": window,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "memory_profile": prof.report("complete"),
    }
    save_json(summary_path, summary)
    return summary
