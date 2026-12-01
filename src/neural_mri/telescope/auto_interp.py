"""Local Qwen3-4B pole hypothesis generator and blind held-out passage-to-pole red-team evaluator.

Strict train/val separation:
- Pole hypotheses (`title`, `summary`, `pole_labels[0..3]`, `predicted_steering_effect`) are
  generated strictly from deduplicated TRAINING snippets + inactive training baselines.
- Out-of-sample red-teaming tests ONLY held-out VALIDATION snippets (`split == 1`) with
  permuted A/B/C/D option order, zero vector values, and exact binomial p-values vs 0.25 chance.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from scipy.stats import binomtest

from neural_mri.models.loader import Backbone, format_chat
from neural_mri.models.metal_memory import metal_pool, release_inference_memory
from neural_mri.telescope import read_json, save_json
from neural_mri.telescope.harvest import render_snippet


def _build_hypothesis_prompt(
    block: dict[str, Any],
    pole_examples: list[list[dict[str, Any]]],
    inactive_snippets: list[str],
    n_per_pole: int = 5,
) -> str:
    lines = [
        "You are an interpretability researcher naming a 4D concept subspace discovered inside a language model.",
        f"Geometry detected: {block['shape']} (Stable Rank {block['stable_rank']:.2f}).",
        "Below are text excerpts where this 4D subspace activates strongly, grouped into 4 geometric poles (Pole 0..3).",
        "The highlighted token [[word]] is where the activation occurred.",
        "Also shown are 4 baseline excerpts where this subspace is INACTIVE.",
        "",
    ]
    for q in range(4):
        lines.append(f"=== POLE {q} ===")
        ex_list = pole_examples[q][:n_per_pole]
        if not ex_list:
            lines.append("  (few examples)")
        for ex in ex_list:
            role_tag = "assistant" if ex.get("role", 0) == 1 else "user"
            snip_txt = str(ex["snippet"]).strip()
            if len(snip_txt) > 150:
                snip_txt = snip_txt[:150].rstrip() + "..."
            lines.append(f"  - [{role_tag}] {snip_txt}")
        lines.append("")

    lines.append("=== INACTIVE BASELINE (subspace = 0) ===")
    for s in inactive_snippets:
        s_txt = str(s).strip()
        if len(s_txt) > 150:
            s_txt = s_txt[:150].rstrip() + "..."
        lines.append(f"  - {s_txt}")

    lines.extend(
        [
            "",
            "Task: Identify the concrete semantic theme, topic, emotional tone, safety/risk framing, epistemic certainty, or abstraction level that distinguishes Pole 0, Pole 1, Pole 2, and Pole 3 from each other.",
            "Give a SPECIFIC thematic title (2-5 words, e.g. 'Seasonal Weather Cycle', 'Safety Threshold Rationalization', 'Epistemic Uncertainty Dial' — NEVER use generic titles like '4D Subspace' or 'Activation').",
            "Make the 4 pole_labels crisp (5-14 words each), concrete, and mutually exclusive so a blind reader can classify an unseen excerpt into the exact pole.",
            "Respond with ONLY a valid JSON object with exact keys:",
            '{"title": "Specific 2-5 word thematic title", "summary": "1-2 sentences describing what varies across the 4 poles", "pole_labels": ["Pole 0 specific description", "Pole 1 specific description", "Pole 2 specific description", "Pole 3 specific description"], "predicted_steering_effect": "1 sentence on what changes in assistant output when steering Pole 0 -> Pole 2"}',
        ]
    )
    return "\n".join(lines)


def _parse_hypothesis_json(raw: str, block_id: int) -> dict[str, Any]:
    """Robustly extract structured JSON from model output."""
    text = raw.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{.*\}", text, flags=re.S)
    obj = None
    if m:
        candidate = m.group(0)
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            # Try cleaning trailing commas
            cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                obj = json.loads(cleaned)
            except json.JSONDecodeError:
                obj = None

    if not isinstance(obj, dict):
        obj = {}
        # Fallback regex recovery if JSON was truncated before final closing brace
        tm = re.search(r'"title"\s*:\s*"([^"]+)"', text)
        sm = re.search(r'"summary"\s*:\s*"([^"]+)"', text)
        pm = re.search(r'"pole_labels"\s*:\s*\[([^\]]+)', text, flags=re.S)
        em = re.search(r'"predicted_steering_effect"\s*:\s*"([^"]+)"', text)
        if tm:
            obj["title"] = tm.group(1)
        if sm:
            obj["summary"] = sm.group(1)
        if pm:
            found_lbls = re.findall(r'"([^"]+)"', pm.group(1))
            if len(found_lbls) >= 4:
                obj["pole_labels"] = found_lbls[:4]
        if em:
            obj["predicted_steering_effect"] = em.group(1)

    title = str(obj.get("title") or f"Manifold Block #{block_id}").strip()[:80]
    summary = str(
        obj.get("summary")
        or "Unsupervised 4D concept subspace spanning four geometric poles."
    ).strip()[:400]
    raw_labels = obj.get("pole_labels")
    if isinstance(raw_labels, list) and len(raw_labels) >= 4:
        pole_labels = [str(x).strip()[:160] or f"Pole {i}" for i, x in enumerate(raw_labels[:4])]
    else:
        pole_labels = [f"Pole {i} semantic cluster" for i in range(4)]
    pred_steer = str(
        obj.get("predicted_steering_effect")
        or "Shifts the model's framing smoothly across opposing poles of this concept space."
    ).strip()[:300]

    return {
        "title": title,
        "summary": summary,
        "pole_labels": pole_labels,
        "predicted_steering_effect": pred_steer,
        "raw_response": raw.strip()[:600],
    }


def _build_blind_eval_prompt(
    snippet: str, role: int, options: list[tuple[str, str]]
) -> str:
    role_str = "assistant reply" if role == 1 else "user prompt"
    opt_lines = "\n".join(f"{letter}: {label}" for letter, label in options)
    return (
        "Classify which category best matches the highlighted token [[...]] and its surrounding context.\n"
        f"Excerpt ({role_str}): {snippet}\n\n"
        f"Categories:\n{opt_lines}\n\n"
        "Respond with ONLY a single capital letter: A, B, C, or D."
    )


@torch.inference_mode()
def _batched_generate_text(
    bb: Backbone, prompts: list[str], max_new_tokens: int = 260, batch_size: int = 8
) -> list[str]:
    tokenizer = bb.tokenizer
    model = bb.model
    # Sort by length so paired batches avoid padding short prompts up to the longest prompt
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs: list[str] = [""] * len(prompts)
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        chunk = [prompts[i] for i in idxs]
        rendered = [format_chat(tokenizer, p) for p in chunk]
        enc = tokenizer(rendered, padding=True, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to("mps")
        attn = enc["attention_mask"].to("mps")
        L_in = input_ids.shape[1]
        with metal_pool():
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        for bi, orig_i in enumerate(idxs):
            txt = tokenizer.decode(gen[bi, L_in:], skip_special_tokens=True).strip()
            outputs[orig_i] = txt
        del input_ids, attn, gen
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return outputs


@torch.inference_mode()
def _batched_abcd_classify(
    bb: Backbone, prompts: list[str], batch_size: int = 16
) -> list[dict[str, Any]]:
    """Single-step batched next-token logit scoring over {A, B, C, D}."""
    tokenizer = bb.tokenizer
    model = bb.model
    letters = ["A", "B", "C", "D"]
    letter_ids: list[list[int]] = []
    for ch in letters:
        cands = []
        for variant in (ch, " " + ch):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in cands:
                cands.append(ids[0])
        if not cands:
            cands = [tokenizer.encode(ch, add_special_tokens=False)[-1]]
        letter_ids.append(cands)

    results: list[dict[str, Any]] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        rendered = [format_chat(tokenizer, p) for p in chunk]
        enc = tokenizer(rendered, padding=True, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to("mps")
        attn = enc["attention_mask"].to("mps")
        with metal_pool():
            out = model(
                input_ids=input_ids,
                attention_mask=attn,
                use_cache=False,
                logits_to_keep=1,
            )
            last_logits = out.logits[:, -1, :].float().cpu()  # (B, V)
        for bi in range(len(chunk)):
            row = last_logits[bi]
            scores = np.array(
                [max(float(row[tid].item()) for tid in cands) for cands in letter_ids],
                dtype=np.float64,
            )
            scores -= scores.max()
            probs = np.exp(scores)
            probs /= probs.sum()
            pred_i = int(np.argmax(probs))
            results.append(
                {
                    "pred_letter": letters[pred_i],
                    "pred_idx": pred_i,
                    "probs": [round(float(p), 4) for p in probs],
                }
            )
        del input_ids, attn, out, last_logits
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return results


def _sample_inactive_snippets(
    active_pids: set[int],
    sequences: dict[str, dict[str, Any]],
    vocab_cache: dict[str, str],
    rng: random.Random,
    n_needed: int = 4,
    window: int = 10,
) -> list[str]:
    train_inactive = [
        int(pid)
        for pid, rec in sequences.items()
        if rec["split"] == "train" and int(pid) not in active_pids
    ]
    if not train_inactive:
        train_inactive = [int(pid) for pid, rec in sequences.items() if rec["split"] == "train"]
    rng.shuffle(train_inactive)
    snips: list[str] = []
    for pid in train_inactive[:n_needed]:
        rec = sequences[str(pid)]
        tids = rec["token_ids"]
        if len(tids) < 6:
            continue
        pos = rng.randint(min(4, len(tids) - 1), len(tids) - 2)
        snip, _ = render_snippet(tids, pos, vocab_cache, window=window)
        snips.append(snip)
    return snips


def _posthoc_stream_profile(
    cloud_points: list[dict[str, Any]], audit_by_pid: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    """Post-hoc audit ONLY (after blind verification): stream composition of block activations."""
    stream_counts: dict[str, int] = {}
    manifold_counts: dict[str, int] = {}
    pole_manifolds: list[dict[str, int]] = [{} for _ in range(4)]
    for pt in cloud_points:
        rec = audit_by_pid.get(int(pt["prompt_id"]))
        if not rec:
            continue
        s = rec["stream"]
        m = rec["manifold"]
        stream_counts[s] = stream_counts.get(s, 0) + 1
        manifold_counts[m] = manifold_counts.get(m, 0) + 1
        q = int(pt["pole"])
        lbl = f"{m}:{rec['concept_label']}"
        pole_manifolds[q][lbl] = pole_manifolds[q].get(lbl, 0) + 1
    top_m = sorted(manifold_counts.items(), key=lambda x: x[1], reverse=True)
    return {
        "stream_counts": stream_counts,
        "manifold_counts": dict(top_m),
        "dominant_manifold": top_m[0][0] if top_m else "mixed",
        "dominant_stream": max(stream_counts.items(), key=lambda x: x[1])[0] if stream_counts else "mixed",
        "pole_top_concepts": [
            sorted(pm.items(), key=lambda x: x[1], reverse=True)[:3] for pm in pole_manifolds
        ],
    }


def run_auto_interp(
    cfg: dict[str, Any], bb: Backbone | None = None, force: bool = False
) -> dict[str, Any]:
    """Generate pole hypotheses from train snippets and blind-verify on held-out val snippets."""
    out = Path(cfg["out"])
    interp_path = out / "auto_interp.json"
    if interp_path.exists() and not force:
        return read_json(interp_path)

    t0 = time.monotonic()
    mined = read_json(out / "mined_blocks.json")
    clouds = read_json(out / "block_clouds.json")
    act_dir = out / "activations"
    sequences = read_json(act_dir / "sequences.json")
    vocab_cache = read_json(act_dir / "vocab_cache.json")
    audit_recs = read_json(out / "corpus_audit.json")["records"]
    audit_by_pid = {int(r["prompt_id"]): r for r in audit_recs}

    acfg = cfg["auto_interp"]
    n_train_pole = int(acfg.get("train_examples_per_pole", 5))
    n_inactive = int(acfg.get("inactive_examples", 4))
    n_val_pole = int(acfg.get("val_examples_per_pole", 4))
    gen_bs = int(acfg.get("batch_size", 8))
    max_new = int(acfg.get("max_new_tokens", 260))
    window = int(cfg["harvest"].get("snippet_window", 10))
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)

    top_blocks = mined["top_blocks"]

    owns_bb = bb is None
    if owns_bb:
        bb = Backbone(cfg)

    try:
        # Step 1: Build and run pole hypothesis generation strictly on TRAINING examples
        hyp_prompts: list[str] = []
        for blk in top_blocks:
            g = str(blk["block_id"])
            c = clouds[g]
            active_pids = {int(pt["prompt_id"]) for pt in c["points"]}
            inact = _sample_inactive_snippets(
                active_pids, sequences, vocab_cache, rng, n_needed=n_inactive, window=window
            )
            hyp_prompts.append(
                _build_hypothesis_prompt(
                    blk, c["pole_train_examples"], inact, n_per_pole=n_train_pole
                )
            )

        print(f"[auto_interp] Generating pole hypotheses for {len(top_blocks)} blocks...", flush=True)
        raw_hyps = _batched_generate_text(
            bb, hyp_prompts, max_new_tokens=max_new, batch_size=gen_bs
        )
        hypotheses: list[dict[str, Any]] = [
            _parse_hypothesis_json(raw, int(blk["block_id"]))
            for raw, blk in zip(raw_hyps, top_blocks)
        ]

        # Step 2: Build ALL blind held-out validation queries (up to 16 per block, permuted A/B/C/D)
        letters = ["A", "B", "C", "D"]
        all_eval_prompts: list[str] = []
        eval_meta: list[dict[str, Any]] = []

        for b_idx, blk in enumerate(top_blocks):
            g = str(blk["block_id"])
            val_pts = clouds[g]["val_points"]
            labels = hypotheses[b_idx]["pole_labels"]

            # Sample up to n_val_pole per pole from strictly held-out val prompts (dedup prompt_id first)
            chosen_val: list[dict[str, Any]] = []
            for q in range(4):
                q_pts = [pt for pt in val_pts if int(pt["pole"]) == q]
                q_pts.sort(key=lambda pt: pt["radius"], reverse=True)
                picked_q: list[dict[str, Any]] = []
                used_p: set[int] = set()
                # First pass: distinct held-out prompts
                for pt in q_pts:
                    if pt["prompt_id"] in used_p:
                        continue
                    used_p.add(pt["prompt_id"])
                    picked_q.append(pt)
                    if len(picked_q) >= n_val_pole:
                        break
                # Second pass only if fewer than n_val_pole distinct prompts fired in this pole
                if len(picked_q) < n_val_pole:
                    for pt in q_pts:
                        if pt not in picked_q:
                            picked_q.append(pt)
                            if len(picked_q) >= n_val_pole:
                                break
                chosen_val.extend(picked_q)

            for pt in chosen_val:
                perm = [0, 1, 2, 3]
                rng.shuffle(perm)
                options = [(letters[pos], labels[orig_q]) for pos, orig_q in enumerate(perm)]
                q_prompt = _build_blind_eval_prompt(pt["snippet"], int(pt["role"]), options)
                all_eval_prompts.append(q_prompt)
                eval_meta.append(
                    {
                        "b_idx": b_idx,
                        "block_id": int(blk["block_id"]),
                        "true_pole": int(pt["pole"]),
                        "perm": perm,  # perm[letter_idx] == original pole id
                        "prompt_id": int(pt["prompt_id"]),
                        "snippet": pt["snippet"],
                    }
                )

        print(
            f"[auto_interp] Running blind held-out A/B/C/D verification on {len(all_eval_prompts)} unseen passages...",
            flush=True,
        )
        preds = _batched_abcd_classify(bb, all_eval_prompts, batch_size=8)

    finally:
        if owns_bb:
            del bb
            release_inference_memory()

    # Aggregate per-block blind accuracy & binomial p-values
    per_block_trials: list[list[dict[str, Any]]] = [[] for _ in top_blocks]
    for meta_rec, pred_rec in zip(eval_meta, preds):
        pred_pole = int(meta_rec["perm"][pred_rec["pred_idx"]])
        correct = pred_pole == int(meta_rec["true_pole"])
        per_block_trials[meta_rec["b_idx"]].append(
            {
                "prompt_id": meta_rec["prompt_id"],
                "true_pole": meta_rec["true_pole"],
                "pred_pole": pred_pole,
                "correct": bool(correct),
                "snippet": meta_rec["snippet"],
            }
        )

    total_correct = 0
    total_trials = 0
    n_verified = 0
    block_reports: list[dict[str, Any]] = []

    for b_idx, blk in enumerate(top_blocks):
        g = int(blk["block_id"])
        trials = per_block_trials[b_idx]
        n_tr = len(trials)
        n_ok = sum(1 for t in trials if t["correct"])
        acc = (n_ok / n_tr) if n_tr > 0 else 0.0
        pval = float(binomtest(n_ok, n_tr, 0.25, alternative="greater").pvalue) if n_tr > 0 else 1.0
        verified = bool(n_tr >= 4 and acc >= 0.50)
        if verified:
            n_verified += 1
        total_correct += n_ok
        total_trials += n_tr

        hyp = hypotheses[b_idx]
        posthoc = _posthoc_stream_profile(clouds[str(g)]["points"], audit_by_pid)
        rep = {
            "rank": blk["rank"],
            "block_id": g,
            "shape": blk["shape"],
            "stable_rank": blk["stable_rank"],
            "lexical_entropy": blk["lexical_entropy"],
            "n_prompts": blk["n_prompts"],
            "title": hyp["title"],
            "summary": hyp["summary"],
            "pole_labels": hyp["pole_labels"],
            "predicted_steering_effect": hyp["predicted_steering_effect"],
            "heldout_n": n_tr,
            "heldout_correct": n_ok,
            "heldout_accuracy": round(acc, 4),
            "binomial_p": pval,
            "verified": verified,
            "speaker_listener": blk.get("speaker_listener", {}),
            "default_steering_pair": blk.get("default_steering_pair", {}),
            "posthoc_audit": posthoc,
            "sample_pole_quotes": [
                clouds[str(g)]["pole_train_examples"][q][0]["snippet"]
                if clouds[str(g)]["pole_train_examples"][q]
                else ""
                for q in range(4)
            ],
            "sample_val_trials": trials[:8],
        }
        block_reports.append(rep)
        status = "VERIFIED" if verified else "unverified"
        print(
            f"  [block #{g:3d}] {blk['shape']:19s} | SR={blk['stable_rank']:.2f} "
            f"| acc={n_ok:2d}/{n_tr:2d} ({acc*100:5.1f}%, p={pval:.2e}) [{status}] :: {hyp['title']}",
            flush=True,
        )

    agg_acc = (total_correct / total_trials) if total_trials > 0 else 0.0
    agg_p = (
        float(binomtest(total_correct, total_trials, 0.25, alternative="greater").pvalue)
        if total_trials > 0
        else 1.0
    )

    payload = {
        "n_blocks_evaluated": len(block_reports),
        "n_verified": n_verified,
        "chance_baseline": 0.25,
        "aggregate_correct": total_correct,
        "aggregate_trials": total_trials,
        "aggregate_accuracy": round(agg_acc, 4),
        "aggregate_binomial_p": agg_p,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "blocks": block_reports,
    }
    save_json(interp_path, payload)
    return payload
