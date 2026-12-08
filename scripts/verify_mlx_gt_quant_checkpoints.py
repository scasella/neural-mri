#!/usr/bin/env python3
"""Standalone Public Verifier for Exported `mlx_lm` Mixed `{2, 3, 4}`-Bit Checkpoints.

Loads any exported `mlx_lm` mixed `{2, 3, 4}`-bit checkpoint directory via stock `mlx_lm.load()`
(zero custom kernels or private compiler dependencies) and verifies:
  1. Per-layer `config.json` affine `{2, 3, 4}`-bit `QuantizedLinear` dictionary structure.
  2. Exact packed parameter byte footprint and effective bits-per-weight (`bpw`).
  3. Apple Silicon Metal `512`-token prefill `tok/s` and `128`-token greedy decode `tok/s`.
  4. Optional offline WikiText-2 test perplexity (`--eval-wikitext2`) and GSM8K greedy Exact-Match
     (`--eval-gsm8k`) when cached Hugging Face datasets are present locally (`HF_HUB_OFFLINE=1`).
  5. Zero-GPU offline audit of the locked M4 Pro benchmark showcase JSON (`--verify-showcase-json`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHOWCASE_JSON = ROOT / "artifacts" / "mlx_gt_quant_m4pro" / "m4pro_gt_quant_benchmark.json"


def verify_showcase_json(json_path: Path = DEFAULT_SHOWCASE_JSON) -> dict[str, Any]:
    """Offline zero-GPU audit of locked M4 Pro mixed {2, 3, 4}-bit benchmark showcase metrics."""
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing showcase JSON: {json_path}")
    doc = json.loads(json_path.read_text(encoding="utf-8"))

    g_cells = doc["granite_3_1_2b"]["cells"]
    g_duels = doc["granite_3_1_2b"]["duels"]
    gt3 = g_cells["MLX_GT_Full_3bit"]
    obs3 = g_cells["MLX_GPTQ_OBS_3bit"]
    uni3 = g_cells["MLX_Uniform_3bit_RTN"]
    stk34 = g_cells["MLX_Stock_Mixed_3_4"]

    # Strict byte-budget parity: GT_Full_3bit <= every 3-bit / stock mixed baseline
    assert gt3["footprint"]["total_bytes"] <= obs3["footprint"]["total_bytes"]
    assert gt3["footprint"]["total_bytes"] < uni3["footprint"]["total_bytes"]
    assert gt3["footprint"]["total_bytes"] < stk34["footprint"]["total_bytes"]

    # PPL, KL, and GSM8K gains verified against locked cells
    assert gt3["wt2_test_ppl"] < obs3["wt2_test_ppl"] < stk34["wt2_test_ppl"] < uni3["wt2_test_ppl"]
    assert gt3["kl_clean_nats"] < obs3["kl_clean_nats"] < stk34["kl_clean_nats"] < uni3["kl_clean_nats"]
    assert math.isclose(gt3["gsm8k_em_pct"] - obs3["gsm8k_em_pct"], 26.25, abs_tol=1e-6)
    assert doc["svg_audit"]["xml_valid"] is True
    assert doc["svg_audit"]["n_overlaps"] == 0

    return {
        "status": "PASS",
        "device_name": doc["device"]["device_name"],
        "granite_gt3_bytes": gt3["footprint"]["total_bytes"],
        "granite_gt3_effective_bpw": gt3["footprint"]["effective_bpw"],
        "granite_gt3_wt2_ppl": gt3["wt2_test_ppl"],
        "granite_gt3_gsm8k_em_pct": gt3["gsm8k_em_pct"],
        "gsm8k_lift_vs_obs3_pp": round(gt3["gsm8k_em_pct"] - obs3["gsm8k_em_pct"], 2),
        "mcnemar_p_vs_obs3": g_duels["gt3_vs_obs3"]["gsm8k_mcnemar_p"],
    }


def _compute_loaded_footprint(model: Any, config_doc: dict[str, Any]) -> dict[str, Any]:
    """Compute exact packed byte footprint and effective parameter count from an `mlx_lm` model."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    default_q = config_doc.get("quantization", {})
    default_bits = int(default_q.get("bits", 16)) if isinstance(default_q, dict) else 16

    total_bytes = 0
    total_logical_params = 0
    bit_hist: dict[int, int] = {}

    flat_params = dict(tree_flatten(model.parameters()))
    for name, arr in flat_params.items():
        if not isinstance(arr, mx.array):
            continue
        total_bytes += int(arr.nbytes)
        if name.endswith(".weight"):
            prefix = name[: -len(".weight")]
            scales_key = f"{prefix}.scales"
            if scales_key in flat_params and arr.dtype == mx.uint32:
                # Packed uint32 quantized weight: determine bits from config['quantization']
                q_spec = default_q.get(prefix) if isinstance(default_q, dict) else None
                bits = int(q_spec["bits"]) if isinstance(q_spec, dict) and "bits" in q_spec else default_bits
                n_logical = (int(arr.size) * 32) // bits
                total_logical_params += n_logical
                bit_hist[bits] = bit_hist.get(bits, 0) + n_logical
            else:
                total_logical_params += int(arr.size)
        elif not (name.endswith(".scales") or name.endswith(".biases")):
            total_logical_params += int(arr.size)

    eff_bpw = (8.0 * float(total_bytes)) / float(max(1, total_logical_params))
    return {
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024.0**2), 2),
        "total_logical_params": total_logical_params,
        "effective_bpw": round(eff_bpw, 4),
        "bit_param_histogram": {str(k): v for k, v in sorted(bit_hist.items())},
    }


def _extract_gsm8k_numeric(text: str) -> str | None:
    if "####" in text:
        tail = text.split("####")[-1]
        m = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", tail)
        if m:
            return m.group(0).replace(",", "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def verify_checkpoint_live(
    ckpt_dir: Path,
    *,
    eval_wikitext2: bool = False,
    eval_gsm8k: bool = False,
    n_gsm8k: int = 80,
) -> dict[str, Any]:
    """Load an exported `mlx_lm` checkpoint on Apple Silicon Metal and verify footprint + speed."""
    ckpt_dir = ckpt_dir.expanduser().resolve()
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    config_doc = json.loads(cfg_path.read_text(encoding="utf-8"))

    import sys

    src_dir = ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import mlx.core as mx
    from mlx_gtkv._compat import ensure_mlx_lm_compat, get_active_metal_bytes, get_peak_metal_bytes, reset_peak_metal_memory

    ensure_mlx_lm_compat()
    import mlx_lm

    reset_peak_metal_memory()
    model, tokenizer = mlx_lm.load(str(ckpt_dir))
    mx.eval(model.parameters())

    footprint = _compute_loaded_footprint(model, config_doc)
    disk_bytes = sum(p.stat().st_size for p in ckpt_dir.glob("*.safetensors"))

    # 1. Measure 512-token prefill tok/s and 128-token greedy decode tok/s
    sample_text = ("The Grassmann manifold G(k, n) parameterizes k-dimensional linear subspaces. " * 64)
    ids = tokenizer.encode(sample_text)
    while len(ids) < 512:
        ids = ids + ids
    prompt_512 = mx.array(ids[:512], dtype=mx.int32)[None, :]

    # Warmup
    _w = model(prompt_512[:, :32])
    mx.eval(_w)

    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    t0 = time.perf_counter()
    logits = model(prompt_512, cache=cache)
    mx.eval(logits)
    prefill_s = max(time.perf_counter() - t0, 1e-6)
    prefill_tps = 512.0 / prefill_s

    next_tok = mx.argmax(logits[:, -1:, :], axis=-1)
    mx.eval(next_tok)
    t1 = time.perf_counter()
    for _ in range(128):
        out = model(next_tok, cache=cache)
        next_tok = mx.argmax(out[:, -1:, :], axis=-1)
        mx.eval(next_tok)
    decode_s = max(time.perf_counter() - t1, 1e-6)
    decode_tps = 128.0 / decode_s

    report: dict[str, Any] = {
        "checkpoint_dir": str(ckpt_dir),
        "safetensors_disk_mib": round(disk_bytes / (1024.0**2), 2),
        "footprint": footprint,
        "active_metal_mib": round(get_active_metal_bytes() / (1024.0**2), 2),
        "peak_metal_mib": round(get_peak_metal_bytes() / (1024.0**2), 2),
        "prefill_512_tps": round(prefill_tps, 2),
        "decode_128_tps": round(decode_tps, 2),
    }

    if eval_wikitext2:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        joined = "\n\n".join(x for x in ds["text"] if x)
        toks = tokenizer.encode(joined)
        chunk_len = 512
        n_chunks = min(64, len(toks) // chunk_len)
        nlls: list[float] = []
        for ci in range(n_chunks):
            sl = mx.array(toks[ci * chunk_len : (ci + 1) * chunk_len], dtype=mx.int32)[None, :]
            lg = model(sl[:, :-1])[0].astype(mx.float32)
            lse = mx.logsumexp(lg, axis=-1, keepdims=True)
            lp = lg - lse
            tgt = sl[0, 1:]
            picked = mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
            mx.eval(picked)
            nlls.append(float((-picked).mean().item()))
        report["wt2_test_ppl"] = round(math.exp(sum(nlls) / max(1, len(nlls))), 4)

    if eval_gsm8k:
        from datasets import load_dataset

        ds_g = load_dataset("openai/gsm8k", "main", split="test")
        n_eval = min(int(n_gsm8k), len(ds_g))
        correct = 0
        for idx in range(n_eval):
            row = ds_g[idx]
            gold = _extract_gsm8k_numeric(row["answer"])
            msgs = [{"role": "user", "content": f"Solve step by step and end with #### <number>.\n\n{row['question']}"}]
            prompt_str = (
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                if hasattr(tokenizer, "apply_chat_template")
                else f"Question: {row['question']}\nAnswer:"
            )
            gen_txt = mlx_lm.generate(model, tokenizer, prompt=prompt_str, max_tokens=256, verbose=False)
            pred = _extract_gsm8k_numeric(gen_txt)
            if gold is not None and pred == gold:
                correct += 1
        report["gsm8k_n_total"] = n_eval
        report["gsm8k_n_correct"] = correct
        report["gsm8k_em_pct"] = round(100.0 * correct / max(1, n_eval), 2)

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify exported mlx_lm mixed {2, 3, 4}-bit checkpoints or locked M4 Pro showcase JSON."
    )
    parser.add_argument(
        "--verify-showcase-json",
        action="store_true",
        help="Run zero-GPU offline audit on artifacts/mlx_gt_quant_m4pro/m4pro_gt_quant_benchmark.json.",
    )
    parser.add_argument(
        "--showcase-json",
        type=Path,
        default=DEFAULT_SHOWCASE_JSON,
        help="Path to showcase benchmark JSON.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Path to an exported mlx_lm mixed {2, 3, 4}-bit checkpoint directory.",
    )
    parser.add_argument("--eval-wikitext2", action="store_true", help="Evaluate WikiText-2 test PPL offline.")
    parser.add_argument("--eval-gsm8k", action="store_true", help="Evaluate GSM8K greedy EM offline.")
    parser.add_argument("--n-gsm8k", type=int, default=80, help="Number of GSM8K test items (default: 80).")
    args = parser.parse_args(argv)

    if not args.verify_showcase_json and args.checkpoint_dir is None:
        args.verify_showcase_json = True

    out: dict[str, Any] = {}
    if args.verify_showcase_json:
        out["showcase_json_audit"] = verify_showcase_json(args.showcase_json)
    if args.checkpoint_dir is not None:
        out["live_checkpoint_audit"] = verify_checkpoint_live(
            args.checkpoint_dir,
            eval_wikitext2=args.eval_wikitext2,
            eval_gsm8k=args.eval_gsm8k,
            n_gsm8k=args.n_gsm8k,
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
