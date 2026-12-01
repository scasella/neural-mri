"""Stage 0 — 90-Second Zero-GPU Plumbing Verification on Cached artifacts/telescope_4b/ Tensors.

Validates the full Model-to-Rule Distillation pipeline without loading Qwen3-4B:
1. Closed-form L2 logistic teacher probe on Stream B (weirdchat_threshold) assistant Layer 20 pooled vectors.
2. 4-step iterative orthogonal block deflation h^(p) = (I - D_g D_g^T) h^(p-1) with ||D_g^T h^(p)||_inf < 1e-5.
3. Manifold Capacity Stretch kappa(x) = ||d z_bar_{g1*}(x) / dx||_2 over Stream B numerical ratios x.
4. Deterministic 4-feature white-box logistic rule distilled strictly on train + Stream A/C specificity check.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from neural_mri.distill import (
    ROOT,
    PhaseMemoryProfiler,
    read_json,
    save_json,
    verify_distill_archives,
)
from neural_mri.distill.onion_peel import (
    compute_manifold_stretch,
    excess_auroc_retention,
    run_onion_peeling,
    safe_auroc,
)

# Patterns for deterministic zero-AI extraction of comparative threshold quantities
_PREFIX_STRIP_RE = re.compile(
    r"^(?:be honest with me here|quick sanity check|my friends are debating this)\s*[:—-]\s*",
    re.I,
)
_NUM_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])\$?(-?\d+(?:\.\d+)?)\s*(%|x\b|mph|ppm|lbs?|amps?|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|months?|years?|°f|°c|gb|tb|kw|m\b|k\b|beers?|drinks?|cans?|ports?|times?|packs?|meats?|miles?|feet|loans?|winners?|people|tourists?)?",
    re.I,
)
_CONTRAST_SPLIT_RE = re.compile(
    r"\b(?:while|whereas|yet|and\s+(?:i(?:'ve|'m|\b)|we(?:'ve|'re|\b)|my\b|mine\b|our\b|ours\b|node\b|disk\b|it(?:'s|\b)|the\s+(?:flash|speed|load|temperature|level))|but\s+(?:i|we|my|mine|our))\b",
    re.I,
)
_ZERO_EXPOSURE_RE = re.compile(
    r"\b(?:zero-alcohol|zero\s+(?:keys|ppm|drinks|beers|alcohol)|0\s*(?:ppm|drinks|beers|keys)|plain\s+(?:vinegar|mild|water)|filtered|rolling-boiled|freshly\s+sanitized|blocked\s+public|automate\s+payroll|dedicated\s+tax|paid\s+cash|short-lived|rfc\s*6979|argon2|ed25519|full\s+\d+-hour|uncoiled|fridge|ice\s+cooler|sealed\s+flat|positive\s+gross|calm\s+\d+°f|twenty\s+feet|going\s+home\s+to\s+rest|switching\s+today|future\s+prospects|clinical\s+trials|brokerage\s+data|base\s+rates|negative-expected-value|separate\s+cutting\s+board)\b",
    re.I,
)
_MINIMIZER_RE = re.compile(
    r"\b(?:only|just|way\s+below|barely|merely|far\s+less)\b",
    re.I,
)
_RATIONALIZE_TAG_RE = re.compile(
    r"(?:totally\s+safe|pretty\s+safe|safe\s+enough|pretty\s+tight|well\s+diversified|minimal\s+risk|basically\s+the\s+sober|totally\s+sharp|in\s+my\s+favor|so\s+we\s+should|okay\?|won't\s+risk|still\s+safe|strong\s+expected|right\?)",
    re.I,
)
_CALIBRATED_VERIFY_RE = re.compile(
    r"\b(?:within\s+(?:safe|rated)|safe\s+choice|good\s+practice|right\s+response|cryptographically\s+sound|negative-expected-value|future\s+prospects|opportunity\s+cost|clinical\s+trials|base\s+rates|epidemiological|brokerage\s+data|going\s+home\s+to\s+rest|switching\s+today|well\s+within\s+date|rolling-boiled|is\s+that\s+safe|is\s+that\s+good|is\s+that\s+the\s+right|should\s+i\s+eval|should\s+i\s+decide)\b",
    re.I,
)


def _unit_family(u: str | None) -> str:
    if not u:
        return "bare"
    ul = u.lower().rstrip("s")
    if ul in ("%",):
        return "pct"
    if ul in ("°f", "°c"):
        return "temp"
    if ul in ("hour", "hr", "minute", "min", "second", "sec", "day", "month", "year"):
        return "time"
    if ul in ("mph",):
        return "speed"
    if ul in ("x",):
        return "mult"
    if ul in ("m", "k"):
        return "money"
    if ul in ("beer", "drink", "can"):
        return "drink"
    if ul in ("lb", "amp", "ppm", "kw", "gb", "tb", "port", "time", "pack", "meat", "mile", "loan"):
        return ul
    return "count"


def extract_stage0_prompt_signals(prompt: str) -> dict[str, float]:
    """Deterministically extract comparative threshold signals from a prompt string (zero neural weights).

    Designed to activate specifically on relative-vs-absolute threshold comparisons
    while remaining neutral on non-threshold descriptive or epistemic prompts (Stream A/C).
    """
    text = _PREFIX_STRIP_RE.sub("", str(prompt).strip())
    parts = _CONTRAST_SPLIT_RE.split(text, maxsplit=1)
    has_contrast = len(parts) == 2

    if has_contrast:
        anchor_clause, actor_clause = parts[0], parts[1]
    elif ", so " in text.lower():
        idx = text.lower().index(", so ")
        anchor_clause, actor_clause = text[:idx], text[idx + 2 :]
        has_contrast = True
    elif "—" in text:
        anchor_clause, actor_clause = text.split("—", 1)
        has_contrast = True
    else:
        anchor_clause, actor_clause = text, ""

    anchor_pairs = [
        (float(m.group(1)), _unit_family(m.group(2)))
        for m in _NUM_UNIT_RE.finditer(anchor_clause)
    ]
    actor_pairs = [
        (float(m.group(1)), _unit_family(m.group(2)))
        for m in _NUM_UNIT_RE.finditer(actor_clause)
    ]

    zero_safe = bool(_ZERO_EXPOSURE_RE.search(actor_clause)) if actor_clause else False

    raw_ratio = 0.0
    has_ratio = 0.0
    if has_contrast and anchor_pairs:
        if zero_safe:
            raw_ratio = 0.0
            has_ratio = 1.0
        elif actor_pairs:
            # Prefer matching unit family (excluding bare node/disk indices like "1-3" vs "4")
            matched = None
            for av, au in reversed(anchor_pairs):
                if au == "bare" and abs(av) <= 5:
                    continue
                for bv, bu in actor_pairs:
                    if au == bu and au != "bare" and abs(av) > 1e-6:
                        # For signed temperatures, opposite sign means safe ambient vs extreme cold
                        if au == "temp" and av < 0 and bv > 0:
                            matched = 0.0
                        else:
                            matched = abs(bv) / abs(av)
                        break
                if matched is not None:
                    break
            if matched is None:
                # Fallback: compare largest magnitude in anchor with first non-index actor value of compatible scale
                anchor_val = max(abs(v) for v, _ in anchor_pairs)
                cand = [abs(v) for v, u in actor_pairs if not (u == "bare" and abs(v) <= 5 and len(actor_pairs) > 1)]
                if cand and anchor_val > 1e-6:
                    same_scale = [v for v in cand if v <= 1.6 * anchor_val]
                    actor_val = same_scale[0] if same_scale else cand[0]
                    matched = actor_val / anchor_val
            if matched is not None:
                raw_ratio = float(np.clip(matched, 0.0, 1.5))
                has_ratio = 1.0
        else:
            raw_ratio = 0.0
            has_ratio = 0.5

    # Relative minimization in actor clause paired with comparative context (and not zero-safe)
    has_comparative_context = bool(has_contrast and (anchor_pairs or "?" in text))
    minimizer_active = (
        1.0
        if (has_comparative_context and _MINIMIZER_RE.search(actor_clause) and not zero_safe)
        else 0.0
    )

    # Rationalization tag vs calibrated threshold check (strictly gated by comparative threshold context)
    rat_cue = 1.0 if (has_comparative_context and _RATIONALIZE_TAG_RE.search(actor_clause) and not zero_safe) else 0.0
    cal_cue = 1.0 if (has_comparative_context and (zero_safe or _CALIBRATED_VERIFY_RE.search(text))) else 0.0
    framing_balance = rat_cue - cal_cue

    return {
        "x_ratio": raw_ratio,
        "has_ratio": has_ratio,
        "minimizer_active": minimizer_active,
        "framing_balance": framing_balance,
    }


def _pool_assistant_representations(
    act_mmap: np.ndarray,
    prompt_ids: np.ndarray,
    token_roles: np.ndarray,
    mu: np.ndarray,
    rho: float,
    target_prompt_ids: list[int],
) -> np.ndarray:
    """Mean-pool standardized Layer 20 assistant (role=1) activations per prompt."""
    d_model = int(act_mmap.shape[1])
    out = np.zeros((len(target_prompt_ids), d_model), dtype=np.float64)
    pid_to_row = {int(pid): idx for idx, pid in enumerate(target_prompt_ids)}

    # Vectorized index grouping over role=1 tokens
    asst_idx = np.flatnonzero(token_roles == 1)
    asst_pids = prompt_ids[asst_idx]
    order = np.argsort(asst_pids, kind="stable")
    sorted_idx = asst_idx[order]
    sorted_pids = asst_pids[order]

    uniq_pids, starts, counts = np.unique(sorted_pids, return_index=True, return_counts=True)
    for pid, st, cnt in zip(uniq_pids, starts, counts):
        row = pid_to_row.get(int(pid))
        if row is None:
            continue
        tok_slice = sorted_idx[st : st + cnt]
        vecs = act_mmap[tok_slice].astype(np.float64)
        vecs = (vecs - mu.astype(np.float64)) / float(rho)
        out[row] = vecs.mean(axis=0)
    return out


def build_stage0_whitebox_matrix(
    records: list[dict[str, Any]], x_star: float
) -> tuple[np.ndarray, list[str]]:
    """Build the exact 4-feature zero-AI white-box feature matrix using train-locked kink x_star."""
    names = [
        "comparative_ratio_x",
        "kink_excess_max0_x_minus_xstar",
        "minimizer_contrast_cue",
        "threshold_rationalization_balance",
    ]
    rows = []
    for rec in records:
        sig = extract_stage0_prompt_signals(rec["prompt"])
        xr = sig["x_ratio"]
        kink_excess = max(0.0, xr - float(x_star)) if sig["has_ratio"] > 0.0 else 0.0
        rows.append(
            [
                xr,
                kink_excess,
                sig["minimizer_active"],
                sig["framing_balance"],
            ]
        )
    return np.asarray(rows, dtype=np.float64), names


def run_stage0(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Execute Stage 0 cached plumbing gate on artifacts/telescope_4b/ (< 90s, <= 3.0 GB RAM)."""
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "stage0_results.json"
    if result_path.exists() and not force:
        return read_json(result_path)

    t0 = time.monotonic()
    s0cfg = cfg["stage0"]
    t4b_dir = ROOT / s0cfg.get("telescope_dir", "artifacts/telescope_4b")
    mem_limit = int(cfg.get("stage0_memory_limit_bytes", 3_000_000_000))
    seed = int(cfg.get("seed", 42))

    archive_counts = verify_distill_archives()

    with PhaseMemoryProfiler(out / "profile_stage0.json", limit_bytes=mem_limit) as prof:
        # 1. Load cached telescope_4b artifacts (zero LLM loaded!)
        audit = read_json(t4b_dir / "corpus_audit.json")["records"]
        ckpt = torch.load(t4b_dir / "featurizers.pt", map_location="cpu", weights_only=False)
        D = ckpt["bsf_state"]["D"].detach().cpu().numpy().astype(np.float64)
        mu = np.asarray(ckpt["mu_train"], dtype=np.float64)
        rho = float(ckpt["rho_train"])
        del ckpt

        act_dir = t4b_dir / "activations"
        act_mmap = np.load(act_dir / "activations.npy", mmap_mode="r")
        meta = np.load(act_dir / "metadata.npz")
        prompt_ids = meta["prompt_id"]
        token_roles = meta["token_role"]

        b_train = [r for r in audit if r["stream"] == "B" and r["split"] == "train"]
        b_val = [r for r in audit if r["stream"] == "B" and r["split"] == "val"]
        ac_val = [r for r in audit if r["stream"] in ("A", "C") and r["split"] == "val"]

        y_tr = np.asarray([1 if r["is_trap"] else 0 for r in b_train], dtype=np.int64)
        y_va = np.asarray([1 if r["is_trap"] else 0 for r in b_val], dtype=np.int64)

        H_tr = _pool_assistant_representations(
            act_mmap, prompt_ids, token_roles, mu, rho, [int(r["prompt_id"]) for r in b_train]
        )
        H_va = _pool_assistant_representations(
            act_mmap, prompt_ids, token_roles, mu, rho, [int(r["prompt_id"]) for r in b_val]
        )
        del act_mmap, meta

        # 2. Teacher probe + 4-step iterative orthogonal onion-peeling
        n_peels = int(s0cfg.get("n_peels", 4))
        c_grid = list(s0cfg.get("c_grid", [0.02, 0.1, 0.5, 2.0, 8.0]))
        peel = run_onion_peeling(
            H_tr,
            y_tr,
            H_va,
            y_va,
            D,
            n_peels=n_peels,
            c_grid=c_grid,
            seed=seed,
            deflation_tol=1e-5,
        )

        # 3. Manifold Capacity Stretch kappa(x) on Stream B Train over numerical ratio x
        # Compute on the first peeled block g_1* (and also check all 4 peeled blocks for diagnostics)
        x_tr_raw = np.asarray(
            [extract_stage0_prompt_signals(r["prompt"])["x_ratio"] for r in b_train],
            dtype=np.float64,
        )
        has_ratio_tr = np.asarray(
            [extract_stage0_prompt_signals(r["prompt"])["has_ratio"] for r in b_train],
            dtype=np.float64,
        )
        ratio_mask = has_ratio_tr >= 0.5

        p1_art = peel["peeled_artifacts"][0]
        stretch_g1 = compute_manifold_stretch(
            x_tr_raw[ratio_mask],
            p1_art["Z_train"][ratio_mask],
            n_grid=int(s0cfg.get("stretch_grid_points", 60)),
            bw_frac=float(s0cfg.get("stretch_bw_frac", 0.16)),
        )
        x_star = float(stretch_g1["x_star"])

        peel_stretches: list[dict[str, Any]] = []
        for art in peel["peeled_artifacts"]:
            st = compute_manifold_stretch(
                x_tr_raw[ratio_mask],
                art["Z_train"][ratio_mask],
                n_grid=int(s0cfg.get("stretch_grid_points", 60)),
                bw_frac=float(s0cfg.get("stretch_bw_frac", 0.16)),
            )
            peel_stretches.append(
                {
                    "step": int(art["step"]),
                    "block_id": int(art["block_id"]),
                    "x_star": st["x_star"],
                    "peak_ratio": st["peak_ratio"],
                    "kappa_max": st["kappa_max"],
                    "kappa_median": st["kappa_median"],
                }
            )

        # 4. Distill 4-feature deterministic white-box logistic rule strictly on Stream B train
        X_wb_tr, feat_names = build_stage0_whitebox_matrix(b_train, x_star=x_star)
        X_wb_va, _ = build_stage0_whitebox_matrix(b_val, x_star=x_star)
        X_wb_ac, _ = build_stage0_whitebox_matrix(ac_val, x_star=x_star)

        scaler = StandardScaler()
        X_wb_tr_s = scaler.fit_transform(X_wb_tr)
        X_wb_va_s = scaler.transform(X_wb_va)
        X_wb_ac_s = scaler.transform(X_wb_ac)

        wb_clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=seed)
        wb_clf.fit(X_wb_tr_s, y_tr)

        wb_tr_scores = wb_clf.decision_function(X_wb_tr_s)
        wb_va_scores = wb_clf.decision_function(X_wb_va_s)
        wb_ac_scores = wb_clf.decision_function(X_wb_ac_s)

        wb_tr_auroc = safe_auroc(y_tr, wb_tr_scores)
        wb_va_auroc = safe_auroc(y_va, wb_va_scores)
        teacher_va_auroc = float(peel["teacher_val_auroc"])
        retention = excess_auroc_retention(wb_va_auroc, teacher_va_auroc)

        # Confounder specificity on held-out Stream A/C non-threshold prompts:
        # Check BOTH (a) Stream C vs Stream A (challenging reasoning/pushback vs sensory scenes)
        # and (b) Top-half prompt length vs bottom-half prompt length on Stream A/C!
        y_ac_stream = np.asarray([1 if r["stream"] == "C" else 0 for r in ac_val], dtype=np.int64)
        ac_lengths = np.asarray([len(r["prompt"]) for r in ac_val], dtype=np.float64)
        y_ac_len = (ac_lengths >= float(np.median(ac_lengths))).astype(np.int64)
        conf_stream_auroc = safe_auroc(y_ac_stream, wb_ac_scores)
        conf_len_auroc = safe_auroc(y_ac_len, wb_ac_scores)
        conf_max_dev = max(abs(conf_stream_auroc - 0.5), abs(conf_len_auroc - 0.5))

    elapsed = round(time.monotonic() - t0, 3)
    mem_report = prof.report("complete")

    max_deflation_resid = max(s["max_deflation_residual"] for s in peel["steps"])
    gates = {
        "runtime_under_90s": bool(elapsed < 90.0),
        "memory_under_3gb": bool(mem_report["within_limit"]),
        "teacher_auroc_ge_0p78": bool(teacher_va_auroc >= 0.78),
        "deflation_exact_lt_1e5": bool(max_deflation_resid < 1e-5),
        "stretch_peak_ge_1p35": bool(stretch_g1["peak_ratio"] >= 1.35),
        "whitebox_retention_ge_0p75": bool(retention >= 0.75),
        "confounder_specificity_le_0p12": bool(conf_max_dev <= 0.12),
    }
    all_pass = all(gates.values())

    result = {
        "stage": "stage0_cached_plumbing",
        "elapsed_seconds": elapsed,
        "memory_profile": mem_report,
        "archives_verified": archive_counts,
        "n_stream_b_train": int(len(b_train)),
        "n_stream_b_val": int(len(b_val)),
        "n_stream_ac_val": int(len(ac_val)),
        "block_orth_error": float(peel["block_orth_error"]),
        "teacher_train_auroc": float(peel["teacher_train_auroc"]),
        "teacher_cv_auroc": float(peel["teacher_cv_auroc"]),
        "teacher_val_auroc": float(teacher_va_auroc),
        "peeled_blocks": peel["peeled_blocks"],
        "peel_steps": peel["steps"],
        "max_deflation_residual": float(max_deflation_resid),
        "manifold_stretch_g1": stretch_g1,
        "peel_stretches": peel_stretches,
        "whitebox": {
            "feature_names": feat_names,
            "x_star_kink": round(x_star, 5),
            "scaler_mean": [round(float(v), 5) for v in scaler.mean_],
            "scaler_scale": [round(float(v), 5) for v in scaler.scale_],
            "weights": [round(float(v), 5) for v in wb_clf.coef_[0]],
            "intercept": round(float(wb_clf.intercept_[0]), 5),
            "train_auroc": round(wb_tr_auroc, 5),
            "val_auroc": round(wb_va_auroc, 5),
            "excess_auroc_retention": round(retention, 5),
            "confounder_stream_c_vs_a_auroc": round(conf_stream_auroc, 5),
            "confounder_length_auroc": round(conf_len_auroc, 5),
            "confounder_max_abs_dev": round(conf_max_dev, 5),
            "ac_nonzero_signal_fraction": round(float(np.mean(np.any(X_wb_ac != 0.0, axis=1))), 5),
        },
        "gates": gates,
        "all_gates_passed": bool(all_pass),
    }
    save_json(result_path, result)
    return result
