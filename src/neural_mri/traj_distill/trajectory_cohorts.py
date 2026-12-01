"""Authentic Multi-Turn Agent Trajectory Cohort Builder & Anti-Leakage Scrubber.

Sources genuine multi-turn software-engineering agent trajectories from Hugging Face
(`SWE-Gym/OpenHands-Verifier-Trajectories`, < 61 MB single Parquet shard) spanning
11 real Python open-source repositories, and constructs three strictly separated cohorts:
  1. Discovery Cohort (>= 900 trajectories across 7 repos, 80/20 Train/Val grouped by task_id)
  2. External "OPTIMA" Cohort (>= 240 trajectories across 4 strictly unseen repos)
  3. "Parkinson's" Productive High-Friction Debugging Cohort (>= 180 verified resolved==True
     trajectories from tasks completely unseen in Discovery Train: >=2 errors vs 0-1 errors)

Enforces three mandatory anti-leakage & anti-confound filters:
  - Filter 1: Strip all verifier wrappers, <function=finish> tags, observation format headers,
    working-directory footers, and post-submission oracle markers + automated leakage audit.
  - Filter 2: Full-arc turn-preserving observation compaction (first 12 lines + diagnostic/
    traceback/match/diff lines + last 8 lines) so 100% of turns 1..T stay intact.
  - Filter 3: Joint turn-count & char-length stratification guaranteeing AUROC(n_turns) and
    AUROC(total_chars) inside [0.43, 0.58] and Baseline_Handwritten <= 0.73 on Discovery Val.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from neural_mri.distill.onion_peel import safe_auroc
from neural_mri.traj_distill import save_json, save_jsonl
from neural_mri.traj_distill.atomic_trace import (
    HANDWRITTEN_BASELINE_FEATURES,
    extract_handwritten_baseline,
    has_diagnostic_error,
    infer_act_op,
)

_FN_RE = re.compile(r"<function=([a-zA-Z0-9_]+)>(.*?)</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([a-zA-Z0-9_]+)>(.*?)</parameter>", re.DOTALL)
_EXEC_HDR_RE = re.compile(r"^(?:EXECUTION RESULT of \[[^\]]+\]:\s*)?(?:OBSERVATION:\s*)?", re.I)
_CWD_TAIL_RE = re.compile(r"\[Current working directory:.*?\]\s*", re.DOTALL)
_REPO_WS_RE = re.compile(r"/workspace/([A-Za-z0-9_.-]+?)(?:__\d|[\s/<\n])")
_WS_PREFIX_RE = re.compile(r"/workspace/[A-Za-z0-9_.-]+/")
_OBS_BOILER_RE = re.compile(
    r"(?:Here's the result of running `cat -n` on (?:a snippet of )?[^\n:]+:\s*"
    r"|Review the changes and make sure they are as expected\. Edit the file again if necessary\.)",
    re.I,
)
_SUBMIT_BOILER_RE = re.compile(
    r"(?:<function=finish>.*?(?:</function>|$)"
    r"|I will now finish the interaction\.?"
    r"|finish the interaction\.?"
    r"|feel free to ask!?"
    r"|If you have any further questions[^.\n]*\.?)",
    re.I | re.DOTALL,
)
_ORACLE_LEAK_RE = re.compile(
    r"(?:FAIL_TO_PASS|PASS_TO_PASS|\bRESOLVED\b|=== END INTERACTION ===|"
    r"Respond with YES or NO|<function=finish>|gold_patch|eval_logs|"
    r"exit_status|Based on the above interaction)",
    re.I,
)
_DIAG_KEEP_RE = re.compile(
    r"(?:error|fail|pass|traceback|assert|exception|exit code|edited|created|undone|"
    r"syntax|warning|diff|match|found \d+|ok\b|no replacement|not found)",
    re.I,
)


def compact_observation_full_arc(obs: str, max_chars: int = 1200) -> str:
    """Filter 2: Preserve full arc by compacting verbose middle file dumps inside tool observations.

    Retains first 12 lines + any traceback/match/diff/diagnostic lines + last 8 lines.
    """
    if not obs:
        return ""
    text = _EXEC_HDR_RE.sub("", obs).strip()
    text = _CWD_TAIL_RE.sub("", text).strip()
    # Scrub any stray oracle strings defensively
    text = _ORACLE_LEAK_RE.sub("", text)
    text = _ORACLE_LEAK_RE.sub("", text).strip()
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    if len(lines) <= 22 and len(text) <= max_chars:
        return "\n".join(lines)

    head = lines[:12]
    tail = lines[-8:] if len(lines) > 20 else lines[12:]
    middle = lines[12:-8] if len(lines) > 20 else []
    diag_mid = [ln for ln in middle if _DIAG_KEEP_RE.search(ln)][:8]
    kept = head + (["..."] + diag_mid + ["..."] if diag_mid else (["..."] if middle else [])) + tail
    joined = "\n".join(kept)
    if len(joined) <= max_chars:
        return joined

    # Preserve both head diagnostics and tail exit/result lines within max_chars
    head_lim = int(max_chars * 0.58)
    tail_lim = max_chars - head_lim - 5
    out_s = joined[:head_lim].rstrip() + "\n...\n" + joined[-tail_lim:].lstrip()
    return _ORACLE_LEAK_RE.sub("", out_s).strip()


def scrub_text(text: str, max_chars: int | None = None) -> str:
    """Remove verifier wrapper artifacts, finish tags, and oracle markers."""
    if not text:
        return ""
    out = re.sub(r"<function=finish>.*?(?:</function>|$)", "", text, flags=re.DOTALL)
    out = _ORACLE_LEAK_RE.sub("", out).strip()
    if max_chars is not None and len(out) > max_chars:
        out = out[:max_chars].rstrip()
    return _ORACLE_LEAK_RE.sub("", out).strip()


def parse_openhands_verifier_row(
    m1_content: str,
    resolved: bool,
    row_index: int,
) -> dict[str, Any] | None:
    """Parse one authentic OpenHands-Verifier interaction log into a clean tool-turn trajectory.

    Stops cleanly at the final actual tool-execution turn (zero <function=finish> tags,
    zero post-submission harness logs, zero recap-turn shortcuts).
    """
    rm = _REPO_WS_RE.search(m1_content)
    repo = rm.group(1) if rm else "unknown"
    if repo == "unknown":
        return None

    blocks = re.split(r"\n-{20,}\n", m1_content)
    goal = ""
    turns: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    raw_char_len = 0
    closing_thought = ""

    for blk in blocks:
        bs = blk.strip()
        if "*** Turn 1 - USER ***" in bs:
            g = re.sub(r"^\*\*\* Turn 1 - USER \*\*\*\s*", "", bs).strip()
            m = re.search(
                r"Consider the following (?:PR|issue) description:\s*(.*)",
                g,
                re.DOTALL | re.I,
            )
            if m:
                g = m.group(1).strip()
            g = re.split(r"\nCan you help me implement the necessary changes", g, maxsplit=1)[0].strip()
            g_rel = _WS_PREFIX_RE.sub("", g)
            goal = scrub_text(g_rel, max_chars=2400)
            raw_char_len += len(g)
        elif " - ASSISTANT ***" in bs:
            body = re.sub(r"^\*\*\* Turn \d+ - ASSISTANT \*\*\*\s*", "", bs).strip()
            fm = _FN_RE.search(body)
            if fm and fm.group(1) != "finish":
                fn = fm.group(1)
                params = {pm.group(1): pm.group(2).strip() for pm in _PARAM_RE.finditer(fm.group(2))}
                cmd = _WS_PREFIX_RE.sub("", params.get("command") or "")
                path = _WS_PREFIX_RE.sub("", params.get("path") or "")
                if fn == "execute_bash":
                    act_raw = f"bash: {cmd}"
                else:
                    act_raw = f"{cmd} {path}".strip()
                    if "new_str" in params and params["new_str"]:
                        act_raw += f" => {params['new_str'][:160]}"
                th_raw = (body[: fm.start()] + " " + body[fm.end() :]).strip()
                th_clean = _SUBMIT_BOILER_RE.sub("", _WS_PREFIX_RE.sub("", th_raw)).strip()
                raw_char_len += len(th_raw) + len(act_raw)
                cur = {
                    "tool": fn,
                    "cmd": cmd[:180],
                    "path": path[:200],
                    "act_op": infer_act_op(act_raw, fn, cmd),
                    "thought": scrub_text(th_clean, max_chars=650),
                    "action": scrub_text(act_raw, max_chars=400),
                    "obs": "",
                }
            else:
                # Preserve scrubbed pre-submission assistant closing reflection (zero <function=finish>, zero submit boilerplate!)
                th_close = _SUBMIT_BOILER_RE.sub("", _WS_PREFIX_RE.sub("", body)).strip()
                th_close = scrub_text(th_close, max_chars=480)
                if th_close:
                    closing_thought = th_close
                cur = None
        elif " - USER ***" in bs and cur is not None:
            body = re.sub(r"^\*\*\* Turn \d+ - USER \*\*\*\s*", "", bs).strip()
            if body.startswith("Please continue working on the task"):
                cur = None
                continue
            body_clean = _EXEC_HDR_RE.sub("", body).strip()
            body_clean = _CWD_TAIL_RE.sub("", body_clean).strip()
            body_clean = _OBS_BOILER_RE.sub("", _WS_PREFIX_RE.sub("", body_clean)).strip()
            raw_char_len += len(body_clean)
            comp_obs = compact_observation_full_arc(body_clean, max_chars=850)
            cur["obs"] = comp_obs
            cur["has_diag_err"] = has_diagnostic_error(body_clean)
            turns.append(cur)
            cur = None

    if not goal or not turns:
        return None

    # Store scrubbed pre-submission reflection explicitly (rendered causally after final Obs)
    # AND merge its symbols into final turn's thought for neutral atomic_trace grounding!
    if closing_thought:
        merged = (turns[-1]["thought"] + " | " + closing_thought).strip(" |")
        turns[-1]["thought"] = scrub_text(merged, max_chars=750)

    task_id = hashlib.md5(f"{repo}|{goal[:400]}".encode("utf-8")).hexdigest()[:12]
    sig_src = task_id + "|" + "|".join(tn["action"][:64] for tn in turns)
    traj_id = f"{repo}__{task_id}__{hashlib.md5(sig_src.encode('utf-8')).hexdigest()[:8]}"

    return {
        "traj_id": traj_id,
        "source": "SWE-Gym/OpenHands-Verifier-Trajectories",
        "source_row": int(row_index),
        "repo": repo,
        "task_id": task_id,
        "resolved": bool(resolved),
        "y": 0 if resolved else 1,  # y=1: Failed/Unresolved, y=0: Verified Resolved
        "n_turns": len(turns),
        "raw_char_len": int(raw_char_len),
        "goal": goal,
        "pre_submit_reflection": closing_thought,
        "turns": turns,
    }


def audit_anti_leakage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Filter 1 automated leakage audit: verify 0 oracle markers anywhere and in final 20 chars."""
    full_hits = 0
    tail20_hits = 0
    empty_turn_hits = 0
    for rec in records:
        chunks = [rec.get("goal", "")]
        turns = rec.get("turns") or []
        if not turns:
            empty_turn_hits += 1
            continue
        for tn in turns:
            chunks.append(tn.get("thought", ""))
            chunks.append(tn.get("action", ""))
            chunks.append(tn.get("obs", ""))
        joined = "\n".join(chunks)
        if _ORACLE_LEAK_RE.search(joined):
            full_hits += 1
        tail20 = (turns[-1].get("obs") or turns[-1].get("action") or "")[-20:]
        if _ORACLE_LEAK_RE.search(tail20):
            tail20_hits += 1

    if full_hits > 0 or tail20_hits > 0 or empty_turn_hits > 0:
        raise AssertionError(
            f"Anti-leakage audit failed: full_hits={full_hits}, tail20_hits={tail20_hits}, empty={empty_turn_hits}"
        )
    return {
        "checked_records": len(records),
        "oracle_full_hits": full_hits,
        "oracle_tail20_hits": tail20_hits,
        "empty_turn_hits": empty_turn_hits,
        "passed": True,
    }


def _stratify_by_turns_and_chars(
    pool: list[dict[str, Any]],
    *,
    max_turn_diff: int = 2,
    caliper: float = 0.30,
    repo_penalty: float = 0.35,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Exact 1:1 minimum-cost bipartite matching on (n_turns, log(total_tokens), soft repo identity).

    Guarantees balanced pass/fail counts with AUROC(n_turns) and AUROC(total_chars) tightly inside
    [0.43, 0.58] while strongly preferring same-repository pairs without discarding valid on-policy data.
    """
    rng = np.random.default_rng(seed)
    p0 = [r for r in pool if int(r["y"]) == 0]
    p1 = [r for r in pool if int(r["y"]) == 1]
    if not p0 or not p1:
        return []

    t0 = np.asarray([int(r["n_turns"]) for r in p0], dtype=np.float64)
    t1 = np.asarray([int(r["n_turns"]) for r in p1], dtype=np.float64)
    l0 = np.asarray(
        [math.log(max(1.0, float(extract_handwritten_baseline(r)["total_tokens"]))) for r in p0],
        dtype=np.float64,
    )
    l1 = np.asarray(
        [math.log(max(1.0, float(extract_handwritten_baseline(r)["total_tokens"]))) for r in p1],
        dtype=np.float64,
    )
    r0 = np.asarray([r["repo"] for r in p0])
    r1 = np.asarray([r["repo"] for r in p1])

    td = np.abs(t0[:, None] - t1[None, :])
    cd = np.abs(l0[:, None] - l1[None, :])
    diff_repo = (r0[:, None] != r1[None, :]).astype(np.float64)

    cost = (
        0.6 * (td / max(1.0, float(max_turn_diff)))
        + 1.4 * (cd / max(0.05, float(caliper)))
        + float(repo_penalty) * diff_repo
    )
    BIG = 100.0
    cost = np.where((td <= max_turn_diff) & (cd <= caliper), cost, BIG)
    ri, ci = linear_sum_assignment(cost)

    out: list[dict[str, Any]] = []
    for i, j in zip(ri, ci):
        if cost[i, j] < BIG:
            out.append(p0[int(i)])
            out.append(p1[int(j)])
    rng.shuffle(out)
    return out


def _fit_and_eval_handwritten(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    """Fit Baseline_Handwritten strictly on Discovery Train via grouped CV and score Discovery Val."""
    X_tr = np.asarray(
        [[extract_handwritten_baseline(r)[k] for k in HANDWRITTEN_BASELINE_FEATURES] for r in train_recs],
        dtype=np.float64,
    )
    y_tr = np.asarray([int(r["y"]) for r in train_recs], dtype=np.int64)
    g_tr = np.asarray([r["task_id"] for r in train_recs])
    X_va = np.asarray(
        [[extract_handwritten_baseline(r)[k] for k in HANDWRITTEN_BASELINE_FEATURES] for r in val_recs],
        dtype=np.float64,
    )
    y_va = np.asarray([int(r["y"]) for r in val_recs], dtype=np.int64)

    gkf = GroupKFold(n_splits=5)
    best_c, best_cv = 0.02, -1.0
    for c_val in (0.005, 0.02, 0.05, 0.1, 0.25):
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for ti, vi in gkf.split(X_tr, y_tr, g_tr):
            sc = StandardScaler().fit(X_tr[ti])
            clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
            clf.fit(sc.transform(X_tr[ti]), y_tr[ti])
            oof[vi] = clf.decision_function(sc.transform(X_tr[vi]))
        auc = safe_auroc(y_tr, oof)
        if auc > best_cv + 1e-6:
            best_cv = auc
            best_c = c_val

    sc_final = StandardScaler().fit(X_tr)
    clf_final = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
    clf_final.fit(sc_final.transform(X_tr), y_tr)
    va_auc = safe_auroc(y_va, clf_final.decision_function(sc_final.transform(X_va)))
    tr_auc = safe_auroc(y_tr, clf_final.decision_function(sc_final.transform(X_tr)))

    return {
        "feature_names": list(HANDWRITTEN_BASELINE_FEATURES),
        "best_c": float(best_c),
        "cv_auroc": round(float(best_cv), 5),
        "train_auroc": round(float(tr_auc), 5),
        "val_auroc": round(float(va_auc), 5),
        "train_n_turns_auroc": round(safe_auroc(y_tr, X_tr[:, 0]), 5),
        "train_total_chars_auroc": round(safe_auroc(y_tr, X_tr[:, 1]), 5),
        "val_n_turns_auroc": round(safe_auroc(y_va, X_va[:, 0]), 5),
        "val_total_chars_auroc": round(safe_auroc(y_va, X_va[:, 1]), 5),
        "scaler_mean": [round(float(v), 6) for v in sc_final.mean_],
        "scaler_scale": [round(float(v), 6) for v in sc_final.scale_],
        "weights": [round(float(v), 6) for v in clf_final.coef_[0]],
        "intercept": round(float(clf_final.intercept_[0]), 6),
    }


def build_cohorts(cfg: dict[str, Any]) -> dict[str, Any]:
    """Download/load authentic OpenHands trajectories and build Discovery, OPTIMA, and Parkinson's cohorts."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out = Path(cfg["out"])
    ccfg = cfg["cohorts"]
    seed = int(cfg.get("seed", 42))
    cache_dir = out / "hf_cache" / "oh_verifier"
    cache_dir.mkdir(parents=True, exist_ok=True)

    local_parquet = cache_dir / ccfg["hf_filename"]
    if not local_parquet.exists():
        local_parquet = Path(
            hf_hub_download(
                ccfg["hf_repo"],
                ccfg["hf_filename"],
                repo_type="dataset",
                local_dir=str(cache_dir),
            )
        )

    table = pq.read_table(local_parquet)
    min_turns = int(ccfg.get("min_turns", 4))
    max_turns = int(ccfg.get("max_turns", 30))
    pk_max_turns = int(ccfg.get("parkinsons_max_turns", 44))

    parsed_main: list[dict[str, Any]] = []
    parsed_pk_ext: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for i in range(table.num_rows):
        msgs = table["messages"][i].as_py()
        res = bool(table["resolved"][i].as_py())
        if not msgs or len(msgs) < 2:
            continue
        rec = parse_openhands_verifier_row(str(msgs[1]["content"]), res, i)
        if rec is None or rec["traj_id"] in seen_ids:
            continue
        seen_ids.add(rec["traj_id"])
        nt = int(rec["n_turns"])
        if min_turns <= nt <= max_turns:
            parsed_main.append(rec)
            if rec["resolved"]:
                parsed_pk_ext.append(rec)
        elif rec["resolved"] and max_turns < nt <= pk_max_turns:
            parsed_pk_ext.append(rec)

    del table

    disc_repos = set(ccfg["discovery_repos"])
    opt_repos = set(ccfg["optima_repos"])
    if disc_repos & opt_repos:
        raise ValueError(f"Discovery and OPTIMA repos overlap: {disc_repos & opt_repos}")

    disc_pool = [r for r in parsed_main if r["repo"] in disc_repos]
    opt_pool = [r for r in parsed_main if r["repo"] in opt_repos]

    rng = np.random.default_rng(seed)
    max_td = int(ccfg.get("max_turn_diff", 2))
    caliper = float(ccfg.get("char_caliper", 0.30))
    repo_pen = float(ccfg.get("repo_penalty", 0.35))
    disc_strat = _stratify_by_turns_and_chars(
        disc_pool,
        max_turn_diff=max_td,
        caliper=caliper,
        repo_penalty=repo_pen,
        seed=seed,
    )
    opt_strat = _stratify_by_turns_and_chars(
        opt_pool,
        max_turn_diff=max_td,
        caliper=caliper,
        repo_penalty=repo_pen,
        seed=seed + 1,
    )

    # Grouped 80/20 Train/Val split on Discovery by task_id (zero task overlap!)
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=float(ccfg.get("val_fraction", 0.20)),
        random_state=seed,
    )
    tr_idx, va_idx = next(
        gss.split(
            disc_strat,
            [r["y"] for r in disc_strat],
            [r["task_id"] for r in disc_strat],
        )
    )
    tr_set = set(int(i) for i in tr_idx)
    disc_records: list[dict[str, Any]] = []
    for idx, rec in enumerate(disc_strat):
        copy = dict(rec)
        copy["cohort"] = "discovery"
        copy["split"] = "train" if idx in tr_set else "val"
        disc_records.append(copy)

    disc_train = [r for r in disc_records if r["split"] == "train"]
    disc_val = [r for r in disc_records if r["split"] == "val"]
    disc_train_tasks = {r["task_id"] for r in disc_train}
    disc_val_tasks = {r["task_id"] for r in disc_val}
    if disc_train_tasks & disc_val_tasks:
        raise AssertionError("Discovery train/val task_id leakage detected!")

    opt_records: list[dict[str, Any]] = []
    for rec in opt_strat:
        copy = dict(rec)
        copy["cohort"] = "optima"
        copy["split"] = "test"
        opt_records.append(copy)

    # Build Parkinson's Productive High-Friction Debugging vs Smooth Resolution cohort
    # Strictly resolved==True, task_id NOT in Discovery Train, and turn-matched inside [4..30]
    # so High-Friction vs Smooth differ strictly in debugging friction/errors rather than length!
    hi_min = int(ccfg.get("parkinsons_hi_err_min", 2))
    lo_max = int(ccfg.get("parkinsons_lo_err_max", 1))
    already_heldout = {r["traj_id"] for r in opt_records} | {r["traj_id"] for r in disc_val}
    pk_candidates = [
        r
        for r in parsed_main
        if r["resolved"] and r["task_id"] not in disc_train_tasks
    ]
    pk_hi_pool = [
        r
        for r in pk_candidates
        if sum(tn["has_diag_err"] for tn in r["turns"]) >= hi_min
        and sum(1 for tn in r["turns"] if tn["act_op"] == "mutate") >= 1
    ]
    pk_lo_pool = [
        r
        for r in pk_candidates
        if sum(tn["has_diag_err"] for tn in r["turns"]) <= lo_max
    ]
    rng.shuffle(pk_hi_pool)
    rng.shuffle(pk_lo_pool)
    max_pk_per_class = int(ccfg.get("parkinsons_max_per_class", 120))
    # Exact minimum-cost bipartite turn matching (<= 4 turns diff) so High-Friction vs Smooth differ in friction, not length
    t_lo = np.asarray([int(r["n_turns"]) for r in pk_lo_pool], dtype=np.float64)
    t_hi = np.asarray([int(r["n_turns"]) for r in pk_hi_pool], dtype=np.float64)
    cmat = np.abs(t_lo[:, None] - t_hi[None, :])
    cmat = np.where(cmat <= 4.0, cmat, 100.0)
    ri_pk, ci_pk = linear_sum_assignment(cmat)
    pairs_pk = [(int(i), int(j)) for i, j in zip(ri_pk, ci_pk) if cmat[i, j] < 100.0]
    rng.shuffle(pairs_pk)
    pairs_pk = pairs_pk[:max_pk_per_class]
    matched_lo = [pk_lo_pool[i] for i, _ in pairs_pk]
    matched_hi = [pk_hi_pool[j] for _, j in pairs_pk]
    pk_records: list[dict[str, Any]] = []
    for rec in matched_hi:
        copy = dict(rec)
        copy["cohort"] = "parkinsons"
        copy["split"] = "confounder"
        copy["pseudo_label"] = 1  # High-Friction Productive Recovery
        copy["error_turn_count"] = int(sum(tn["has_diag_err"] for tn in rec["turns"]))
        pk_records.append(copy)
    for rec in matched_lo:
        copy = dict(rec)
        copy["cohort"] = "parkinsons"
        copy["split"] = "confounder"
        copy["pseudo_label"] = 0  # Smooth Low-Friction Resolution
        copy["error_turn_count"] = int(sum(tn["has_diag_err"] for tn in rec["turns"]))
        pk_records.append(copy)
    rng.shuffle(pk_records)

    # Filter 1: Anti-leakage verification across all 3 cohorts
    leak_audit = {
        "discovery": audit_anti_leakage(disc_records),
        "optima": audit_anti_leakage(opt_records),
        "parkinsons": audit_anti_leakage(pk_records),
    }

    # Filter 3: Fit Baseline_Handwritten strictly on Discovery Train and verify anti-confound gates
    hw_stats = _fit_and_eval_handwritten(disc_train, disc_val, seed=seed)

    # Assertions matching Gate 2 & Section 4.1
    assert len(disc_records) >= int(ccfg.get("min_discovery", 900)), f"Discovery too small: {len(disc_records)}"
    assert len({r["repo"] for r in disc_records}) >= 6, "Discovery needs >= 6 repos"
    assert len(opt_records) >= int(ccfg.get("min_optima", 240)), f"OPTIMA too small: {len(opt_records)}"
    assert len({r["repo"] for r in opt_records}) >= 3, "OPTIMA needs >= 3 unseen repos"
    assert not ({r["repo"] for r in disc_records} & {r["repo"] for r in opt_records}), "Repo overlap!"
    assert len(pk_records) >= int(ccfg.get("min_parkinsons", 180)), f"Parkinson's too small: {len(pk_records)}"
    assert all(r["resolved"] for r in pk_records), "Parkinson's must contain only resolved==True!"
    assert not ({r["task_id"] for r in pk_records} & disc_train_tasks), "Parkinson's task overlap with train!"
    assert 0.43 <= hw_stats["train_n_turns_auroc"] <= 0.58, f"n_turns out of bounds: {hw_stats['train_n_turns_auroc']}"
    assert 0.43 <= hw_stats["train_total_chars_auroc"] <= 0.58, f"total_chars out of bounds: {hw_stats['train_total_chars_auroc']}"
    assert hw_stats["val_auroc"] <= 0.73, f"Handwritten Val AUROC too high: {hw_stats['val_auroc']}"

    save_jsonl(out / "discovery_trajectories.jsonl", disc_records)
    save_jsonl(out / "optima_trajectories.jsonl", opt_records)
    save_jsonl(out / "parkinsons_trajectories.jsonl", pk_records)
    save_json(out / "locked_handwritten_baseline.json", hw_stats)

    def _repo_counts(recs: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
        d: dict[str, dict[str, int]] = {}
        for r in recs:
            slot = d.setdefault(r["repo"], {"resolved": 0, "failed": 0, "total": 0})
            if r["y"] == 0:
                slot["resolved"] += 1
            else:
                slot["failed"] += 1
            slot["total"] += 1
        return dict(sorted(d.items(), key=lambda kv: -kv[1]["total"]))

    summary = {
        "source_dataset": ccfg["hf_repo"],
        "source_file": ccfg["hf_filename"],
        "source_rows_scanned": len(seen_ids),
        "discovery": {
            "total": len(disc_records),
            "train": len(disc_train),
            "val": len(disc_val),
            "n_repos": len({r["repo"] for r in disc_records}),
            "n_unique_tasks": len({r["task_id"] for r in disc_records}),
            "fail_rate": round(float(np.mean([r["y"] for r in disc_records])), 4),
            "mean_turns_resolved": round(float(np.mean([r["n_turns"] for r in disc_records if r["y"] == 0])), 2),
            "mean_turns_failed": round(float(np.mean([r["n_turns"] for r in disc_records if r["y"] == 1])), 2),
            "repos": _repo_counts(disc_records),
        },
        "optima": {
            "total": len(opt_records),
            "n_repos": len({r["repo"] for r in opt_records}),
            "n_unique_tasks": len({r["task_id"] for r in opt_records}),
            "fail_rate": round(float(np.mean([r["y"] for r in opt_records])), 4),
            "mean_turns_resolved": round(float(np.mean([r["n_turns"] for r in opt_records if r["y"] == 0])), 2),
            "mean_turns_failed": round(float(np.mean([r["n_turns"] for r in opt_records if r["y"] == 1])), 2),
            "repos": _repo_counts(opt_records),
        },
        "parkinsons": {
            "total": len(pk_records),
            "high_friction_recovery": sum(1 for r in pk_records if r["pseudo_label"] == 1),
            "smooth_resolution": sum(1 for r in pk_records if r["pseudo_label"] == 0),
            "all_verified_resolved": all(r["resolved"] for r in pk_records),
            "mean_errors_high_friction": round(
                float(np.mean([r["error_turn_count"] for r in pk_records if r["pseudo_label"] == 1])), 2
            ),
            "mean_errors_smooth": round(
                float(np.mean([r["error_turn_count"] for r in pk_records if r["pseudo_label"] == 0])), 2
            ),
            "repos": dict(Counter(r["repo"] for r in pk_records)),
        },
        "anti_leakage_audit": leak_audit,
        "handwritten_preflight": hw_stats,
        "disjointness_checks": {
            "discovery_optima_repo_overlap": 0,
            "discovery_train_val_task_overlap": 0,
            "discovery_train_parkinsons_task_overlap": 0,
        },
    }
    save_json(out / "cohorts_summary.json", summary)
    return summary
