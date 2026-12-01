"""Deterministic Empirical Operator Cards for Platonic White-Box Belief-Revision Coordinates.

Extracts directly from Discovery-Train (with zero external LLM calls):
  - Top-3 real co-active CMV sentence transitions (s_{t-1} -> s_t) where BOTH Qwen3-4B and
    Granite-3.1-2B fire past +2.5 SD (or highest consensus co-activation), contrasted against
    the -2.5 SD / low pole.
  - Differential discourse telemetry (conditionalization, causal links, concrete exemplars,
    negation/adversarial shift, OP-frame grounding, and normalized arc position u = t/T).
  - Auditable deterministic human-readable operator names & per-debate term decompositions
    for the upgraded Belief Kinematics Lab UI.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from neural_mri.belief_kinematics.kinematic_grammar import parse_debate_atoms


def _sentence_telemetry_profile(op_text: str, sents: list[str], sent_idx: int) -> dict[str, float]:
    """Compute lightweight deterministic discourse telemetry for one sentence transition s_{t-1} -> s_t."""
    atoms = parse_debate_atoms(op_text, sents, need_top3=False)
    recs = atoms["sents"]
    if not recs:
        return {
            "u_pos": 0.5,
            "op_grounding": 0.0,
            "cond_rate": 0.0,
            "causal_rate": 0.0,
            "concrete_rate": 0.0,
            "neg_rate": 0.0,
            "adv_flag": 0.0,
            "persp_rate": 0.0,
            "cf_rate": 0.0,
            "bridge_prev": 0.0,
        }
    t = max(0, min(len(recs) - 1, int(sent_idx)))
    r = recs[t]
    if t > 0:
        a = r["stems"]
        b = recs[t - 1]["stems"]
        inter = len(a & b)
        union = len(a) + len(b) - inter
        bridge = (inter / union) if union > 0 else 0.0
    else:
        bridge = 0.0
    return {
        "u_pos": float(r["u"]),
        "op_grounding": float(r["op_share"]),
        "cond_rate": float(r["cond_density"]),
        "causal_rate": float(r["causal_density"]),
        "concrete_rate": float(r["concrete_density"]),
        "neg_rate": float(r["neg_density"]),
        "adv_flag": float(r["adv_flag"]),
        "persp_rate": float(r["persp_density"]),
        "cf_rate": float(r["cf_density"]),
        "bridge_prev": float(bridge),
    }


def _trajectory_telemetry_profile(op_text: str, sents: list[str]) -> dict[str, float]:
    """Average discourse telemetry across a full reply trajectory (for global/CCA/kinematic modes)."""
    atoms = parse_debate_atoms(op_text, sents, need_top3=False)
    recs = atoms["sents"]
    if not recs:
        return {
            "u_pos": 0.5,
            "op_grounding": 0.0,
            "cond_rate": 0.0,
            "causal_rate": 0.0,
            "concrete_rate": 0.0,
            "neg_rate": 0.0,
            "adv_flag": 0.0,
            "persp_rate": 0.0,
            "cf_rate": 0.0,
            "bridge_prev": 0.0,
        }
    n = len(recs)
    bridges = []
    for t in range(1, n):
        a, b = recs[t]["stems"], recs[t - 1]["stems"]
        u = len(a) + len(b) - len(a & b)
        bridges.append((len(a & b) / u) if u > 0 else 0.0)
    return {
        "u_pos": 0.5,
        "op_grounding": float(sum(r["op_share"] for r in recs) / n),
        "cond_rate": float(sum(r["cond_density"] for r in recs) / n),
        "causal_rate": float(sum(r["causal_density"] for r in recs) / n),
        "concrete_rate": float(sum(r["concrete_density"] for r in recs) / n),
        "neg_rate": float(sum(r["neg_density"] for r in recs) / n),
        "adv_flag": float(sum(r["adv_flag"] for r in recs) / n),
        "persp_rate": float(sum(r["persp_density"] for r in recs) / n),
        "cf_rate": float(sum(r["cf_density"] for r in recs) / n),
        "bridge_prev": float(sum(bridges) / max(1, len(bridges))),
    }


def _infer_human_label(
    coord_name: str,
    family: str,
    diff_telemetry: dict[str, float],
    weight: float,
) -> tuple[str, str]:
    """Produce a crisp, deterministic, auditable human-readable label & mechanistic summary."""
    fixed = {
        "K1_open_orthogonality": (
            "Orthogonal Entry Angle (Judo vs. Sumo)",
            "Measures opening sentence-1 orthogonality E_perp(open) relative to OP's prior stance, avoiding direct antipodal Sumo collision.",
        ),
        "K2_open_non_recoil": (
            "Opening Stance Non-Recoil",
            "Measures signed sentence-1 velocity projection onto OP's stance vector, distinguishing premise engagement from immediate hostile recoil.",
        ),
        "K3_pivot_diversity": (
            "Multi-Step Rhetorical Pivot Diversity",
            "Captures trajectory directional diversity across sentences (1 - ||sum v_hat||/T), separating progressive multi-move reframing from static repetition.",
        ),
        "K4_late_crux_turn": (
            "Closing OP-Crux Reintegration Turn",
            "Measures the closing-minus-midarc turn back toward OP's stance axis after mid-argument reframing.",
        ),
    }
    if coord_name in fixed:
        return fixed[coord_name]

    # Rank dominant positive/negative differential discourse cues across co-active +2.5 SD vs -2.5 SD poles
    cue_defs = [
        ("cond_rate", "Conditional Boundary", "Unqualified Assertion"),
        ("causal_rate", "Causal Mechanism", "Static Claim"),
        ("concrete_rate", "Concrete Exemplar", "Abstract Framing"),
        ("persp_rate", "Perspective Reframe", "Direct Counter"),
        ("cf_rate", "Counterfactual Pivot", "Literal Stance"),
        ("op_grounding", "OP-Premise Anchoring", "Lateral Frame Shift"),
        ("neg_rate", "Direct Refutation", "Constructive Premise"),
        ("bridge_prev", "Tight Chaining", "Topic Jump"),
    ]
    # Normalize each differential cue by typical scale so no single metric dominates unfairly
    scales = {
        "cond_rate": 0.025,
        "causal_rate": 0.025,
        "concrete_rate": 0.030,
        "persp_rate": 0.015,
        "cf_rate": 0.020,
        "op_grounding": 0.120,
        "neg_rate": 0.030,
        "bridge_prev": 0.080,
    }
    scored = []
    for k, hi_lbl, lo_lbl in cue_defs:
        dv = float(diff_telemetry.get(k, 0.0))
        z = dv / scales[k]
        scored.append((abs(z), z, hi_lbl, lo_lbl, k, dv))
    scored.sort(key=lambda t: -t[0])
    top1 = scored[0]
    top2 = scored[1]
    primary_phrase = top1[2] if top1[1] >= 0 else top1[3]
    secondary_phrase = top2[2] if top2[1] >= 0 else top2[3]

    if family == "tier2_eval_cca":
        mode_num = coord_name.split("_")[-1]
        name = f"Epistemic Shift CCA-{mode_num}: {primary_phrase}"
        summary = (
            f"Unsupervised cross-model belief-shift canonical axis #{mode_num} (Delta h_eval). "
            f"Co-active +pole differentiates via {primary_phrase.lower()} and {secondary_phrase.lower()} "
            f"(Δ{top1[4]}={top1[5]:+.4f}, Δ{top2[4]}={top2[5]:+.4f})."
        )
    elif family == "tier2_close_cca":
        mode_num = coord_name.split("_")[-1]
        name = f"Closing State CCA-{mode_num}: {primary_phrase}"
        summary = (
            f"Unsupervised cross-model closing displacement canonical axis #{mode_num} (d_close). "
            f"Co-active +pole shifts toward {primary_phrase.lower()} and {secondary_phrase.lower()} "
            f"(Δ{top1[4]}={top1[5]:+.4f}, Δ{top2[4]}={top2[5]:+.4f})."
        )
    elif family == "tier1_markov":
        name = f"Markov Transition: {primary_phrase}"
        summary = (
            f"Lag-1 sequential velocity operator transition ({coord_name}) capturing step-to-step "
            f"{primary_phrase.lower()} paired with {secondary_phrase.lower()} "
            f"(Δ{top1[4]}={top1[5]:+.4f}, Δ{top2[4]}={top2[5]:+.4f})."
        )
    else:
        # Tier 1 velocity BSF operator
        parts = coord_name.split("_")
        phase_tag = parts[-1].capitalize() if parts else "Arc"
        name = f"{phase_tag} Velocity Op: {primary_phrase}"
        summary = (
            f"Procrustes-replicated 4D Platonic velocity operator ({coord_name}) active in {phase_tag.lower()} phase. "
            f"Co-active Qwen3+Granite +pole emphasizes {primary_phrase.lower()} & {secondary_phrase.lower()} "
            f"(Δ{top1[4]}={top1[5]:+.4f}, Δ{top2[4]}={top2[5]:+.4f})."
        )
    return name, summary


def build_operator_cards(
    terms: list[dict[str, Any]],
    *,
    X_A: np.ndarray,
    X_B: np.ndarray,
    feat_names: list[str],
    feat_meta: dict[str, dict[str, Any]],
    train_tids: np.ndarray,
    val_tids: np.ndarray,
    offsets: np.ndarray,
    text_by_tid: dict[int, tuple[str, str, list[str]]],
    sent_vel_A: np.ndarray,
    sent_vel_B: np.ndarray,
    sent_r_A: np.ndarray,
    sent_r_B: np.ndarray,
) -> list[dict[str, Any]]:
    """Build deterministic empirical operator cards for every selected term (<= 12) in the white-box law.

    For velocity/Markov operators, extracts exact sentence-to-sentence transitions s_{t-1} -> s_t
    from Discovery-Train where BOTH Qwen3-4B and Granite-3.1-2B co-activate past +2.5 SD (vs -2.5 SD).
    For trajectory-level CCA / K1..K4 modes, extracts the highest-coactivation Discovery-Train debates
    and their peak-shift sentence transitions.
    """
    name_to_j = {n: i for i, n in enumerate(feat_names)}
    train_tid_set = set(int(t) for t in train_tids)

    # Pre-index sentence_id -> (tid, local_sent_idx, T) for Discovery-Train sentences only
    tr_sent_ids: list[int] = []
    tr_sent_map: list[tuple[int, int, int]] = []
    for tid in train_tids:
        t_int = int(tid)
        s0, s1 = int(offsets[t_int]), int(offsets[t_int + 1])
        T = s1 - s0
        for local_i in range(T):
            tr_sent_ids.append(s0 + local_i)
            tr_sent_map.append((t_int, local_i, T))
    tr_sent_arr = np.asarray(tr_sent_ids, dtype=np.int64)

    cards: list[dict[str, Any]] = []

    for term in terms:
        cname = str(term["feature"])
        j = name_to_j[cname]
        meta = feat_meta.get(cname, {})
        family = str(meta.get("family", "tier1_velocity"))

        # Cross-model held-out Val alignment Pearson r(A, B)
        xa_va = X_A[val_tids, j]
        xb_va = X_B[val_tids, j]
        if np.std(xa_va) > 1e-12 and np.std(xb_va) > 1e-12:
            r_val_ab = float(np.corrcoef(xa_va, xb_va)[0, 1])
        else:
            r_val_ab = 0.0

        xa_tr = X_A[train_tids, j]
        xb_tr = X_B[train_tids, j]
        if np.std(xa_tr) > 1e-12 and np.std(xb_tr) > 1e-12:
            r_tr_ab = float(np.corrcoef(xa_tr, xb_tr)[0, 1])
        else:
            r_tr_ab = 0.0

        pos_transitions: list[dict[str, Any]] = []
        neg_transitions: list[dict[str, Any]] = []
        pos_profs: list[dict[str, float]] = []
        neg_profs: list[dict[str, float]] = []
        coactive_25sd_count = 0

        if family == "tier1_velocity" and "plat_idx" in meta:
            p_idx = int(meta["plat_idx"])
            is_energy = str(meta.get("stat_kind", "signed")) == "energy"
            sa = sent_r_A[tr_sent_arr, p_idx] if is_energy else sent_vel_A[tr_sent_arr, p_idx]
            sb = sent_r_B[tr_sent_arr, p_idx] if is_energy else sent_vel_B[tr_sent_arr, p_idx]
            za = (sa - float(sa.mean())) / max(float(sa.std()), 1e-8)
            zb = (sb - float(sb.mean())) / max(float(sb.std()), 1e-8)
            both_hi = (za >= 2.5) & (zb >= 2.5)
            coactive_25sd_count = int(both_hi.sum())

            # Rank co-active high pole by min(za, zb) (guarantees BOTH models fire strongly!)
            hi_score = np.minimum(za, zb)
            lo_score = np.maximum(za, zb)
            hi_order = np.argsort(-hi_score)
            lo_order = np.argsort(lo_score)

            used_hi_tids: set[int] = set()
            for idx_k in hi_order:
                tid_k, loc_t, T_k = tr_sent_map[int(idx_k)]
                if tid_k in used_hi_tids:
                    continue
                op_txt, _, sents = text_by_tid[tid_k]
                if loc_t >= len(sents):
                    continue
                used_hi_tids.add(tid_k)
                pos_profs.append(_sentence_telemetry_profile(op_txt, sents, loc_t))
                if len(pos_transitions) < 3:
                    op_title = op_txt.split("\n", 1)[0].replace("Title:", "").strip()[:110]
                    prev_s = sents[loc_t - 1][:180] if loc_t > 0 else f"[OP Stance] {op_title}"
                    cur_s = sents[loc_t][:210]
                    pos_transitions.append(
                        {
                            "op_title": op_title,
                            "step": f"s{loc_t}→s{loc_t + 1}/{T_k}" if loc_t > 0 else f"OP→s1/{T_k}",
                            "prev_sentence": prev_s,
                            "curr_sentence": cur_s,
                            "z_qwen": round(float(za[idx_k]), 2),
                            "z_granite": round(float(zb[idx_k]), 2),
                        }
                    )
                if len(pos_profs) >= 24:
                    break

            used_lo_tids: set[int] = set()
            for idx_k in lo_order:
                tid_k, loc_t, T_k = tr_sent_map[int(idx_k)]
                if tid_k in used_lo_tids:
                    continue
                op_txt, _, sents = text_by_tid[tid_k]
                if loc_t >= len(sents):
                    continue
                used_lo_tids.add(tid_k)
                neg_profs.append(_sentence_telemetry_profile(op_txt, sents, loc_t))
                if len(neg_transitions) < 3:
                    op_title = op_txt.split("\n", 1)[0].replace("Title:", "").strip()[:110]
                    prev_s = sents[loc_t - 1][:180] if loc_t > 0 else f"[OP Stance] {op_title}"
                    cur_s = sents[loc_t][:210]
                    neg_transitions.append(
                        {
                            "op_title": op_title,
                            "step": f"s{loc_t}→s{loc_t + 1}/{T_k}" if loc_t > 0 else f"OP→s1/{T_k}",
                            "prev_sentence": prev_s,
                            "curr_sentence": cur_s,
                            "z_qwen": round(float(za[idx_k]), 2),
                            "z_granite": round(float(zb[idx_k]), 2),
                        }
                    )
                if len(neg_profs) >= 24:
                    break

        elif family == "tier1_markov" and "plat_idx_p" in meta and "plat_idx_q" in meta:
            ip = int(meta["plat_idx_p"])
            iq = int(meta["plat_idx_q"])
            # Find sentence transitions s_{t-1} -> s_t with highest co-active r_{t-1,p} * r_{t,q}
            trans_records: list[tuple[float, float, int, int, int]] = []
            for tid in train_tids:
                t_int = int(tid)
                s0, s1 = int(offsets[t_int]), int(offsets[t_int + 1])
                T_k = s1 - s0
                if T_k < 2:
                    continue
                pa = sent_r_A[s0 : s1 - 1, ip] * sent_r_A[s0 + 1 : s1, iq]
                pb = sent_r_B[s0 : s1 - 1, ip] * sent_r_B[s0 + 1 : s1, iq]
                for loc in range(T_k - 1):
                    trans_records.append((float(pa[loc]), float(pb[loc]), t_int, loc + 1, T_k))
            pa_arr = np.asarray([r[0] for r in trans_records], dtype=np.float64)
            pb_arr = np.asarray([r[1] for r in trans_records], dtype=np.float64)
            za = (pa_arr - float(pa_arr.mean())) / max(float(pa_arr.std()), 1e-8)
            zb = (pb_arr - float(pb_arr.mean())) / max(float(pb_arr.std()), 1e-8)
            coactive_25sd_count = int(((za >= 2.5) & (zb >= 2.5)).sum())
            hi_order = np.argsort(-np.minimum(za, zb))
            lo_order = np.argsort(np.maximum(za, zb))

            for order, dst_list, dst_prof in ((hi_order, pos_transitions, pos_profs), (lo_order, neg_transitions, neg_profs)):
                used_tids: set[int] = set()
                for idx_k in order:
                    _, _, tid_k, loc_t, T_k = trans_records[int(idx_k)]
                    if tid_k in used_tids:
                        continue
                    op_txt, _, sents = text_by_tid[tid_k]
                    if loc_t >= len(sents):
                        continue
                    used_tids.add(tid_k)
                    dst_prof.append(_sentence_telemetry_profile(op_txt, sents, loc_t))
                    if len(dst_list) < 3:
                        op_title = op_txt.split("\n", 1)[0].replace("Title:", "").strip()[:110]
                        dst_list.append(
                            {
                                "op_title": op_title,
                                "step": f"s{loc_t}→s{loc_t + 1}/{T_k}",
                                "prev_sentence": sents[loc_t - 1][:180],
                                "curr_sentence": sents[loc_t][:210],
                                "z_qwen": round(float(za[idx_k]), 2),
                                "z_granite": round(float(zb[idx_k]), 2),
                            }
                        )
                    if len(dst_prof) >= 24:
                        break
        else:
            # Trajectory-level coordinate (K1..K4 or Tier 2 CCA belief-shift mode)
            za = (xa_tr - float(xa_tr.mean())) / max(float(xa_tr.std()), 1e-8)
            zb = (xb_tr - float(xb_tr.mean())) / max(float(xb_tr.std()), 1e-8)
            coactive_25sd_count = int(((za >= 2.5) & (zb >= 2.5)).sum())
            hi_order = np.argsort(-np.minimum(za, zb))
            lo_order = np.argsort(np.maximum(za, zb))

            for order, dst_list, dst_prof in ((hi_order, pos_transitions, pos_profs), (lo_order, neg_transitions, neg_profs)):
                for idx_k in order[:24]:
                    tid_k = int(train_tids[int(idx_k)])
                    if tid_k not in train_tid_set:
                        continue
                    op_txt, _, sents = text_by_tid[tid_k]
                    dst_prof.append(_trajectory_telemetry_profile(op_txt, sents))
                    if len(dst_list) < 3 and sents:
                        op_title = op_txt.split("\n", 1)[0].replace("Title:", "").strip()[:110]
                        T_k = len(sents)
                        if cname in ("K1_open_orthogonality", "K2_open_non_recoil"):
                            prev_s = f"[OP Stance] {op_title}"
                            cur_s = sents[0][:210]
                            step_lbl = f"OP→s1/{T_k}"
                        elif cname == "K4_late_crux_turn" or family == "tier2_close_cca":
                            prev_s = sents[max(0, T_k - 2)][:180]
                            cur_s = sents[-1][:210]
                            step_lbl = f"s{max(1, T_k - 1)}→s{T_k}/{T_k}"
                        else:
                            mid_i = max(1, T_k // 2) if T_k > 1 else 0
                            prev_s = sents[mid_i - 1][:180] if mid_i > 0 else f"[OP Stance] {op_title}"
                            cur_s = sents[mid_i][:210]
                            step_lbl = f"s{mid_i}→s{mid_i + 1}/{T_k}" if mid_i > 0 else f"OP→s1/{T_k}"
                        dst_list.append(
                            {
                                "op_title": op_title,
                                "step": step_lbl,
                                "prev_sentence": prev_s,
                                "curr_sentence": cur_s,
                                "z_qwen": round(float(za[idx_k]), 2),
                                "z_granite": round(float(zb[idx_k]), 2),
                            }
                        )

        # Compute differential discourse telemetry (+pole minus -pole)
        keys = ("u_pos", "op_grounding", "cond_rate", "causal_rate", "concrete_rate", "neg_rate", "adv_flag", "persp_rate", "cf_rate", "bridge_prev")
        diff_tel: dict[str, float] = {}
        for k in keys:
            mp = float(np.mean([p[k] for p in pos_profs])) if pos_profs else 0.0
            mn = float(np.mean([p[k] for p in neg_profs])) if neg_profs else 0.0
            diff_tel[k] = round(mp - mn, 5)

        human_name, human_summary = _infer_human_label(cname, family, diff_tel, float(term["weight"]))

        cards.append(
            {
                "term_idx": int(term["term_idx"]),
                "feature": cname,
                "family": family,
                "human_name": human_name,
                "summary": human_summary,
                "weight": round(float(term["weight"]), 5),
                "basis": str(term.get("basis", "linear")),
                "kink_x": round(float(term.get("kink_x", 0.0)), 4),
                "median_x": round(float(term.get("median_x", 0.0)), 4),
                "scale": round(float(term.get("scale", 1.0)), 4),
                "kappa_peak_ratio": round(float(term.get("kappa_peak_ratio", 1.0)), 3),
                "bootstrap_sign_stability": round(float(term.get("bootstrap_sign_stability", 0.0)), 4),
                "bootstrap_select_freq": round(float(term.get("bootstrap_select_freq", 0.0)), 4),
                "train_ab_corr": round(r_tr_ab, 4),
                "val_ab_corr": round(r_val_ab, 4),
                "coactive_25sd_count": int(coactive_25sd_count),
                "diff_telemetry": diff_tel,
                "pos_transitions": pos_transitions,
                "neg_transitions": neg_transitions,
            }
        )

    return cards


def decompose_optima_debates(
    model_spec: dict[str, Any],
    cards: list[dict[str, Any]],
    *,
    X_cons: np.ndarray,
    X_A: np.ndarray,
    X_B: np.ndarray,
    feat_names: list[str],
    optima_pairs: list[dict[str, Any]],
    key_to_tid: dict[str, int],
    target_conv_ids: tuple[str, ...] = ("t3_3atkce", "t3_2l3xj1", "t3_2uqd1w", "t3_2kmgdw"),
) -> list[dict[str, Any]]:
    """Produce term-by-term white-box score decompositions on featured unseen-OPTIMA debates."""
    name_to_j = {n: i for i, n in enumerate(feat_names)}
    card_by_feat = {c["feature"]: c for c in cards}
    terms = model_spec["terms"]
    interactions = model_spec.get("interactions", [])

    def _eval_basis(val: float, t: dict[str, Any]) -> float:
        if t.get("basis") == "sigmoid":
            z = max(-35.0, min(35.0, (val - float(t["kink_x"])) / max(float(t["scale"]), 1e-6)))
            return 1.0 / (1.0 + math.exp(-z))
        return float(val)

    def _score_pair_decomp(tw: int, tl: int, X_mat: np.ndarray) -> tuple[float, list[dict[str, Any]]]:
        tot = 0.0
        phis_w = []
        phis_l = []
        rows = []
        for t in terms:
            j = name_to_j[t["feature"]]
            vw = float(X_mat[tw, j])
            vl = float(X_mat[tl, j])
            pw = _eval_basis(vw, t)
            pl = _eval_basis(vl, t)
            phis_w.append(pw)
            phis_l.append(pl)
            w = float(t["weight"])
            delta_c = w * (pw - pl)
            tot += delta_c
            c = card_by_feat.get(t["feature"], {})
            rows.append(
                {
                    "feature": t["feature"],
                    "human_name": c.get("human_name", t["feature"]),
                    "family": c.get("family", ""),
                    "weight": round(w, 4),
                    "val_win": round(vw, 3),
                    "val_lose": round(vl, 3),
                    "delta_contrib": round(delta_c, 4),
                }
            )
        for it in interactions:
            ia, ib, w = int(it["term_a"]), int(it["term_b"]), float(it["weight"])
            dc = w * (phis_w[ia] * phis_w[ib] - phis_l[ia] * phis_l[ib])
            tot += dc
            rows.append(
                {
                    "feature": f"phi_{ia + 1}*phi_{ib + 1}",
                    "human_name": f"Interaction T{ia + 1}×T{ib + 1}",
                    "family": "interaction",
                    "weight": round(w, 4),
                    "val_win": round(phis_w[ia] * phis_w[ib], 3),
                    "val_lose": round(phis_l[ia] * phis_l[ib], 3),
                    "delta_contrib": round(dc, 4),
                }
            )
        return tot, rows

    picked: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    # First prioritize explicitly named featured debates (Volunteer Firefighters, Marijuana Motivation, etc.)
    for want_cid in target_conv_ids:
        for p in optima_pairs:
            if p["conversation_id"] == want_cid and want_cid not in seen_cids:
                seen_cids.add(want_cid)
                picked.append(p)
                break
    # Fill up to 6 diverse OPTIMA examples if needed
    for p in optima_pairs:
        if len(picked) >= 6:
            break
        if p["conversation_id"] not in seen_cids:
            seen_cids.add(p["conversation_id"])
            picked.append(p)

    out: list[dict[str, Any]] = []
    for p in picked:
        cid = p["conversation_id"]
        tw = key_to_tid[f"{cid}__{p['win']['reply_id']}"]
        tl = key_to_tid[f"{cid}__{p['lose']['reply_id']}"]
        m_cons, rows_cons = _score_pair_decomp(tw, tl, X_cons)
        m_a, _ = _score_pair_decomp(tw, tl, X_A)
        m_b, _ = _score_pair_decomp(tw, tl, X_B)
        out.append(
            {
                "pair_id": p["pair_id"],
                "conversation_id": cid,
                "domain": p["domain"],
                "op_title": p["op_title"],
                "win_preview": p["win"]["text"][:280].replace("\n", " "),
                "lose_preview": p["lose"]["text"][:280].replace("\n", " "),
                "consensus_margin": round(m_cons, 4),
                "qwen_margin": round(m_a, 4),
                "granite_margin": round(m_b, 4),
                "correct_consensus": bool(m_cons > 0.0),
                "correct_qwen": bool(m_a > 0.0),
                "correct_granite": bool(m_b > 0.0),
                "terms": sorted(rows_cons, key=lambda r: -abs(r["delta_contrib"])),
            }
        )
    return out


__all__ = [
    "build_operator_cards",
    "decompose_optima_debates",
]
