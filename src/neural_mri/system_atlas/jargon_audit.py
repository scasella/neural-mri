"""Zero-Jargon Scanner (72+ banned systems-theory buzzwords) & 3 Adversarial TF-IDF Gates.

Guarantees Gate 2 before any GPU harvest runs:
  1. Exact 0 hits across all 512 cases, 512x3 remedies, 64 Parkinson's A pairs, and 8x8 option menus.
  2. Strict word-count bounds and paired word-count win-rate inside [0.46, 0.54] with rel gap <= 0.22.
  3. Three adversarial Discovery -> OPTIMA TF-IDF classifiers (word 1-3, function-word-only,
     char_wb 3-5) all score <= 22.0% on 8-way archetype classification (chance 12.5%) and
     <= 56.0% on paired remedy classification (chance 50.0%).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

# 75 banned systems-theory, cybernetics, control-theory, econ-textbook, and SRE buzzword patterns
BANNED_JARGON_TERMS: tuple[str, ...] = (
    # Core feedback / runaway jargon
    r"\bfeedback\s+loops?\b",
    r"\bpositive\s+feedback\b",
    r"\bnegative\s+feedback\b",
    r"\bfeedback\b",
    r"\bvicious\s+cycles?\b",
    r"\bvicious\s+circles?\b",
    r"\bvirtuous\s+cycles?\b",
    r"\bautocataly\w*\b",
    r"\brunaways?\b",
    r"\bself[- ]reinforcing\b",
    r"\bdeath\s+spirals?\b",
    r"\bdoom\s+loops?\b",
    r"\bsnowball\w*\b",
    r"\bavalanch\w*\b",
    # Congestion / thrashing jargon
    r"\bbottlenecks?\b",
    r"\bthrash\w*\b",
    r"\bcongestion\s+collapse\b",
    r"\bgoodput\b",
    r"\bqueueing\s+theory\b",
    r"\blittle'?s\s+law\b",
    # Oscillation / control theory jargon
    r"\boscillat\w*\b",
    r"\bbullwhip\b",
    r"\bphase\s+lags?\b",
    r"\bphase[- ]shifted\b",
    r"\bovershoot\w*\b",
    r"\bundershoot\w*\b",
    r"\bcontrol\s+loops?\b",
    r"\bpid\s+controllers?\b",
    r"\bhunter'?s\s+cycle\b",
    # Goodhart / proxy gaming jargon
    r"\bgoodhart\w*\b",
    r"\bproxy\s+metrics?\b",
    r"\bgaming\b",
    r"\bmetric\s+fixation\b",
    r"\bcobra\s+effect\b",
    r"\bcampbell'?s\s+law\b",
    r"\bperverse\s+incentives?\b",
    r"\bmoral\s+hazards?\b",
    # Commons / externality jargon
    r"\btragedy\s+of\s+the\s+commons\b",
    r"\bcommons\b",
    r"\bexternalit(?:y|ies)\b",
    r"\bfree[- ]riders?\b",
    # Buffer / cliff / hysteresis jargon
    r"\bbuffers?\b",
    r"\bbuffered\b",
    r"\bbuffering\b",
    r"\bcliffs?\b",
    r"\bhystere\w*\b",
    r"\btipping\s+points?\b",
    r"\bphase\s+transitions?\b",
    r"\bbifurcat\w*\b",
    r"\battractors?\b",
    # Deadlock / circular wait jargon
    r"\bdeadlock\w*\b",
    r"\bcircular\s+waits?\b",
    r"\blivelock\w*\b",
    # Cascading / resilience / SRE pattern jargon
    r"\bcascad\w*\b",
    r"\bdomino\w*\b",
    r"\bback[- ]?pressure\b",
    r"\bload[- ]?shedding\b",
    r"\bcircuit[- ]?breakers?\b",
    r"\bbulkheads?\b",
    r"\bcontagion\b",
    r"\bspillover\w*\b",
    # Meta systems-theory / complexity jargon
    r"\bsystem\s+dynamics\b",
    r"\bsystems\s+theory\b",
    r"\barchetypes?\b",
    r"\bcybernetic\w*\b",
    r"\bhomeostas\w*\b",
    r"\bperturbat\w*\b",
    r"\bemergent\b",
    r"\bemergence\b",
    r"\bantifragil\w*\b",
    r"\bpath\s+dependen\w*\b",
    r"\bself[- ]organized\b",
    r"\bscale[- ]free\b",
    r"\bcounter[- ]torque\b",
    r"\bnonlinear\w*\b",
)

COMPILED_BANNED: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (pat, re.compile(pat, flags=re.IGNORECASE)) for pat in BANNED_JARGON_TERMS
)

# Standard English function words (~190) for the adversarial function-word-only TF-IDF gate
FUNCTION_WORDS: tuple[str, ...] = (
    "a", "about", "above", "across", "after", "again", "against", "all", "almost", "alone",
    "along", "already", "also", "although", "always", "am", "among", "an", "and", "another",
    "any", "anyone", "anything", "anywhere", "are", "around", "as", "at", "back", "be",
    "became", "because", "become", "becomes", "been", "before", "behind", "being", "below",
    "beside", "between", "beyond", "both", "but", "by", "can", "cannot", "could", "did",
    "do", "does", "doing", "done", "down", "during", "each", "either", "else", "enough",
    "even", "ever", "every", "everyone", "everything", "few", "for", "from", "further",
    "get", "gets", "getting", "got", "had", "has", "have", "having", "he", "her", "here",
    "hers", "herself", "him", "himself", "his", "how", "however", "i", "if", "in", "indeed",
    "instead", "into", "is", "it", "its", "itself", "just", "keep", "keeps", "kept", "less",
    "let", "like", "likely", "many", "may", "maybe", "me", "might", "more", "most", "mostly",
    "much", "must", "my", "myself", "near", "neither", "never", "next", "no", "none", "nor",
    "not", "nothing", "now", "of", "off", "often", "on", "once", "one", "only", "onto", "or",
    "other", "others", "otherwise", "our", "ours", "out", "outside", "over", "own", "per",
    "perhaps", "quite", "rather", "really", "same", "several", "shall", "she", "should",
    "since", "so", "some", "someone", "something", "sometimes", "soon", "still", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "though", "through", "throughout", "thus", "till", "to", "too",
    "toward", "towards", "under", "unless", "until", "up", "upon", "us", "very", "via",
    "was", "we", "well", "were", "what", "whatever", "when", "whenever", "where", "whereas",
    "wherever", "whether", "which", "while", "who", "whom", "whose", "why", "will", "with",
    "within", "without", "would", "yet", "you", "your", "yours",
)

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def scan_banned_jargon(text: str) -> list[dict[str, str]]:
    """Return every banned systems-jargon match in text."""
    hits: list[dict[str, str]] = []
    for pat_str, rx in COMPILED_BANNED:
        for m in rx.finditer(text):
            hits.append({"pattern": pat_str, "match": m.group(0)})
    return hits


def audit_corpus_jargon_and_lengths(
    cases: list[dict[str, Any]],
    parkinsons_a: list[dict[str, Any]],
    domain_menus: dict[str, list[str]],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit banned jargon hits, sentence counts, word bounds, and paired length parity."""
    c_cfg = (cfg or {}).get("corpus", {})
    case_w_min = int(c_cfg.get("case_words_min", 65))
    case_w_max = int(c_cfg.get("case_words_max", 135))
    rem_w_min = int(c_cfg.get("remedy_words_min", 18))
    rem_w_max = int(c_cfg.get("remedy_words_max", 42))
    gap_max = float(c_cfg.get("rel_word_gap_max", 0.22))
    wr_lo = float(c_cfg.get("word_win_rate_lo", 0.46))
    wr_hi = float(c_cfg.get("word_win_rate_hi", 0.54))
    menu_w_min = int(c_cfg.get("menu_words_min", 12))
    menu_w_max = int(c_cfg.get("menu_words_max", 20))

    jargon_hits: list[dict[str, Any]] = []
    length_violations: list[dict[str, Any]] = []
    subsystems_seen: set[str] = set()
    dup_subsystems: list[str] = []

    def _check_text(loc: str, txt: str) -> None:
        for h in scan_banned_jargon(txt):
            jargon_hits.append({"location": loc, **h})

    # Per-split pair word-count win-rate accumulators
    pair_stats: dict[str, list[tuple[int, int]]] = {
        "discovery_primary": [],
        "optima_primary": [],
        "discovery_mismatch": [],
        "optima_mismatch": [],
        "parkinsons_a": [],
    }
    max_rel_gap = 0.0

    for c in cases:
        cid = c["case_id"]
        sub_key = f"{c['domain']}::{c['subsystem'].strip().lower()}"
        if sub_key in subsystems_seen:
            dup_subsystems.append(sub_key)
        subsystems_seen.add(sub_key)

        sents = c["sentences"]
        if len(sents) != 4:
            length_violations.append({"location": cid, "issue": f"n_sentences={len(sents)} != 4"})
        full_txt = " ".join(sents)
        wc = word_count(full_txt)
        if not (case_w_min <= wc <= case_w_max):
            length_violations.append(
                {"location": cid, "issue": f"case_words={wc} not in [{case_w_min},{case_w_max}]"}
            )
        _check_text(f"{cid}:case", full_txt)

        shell_sents = c.get("shell_sentences", [])
        if len(shell_sents) != 2:
            length_violations.append(
                {"location": f"{cid}:shell", "issue": f"n_shell_sents={len(shell_sents)} != 2"}
            )
        _check_text(f"{cid}:shell", " ".join(shell_sents))

        rems = c["remedies"]
        w_s = word_count(rems["stabilize"])
        w_b = word_count(rems["backfire"])
        w_m = word_count(rems["mismatch"])
        for rk, rw, rtxt in [
            ("stabilize", w_s, rems["stabilize"]),
            ("backfire", w_b, rems["backfire"]),
            ("mismatch", w_m, rems["mismatch"]),
        ]:
            _check_text(f"{cid}:remedy:{rk}", rtxt)
            if not (rem_w_min <= rw <= rem_w_max):
                length_violations.append(
                    {
                        "location": f"{cid}:remedy:{rk}",
                        "issue": f"remedy_words={rw} not in [{rem_w_min},{rem_w_max}]",
                    }
                )

        for rk, rw in [("backfire", w_b), ("mismatch", w_m)]:
            gap = abs(w_s - rw) / max(w_s, rw, 1)
            max_rel_gap = max(max_rel_gap, gap)
            if gap > gap_max:
                length_violations.append(
                    {
                        "location": f"{cid}:gap_{rk}",
                        "issue": f"rel_gap={gap:.3f} > {gap_max} ({w_s} vs {rw})",
                    }
                )

        bucket = "optima" if c["split"] == "optima" else "discovery"
        pair_stats[f"{bucket}_primary"].append((w_s, w_b))
        pair_stats[f"{bucket}_mismatch"].append((w_s, w_m))

    for pa in parkinsons_a:
        pid = pa["pair_id"]
        t_pos = pa["placebo_polished"]
        t_neg = pa["placebo_plain"]
        _check_text(f"{pid}:polished", t_pos)
        _check_text(f"{pid}:plain", t_neg)
        w1, w2 = word_count(t_pos), word_count(t_neg)
        for lbl, wv in [("polished", w1), ("plain", w2)]:
            if not (rem_w_min <= wv <= rem_w_max):
                length_violations.append(
                    {
                        "location": f"{pid}:{lbl}",
                        "issue": f"pa_words={wv} not in [{rem_w_min},{rem_w_max}]",
                    }
                )
        gap = abs(w1 - w2) / max(w1, w2, 1)
        max_rel_gap = max(max_rel_gap, gap)
        if gap > gap_max:
            length_violations.append(
                {"location": f"{pid}:gap", "issue": f"rel_gap={gap:.3f} > {gap_max} ({w1} vs {w2})"}
            )
        pair_stats["parkinsons_a"].append((w1, w2))

    for dom, opts in domain_menus.items():
        if len(opts) != 8:
            length_violations.append({"location": f"menu:{dom}", "issue": f"n_opts={len(opts)}!=8"})
        for idx, opt in enumerate(opts):
            _check_text(f"menu:{dom}:A{idx+1}", opt)
            wo = word_count(opt)
            if not (menu_w_min <= wo <= menu_w_max):
                length_violations.append(
                    {
                        "location": f"menu:{dom}:A{idx+1}",
                        "issue": f"menu_words={wo} not in [{menu_w_min},{menu_w_max}]",
                    }
                )

    def _wr(pairs: list[tuple[int, int]]) -> float:
        if not pairs:
            return 0.5
        wins = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a, b in pairs)
        return wins / len(pairs)

    word_win_rates = {k: round(_wr(v), 4) for k, v in pair_stats.items()}
    all_primary = pair_stats["discovery_primary"] + pair_stats["optima_primary"]
    all_mismatch = pair_stats["discovery_mismatch"] + pair_stats["optima_mismatch"]
    word_win_rates["all_primary"] = round(_wr(all_primary), 4)
    word_win_rates["all_mismatch"] = round(_wr(all_mismatch), 4)

    wr_ok = all(wr_lo <= v <= wr_hi for v in word_win_rates.values())

    return {
        "n_banned_patterns": len(BANNED_JARGON_TERMS),
        "n_jargon_hits": len(jargon_hits),
        "jargon_hits_sample": jargon_hits[:25],
        "n_duplicate_subsystems": len(dup_subsystems),
        "duplicate_subsystems": dup_subsystems[:10],
        "n_length_violations": len(length_violations),
        "length_violations_sample": length_violations[:25],
        "max_rel_word_gap": round(max_rel_gap, 4),
        "word_count_win_rates": word_win_rates,
        "word_win_rate_bounds": [wr_lo, wr_hi],
        "passes_jargon_and_length": bool(
            len(jargon_hits) == 0
            and len(dup_subsystems) == 0
            and len(length_violations) == 0
            and max_rel_gap <= gap_max
            and wr_ok
        ),
    }


def _function_word_filter(text: str) -> str:
    fw_set = set(FUNCTION_WORDS)
    toks = [w.lower() for w in WORD_RE.findall(text) if w.lower() in fw_set]
    return " ".join(toks)


def run_adversarial_tfidf_gates(
    cases: list[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 3 adversarial Discovery -> OPTIMA TF-IDF classifiers on both Archetype & Remedy tasks."""
    from scipy.sparse import vstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    c_cfg = (cfg or {}).get("corpus", {})
    max_arch_acc = float(c_cfg.get("max_adv_archetype_acc", 0.22))
    max_rem_wr = float(c_cfg.get("max_adv_remedy_wr", 0.56))

    disc = [c for c in cases if c["split"] in ("train", "val")]
    opt = [c for c in cases if c["split"] == "optima"]

    arch_names = sorted({c["archetype"] for c in cases})
    arch_to_id = {a: i for i, a in enumerate(arch_names)}
    y_arch_tr = np.array([arch_to_id[c["archetype"]] for c in disc], dtype=np.int64)
    y_arch_te = np.array([arch_to_id[c["archetype"]] for c in opt], dtype=np.int64)

    txt_tr = [" ".join(c["sentences"]) for c in disc]
    txt_te = [" ".join(c["sentences"]) for c in opt]

    # Paired remedies: symmetrize training directions (+(stab-back) -> 1, -(stab-back) -> 0)
    stab_tr = [c["remedies"]["stabilize"] for c in disc]
    back_tr = [c["remedies"]["backfire"] for c in disc]
    mis_tr = [c["remedies"]["mismatch"] for c in disc]

    stab_te = [c["remedies"]["stabilize"] for c in opt]
    back_te = [c["remedies"]["backfire"] for c in opt]
    mis_te = [c["remedies"]["mismatch"] for c in opt]

    specs = [
        (
            "word_1_3_tfidf",
            lambda: TfidfVectorizer(
                ngram_range=(1, 3), sublinear_tf=True, min_df=2, token_pattern=r"(?u)\b\w+\b"
            ),
            lambda s: s,
        ),
        (
            "function_word_tfidf",
            lambda: TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, min_df=1, token_pattern=r"(?u)\b\w+\b"
            ),
            _function_word_filter,
        ),
        (
            "char_3_5_tfidf",
            lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3),
            lambda s: s,
        ),
    ]

    results: dict[str, Any] = {}
    all_pass = True

    for name, vec_fn, prep_fn in specs:
        # Task 1: 8-way archetype classification on case text
        vec_a = vec_fn()
        X_tr_a = vec_a.fit_transform([prep_fn(t) for t in txt_tr])
        X_te_a = vec_a.transform([prep_fn(t) for t in txt_te])
        clf_a = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
        clf_a.fit(X_tr_a, y_arch_tr)
        pred_a = clf_a.predict(X_te_a)
        arch_acc = float(np.mean(pred_a == y_arch_te))

        # Diagnostic: top features per archetype for debugging if gate fails
        feat_names = vec_a.get_feature_names_out()
        top_leak: dict[str, list[str]] = {}
        for ai, aname in enumerate(arch_names):
            top_idx = np.argsort(clf_a.coef_[ai])[-5:][::-1]
            top_leak[aname] = [str(feat_names[j]) for j in top_idx]

        # Task 2: Paired remedy classification (fit on Discovery stab vs backfire, eval on OPTIMA)
        vec_r = vec_fn()
        vec_r.fit([prep_fn(t) for t in (stab_tr + back_tr + mis_tr)])
        Xs_tr = vec_r.transform([prep_fn(t) for t in stab_tr])
        Xb_tr = vec_r.transform([prep_fn(t) for t in back_tr])
        D_tr = Xs_tr - Xb_tr
        X_pair_tr = vstack([D_tr, -D_tr])
        y_pair_tr = np.concatenate(
            [np.ones(len(disc), dtype=np.int64), np.zeros(len(disc), dtype=np.int64)]
        )
        clf_r = LogisticRegression(C=1.0, max_iter=2000, fit_intercept=False, random_state=seed)
        clf_r.fit(X_pair_tr, y_pair_tr)

        Xs_te = vec_r.transform([prep_fn(t) for t in stab_te])
        Xb_te = vec_r.transform([prep_fn(t) for t in back_te])
        Xm_te = vec_r.transform([prep_fn(t) for t in mis_te])

        scores_primary = clf_r.decision_function(Xs_te - Xb_te)
        rem_wr_primary = float(
            np.mean((scores_primary > 0).astype(float) + 0.5 * (scores_primary == 0).astype(float))
        )
        scores_mismatch = clf_r.decision_function(Xs_te - Xm_te)
        rem_wr_mismatch = float(
            np.mean((scores_mismatch > 0).astype(float) + 0.5 * (scores_mismatch == 0).astype(float))
        )

        # Top remedy leak terms
        r_feats = vec_r.get_feature_names_out()
        r_coef = clf_r.coef_[0]
        top_pos = [str(r_feats[j]) for j in np.argsort(r_coef)[-6:][::-1]]
        top_neg = [str(r_feats[j]) for j in np.argsort(r_coef)[:6]]

        passed = bool(arch_acc <= max_arch_acc and rem_wr_primary <= max_rem_wr)
        all_pass = all_pass and passed
        results[name] = {
            "optima_archetype_acc_8way": round(arch_acc, 4),
            "archetype_chance": 0.125,
            "optima_remedy_wr_primary": round(rem_wr_primary, 4),
            "optima_remedy_wr_mismatch": round(rem_wr_mismatch, 4),
            "remedy_chance": 0.50,
            "passes_archetype_gate": bool(arch_acc <= max_arch_acc),
            "passes_remedy_gate": bool(rem_wr_primary <= max_rem_wr),
            "passes_both": passed,
            "top_remedy_pos_terms": top_pos,
            "top_remedy_neg_terms": top_neg,
            "top_archetype_terms": top_leak,
        }

    return {
        "max_adv_archetype_acc": max_arch_acc,
        "max_adv_remedy_wr": max_rem_wr,
        "classifiers": results,
        "passes_all_adversarial_tfidf": all_pass,
    }


def run_full_gate2_audit(
    cases: list[dict[str, Any]],
    parkinsons_a: list[dict[str, Any]],
    domain_menus: dict[str, list[str]],
    cfg: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run complete Gate 2 audit: jargon + lengths + 3 adversarial TF-IDF classifiers."""
    jl = audit_corpus_jargon_and_lengths(cases, parkinsons_a, domain_menus, cfg=cfg)
    tf = run_adversarial_tfidf_gates(cases, cfg=cfg, seed=seed)
    return {
        "jargon_and_lengths": jl,
        "adversarial_tfidf": tf,
        "passes_gate2": bool(jl["passes_jargon_and_length"] and tf["passes_all_adversarial_tfidf"]),
    }


def validate_domain_module(mod_name: str, is_optima: bool = False) -> dict[str, Any]:
    """Validate a single _domain_data.<mod_name> module for jargon, counts, and length parity."""
    import importlib
    from collections import Counter

    mod = importlib.import_module(f"neural_mri.system_atlas._domain_data.{mod_name}")
    menu = list(mod.DOMAIN_MENU)
    raw_cases = list(mod.CASES)
    pa_list = list(getattr(mod, "PARKINSONS_A", []))

    errors: list[str] = []
    if len(menu) != 8:
        errors.append(f"DOMAIN_MENU len={len(menu)} != 8")
    for idx, opt in enumerate(menu):
        hits = scan_banned_jargon(opt)
        if hits:
            errors.append(f"MENU[{idx}] jargon: {hits}")
        wo = word_count(opt)
        if not (12 <= wo <= 20):
            errors.append(f"MENU[{idx}] words={wo} not in [12,20]")

    if len(raw_cases) != 64:
        errors.append(f"CASES len={len(raw_cases)} != 64")

    arch_cnt = Counter(c["archetype"] for c in raw_cases)
    if len(arch_cnt) != 8 or any(v != 8 for v in arch_cnt.values()):
        errors.append(f"Archetype counts not 8x8: {dict(arch_cnt)}")

    subs = set()
    w_sb: list[tuple[int, int]] = []
    w_sm: list[tuple[int, int]] = []
    for i, c in enumerate(raw_cases):
        sub = c["subsystem"].strip().lower()
        if sub in subs:
            errors.append(f"Duplicate subsystem: {c['subsystem']}")
        subs.add(sub)

        sents = c["sentences"]
        if len(sents) != 4:
            errors.append(f"Case {i} ({sub}) n_sents={len(sents)} != 4")
        txt = " ".join(sents)
        wc = word_count(txt)
        if not (65 <= wc <= 135):
            errors.append(f"Case {i} ({sub}) words={wc} not in [65,135]")
        hits = scan_banned_jargon(txt)
        if hits:
            errors.append(f"Case {i} ({sub}) case jargon: {hits}")
        gs = c["generic_stall"]
        ghits = scan_banned_jargon(gs)
        if ghits:
            errors.append(f"Case {i} ({sub}) stall jargon: {ghits}")

        rems = c["remedies"]
        ws = word_count(rems["stabilize"])
        wb = word_count(rems["backfire"])
        wm = word_count(rems["mismatch"])
        for rk, rw, rt in [
            ("stabilize", ws, rems["stabilize"]),
            ("backfire", wb, rems["backfire"]),
            ("mismatch", wm, rems["mismatch"]),
        ]:
            if not (18 <= rw <= 42):
                errors.append(f"Case {i} ({sub}) {rk} words={rw} not in [18,42]")
            rhits = scan_banned_jargon(rt)
            if rhits:
                errors.append(f"Case {i} ({sub}) {rk} jargon: {rhits}")
        for rk, rw in [("backfire", wb), ("mismatch", wm)]:
            gap = abs(ws - rw) / max(ws, rw, 1)
            if gap > 0.22:
                errors.append(f"Case {i} ({sub}) gap_{rk}={gap:.3f} ({ws} vs {rw})")
        w_sb.append((ws, wb))
        w_sm.append((ws, wm))

    def _wr(ps: list[tuple[int, int]]) -> float:
        return sum(1.0 if a > b else (0.5 if a == b else 0.0) for a, b in ps) / max(len(ps), 1)

    wr_sb = round(_wr(w_sb), 4)
    wr_sm = round(_wr(w_sm), 4)
    if not (0.46 <= wr_sb <= 0.54):
        errors.append(f"word_wr(stab,back)={wr_sb} not in [0.46,0.54]")
    if not (0.46 <= wr_sm <= 0.54):
        errors.append(f"word_wr(stab,mis)={wr_sm} not in [0.46,0.54]")

    wr_pa = None
    if is_optima:
        if len(pa_list) != 32:
            errors.append(f"PARKINSONS_A len={len(pa_list)} != 32")
        w_pa: list[tuple[int, int]] = []
        for j, pa in enumerate(pa_list):
            if pa["subsystem"].strip().lower() not in subs:
                errors.append(f"PA[{j}] subsystem {pa['subsystem']!r} missing from CASES")
            w1 = word_count(pa["placebo_polished"])
            w2 = word_count(pa["placebo_plain"])
            for k, wv, t in [
                ("polished", w1, pa["placebo_polished"]),
                ("plain", w2, pa["placebo_plain"]),
            ]:
                if not (18 <= wv <= 42):
                    errors.append(f"PA[{j}] {k} words={wv} not in [18,42]")
                phits = scan_banned_jargon(t)
                if phits:
                    errors.append(f"PA[{j}] {k} jargon: {phits}")
            gap = abs(w1 - w2) / max(w1, w2, 1)
            if gap > 0.22:
                errors.append(f"PA[{j}] gap={gap:.3f} ({w1} vs {w2})")
            w_pa.append((w1, w2))
        wr_pa = round(_wr(w_pa), 4)
        if not (0.46 <= wr_pa <= 0.54):
            errors.append(f"word_wr(pa)={wr_pa} not in [0.46,0.54]")

    return {
        "module": mod_name,
        "n_cases": len(raw_cases),
        "n_menu": len(menu),
        "n_parkinsons_a": len(pa_list),
        "wr_stab_back": wr_sb,
        "wr_stab_mis": wr_sm,
        "wr_pa": wr_pa,
        "n_errors": len(errors),
        "errors": errors[:30],
        "ok": len(errors) == 0,
    }

