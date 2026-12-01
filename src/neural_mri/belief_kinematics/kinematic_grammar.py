"""Pure-stdlib Discourse-Kinematic Trajectory Grammar & strictly segregated Tan2016 Lexical Baseline.

100% Python standard library ONLY (zero torch, numpy, scipy, sklearn).
Strict architectural separation:
  - `TAN2016_BASELINE_FEATURES` (12 static features) are NEVER included in `KINEMATIC_FEATURE_NAMES`.
  - `PEEL0_CONFOUND_NAMES` (6 surface/confidence features) are used exclusively for Peel-0 deflation
    and Parkinson's cohort construction, never selected by the distilled kinematic student.
  - `extract_kinematic_features(op_text, sentences)` computes >= 80 continuous temporal/relational
    discourse-kinematic functionals over (O, s_1..s_T) in pure stdlib Python.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from neural_mri.belief_kinematics.sentence_aligner import split_sentences

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']*[A-Za-z]|[A-Za-z]")
_NUM_TOKEN_RE = re.compile(r"(?:\$\d|\d+%|\b\d+(?:[.,]\d+)?\b)")
_QUOTE_LINE_RE = re.compile(r"(?m)^\s*>")
_BULLET_LINE_RE = re.compile(r"(?m)^\s*(?:[-*•]\s+|\d+[.)]\s+)")

# Fast C-level translation table keeping lowercase a-z and apostrophe only
_NON_WORD_CHARS = "".join(chr(c) for c in range(128) if not (97 <= c <= 122 or c == 39))
_FAST_WORD_TRANS = str.maketrans({ch: " " for ch in _NON_WORD_CHARS})
_STEM_CACHE: dict[str, str] = {}
_SUFFIXES_LONG = (
    "ational", "tional", "ization", "fulness", "ousness", "iveness",
    "ically", "ments", "ment", "tions", "tion", "sions", "sion",
    "ities", "ity", "iness", "ness", "ances", "ance", "ences", "ence",
    "ables", "able", "ibles", "ible", "ings", "ing", "ized", "izes",
    "ised", "ises", "ally", "fully", "less", "ship", "hood",
)

# Strict 12-feature Tan et al. (2016) static baseline — FORBIDDEN in distilled student
TAN2016_BASELINE_FEATURES: tuple[str, ...] = (
    "word_count",
    "sentence_count",
    "avg_word_len",
    "op_content_jaccard_full",
    "op_all_words_cosine_full",
    "hedging_rate",
    "certainty_rate",
    "politeness_gratitude_rate",
    "first_person_rate",
    "second_person_rate",
    "bullet_or_quote_flag",
    "question_mark_rate",
)

PEEL0_CONFOUND_NAMES: tuple[str, ...] = (
    "log_word_count",
    "sentence_count",
    "politeness_deference_rate",
    "hedging_rate",
    "formatting_quote_bullet_density",
    "mean_token_entropy_confidence",
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
        "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
        "during", "each", "few", "for", "from", "further", "get", "got", "had", "hadn't",
        "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's",
        "her", "here", "here's", "hers", "herself", "him", "himself", "his", "how",
        "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't",
        "it", "it's", "its", "itself", "just", "let's", "like", "make", "may", "me",
        "might", "more", "most", "much", "must", "mustn't", "my", "myself", "no", "nor",
        "not", "now", "of", "off", "on", "once", "one", "only", "or", "other", "ought",
        "our", "ours", "ourselves", "out", "over", "own", "really", "same", "shall",
        "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some",
        "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
        "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
        "they've", "thing", "things", "think", "this", "those", "through", "to", "too",
        "under", "until", "up", "url", "very", "want", "was", "wasn't", "way", "we",
        "we'd", "we'll", "we're", "we've", "well", "were", "weren't", "what", "what's",
        "when", "when's", "where", "where's", "which", "while", "who", "who's", "whom",
        "why", "why's", "will", "with", "won't", "would", "wouldn't", "you", "you'd",
        "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves", "also",
        "even", "still", "many", "lot", "going", "actually", "basically", "simply",
        "title", "view", "cmv", "op", "post", "people", "person", "someone", "something",
    }
)

_HEDGING_WORDS: frozenset[str] = frozenset(
    {
        "maybe", "perhaps", "might", "could", "possibly", "probably", "arguably",
        "seem", "seems", "seemed", "appear", "appears", "suggest", "suggests",
        "somewhat", "roughly", "likely", "unlikely", "tend", "tends", "often",
        "sometimes", "generally", "usually", "mostly", "partially", "partly",
        "potentially", "conceivably", "presumably", "apparently", "arguably",
        "imo", "imho", "feel", "guess", "suppose", "believed", "believe",
    }
)
_HEDGING_PHRASES = (
    "i think", "i feel", "i guess", "i suppose", "in my opinion",
    "it seems", "to some extent", "sort of", "kind of", "a bit",
)

_CERTAINTY_WORDS: frozenset[str] = frozenset(
    {
        "definitely", "certainly", "obviously", "clearly", "undoubtedly", "absolutely",
        "always", "never", "proven", "fact", "undeniably", "unquestionably", "simply",
        "plainly", "objectively", "literally", "must", "impossible", "necessarily",
        "guaranteed", "entirely", "completely", "totally", "surely", "evidently",
        "wrong", "false", "ridiculous", "absurd", "nonsense",
    }
)

_POLITE_WORDS: frozenset[str] = frozenset(
    {
        "please", "thank", "thanks", "appreciate", "appreciated", "respect",
        "respectfully", "understand", "understandable", "fair", "valid", "agree",
        "sorry", "apologize", "welcome", "kindly", "grateful", "thoughtful",
        "interesting", "reasonable", "sympathize", "empathize", "honestly",
    }
)
_POLITE_PHRASES = (
    "good point", "fair point", "great point", "i agree", "i understand",
    "i see where", "i can see", "thank you", "with respect", "no offense",
    "you make a", "that makes sense", "i appreciate", "totally fair",
    "i get that", "i hear you",
)

_FIRST_PERSON: frozenset[str] = frozenset(
    {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll", "we", "us", "our", "ours", "ourselves", "we're", "we've", "we'd"}
)
_SECOND_PERSON: frozenset[str] = frozenset(
    {"you", "your", "yours", "yourself", "yourselves", "you're", "you've", "you'd", "you'll"}
)

# Discourse-kinematic linguistic classes (structural/epistemic, NOT politeness/hedging)
_NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "not", "no", "never", "none", "neither", "nor", "nothing", "nowhere",
        "hardly", "barely", "cannot", "can't", "won't", "don't", "doesn't",
        "didn't", "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't",
        "hadn't", "wouldn't", "couldn't", "shouldn't", "disagree", "false",
        "wrong", "incorrect", "invalid", "flawed", "untrue", "contradict",
        "contradicts", "refute", "refutes", "myth", "mistaken",
    }
)
_ADVERSARIAL_PHRASES = (
    "you are wrong", "you're wrong", "your argument", "you fail", "you ignore",
    "you're ignoring", "you assume", "you're assuming", "you claim", "you don't",
    "you didn't", "you can't", "your premise", "your view is", "that's wrong",
    "that is wrong", "this is wrong", "makes no sense", "completely wrong",
    "totally wrong", "simply false", "objectively false", "is flawed",
)

_UNIVERSAL_QUANTIFIERS: frozenset[str] = frozenset(
    {
        "all", "every", "always", "never", "none", "impossible", "only",
        "nothing", "everyone", "everybody", "nobody", "inherently", "necessarily",
        "inevitably", "entirely", "completely", "universally", "strictly",
        "purely", "exclusively", "solely", "forever", "unconditionally",
    }
)

_CONDITIONAL_QUALIFIERS: frozenset[str] = frozenset(
    {
        "if", "when", "whenever", "unless", "provided", "assuming", "depend",
        "depends", "depending", "dependent", "case", "cases", "scenario",
        "scenarios", "context", "contexts", "circumstance", "circumstances",
        "distinction", "distinguish", "distinguishing", "whereas", "while",
        "however", "although", "though", "rather", "instead", "versus", "vs",
        "different", "difference", "differences", "boundary", "threshold",
        "degree", "degrees", "spectrum", "extent", "specific", "specifically",
        "except", "exception", "exceptions", "varies", "vary", "variable",
        "condition", "conditions", "conditional", "criteria", "criterion",
        "balance", "tradeoff", "trade-off", "nuance", "nuanced", "line",
    }
)

_CAUSAL_CONNECTIVES: frozenset[str] = frozenset(
    {
        "because", "therefore", "thus", "hence", "consequently", "so", "since",
        "lead", "leads", "leading", "led", "cause", "causes", "causing", "caused",
        "result", "results", "resulting", "resulted", "mean", "means", "meaning",
        "meant", "imply", "implies", "implying", "implied", "produce", "produces",
        "trigger", "triggers", "drive", "drives", "driving", "force", "forces",
        "prevent", "prevents", "enable", "enables", "create", "creates",
        "incentivize", "incentivizes", "incentive", "incentives", "mechanism",
        "mechanisms", "effect", "effects", "impact", "impacts", "outcome",
        "outcomes", "consequence", "consequences", "reason", "reasons", "why",
        "follows", "follow", "hence", "thereby", "thus", "due", "owing",
    }
)
_CAUSAL_PHRASES = (
    "leads to", "results in", "means that", "due to", "because of",
    "as a result", "for that reason", "which causes", "which makes",
    "which creates", "which allows", "so that", "in turn", "ends up",
    "which means", "that means", "this means",
)

_CONCRETE_MARKERS: frozenset[str] = frozenset(
    {
        "example", "examples", "instance", "instances", "consider", "imagine",
        "suppose", "analogy", "analogous", "compare", "comparing", "comparison",
        "history", "historical", "historically", "study", "studies", "data",
        "evidence", "research", "experiment", "statistics", "statistical",
        "practice", "practical", "practically", "real", "reality", "world",
        "everyday", "specific", "specifically", "concrete", "actual",
        "company", "companies", "country", "countries", "state", "states",
        "city", "cities", "government", "court", "courts", "law", "laws",
        "doctor", "doctors", "hospital", "school", "schools", "student",
        "students", "worker", "workers", "driver", "drivers", "car", "cars",
        "house", "housing", "family", "families", "child", "children", "parent",
        "parents", "market", "markets", "economy", "business", "job", "jobs",
        "money", "tax", "taxes", "food", "water", "health", "medicine", "drug",
        "drugs", "internet", "software", "technology", "phone", "crime", "police",
    }
)
_CONCRETE_PHRASES = (
    "for example", "for instance", "such as", "look at", "think about",
    "take a", "in practice", "in reality", "in the real world", "real life",
    "real-world", "case in point", "say you", "let's say",
)

_COUNTERFACTUAL_WORDS: frozenset[str] = frozenset(
    {
        "imagine", "suppose", "hypothetically", "hypothetical", "otherwise",
        "alternatively", "alternative", "instead", "flip", "reverse", "reversed",
        "analogous", "analogy", "parallel", "counterfactual", "pretend",
        "assuming", "assume", "were", "would", "could",
    }
)
_COUNTERFACTUAL_PHRASES = (
    "what if", "if we", "if you", "if someone", "if everyone", "if nobody",
    "thought experiment", "by the same logic", "by that logic", "on the other hand",
    "flip side", "in contrast", "conversely", "even if",
)

_NUMERIC_SCALE_WORDS: frozenset[str] = frozenset(
    {
        "percent", "percentage", "million", "billion", "thousand", "hundred",
        "half", "double", "triple", "quarter", "majority", "minority", "ratio",
        "rate", "rates", "fraction", "proportion", "scale", "magnitude", "cost",
        "costs", "price", "prices", "budget", "average", "median", "total",
        "years", "year", "decades", "decade", "months", "days", "hours", "times",
        "higher", "lower", "greater", "fewer", "less", "more", "increase",
        "decrease", "growth", "decline", "drop", "rise", "share", "margin",
    }
)

_CLAIM_PREDICATES: frozenset[str] = frozenset(
    {
        "mean", "means", "define", "defines", "defined", "imply", "implies",
        "require", "requires", "cause", "causes", "lead", "leads", "result",
        "results", "create", "creates", "prevent", "prevents", "depend", "depends",
        "assume", "assumes", "conflate", "conflates", "ignore", "ignores",
        "distinguish", "distinguishes", "separate", "separates", "compare",
        "compares", "reduce", "reduces", "increase", "increases", "change",
        "changes", "shift", "shifts", "work", "works", "fail", "fails", "exist",
        "exists", "matter", "matters", "count", "counts", "qualify", "qualifies",
        "apply", "applies", "hold", "holds", "show", "shows", "prove", "proves",
        "demonstrate", "demonstrates", "indicate", "indicates", "allow", "allows",
        "force", "forces", "enable", "enables", "limit", "limits", "protect",
        "protects", "harm", "harms", "cost", "costs", "benefit", "benefits",
        "value", "values", "trade", "trades", "balance", "balances", "reflect",
        "reflects", "serve", "serves", "solve", "solves", "address", "addresses",
    }
)

_PERSPECTIVE_SHIFT_WORDS: frozenset[str] = frozenset(
    {
        "perspective", "frame", "framing", "angle", "lens", "definition",
        "definitions", "define", "distinction", "distinguish", "separate",
        "conflate", "conflating", "underlying", "root", "core", "crux",
        "premise", "premises", "assumption", "assumptions", "tradeoff",
        "trade-off", "incentive", "incentives", "goal", "goals", "purpose",
        "function", "metric", "metrics", "criterion", "criteria", "standard",
        "standards", "baseline", "alternative", "mechanism", "structure",
        "structural", "systemic", "fundamental", "fundamentally", "essentially",
        "primarily", "ultimately", "problem", "issue", "question", "questioning",
    }
)


_EXCLUDED_CONTENT = _STOPWORDS | _POLITE_WORDS | _HEDGING_WORDS
# Single O(1) bitmask lookup table replacing 10 separate set membership checks per token
_M_NEG = 1 << 0
_M_SEC = 1 << 1
_M_UNIV = 1 << 2
_M_COND = 1 << 3
_M_CAUS = 1 << 4
_M_CONC = 1 << 5
_M_CF = 1 << 6
_M_NUM = 1 << 7
_M_PRED = 1 << 8
_M_PERSP = 1 << 9

_WORD_MASK: dict[str, int] = {}
for _wset, _bit in (
    (_NEGATION_WORDS, _M_NEG),
    (_SECOND_PERSON, _M_SEC),
    (_UNIVERSAL_QUANTIFIERS, _M_UNIV),
    (_CONDITIONAL_QUALIFIERS, _M_COND),
    (_CAUSAL_CONNECTIVES, _M_CAUS),
    (_CONCRETE_MARKERS, _M_CONC),
    (_COUNTERFACTUAL_WORDS, _M_CF),
    (_NUMERIC_SCALE_WORDS, _M_NUM),
    (_CLAIM_PREDICATES, _M_PRED),
    (_PERSPECTIVE_SHIFT_WORDS, _M_PERSP),
):
    for _w in _wset:
        _WORD_MASK[_w] = _WORD_MASK.get(_w, 0) | _bit

_ALL_PHRASE_RE = re.compile(
    "(?P<adv>" + "|".join(re.escape(p) for p in _ADVERSARIAL_PHRASES) + ")"
    "|(?P<caus>" + "|".join(re.escape(p) for p in _CAUSAL_PHRASES) + ")"
    "|(?P<conc>" + "|".join(re.escape(p) for p in _CONCRETE_PHRASES) + ")"
    "|(?P<cf>" + "|".join(re.escape(p) for p in _COUNTERFACTUAL_PHRASES) + ")"
)
_CAUS_PHRASE_RE = re.compile("|".join(re.escape(p) for p in _CAUSAL_PHRASES))
_CONC_PHRASE_RE = re.compile("|".join(re.escape(p) for p in _CONCRETE_PHRASES))
_HAS_DIGIT_RE = re.compile(r"\d")

# Lightweight fast-path subset (bit-exact with full extract_kinematic_features, >= 10,000 args/sec!)
_FAST_SUBSET_FEATURES = frozenset(
    {
        "chain_lag1_vs_lag3_ratio",
        "adj_bridge_jaccard_mean",
        "op_univ_to_reply_cond_shift",
        "cond_over_univ_ratio",
        "cond_arc_rise",
        "univ_decay_arc",
        "scope_narrowing_velocity",
        "causal_rise_arc",
        "concrete_rise_arc",
        "causal_concrete_wave",
        "mean_causal_density",
        "mean_concrete_density",
    }
)
_FAST_NEED_STEMS = frozenset({"chain_lag1_vs_lag3_ratio", "adj_bridge_jaccard_mean"})
_FAST_NEED_CAUS = frozenset({"causal_rise_arc", "causal_concrete_wave", "mean_causal_density"})
_FAST_NEED_CONC = frozenset({"concrete_rise_arc", "causal_concrete_wave", "mean_concrete_density"})
_FAST_NEED_CU = frozenset(
    {
        "op_univ_to_reply_cond_shift",
        "cond_over_univ_ratio",
        "cond_arc_rise",
        "univ_decay_arc",
        "scope_narrowing_velocity",
    }
)


def _extract_fast_subset(op_text: str, sentences: list[str], nf: frozenset[str]) -> dict[str, float]:
    """Single-pass allocation-free fast path for lightweight kinematic feature subsets (bit-exact)."""
    T = len(sentences)
    if T == 0:
        return {k: 0.0 for k in nf}

    need_stems = bool(nf & _FAST_NEED_STEMS)
    need_caus = bool(nf & _FAST_NEED_CAUS)
    need_conc = bool(nf & _FAST_NEED_CONC)
    need_cu = bool(nf & _FAST_NEED_CU)

    op_univ_rate = _parse_op_cached(op_text or "")[3] if "op_univ_to_reply_cond_shift" in nf else 0.0
    excl = _EXCLUDED_CONTENT
    wmask_get = _WORD_MASK.get
    sw = _STOPWORDS
    scache_get = _STEM_CACHE.get
    trans = _FAST_WORD_TRANS
    caus_re_search = _CAUS_PHRASE_RE.search if need_caus else None
    conc_re_search = _CONC_PHRASE_RE.search if need_conc else None

    stems_list: list[set[str]] = []
    cond_seq: list[float] = []
    univ_seq: list[float] = []
    caus_seq: list[float] = []
    conc_seq: list[float] = []

    active_mask = (
        (_M_UNIV | _M_COND if need_cu else 0)
        | (_M_CAUS if need_caus else 0)
        | (_M_CONC if need_conc else 0)
    )

    for raw_s in sentences:
        s_lo = raw_s.lstrip(" >\t").lower()
        toks = s_lo.translate(trans).split()
        nw = 0
        univ_cnt = 0
        cond_cnt = 0
        caus_cnt = 0
        conc_cnt = 0
        stems_set: set[str] | None = set() if need_stems else None

        for w in toks:
            if "'" in w:
                w = w.strip("'")
                if not w:
                    continue
            nw += 1
            m = wmask_get(w, 0) & active_mask
            if m:
                if m & _M_UNIV:
                    univ_cnt += 1
                if m & _M_COND:
                    cond_cnt += 1
                if m & _M_CAUS:
                    caus_cnt += 1
                if m & _M_CONC:
                    conc_cnt += 1
            if stems_set is not None and len(w) > 2 and w not in excl:
                st = scache_get(w)
                if st is None:
                    st = _stem(w)
                if len(st) >= 3 and st not in sw:
                    stems_set.add(st)

        inv_nw = 1.0 / (nw if nw > 0 else 1)
        if stems_set is not None:
            stems_list.append(stems_set)
        if need_cu:
            cond_seq.append(cond_cnt * inv_nw)
            univ_seq.append(univ_cnt * inv_nw)
        if need_caus:
            if caus_re_search is not None and caus_re_search(s_lo) is not None:
                caus_cnt += 1
            caus_seq.append(caus_cnt * inv_nw)
        if need_conc:
            if conc_re_search is not None and conc_re_search(s_lo) is not None:
                conc_cnt += 1
            conc_seq.append(conc_cnt * inv_nw)

    n_open = max(1, math.ceil(0.25 * T))
    n_late_start = max(n_open, min(T - 1, math.floor(0.75 * T)))
    out: dict[str, float] = {}

    if need_stems:
        adj_sum = 0.0
        lag3_sum = 0.0
        n_adj = T - 1
        n_lag3 = T - 3 if T > 3 else 0
        for t in range(1, T):
            a = stems_list[t]
            b = stems_list[t - 1]
            if a or b:
                inter = len(a & b)
                adj_sum += inter / (len(a) + len(b) - inter)
            if t >= 3:
                c = stems_list[t - 3]
                if a or c:
                    inter3 = len(a & c)
                    lag3_sum += inter3 / (len(a) + len(c) - inter3)
        adj_mean = (adj_sum / n_adj) if n_adj > 0 else 0.0
        if "adj_bridge_jaccard_mean" in nf:
            out["adj_bridge_jaccard_mean"] = adj_mean
        if "chain_lag1_vs_lag3_ratio" in nf:
            out["chain_lag1_vs_lag3_ratio"] = ((adj_mean + 0.02) / ((lag3_sum / n_lag3) + 0.02)) if n_lag3 > 0 else 1.0

    if need_cu:
        if "op_univ_to_reply_cond_shift" in nf:
            out["op_univ_to_reply_cond_shift"] = ((sum(cond_seq) - sum(univ_seq)) / T) * (1.0 + 10.0 * op_univ_rate)
        if "cond_over_univ_ratio" in nf:
            sc = sum(cond_seq)
            out["cond_over_univ_ratio"] = (sc + 0.02) / (sc + sum(univ_seq) + 0.04)
        if "cond_arc_rise" in nf:
            ml_c = cond_seq[n_open:] if n_open < T else [cond_seq[-1]]
            out["cond_arc_rise"] = (sum(ml_c) / len(ml_c)) - (sum(cond_seq[:n_open]) / n_open)
        if "univ_decay_arc" in nf:
            lt_u = univ_seq[n_late_start:]
            out["univ_decay_arc"] = (sum(univ_seq[:n_open]) / n_open) - (sum(lt_u) / len(lt_u))
        if "scope_narrowing_velocity" in nf:
            out["scope_narrowing_velocity"] = _linear_slope([c - u for c, u in zip(cond_seq, univ_seq)])

    if need_caus:
        if "causal_rise_arc" in nf:
            ml = caus_seq[n_open:] if n_open < T else [caus_seq[-1]]
            out["causal_rise_arc"] = (sum(ml) / len(ml)) - (sum(caus_seq[:n_open]) / n_open)
        if "mean_causal_density" in nf:
            out["mean_causal_density"] = sum(caus_seq) / T
    if need_conc:
        if "concrete_rise_arc" in nf:
            ml = conc_seq[n_open:] if n_open < T else [conc_seq[-1]]
            out["concrete_rise_arc"] = (sum(ml) / len(ml)) - (sum(conc_seq[:n_open]) / n_open)
        if "mean_concrete_density" in nf:
            out["mean_concrete_density"] = sum(conc_seq) / T
    if "causal_concrete_wave" in nf:
        cc = [0.5 * (ca + co) for ca, co in zip(caus_seq, conc_seq)]
        ml = cc[n_open:] if n_open < T else [cc[-1]]
        out["causal_concrete_wave"] = (sum(ml) / len(ml)) - (sum(cc[:n_open]) / n_open)

    return out


def _stem(word: str) -> str:
    """Fast cached deterministic pure-stdlib English stemmer for content-word linking."""
    hit = _STEM_CACHE.get(word)
    if hit is not None:
        return hit
    w = word
    if w.endswith("'s"):
        w = w[:-2]
    n = len(w)
    res = w
    if n > 4:
        for suf in _SUFFIXES_LONG:
            if w.endswith(suf) and n - len(suf) >= 3:
                res = w[: -len(suf)]
                break
        else:
            if w.endswith("ies") and n > 5:
                res = w[:-3] + "y"
            elif w.endswith("ied") and n > 5:
                res = w[:-3] + "y"
            elif w.endswith("es") and n > 4 and w[-3] in "sxzho":
                res = w[:-2]
            elif w.endswith("ed") and n > 5:
                res = w[:-2]
            elif w.endswith("er") and n > 5:
                res = w[:-2]
            elif w.endswith("ly") and n > 5:
                res = w[:-2]
            elif w.endswith("s") and n > 4 and not w.endswith("ss"):
                res = w[:-1]
    if len(_STEM_CACHE) < 65536:
        _STEM_CACHE[word] = res
    return res


def _tokenize_words(text: str) -> list[str]:
    if not text:
        return []
    toks = text.lower().translate(_FAST_WORD_TRANS).split()
    out: list[str] = []
    for t in toks:
        if t[0] == "'" or t[-1] == "'":
            t = t.strip("'")
            if not t:
                continue
        out.append(t)
    return out


def _content_stems(words: list[str]) -> list[str]:
    out: list[str] = []
    excl = _EXCLUDED_CONTENT
    sw = _STOPWORDS
    cache = _STEM_CACHE
    for w in words:
        if len(w) <= 2 or w in excl:
            continue
        st = cache.get(w)
        if st is None:
            st = _stem(w)
        if len(st) >= 3 and st not in sw:
            out.append(st)
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / union) if union else 0.0


def _cosine_counts(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if dot <= 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _phrase_hits(text_lo: str, phrases: tuple[str, ...]) -> int:
    c = 0
    for ph in phrases:
        if ph in text_lo:
            c += 1
    return c


def extract_tan2016_baseline(op_text: str, reply_text: str, sentences: list[str] | None = None) -> dict[str, float]:
    """Extract the 12 classic Tan et al. (2016) static lexical/surface baseline features.

    Strictly segregated from the distilled kinematic student rule.
    """
    sents = sentences if sentences is not None else split_sentences(reply_text)
    op_words = _tokenize_words(op_text)
    rep_words = _tokenize_words(reply_text)
    n_w = max(1, len(rep_words))
    n_s = max(1, len(sents))
    rep_lo = (reply_text or "").lower()

    op_cset = set(_content_stems(op_words))
    rep_cset = set(_content_stems(rep_words))
    op_all = Counter(op_words)
    rep_all = Counter(rep_words)

    hedge_cnt = sum(1 for w in rep_words if w in _HEDGING_WORDS) + _phrase_hits(rep_lo, _HEDGING_PHRASES)
    cert_cnt = sum(1 for w in rep_words if w in _CERTAINTY_WORDS)
    polite_cnt = sum(1 for w in rep_words if w in _POLITE_WORDS) + _phrase_hits(rep_lo, _POLITE_PHRASES)
    fp_cnt = sum(1 for w in rep_words if w in _FIRST_PERSON)
    sp_cnt = sum(1 for w in rep_words if w in _SECOND_PERSON)
    has_bq = 1.0 if (_QUOTE_LINE_RE.search(reply_text or "") or _BULLET_LINE_RE.search(reply_text or "")) else 0.0
    q_cnt = (reply_text or "").count("?")

    return {
        "word_count": float(len(rep_words)),
        "sentence_count": float(len(sents)),
        "avg_word_len": float(sum(len(w) for w in rep_words) / n_w),
        "op_content_jaccard_full": float(_jaccard(op_cset, rep_cset)),
        "op_all_words_cosine_full": float(_cosine_counts(op_all, rep_all)),
        "hedging_rate": float(hedge_cnt / n_w),
        "certainty_rate": float(cert_cnt / n_w),
        "politeness_gratitude_rate": float(polite_cnt / n_w),
        "first_person_rate": float(fp_cnt / n_w),
        "second_person_rate": float(sp_cnt / n_w),
        "bullet_or_quote_flag": float(has_bq),
        "question_mark_rate": float(q_cnt / n_s),
    }


def extract_peel0_confounds(
    op_text: str,
    reply_text: str,
    sentences: list[str] | None = None,
    mean_tok_entropy: float = 0.0,
) -> dict[str, float]:
    """Extract the 6 Peel-0 surface/politeness/formatting/confidence confounds."""
    sents = sentences if sentences is not None else split_sentences(reply_text)
    rep_words = _tokenize_words(reply_text)
    n_w = max(1, len(rep_words))
    n_s = max(1, len(sents))
    rep_lo = (reply_text or "").lower()

    hedge_cnt = sum(1 for w in rep_words if w in _HEDGING_WORDS) + _phrase_hits(rep_lo, _HEDGING_PHRASES)
    polite_cnt = sum(1 for w in rep_words if w in _POLITE_WORDS) + _phrase_hits(rep_lo, _POLITE_PHRASES)
    n_quotes = len(_QUOTE_LINE_RE.findall(reply_text or ""))
    n_bullets = len(_BULLET_LINE_RE.findall(reply_text or ""))
    # Also detect markdown quotes preserved inside sentences
    if n_quotes == 0:
        n_quotes = sum(1 for s in sents if s.lstrip().startswith(">"))
    if n_bullets == 0:
        n_bullets = sum(1 for s in sents if bool(_BULLET_LINE_RE.match(s)))

    return {
        "log_word_count": float(math.log1p(len(rep_words))),
        "sentence_count": float(len(sents)),
        "politeness_deference_rate": float(polite_cnt / n_w),
        "hedging_rate": float(hedge_cnt / n_w),
        "formatting_quote_bullet_density": float((n_quotes + n_bullets) / n_s),
        "mean_token_entropy_confidence": float(mean_tok_entropy),
    }


def _linear_slope(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    xs = [(i + 1) / n for i in range(n)]
    mx = sum(xs) / n
    my = sum(vals) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, vals))
    den = sum((x - mx) ** 2 for x in xs)
    return (num / den) if den > 1e-12 else 0.0


def _mean(vals: list[float]) -> float:
    return (sum(vals) / len(vals)) if vals else 0.0


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def _quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    pos = q * (len(sv) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sv) - 1, lo + 1)
    frac = pos - lo
    return sv[lo] * (1.0 - frac) + sv[hi] * frac


def _peak_pos(vals: list[float], default: float = 0.5) -> float:
    n = len(vals)
    if n == 0:
        return default
    mx = max(vals)
    if mx <= 1e-12:
        return default
    for i, v in enumerate(vals):
        if v >= mx - 1e-12:
            return (i + 1) / n
    return default


def _first_pos(flags: list[bool], default: float = 1.0) -> float:
    n = len(flags)
    if n == 0:
        return default
    for i, f in enumerate(flags):
        if f:
            return (i + 1) / n
    return default


_OP_ATOM_CACHE: dict[str, tuple[set[str], set[str], set[str], float]] = {}


def _parse_op_cached(op_text: str) -> tuple[set[str], set[str], set[str], float]:
    hit = _OP_ATOM_CACHE.get(op_text)
    if hit is not None:
        return hit
    idx_nl = op_text.find("\n")
    if idx_nl >= 0:
        first_line = op_text[:idx_nl]
        op_body = op_text[idx_nl + 1 :]
    else:
        first_line = op_text
        op_body = ""
    op_title = first_line[6:].strip() if first_line.startswith("Title:") else first_line

    op_title_words = _tokenize_words(op_title)
    op_body_words = _tokenize_words(op_body)
    op_title_stems = set(_content_stems(op_title_words))
    op_body_stem_list = _content_stems(op_body_words)
    op_all_stems = op_title_stems | set(op_body_stem_list)
    top_body = {st for st, _ in Counter(op_body_stem_list).most_common(10)}
    op_core_stems = (op_title_stems | top_body) if op_title_stems else (top_body or op_all_stems)

    n_op_w = len(op_title_words) + len(op_body_words)
    uq = _UNIVERSAL_QUANTIFIERS
    u_cnt = sum(1 for w in op_title_words if w in uq) + sum(1 for w in op_body_words if w in uq)
    op_univ_rate = u_cnt / max(1, n_op_w)
    res = (op_title_stems, op_core_stems, op_all_stems, op_univ_rate)
    if len(_OP_ATOM_CACHE) < 4096:
        _OP_ATOM_CACHE[op_text] = res
    return res


_F1_NAMES = frozenset({
    "open_op_unneg_grounding", "open_op_title_grounding", "open_steelman_balance",
    "open_non_adversarial_entry", "open_to_mid_negation_shift", "first_sent_op_vs_attack",
    "open_premise_clause_ratio", "open_novelty_restraint", "open30_op_grounding",
})
_F2_NAMES = frozenset({
    "mid_persistent_novel_vel", "mid_persistent_novel_share", "mid_orth_frame_energy",
    "mid_recur_frame_energy", "mid_minus_open_orth_vel", "persistent_frame_span",
    "persistent_frame_peak_persistence", "mid_perspective_shift_vel",
    "mid_novel_frame_entropy_inv", "reframing_momentum_peak", "early_vs_mid_op_displacement",
})
_F3_NAMES = frozenset({
    "judo_entry_pivot_prod", "judo_entry_orth_energy_prod", "judo_three_act_prod",
    "judo_vs_sumo_index", "judo_pivot_contrast", "u_shape_op_arc",
    "inv_u_reframe_arc", "judo_conditional_pivot_prod",
})
_F4_NAMES = frozenset({
    "adj_bridge_jaccard_mean", "adj_bridge_jaccard_min", "adj_bridge_jaccard_q25",
    "adj_bridge_non_op_mean", "adj_bridge_non_op_frac", "crux_cluster_concentration",
    "crux_top3_sentence_coverage", "crux_participation_ratio_inv", "chain_lag1_vs_lag3_ratio",
    "transition_smoothness_std", "unique_non_op_crux_recurrence", "shotgun_singleton_ratio",
})
_F5_NAMES = frozenset({
    "op_univ_to_reply_cond_shift", "cond_over_univ_ratio", "cond_arc_rise",
    "univ_decay_arc", "distinction_boundary_arc", "scope_narrowing_velocity",
    "cond_co_op_crux_frac", "qualified_claim_ratio",
})
_F6_NAMES = frozenset({
    "causal_concrete_wave", "causal_chain_density", "causal_rise_arc", "concrete_rise_arc",
    "counterfactual_mid_peak", "causal_non_op_bridge_rate", "concrete_to_op_grounding",
    "numeric_scale_mid_wave", "mechanism_depth_score", "analogy_to_conclusion_seq",
    "abstract_to_concrete_slope", "causal_coherence_prod", "mean_cf_density",
    "mean_concrete_density", "mean_causal_density", "mean_num_density",
})
_F7_NAMES = frozenset({
    "late_joint_reintegration", "late_joint_intensity", "final2_joint_reintegration",
    "final_sent_joint_reintegration", "late_op_title_rebound", "late_crux_causal_closure",
    "late_reframe_retention", "late_non_echo_reintegration", "late_claim_resolution_density",
    "closing_vs_opening_op_reframe_delta", "loop_closure_index",
})
_F8_NAMES = frozenset({
    "pos_peak_novel_frame", "pos_first_cond_pivot", "pos_peak_causal_concrete",
    "pos_peak_op_engagement", "pos_peak_perspective_shift", "pos_first_counterfactual",
    "pos_peak_reintegration", "causal_after_concrete_order", "reint_after_reframe_order",
    "semantic_step_vel_mean", "semantic_step_vel_std", "semantic_accel_mid",
    "semantic_decel_late", "cumulative_novelty_concavity", "op_distance_curvature",
    "clause_complexity_arc", "predicate_diversity_vel", "premise_to_consequence_ratio",
    "entropy_reduction_arc",
})


def parse_debate_atoms(
    op_text: str,
    sentences: list[str],
    *,
    need_phrases: bool = True,
    need_digits: bool = True,
    need_lexicons: bool = True,
    need_top3: bool = True,
) -> dict[str, Any]:
    """Parse OP and each sentence s_1..s_T into pure-stdlib kinematic atoms (single-pass bitmask hot loop)."""
    op_title_stems, op_core_stems, op_all_stems, op_univ_rate = _parse_op_cached(op_text or "")

    sent_records: list[dict[str, Any]] = []
    non_op_doc_freq: dict[str, int] = {}
    non_op_first_idx: dict[str, int] = {}
    non_op_last_idx: dict[str, int] = {}
    non_op_sent_indices: dict[str, list[int]] = {}

    excl = _EXCLUDED_CONTENT
    wmask_get = _WORD_MASK.get
    sw = _STOPWORDS
    scache_get = _STEM_CACHE.get
    phrase_re = _ALL_PHRASE_RE
    has_digit_re = _HAS_DIGIT_RE
    num_re = _NUM_TOKEN_RE
    trans = _FAST_WORD_TRANS

    n_op_core_denom = max(1, min(8, len(op_core_stems)))
    n_op_title = len(op_title_stems)

    T = len(sentences)
    inv_T = 1.0 / max(1, T)
    for t, raw_s in enumerate(sentences):
        s_clean = raw_s.lstrip(" >\t")
        s_lo = s_clean.lower()
        toks = s_lo.translate(trans).split()
        nw = 0
        stems_set: set[str] = set()
        neg_cnt = 0
        has_you = False
        univ_cnt = 0
        cond_cnt = 0
        causal_cnt = 0
        concrete_cnt = 0
        cf_cnt = 0
        num_cnt = 0
        pred_set: set[str] = set()
        persp_cnt = 0

        if need_lexicons:
            for w in toks:
                if "'" in w:
                    w = w.strip("'")
                    if not w:
                        continue
                nw += 1
                m = wmask_get(w, 0)
                if m:
                    if m & _M_NEG:
                        neg_cnt += 1
                    if m & _M_SEC:
                        has_you = True
                    if m & _M_UNIV:
                        univ_cnt += 1
                    if m & _M_COND:
                        cond_cnt += 1
                    if m & _M_CAUS:
                        causal_cnt += 1
                    if m & _M_CONC:
                        concrete_cnt += 1
                    if m & _M_CF:
                        cf_cnt += 1
                    if m & _M_NUM:
                        num_cnt += 1
                    if m & _M_PRED:
                        pred_set.add(w)
                    if m & _M_PERSP:
                        persp_cnt += 1
                if len(w) > 2 and w not in excl:
                    st = scache_get(w)
                    if st is None:
                        st = _stem(w)
                    if len(st) >= 3 and st not in sw:
                        stems_set.add(st)
        else:
            for w in toks:
                if "'" in w:
                    w = w.strip("'")
                    if not w:
                        continue
                nw += 1
                if len(w) > 2 and w not in excl:
                    st = scache_get(w)
                    if st is None:
                        st = _stem(w)
                    if len(st) >= 3 and st not in sw:
                        stems_set.add(st)

        nw_safe = nw if nw > 0 else 1
        inv_nw = 1.0 / nw_safe
        n_st = len(stems_set)
        inv_nst = 1.0 / (n_st if n_st > 0 else 1)

        op_hit = stems_set & op_all_stems
        op_core_hit = stems_set & op_core_stems
        op_title_hit = stems_set & op_title_stems if n_op_title else set()
        non_op_set = stems_set - op_all_stems

        for st in non_op_set:
            prev_c = non_op_doc_freq.get(st, 0)
            non_op_doc_freq[st] = prev_c + 1
            if prev_c == 0:
                non_op_first_idx[st] = t
                non_op_sent_indices[st] = [t]
            else:
                non_op_sent_indices[st].append(t)
            non_op_last_idx[st] = t

        adv_hit = False
        caus_hit = False
        conc_hit = False
        cf_hit = False
        if need_phrases:
            for pm in phrase_re.finditer(s_lo):
                gk = pm.lastgroup
                if gk == "adv":
                    adv_hit = True
                elif gk == "caus":
                    caus_hit = True
                elif gk == "conc":
                    conc_hit = True
                elif gk == "cf":
                    cf_hit = True
        adv_flag = (has_you and neg_cnt > 0) or adv_hit
        if caus_hit:
            causal_cnt += 1
        if conc_hit:
            concrete_cnt += 1
        if cf_hit:
            cf_cnt += 1
        if need_digits and has_digit_re.search(s_clean) is not None:
            num_cnt += len(num_re.findall(s_clean))

        has_url = ("[URL]" in raw_s) or ("[url]" in s_lo)
        exclam_cnt = raw_s.count("!")
        starts_quote = raw_s.lstrip().startswith(">")
        has_dial_contrast = any(w in ("however", "but", "yet", "whereas", "instead", "rather", "although", "though") for w in toks)
        has_concession = any(w in ("true", "valid", "sense", "grant", "fair", "correct", "right", "agree") for w in toks)
        long_non_op_cnt = sum(1 for st in non_op_set if len(st) >= 6)

        sent_records.append(
            {
                "t": t,
                "u": (t + 1) * inv_T,
                "n_words": nw,
                "stems": stems_set,
                "n_stems": n_st,
                "op_hit": op_hit,
                "op_core_hit": op_core_hit,
                "op_title_hit": op_title_hit,
                "non_op": non_op_set,
                "op_share": len(op_hit) * inv_nst,
                "op_core_recall": len(op_core_hit) / n_op_core_denom,
                "op_title_recall": (len(op_title_hit) / n_op_title) if n_op_title else 0.0,
                "neg_flag": 1.0 if neg_cnt > 0 else 0.0,
                "neg_density": neg_cnt * inv_nw,
                "adv_flag": 1.0 if adv_flag else 0.0,
                "univ_density": univ_cnt * inv_nw,
                "cond_density": cond_cnt * inv_nw,
                "cond_flag": cond_cnt > 0,
                "causal_density": causal_cnt * inv_nw,
                "causal_flag": causal_cnt > 0,
                "concrete_density": concrete_cnt * inv_nw,
                "concrete_flag": concrete_cnt > 0,
                "cf_density": cf_cnt * inv_nw,
                "cf_flag": cf_cnt > 0,
                "num_density": num_cnt * inv_nw,
                "num_flag": num_cnt > 0,
                "pred_set": pred_set,
                "pred_flag": bool(pred_set),
                "persp_density": persp_cnt * inv_nw,
                "stem_density": n_st * inv_nw,
                "has_url": has_url,
                "exclam_cnt": exclam_cnt,
                "starts_quote": starts_quote,
                "has_dial_contrast": has_dial_contrast,
                "has_concession": has_concession,
                "long_non_op_share": long_non_op_cnt * inv_nst,
            }
        )

    persist_thresh = 3 if T >= 6 else 2
    persistent_stems = {st for st, c in non_op_doc_freq.items() if c >= persist_thresh}
    recurrent_stems = {st for st, c in non_op_doc_freq.items() if c >= 2}
    if need_top3:
        freq_ctr = Counter(non_op_doc_freq)
        top3_crux_stems = {st for st, _ in freq_ctr.most_common(3) if non_op_doc_freq[st] >= 2}
        if not top3_crux_stems:
            top3_crux_stems = {st for st, _ in freq_ctr.most_common(3)}
    else:
        freq_ctr = non_op_doc_freq
        top3_crux_stems = set()

    return {
        "T": T,
        "op_title_stems": op_title_stems,
        "op_core_stems": op_core_stems,
        "op_all_stems": op_all_stems,
        "op_univ_rate": op_univ_rate,
        "sents": sent_records,
        "non_op_doc_freq": freq_ctr,
        "non_op_first_idx": non_op_first_idx,
        "non_op_last_idx": non_op_last_idx,
        "non_op_sent_indices": non_op_sent_indices,
        "persistent_stems": persistent_stems,
        "recurrent_stems": recurrent_stems,
        "top3_crux_stems": top3_crux_stems,
    }


def extract_kinematic_features(
    op_text: str,
    sentences: list[str],
    *,
    atoms: dict[str, Any] | None = None,
    needed_features: frozenset[str] | None = None,
) -> dict[str, float]:
    """Compute continuous pure-stdlib discourse-kinematic trajectory functionals over (O, s_1..s_T).

    When `needed_features` is passed (e.g. the 5 locked features of StandalonePersuasionRule),
    skips unused parser passes & unused families while returning bit-exact identical values.
    """
    nf = needed_features
    if atoms is None and nf is not None and nf <= _FAST_SUBSET_FEATURES:
        return _extract_fast_subset(op_text, sentences, nf)
    if atoms is None:
        if nf is None:
            a = parse_debate_atoms(op_text, sentences)
        else:
            need_ph = bool(
                nf & (
                    _F1_NAMES | _F3_NAMES | _F6_NAMES | {
                        "loop_closure_index", "pos_peak_causal_concrete",
                        "causal_after_concrete_order", "pos_first_counterfactual",
                        "premise_to_consequence_ratio", "late_crux_causal_closure",
                        "evidence_to_causal_grounding", "non_dunk_opening_grounding",
                        "dial_contrast_to_conclusion_seq",
                    }
                )
            )
            need_dig = bool(
                nf & {
                    "concrete_to_op_grounding", "numeric_scale_mid_wave",
                    "abstract_to_concrete_slope", "mean_num_density",
                    "premise_to_consequence_ratio", "evidence_to_causal_grounding",
                }
            )
            need_lex = need_ph or need_dig or bool(
                nf & (
                    _F5_NAMES | {
                        "mid_perspective_shift_vel", "late_claim_resolution_density",
                        "pos_first_cond_pivot", "pos_peak_perspective_shift",
                        "predicate_diversity_vel",
                    }
                )
            )
            a = parse_debate_atoms(
                op_text,
                sentences,
                need_phrases=need_ph,
                need_digits=need_dig,
                need_lexicons=need_lex,
            )
    else:
        a = atoms
    T = int(a["T"])
    sents: list[dict[str, Any]] = a["sents"]
    if T == 0:
        return {k: 0.0 for k in (nf if nf is not None else KINEMATIC_FEATURE_NAMES)}

    persistent_stems: set[str] = a["persistent_stems"]
    recurrent_stems: set[str] = a["recurrent_stems"]
    top3_crux: set[str] = a["top3_crux_stems"]
    non_op_freq: Counter[str] = a["non_op_doc_freq"]
    first_idx: dict[str, int] = a["non_op_first_idx"]
    last_idx: dict[str, int] = a["non_op_last_idx"]
    sent_indices_map: dict[str, list[int]] = a["non_op_sent_indices"]

    # Partition indices along normalized arc u_t = (t+1)/T
    n_open = max(1, math.ceil(0.25 * T))
    n_open30 = max(1, math.ceil(0.30 * T))
    n_late_start = max(n_open, min(T - 1, math.floor(0.75 * T)))

    open_idx = list(range(0, n_open))
    open30_idx = list(range(0, n_open30))
    mid_idx = list(range(n_open, n_late_start)) if n_late_start > n_open else list(range(max(0, T // 3), max(1, (2 * T) // 3)))
    mid20_idx = [i for i in range(T) if 0.20 < (i + 1) / T <= 0.75] or mid_idx
    mid30_idx = [i for i in range(T) if 0.30 < (i + 1) / T <= 0.75] or mid_idx
    late_idx = list(range(n_late_start, T))
    final2_idx = list(range(max(0, T - 2), T))
    mid_plus_late_idx = list(range(n_open, T)) or [T - 1]

    # Gate optional per-sentence arrays when nf is provided
    need_f1 = nf is None or bool(nf & (_F1_NAMES | _F3_NAMES | {"loop_closure_index", "early_vs_mid_op_displacement", "op_distance_curvature"}))
    need_f2 = nf is None or bool(nf & (_F2_NAMES | _F3_NAMES | _F7_NAMES | {"pos_peak_novel_frame", "reint_after_reframe_order", "cumulative_novelty_concavity", "entropy_reduction_arc", "transition_smoothness_std"}))
    need_f3 = nf is None or bool(nf & _F3_NAMES)
    need_f4 = nf is None or bool(nf & (_F4_NAMES | {"judo_vs_sumo_index", "causal_coherence_prod", "semantic_step_vel_mean", "semantic_step_vel_std", "semantic_accel_mid", "semantic_decel_late"}))
    need_f5 = nf is None or bool(nf & _F5_NAMES)
    need_f6 = nf is None or bool(nf & (_F6_NAMES | {"pos_peak_causal_concrete", "causal_after_concrete_order", "pos_first_counterfactual", "premise_to_consequence_ratio"}))
    need_f7 = nf is None or bool(nf & (_F7_NAMES | _F3_NAMES | {"pos_peak_reintegration", "reint_after_reframe_order"}))
    need_f8 = nf is None or bool(nf & _F8_NAMES)

    # Per-sentence derived kinematic signals
    persist_intro_rate: list[float] = []
    persist_intro_share: list[float] = []
    orth_energy: list[float] = []
    recur_energy: list[float] = []
    joint_reint: list[float] = []
    joint_reint_intensity: list[float] = []
    unneg_op_ground: list[float] = []
    novel_frac_t: list[float] = []
    seen_non_op: set[str] = set()
    cum_unique_ratios: list[float] = []
    total_unique_non_op = max(1, len(non_op_freq))

    for t, sr in enumerate(sents):
        non_op = sr["non_op"]
        n_st = max(1, sr["n_stems"])
        new_here = non_op - seen_non_op
        seen_non_op |= non_op
        cum_unique_ratios.append(len(seen_non_op) / total_unique_non_op)

        # Novel stems introduced at t that recur in >= 2 (or >= 1 for short T) subsequent sentences
        need_sub = 2 if (T - 1 - t) >= 2 and T >= 6 else 1
        pers_new = [
            st for st in new_here
            if sum(1 for j in sent_indices_map.get(st, ()) if j > t) >= need_sub
        ]
        persist_intro_rate.append(len(pers_new) / n_st)
        persist_intro_share.append(len(pers_new) / len(new_here) if new_here else 0.0)
        novel_frac_t.append(len(new_here) / n_st)

        pers_here = non_op & persistent_stems
        rec_here = non_op & recurrent_stems
        oe = len(pers_here) / n_st
        re_e = len(rec_here) / n_st
        orth_energy.append(oe)
        recur_energy.append(re_e)

        # Joint co-mention of mid-arc persistent/recurrent reframing stem AND OP core stem
        has_op_core = len(sr["op_core_hit"]) > 0
        has_reframe = len(rec_here) > 0
        joint_reint.append(1.0 if (has_op_core and has_reframe) else 0.0)
        joint_reint_intensity.append(
            math.sqrt((len(sr["op_core_hit"]) / n_st) * (len(rec_here) / n_st))
            if (has_op_core and has_reframe)
            else 0.0
        )

        # Unnegated OP premise grounding in sentence t
        unneg_op_ground.append(sr["op_core_recall"] * (1.0 - 0.7 * sr["neg_flag"]) - 0.35 * sr["adv_flag"])

    # --- Family 1: Entry Steelman & Non-Antipodal Opening ---
    open_op_unneg_grounding = _mean([unneg_op_ground[i] for i in open_idx])
    open_op_title_grounding = _mean([sents[i]["op_title_recall"] - 0.5 * sents[i]["neg_density"] for i in open_idx])
    open_op_share = _mean([sents[i]["op_share"] for i in open_idx])
    open_adv_rate = _mean([sents[i]["adv_flag"] for i in open_idx])
    open_neg_rate = _mean([sents[i]["neg_flag"] for i in open_idx])
    open_steelman_balance = (open_op_share + 0.05) / (open_adv_rate + 0.5 * open_neg_rate + 0.25)
    open_non_adversarial_entry = (1.0 - open_adv_rate) * _mean([1.0 if sents[i]["op_core_hit"] else 0.0 for i in open_idx])
    open_to_mid_negation_shift = _mean([sents[i]["neg_density"] for i in mid_idx]) - _mean([sents[i]["neg_density"] for i in open_idx])
    first_sent_op_vs_attack = unneg_op_ground[0]
    open_premise_clause_ratio = _mean([1.0 if (sents[i]["op_hit"] and sents[i]["adv_flag"] == 0.0) else 0.0 for i in open_idx])
    open_novelty_restraint = 1.0 - (len(sents[0]["non_op"]) / total_unique_non_op)
    open30_op_grounding = _mean([unneg_op_ground[i] for i in open30_idx])

    # --- Family 2: Sustained Orthogonal Frame Introduction ---
    mid_persistent_novel_vel = _mean([persist_intro_rate[i] for i in mid20_idx])
    mid_persistent_novel_share = _mean([persist_intro_share[i] for i in mid20_idx])
    mid_orth_frame_energy = _mean([orth_energy[i] for i in mid20_idx])
    mid_recur_frame_energy = _mean([recur_energy[i] for i in mid20_idx])
    open_orth_frame_energy = _mean([orth_energy[i] for i in open_idx])
    late_orth_frame_energy = _mean([orth_energy[i] for i in late_idx])
    mid_minus_open_orth_vel = mid_orth_frame_energy - open_orth_frame_energy

    top_pers_sorted = [st for st, _ in non_op_freq.most_common(3) if non_op_freq[st] >= 2]
    persistent_frame_span = _mean([(last_idx[st] - first_idx[st]) / max(1, T - 1) for st in top_pers_sorted])
    persistent_frame_peak_persistence = (max(non_op_freq.values()) / T) if non_op_freq else 0.0
    mid_perspective_shift_vel = _mean([sents[i]["persp_density"] for i in mid20_idx]) - _mean([sents[i]["persp_density"] for i in open_idx])

    # Inverse normalized entropy of mid-arc non-OP stems (focus vs scatter)
    mid_non_op_counts: Counter[str] = Counter()
    for i in mid20_idx:
        for st in sents[i]["non_op"]:
            mid_non_op_counts[st] += 1
    if len(mid_non_op_counts) > 1:
        tot_m = sum(mid_non_op_counts.values())
        ent_m = -sum((c / tot_m) * math.log(c / tot_m) for c in mid_non_op_counts.values())
        mid_novel_frame_entropy_inv = 1.0 - (ent_m / math.log(len(mid_non_op_counts)))
    else:
        mid_novel_frame_entropy_inv = 0.0

    # Max consecutive run length carrying any persistent non-OP stem
    best_run = 0
    cur_run = 0
    for t in range(T):
        if sents[t]["non_op"] & recurrent_stems:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
        else:
            cur_run = 0
    reframing_momentum_peak = best_run / T
    mid_op_share = _mean([sents[i]["op_share"] for i in mid_idx])
    late_op_share = _mean([sents[i]["op_share"] for i in late_idx])
    early_vs_mid_op_displacement = open_op_share - mid_op_share

    # --- Family 3: Judo Entry-to-Pivot & Three-Act Arc Products ---
    mid30_pers_vel = _mean([persist_intro_rate[i] for i in mid30_idx])
    late_joint_reintegration = _mean([joint_reint[i] for i in late_idx])
    late_joint_intensity = _mean([joint_reint_intensity[i] for i in late_idx])

    judo_entry_pivot_prod = max(0.0, open30_op_grounding) * mid30_pers_vel
    judo_entry_orth_energy_prod = open_premise_clause_ratio * mid_recur_frame_energy
    judo_three_act_prod = max(0.0, open_op_unneg_grounding) * mid_recur_frame_energy * late_joint_reintegration
    mid_cond_causal = _mean([sents[i]["cond_density"] + sents[i]["causal_density"] for i in mid20_idx])
    judo_conditional_pivot_prod = max(0.0, open30_op_grounding) * mid_cond_causal
    u_shape_op_arc = 0.5 * (open_op_share + late_op_share) - mid_op_share
    inv_u_reframe_arc = mid_orth_frame_energy - 0.5 * (open_orth_frame_energy + late_orth_frame_energy)
    judo_pivot_contrast = mid_minus_open_orth_vel * (late_op_share - mid_op_share)

    # --- Family 4: Adjacent-Sentence Chain Continuity & Focused Crux (Anti-Shotgun) ---
    if need_f4:
        adj_all: list[float] = []
        adj_non_op: list[float] = []
        lag3_all: list[float] = []
        step_vels: list[float] = []
        for t in range(1, T):
            j_all = _jaccard(sents[t]["stems"], sents[t - 1]["stems"])
            j_no = _jaccard(sents[t]["non_op"], sents[t - 1]["non_op"])
            adj_all.append(j_all)
            adj_non_op.append(j_no)
            step_vels.append(1.0 - j_all)
            if t >= 3:
                lag3_all.append(_jaccard(sents[t]["stems"], sents[t - 3]["stems"]))

        adj_bridge_jaccard_mean = _mean(adj_all)
        adj_bridge_jaccard_min = min(adj_all) if adj_all else 0.0
        adj_bridge_jaccard_q25 = _quantile(adj_all, 0.25)
        adj_bridge_non_op_mean = _mean(adj_non_op)
        adj_bridge_non_op_frac = _mean([1.0 if v > 0.0 else 0.0 for v in adj_non_op])

        tot_non_op_occ = sum(non_op_freq.values())
        if tot_non_op_occ > 0:
            hhi = sum((c / tot_non_op_occ) ** 2 for c in non_op_freq.values())
            crux_cluster_concentration = hhi * math.log1p(len(non_op_freq))
            top8 = [c for _, c in non_op_freq.most_common(8)]
            s1 = sum(top8)
            s2 = sum(c * c for c in top8)
            crux_participation_ratio_inv = (s2 / (s1 * s1)) if s1 > 0 else 0.0
        else:
            crux_cluster_concentration = 0.0
            crux_participation_ratio_inv = 0.0

        crux_top3_sentence_coverage = _mean([1.0 if (sr["non_op"] & top3_crux) else 0.0 for sr in sents])
        chain_lag1_vs_lag3_ratio = (adj_bridge_jaccard_mean + 0.02) / (_mean(lag3_all) + 0.02) if lag3_all else 1.0
        transition_smoothness_std = -_std(novel_frac_t)
        unique_non_op_crux_recurrence = len(recurrent_stems) / total_unique_non_op
        shotgun_flags = []
        seen_s = set()
        for t in range(max(1, T - 1)):
            nw_st = sents[t]["non_op"] - seen_s
            seen_s |= sents[t]["non_op"]
            if not nw_st:
                shotgun_flags.append(0.0)
            else:
                recurs = any(last_idx[st] > t for st in nw_st)
                shotgun_flags.append(0.0 if recurs else 1.0)
        shotgun_singleton_ratio = _mean(shotgun_flags)
    else:
        step_vels = []
        adj_bridge_jaccard_mean = adj_bridge_jaccard_min = adj_bridge_jaccard_q25 = 0.0
        adj_bridge_non_op_mean = adj_bridge_non_op_frac = 0.0
        crux_cluster_concentration = crux_participation_ratio_inv = 0.0
        crux_top3_sentence_coverage = chain_lag1_vs_lag3_ratio = 0.0
        transition_smoothness_std = unique_non_op_crux_recurrence = shotgun_singleton_ratio = 0.0

    judo_vs_sumo_index = (open_op_unneg_grounding + mid_recur_frame_energy + late_joint_reintegration) - (
        open_adv_rate + shotgun_singleton_ratio
    ) if need_f3 else 0.0

    # --- Family 5: Universal-to-Conditional Scope Narrowing Arc ---
    if need_f5:
        cond_seq = [sr["cond_density"] for sr in sents]
        univ_seq = [sr["univ_density"] for sr in sents]
        mean_cond = _mean(cond_seq)
        mean_univ = _mean(univ_seq)
        op_univ_to_reply_cond_shift = (mean_cond - mean_univ) * (1.0 + 10.0 * a["op_univ_rate"])
        cond_over_univ_ratio = (sum(cond_seq) + 0.02) / (sum(cond_seq) + sum(univ_seq) + 0.04)
        cond_arc_rise = _mean([cond_seq[i] for i in mid_plus_late_idx]) - _mean([cond_seq[i] for i in open_idx])
        univ_decay_arc = _mean([univ_seq[i] for i in open_idx]) - _mean([univ_seq[i] for i in late_idx])
        distinction_boundary_arc = _mean([1.0 if (sr["cond_flag"] and bool(sr["non_op"] & recurrent_stems)) else 0.0 for sr in sents])
        scope_narrowing_velocity = _linear_slope([c - u for c, u in zip(cond_seq, univ_seq)])
        cond_co_op_crux_frac = _mean([1.0 if (sr["cond_flag"] and bool(sr["op_core_hit"])) else 0.0 for sr in sents])
        pred_sents = [sr for sr in sents if sr["pred_flag"]]
        qualified_claim_ratio = _mean([1.0 if sr["cond_flag"] else 0.0 for sr in pred_sents]) if pred_sents else 0.0
    else:
        op_univ_to_reply_cond_shift = cond_over_univ_ratio = cond_arc_rise = univ_decay_arc = 0.0
        distinction_boundary_arc = scope_narrowing_velocity = cond_co_op_crux_frac = qualified_claim_ratio = 0.0

    # --- Family 6: Abstract-to-Concrete Instantiation & Causal Mechanism Wave ---
    if need_f6:
        causal_seq = [sr["causal_density"] for sr in sents]
        concrete_seq = [sr["concrete_density"] for sr in sents]
        cf_seq = [sr["cf_density"] for sr in sents]
        num_seq = [sr["num_density"] for sr in sents]

        cc_wave_seq = [0.5 * (ca + co) for ca, co in zip(causal_seq, concrete_seq)]
        causal_concrete_wave = _mean([cc_wave_seq[i] for i in mid_plus_late_idx]) - _mean([cc_wave_seq[i] for i in open_idx])
        causal_chain_density = _mean([1.0 if (sr["causal_flag"] and sr["pred_flag"]) else 0.0 for sr in sents])
        causal_rise_arc = _mean([causal_seq[i] for i in mid_plus_late_idx]) - _mean([causal_seq[i] for i in open_idx])
        concrete_rise_arc = _mean([concrete_seq[i] for i in mid_plus_late_idx]) - _mean([concrete_seq[i] for i in open_idx])
        mid80_idx = [i for i in range(T) if 0.20 < (i + 1) / T <= 0.80] or mid_idx
        counterfactual_mid_peak = _mean([cf_seq[i] for i in mid80_idx]) - _mean([cf_seq[i] for i in open_idx])
        causal_non_op_bridge_rate = _mean(
            [
                1.0 if (sents[t]["causal_flag"] and bool(sents[t]["non_op"] & sents[t - 1]["non_op"])) else 0.0
                for t in range(1, T)
            ]
        )
        concrete_to_op_grounding = _mean(
            [
                1.0 if ((sr["concrete_flag"] or sr["num_flag"]) and (bool(sr["op_core_hit"]) or bool(sr["non_op"] & top3_crux))) else 0.0
                for sr in sents
            ]
        )
        numeric_scale_mid_wave = _mean([num_seq[i] for i in mid_plus_late_idx]) - _mean([num_seq[i] for i in open_idx])
        mechanism_depth_score = _mean(
            [
                1.0 if ((sents[t - 1]["concrete_flag"] or sents[t - 1]["cf_flag"] or sents[t - 1]["cond_flag"]) and sents[t]["causal_flag"]) else 0.0
                for t in range(1, T)
            ]
        )
        has_early_mid_setup = any((sents[i]["cf_flag"] or sents[i]["concrete_flag"]) for i in range(max(1, int(0.70 * T))))
        has_late_causal = any(sents[i]["causal_flag"] for i in range(T // 2, T))
        analogy_to_conclusion_seq = 1.0 if (has_early_mid_setup and has_late_causal) else 0.0
        abstract_to_concrete_slope = _linear_slope([co + nu for co, nu in zip(concrete_seq, num_seq)])
        causal_coherence_prod = causal_chain_density * adj_bridge_non_op_mean
        mean_cf_density = _mean(cf_seq)
        mean_concrete_density = _mean(concrete_seq)
        mean_causal_density = _mean(causal_seq)
        mean_num_density = _mean(num_seq)
    else:
        causal_seq = concrete_seq = cc_wave_seq = []
        causal_concrete_wave = causal_chain_density = causal_rise_arc = concrete_rise_arc = 0.0
        counterfactual_mid_peak = causal_non_op_bridge_rate = concrete_to_op_grounding = 0.0
        numeric_scale_mid_wave = mechanism_depth_score = analogy_to_conclusion_seq = 0.0
        abstract_to_concrete_slope = causal_coherence_prod = 0.0
        mean_cf_density = mean_concrete_density = mean_causal_density = mean_num_density = 0.0

    # --- Family 7: Late-Arc Crux Reintegration ---
    if need_f7:
        final2_joint_reintegration = _mean([joint_reint[i] for i in final2_idx])
        final_sent_joint_reintegration = joint_reint_intensity[-1]
        late_op_title_rebound = _mean([sents[i]["op_title_recall"] for i in late_idx]) - _mean([sents[i]["op_title_recall"] for i in mid_idx])
        late_crux_causal_closure = _mean([1.0 if (sents[i]["causal_flag"] and bool(sents[i]["op_core_hit"])) else 0.0 for i in late_idx])

        mid_pers_set = set()
        for i in mid20_idx:
            mid_pers_set |= (sents[i]["non_op"] & recurrent_stems)
        late_non_op_set = set()
        for i in late_idx:
            late_non_op_set |= sents[i]["non_op"]
        late_reframe_retention = (len(mid_pers_set & late_non_op_set) / len(mid_pers_set)) if mid_pers_set else 0.0
        late_non_echo_reintegration = late_joint_intensity * max(0.0, 1.0 - mid_op_share)
        late_claim_resolution_density = _mean([1.0 if (sents[i]["pred_flag"] and bool(sents[i]["op_core_hit"])) else 0.0 for i in late_idx])
        open_joint_overlap = _mean([joint_reint[i] for i in open_idx])
        closing_vs_opening_op_reframe_delta = late_joint_reintegration - open_joint_overlap
        loop_closure_index = min(max(0.0, open_op_unneg_grounding), mid_recur_frame_energy, late_joint_reintegration)
    else:
        final2_joint_reintegration = final_sent_joint_reintegration = late_op_title_rebound = 0.0
        late_crux_causal_closure = late_reframe_retention = late_non_echo_reintegration = 0.0
        late_claim_resolution_density = closing_vs_opening_op_reframe_delta = loop_closure_index = 0.0

    # --- Family 8: Kinematic Arc Position Ratios, Curvature & Spectral Trajectory ---
    if need_f8:
        pos_peak_novel_frame = _peak_pos(persist_intro_rate, 0.5)
        pos_first_cond_pivot = _first_pos([sr["cond_flag"] for sr in sents], 1.0)
        pos_peak_causal_concrete = _peak_pos(cc_wave_seq, 0.5) if cc_wave_seq else 0.5
        pos_peak_op_engagement = _peak_pos([sr["op_share"] for sr in sents], 0.5)
        pos_peak_perspective_shift = _peak_pos([sr["persp_density"] for sr in sents], 0.5)
        pos_first_counterfactual = _first_pos([sr["cf_flag"] for sr in sents], 1.0)
        pos_peak_reintegration = _peak_pos(joint_reint_intensity, 0.5)
        pos_peak_causal = _peak_pos(causal_seq, 0.5) if causal_seq else 0.5
        pos_peak_concrete = _peak_pos(concrete_seq, 0.5) if concrete_seq else 0.5
        causal_after_concrete_order = pos_peak_causal - pos_peak_concrete
        reint_after_reframe_order = pos_peak_reintegration - pos_peak_novel_frame

        semantic_step_vel_mean = _mean(step_vels)
        semantic_step_vel_std = _std(step_vels)
        n_sv = len(step_vels)
        if n_sv >= 3:
            sv_open = step_vels[: max(1, n_sv // 3)]
            sv_mid = step_vels[max(1, n_sv // 3) : max(2, (2 * n_sv) // 3)]
            sv_late = step_vels[max(2, (2 * n_sv) // 3) :]
            semantic_accel_mid = _mean(sv_mid) - _mean(sv_open)
            semantic_decel_late = _mean(sv_mid) - _mean(sv_late)
        else:
            semantic_accel_mid = 0.0
            semantic_decel_late = 0.0

        cumulative_novelty_concavity = _mean(cum_unique_ratios)
        op_distance_curvature = open_op_share - 2.0 * mid_op_share + late_op_share
        clause_complexity_arc = _mean([sents[i]["stem_density"] for i in late_idx]) - _mean([sents[i]["stem_density"] for i in open_idx])
        mid_preds: set[str] = set()
        for i in mid20_idx:
            mid_preds |= sents[i]["pred_set"]
        predicate_diversity_vel = len(mid_preds) / max(1, len(mid20_idx))
        n_ground = sum(1 for sr in sents if sr["concrete_flag"] or sr["cf_flag"] or sr["num_flag"])
        n_causal = sum(1 for sr in sents if sr["causal_flag"])
        premise_to_consequence_ratio = min(n_ground, n_causal) / max(1, max(n_ground, n_causal))
        entropy_reduction_arc = _mean([novel_frac_t[i] for i in open_idx]) - _mean([novel_frac_t[i] for i in late_idx])
    else:
        pos_peak_novel_frame = pos_first_cond_pivot = pos_peak_causal_concrete = 0.5
        pos_peak_op_engagement = pos_peak_perspective_shift = pos_first_counterfactual = 0.5
        pos_peak_reintegration = causal_after_concrete_order = reint_after_reframe_order = 0.0
        semantic_step_vel_mean = semantic_step_vel_std = semantic_accel_mid = semantic_decel_late = 0.0
        cumulative_novelty_concavity = op_distance_curvature = clause_complexity_arc = 0.0
        predicate_diversity_vel = premise_to_consequence_ratio = entropy_reduction_arc = 0.0

    # --- Extended Discourse-Kinematic Dynamics (8 features) ---
    mid_late_evidence_url_arc = _mean([1.0 if sents[i]["has_url"] else 0.0 for i in mid_plus_late_idx])
    evidence_to_causal_grounding = _mean(
        [
            1.0 if ((sr["has_url"] or sr["concrete_flag"] or sr["num_flag"]) and sr["causal_flag"]) else 0.0
            for sr in sents
        ]
    )
    calm_epistemic_arc = 1.0 - min(1.0, 2.0 * _mean([float(sr["exclam_cnt"]) for sr in sents]))
    non_dunk_opening_grounding = open_op_unneg_grounding - (
        0.5 if (sents[0]["starts_quote"] and (sents[0]["neg_flag"] > 0.0 or sents[0]["adv_flag"] > 0.0)) else 0.0
    )
    early40_idx = [i for i in range(T) if (i + 1) / T <= 0.45] or [0]
    has_early_concession = any((sents[i]["has_concession"] and bool(sents[i]["op_hit"])) for i in early40_idx)
    has_mid_dial = any(sents[i]["has_dial_contrast"] for i in mid20_idx)
    concession_then_pivot_arc = (
        1.0 if (has_early_concession and has_mid_dial) else (0.5 if has_mid_dial else 0.0)
    )
    explanatory_specificity_arc = _mean([sents[i]["long_non_op_share"] for i in mid_plus_late_idx]) - _mean(
        [sents[i]["long_non_op_share"] for i in open_idx]
    )
    open_w_mean = max(3.0, _mean([float(sents[i]["n_words"]) for i in open_idx]))
    mid_w_mean = _mean([float(sents[i]["n_words"]) for i in mid20_idx])
    sent_pacing_balance = min(3.0, max(0.2, mid_w_mean / open_w_mean))
    has_early_dial = any(sents[i]["has_dial_contrast"] for i in range(max(1, int(0.70 * T))))
    has_late_caus_res = any(sents[i]["causal_flag"] for i in range(T // 2, T))
    dial_contrast_to_conclusion_seq = 1.0 if (has_early_dial and has_late_caus_res) else 0.0

    out_dict = {
        # Family 1 (9)
        "open_op_unneg_grounding": float(open_op_unneg_grounding),
        "open_op_title_grounding": float(open_op_title_grounding),
        "open_steelman_balance": float(open_steelman_balance),
        "open_non_adversarial_entry": float(open_non_adversarial_entry),
        "open_to_mid_negation_shift": float(open_to_mid_negation_shift),
        "first_sent_op_vs_attack": float(first_sent_op_vs_attack),
        "open_premise_clause_ratio": float(open_premise_clause_ratio),
        "open_novelty_restraint": float(open_novelty_restraint),
        "open30_op_grounding": float(open30_op_grounding),
        # Family 2 (11)
        "mid_persistent_novel_vel": float(mid_persistent_novel_vel),
        "mid_persistent_novel_share": float(mid_persistent_novel_share),
        "mid_orth_frame_energy": float(mid_orth_frame_energy),
        "mid_recur_frame_energy": float(mid_recur_frame_energy),
        "mid_minus_open_orth_vel": float(mid_minus_open_orth_vel),
        "persistent_frame_span": float(persistent_frame_span),
        "persistent_frame_peak_persistence": float(persistent_frame_peak_persistence),
        "mid_perspective_shift_vel": float(mid_perspective_shift_vel),
        "mid_novel_frame_entropy_inv": float(mid_novel_frame_entropy_inv),
        "reframing_momentum_peak": float(reframing_momentum_peak),
        "early_vs_mid_op_displacement": float(early_vs_mid_op_displacement),
        # Family 3 (8)
        "judo_entry_pivot_prod": float(judo_entry_pivot_prod),
        "judo_entry_orth_energy_prod": float(judo_entry_orth_energy_prod),
        "judo_three_act_prod": float(judo_three_act_prod),
        "judo_vs_sumo_index": float(judo_vs_sumo_index),
        "judo_pivot_contrast": float(judo_pivot_contrast),
        "u_shape_op_arc": float(u_shape_op_arc),
        "inv_u_reframe_arc": float(inv_u_reframe_arc),
        "judo_conditional_pivot_prod": float(judo_conditional_pivot_prod),
        # Family 4 (12)
        "adj_bridge_jaccard_mean": float(adj_bridge_jaccard_mean),
        "adj_bridge_jaccard_min": float(adj_bridge_jaccard_min),
        "adj_bridge_jaccard_q25": float(adj_bridge_jaccard_q25),
        "adj_bridge_non_op_mean": float(adj_bridge_non_op_mean),
        "adj_bridge_non_op_frac": float(adj_bridge_non_op_frac),
        "crux_cluster_concentration": float(crux_cluster_concentration),
        "crux_top3_sentence_coverage": float(crux_top3_sentence_coverage),
        "crux_participation_ratio_inv": float(crux_participation_ratio_inv),
        "chain_lag1_vs_lag3_ratio": float(chain_lag1_vs_lag3_ratio),
        "transition_smoothness_std": float(transition_smoothness_std),
        "unique_non_op_crux_recurrence": float(unique_non_op_crux_recurrence),
        "shotgun_singleton_ratio": float(shotgun_singleton_ratio),
        # Family 5 (8)
        "op_univ_to_reply_cond_shift": float(op_univ_to_reply_cond_shift),
        "cond_over_univ_ratio": float(cond_over_univ_ratio),
        "cond_arc_rise": float(cond_arc_rise),
        "univ_decay_arc": float(univ_decay_arc),
        "distinction_boundary_arc": float(distinction_boundary_arc),
        "scope_narrowing_velocity": float(scope_narrowing_velocity),
        "cond_co_op_crux_frac": float(cond_co_op_crux_frac),
        "qualified_claim_ratio": float(qualified_claim_ratio),
        # Family 6 (16)
        "causal_concrete_wave": float(causal_concrete_wave),
        "causal_chain_density": float(causal_chain_density),
        "causal_rise_arc": float(causal_rise_arc),
        "concrete_rise_arc": float(concrete_rise_arc),
        "counterfactual_mid_peak": float(counterfactual_mid_peak),
        "causal_non_op_bridge_rate": float(causal_non_op_bridge_rate),
        "concrete_to_op_grounding": float(concrete_to_op_grounding),
        "numeric_scale_mid_wave": float(numeric_scale_mid_wave),
        "mechanism_depth_score": float(mechanism_depth_score),
        "analogy_to_conclusion_seq": float(analogy_to_conclusion_seq),
        "abstract_to_concrete_slope": float(abstract_to_concrete_slope),
        "causal_coherence_prod": float(causal_coherence_prod),
        "mean_cf_density": float(mean_cf_density),
        "mean_concrete_density": float(mean_concrete_density),
        "mean_causal_density": float(mean_causal_density),
        "mean_num_density": float(mean_num_density),
        # Family 7 (11)
        "late_joint_reintegration": float(late_joint_reintegration),
        "late_joint_intensity": float(late_joint_intensity),
        "final2_joint_reintegration": float(final2_joint_reintegration),
        "final_sent_joint_reintegration": float(final_sent_joint_reintegration),
        "late_op_title_rebound": float(late_op_title_rebound),
        "late_crux_causal_closure": float(late_crux_causal_closure),
        "late_reframe_retention": float(late_reframe_retention),
        "late_non_echo_reintegration": float(late_non_echo_reintegration),
        "late_claim_resolution_density": float(late_claim_resolution_density),
        "closing_vs_opening_op_reframe_delta": float(closing_vs_opening_op_reframe_delta),
        "loop_closure_index": float(loop_closure_index),
        # Family 8 (19)
        "pos_peak_novel_frame": float(pos_peak_novel_frame),
        "pos_first_cond_pivot": float(pos_first_cond_pivot),
        "pos_peak_causal_concrete": float(pos_peak_causal_concrete),
        "pos_peak_op_engagement": float(pos_peak_op_engagement),
        "pos_peak_perspective_shift": float(pos_peak_perspective_shift),
        "pos_first_counterfactual": float(pos_first_counterfactual),
        "pos_peak_reintegration": float(pos_peak_reintegration),
        "causal_after_concrete_order": float(causal_after_concrete_order),
        "reint_after_reframe_order": float(reint_after_reframe_order),
        "semantic_step_vel_mean": float(semantic_step_vel_mean),
        "semantic_step_vel_std": float(semantic_step_vel_std),
        "semantic_accel_mid": float(semantic_accel_mid),
        "semantic_decel_late": float(semantic_decel_late),
        "cumulative_novelty_concavity": float(cumulative_novelty_concavity),
        "op_distance_curvature": float(op_distance_curvature),
        "clause_complexity_arc": float(clause_complexity_arc),
        "predicate_diversity_vel": float(predicate_diversity_vel),
        "premise_to_consequence_ratio": float(premise_to_consequence_ratio),
        "entropy_reduction_arc": float(entropy_reduction_arc),
        # Extended Discourse Kinematics (8)
        "mid_late_evidence_url_arc": float(mid_late_evidence_url_arc),
        "evidence_to_causal_grounding": float(evidence_to_causal_grounding),
        "calm_epistemic_arc": float(calm_epistemic_arc),
        "non_dunk_opening_grounding": float(non_dunk_opening_grounding),
        "concession_then_pivot_arc": float(concession_then_pivot_arc),
        "explanatory_specificity_arc": float(explanatory_specificity_arc),
        "sent_pacing_balance": float(sent_pacing_balance),
        "dial_contrast_to_conclusion_seq": float(dial_contrast_to_conclusion_seq),
    }
    return out_dict


KINEMATIC_FEATURE_NAMES: tuple[str, ...] = (
    "open_op_unneg_grounding",
    "open_op_title_grounding",
    "open_steelman_balance",
    "open_non_adversarial_entry",
    "open_to_mid_negation_shift",
    "first_sent_op_vs_attack",
    "open_premise_clause_ratio",
    "open_novelty_restraint",
    "open30_op_grounding",
    "mid_persistent_novel_vel",
    "mid_persistent_novel_share",
    "mid_orth_frame_energy",
    "mid_recur_frame_energy",
    "mid_minus_open_orth_vel",
    "persistent_frame_span",
    "persistent_frame_peak_persistence",
    "mid_perspective_shift_vel",
    "mid_novel_frame_entropy_inv",
    "reframing_momentum_peak",
    "early_vs_mid_op_displacement",
    "judo_entry_pivot_prod",
    "judo_entry_orth_energy_prod",
    "judo_three_act_prod",
    "judo_vs_sumo_index",
    "judo_pivot_contrast",
    "u_shape_op_arc",
    "inv_u_reframe_arc",
    "judo_conditional_pivot_prod",
    "adj_bridge_jaccard_mean",
    "adj_bridge_jaccard_min",
    "adj_bridge_jaccard_q25",
    "adj_bridge_non_op_mean",
    "adj_bridge_non_op_frac",
    "crux_cluster_concentration",
    "crux_top3_sentence_coverage",
    "crux_participation_ratio_inv",
    "chain_lag1_vs_lag3_ratio",
    "transition_smoothness_std",
    "unique_non_op_crux_recurrence",
    "shotgun_singleton_ratio",
    "op_univ_to_reply_cond_shift",
    "cond_over_univ_ratio",
    "cond_arc_rise",
    "univ_decay_arc",
    "distinction_boundary_arc",
    "scope_narrowing_velocity",
    "cond_co_op_crux_frac",
    "qualified_claim_ratio",
    "causal_concrete_wave",
    "causal_chain_density",
    "causal_rise_arc",
    "concrete_rise_arc",
    "counterfactual_mid_peak",
    "causal_non_op_bridge_rate",
    "concrete_to_op_grounding",
    "numeric_scale_mid_wave",
    "mechanism_depth_score",
    "analogy_to_conclusion_seq",
    "abstract_to_concrete_slope",
    "causal_coherence_prod",
    "mean_cf_density",
    "mean_concrete_density",
    "mean_causal_density",
    "mean_num_density",
    "late_joint_reintegration",
    "late_joint_intensity",
    "final2_joint_reintegration",
    "final_sent_joint_reintegration",
    "late_op_title_rebound",
    "late_crux_causal_closure",
    "late_reframe_retention",
    "late_non_echo_reintegration",
    "late_claim_resolution_density",
    "closing_vs_opening_op_reframe_delta",
    "loop_closure_index",
    "pos_peak_novel_frame",
    "pos_first_cond_pivot",
    "pos_peak_causal_concrete",
    "pos_peak_op_engagement",
    "pos_peak_perspective_shift",
    "pos_first_counterfactual",
    "pos_peak_reintegration",
    "causal_after_concrete_order",
    "reint_after_reframe_order",
    "semantic_step_vel_mean",
    "semantic_step_vel_std",
    "semantic_accel_mid",
    "semantic_decel_late",
    "cumulative_novelty_concavity",
    "op_distance_curvature",
    "clause_complexity_arc",
    "predicate_diversity_vel",
    "premise_to_consequence_ratio",
    "entropy_reduction_arc",
    "mid_late_evidence_url_arc",
    "evidence_to_causal_grounding",
    "calm_epistemic_arc",
    "non_dunk_opening_grounding",
    "concession_then_pivot_arc",
    "explanatory_specificity_arc",
    "sent_pacing_balance",
    "dial_contrast_to_conclusion_seq",
)

# Assert zero overlap between Tan2016 baseline and Kinematic Grammar at import time
assert not (set(TAN2016_BASELINE_FEATURES) & set(KINEMATIC_FEATURE_NAMES))


def sentence_diagnostics(op_text: str, sentences: list[str]) -> list[dict[str, Any]]:
    """Per-sentence kinematic breakdown for the Belief Kinematics Lab live UI."""
    a = parse_debate_atoms(op_text, sentences)
    T = a["T"]
    sents = a["sents"]
    recurrent = a["recurrent_stems"]
    out: list[dict[str, Any]] = []
    for t, sr in enumerate(sents):
        u = sr["u"]
        phase = "opening" if u <= 0.25 else ("closing" if u > 0.75 else "mid_arc")
        reframe_hits = sorted(sr["non_op"] & recurrent)[:5]
        op_hits = sorted(sr["op_core_hit"])[:5]
        tags: list[str] = []
        if sr["op_core_hit"] and sr["adv_flag"] == 0.0:
            tags.append("op_grounding")
        if sr["adv_flag"] > 0.0:
            tags.append("adversarial")
        if reframe_hits:
            tags.append("persistent_reframe")
        if sr["cond_flag"]:
            tags.append("conditional_scope")
        if sr["causal_flag"]:
            tags.append("causal_link")
        if sr["concrete_flag"] or sr["cf_flag"] or sr["num_flag"]:
            tags.append("concrete_case")
        if sr["op_core_hit"] and reframe_hits and phase == "closing":
            tags.append("crux_reintegration")
        bridge = _jaccard(sr["non_op"], sents[t - 1]["non_op"]) if t > 0 else 0.0
        out.append(
            {
                "t": t + 1,
                "u": round(u, 3),
                "phase": phase,
                "text": sentences[t],
                "op_share": round(sr["op_share"], 3),
                "reframe_share": round(len(sr["non_op"] & recurrent) / max(1, sr["n_stems"]), 3),
                "bridge_prev": round(bridge, 3),
                "op_hits": op_hits,
                "reframe_hits": reframe_hits,
                "tags": tags,
            }
        )
    return out


__all__ = [
    "KINEMATIC_FEATURE_NAMES",
    "PEEL0_CONFOUND_NAMES",
    "TAN2016_BASELINE_FEATURES",
    "extract_kinematic_features",
    "extract_peel0_confounds",
    "extract_tan2016_baseline",
    "parse_debate_atoms",
    "sentence_diagnostics",
]
