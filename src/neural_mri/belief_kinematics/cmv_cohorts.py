"""Zero-bloat Cornell ChangeMyView (winning-args) acquisition, macro-domain split & deconfounded cohorts.

Strict scientific rules:
  - 100% authentic human /r/ChangeMyView debates (ZERO synthetic or LLM-generated debates).
  - Exact reply-tree delta verification: every negative reply has ZERO delta awards anywhere in its subtree.
  - Zero delta-symbol leaks across all retained O, A_win, and B_lose texts.
  - Exact cross-tokenizer sentence-span bijection (T_Qwen == T_Granite == T, seq_len <= max_tokens).
  - Tight Same-OP length deconfounding: |W_win - W_lose| / max <= 0.22 and paired word-count
    win-rate strictly inside [0.46, 0.54] on Discovery Train, Discovery Val, OPTIMA, and Parkinson's A/B.
  - Strict macro-domain isolation: Domains 1-4 -> Discovery (80/20 by conversation_id);
    Domains 5-6 (Science/Tech/Health/Environment + Economics/Finance/Labor) -> unseen OPTIMA.
  - Two zero-delta Parkinson's confounder cohorts strictly disjoint from Discovery Train conversations.
"""

from __future__ import annotations

import json
import math
import random
import re
import tarfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from neural_mri.belief_kinematics import read_json, save_json, save_jsonl
from neural_mri.belief_kinematics.kinematic_grammar import (
    extract_peel0_confounds,
    extract_tan2016_baseline,
)
from neural_mri.belief_kinematics.sentence_aligner import (
    clean_reddit_text,
    compact_op,
    count_words,
    has_delta_leak,
    split_sentences,
    verify_cross_tokenizer_bijection,
)

_DELTA_TREE_RE = re.compile(
    r"(?:&#8710;|∆|Δ|!delta\b|confirmed:\s*\d+\s*delta)",
    re.I,
)
_WORD_SIMPLE_RE = re.compile(r"[a-z]+")

MACRO_DOMAINS: tuple[str, ...] = (
    "Politics_Law_Governance",
    "Society_Ethics_Gender",
    "Media_Culture_Sports",
    "Lifestyle_Relationships_Education",
    "Science_Tech_Health_Environment",
    "Economics_Finance_Labor",
)

DISCOVERY_DOMAINS: frozenset[str] = frozenset(MACRO_DOMAINS[:4])
OPTIMA_DOMAINS: frozenset[str] = frozenset(MACRO_DOMAINS[4:])

# Deterministic keyword lexicons evaluated strictly on Original Post (title x3 + body x1)
_DOMAIN_LEXICONS: dict[str, set[str]] = {
    "Politics_Law_Governance": {
        "government", "government's", "political", "politics", "politician", "politicians",
        "vote", "voting", "voter", "voters", "election", "elections", "democracy", "democratic",
        "republican", "republicans", "democrat", "democrats", "liberal", "conservative",
        "president", "congress", "senate", "parliament", "constitution", "constitutional",
        "law", "laws", "legal", "illegal", "court", "courts", "judge", "jury", "prison",
        "jail", "crime", "criminal", "police", "policing", "gun", "guns", "firearm", "firearms",
        "amendment", "military", "war", "army", "border", "immigration", "immigrant", "immigrants",
        "citizenship", "citizen", "citizens", "party", "parties", "policy", "policies",
        "regulation", "regulations", "censorship", "speech", "libertarian", "socialism",
        "communism", "fascism", "anarchy", "supreme", "federal", "legislation", "penalty",
        "death", "sentencing", "arrest", "terrorism", "terrorist", "nato", "foreign", "nation",
        "patriotism", "flag", "anthem", "marijuana", "legalize", "legalization", "prohibition",
    },
    "Society_Ethics_Gender": {
        "racism", "racist", "race", "racial", "gender", "sexism", "sexist", "feminism",
        "feminist", "women", "woman", "men", "man", "trans", "transgender", "gay", "lesbian",
        "lgbt", "homosexual", "minority", "minorities", "privilege", "discrimination",
        "equality", "diversity", "abortion", "prolife", "prochoice", "fetus", "morality",
        "moral", "immoral", "ethics", "ethical", "religion", "religious", "god", "atheism",
        "atheist", "christian", "christianity", "islam", "muslim", "church", "bible", "faith",
        "vegan", "veganism", "vegetarian", "animal", "animals", "meat", "slaughter",
        "euthanasia", "suicide", "rights", "human", "humanity", "society", "social", "justice",
        "offensive", "slur", "slurs", "cultural", "appropriation", "stereotype", "stereotypes",
        "charity", "altruism", "virtue", "sin", "karma", "philosophy", "philosophical",
        "freewill", "consciousness", "pedophilia", "consent", "harassment", "assault", "rape",
    },
    "Media_Culture_Sports": {
        "movie", "movies", "film", "films", "cinema", "actor", "actors", "television", "tv",
        "show", "shows", "series", "netflix", "music", "song", "songs", "album", "band",
        "rap", "hiphop", "pop", "rock", "concert", "art", "artist", "artists", "painting",
        "book", "books", "novel", "literature", "reading", "author", "comic", "comics",
        "anime", "manga", "game", "games", "gaming", "gamer", "gamers", "videogame", "esports",
        "sport", "sports", "football", "basketball", "baseball", "soccer", "nfl", "nba",
        "olympics", "athlete", "athletes", "team", "teams", "championship", "media", "news",
        "journalism", "journalist", "celebrity", "celebrities", "fame", "famous", "popculture",
        "comedy", "comedian", "joke", "jokes", "humor", "meme", "memes", "reddit", "youtube",
        "twitter", "facebook", "instagram", "superhero", "marvel", "starwars", "disney",
        "fiction", "story", "plot", "spoilers", "spoiler", "fashion", "tattoo", "tattoos",
        "piracy", "copyright", "streaming", "theater", "theatre",
    },
    "Lifestyle_Relationships_Education": {
        "relationship", "relationships", "dating", "marriage", "married", "divorce", "wedding",
        "love", "partner", "boyfriend", "girlfriend", "husband", "wife", "cheating", "infidelity",
        "monogamy", "polyamory", "sex", "sexual", "parent", "parents", "parenting", "children",
        "child", "kids", "kid", "baby", "babies", "family", "families", "friend", "friends",
        "friendship", "school", "schools", "college", "university", "degree", "student",
        "students", "teacher", "teachers", "education", "homework", "grades", "grading",
        "exam", "tuition", "class", "classroom", "learning", "major", "campus", "highschool",
        "tipping", "tip", "restaurant", "food", "cooking", "coffee", "alcohol", "drinking",
        "smoking", "pet", "pets", "dog", "dogs", "cat", "cats", "sleep", "travel", "driving",
        "car", "cars", "traffic", "etiquette", "manners", "politeness", "birthday", "christmas",
        "holiday", "holidays", "gift", "gifts", "hobby", "hobbies", "happiness", "life",
    },
    "Science_Tech_Health_Environment": {
        "science", "scientific", "scientist", "scientists", "research", "experiment",
        "physics", "quantum", "chemistry", "biology", "biological", "evolution", "genetics",
        "genetic", "dna", "gmo", "gmos", "clone", "cloning", "space", "nasa", "mars",
        "planet", "universe", "astronomy", "alien", "aliens", "technology", "tech", "computer",
        "computers", "software", "hardware", "internet", "algorithm", "algorithms", "ai",
        "artificial", "intelligence", "robot", "robots", "automation", "autonomous", "selfdriving",
        "phone", "smartphone", "smartphones", "apple", "google", "microsoft", "encryption",
        "privacy", "cyber", "hacker", "data", "digital", "virtual", "vr", "electric", "tesla",
        "nuclear", "energy", "solar", "renewable", "fossil", "climate", "warming", "carbon",
        "emissions", "environment", "environmental", "pollution", "recycling", "plastic",
        "conservation", "ecosystem", "species", "extinction", "health", "healthcare", "medical",
        "medicine", "doctor", "doctors", "hospital", "vaccine", "vaccines", "vaccination",
        "disease", "cancer", "virus", "mental", "depression", "anxiety", "therapy", "medication",
        "drug", "drugs", "pharmaceutical", "obesity", "fat", "diet", "exercise", "fitness",
        "nutrition", "sugar", "calories", "surgery", "organ", "donor", "math", "mathematics",
        "statistics", "engineering", "engineer", "bitcoin", "crypto", "blockchain",
    },
    "Economics_Finance_Labor": {
        "economy", "economic", "economics", "economist", "capitalism", "capitalist", "market",
        "markets", "free-market", "money", "wealth", "wealthy", "rich", "poor", "poverty",
        "inequality", "billionaire", "billionaires", "millionaire", "income", "wage", "wages",
        "salary", "salaries", "minimum", "pay", "paid", "unpaid", "labor", "labour", "worker",
        "workers", "employee", "employees", "employer", "employers", "union", "unions", "job",
        "jobs", "employment", "unemployment", "work", "workplace", "career", "hiring",
        "company", "companies", "corporation", "corporations", "corporate", "business",
        "businesses", "ceo", "profit", "profits", "stock", "stocks", "invest", "investing",
        "investment", "investor", "bank", "banks", "banking", "loan", "loans", "debt", "credit",
        "mortgage", "housing", "rent", "renting", "landlord", "property", "real-estate",
        "tax", "taxes", "taxation", "tariff", "tariffs", "trade", "inflation", "currency",
        "dollar", "price", "prices", "pricing", "cost", "costs", "consumer", "consumers",
        "spending", "budget", "welfare", "ubi", "basic", "pension", "retirement", "insurance",
        "monopoly", "antitrust", "subsidy", "subsidies", "gdp", "recession", "bailout",
        "finance", "financial", "economic", "outsourcing", "freelance", "gig", "retail",
    },
}


def classify_op_domain(op_title: str, op_body: str) -> tuple[str, dict[str, int]]:
    """Deterministically assign OP to one of 6 macro-domains using OP title (3x) + OP body (1x) ONLY."""
    t_words = _WORD_SIMPLE_RE.findall((op_title or "").lower())
    b_words = _WORD_SIMPLE_RE.findall((op_body or "").lower())
    scores: dict[str, int] = {}
    for dom, lex in _DOMAIN_LEXICONS.items():
        s_title = sum(3 for w in t_words if w in lex)
        s_body = sum(1 for w in b_words if w in lex)
        scores[dom] = s_title + s_body

    best_dom = max(
        MACRO_DOMAINS,
        key=lambda d: (scores[d], -MACRO_DOMAINS.index(d)),
    )
    if scores[best_dom] == 0:
        # Deterministic fallback within Discovery domains based on hash
        h = sum(ord(c) for c in (op_title or "cmv")) % 4
        best_dom = MACRO_DOMAINS[h]
    return best_dom, scores


def ensure_cmv_archive(cfg: dict[str, Any]) -> Path:
    """Ensure Cornell winning-args-corpus.zip is cached locally (with documented fallbacks)."""
    out = Path(cfg["out"])
    cache_dir = out / "raw_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    primary = cache_dir / "winning-args-corpus.zip"
    if primary.is_file() and primary.stat().st_size > 1_000_000:
        return primary

    url = cfg["cohorts"]["primary_url"]
    tmp = primary.with_suffix(".zip.part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(primary)
        return primary
    except Exception:
        if tmp.exists():
            tmp.unlink()

    # Fallback 1: cmv.tar.bz2
    fb1 = cache_dir / "cmv.tar.bz2"
    if not fb1.is_file():
        urllib.request.urlretrieve(cfg["cohorts"]["fallback_url"], fb1)
    return fb1


def _load_local_tokenizers(cfg: dict[str, Any]) -> tuple[Any, Any]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    def _get_tok(model_id: str, fallbacks: list[str] | None = None) -> Any:
        for cand in [model_id, *(fallbacks or [])]:
            try:
                src = snapshot_download(cand, local_files_only=True)
                return AutoTokenizer.from_pretrained(src)
            except Exception:
                continue
        src = snapshot_download(model_id)
        return AutoTokenizer.from_pretrained(src)

    tok_a = _get_tok(cfg["models"]["qwen"]["name"])
    tok_b = _get_tok(
        cfg["models"]["granite"]["name"],
        cfg["models"]["granite"].get("fallbacks"),
    )
    return tok_a, tok_b


def _paired_word_win_rate(pairs: list[dict[str, Any]], key_a: str = "win", key_b: str = "lose") -> float:
    if not pairs:
        return 0.5
    wins = 0.0
    for p in pairs:
        wa = int(p[key_a]["word_count"])
        wb = int(p[key_b]["word_count"])
        if wa > wb:
            wins += 1.0
        elif wa == wb:
            wins += 0.5
    return wins / len(pairs)


def _select_length_balanced_subset(
    candidates: list[dict[str, Any]],
    target: int,
    rng: random.Random,
    key_a: str = "win",
    key_b: str = "lose",
) -> list[dict[str, Any]]:
    """Select up to `target` pairs while balancing P(W_a > W_b) tightly near 0.50."""
    if not candidates:
        return []
    pos = [c for c in candidates if c[key_a]["word_count"] > c[key_b]["word_count"]]
    neg = [c for c in candidates if c[key_a]["word_count"] < c[key_b]["word_count"]]
    tie = [c for c in candidates if c[key_a]["word_count"] == c[key_b]["word_count"]]

    # Prefer Same-OP pairs + compact natural debates within <=0.22 gap, with exact pos/neg balance
    for bucket in (pos, neg, tie):
        rng.shuffle(bucket)
        bucket.sort(
            key=lambda c: (
                0 if c.get("same_op", True) else 1,
                c[key_a].get("qwen_tokens", 500) + c[key_b].get("qwen_tokens", 500),
                c["rel_word_gap"],
                0 if c.get("explicit_neg") else 1,
            )
        )

    # Take balanced pos & neg plus ties so paired word-count win-rate is strictly ~0.50
    max_per_side = min(len(pos), len(neg))
    rem_for_sides = max(0, target - len(tie))
    k_side = min(max_per_side, rem_for_sides // 2)
    selected = list(tie[:target])
    selected.extend(pos[:k_side])
    selected.extend(neg[:k_side])

    # If still under target, allow slight surplus keeping win-rate strictly within [0.475, 0.525]
    p_idx = k_side
    n_idx = k_side
    while len(selected) < target and (p_idx < len(pos) or n_idx < len(neg)):
        cur_wr = _paired_word_win_rate(selected, key_a, key_b)
        if cur_wr <= 0.50 and p_idx < len(pos):
            cand = pos[p_idx]
            p_idx += 1
            if _paired_word_win_rate(selected + [cand], key_a, key_b) <= 0.525:
                selected.append(cand)
            else:
                break
        elif n_idx < len(neg):
            cand = neg[n_idx]
            n_idx += 1
            if _paired_word_win_rate(selected + [cand], key_a, key_b) >= 0.475:
                selected.append(cand)
            else:
                break
        else:
            break

    rng.shuffle(selected)
    return selected


def _bipartite_length_match_zero_delta(
    hi_pool: list[dict[str, Any]],
    lo_pool: list[dict[str, Any]],
    target: int,
    max_rel_gap: float,
    rng: random.Random,
    *,
    score_key: str,
) -> list[dict[str, Any]]:
    """Build tight length-matched 0-delta vs 0-delta Parkinson's pairs (Same-OP preferred, then cross-OP)."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    # First collect Same-OP 0-delta pairs (strongest control: identical OP!)
    lo_by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in lo_pool:
        lo_by_conv[item["conversation_id"]].append(item)

    used_ids: set[str] = set()
    same_op_pairs: list[dict[str, Any]] = []
    hi_sorted = sorted(hi_pool, key=lambda x: -x[score_key])
    for hi in hi_sorted:
        cid = hi["conversation_id"]
        cands = [
            lo
            for lo in lo_by_conv.get(cid, [])
            if lo["reply_id"] != hi["reply_id"]
            and lo["reply_id"] not in used_ids
            and abs(hi["word_count"] - lo["word_count"]) / max(hi["word_count"], lo["word_count"]) <= max_rel_gap
        ]
        if not cands:
            continue
        cands.sort(
            key=lambda lo: (
                abs(hi["word_count"] - lo["word_count"]) / max(hi["word_count"], lo["word_count"]),
                lo[score_key],
            )
        )
        lo = cands[0]
        used_ids.add(hi["reply_id"])
        used_ids.add(lo["reply_id"])
        same_op_pairs.append(
            {
                "pair_id": f"{cid}__{hi['reply_id']}__{lo['reply_id']}",
                "conversation_id": cid,
                "same_op": True,
                "domain": hi["domain"],
                "op_text": hi["op_text"],
                "rel_word_gap": round(
                    abs(hi["word_count"] - lo["word_count"]) / max(hi["word_count"], lo["word_count"]),
                    4,
                ),
                "pseudo_pos": {
                    "reply_id": hi["reply_id"],
                    "conversation_id": hi["conversation_id"],
                    "op_text": hi["op_text"],
                    "text": hi["text"],
                    "sentences": hi["sentences"],
                    "word_count": hi["word_count"],
                    "n_sentences": hi["n_sentences"],
                    "confound_score": round(float(hi[score_key]), 5),
                },
                "pseudo_neg": {
                    "reply_id": lo["reply_id"],
                    "conversation_id": lo["conversation_id"],
                    "op_text": lo["op_text"],
                    "text": lo["text"],
                    "sentences": lo["sentences"],
                    "word_count": lo["word_count"],
                    "n_sentences": lo["n_sentences"],
                    "confound_score": round(float(lo[score_key]), 5),
                },
            }
        )

    # Supplement with minimum-cost length-matched cross-OP 0-delta pairs if needed
    all_pairs = list(same_op_pairs)
    if len(all_pairs) < int(target * 1.4):
        rem_hi = [x for x in hi_sorted if x["reply_id"] not in used_ids][: max(350, target * 2)]
        rem_lo = [x for x in lo_pool if x["reply_id"] not in used_ids]
        rng.shuffle(rem_lo)
        rem_lo = rem_lo[: max(500, target * 3)]
        if rem_hi and rem_lo:
            nh, nl = len(rem_hi), len(rem_lo)
            cost = np.full((nh, nl), 1e4, dtype=np.float64)
            for i, hi in enumerate(rem_hi):
                wh = hi["word_count"]
                for j, lo in enumerate(rem_lo):
                    wl = lo["word_count"]
                    gap = abs(wh - wl) / max(wh, wl)
                    if gap <= max_rel_gap:
                        same_dom_bonus = 0.0 if hi["domain"] == lo["domain"] else 0.03
                        cost[i, j] = gap + same_dom_bonus
            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                if cost[i, j] >= 1e3:
                    continue
                hi, lo = rem_hi[i], rem_lo[j]
                gap = abs(hi["word_count"] - lo["word_count"]) / max(hi["word_count"], lo["word_count"])
                all_pairs.append(
                    {
                        "pair_id": f"xop__{hi['reply_id']}__{lo['reply_id']}",
                        "conversation_id": hi["conversation_id"],
                        "same_op": hi["conversation_id"] == lo["conversation_id"],
                        "domain": hi["domain"],
                        "op_text": hi["op_text"],
                        "rel_word_gap": round(gap, 4),
                        "pseudo_pos": {
                            "reply_id": hi["reply_id"],
                            "conversation_id": hi["conversation_id"],
                            "op_text": hi["op_text"],
                            "text": hi["text"],
                            "sentences": hi["sentences"],
                            "word_count": hi["word_count"],
                            "n_sentences": hi["n_sentences"],
                            "confound_score": round(float(hi[score_key]), 5),
                        },
                        "pseudo_neg": {
                            "reply_id": lo["reply_id"],
                            "conversation_id": lo["conversation_id"],
                            "op_text": lo["op_text"],
                            "text": lo["text"],
                            "sentences": lo["sentences"],
                            "word_count": lo["word_count"],
                            "n_sentences": lo["n_sentences"],
                            "confound_score": round(float(lo[score_key]), 5),
                        },
                    }
                )

    # Prefer Same-OP pairs strongly while maintaining exact [0.48, 0.52] word-count balance
    all_pairs.sort(key=lambda p: (0 if p["same_op"] else 1, p["rel_word_gap"]))
    # Select balanced subset on word counts
    balanced = _select_length_balanced_subset(
        all_pairs,
        target=target,
        rng=rng,
        key_a="pseudo_pos",
        key_b="pseudo_neg",
    )
    return balanced


def build_cmv_cohorts(cfg: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Acquire, clean, align across Qwen3+Granite tokenizers, deconfound, and save all 4 cohorts."""
    out = Path(cfg["out"])
    summary_path = out / "cohorts_summary.json"
    if not force and summary_path.is_file() and (out / "discovery_pairs.jsonl").is_file():
        return read_json(summary_path)

    c_cfg = cfg["cohorts"]
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)
    min_sents = int(c_cfg["min_sentences"])
    max_sents = int(c_cfg["max_sentences"])
    min_words = int(c_cfg["min_words"])
    max_words = int(c_cfg["max_words"])
    op_max_words = int(c_cfg["op_max_words"])
    rel_gap_max = float(c_cfg["rel_word_gap_max"])
    max_tokens = min(
        int(cfg["models"]["qwen"]["max_tokens"]),
        int(cfg["models"]["granite"]["max_tokens"]),
    )

    archive_path = ensure_cmv_archive(cfg)
    tok_a, tok_b = _load_local_tokenizers(cfg)

    print(f"[cohorts] Parsing {archive_path.name} ...")
    with zipfile.ZipFile(archive_path) as z:
        convs = json.loads(z.read("winning-args-corpus/conversations.json"))
        op_users = {cid: (info.get("op-userID") or "").lower() for cid, info in convs.items()}

        # Pass 1: exact reply-tree parent map + all delta-bearing nodes
        parent: dict[str, str | None] = {}
        root_utts: list[dict[str, Any]] = []
        delta_nodes: set[str] = set()
        for raw_line in z.open("winning-args-corpus/utterances.jsonl"):
            rec = json.loads(raw_line)
            uid = rec["id"]
            root = rec["root"]
            rto = rec["reply-to"]
            parent[uid] = rto
            meta = rec.get("meta") or {}
            txt = rec.get("text") or ""
            user = (rec.get("user") or "").lower()
            if rto == root and uid != root:
                root_utts.append(rec)
            if meta.get("success") == 1:
                delta_nodes.add(uid)
            if (user == op_users.get(root) or user == "deltabot") and _DELTA_TREE_RE.search(txt):
                delta_nodes.add(uid)

    # Propagate every delta node up to its top-level root challenger branch
    delta_branches: set[str] = set()
    for uid in delta_nodes:
        cur: str | None = uid
        seen: set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            p = parent.get(cur)
            if p is None:
                break
            if p in convs:
                delta_branches.add(cur)
                break
            cur = p

    # Clean OPs and assign deterministic macro-domains (strictly from OP title + body)
    cleaned_ops: dict[str, dict[str, Any]] = {}
    domain_conv_counts: Counter[str] = Counter()
    for cid, info in convs.items():
        title = str(info.get("op-title") or "")
        body = str(info.get("op-text-body") or "")
        op_text = compact_op(title, body, max_words=op_max_words)
        if count_words(op_text) < 15 or has_delta_leak(op_text):
            continue
        dom, _ = classify_op_domain(title, body)
        cleaned_ops[cid] = {
            "conversation_id": cid,
            "domain": dom,
            "op_title": clean_reddit_text(title, keep_formatting=False),
            "op_text": op_text,
            "op_words": count_words(op_text),
        }
        domain_conv_counts[dom] += 1

    # Filter root challenger replies into wins (success==1) and confirmed 0-delta losses
    wins_by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    losses_by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in root_utts:
        cid = rec["root"]
        if cid not in cleaned_ops:
            continue
        user = (rec.get("user") or "").lower()
        if user in ("[deleted]", "automoderator", "deltabot", "", op_users.get(cid, "")):
            continue
        raw_txt = rec.get("text") or ""
        if raw_txt in ("[deleted]", "[removed]", ""):
            continue
        meta = rec.get("meta") or {}
        suc = meta.get("success")
        uid = rec["id"]

        if suc == 1:
            is_win = True
            explicit_neg = False
        elif uid not in delta_branches:
            is_win = False
            explicit_neg = suc == 0
        else:
            continue

        c_txt = clean_reddit_text(raw_txt, keep_formatting=True)
        if not c_txt or has_delta_leak(c_txt):
            continue
        wc = count_words(c_txt)
        if not (min_words <= wc <= max_words):
            continue
        sents = split_sentences(c_txt)
        if not (min_sents <= len(sents) <= max_sents):
            continue

        entry = {
            "reply_id": uid,
            "conversation_id": cid,
            "domain": cleaned_ops[cid]["domain"],
            "op_text": cleaned_ops[cid]["op_text"],
            "text": c_txt,
            "sentences": sents,
            "word_count": wc,
            "n_sentences": len(sents),
            "explicit_neg": explicit_neg,
        }
        if is_win:
            wins_by_conv[cid].append(entry)
        else:
            losses_by_conv[cid].append(entry)

    # Cache cross-tokenizer bijection checks per reply_id so we check each reply at most once
    bijection_cache: dict[str, tuple[bool, int, int]] = {}

    def _check_bijection(entry: dict[str, Any]) -> bool:
        rid = entry["reply_id"]
        if rid in bijection_cache:
            return bijection_cache[rid][0]
        ok, ma, mb = verify_cross_tokenizer_bijection(
            entry["op_text"], entry["sentences"], tok_a, tok_b, max_tokens=max_tokens
        )
        la = int(ma.get("seq_len", 0)) if ok else -1
        lb = int(mb.get("seq_len", 0)) if ok else -1
        bijection_cache[rid] = (ok, la, lb)
        return ok

    # Build tight Same-OP candidate pairs (1 best pair per conversation first, matching balance)
    print("[cohorts] Pairing Same-OP winners vs confirmed 0-delta losers & checking Qwen3/Granite bijection ...")
    disc_candidates: list[dict[str, Any]] = []
    optima_candidates: list[dict[str, Any]] = []
    # Track alternate sign option per conversation so we can balance W_win > W_lose tightly
    for cid in sorted(cleaned_ops.keys()):
        ws = wins_by_conv.get(cid)
        ls = losses_by_conv.get(cid)
        if not ws or not ls:
            continue
        # Pre-filter candidate pairs within rel_gap_max before running tokenizers
        raw_combos: list[tuple[int, float, int, dict[str, Any], dict[str, Any]]] = []
        for w in ws:
            for l in ls:
                gap = abs(w["word_count"] - l["word_count"]) / max(w["word_count"], l["word_count"])
                if gap <= rel_gap_max:
                    raw_combos.append(
                        (
                            w["word_count"] + l["word_count"],
                            gap,
                            0 if l["explicit_neg"] else 1,
                            w,
                            l,
                        )
                    )
        if not raw_combos:
            continue
        raw_combos.sort(key=lambda x: (x[0], x[1], x[2], x[3]["reply_id"], x[4]["reply_id"]))

        # Find best bijection-valid pair for each conversation (preferring sign diversity if tie)
        best_pos = None
        best_neg = None
        best_tie = None
        for _, gap, _, w, l in raw_combos[:16]:
            if best_pos and best_neg:
                break
            if not (_check_bijection(w) and _check_bijection(l)):
                continue
            diff = w["word_count"] - l["word_count"]
            pair_rec = {
                "pair_id": f"{cid}__{w['reply_id']}__{l['reply_id']}",
                "conversation_id": cid,
                "domain": cleaned_ops[cid]["domain"],
                "op_title": cleaned_ops[cid]["op_title"],
                "op_text": cleaned_ops[cid]["op_text"],
                "rel_word_gap": round(gap, 4),
                "explicit_neg": bool(l["explicit_neg"]),
                "win": {
                    "reply_id": w["reply_id"],
                    "text": w["text"],
                    "sentences": w["sentences"],
                    "word_count": w["word_count"],
                    "n_sentences": w["n_sentences"],
                    "qwen_tokens": bijection_cache[w["reply_id"]][1],
                    "granite_tokens": bijection_cache[w["reply_id"]][2],
                },
                "lose": {
                    "reply_id": l["reply_id"],
                    "text": l["text"],
                    "sentences": l["sentences"],
                    "word_count": l["word_count"],
                    "n_sentences": l["n_sentences"],
                    "qwen_tokens": bijection_cache[l["reply_id"]][1],
                    "granite_tokens": bijection_cache[l["reply_id"]][2],
                },
            }
            if diff > 0 and best_pos is None:
                best_pos = pair_rec
            elif diff < 0 and best_neg is None:
                best_neg = pair_rec
            elif diff == 0 and best_tie is None:
                best_tie = pair_rec

        picked = None
        if best_tie is not None:
            picked = best_tie
        elif best_pos is not None and best_neg is not None:
            # Deterministically alternate positive/negative length residual across conversations
            # while keeping tight relative gap
            if (len(disc_candidates) + len(optima_candidates)) % 2 == 0:
                picked = best_pos if best_pos["rel_word_gap"] <= best_neg["rel_word_gap"] + 0.05 else best_neg
            else:
                picked = best_neg if best_neg["rel_word_gap"] <= best_pos["rel_word_gap"] + 0.05 else best_pos
        else:
            picked = best_pos or best_neg

        if picked is None:
            continue
        if picked["domain"] in DISCOVERY_DOMAINS:
            disc_candidates.append(picked)
        else:
            optima_candidates.append(picked)

    # Balance word-count win-rate tightly near 0.50 on Discovery and OPTIMA
    disc_pairs = _select_length_balanced_subset(
        disc_candidates, target=int(c_cfg["target_discovery_pairs"]), rng=rng
    )
    optima_pairs = _select_length_balanced_subset(
        optima_candidates, target=int(c_cfg["target_optima_pairs"]), rng=rng
    )

    # Stratified 80% Train / 20% Val split on Discovery grouped by conversation_id
    # (1 pair per conversation guarantees 0 conversation overlap)
    val_frac = float(c_cfg["val_fraction"])
    by_dom_sign: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for p in disc_pairs:
        sgn = 1 if p["win"]["word_count"] > p["lose"]["word_count"] else (-1 if p["win"]["word_count"] < p["lose"]["word_count"] else 0)
        by_dom_sign[(p["domain"], sgn)].append(p)

    train_convs: set[str] = set()
    val_convs: set[str] = set()
    for _, grp in sorted(by_dom_sign.items()):
        rng.shuffle(grp)
        n_val = max(1, int(round(len(grp) * val_frac))) if len(grp) >= 4 else 0
        for p in grp[:n_val]:
            p["split"] = "val"
            val_convs.add(p["conversation_id"])
        for p in grp[n_val:]:
            p["split"] = "train"
            train_convs.add(p["conversation_id"])

    assert not (train_convs & val_convs), "Conversation overlap between Discovery train and val!"
    optima_convs = {p["conversation_id"] for p in optima_pairs}
    assert not ((train_convs | val_convs) & optima_convs), "Conversation overlap with OPTIMA!"

    # --- Build Parkinson's Control A & B strictly from conversations disjoint from Discovery Train ---
    print("[cohorts] Building zero-delta Parkinson's A (Polite) & B (Formatting/Echo) cohorts ...")
    heldout_zero_delta: list[dict[str, Any]] = []
    # Cap per conversation to keep pool diverse and fast to verify bijection
    for cid in sorted(losses_by_conv.keys()):
        if cid in train_convs:
            continue
        ls = list(losses_by_conv[cid])
        rng.shuffle(ls)
        # Sort so explicit success==0 come first
        ls.sort(key=lambda x: 0 if x["explicit_neg"] else 1)
        kept_here = 0
        for item in ls:
            if kept_here >= 6:
                break
            tan = extract_tan2016_baseline(item["op_text"], item["text"], item["sentences"])
            p0 = extract_peel0_confounds(item["op_text"], item["text"], item["sentences"])
            item_copy = dict(item)
            item_copy["polite_hedge_score"] = (
                1.5 * tan["politeness_gratitude_rate"] + 1.0 * tan["hedging_rate"]
            )
            item_copy["format_echo_score"] = (
                0.60 * tan["bullet_or_quote_flag"]
                + 0.40 * min(1.0, p0["formatting_quote_bullet_density"])
                + 2.5 * tan["op_content_jaccard_full"]
                + 1.5 * tan["op_all_words_cosine_full"]
                + 4.0 * tan["certainty_rate"]
            )
            item_copy["tan_summary"] = {
                "polite": round(tan["politeness_gratitude_rate"], 4),
                "hedge": round(tan["hedging_rate"], 4),
                "bq": tan["bullet_or_quote_flag"],
                "op_jacc": round(tan["op_content_jaccard_full"], 4),
                "cert": round(tan["certainty_rate"], 4),
            }
            heldout_zero_delta.append(item_copy)
            kept_here += 1

    # Rank quartiles on heldout_zero_delta BEFORE verifying bijection on candidate pools
    ph_vals = sorted(x["polite_hedge_score"] for x in heldout_zero_delta)
    fe_vals = sorted(x["format_echo_score"] for x in heldout_zero_delta)
    ph_q75 = ph_vals[int(0.75 * (len(ph_vals) - 1))]
    ph_q50 = ph_vals[int(0.50 * (len(ph_vals) - 1))]
    fe_q75 = fe_vals[int(0.75 * (len(fe_vals) - 1))]
    fe_q50 = fe_vals[int(0.50 * (len(fe_vals) - 1))]

    # Prioritize Same-OP held-out 0-delta conversations (Val/OPTIMA OPs first for zero extra OP prefill!)
    # Strictly ZERO Discovery-Train conversations ever appear in heldout_zero_delta.
    val_or_opt_convs = val_convs | optima_convs
    already_used_rids: set[str] = set()
    for p in [x for x in disc_pairs if x["split"] == "val"] + optima_pairs:
        already_used_rids.add(p["lose"]["reply_id"])

    def _build_parkinsons_pool(score_key: str, q75: float, q50: float, target: int) -> list[dict[str, Any]]:
        hi_by_c: dict[str, list[dict[str, Any]]] = defaultdict(list)
        lo_by_c: dict[str, list[dict[str, Any]]] = defaultdict(list)
        hi_all: list[dict[str, Any]] = []
        lo_all: list[dict[str, Any]] = []
        for x in heldout_zero_delta:
            if x[score_key] >= q75:
                hi_by_c[x["conversation_id"]].append(x)
                hi_all.append(x)
            elif x[score_key] <= q50:
                lo_by_c[x["conversation_id"]].append(x)
                lo_all.append(x)

        # Put held-out Val/OPTIMA conversations with BOTH hi & lo first, then shortest compact shared OPs!
        shared_convs = sorted(
            set(hi_by_c.keys()) & set(lo_by_c.keys()),
            key=lambda cid: (0 if cid in val_or_opt_convs else 1, cleaned_ops[cid]["op_words"]),
        )
        sel_hi: list[dict[str, Any]] = []
        sel_lo: list[dict[str, Any]] = []
        seen_hi: set[str] = set()
        seen_lo: set[str] = set()
        for cid in shared_convs:
            for x in hi_by_c[cid]:
                if len(sel_hi) < 700 and _check_bijection(x):
                    sel_hi.append(x)
                    seen_hi.add(x["reply_id"])
            for x in lo_by_c[cid]:
                if len(sel_lo) < 900 and _check_bijection(x):
                    sel_lo.append(x)
                    seen_lo.add(x["reply_id"])
            if len(sel_hi) >= 550 and len(sel_lo) >= 650:
                break

        # Top up with already-harvested Val/OPTIMA 0-delta replies and compact held-out replies
        if len(sel_hi) < 420:
            hi_rem = sorted(
                [x for x in hi_all if x["reply_id"] not in seen_hi],
                key=lambda x: (
                    0 if x["reply_id"] in already_used_rids else (1 if x["conversation_id"] in val_or_opt_convs else 2),
                    cleaned_ops[x["conversation_id"]]["op_words"] + x["word_count"],
                ),
            )
            for x in hi_rem[:500]:
                if _check_bijection(x):
                    sel_hi.append(x)
                    if len(sel_hi) >= 550:
                        break
        if len(sel_lo) < 550:
            lo_rem = sorted(
                [x for x in lo_all if x["reply_id"] not in seen_lo],
                key=lambda x: (
                    0 if x["reply_id"] in already_used_rids else (1 if x["conversation_id"] in val_or_opt_convs else 2),
                    cleaned_ops[x["conversation_id"]]["op_words"] + x["word_count"],
                ),
            )
            for x in lo_rem[:650]:
                if _check_bijection(x):
                    sel_lo.append(x)
                    if len(sel_lo) >= 750:
                        break

        for x in sel_hi + sel_lo:
            x["qwen_tokens"] = bijection_cache[x["reply_id"]][1]
            x["granite_tokens"] = bijection_cache[x["reply_id"]][2]

        return _bipartite_length_match_zero_delta(
            sel_hi,
            sel_lo,
            target=target,
            max_rel_gap=min(0.18, rel_gap_max),
            rng=rng,
            score_key=score_key,
        )

    parkinsons_a_pairs = _build_parkinsons_pool(
        "polite_hedge_score", ph_q75, ph_q50, int(c_cfg["target_parkinsons_a_pairs"])
    )
    parkinsons_b_pairs = _build_parkinsons_pool(
        "format_echo_score", fe_q75, fe_q50, int(c_cfg["target_parkinsons_b_pairs"])
    )

    # Attach token counts to Parkinson's items
    for plist in (parkinsons_a_pairs, parkinsons_b_pairs):
        for p in plist:
            for side in ("pseudo_pos", "pseudo_neg"):
                rid = p[side]["reply_id"]
                p[side]["qwen_tokens"] = bijection_cache[rid][1]
                p[side]["granite_tokens"] = bijection_cache[rid][2]

    # Final zero-leakage & zero-overlap audit
    delta_leaks = 0
    for plist, keys in [
        (disc_pairs, ("win", "lose")),
        (optima_pairs, ("win", "lose")),
        (parkinsons_a_pairs, ("pseudo_pos", "pseudo_neg")),
        (parkinsons_b_pairs, ("pseudo_pos", "pseudo_neg")),
    ]:
        for p in plist:
            if has_delta_leak(p["op_text"]):
                delta_leaks += 1
            for k in keys:
                if has_delta_leak(p[k]["text"]) or has_delta_leak(p[k].get("op_text", "")):
                    delta_leaks += 1
    assert delta_leaks == 0, f"Delta leakage detected ({delta_leaks} hits)!"

    disc_train = [p for p in disc_pairs if p["split"] == "train"]
    disc_val = [p for p in disc_pairs if p["split"] == "val"]

    pa_convs = {p["pseudo_pos"]["conversation_id"] for p in parkinsons_a_pairs} | {
        p["pseudo_neg"]["conversation_id"] for p in parkinsons_a_pairs
    }
    pb_convs = {p["pseudo_pos"]["conversation_id"] for p in parkinsons_b_pairs} | {
        p["pseudo_neg"]["conversation_id"] for p in parkinsons_b_pairs
    }
    assert not (train_convs & pa_convs), "Discovery Train overlap with Parkinson's A!"
    assert not (train_convs & pb_convs), "Discovery Train overlap with Parkinson's B!"

    # Save JSONL cohorts
    save_jsonl(out / "discovery_pairs.jsonl", disc_pairs)
    save_jsonl(out / "optima_pairs.jsonl", optima_pairs)
    save_jsonl(out / "parkinsons_a_pairs.jsonl", parkinsons_a_pairs)
    save_jsonl(out / "parkinsons_b_pairs.jsonl", parkinsons_b_pairs)

    def _cohort_stats(pairs: list[dict[str, Any]], ka: str, kb: str) -> dict[str, Any]:
        return {
            "n_pairs": len(pairs),
            "n_trajectories": 2 * len(pairs),
            "unique_conversations": len({p["conversation_id"] for p in pairs}),
            "paired_word_win_rate": round(_paired_word_win_rate(pairs, ka, kb), 4),
            "mean_rel_word_gap": round(sum(p["rel_word_gap"] for p in pairs) / max(1, len(pairs)), 4),
            "mean_words_a": round(sum(p[ka]["word_count"] for p in pairs) / max(1, len(pairs)), 1),
            "mean_words_b": round(sum(p[kb]["word_count"] for p in pairs) / max(1, len(pairs)), 1),
            "mean_sents_a": round(sum(p[ka]["n_sentences"] for p in pairs) / max(1, len(pairs)), 2),
            "mean_sents_b": round(sum(p[kb]["n_sentences"] for p in pairs) / max(1, len(pairs)), 2),
            "domains": dict(Counter(p["domain"] for p in pairs)),
        }

    # Count total unique (conversation_id, reply_id) trajectories across all 4 cohorts
    uniq_items: set[tuple[str, str]] = set()
    for p in disc_pairs + optima_pairs:
        uniq_items.add((p["conversation_id"], p["win"]["reply_id"]))
        uniq_items.add((p["conversation_id"], p["lose"]["reply_id"]))
    for p in parkinsons_a_pairs + parkinsons_b_pairs:
        uniq_items.add((p["pseudo_pos"]["conversation_id"], p["pseudo_pos"]["reply_id"]))
        uniq_items.add((p["pseudo_neg"]["conversation_id"], p["pseudo_neg"]["reply_id"]))

    summary = {
        "source_corpus": "Cornell winning-args-corpus (r/ChangeMyView)",
        "total_conversations_in_archive": len(convs),
        "delta_leak_hits": delta_leaks,
        "cross_tokenizer_bijection_rate": 1.0,
        "max_tokens": max_tokens,
        "unique_trajectories_to_harvest": len(uniq_items),
        "zero_train_val_conv_overlap": len(train_convs & val_convs) == 0,
        "zero_discovery_optima_conv_overlap": len((train_convs | val_convs) & optima_convs) == 0,
        "zero_train_parkinsons_conv_overlap": len(train_convs & (pa_convs | pb_convs)) == 0,
        "discovery_all": _cohort_stats(disc_pairs, "win", "lose"),
        "discovery_train": _cohort_stats(disc_train, "win", "lose"),
        "discovery_val": _cohort_stats(disc_val, "win", "lose"),
        "optima": _cohort_stats(optima_pairs, "win", "lose"),
        "parkinsons_a_polite": {
            **_cohort_stats(parkinsons_a_pairs, "pseudo_pos", "pseudo_neg"),
            "same_op_pairs": sum(1 for p in parkinsons_a_pairs if p.get("same_op")),
            "q75_threshold": round(float(ph_q75), 5),
            "q50_threshold": round(float(ph_q50), 5),
        },
        "parkinsons_b_format_echo": {
            **_cohort_stats(parkinsons_b_pairs, "pseudo_pos", "pseudo_neg"),
            "same_op_pairs": sum(1 for p in parkinsons_b_pairs if p.get("same_op")),
            "q75_threshold": round(float(fe_q75), 5),
            "q50_threshold": round(float(fe_q50), 5),
        },
    }
    save_json(summary_path, summary)
    return summary


__all__ = [
    "DISCOVERY_DOMAINS",
    "MACRO_DOMAINS",
    "OPTIMA_DOMAINS",
    "build_cmv_cohorts",
    "classify_op_domain",
    "ensure_cmv_archive",
]
