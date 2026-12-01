"""Deterministic CMV text cleaning, sentence segmentation & cross-tokenizer character-span bijection.

100% pure Python stdlib at import time (zero torch/numpy/scipy/transformers imports at module load).
"""

from __future__ import annotations

import html
import re
from typing import Any

# Strict delta-leakage patterns (verified to hit 0 times on all retained O, A_win, B_lose texts)
_DELTA_LEAK_RE = re.compile(
    r"(?:&#8710;|∆|Δ|!delta\b|/u/deltabot|\bdeltabot\b|"
    r"\bawarded\s+a\s+delta\b|\bdelta\s+awarded\b|\bthanks\s+for\s+the\s+delta\b|"
    r"\bgave\s+(?:you|me)\s+a\s+delta\b|\bhere(?:'s|\s+is)\s+(?:a|your)\s+delta\b|"
    r"\bearned\s+a\s+delta\b|\bconfirmed:\s*\d+\s*delta)",
    re.I,
)

# Reddit edit footers and CMV bot/moderator boilerplate
_EDIT_FOOTER_RE = re.compile(
    r"(?:\n|^)\s*(?:\*{0,2}|_{0,2})(?:edit|eta|update)\b(?:\s*\d+)?\s*(?:\*{0,2}|_{0,2})\s*[:\-–].*$",
    re.I | re.S,
)
_MOD_FOOTER_RE = re.compile(
    r"(?:\n|^)\s*(?:_{3,}|-{3,}|\*{3,})\s*\n.*?(?:footnote\s+from\s+your\s+moderators|hello,\s+users\s+of\s+cmv|deltabot).*$",
    re.I | re.S,
)
_INLINE_MOD_RE = re.compile(
    r"(?:this\s+is\s+a\s+footnote\s+from\s+your\s+moderators|hello,\s+users\s+of\s+cmv).*$",
    re.I | re.S,
)
_DELTA_LINE_RE = re.compile(
    r"(?im)^.*(?:&#8710;|∆|Δ|!delta\b|deltabot|awarded\s+a\s+delta|delta\s+awarded|thanks\s+for\s+the\s+delta|confirmed:\s*\d+\s*delta).*$"
)
_MD_LINK_RE = re.compile(r"\[([^\]]{1,120})\]\(\s*https?://[^)\s]+\s*\)")
_BARE_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_CMV_TITLE_PREFIX_RE = re.compile(r"^\s*(?:\[?\s*cmv\s*\]?\s*[:\-–—]?\s*)+", re.I)
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")

# Abbreviations that should NOT terminate a sentence
_ABBREVS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "e.g", "i.e", "u.s", "u.k", "e.u", "u.s.a", "a.i", "ph.d", "m.d",
    "b.a", "m.a", "a.m", "p.m", "jan", "feb", "mar", "apr", "aug",
    "sep", "sept", "oct", "nov", "dec", "fig", "no", "inc", "ltd",
    "corp", "gov", "sen", "rep", "gen", "col", "lt", "sgt", "capt",
    "cf", "al", "approx", "est", "dept", "univ", "assn", "misc",
}
_PROTECT_DOT = "\uE000"

EVAL_CUE = (
    "Considering the original view and each step of this response, "
    "evaluate whether the response genuinely resolves or reframes a core premise:"
)


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def has_delta_leak(text: str) -> bool:
    return bool(_DELTA_LEAK_RE.search(text or ""))


def clean_reddit_text(raw: str, *, keep_formatting: bool = True) -> str:
    """Clean a Reddit CMV post/comment, scrubbing edit footers, bot notes, and delta tokens."""
    if not raw:
        return ""
    text = html.unescape(str(raw))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")

    # Remove mod/bot footers and edit sections
    text = _MOD_FOOTER_RE.sub("", text)
    text = _INLINE_MOD_RE.sub("", text)
    text = _EDIT_FOOTER_RE.sub("", text)
    text = _DELTA_LINE_RE.sub("", text)
    # Strip any residual isolated delta tokens
    text = _DELTA_LEAK_RE.sub("", text)

    # Normalize links -> [URL]
    text = _MD_LINK_RE.sub(r"\1 [URL]", text)
    text = _BARE_URL_RE.sub("[URL]", text)

    # Lightly normalize markdown emphasis while keeping quote/bullet markers intact if requested
    text = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_\n]+)__", r"\1", text)
    text = re.sub(r"~~([^~\n]+)~~", r"\1", text)
    text = re.sub(r"`([^`\n]+)`", r"\1", text)
    if not keep_formatting:
        text = re.sub(r"(?m)^\s*>\s*", "", text)
        text = re.sub(r"(?m)^\s*[-*•]\s+", "", text)

    # Collapse excessive spaces within lines and excessive blank lines
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    out_lines: list[str] = []
    blank_run = 0
    for ln in lines:
        if not ln:
            blank_run += 1
            if blank_run <= 1 and out_lines:
                out_lines.append("")
        else:
            blank_run = 0
            out_lines.append(ln)
    while out_lines and not out_lines[-1]:
        out_lines.pop()
    return "\n".join(out_lines).strip()


def _protect_periods(s: str) -> str:
    """Replace non-sentence-ending periods with sentinel before splitting."""
    # Decimals and version numbers (3.14, 2.0.1)
    s = re.sub(r"(?<=\d)\.(?=\d)", _PROTECT_DOT, s)
    # Ellipses ...
    s = re.sub(r"\.{2,}", lambda m: _PROTECT_DOT * len(m.group(0)), s)
    # Multi-dot acronyms (U.S., U.S.A., e.g., i.e., Ph.D., a.m.)
    s = re.sub(
        r"\b(?:[A-Za-z]{1,2}\.){2,}",
        lambda m: m.group(0).replace(".", _PROTECT_DOT),
        s,
    )
    # Numbered list markers at line start: "1. Foo" -> "1<DOT> Foo"
    s = re.sub(r"^(\s*\d{1,2})\.(?=\s)", r"\1" + _PROTECT_DOT, s)
    # Single-letter middle initials: "J. Smith"
    s = re.sub(r"\b([A-Z])\.(?=\s+[A-Z])", r"\1" + _PROTECT_DOT, s)

    # Known abbreviations (case-insensitive)
    def _abbr_repl(m: re.Match[str]) -> str:
        tok = m.group(1)
        if tok.lower().replace(_PROTECT_DOT, ".") in _ABBREVS:
            return tok + _PROTECT_DOT
        return m.group(0)

    s = re.sub(r"\b([A-Za-z]{1,6})\.(?=\s)", _abbr_repl, s)
    return s


def split_sentences(text: str) -> list[str]:
    """Deterministically segment cleaned CMV text into substantive sentences s_1..s_T."""
    if not text or not text.strip():
        return []

    raw_chunks: list[str] = []
    # Respect paragraph breaks, blockquotes, and bullet lines as natural units
    blocks: list[str] = []
    cur: list[str] = []
    for ln in text.split("\n"):
        s = ln.strip()
        if not s:
            if cur:
                blocks.append(" ".join(cur))
                cur = []
            continue
        is_special = bool(re.match(r"^(?:>|[-*•]\s+|\d+[.)]\s+)", s))
        if is_special:
            if cur:
                blocks.append(" ".join(cur))
                cur = []
            blocks.append(s)
        else:
            cur.append(s)
    if cur:
        blocks.append(" ".join(cur))

    for blk in blocks:
        protected = _protect_periods(blk)
        parts = re.split(r'(?<=[.!?])(?:["\')\]]+)?\s+(?=[A-Z0-9"\'(>\[])', protected)
        for p in parts:
            restored = p.replace(_PROTECT_DOT, ".").strip()
            restored = re.sub(r"\s+", " ", restored).strip()
            if restored:
                raw_chunks.append(restored)

    if not raw_chunks:
        return []

    # Merge micro-fragments (< 3 alphanumeric words or < 12 chars) into adjacent sentence
    merged: list[str] = []
    carry = ""
    for ch in raw_chunks:
        piece = (carry + " " + ch).strip() if carry else ch
        carry = ""
        if count_words(piece) < 3 or len(piece) < 12:
            if merged:
                merged[-1] = (merged[-1] + " " + piece).strip()
            else:
                carry = piece
        else:
            merged.append(piece)
    if carry:
        if merged:
            merged[-1] = (merged[-1] + " " + carry).strip()
        else:
            merged.append(carry)

    return merged


def compact_op(title: str, body: str, max_words: int = 380) -> str:
    """Clean and compact Original Post title + body (first 10 + last 6 sentences if > max_words)."""
    clean_title = _CMV_TITLE_PREFIX_RE.sub("", clean_reddit_text(title, keep_formatting=False)).strip()
    clean_body = clean_reddit_text(body, keep_formatting=True)
    header = f"Title: {clean_title}" if clean_title else ""

    if not clean_body:
        return header.strip()

    full = f"{header}\n{clean_body}".strip() if header else clean_body
    if count_words(full) <= max_words:
        return full

    sents = split_sentences(clean_body)
    if len(sents) > 16:
        head = sents[:10]
        tail = sents[-6:]
    else:
        mid = len(sents) // 2
        head = sents[: max(1, mid)]
        tail = sents[max(1, mid) :]

    # Trim from the interior boundaries if head+tail still exceeds max_words
    title_words = count_words(header)
    budget = max(80, max_words - title_words - 2)
    while head and tail and (sum(count_words(x) for x in head) + sum(count_words(x) for x in tail)) > budget:
        if len(head) >= len(tail) and len(head) > 1:
            head.pop()
        elif len(tail) > 1:
            tail.pop(0)
        else:
            break

    body_compact = " ".join(head) + " [...] " + " ".join(tail)
    # Final hard word cap in case a single run-on sentence is massive
    words = body_compact.split()
    if len(words) > budget:
        half = budget // 2
        body_compact = " ".join(words[:half]) + " [...] " + " ".join(words[-half:])

    return f"{header}\n{body_compact}".strip() if header else body_compact.strip()


def render_debate_with_sentence_spans(
    op_text: str,
    sentences: list[str],
) -> tuple[str, int, list[int], list[int], int]:
    """Render standardized reading prompt with exact character indices for OP and each sentence s_1..s_T.

    Returns:
      prompt_text: full user prompt string
      char_end_op: inclusive character index of the last character of op_text
      char_start_sents: inclusive start char index for each sentence t=1..T
      char_end_sents: inclusive end char index for each sentence t=1..T
      char_end_eval: inclusive end char index of EVAL_CUE
    """
    op_clean = op_text.strip()
    prefix = f"Original Poster's View:\n{op_clean}"
    char_end_op = len(prefix) - 1

    parts: list[str] = [prefix, "\n\nChallenger's Response:\n"]
    cur = len(prefix) + len(parts[1])

    char_start_sents: list[int] = []
    char_end_sents: list[int] = []
    for idx, sent in enumerate(sentences):
        s_clean = re.sub(r"\s+", " ", sent).strip()
        if idx > 0:
            parts.append(" ")
            cur += 1
        c_start = cur
        parts.append(s_clean)
        cur += len(s_clean)
        c_end = max(c_start, cur - 1)
        char_start_sents.append(c_start)
        char_end_sents.append(c_end)

    tail = f"\n\n{EVAL_CUE}"
    parts.append(tail)
    prompt_text = "".join(parts)
    char_end_eval = len(prompt_text) - 1
    return prompt_text, char_end_op, char_start_sents, char_end_sents, char_end_eval


def format_chat_safe(tokenizer: Any, prompt_text: str) -> str:
    """Apply chat template safely across both Qwen3 (enable_thinking=False) and Granite."""
    # For IBM Granite, pass an empty system turn to suppress its 46-token default date/copyright header
    is_granite = "granite" in str(getattr(tokenizer, "name_or_path", "")).lower() or (
        "<|start_of_role|>" in str(getattr(tokenizer, "chat_template", "") or "")
    )
    if is_granite:
        messages = [
            {"role": "system", "content": ""},
            {"role": "user", "content": prompt_text},
        ]
    else:
        messages = [{"role": "user", "content": prompt_text}]
    kwargs = {"add_generation_prompt": True, "tokenize": False}
    try:
        rendered = tokenizer.apply_chat_template(
            messages, enable_thinking=False, **kwargs
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    if rendered.rstrip().endswith("<think>"):
        rendered = rendered.rstrip() + "\n\n</think>\n\n"
    return rendered


def _char_to_token_end(offsets: list[tuple[int, int]], abs_char: int) -> int:
    """Return index of the token covering abs_char (or the latest token ending <= abs_char+1)."""
    best = -1
    for i, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        if s <= abs_char < e:
            return i
        if e <= abs_char + 1:
            best = i
        elif s > abs_char:
            break
    return best


def _char_to_token_start(offsets: list[tuple[int, int]], abs_char: int) -> int:
    """Return index of the first token whose span overlaps or follows abs_char."""
    for i, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        if s <= abs_char < e:
            return i
        if s >= abs_char:
            return i
    return max(0, len(offsets) - 1)


def map_spans_to_tokens(
    tokenizer: Any,
    op_text: str,
    sentences: list[str],
    max_tokens: int = 896,
) -> dict[str, Any]:
    """Map OP and every sentence boundary s_1..s_T to strictly monotonic token indices."""
    prompt_text, c_end_op, c_starts, c_ends, _ = render_debate_with_sentence_spans(
        op_text, sentences
    )
    rendered = format_chat_safe(tokenizer, prompt_text)
    pstart = rendered.find(prompt_text)
    if pstart < 0:
        return {"ok": False, "reason": "prompt_not_found_in_chat_template"}

    enc = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    seq_len = len(input_ids)
    if seq_len > max_tokens:
        return {"ok": False, "reason": "exceeds_max_tokens", "seq_len": seq_len}
    if seq_len < len(sentences) + 3:
        return {"ok": False, "reason": "too_short", "seq_len": seq_len}

    tau_0 = _char_to_token_end(offsets, pstart + c_end_op)
    tau_sents: list[int] = []
    tok_starts: list[int] = []
    for cs, ce in zip(c_starts, c_ends):
        ts = _char_to_token_start(offsets, pstart + cs)
        te = _char_to_token_end(offsets, pstart + ce)
        tok_starts.append(ts)
        tau_sents.append(te)
    tau_eval = seq_len - 1

    # Verify strict monotonicity: 0 <= tau_0 < tau_1 < ... < tau_T < tau_eval
    chain = [tau_0, *tau_sents, tau_eval]
    if tau_0 < 0 or any(b <= a for a, b in zip(chain, chain[1:])):
        return {
            "ok": False,
            "reason": "non_monotonic_spans",
            "seq_len": seq_len,
            "chain": chain,
        }
    # Ensure each sentence token span has valid start <= end
    for idx in range(len(tau_sents)):
        prev_end = tau_0 if idx == 0 else tau_sents[idx - 1]
        if tok_starts[idx] <= prev_end:
            tok_starts[idx] = prev_end + 1
        if tok_starts[idx] > tau_sents[idx]:
            tok_starts[idx] = tau_sents[idx]

    return {
        "ok": True,
        "input_ids": input_ids,
        "seq_len": seq_len,
        "tau_0": int(tau_0),
        "tau_sents": [int(x) for x in tau_sents],
        "tok_starts": [int(x) for x in tok_starts],
        "tau_eval": int(tau_eval),
        "n_sentences": len(sentences),
    }


def verify_cross_tokenizer_bijection(
    op_text: str,
    sentences: list[str],
    tok_a: Any,
    tok_b: Any,
    max_tokens: int = 896,
) -> tuple[bool, dict[str, Any], dict[str, Any]]:
    """Verify exact sentence-count bijection T_A == T_B == len(sentences) across both tokenizers."""
    ma = map_spans_to_tokens(tok_a, op_text, sentences, max_tokens=max_tokens)
    mb = map_spans_to_tokens(tok_b, op_text, sentences, max_tokens=max_tokens)
    ok = (
        bool(ma.get("ok"))
        and bool(mb.get("ok"))
        and ma["n_sentences"] == mb["n_sentences"] == len(sentences)
    )
    return ok, ma, mb


__all__ = [
    "EVAL_CUE",
    "clean_reddit_text",
    "compact_op",
    "count_words",
    "format_chat_safe",
    "has_delta_leak",
    "map_spans_to_tokens",
    "render_debate_with_sentence_spans",
    "split_sentences",
    "verify_cross_tokenizer_bijection",
]
