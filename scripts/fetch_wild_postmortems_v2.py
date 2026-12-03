#!/usr/bin/env python3
"""Campaign C Track C1 ETL: Expanded Authentic Multi-Industry Postmortem Corpus v2 (N = 480-600).

Builds ``artifacts/wave4_discovery/wild_v2/wild_corpus_v2.jsonl`` + ``wild_corpus_v2_audit.json``:
  - Seeds read-only from Manifest #14's 280 verified authentic primary-source incidents
    (NEVER modifying a single byte of ``artifacts/wild_postmortem_atlas/``) and fetches
    fresh, strictly deduplicated authentic public records from the exact same official APIs
    (Wikimedia Wikitech, GitLab Infra Production, Google Cloud Status, openFDA Device Recalls
    & Events, UK GOV.UK AAIB/RAIB/MAIB, and U.S. NRC Event Notifications) to reach
    ``target_per_industry = 130`` (``N = 520`` total; ``>= 42%`` strictly post-cutoff
    ``incident_date >= 2025-08-01``).
  - Enforces 100% verified ``https://`` ``source_url``, deterministic ``mask_entities``,
    exact deduplication on ``(raw_text_sha256, source_url, text_prefix)``, >= 14.0 GiB
    free disk, and 15/15 SHA-256 archives intact at entry and exit.
  - Zero PyTorch / GPU imports.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.system_atlas.wild_corpus_etl import (  # noqa: E402
    CUTOFF_DATE,
    INDUSTRIES,
    WILD_OUT_DIR,
    _assemble_record,
    _fetch_gcp_status_sre,
    _fetch_gitlab_sre,
    _fetch_wikitech_sre,
    _http_get_json,
    _http_get_text,
    _parse_nrc_daily_page,
    _split_fda_actions,
    load_wild_corpus,
    normalize_whitespace,
    split_sentences,
    strip_html,
    word_count,
)
from neural_mri.wave3_archives import verify_all_15_archives  # noqa: E402
from neural_mri.wave4_discovery import (  # noqa: E402
    WAVE4_OUT_DIR,
    assert_disk_headroom,
    save_json,
    save_jsonl,
)

WILD_V2_DIR = WAVE4_OUT_DIR / "wild_v2"


def _fetch_openfda_expanded(
    *,
    existing_keys: set[str],
    target_post: int = 80,
    target_pre: int = 85,
    fetch_log: dict[str, Any],
) -> list[dict[str, Any]]:
    """Fetch expanded openFDA device recalls + MDR malfunction events (post & pre cutoff)."""
    import json

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_prefs: set[str] = set(existing_keys)

    recall_windows = [
        ("post", target_post, "event_date_initiated:[20250801+TO+20261202]"),
        ("pre", target_pre, "event_date_initiated:[20220101+TO+20250731]"),
    ]
    for split_name, quota, q_range in recall_windows:
        got = 0
        for skip in range(0, 3200, 100):
            if got >= quota:
                break
            u = f"https://api.fda.gov/device/recall.json?search={q_range}&limit=100&skip={skip}"
            try:
                j = _http_get_json(u, sleep_s=0.05)
            except Exception as exc:
                fetch_log.setdefault("errors", []).append(f"openfda_v2_recall_{split_name}_{skip}: {exc}")
                break
            results = j.get("results") or []
            if not results:
                break
            for r in results:
                if got >= quota:
                    break
                ev_num = str(r.get("res_event_number") or r.get("cfres_id") or "")
                if ev_num and ev_num in seen_ids:
                    continue
                dt = str(r.get("event_date_initiated") or r.get("report_date") or "")[:10]
                if len(dt) == 8 and dt.isdigit():
                    dt = f"{dt[:4]}-{dt[4:6]}-{dt[6:8]}"
                reason = normalize_whitespace(r.get("reason_for_recall") or "")
                prod = normalize_whitespace(r.get("product_description") or "")
                root_c = normalize_whitespace(r.get("root_cause_description") or "")
                action = normalize_whitespace(r.get("action") or "")
                if word_count(reason) < 24 or word_count(action) < 14:
                    continue
                pref = reason.lower()[:90]
                if pref in seen_prefs:
                    continue

                prod_head = " ".join(prod.split()[:70])
                narr_parts = [
                    f"Medical device operational context: {prod_head}.",
                    f"Failure mechanism and clinical hazard: {reason}",
                ]
                if root_c:
                    narr_parts.append(f"Manufacturer root cause classification: {root_c}.")
                narrative = " ".join(narr_parts)
                if word_count(narrative) < 120:
                    continue
                cfres = r.get("cfres_id") or ev_num
                url = f"https://api.fda.gov/device/recall.json?search=cfres_id:{urllib.parse.quote(str(cfres))}"
                raw_verb = json.dumps(
                    {
                        "cfres_id": cfres,
                        "res_event_number": ev_num,
                        "event_date_initiated": dt,
                        "product_description": prod,
                        "reason_for_recall": reason,
                        "root_cause_description": root_c,
                        "action": action,
                    },
                    sort_keys=True,
                )
                rec = _assemble_record(
                    industry="Medical_Device_Healthcare",
                    source_dataset="openfda_device_recall",
                    source_url=url,
                    title=f"FDA Device Recall {ev_num or cfres}: {' '.join(reason.split()[:12])}",
                    incident_date=dt,
                    raw_verbatim=raw_verb,
                    narrative_clean=narrative,
                    remedy_candidates=_split_fda_actions(action),
                )
                if rec is not None:
                    seen_ids.add(ev_num)
                    seen_prefs.add(pref)
                    records.append(rec)
                    got += 1
        fetch_log[f"openfda_v2_recall_{split_name}"] = got

    event_windows = [
        ("post", 45, "date_of_event:[20250801+TO+20261202]+AND+event_type:Malfunction"),
        ("pre", 45, "date_of_event:[20230101+TO+20250731]+AND+event_type:Malfunction"),
    ]
    for split_name, quota, q_str in event_windows:
        got = 0
        for skip in range(0, 1500, 100):
            if got >= quota:
                break
            u = f"https://api.fda.gov/device/event.json?search={q_str}&limit=100&skip={skip}"
            try:
                j = _http_get_json(u, sleep_s=0.05)
            except Exception as exc:
                fetch_log.setdefault("errors", []).append(f"openfda_v2_event_{split_name}_{skip}: {exc}")
                break
            results = j.get("results") or []
            if not results:
                break
            for ev in results:
                if got >= quota:
                    break
                mdr_key = str(ev.get("mdr_report_key") or ev.get("report_number") or "")
                if not mdr_key or mdr_key in seen_ids:
                    continue
                dt_raw = str(ev.get("date_of_event") or "")
                if len(dt_raw) != 8 or not dt_raw.isdigit():
                    continue
                dt = f"{dt_raw[:4]}-{dt_raw[4:6]}-{dt_raw[6:8]}"
                mdr_texts = ev.get("mdr_text") or []
                desc_parts, mfr_parts = [], []
                for mt in mdr_texts:
                    txt = normalize_whitespace(mt.get("text") or "")
                    if not txt or "no further information" in txt.lower():
                        continue
                    if txt.isupper() and len(txt) > 40:
                        txt = ". ".join(s.strip().capitalize() for s in txt.split(". "))
                    if "manufacturer" in (mt.get("text_type_code") or "").lower():
                        mfr_parts.append(txt)
                    else:
                        desc_parts.append(txt)
                combined = " ".join(desc_parts + mfr_parts).strip()
                if word_count(combined) < 140:
                    continue
                pref = combined.lower()[:90]
                if pref in seen_prefs:
                    continue
                rem_cands = [
                    sent
                    for sent in split_sentences(" ".join(mfr_parts))
                    if re.search(
                        r"\b(?:replaced|repaired|updated|recalibrated|corrected|preventive|corrective|"
                        r"training|retrained|notified|instructions|software update|firmware|redesigned)\b",
                        sent,
                        flags=re.I,
                    )
                ]
                dev_list = ev.get("device") or []
                gen_name = (dev_list[0].get("generic_name") or "Medical Device") if dev_list else "Medical Device"
                url = f"https://api.fda.gov/device/event.json?search=mdr_report_key:{urllib.parse.quote(mdr_key)}"
                raw_verb = json.dumps(
                    {"mdr_report_key": mdr_key, "date_of_event": dt, "generic_name": gen_name, "mdr_text": mdr_texts},
                    sort_keys=True,
                )
                rec = _assemble_record(
                    industry="Medical_Device_Healthcare",
                    source_dataset="openfda_device_event",
                    source_url=url,
                    title=f"FDA MDR {mdr_key}: {gen_name[:70]}",
                    incident_date=dt,
                    raw_verbatim=raw_verb,
                    narrative_clean=combined,
                    remedy_candidates=rem_cands,
                )
                if rec is not None:
                    seen_ids.add(mdr_key)
                    seen_prefs.add(pref)
                    records.append(rec)
                    got += 1
        fetch_log[f"openfda_v2_event_{split_name}"] = got
    return records


def _fetch_govuk_expanded(
    *,
    existing_urls: set[str],
    fetch_log: dict[str, Any],
) -> list[dict[str, Any]]:
    """Fetch expanded GOV.UK AAIB / RAIB / MAIB official occurrence reports."""
    records: list[dict[str, Any]] = []
    seen_urls: set[str] = set(existing_urls)
    branch_specs = [
        ("aaib_report", "govuk_aaib_report", 32, 42, [0, 150, 300]),
        ("raib_report", "govuk_raib_report", 18, 28, [0, 120, 240]),
        ("maib_report", "govuk_maib_report", 18, 28, [0, 120, 240]),
    ]
    for doc_type, ds_name, q_post, q_pre, starts in branch_specs:
        got_post = 0
        got_pre = 0
        candidate_links: list[tuple[str, str]] = []
        cand_seen: set[str] = set()
        for st in starts:
            s_url = (
                f"https://www.gov.uk/api/search.json?filter_document_type={doc_type}"
                f"&order=-public_timestamp&count=120&start={st}"
            )
            try:
                sj = _http_get_json(s_url, sleep_s=0.04)
            except Exception as exc:
                fetch_log.setdefault("errors", []).append(f"govuk_v2_search_{doc_type}_{st}: {exc}")
                continue
            for item in sj.get("results", []):
                link = item.get("link") or ""
                full = f"https://www.gov.uk{link}"
                if link and full not in seen_urls and full not in cand_seen:
                    cand_seen.add(full)
                    candidate_links.append((link, item.get("title") or link))

        def _fetch_one(args: tuple[str, str]) -> tuple[str, str, dict[str, Any] | None]:
            lnk, ttl = args
            try:
                return lnk, ttl, _http_get_json(f"https://www.gov.uk/api/content{lnk}", sleep_s=0.02)
            except Exception:
                return lnk, ttl, None

        for b0 in range(0, len(candidate_links), 24):
            if got_post >= q_post and got_pre >= q_pre:
                break
            batch = candidate_links[b0 : b0 + 24]
            with ThreadPoolExecutor(max_workers=6) as ex:
                fetched = list(ex.map(_fetch_one, batch))
            for link, item_title, cj in fetched:
                if got_post >= q_post and got_pre >= q_pre:
                    break
                if cj is None:
                    continue
                full_url = f"https://www.gov.uk{link}"
                if full_url in seen_urls:
                    continue
                det = cj.get("details") or {}
                meta = det.get("metadata") or {}
                occ = str(meta.get("date_of_occurrence") or "")[:10]
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", occ):
                    continue
                is_post = occ >= CUTOFF_DATE
                if is_post and got_post >= q_post:
                    continue
                if (not is_post) and got_pre >= q_pre:
                    continue
                body_html = det.get("body") or ""
                if not body_html:
                    continue
                plain = strip_html(body_html)
                plain = re.split(r"\bDownload\s+(?:report|bulletin|glossary|statement)\b", plain, maxsplit=1, flags=re.I)[0]
                plain = re.sub(r"^Accident\s+Investigation\s+Report\s+\d+/\d{4}.*?Summary\s*", "", plain, flags=re.S | re.I)
                plain = re.sub(r"^R\d+_\d+_[^\n]+\n", "", plain)
                parts = re.split(
                    r"(?:^|\n)\s*(?:Recommendations?|Safety\s+actions?(?:\s+taken)?|Safety\s+lessons?|Action\s+taken)\s*(?:\n|:)",
                    plain,
                    maxsplit=1,
                    flags=re.I,
                )
                narr = parts[0].strip()
                rem_block = parts[1].strip() if len(parts) > 1 else ""
                remedy_items: list[str] = []
                if rem_block:
                    for para in [p.strip() for p in rem_block.split("\n") if word_count(p) >= 6]:
                        remedy_items.extend(split_sentences(para))
                rec = _assemble_record(
                    industry="Aviation_Transport",
                    source_dataset=ds_name,
                    source_url=full_url,
                    title=cj.get("title") or item_title,
                    incident_date=occ,
                    raw_verbatim=body_html,
                    narrative_clean=narr,
                    remedy_candidates=remedy_items,
                )
                if rec is not None:
                    seen_urls.add(full_url)
                    records.append(rec)
                    if is_post:
                        got_post += 1
                    else:
                        got_pre += 1
        fetch_log[f"govuk_v2_{doc_type}"] = {"post": got_post, "pre": got_pre}
    return records


def _fetch_nrc_expanded(
    *,
    existing_urls: set[str],
    target_post: int = 75,
    target_pre: int = 75,
    fetch_log: dict[str, Any],
) -> list[dict[str, Any]]:
    """Fetch expanded U.S. NRC Power Reactor & Industrial Event Notifications."""
    records: list[dict[str, Any]] = []
    seen_urls: set[str] = set(existing_urls)
    seen_prefs: set[str] = set()
    daily_post: list[str] = []
    daily_pre: list[str] = []

    for yr in ("2026", "2025", "2024", "2023"):
        idx_url = f"https://www.nrc.gov/reading-rm/doc-collections/event-status/event/{yr}/index.html"
        try:
            idx_html = _http_get_text(idx_url, sleep_s=0.05)
        except Exception as exc:
            fetch_log.setdefault("errors", []).append(f"nrc_v2_idx_{yr}: {exc}")
            continue
        links = re.findall(rf'href="([^"]*{yr}\d{{4}}en(?:\.html)?)"', idx_html, flags=re.I)
        seen_l: set[str] = set()
        for lnk in links:
            full = ("https://www.nrc.gov" + lnk) if lnk.startswith("/") else lnk
            if full in seen_l:
                continue
            seen_l.add(full)
            m_d = re.search(r"(\d{4})(\d{2})(\d{2})en", full)
            if not m_d:
                continue
            d_iso = f"{m_d.group(1)}-{m_d.group(2)}-{m_d.group(3)}"
            if d_iso >= CUTOFF_DATE:
                daily_post.append(full)
            else:
                daily_pre.append(full)

    def _fetch_page(u: str) -> tuple[str, str]:
        try:
            return u, _http_get_text(u, sleep_s=0.02)
        except Exception:
            return u, ""

    for split_name, urls, quota in (
        ("post", (daily_post[1::2] + daily_post[::2])[:260], target_post),
        ("pre", (daily_pre[1::3] + daily_pre[2::3] + daily_pre[::3])[:260], target_pre),
    ):
        got = 0
        for b0 in range(0, len(urls), 18):
            if got >= quota:
                break
            with ThreadPoolExecutor(max_workers=6) as ex:
                fetched = list(ex.map(_fetch_page, urls[b0 : b0 + 18]))
            for page_url, p_html in fetched:
                if got >= quota or not p_html:
                    break
                for blk in _parse_nrc_daily_page(page_url, p_html):
                    if got >= quota:
                        break
                    if blk["source_url"] in seen_urls:
                        continue
                    dt = blk["incident_date"]
                    if split_name == "post" and dt < CUTOFF_DATE:
                        continue
                    if split_name == "pre" and dt >= CUTOFF_DATE:
                        continue
                    pref = blk["event_text"].lower()[:90]
                    if pref in seen_prefs:
                        continue
                    rec = _assemble_record(
                        industry="Energy_Industrial_Grid",
                        source_dataset="nrc_event_notifications",
                        source_url=blk["source_url"],
                        title=blk["title"],
                        incident_date=dt,
                        raw_verbatim=blk["raw_block"],
                        narrative_clean=blk["event_text"],
                        remedy_candidates=[],
                    )
                    if rec is not None:
                        seen_urls.add(blk["source_url"])
                        seen_prefs.add(pref)
                        records.append(rec)
                        got += 1
        fetch_log[f"nrc_v2_{split_name}"] = got
    return records


def _fetch_sre_expanded(*, fetch_log: dict[str, Any]) -> list[dict[str, Any]]:
    """Fetch expanded Software/Cloud SRE incidents (Wikitech + GitLab Infra + GCP Status)."""
    out: list[dict[str, Any]] = []
    out.extend(_fetch_wikitech_sre(max_pre=100, max_post=45, fetch_log=fetch_log))
    out.extend(_fetch_gitlab_sre(max_post=95, max_pre=45, fetch_log=fetch_log))
    out.extend(_fetch_gcp_status_sre(fetch_log=fetch_log))
    return out


def _select_v2_industry(
    v1_seed: list[dict[str, Any]],
    new_cands: list[dict[str, Any]],
    *,
    target_total: int = 130,
    max_post: int = 72,
) -> list[dict[str, Any]]:
    """Deduplicate and select balanced Pre + Post records per industry, preserving all v1 seeds."""
    seen_sha: set[str] = set()
    seen_url: set[str] = set()
    seen_pref: set[str] = set()
    uniq: list[dict[str, Any]] = []

    def _try_add(r: dict[str, Any]) -> bool:
        url = str(r.get("source_url") or "")
        if not url.startswith("https://"):
            return False
        sha = str(r.get("raw_text_sha256") or "")
        pref = str(r.get("crisis_text_masked") or "").lower()[:90]
        if sha in seen_sha or url in seen_url or pref in seen_pref:
            return False
        seen_sha.add(sha)
        seen_url.add(url)
        seen_pref.add(pref)
        uniq.append(r)
        return True

    # Seed first with locked v1 records (exact copy, zero mutation of v1 file)
    for r in v1_seed:
        _try_add(dict(r))
    # Sort new candidates deterministically by (incident_date desc, source_url)
    for r in sorted(new_cands, key=lambda x: (x["incident_date"], x["source_url"]), reverse=True):
        _try_add(r)

    post_pool = [r for r in uniq if r["is_post_cutoff"]]
    pre_pool = [r for r in uniq if not r["is_post_cutoff"]]

    n_post = min(len(post_pool), max_post)
    n_pre = min(len(pre_pool), target_total - n_post)
    # Top up from whichever pool has extra if one fell short
    if n_post + n_pre < target_total:
        if len(post_pool) > n_post:
            n_post = min(len(post_pool), target_total - n_pre)
        elif len(pre_pool) > n_pre:
            n_pre = min(len(pre_pool), target_total - n_post)

    chosen = post_pool[:n_post] + pre_pool[:n_pre]
    chosen.sort(key=lambda r: (r["incident_date"], r["source_dataset"], r["raw_text_sha256"]))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch expanded N=480-600 wild postmortem corpus v2.")
    parser.add_argument("--target-per-industry", type=int, default=130)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_jsonl = WILD_V2_DIR / "wild_corpus_v2.jsonl"
    out_audit = WILD_V2_DIR / "wild_corpus_v2_audit.json"
    if not args.force and out_jsonl.is_file() and out_audit.is_file():
        print(f"[wild-v2-etl] Already exists: {out_jsonl}", flush=True)
        return

    t0 = time.perf_counter()
    free_before = assert_disk_headroom("wild_v2_etl_start")
    arch_in = verify_all_15_archives(full_hash=True)
    assert arch_in["all_intact"] and arch_in["manifests_verified"] == 15

    # Seed read-only from locked Manifest #14 wild_corpus.jsonl (280 records)
    v1_records = load_wild_corpus(WILD_OUT_DIR)
    v1_by_ind: dict[str, list[dict[str, Any]]] = {ind: [] for ind in INDUSTRIES}
    for r in v1_records:
        v1_by_ind[r["industry"]].append(r)

    existing_urls = {str(r["source_url"]) for r in v1_records}
    existing_prefs = {str(r["crisis_text_masked"]).lower()[:90] for r in v1_records}
    fetch_log: dict[str, Any] = {}

    print(f"[wild-v2-etl] Seeded {len(v1_records)} v1 records. Fetching fresh primary-source records concurrently across 4 industries...", flush=True)
    log_sre: dict[str, Any] = {}
    log_med: dict[str, Any] = {}
    log_trn: dict[str, Any] = {}
    log_nrg: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_sre = ex.submit(_fetch_sre_expanded, fetch_log=log_sre)
        f_med = ex.submit(_fetch_openfda_expanded, existing_keys=existing_prefs, fetch_log=log_med)
        f_trn = ex.submit(_fetch_govuk_expanded, existing_urls=existing_urls, fetch_log=log_trn)
        f_nrg = ex.submit(_fetch_nrc_expanded, existing_urls=existing_urls, fetch_log=log_nrg)
        sre_new = f_sre.result()
        med_new = f_med.result()
        trn_new = f_trn.result()
        nrg_new = f_nrg.result()

    for lg in (log_sre, log_med, log_trn, log_nrg):
        for k, v in lg.items():
            if k == "errors":
                fetch_log.setdefault("errors", []).extend(v)
            else:
                fetch_log[k] = v

    print(
        f"[wild-v2-etl] Fetched in {time.perf_counter()-t0:.1f}s | "
        f"SRE={len(sre_new)}, Med={len(med_new)}, Av={len(trn_new)}, Grid={len(nrg_new)}",
        flush=True,
    )

    cands_by_ind = {
        "Software_Cloud_SRE": sre_new,
        "Medical_Device_Healthcare": med_new,
        "Aviation_Transport": trn_new,
        "Energy_Industrial_Grid": nrg_new,
    }

    final_records: list[dict[str, Any]] = []
    max_post_ind = int(round(0.56 * args.target_per_industry))
    for ind in INDUSTRIES:
        sel = _select_v2_industry(
            v1_by_ind[ind],
            cands_by_ind[ind],
            target_total=args.target_per_industry,
            max_post=max_post_ind,
        )
        n_p_i = sum(1 for r in sel if r["is_post_cutoff"])
        print(f"[wild-v2-etl]   Selected {ind}: total={len(sel)} (post={n_p_i}, pre={len(sel)-n_p_i})", flush=True)
        final_records.extend(sel)

    # Assign clean deterministic global_idx and incident_id
    for idx, r in enumerate(final_records):
        r["global_idx"] = idx
        r["incident_id"] = f"w2_{idx:04d}_{r['industry'][:3].lower()}_{r['raw_text_sha256'][:8]}"
        assert str(r["source_url"]).startswith("https://"), f"Non-HTTPS URL: {r['source_url']}"

    n_tot = len(final_records)
    n_post = sum(1 for r in final_records if r["is_post_cutoff"])
    post_frac = n_post / max(1, n_tot)
    assert 480 <= n_tot <= 620, f"Expected N in [480, 620], got {n_tot}"
    assert post_frac >= 0.40, f"Expected >= 40% post-cutoff, got {post_frac*100:.1f}%"

    WILD_V2_DIR.mkdir(parents=True, exist_ok=True)
    save_jsonl(out_jsonl, final_records)

    by_ind = {
        ind: {
            "total": sum(1 for r in final_records if r["industry"] == ind),
            "post_cutoff": sum(1 for r in final_records if r["industry"] == ind and r["is_post_cutoff"]),
            "pre_cutoff": sum(1 for r in final_records if r["industry"] == ind and not r["is_post_cutoff"]),
        }
        for ind in INDUSTRIES
    }
    by_ds = {
        ds: {
            "total": sum(1 for r in final_records if r["source_dataset"] == ds),
            "post_cutoff": sum(1 for r in final_records if r["source_dataset"] == ds and r["is_post_cutoff"]),
            "pre_cutoff": sum(1 for r in final_records if r["source_dataset"] == ds and not r["is_post_cutoff"]),
        }
        for ds in sorted({r["source_dataset"] for r in final_records})
    }

    free_after = assert_disk_headroom("wild_v2_etl_end")
    arch_out = verify_all_15_archives(full_hash=True)
    assert arch_out["all_intact"] and arch_out["manifests_verified"] == 15

    audit = {
        "module": "wave4_wild_corpus_v2_etl",
        "cutoff_date": CUTOFF_DATE,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_total": n_tot,
        "n_post_cutoff": n_post,
        "n_pre_cutoff": n_tot - n_post,
        "post_cutoff_fraction": round(post_frac, 4),
        "all_https_urls_verified": all(str(r["source_url"]).startswith("https://") for r in final_records),
        "n_unique_sha256": len({r["raw_text_sha256"] for r in final_records}),
        "n_unique_urls": len({r["source_url"] for r in final_records}),
        "n_sub_datasets": len(by_ds),
        "by_industry": by_ind,
        "by_source_dataset": by_ds,
        "fetch_log": fetch_log,
        "free_disk_before_gib": free_before,
        "free_disk_after_gib": free_after,
        "archives_15_entry": arch_in["all_intact"],
        "archives_15_exit": arch_out["all_intact"],
    }
    save_json(out_audit, audit)
    print(
        f"[wild-v2-etl] DONE in {audit['elapsed_seconds']}s | N={n_tot} "
        f"(Post={n_post} [{post_frac*100:.1f}%], Pre={n_tot-n_post}) | "
        f"sub_datasets={len(by_ds)} | free={free_after:.2f} GiB | 15/15 PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
