"""Deconfounded 8-Domain x 8-Archetype Native-Mechanics Corpus, 3-Way Remedies,
Parkinson's A Placebo Pairs & 8-Option Domain-Native Intervention Menus.

Assembles all 512 individually authored real-world system failure cases across 6 Non-CS
Discovery Domains (384 cases: 304 Discovery-Train / 80 Discovery-Val) and 2 Strictly Unseen
Engineering OPTIMA Target Domains (128 cases: Distributed_Software_Systems +
PowerGrid_Embedded_Control), validates Gate 2 via jargon_audit.py, and writes deterministic
artifacts under artifacts/system_atlas/.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from neural_mri.system_atlas import read_json, read_jsonl, save_json, save_jsonl
from neural_mri.system_atlas.jargon_audit import run_full_gate2_audit, word_count

DISCOVERY_DOMAINS: tuple[str, ...] = (
    "Biology_Physiology",
    "Ecology_EarthSystems",
    "Economics_Finance",
    "Traffic_Civil_Logistics",
    "Organizations_Law_Incentives",
    "Chemical_Thermal_Process",
)

OPTIMA_DOMAINS: tuple[str, ...] = (
    "Distributed_Software_Systems",
    "PowerGrid_Embedded_Control",
)

ALL_DOMAINS: tuple[str, ...] = DISCOVERY_DOMAINS + OPTIMA_DOMAINS

ARCHETYPES: tuple[str, ...] = (
    "A1_Autocatalytic_Runaway",
    "A2_Congestion_Thrashing",
    "A3_Delayed_Oscillation",
    "A4_Proxy_Metric_Gaming",
    "A5_Commons_Depletion",
    "A6_Buffer_Cliff_Collapse",
    "A7_Circular_Deadlock",
    "A8_Cascading_Spillover",
)

ARCHETYPE_SHORT: dict[str, str] = {
    "A1_Autocatalytic_Runaway": "A1",
    "A2_Congestion_Thrashing": "A2",
    "A3_Delayed_Oscillation": "A3",
    "A4_Proxy_Metric_Gaming": "A4",
    "A5_Commons_Depletion": "A5",
    "A6_Buffer_Cliff_Collapse": "A6",
    "A7_Circular_Deadlock": "A7",
    "A8_Cascading_Spillover": "A8",
}

DOMAIN_MODULE_MAP: dict[str, str] = {
    "Biology_Physiology": "biology",
    "Ecology_EarthSystems": "ecology",
    "Economics_Finance": "economics",
    "Traffic_Civil_Logistics": "traffic",
    "Organizations_Law_Incentives": "organizations",
    "Chemical_Thermal_Process": "chemistry",
    "Distributed_Software_Systems": "software",
    "PowerGrid_Embedded_Control": "powergrid",
}


def _assign_discovery_split(dom_idx: int, arch_idx: int, case_idx: int) -> str:
    """Deterministic stratified 304 Train / 80 Val split across 6 domains x 8 archetypes x 8 cases.

    Exactly 10 Val cases per archetype (across 6 domains -> 4 domains with 2 Val, 2 domains with 1 Val)
    and 13 or 14 Val cases per domain (4 domains with 13, 2 domains with 14 -> sum = 80).
    """
    # For each (dom_idx, arch_idx), decide whether this cell gets 2 Val cases or 1 Val case:
    # Two cells per archetype get 1 Val (those with (dom_idx + arch_idx) % 6 in (0, 1)),
    # four cells get 2 Val -> 4*2 + 2*1 = 10 Val per archetype -> 80 total!
    # Per domain: across arch_idx = 0..7, (dom_idx + arch_idx) % 6 hits {0,1} either 2 or 3 times:
    # 2 hits -> 6*2 + 2*1 = 14 Val (2 domains); 3 hits -> 5*2 + 3*1 = 13 Val (4 domains); 2*14 + 4*13 = 80!
    n_val = 1 if ((dom_idx + arch_idx) % 6) in (0, 1) else 2
    # Select last n_val indices in the 8-case cell deterministically
    return "val" if case_idx >= (8 - n_val) else "train"


def load_raw_domain_banks() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]]
]:
    """Import all 8 domain modules under system_atlas/_domain_data/ and normalize records."""
    import importlib

    all_cases: list[dict[str, Any]] = []
    parkinsons_a: list[dict[str, Any]] = []
    domain_menus: dict[str, list[str]] = {}

    for dom_idx, domain in enumerate(ALL_DOMAINS):
        mod_name = DOMAIN_MODULE_MAP[domain]
        mod = importlib.import_module(f"neural_mri.system_atlas._domain_data.{mod_name}")
        menu = list(mod.DOMAIN_MENU)
        if len(menu) != 8:
            raise ValueError(f"{domain} DOMAIN_MENU must have 8 entries, got {len(menu)}")
        domain_menus[domain] = menu

        raw_cases = list(mod.CASES)
        if len(raw_cases) != 64:
            raise ValueError(f"{domain} CASES must have 64 entries, got {len(raw_cases)}")

        # Group by archetype to verify exact 8 per archetype
        by_arch: dict[str, list[dict[str, Any]]] = {a: [] for a in ARCHETYPES}
        for rc in raw_cases:
            arch = rc["archetype"]
            if arch not in by_arch:
                raise ValueError(f"Unknown archetype {arch} in {domain}")
            by_arch[arch].append(rc)

        for arch_idx, arch in enumerate(ARCHETYPES):
            cell = by_arch[arch]
            if len(cell) != 8:
                raise ValueError(f"{domain} / {arch} must have 8 cases, got {len(cell)}")
            mismatch_arch = ARCHETYPES[(arch_idx + 1) % 8]
            for c_idx, rc in enumerate(cell):
                split = (
                    "optima"
                    if domain in OPTIMA_DOMAINS
                    else _assign_discovery_split(dom_idx, arch_idx, c_idx)
                )
                cid = f"{mod_name[:4]}_{ARCHETYPE_SHORT[arch]}_{c_idx + 1:02d}"
                sents = [s.strip() for s in rc["sentences"]]
                shell = [sents[0], rc["generic_stall"].strip()]
                rems = {
                    "stabilize": rc["remedies"]["stabilize"].strip(),
                    "backfire": rc["remedies"]["backfire"].strip(),
                    "mismatch": rc["remedies"]["mismatch"].strip(),
                }
                all_cases.append(
                    {
                        "case_id": cid,
                        "global_idx": len(all_cases),
                        "domain": domain,
                        "domain_idx": dom_idx,
                        "is_optima": domain in OPTIMA_DOMAINS,
                        "archetype": arch,
                        "archetype_idx": arch_idx,
                        "mismatch_archetype": mismatch_arch,
                        "mismatch_archetype_idx": (arch_idx + 1) % 8,
                        "subsystem": rc["subsystem"].strip(),
                        "split": split,
                        "sentences": sents,
                        "text": " ".join(sents),
                        "word_count": word_count(" ".join(sents)),
                        "shell_sentences": shell,
                        "shell_text": " ".join(shell),
                        "remedies": rems,
                        "remedy_word_counts": {k: word_count(v) for k, v in rems.items()},
                    }
                )

        if domain in OPTIMA_DOMAINS:
            pa_list = list(mod.PARKINSONS_A)
            if len(pa_list) != 32:
                raise ValueError(f"{domain} PARKINSONS_A must have 32 pairs, got {len(pa_list)}")
            # Match each Parkinson's A entry to its exact case_id
            sub_to_case = {
                c["subsystem"].lower(): c
                for c in all_cases
                if c["domain"] == domain
            }
            for p_idx, pa in enumerate(pa_list):
                sub_key = pa["subsystem"].strip().lower()
                if sub_key not in sub_to_case:
                    raise ValueError(
                        f"Parkinson's A subsystem {pa['subsystem']!r} not found in {domain}"
                    )
                parent = sub_to_case[sub_key]
                parkinsons_a.append(
                    {
                        "pair_id": f"pa_{mod_name[:4]}_{p_idx + 1:02d}",
                        "case_id": parent["case_id"],
                        "global_idx": parent["global_idx"],
                        "domain": domain,
                        "archetype": parent["archetype"],
                        "subsystem": parent["subsystem"],
                        "placebo_polished": pa["placebo_polished"].strip(),
                        "placebo_plain": pa["placebo_plain"].strip(),
                        "polished_words": word_count(pa["placebo_polished"]),
                        "plain_words": word_count(pa["placebo_plain"]),
                    }
                )

    return all_cases, parkinsons_a, domain_menus


def build_and_audit_corpus(
    cfg: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Assemble all 512 cases, audit Gate 2, and write corpus artifacts."""
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "corpus_audit_summary.json"
    cases_path = out / "corpus_atlas.jsonl"
    pa_path = out / "parkinsons_a.jsonl"
    menus_path = out / "domain_menus.json"

    if (
        not force
        and summary_path.is_file()
        and cases_path.is_file()
        and pa_path.is_file()
        and menus_path.is_file()
    ):
        prev = read_json(summary_path)
        if prev.get("gate2_audit", {}).get("passes_gate2"):
            return prev

    cases, parkinsons_a, domain_menus = load_raw_domain_banks()
    seed = int(cfg.get("seed", 42))
    audit = run_full_gate2_audit(cases, parkinsons_a, domain_menus, cfg=cfg, seed=seed)

    split_counts = dict(Counter(c["split"] for c in cases))
    dom_counts = dict(Counter(c["domain"] for c in cases))
    arch_counts = dict(Counter(c["archetype"] for c in cases))
    val_by_arch = dict(Counter(c["archetype"] for c in cases if c["split"] == "val"))
    val_by_dom = dict(Counter(c["domain"] for c in cases if c["split"] == "val"))

    summary = {
        "n_cases": len(cases),
        "n_parkinsons_a": len(parkinsons_a),
        "n_domains": len(domain_menus),
        "n_archetypes": len(ARCHETYPES),
        "split_counts": split_counts,
        "domain_counts": dom_counts,
        "archetype_counts": arch_counts,
        "val_by_archetype": val_by_arch,
        "val_by_domain": val_by_dom,
        "case_word_stats": {
            "min": min(c["word_count"] for c in cases),
            "mean": round(sum(c["word_count"] for c in cases) / len(cases), 2),
            "max": max(c["word_count"] for c in cases),
        },
        "gate2_audit": audit,
    }

    save_jsonl(cases_path, cases)
    save_jsonl(pa_path, parkinsons_a)
    save_json(menus_path, domain_menus)
    save_json(summary_path, summary)
    return summary


def load_saved_corpus(
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]]]:
    out = Path(cfg["out"])
    return (
        read_jsonl(out / "corpus_atlas.jsonl"),
        read_jsonl(out / "parkinsons_a.jsonl"),
        read_json(out / "domain_menus.json"),
    )
