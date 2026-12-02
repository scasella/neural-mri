"""Regression, provenance, anti-leakage, and bitwise-determinism tests for wild_postmortem_atlas."""

from __future__ import annotations

import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from neural_mri.system_atlas import read_json
from neural_mri.system_atlas.wild_corpus_etl import (
    CUTOFF_DATE,
    DISCOVERY_PROBE_ARCHIVE_MANIFEST,
    INDUSTRIES,
    WILD_OUT_DIR,
    load_wild_corpus,
    mask_entities,
    verify_all_12_archives,
)
from neural_mri.system_atlas.wild_postmortems import run_wild_postmortem_analysis


def test_wild_all_12_sha256_archives_intact():
    """Verify all 12/12 SHA-256 manifests (11 existing + 12th discovery_probe) pass bit-for-bit."""
    assert DISCOVERY_PROBE_ARCHIVE_MANIFEST.is_file(), (
        f"Missing 12th manifest: {DISCOVERY_PROBE_ARCHIVE_MANIFEST}"
    )
    arch = verify_all_12_archives(DISCOVERY_PROBE_ARCHIVE_MANIFEST)
    assert arch["manifests_verified"] == 12
    assert arch["all_intact"] is True
    assert arch["discovery_probe_files"] >= 7
    assert arch["total_files_verified"] >= 995


def test_wild_zero_torch_import_hygiene(tmp_path: Path):
    """Verify wild_corpus_etl, wild_postmortems, and Stage 3 CLI never import torch or GPU libraries."""
    code = (
        "import sys; "
        "import neural_mri.system_atlas.wild_corpus_etl as m1; "
        "import neural_mri.system_atlas.wild_postmortems as m2; "
        "forbidden = ('torch', 'transformers', 'peft', 'accelerate'); "
        "leaked = [x for x in forbidden if x in sys.modules]; "
        "assert not leaked, f'Forbidden GPU/LLM modules leaked: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Zero-torch import check failed: {proc.stderr}"

    cli_out = tmp_path / "cli_stage3"
    cli_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_wild_postmortem_analysis.py"),
            "--out-dir",
            str(cli_out),
            "--seed",
            "42",
            "--n-perm",
            "200",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert cli_proc.returncode == 0, f"Stage 3 CLI failed: {cli_proc.stderr}\n{cli_proc.stdout}"
    cli_summ = read_json(cli_out / "wild_analysis_summary.json")
    assert cli_summ["zero_torch_loaded"] is True
    assert cli_summ["elapsed_seconds"] < 30.0
    assert cli_summ["memory"]["peak_rss_gb"] <= 2.5
    assert cli_summ["archives_12"]["manifests_verified"] == 12
    assert cli_summ["archives_12"]["all_intact"] is True


def test_wild_corpus_provenance_cutoff_and_masker_determinism():
    """Verify 100% real-world provenance, strict post-cutoff flags, and deterministic entity masking."""
    records = load_wild_corpus(WILD_OUT_DIR)
    assert 200 <= len(records) <= 320, f"Unexpected corpus size: {len(records)}"

    seen_ids: set[str] = set()
    seen_sha: set[str] = set()
    ind_set: set[str] = set()
    n_post = 0
    n_with_real_rems = 0

    for r in records:
        assert r["incident_id"] not in seen_ids
        seen_ids.add(r["incident_id"])
        assert re.fullmatch(r"[0-9a-f]{64}", r["raw_text_sha256"]), (
            f"Invalid SHA-256 on {r['incident_id']}"
        )
        assert r["raw_text_sha256"] not in seen_sha, f"Duplicate raw_text_sha256 on {r['incident_id']}"
        seen_sha.add(r["raw_text_sha256"])

        assert r["source_url"].startswith("https://"), f"Invalid source_url: {r['source_url']}"
        assert r["source_dataset"], f"Empty source_dataset on {r['incident_id']}"
        assert r["industry"] in INDUSTRIES, f"Unexpected industry: {r['industry']}"
        ind_set.add(r["industry"])

        dt = r["incident_date"]
        assert re.fullmatch(r"(?:19|20)\d{2}-\d{2}-\d{2}", dt), f"Invalid ISO date: {dt}"
        assert r["is_post_cutoff"] is (dt >= CUTOFF_DATE), (
            f"Post-cutoff flag mismatch on {r['incident_id']}: date={dt}, flag={r['is_post_cutoff']}"
        )
        if r["is_post_cutoff"]:
            n_post += 1

        assert len(r["sentences_masked"]) >= 4
        assert r["crisis_text_raw"] and r["crisis_text_masked"]
        if len(r["remedies_real"]) > 0:
            n_with_real_rems += 1

        # Strictly verify synthetic placebo control labeling
        if r["synthetic_placebo_pair"] is not None:
            assert r["synthetic_placebo_pair"]["control_placebo"] is True

    assert len(ind_set) == 4, f"Expected 4 disjoint industries, got {ind_set}"
    assert n_post / len(records) >= 0.30, f"Post-cutoff fraction too low: {n_post}/{len(records)}"
    assert n_with_real_rems >= 80, f"Too few incidents with real remedies: {n_with_real_rems}"

    # Entity masker determinism, idempotence & technical jargon preservation
    sample = (
        "On 2025-11-11 at 12:50 UTC, Wikimedia db1142.eqiad.wmnet and Philips Medical Systems "
        "experienced BGP failover, catheter valve occlusion, substation breaker trip, and Linux kernel panic (T409922)."
    )
    m1 = mask_entities(sample)
    m2 = mask_entities(sample)
    m3 = mask_entities(m1)
    assert m1 == m2, "Entity masker is non-deterministic!"
    assert m1 == m3, "Entity masker is not idempotent!"
    assert "[DATE]" in m1 and "[HOST_1]" in m1 and "[ORG_1]" in m1 and "[ID_1]" in m1
    assert "Wikimedia" not in m1 and "Philips" not in m1 and "2025-11-11" not in m1 and "T409922" not in m1
    for tech_term in ("BGP", "failover", "catheter", "valve", "substation", "breaker", "kernel"):
        assert tech_term in m1, f"Entity masker stripped protected technical term: {tech_term} -> {m1}"


def test_wild_locked_artifacts_budgets_svg_and_report():
    """Verify all required wild_postmortem_atlas artifacts, budgets, invariants, SVG, and candid report."""
    req_files = (
        "archive_discovery_probe.sha256",
        "wild_corpus.jsonl",
        "wild_corpus_audit.json",
        "wild_harvest_summary.json",
        "wild_analysis_summary.json",
        "wild_cross_industry_twins.json",
        "wild_remedy_audit.json",
        "wild_mendeleev_holes.json",
        "fig_wild_postmortems.svg",
    )
    for fname in req_files:
        fp = WILD_OUT_DIR / fname
        assert fp.is_file(), f"Missing required wild_postmortem_atlas artifact: {fp}"

    harvest = read_json(WILD_OUT_DIR / "wild_harvest_summary.json")
    assert harvest["subprocess_isolated"] is True
    assert harvest["all_within_budget"] is True
    assert "qwen" in harvest["models"] and "granite" in harvest["models"]
    assert harvest["models"]["qwen"]["target_layer"] == 20
    assert harvest["models"]["granite"]["target_layer"] == 22

    summ = read_json(WILD_OUT_DIR / "wild_analysis_summary.json")
    twins = read_json(WILD_OUT_DIR / "wild_cross_industry_twins.json")
    rems = read_json(WILD_OUT_DIR / "wild_remedy_audit.json")
    holes = read_json(WILD_OUT_DIR / "wild_mendeleev_holes.json")

    assert summ["zero_torch_loaded"] is True
    assert summ["elapsed_seconds"] < 30.0
    assert summ["within_30s_budget"] is True
    assert summ["memory"]["peak_rss_gb"] <= 2.5
    assert summ["within_2p5gb_rss_budget"] is True
    assert summ["archives_12"]["manifests_verified"] == 12
    assert summ["archives_12"]["all_intact"] is True

    # Exact orthogonality of locked P_perp and exact sym/skew curl decomposition
    assert holes["basis_invariants"]["qwen_max_orth_err"] < 1e-12
    assert holes["basis_invariants"]["granite_max_orth_err"] < 1e-12
    assert rems["wild_4quartile_trajectory_curl"]["sym_skew_err_max"] < 1e-12

    # Top 15 cross-industry wild twins strictly exclude same-industry matches
    top15 = twins["top15_cross_industry_wild_twins"]
    assert len(top15) == 15
    for pair in top15:
        assert pair["incident_a"]["industry"] != pair["incident_b"]["industry"]
        assert pair["incident_a"]["source_url"].startswith("https://")
        assert pair["incident_b"]["source_url"].startswith("https://")

    # Well-formed SVG figure
    svg_txt = (WILD_OUT_DIR / "fig_wild_postmortems.svg").read_text(encoding="utf-8")
    root_el = ET.fromstring(svg_txt)
    assert root_el.tag.endswith("svg")

    # Candid empirical report exists and references figure & all 5 audits
    report_path = ROOT / "RESULTS_WILD_POSTMORTEMS.md"
    assert report_path.is_file(), "Missing RESULTS_WILD_POSTMORTEMS.md"
    report_txt = report_path.read_text(encoding="utf-8")
    assert "artifacts/wild_postmortem_atlas/fig_wild_postmortems.svg" in report_txt
    for kw in ("Audit 1", "Audit 2", "Audit 3", "Audit 4", "Audit 5"):
        assert kw in report_txt


def test_wild_stage3_bitwise_deterministic_repeatability(tmp_path: Path):
    """Verify two independent Stage 3 runs with seed=42 produce bitwise-identical JSONs and SVG."""
    torch_before = "torch" in sys.modules
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    res_a = run_wild_postmortem_analysis(
        data_dir=WILD_OUT_DIR,
        out_dir=out_a,
        seed=42,
        n_perm_a1=200,
        n_boot_a1=200,
        n_perm_shuffle=50,
        n_perm_curl=200,
        n_perm_a5=200,
        n_bootstrap_v1_1=30,
    )
    res_b = run_wild_postmortem_analysis(
        data_dir=WILD_OUT_DIR,
        out_dir=out_b,
        seed=42,
        n_perm_a1=200,
        n_boot_a1=200,
        n_perm_shuffle=50,
        n_perm_curl=200,
        n_perm_a5=200,
        n_bootstrap_v1_1=30,
    )

    if not torch_before:
        assert "torch" not in sys.modules
    assert res_a["audit1_alignment_and_antimemorization"] == res_b["audit1_alignment_and_antimemorization"]
    assert res_a["audit2_headline"] == res_b["audit2_headline"]
    assert res_a["audit3_headline"] == res_b["audit3_headline"]
    assert res_a["audit4_wild_isotopes"] == res_b["audit4_wild_isotopes"]
    assert res_a["audit5_headline"] == res_b["audit5_headline"]

    for fname in (
        "wild_cross_industry_twins.json",
        "wild_remedy_audit.json",
        "wild_mendeleev_holes.json",
        "fig_wild_postmortems.svg",
    ):
        assert (out_a / fname).read_bytes() == (out_b / fname).read_bytes(), (
            f"Non-deterministic Stage 3 output in {fname}!"
        )
