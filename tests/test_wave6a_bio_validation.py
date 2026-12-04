"""End-to-End Regression, Biophysical & Provenance Test Suite for Wave 6A (`v5.1`).

Verifies:
  1. 17/17 pre-Wave-6A and 18/18 unified SHA-256 archive manifests bit-for-bit intact (1,076 files).
  2. Disk headroom (>= 14.0 GiB), compact .npz cache (<= 30 MB), GRCh38 JSON (< 250 KB), 0 file:// URLs.
  3. Zero-PyTorch / Zero-transformers isolation in fresh subprocesses.
  4. Conditional-Null Gate #4 strict trans-chromosomal non-leakage (chr_ref != chr_query everywhere).
  5. Chemical-FM <-> Genetic-CRISPR bridge, prospective 20-gene Tier 1-4 audit & Protocol 1 DepMap thyroid genetics.
  6. Authentic GRCh38 dCas9-KRAB pCRISPRia-v2 sgRNA biophysical/restriction/seed/spacing invariants.
  7. Authentic GRCh38 SantaLucia NN RT-qPCR exon-junction & single-exon DNase flag invariants.
  8. Evaporation-guarded, seed-42 randomized 96-well plate map geometry across Protocols 1, 2A, 2B.
  9. Executable Holm-Sidak / Dunnett gate CLI (`scripts/analyze_wetlab_readouts.py`) across pass/null/hazard fixtures.
 10. Fig 11 SVG/PDF validity, Observatory Hub Wave 6A routes (< 1.5 s boot, 18/18 badge), offline suite & LaTeX gates.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neural_mri.observatory_hub import create_unified_hub_app
from neural_mri.wave3_archives import verify_all_17_archives, verify_all_18_archives
from neural_mri.wave6_bio_validation import BENCH_KIT_DIR, WAVE6A_OUT_DIR, read_json
from neural_mri.wave6_bio_validation.bench_execution_kit import (
    PCRISPRIA_V2_BOT_3P,
    PCRISPRIA_V2_BOT_5P,
    PCRISPRIA_V2_TOP_3P,
    PCRISPRIA_V2_TOP_5P,
    build_synthetic_gate_fixtures,
    gc_fraction,
    has_restriction_site,
    revcomp,
    santalucia_tm_celsius,
)


def test_18_of_18_immutable_archives_intact() -> None:
    a17 = verify_all_17_archives(ROOT, full_hash=True)
    assert a17["all_intact"], f"17/17 archives broken: {a17['errors']}"
    assert a17["manifests_verified"] == 17
    assert a17["total_files_verified"] == 1064

    a18 = verify_all_18_archives(ROOT, full_hash=True)
    assert a18["all_intact"], f"18/18 archives broken: {a18['errors']}"
    assert a18["manifests_verified"] == 18
    assert a18["total_files_verified"] == 1076


def test_disk_headroom_cache_budget_and_zero_file_urls() -> None:
    free_gib = shutil.disk_usage(ROOT).free / (1024**3)
    assert free_gib >= 14.0, f"Insufficient free disk: {free_gib:.2f} GiB < 14.0 GiB"

    npz_bytes = sum(p.stat().st_size for p in WAVE6A_OUT_DIR.rglob("*.npz"))
    assert 0 < npz_bytes <= 30 * 1024 * 1024, f"Wave 6A .npz cache {npz_bytes / 1e6:.2f} MB > 30 MB"

    seq_json = WAVE6A_OUT_DIR / "wetlab_grch38_sequences.json"
    assert seq_json.is_file() and seq_json.stat().st_size < 250 * 1024

    md_text = (ROOT / "RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md").read_text(encoding="utf-8")
    assert "file://" not in md_text, "RESULTS_WAVE6A_ORTHOGONAL_BIO_VALIDATION.md contains forbidden file:// URL"


def test_zero_pytorch_subprocess_guard() -> None:
    code = (
        "import sys; "
        "import neural_mri.wave6_bio_validation.orthogonal_crispr_validation; "
        "import neural_mri.wave6_bio_validation.bench_execution_kit; "
        "import neural_mri.wave6_bio_validation.gate_engine; "
        "import neural_mri.wave6_bio_validation.figures_wave6a; "
        "import neural_mri.observatory_hub; "
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Zero-PyTorch guard failed: {proc.stderr}"


def test_gate4_strict_trans_chromosomal_non_leakage() -> None:
    summary = read_json(WAVE6A_OUT_DIR / "orthogonal_crispr_validation_summary.json")
    audit = read_json(WAVE6A_OUT_DIR / "dark_proteome_orthogonal_audit.json")

    assert summary["strict_trans_chromosomal_enforced"] is True
    assert audit["strict_trans_chromosomal_enforced"] is True

    g4 = summary["conditional_null_gate4_synteny"]
    assert g4["trans_batch_noise_reduction_chr19_x"] > 500.0
    assert g4["full_genome_depmap_gls"]["chr19"]["inflation_abs_gt_015_cis_over_trans"] > 20.0
    assert g4["live_offline_audit"]["loo_ref_comparison"]["gls_cis_leakage_inflation_pp"] > 5.0

    # Zero cis-chr19 leakage for C19ORF* leads
    c19_aud = g4["live_offline_audit"]["chr19_dark_spotlights_cis_audit"]
    for g in ("C19ORF53", "C19ORF85", "C19ORF33"):
        if c19_aud[g].get("measured"):
            assert c19_aud[g]["trans_gls_top20_cis_chr19_count"] == 0

    # Every audited gene's trans Chronos & STRING partners must be on a strictly different chromosome
    for e in audit["entries"]:
        q_chr = str(e["chromosome"])
        for p in e["chronos_top5_trans_partners"]:
            assert str(p["chr"]) != q_chr, f"Cis leak in Chronos partner for {e['gene']}: {p}"
        for p in e["string_top5_trans_exp_partners"]:
            assert str(p["chr"]) != q_chr, f"Cis leak in STRING partner for {e['gene']}: {p}"


def test_chemical_to_genetic_bridge_prospective_audit_and_protocol1_genetics() -> None:
    summary = read_json(WAVE6A_OUT_DIR / "orthogonal_crispr_validation_summary.json")
    audit = read_json(WAVE6A_OUT_DIR / "dark_proteome_orthogonal_audit.json")
    hl = summary["headlines"]

    # Chemical-to-Genetic bridge stratification
    assert hl["chronos_auto_essential_top1"] > 0.50
    assert hl["chronos_extrinsic_lineage_top1"] < 0.25
    assert hl["expr_extrinsic_lineage_top1"] > 0.55
    assert hl["combined_tx_extrinsic_top1"] > 0.45
    assert hl["string_trans_top1_given_ppi"] > 0.75
    assert hl["mantel_v3_chronos_z"] > 1.96
    assert hl["mantel_v1_chronos_z"] > 10.0

    # Prospective 20-gene audit (16 unanimous v2 + 4 boundary spotlights)
    assert audit["n_audited_total"] == 20
    assert audit["n_locked_unanimous_v2"] == 16
    assert audit["n_locked_boundary_spotlights"] == 4
    assert sum(audit["tier_counts"].values()) == 20
    by_g = {e["gene"]: e for e in audit["entries"]}
    assert by_g["TMEM258"]["orthogonal_tier"] == "TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED"
    assert by_g["TMEM106B"]["orthogonal_tier"] == "TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED"
    assert by_g["TMEM223"]["orthogonal_tier"] == "TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED"
    assert by_g["C19ORF53"]["orthogonal_tier"] == "TIER_3_DIVERGENT_MODALITY_RESOLVED"
    assert by_g["C19ORF53"]["resolved_pathway"] == "Ribosome"
    assert by_g["C9ORF78"]["orthogonal_tier"] == "TIER_3_DIVERGENT_MODALITY_RESOLVED"
    assert by_g["C9ORF78"]["resolved_pathway"] == "Spliceosome_RNA_Processing"

    # Protocol 1 DepMap 24Q4 thyroid genetic dependency check
    assert hl["p1_n_thyroid_lines"] >= 10
    assert hl["p1_bcl2l1_thyroid_mean"] < -1.0
    assert hl["p1_bcl2l1_thyroid_ess_frac"] >= 0.90
    assert hl["p1_syk_thyroid_mean"] > -0.10
    assert hl["p1_syk_thyroid_ess_frac"] == 0.0
    assert hl["p1_bcl2l1_vs_syk_thy_p"] < 1e-4


def test_grch38_crispri_sgrna_biophysical_invariants() -> None:
    p = BENCH_KIT_DIR / "protocol2_crispri_sgrna_oligos.csv"
    with p.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 32

    seeds: set[str] = set()
    offsets_by_gene: dict[str, list[int]] = defaultdict(list)
    n_nt = 0
    for r in rows:
        proto = r["protospacer_20nt_5to3"]
        u6 = r["u6_guide_5to3"]
        top = r["top_oligo_pcrispria_v2_5to3"]
        bot = r["bot_oligo_pcrispria_v2_5to3"]
        assert len(proto) == 20 and set(proto) <= {"A", "C", "G", "T"}
        assert "TTTT" not in proto and "TTTT" not in u6
        assert not has_restriction_site(top) and not has_restriction_site(bot)
        assert top == f"{PCRISPRIA_V2_TOP_5P}{u6}{PCRISPRIA_V2_TOP_3P}"
        assert bot == f"{PCRISPRIA_V2_BOT_5P}{revcomp(u6)}{PCRISPRIA_V2_BOT_3P}"
        gc = gc_fraction(proto)
        assert 0.35 <= gc <= 0.75, f"Out-of-range GC for {r['sgrna_id']}: {gc}"
        seed12 = proto[-12:]
        assert seed12 not in seeds, f"Duplicate 12-bp PAM-proximal seed: {seed12}"
        seeds.add(seed12)
        if r["gene"] == "NT_Control_KD":
            n_nt += 1
        else:
            offsets_by_gene[r["gene"]].append(int(r["tss_offset_bp"]))

    assert n_nt == 2
    for g, offs in offsets_by_gene.items():
        assert len(offs) == 2, f"Expected dual guides for {g}, got {len(offs)}"
        assert abs(offs[1] - offs[0]) >= 20, f"Guides too close for {g}: {offs}"


def test_grch38_rt_qpcr_primer_invariants() -> None:
    p = BENCH_KIT_DIR / "protocols_1_2_rt_qpcr_primers.csv"
    with p.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 34

    by_g = {r["gene"]: r for r in rows}
    for r in rows:
        fwd = r["fwd_primer_5to3"]
        rev = r["rev_primer_5to3"]
        tm_f = santalucia_tm_celsius(fwd)
        tm_r = santalucia_tm_celsius(rev)
        assert 58.5 <= tm_f <= 62.5 and 58.5 <= tm_r <= 62.5
        assert abs(tm_f - tm_r) <= 1.5
        assert 0.40 <= gc_fraction(fwd) <= 0.65
        assert 0.40 <= gc_fraction(rev) <= 0.65
        amp = int(r["amplicon_bp"])
        assert 75 <= amp <= 165
        n_ex = int(r["n_exons"])
        if n_ex >= 2:
            assert r["spans_exon_junction"] == "True"
            assert r["single_exon_dnase_required"] == "False"
        else:
            assert r["single_exon_dnase_required"] == "True"
            assert r["junction_span_mode"] == "SINGLE_EXON_NO_INTRON"

    assert by_g["C6ORF226"]["single_exon_dnase_required"] == "True"
    assert by_g["TMEM158"]["single_exon_dnase_required"] == "True"


def test_96well_plate_maps_evaporation_and_randomization() -> None:
    expected_wells = {f"{r}{c}" for r in "ABCDEFGH" for c in range(1, 13)}
    specs = [
        ("protocol1_gpnmb_flow_96well_map.csv", "OUTER_MOAT", 36, "INNER_ASSAY", 60),
        ("protocol2a_seahorse_xfe96_map.csv", "CORNER_TEMP_CORRECTION", 4, "ASSAY_WELL", 92),
        ("protocol2b_lysotracker_96well_map.csv", "OUTER_MOAT", 36, "INNER_ASSAY", 60),
    ]
    for fname, z_guard, n_guard, z_assay, n_assay in specs:
        with (BENCH_KIT_DIR / fname).open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 96
        assert {r["well"] for r in rows} == expected_wells
        assert sum(1 for r in rows if r["zone"] == z_guard) == n_guard
        assert sum(1 for r in rows if r["zone"] == z_assay) == n_assay
        # Verify spatial randomization (assay condition/gene labels are not trivially sorted)
        assay_key = "arm" if "protocol1" in fname else "sgrna_id"
        seq = [r[assay_key] for r in rows if r["zone"] == z_assay]
        assert seq != sorted(seq), f"{fname} assay wells appear unrandomized!"


def test_analyze_wetlab_readouts_cli_end_to_end() -> None:
    fx = build_synthetic_gate_fixtures(seed=42)
    cases = [
        ("synthetic_pass", "1", "protocol1_rows", "PASS_PULMONARY_SHIELD_CONFIRMED"),
        ("synthetic_pass", "2a", "protocol2a_rows", "PASS_ALL_NOMINATIONS_CONFIRMED"),
        ("synthetic_pass", "2b", "protocol2b_rows", "PASS_ALL_NOMINATIONS_CONFIRMED"),
        ("synthetic_null_falsified", "1", "protocol1_rows", "FALSIFIED_SHIELD_REJECTED"),
        ("synthetic_null_falsified", "2a", "protocol2a_rows", "FALSIFIED_MANIFOLD_FALSE_POSITIVE"),
        ("synthetic_null_falsified", "2b", "protocol2b_rows", "FALSIFIED_MANIFOLD_FALSE_POSITIVE"),
        ("synthetic_gs9973_hazard_inversion", "1", "protocol1_rows", "FALSIFIED_GS9973_HAZARD_INVERSION"),
    ]
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for scen, proto, key, expected in cases:
            rows = fx[scen][key]
            in_csv = tdp / f"{scen}_{proto}.csv"
            out_json = tdp / f"{scen}_{proto}.json"
            with in_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "analyze_wetlab_readouts.py"),
                    "--protocol",
                    proto,
                    "--input",
                    str(in_csv),
                    "--output",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"CLI failed on {scen}/{proto}: {proc.stderr}"
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            assert payload["zero_torch_verified"] is True
            actual = payload.get("verdict") or payload.get("assay_verdict")
            assert actual == expected, f"{scen}/{proto}: got {actual}, expected {expected}"


def test_fig11_observatory_routes_and_offline_budgets() -> None:
    svg_p = WAVE6A_OUT_DIR / "figures" / "fig11_orthogonal_crispr_and_bench_kit.svg"
    pdf_p = ROOT / "paper" / "figures" / "fig11_orthogonal_crispr_and_bench_kit.pdf"
    assert svg_p.is_file() and svg_p.stat().st_size > 10_000
    assert ET.fromstring(svg_p.read_bytes()).tag.endswith("svg")
    assert pdf_p.is_file() and pdf_p.read_bytes().startswith(b"%PDF-") and pdf_p.stat().st_size > 15_000

    master = read_json(WAVE6A_OUT_DIR / "wave6a_master_summary.json")
    assert master["elapsed_total_seconds"] < 12.0
    assert master["peak_rss_mb"] <= 2048.0
    assert master["zero_torch_verified"] is True
    assert master["bitwise_parity_verified"] is True
    assert master["archives_18_exit"]["all_intact"] is True
    assert master["archives_18_exit"]["manifests_verified"] == 18

    app = create_unified_hub_app(verify_full_sha256=False)
    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "18/18 SHA-256 Archives Intact" in r_home.text
    assert "17/17 SHA-256 Archives Intact" in r_home.text

    r_hub = client.get("/api/hub/summary").json()
    assert r_hub["boot_seconds"] < 1.5
    assert r_hub["archives_18"]["manifests_verified"] == 18
    assert r_hub["archives_18"]["total_files_verified"] == 1076

    # Verify zero-PyTorch startup of Observatory Hub in a clean isolated subprocess
    hub_check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from fastapi.testclient import TestClient; "
            "from neural_mri.observatory_hub import create_unified_hub_app; "
            "app = create_unified_hub_app(verify_full_sha256=False); "
            "s = TestClient(app).get('/api/hub/summary').json(); "
            "assert s['zero_torch_at_startup'] is True and s['boot_seconds'] < 1.5",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert hub_check.returncode == 0, f"Hub clean-process zero-torch check failed: {hub_check.stderr}"

    r_page = client.get("/orthogonal-bio-validation")
    assert r_page.status_code == 200
    assert "TMEM258" in r_page.text and "C9ORF78" in r_page.text and "BCL2L1" in r_page.text
    assert "GCTGCCGTCTTACTCTTTGC" in r_page.text and "PRIMER_STRADDLES_EXON_JUNCTION" in r_page.text

    r_sum = client.get("/api/wave6a/summary").json()
    assert r_sum["available"] is True and len(r_sum["dark_proteome_audit"]["entries"]) == 20

    r_kit = client.get("/api/wave6a/bench-kit").json()
    assert r_kit["available"] is True and len(r_kit["sgrna_oligos"]) >= 32 and len(r_kit["rt_qpcr_primers"]) == 34

    r_dl = client.get("/api/wave6a/bench-kit/file/protocol2_crispri_sgrna_oligos.csv")
    assert r_dl.status_code == 200 and "TMEM258_sg1" in r_dl.text

    r_fig = client.get("/api/wave6a/figure")
    assert r_fig.status_code == 200 and "<svg" in r_fig.text


def test_preprint_verification_18_archives_and_page_budgets() -> None:
    ver = read_json(ROOT / "paper" / "preprint_verification.json")
    assert ver["all_passed"] is True
    assert ver["gate1_archives_18_pre"]["all_intact"] is True
    assert ver["gate1_archives_18_post"]["all_intact"] is True
    assert ver["gate1_archives_18_post"]["manifests_verified"] == 18
    assert ver["gate1_archives_18_post"]["total_files_verified"] == 1076
    assert ver["gate3_macros_ascii_bibtex"]["passed"] is True
    cb_pages = ver["gate4_pdf_typography"]["per_manuscript"]["venue_compbio_cellgemma"]["pages"]
    assert 14 <= cb_pages <= 18, f"CompBio paper pages {cb_pages} outside [14, 18]"
