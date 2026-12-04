"""Regression, invariance, zero-lookahead, Gate #5, archive & Observatory Hub tests for Wave 6B (`v5.2`)."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
WAVE6B_DIR = ROOT / "artifacts" / "wave6_search_cot"


def test_19_archive_manifests_intact_and_backward_compatible() -> None:
    from neural_mri.wave3_archives import (
        verify_all_15_archives,
        verify_all_16_archives,
        verify_all_17_archives,
        verify_all_18_archives,
        verify_all_19_archives,
    )

    for fn, expected_n in (
        (verify_all_15_archives, 15),
        (verify_all_16_archives, 16),
        (verify_all_17_archives, 17),
        (verify_all_18_archives, 18),
        (verify_all_19_archives, 19),
    ):
        res = fn(ROOT, full_hash=True)
        assert res["all_intact"] is True, f"Archive check {expected_n} failed: {res}"
        assert res["manifests_verified"] == expected_n
    res19 = verify_all_19_archives(ROOT, full_hash=True)
    assert res19["total_files_verified"] == 1082


def test_90_search_cot_problems_brute_force_verified() -> None:
    from neural_mri.wave6_search_cot.search_cot_problems import (
        SEARCH_COT_PROBLEMS,
        verify_problem_ground_truth,
    )

    from collections import Counter

    gt = verify_problem_ground_truth()
    assert gt["all_verified"] is True
    assert gt["n_problems"] == 90
    assert gt["n_domains"] == 9
    assert dict(Counter(p["split"] for p in SEARCH_COT_PROBLEMS)) == {
        "discovery_train": 48,
        "discovery_val": 12,
        "optima": 30,
    }
    assert len({p["problem_id"] for p in SEARCH_COT_PROBLEMS}) == 90
    assert len({p["prompt"] for p in SEARCH_COT_PROBLEMS}) == 90
    train_doms = {p["domain"] for p in SEARCH_COT_PROBLEMS if p["split"] == "discovery_train"}
    val_doms = {p["domain"] for p in SEARCH_COT_PROBLEMS if p["split"] == "discovery_val"}
    opt_doms = {p["domain"] for p in SEARCH_COT_PROBLEMS if p["split"] == "optima"}
    assert train_doms.isdisjoint(val_doms)
    assert train_doms.isdisjoint(opt_doms)
    assert val_doms.isdisjoint(opt_doms)
    assert len(train_doms | val_doms | opt_doms) == 9


def test_100pct_same_generator_and_zero_answer_leakage() -> None:
    from neural_mri.wave6_search_cot import read_json, read_jsonl
    from neural_mri.wave6_search_cot.search_cot_problems import assert_no_answer_leakage

    records = read_jsonl(WAVE6B_DIR / "search_cot_rollouts.jsonl")
    pools_doc = read_json(WAVE6B_DIR / "search_cot_pools.json")
    harv = read_json(WAVE6B_DIR / "search_cot_harvest_summary.json")

    assert harv["total_npz_mb"] <= 35.0
    assert harv["within_npz_budget_35mb"] is True

    main_pairs = pools_doc["main_pairs"]
    park_pairs = pools_doc["parkinsons_pairs"]
    opt_pools = [p for p in pools_doc["candidate_pools"] if p["split"] == "optima"]

    assert len(main_pairs) >= 100
    assert sum(1 for p in main_pairs if p["split"] == "optima") >= 36
    assert len(park_pairs) >= 50
    assert len(opt_pools) >= 30
    assert pools_doc["same_generator_fraction_main"] == 1.0
    assert pools_doc["same_generator_fraction_parkinsons"] == 1.0

    for p in main_pairs:
        assert p["generator_pos"] == p["generator_neg"]
        assert p["problem_id_pos"] == p["problem_id_neg"]
        assert p["same_generator_pair"] is True

    for p in park_pairs:
        assert p["generator_pos"] == p["generator_neg"]
        assert p["problem_id_pos"] == p["problem_id_neg"]
        assert int(p["is_correct_pos"]) == 0
        assert int(p["is_correct_neg"]) == 0

    for r in records:
        assert 5 <= int(r["n_steps"]) <= 16
        assert_no_answer_leakage(r["steps"])


def test_strict_causal_zero_lookahead_suffix_mutation() -> None:
    from neural_mri.platonic_engine import fit_symmetrized_group_cca, leace_erase
    from neural_mri.wave4_discovery.bivector_reasoning import BK_DIR, _fit_locked_cmv_peel0_projectors
    from neural_mri.wave6_search_cot import read_json, read_jsonl
    from neural_mri.wave6_search_cot.search_cot_control import (
        compute_causal_prefix_confounds,
        extract_causal_prefix_topology_features,
        prefix_step_count,
        score_single_prefix_causal,
    )

    records = read_jsonl(WAVE6B_DIR / "search_cot_rollouts.jsonl")
    pools_doc = read_json(WAVE6B_DIR / "search_cot_pools.json")
    with np.load(WAVE6B_DIR / "search_cot_states_qwen.npz", allow_pickle=False) as zq:
        Hq_g = zq["H_goal"].astype(np.float64)
        Hq_s = zq["H_steps"].astype(np.float64)
        offsets = zq["step_offsets"].astype(np.int64)
        se_q = zq["sent_entropy"].astype(np.float64)
        sl_q = zq["sent_logprob"].astype(np.float64)
    with np.load(WAVE6B_DIR / "search_cot_states_granite.npz", allow_pickle=False) as zg:
        Hg_g = zg["H_goal"].astype(np.float64)
        Hg_s = zg["H_steps"].astype(np.float64)

    slens = np.diff(offsets)
    lp0_q, lp0_g = _fit_locked_cmv_peel0_projectors(BK_DIR)
    Dq_p0 = lp0_q.transform(Hq_s - np.repeat(Hq_g, slens, axis=0))
    Dg_p0 = lp0_g.transform(Hg_s - np.repeat(Hg_g, slens, axis=0))

    tr_pairs = [p for p in pools_doc["main_pairs"] if p["split"] == "discovery_train"]
    tr_u = np.array([int(p["pos_idx"]) for p in tr_pairs], dtype=np.int64)
    tr_v = np.array([int(p["neg_idx"]) for p in tr_pairs], dtype=np.int64)
    tr_tids = np.unique(np.concatenate([tr_u, tr_v]))
    tr_sidx = np.concatenate([np.arange(offsets[t], offsets[t + 1]) for t in tr_tids])

    C_q = np.zeros((len(Dq_p0), 8), dtype=np.float64)
    for i, r in enumerate(records):
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        for loc in range(s1 - s0):
            wi = s0 + loc
            C_q[wi] = compute_causal_prefix_confounds(r["goal"], r["steps"][: loc + 1], se_q[s0 : wi + 1], sl_q[s0 : wi + 1])
    lq = leace_erase(Dq_p0[tr_sidx], C_q[tr_sidx], Dq_p0, tol=1e-12)
    Dq = lq.X_splits[0]
    cca = fit_symmetrized_group_cca(
        (np.add.reduceat(Dq, offsets[:-1], 0) / slens[:, None])[tr_u],
        (np.add.reduceat(Dq, offsets[:-1], 0) / slens[:, None])[tr_v],
        (np.add.reduceat(Dg_p0, offsets[:-1], 0) / slens[:, None])[tr_u],
        (np.add.reduceat(Dg_p0, offsets[:-1], 0) / slens[:, None])[tr_v],
        n_pca=32,
        ridge=0.10,
        max_modes=8,
    )
    Qq = cca.transform_a(Dq)
    top2 = np.array([0, 1], dtype=np.int64)
    F_tr = np.array(
        [extract_causal_prefix_topology_features(Qq[offsets[t] : offsets[t] + prefix_step_count(int(slens[t]), 0.50)], top2)[0] for t in tr_tids]
    )
    Z_tr = np.array(
        [
            [
                float(prefix_step_count(int(slens[t]), 0.50)),
                float(C_q[offsets[t] + prefix_step_count(int(slens[t]), 0.50) - 1, 0]),
                1.0 / np.sqrt(max(1.0, float(prefix_step_count(int(slens[t]), 0.50) - 1))),
            ]
            for t in tr_tids
        ]
    )
    lfq = leace_erase(F_tr, Z_tr, tol=1e-12)
    mu = lfq.X_train.mean(axis=0)
    sd = np.clip(lfq.X_train.std(axis=0), 1e-8, None)
    w = np.linspace(0.2, -0.1, 8)

    opt_idx = int([p for p in pools_doc["main_pairs"] if p["split"] == "optima"][0]["pos_idx"])
    s0, s1 = int(offsets[opt_idx]), int(offsets[opt_idx + 1])
    m50 = prefix_step_count(s1 - s0, 0.50)

    # Original prefix score
    res_orig = score_single_prefix_causal(
        Hq_g[opt_idx], Hq_s[s0 : s0 + m50], se_q[s0 : s0 + m50], sl_q[s0 : s0 + m50],
        records[opt_idx]["goal"], records[opt_idx]["steps"][:m50],
        lp0=lp0_q, leace_prefix=lq, cca=cca, is_model_a=True,
        top_planes=top2, leace_feat=lfq, topo_mu=mu, topo_sd=sd, w_topo=w,
    )
    # Wildly mutate all future suffix steps [m50:] and verify ZERO drift!
    H_mut = Hq_s[s0:s1].copy()
    se_mut = se_q[s0:s1].copy()
    sl_mut = sl_q[s0:s1].copy()
    steps_mut = list(records[opt_idx]["steps"])
    H_mut[m50:] = 9999.0
    se_mut[m50:] = -777.0
    sl_mut[m50:] = 777.0
    for j in range(m50, len(steps_mut)):
        steps_mut[j] = "CORRUPTED FUTURE SUFFIX STEP THAT MUST NEVER LEAK."

    res_mut = score_single_prefix_causal(
        Hq_g[opt_idx], H_mut[:m50], se_mut[:m50], sl_mut[:m50],
        records[opt_idx]["goal"], steps_mut[:m50],
        lp0=lp0_q, leace_prefix=lq, cca=cca, is_model_a=True,
        top_planes=top2, leace_feat=lfq, topo_mu=mu, topo_sd=sd, w_topo=w,
    )
    assert abs(res_orig["score"] - res_mut["score"]) == 0.0
    assert np.array_equal(res_orig["prefix_confounds"], res_mut["prefix_confounds"])


def test_gate5_two_sided_scaling_and_leace_residuals() -> None:
    from neural_mri.wave6_search_cot import read_json

    summary = read_json(WAVE6B_DIR / "search_cot_control_summary.json")
    g5 = summary["part1_conditional_null_gate5"]
    assert g5["leace_max_cov_lt_1e14"] is True
    assert float(g5["leace_qwen_max_cov_residual"]) < 1e-14
    assert float(g5["leace_granite_max_cov_residual"]) < 1e-14
    assert float(g5["feature_leace_tau50_max_cov"]) < 1e-14
    # Two-sided Gate #5 trap empirically demonstrated: O(m^2) over-sum vs O(1/sqrt(m-1)) over-divide vs Brownian+LEACE
    assert float(g5["full_trace"]["raw_allpairs_parkinsons"]["win_rate"]) >= 0.80
    assert float(g5["full_trace"]["naive_1_over_m_s7_r_vs_steps"]) <= -0.35
    assert abs(float(g5["prefix_tau_050"]["brownian_leace_parkinsons"]["win_rate"]) - 0.50) <= 0.15
    assert float(summary["part3_causal_online_early_abort"]["assay3b_iso_compute_tau050"]["causal_single_prefix_parity_err"]) < 1e-11


def test_zero_torch_isolated_offline_runner_and_idempotence() -> None:
    master_before = json.loads((WAVE6B_DIR / "wave6b_master_summary.json").read_text(encoding="utf-8"))
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_wave6b_offline_suite.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Offline runner failed:\n{proc.stdout}\n{proc.stderr}"
    assert "zero_torch=True" in proc.stdout
    assert "bitwise_parity=True" in proc.stdout

    master_after = json.loads((WAVE6B_DIR / "wave6b_master_summary.json").read_text(encoding="utf-8"))
    assert master_after["zero_torch_verified"] is True
    assert master_after["bitwise_parity_verified"] is True
    assert master_after["elapsed_total_seconds"] == master_before["elapsed_total_seconds"]
    assert master_after["peak_rss_mb"] == master_before["peak_rss_mb"]

    md_text = (ROOT / "RESULTS_WAVE6B_SEARCH_COT_CONTROL.md").read_text(encoding="utf-8")
    assert "file://" not in md_text


def test_observatory_hub_wave6b_routes_and_19_badge() -> None:
    # Verify Hub boots with zero PyTorch imports in an isolated subprocess check first
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from neural_mri.observatory_hub import create_unified_hub_app; "
            "app = create_unified_hub_app(verify_full_sha256=False); "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules; print('HUB_ZERO_TORCH_OK')",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0 and "HUB_ZERO_TORCH_OK" in probe.stdout, probe.stderr

    from neural_mri.observatory_hub import create_unified_hub_app

    client = TestClient(create_unified_hub_app(verify_full_sha256=False))
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "19/19 SHA-256 Archives Intact" in r_home.text
    assert "/search-cot-control" in r_home.text

    r_page = client.get("/search-cot-control")
    assert r_page.status_code == 200
    assert "Gate #5" in r_page.text
    assert "100.0% same-generator" in r_page.text

    r_api = client.get("/api/wave6b/summary")
    assert r_api.status_code == 200
    payload = r_api.json()
    assert payload["control_summary"]["headlines"]["same_generator_fraction"] == 1.0
    assert payload["master"]["archives_19_exit"]["manifests_verified"] == 19

    r_fig = client.get("/api/wave6b/figure")
    assert r_fig.status_code == 200
    assert r_fig.headers["content-type"].startswith("image/svg+xml")
    root_el = ET.fromstring(r_fig.content)
    assert root_el.tag.endswith("svg")
