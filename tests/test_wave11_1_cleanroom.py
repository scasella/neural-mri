"""Unit tests for Wave 11.1 (`wave11_1_cleanroom_12d_cycles`) clean-room corpus,
Brownian-bridge detrending, unsupervised S_3 centroid gauge alignment, full-rank 13-step
12D exterior Pfaffian/Hodge hierarchy, and prior 20-manifest immutability.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from platonic_mri import hyperdim, primitives, wave11_1_corpora as w111


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cleanroom_corpus_counts_uniqueness_and_zero_crutches() -> None:
    trajs, parks = w111.build_wave11_1_trajectories(n_quadruples_per_science=60, seed=42)
    assert len(trajs) == 6 * 60 * 4 == 1440
    assert len(parks) == 15 * 4 == 60
    all_items = trajs + parks

    # All 1,440 main trajectories have 100% unique prompt texts (zero synthetic IDs, zero duplicates)
    assert len({t["text"] for t in trajs}) == 1440
    assert len({p["text"] for p in parks}) == 60

    # Zero forbidden tags, zero lookahead verbs/phrases, zero Wave 11 state names (underscore or space!)
    w11_state_names_space = [
        "low energy bound",
        "activated transfer",
        "dissipative reset",
        "phase lag",
        "reactive surge",
        "frequency overshoot",
        "toxin dominance",
        "resistant bloom",
        "sensitive rebound",
        "lock request",
        "wait escalation",
        "retry livelock",
        "chemisorption",
        "bond activation",
        "product turnover",
        "goal expansion",
        "lemma rewrite",
        "cyclic reduction",
    ]
    for item in all_items:
        txt = item["text"]
        txt_low = txt.lower()
        for pat in w111.FORBIDDEN_TAG_SUBSTRINGS:
            assert pat not in txt, f"Forbidden tag {pat!r} found in {item['kind']}"
        for phr in w111.FORBIDDEN_LOOKAHEAD_PHRASES:
            assert phr.lower() not in txt_low, f"Forbidden lookahead {phr!r} found in {item['kind']}"
        for nm in w11_state_names_space:
            assert nm not in txt_low, f"Wave 11 state label {nm!r} found in {item['kind']}"
        assert "transition" not in txt_low, f"Lookahead word 'transition' found in {item['kind']}"
        assert "looping" not in txt_low, f"Meta word 'looping' found in {item['kind']}"

        # Exact 13 observations, zero self-stutters, exact loop closure (t=12 matches t=0)
        seq = item["state_sequence"]
        assert len(seq) == 13
        assert len(item["step_end_chars"]) == 13
        assert seq[0] == seq[12]
        assert all(seq[i] != seq[i + 1] for i in range(12)), f"Self-stutter in {item['kind']}: {seq}"
        assert item["obs_bodies"][0] == item["obs_bodies"][12]
        assert item["step_end_chars"][-1] == len(txt)


def test_multiset_equality_thue_morse_and_hinge_bridge_omission() -> None:
    trajs, _ = w111.build_wave11_1_trajectories(n_quadruples_per_science=60, seed=42)
    by_quad: dict[int, dict[str, dict]] = {}
    for t in trajs:
        by_quad.setdefault(int(t["quad_id"]), {})[t["kind"]] = t

    assert len(by_quad) == 360
    omitted_counts_by_sci: dict[str, Counter[int]] = {}

    for qid, qmap in by_quad.items():
        assert set(qmap.keys()) == {"T_fwd", "T_rev", "T_eq", "T_hinge"}
        tf, tr, te, th = qmap["T_fwd"], qmap["T_rev"], qmap["T_eq"], qmap["T_hinge"]

        # Exact identical header across all 4 trajectories in every quadruple
        hdrs = [x["text"].splitlines()[0] for x in (tf, tr, te, th)]
        assert len(set(hdrs)) == 1
        assert hdrs[0].startswith("Sequential observation log (")

        # 100% identical state counts (5a, 4b, 4c), observation multiset, and word multiset across T_fwd, T_rev, T_eq
        assert Counter(tf["state_sequence"]) == Counter(tr["state_sequence"]) == Counter(te["state_sequence"])
        assert sorted(Counter(tf["state_sequence"]).values()) == [4, 4, 5]
        assert Counter(tf["obs_bodies"]) == Counter(tr["obs_bodies"]) == Counter(te["obs_bodies"])
        assert Counter(tf["text"].split()) == Counter(tr["text"].split()) == Counter(te["text"].split())
        assert tf["word_count"] == tr["word_count"] == te["word_count"]

        # Verify signed winding & Thue-Morse zero 1st-moment time asymmetry on T_eq
        def _turn_signs(seq: list[int]) -> list[int]:
            # Each 3-step turn (seq[3k], seq[3k+1], seq[3k+2], seq[3k+3]) is +1 if (b-a)%3 == 1 else -1
            signs = []
            for k in range(4):
                s0, s1, s2, s3 = seq[3 * k], seq[3 * k + 1], seq[3 * k + 2], seq[3 * k + 3]
                assert s3 == s0
                d1 = (s1 - s0) % 3
                d2 = (s2 - s1) % 3
                d3 = (s3 - s2) % 3
                assert d1 == d2 == d3 and d1 in (1, 2)
                signs.append(+1 if d1 == 1 else -1)
            return signs

        assert _turn_signs(tf["state_sequence"]) == [+1, +1, +1, +1]
        assert _turn_signs(tr["state_sequence"]) == [-1, -1, -1, -1]
        eq_turns = _turn_signs(te["state_sequence"])
        assert eq_turns in ([+1, -1, -1, +1], [-1, +1, +1, -1])
        assert sum(eq_turns) == 0, "T_eq net winding must be 0"
        assert sum(k * w for k, w in enumerate(eq_turns)) == 0, "T_eq 1st time moment must be 0"

        # Verify T_hinge traverses strictly 2 undirected edges and NEVER traverses its omitted bridge
        h_seq = th["state_sequence"]
        edges = {frozenset((h_seq[i], h_seq[i + 1])) for i in range(12)}
        assert len(edges) == 2
        bridge_id_to_pair = {0: frozenset((0, 1)), 1: frozenset((1, 2)), 2: frozenset((2, 0))}
        om = int(th["omitted_bridge"])
        assert bridge_id_to_pair[om] not in edges
        omitted_counts_by_sci.setdefault(th["science"], Counter())[om] += 1

    # Exact 20/20/20 omitted-bridge balance in every single science
    for sci, cnt in omitted_counts_by_sci.items():
        assert dict(cnt) == {0: 20, 1: 20, 2: 20}, f"Imbalanced hinge bridges for {sci}: {cnt}"


def test_brownian_bridge_detrend_exact_invariance() -> None:
    rng = np.random.default_rng(123)
    N, T, k = 16, 13, 12
    t = np.arange(T, dtype=np.float64)[None, :, None]  # 0..12

    # Pure period-3 harmonic signal: exact 0 attenuation under Brownian bridge detrending!
    a_cos = rng.standard_normal((N, 1, k))
    a_sin = rng.standard_normal((N, 1, k))
    harm3 = a_cos * np.cos(2.0 * np.pi * t / 3.0) + a_sin * np.sin(2.0 * np.pi * t / 3.0)

    # Arbitrary constant offset + linear context-accumulation drift
    offset = rng.standard_normal((N, 1, k)) * 5.0
    slope = rng.standard_normal((N, 1, k)) * 2.5
    drift = offset + slope * t

    detrended = w111.brownian_bridge_detrend(harm3 + drift)
    assert float(np.max(np.abs(detrended[:, -1, :] - detrended[:, 0, :]))) < 1e-13
    assert float(np.max(np.abs(w111.brownian_bridge_detrend(drift)))) < 1e-13
    assert float(np.max(np.abs(detrended - harm3))) < 1e-12


def test_full_rank_13step_12d_pfaffian_and_hodge_nonzero() -> None:
    rng = np.random.default_rng(7)
    # 1. Open 13-step trajectory in R^12 has tridiagonal path skew-matrix rank(P_13) = 12 (all 6 Cartan planes active!)
    Z_open = rng.standard_normal((8, 13, 12))
    bv_open = primitives.compute_brownian_spherical_bivector([Z_open[i] for i in range(8)], normalize_unit_sphere=True)
    Om_open = hyperdim.bivector_to_skew_matrix(bv_open, k=12)[0]
    hier_open = hyperdim.compute_exterior_wedge_hierarchy(Om_open, k=12)

    assert np.all(hier_open.cartan_freqs[:, 5] > 1e-4), f"Expected 6th Cartan freq > 0 on open 13-step path, got {hier_open.cartan_freqs[:, 5]}"
    assert np.all(np.abs(hier_open.pfaffian) > 1e-12), f"Expected nonzero Pf_12 on open 13-step path, got {hier_open.pfaffian}"
    assert np.all(np.abs(hier_open.hodge_chirality) > 1e-6), f"Expected nonzero chi_Hodge_12d, got {hier_open.hodge_chirality}"

    # 2. Closed zero-mean 12-cycle Z_ring lives in an 11D hyperplane (sum_{t=0..11} z_t = 0) and cyclic shift C_12 has rank 10:
    #    single trajectory has 5 active Cartan planes (lambda_5 > 0, nonzero 924-comp ||omega^3/3!||_2 > 0, lambda_6 == 0),
    #    while the ensemble mean across trajectories spans all 12D (lambda_6 > 0, Pf_12 != 0, chi_Hodge_12d != 0)!
    Z_ring = w111.brownian_bridge_detrend(Z_open)
    bv_ring = primitives.compute_brownian_spherical_bivector([Z_ring[i] for i in range(8)], normalize_unit_sphere=True)
    Om_ring = hyperdim.bivector_to_skew_matrix(bv_ring, k=12)[0]
    hier_ring = hyperdim.compute_exterior_wedge_hierarchy(Om_ring, k=12)
    assert np.all(hier_ring.cartan_freqs[:, 4] > 1e-4)
    assert np.all(hier_ring.wedge_norms[:, 2] > 1e-4)
    assert float(np.max(np.abs(hier_ring.cartan_freqs[:, 5]))) < 1e-12

    hier_ens = hyperdim.compute_exterior_wedge_hierarchy(np.mean(Om_ring, axis=0)[None, :, :], k=12)
    assert float(hier_ens.cartan_freqs[0, 5]) > 1e-4
    assert abs(float(hier_ens.pfaffian[0])) > 1e-14
    assert abs(float(hier_ens.hodge_chirality[0])) > 1e-6


def test_unsupervised_s3_centroid_alignment_recovers_planted_permutations() -> None:
    rng = np.random.default_rng(99)
    # 3 orthogonal static macro-state prototypes in R^12
    C_ref = np.zeros((3, 12), dtype=np.float64)
    C_ref[0, 0:4] = [1.0, 0.2, -0.1, 0.3]
    C_ref[1, 4:8] = [0.2, 1.0, 0.3, -0.2]
    C_ref[2, 8:12] = [-0.1, 0.3, 1.0, 0.2]

    # Planted permutations: sci 0 -> (0,1,2) (+1), sci 1 -> (1,2,0) (+1), sci 2 -> (2,1,0) (-1 odd!)
    planted = {0: (0, 1, 2), 1: (1, 2, 0), 2: (2, 1, 0)}
    Z_list, S_list, sci_list = [], [], []
    for sci_id, pi in planted.items():
        # Raw state pi[r] sits near reference centroid r
        inv_pi = {pi[r]: r for r in range(3)}
        for _ in range(24):
            seq = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0]
            traj = np.array([C_ref[inv_pi[s]] + 0.08 * rng.standard_normal(12) for s in seq])
            Z_list.append(traj)
            S_list.append(seq)
            sci_list.append(sci_id)

    Z_tr = np.asarray(Z_list)
    S_tr = np.asarray(S_list, dtype=np.int32)
    sci_tr = np.asarray(sci_list, dtype=np.int32)

    aligned, perm_map, parity_map = w111.align_discovery_train_s3_centroids(Z_tr, S_tr, sci_tr, ref_science_idx=0)
    assert perm_map == planted
    assert parity_map == {0: +1, 1: +1, 2: -1}
    # After alignment, all three sciences' room 0/1/2 centroids align with C_ref[0/1/2]
    for sci_id in (0, 1, 2):
        m = sci_tr == sci_id
        for r in range(3):
            mu_r = np.mean(Z_tr[m][aligned[m] == r], axis=0)
            cos = float(np.dot(mu_r, C_ref[r]) / (np.linalg.norm(mu_r) * np.linalg.norm(C_ref[r])))
            assert cos > 0.98


def test_manifest_20_untouched() -> None:
    from neural_mri.wave3_archives import TWENTIETH_MANIFEST, _verify_manifests

    res = _verify_manifests((TWENTIETH_MANIFEST,), root=REPO_ROOT, full_hash=True)
    assert res["all_intact"] is True
    assert res["files_verified"] == 8
    assert len(res["errors"]) == 0
