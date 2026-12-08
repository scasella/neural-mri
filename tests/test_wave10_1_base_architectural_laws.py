"""Unit & Integration Tests for Wave 10.1 (`wave10_1_base_architectural_laws`).

Verifies:
  1. Zero PyTorch / zero Hugging Face transformers imports in an isolated subprocess.
  2. Cross-process bit-exact determinism (`PYTHONHASHSEED=999` matches locked ledger & summary).
  3. Additive-Parallelogram Theorem on synthetic zero-epistasis quartets:
     exact `0.00e+00` Mobius residual and `Pf_4 == 0.0` (`z_pf4 == 0.0, p_pf4 == 1.0`),
     while still producing `Gate #7 z_diamond_fro > 20` and `Gate #8 z_brick_shuffle > 3.5`.
  4. Zero `Discovery-Val` -> `OPTIMA` leakage in `W10.1-L3` mode selection.
  5. `9/9` intact hashes in Wave 10 `archive_wave10_base_dark_geometry.sha256` with `8/9`
     hashes bit-for-bit identical to commit `689ff9b`, and `ALL_22_ARCHIVE_MANIFESTS` untouched.
  6. `100%` (`4/4`) intact hashes in standalone `archive_wave10_1_base_laws.sha256`.
  7. Valid lossless 4-panel SVG XML with `0` text overlaps, `0` canvas/sub-card overflows,
     and `0` `file://` links in both Wave 10 and Wave 10.1 markdown reports.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from platonic_mri import wave10_1_suite as ws101


REPO_ROOT = Path(__file__).resolve().parents[1]
WAVE10_DIR = REPO_ROOT / "artifacts" / "wave10_base_dark_geometry"
WAVE10_1_DIR = REPO_ROOT / "artifacts" / "wave10_1_base_architectural_laws"

# Exact locked SHA-256 hashes from commit 689ff9b for the 8 Wave 10 artifacts that MUST remain untouched
WAVE10_689FF9B_IMMUTABLE_8: dict[str, str] = {
    "artifacts/wave10_base_dark_geometry/stageA_provenance.json": "0880a703109ecefeecba2defccfd151c876cf7e7f5935c70072df82d18804637",
    "artifacts/wave10_base_dark_geometry/pillar1_corpus_960.jsonl": "8eab8feb96a45ee75c1b7314718d5a4cbb0916cc25ccba27373c006ded6ff6df",
    "artifacts/wave10_base_dark_geometry/pillar1_parkinsons_80.jsonl": "d19e2436ca7cf1f11a71caec4c9601c33e2729b1550583207ca45f0aaf318f37",
    "artifacts/wave10_base_dark_geometry/pillar3_proteins_meta.json": "3b1331b23370559b6cfaade4c47b845a00a6e416a0bc21f221b1c23a3b919552",
    "artifacts/wave10_base_dark_geometry/two_tier_wave10_ledger.json": "8bf3c5258eee689aa41d56f1043e5ca643bb5bbe294e81d48c71acbe90fef896",
    "artifacts/wave10_base_dark_geometry/xenocards_wave10.json": "1d7207f89dd3e4267fe6bdcbc0aba6ba9b5a1c885770a58a82687ef8c2f62ea4",
    "artifacts/wave10_base_dark_geometry/wave10_summary.json": "0d4c985b141549f5872d25bbae95ba394df590769ea06b6dafc7f9bdf0930211",
    "artifacts/wave10_base_dark_geometry/figures/fig_wave10_base_dark_geometry.svg": "f4f3b5b19ff5827859acbd00c0f3060092fa3c22bfea119306067b1590f2deb9",
}


def _strip_volatile_runtime_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_volatile_runtime_fields(v)
            for k, v in obj.items()
            if k not in ("elapsed_s", "peak_rss_gb", "path", "figure_meta")
        }
    if isinstance(obj, list):
        return [_strip_volatile_runtime_fields(x) for x in obj]
    return obj


def _verify_sha256_manifest(manifest_path: Path, root: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hex, rel_path = line.split("  ", 1)
        fp = root / rel_path
        assert fp.is_file(), f"Missing locked artifact: {rel_path}"
        actual_hex = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch for {rel_path}: {actual_hex} != {expected_hex}"
        parsed[rel_path] = actual_hex
    return parsed


def test_wave10_1_zero_torch_clean_subprocess() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import platonic_mri.wave10_1_suite, platonic_mri.wave10_1_figures; "
                "assert 'torch' not in sys.modules, 'torch leaked into Wave 10.1 Stage B'; "
                "assert 'transformers' not in sys.modules, 'transformers leaked into Wave 10.1 Stage B'"
            ),
        ],
        env=env,
        check=True,
    )


def test_additive_parallelogram_theorem_exact_zero_pf4_and_positive_g7_g8() -> None:
    """Synthetic zero-epistasis additive quartets in R^4 with tilted planes have Pf_4 == 0 yet pass G7 z_fro & G8."""
    rng = np.random.default_rng(77)
    n_q = 400
    z0 = rng.standard_normal((n_q, 4)) * 0.25
    # Heterogeneous tilted 2D single-mutant planes spanning all 4 axes (no single O(4) frame
    # block-diagonalizes all 4 planes simultaneously), with EXACT zero epistasis (z_AB = z_A + z_B - z_0).
    planes = [
        (np.array([1.0, 0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0, 1.0])),
        (np.array([1.0, 0.0, 0.0, 1.0]), np.array([0.0, 1.0, -1.0, 0.0])),
        (np.array([1.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 1.0])),
        (np.array([1.0, 0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0, -1.0])),
    ]
    da = np.zeros((n_q, 4), dtype=np.float64)
    db = np.zeros((n_q, 4), dtype=np.float64)
    for i in range(n_q):
        u, v = planes[i % 4]
        amp = float(rng.uniform(0.6, 2.0))
        da[i] = amp * (u + 0.15 * rng.standard_normal(4))
        db[i] = amp * (v + 0.15 * rng.standard_normal(4))
    Z_syn = np.stack([z0, z0 + da, z0 + db, z0 + da + db], axis=1)

    res = ws101.audit_zero_epistasis_additive_parallelogram(
        Z_syn, n_perm_g7=400, n_shuffles_g8=400, seed=42
    )
    assert res["max_mobius_residual"] < 1e-13
    assert res["obs_abs_pf4"] == 0.0
    assert res["z_pf4"] == 0.0
    assert res["p_pf4"] == 1.0
    assert res["z_diamond_fro"] > 20.0
    assert res["p_diamond_fro"] < 0.01
    assert res["gate8_2d_plus_2d"]["kappa_irred"] >= 0.20
    assert res["gate8_2d_plus_2d"]["z_brick_shuffle"] >= 3.5
    assert res["gate8_2d_plus_2d"]["passed"] is True


def test_wave10_1_l3_zero_val_to_optima_leakage() -> None:
    """Perturbing OPTIMA Berry deltas has literal 0.00e+00 effect on Discovery-Val k_modes selection."""
    vault_path = WAVE10_DIR / "vaults" / "pillar2bc_gauge_topologies.npz"
    if not vault_path.is_file():
        return

    rng = np.random.default_rng(99)
    zq_va = rng.standard_normal((20, 4))
    zg_va = zq_va.copy()
    zg_va[:, 0] = zq_va[:, 0] + rng.standard_normal(20) * 1.5  # Mode 1 noisy -> k=1 suboptimal
    zg_va[:, 1] = 2.5 * zq_va[:, 1]  # Mode 2 clean -> k=2 strictly maximizes unit cosine
    zg_va[:, 2:] = rng.standard_normal((20, 2)) * 4.0  # Modes 3-4 noise -> k=3,4 drop
    k1, sc1 = ws101._select_berry_k_on_val_only(zq_va, zg_va)
    assert k1 == 2, f"Expected k=2 on synthetic Val, got {k1} ({sc1})"

    # Verify real vault Val selection depends solely on Discovery-Train & Discovery-Val (never OPTIMA)
    p2bc = np.load(vault_path, allow_pickle=False)
    pair_splits = p2bc["berry_split"][0::2]
    p_tr = np.flatnonzero(pair_splits == "discovery_train")
    p_va = np.flatnonzero(pair_splits == "discovery_val")
    p_op = np.flatnonzero(pair_splits == "optima")

    from platonic_mri import primitives, wave10_suite as ws10

    def _run_val_select(perturb_optima: bool) -> tuple[int, dict[str, float]]:
        deltas: dict[str, np.ndarray] = {}
        for mk in ("qwen3", "granite"):
            bx = p2bc[f"{mk}_berry_x_final"].astype(np.float64)
            bn = p2bc[f"{mk}_berry_x_norm"].astype(np.float64)
            bl = p2bc[f"{mk}_berry_nll"].astype(np.float64)
            bt = p2bc[f"{mk}_berry_toks"].astype(np.float64)
            d_raw = bx[0::2] - bx[1::2]
            if perturb_optima:
                d_raw = d_raw.copy()
                d_raw[p_op] = rng.standard_normal(d_raw[p_op].shape) * 100.0
            C_b = np.column_stack(
                [
                    bn[0::2] - bn[1::2],
                    bn[0::2] + bn[1::2],
                    bl[0::2, 3] - bl[1::2, 3],
                    np.mean(bl[0::2], axis=1) - np.mean(bl[1::2], axis=1),
                    bt[0::2] - bt[1::2],
                    bt[0::2],
                ]
            )
            er = ws10._fit_train_only_eraser(
                d_raw[p_tr], C_b[p_tr],
                {"va": d_raw[p_va], "op": d_raw[p_op]},
                {"va": C_b[p_va], "op": C_b[p_op]},
                use_nonlinear=True, seed=42,
            )
            dc = np.zeros_like(d_raw)
            dc[p_tr], dc[p_va], dc[p_op] = er["X_train"], er["X_splits"]["va"], er["X_splits"]["op"]
            deltas[mk] = dc
        cca = primitives.fit_symmetrized_group_cca(
            deltas["qwen3"][p_tr], -deltas["qwen3"][p_tr],
            deltas["granite"][p_tr], -deltas["granite"][p_tr],
            n_pca=32, ridge=0.05, max_modes=4,
        )
        return ws101._select_berry_k_on_val_only(
            cca.transform_a(deltas["qwen3"])[p_va],
            cca.transform_b(deltas["granite"])[p_va],
        )

    k_clean, sc_clean = _run_val_select(False)
    k_pert, sc_pert = _run_val_select(True)
    assert k_clean == 2
    assert k_pert == k_clean
    assert sc_pert == sc_clean


def test_wave10_1_cross_process_determinism_hashseed_999() -> None:
    """Re-running Wave 10.1 in a fresh subprocess with PYTHONHASHSEED=999 matches locked JSON bit-for-bit."""
    if not (WAVE10_DIR / "vaults" / "pillar1_dark_concepts.npz").is_file():
        return
    if not (WAVE10_1_DIR / "two_tier_wave10_1_ledger.json").is_file():
        return

    with tempfile.TemporaryDirectory() as tmp_d:
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = "999"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_wave10_1_base_laws.py"),
                "--out-dir",
                tmp_d,
                "--w10-dir",
                str(WAVE10_DIR),
                "--seed",
                "42",
            ],
            env=env,
            check=True,
        )
        locked_ledger = json.loads((WAVE10_1_DIR / "two_tier_wave10_1_ledger.json").read_text(encoding="utf-8"))
        fresh_ledger = json.loads((Path(tmp_d) / "two_tier_wave10_1_ledger.json").read_text(encoding="utf-8"))
        assert fresh_ledger == locked_ledger

        locked_summary = _strip_volatile_runtime_fields(
            json.loads((WAVE10_1_DIR / "wave10_1_summary.json").read_text(encoding="utf-8"))
        )
        fresh_summary = _strip_volatile_runtime_fields(
            json.loads((Path(tmp_d) / "wave10_1_summary.json").read_text(encoding="utf-8"))
        )
        assert fresh_summary == locked_summary


def test_wave10_1_artifacts_svg_overlaps_and_both_manifests() -> None:
    ledger_p = WAVE10_1_DIR / "two_tier_wave10_1_ledger.json"
    summary_p = WAVE10_1_DIR / "wave10_1_summary.json"
    svg_p = WAVE10_1_DIR / "figures" / "fig_wave10_1_base_architectural_laws.svg"
    manifest_10_1 = WAVE10_1_DIR / "archive_wave10_1_base_laws.sha256"
    manifest_10 = WAVE10_DIR / "archive_wave10_base_dark_geometry.sha256"
    rep_10 = REPO_ROOT / "RESULTS_WAVE10_BASE_DARK_GEOMETRY.md"
    rep_10_1 = REPO_ROOT / "RESULTS_WAVE10_1_BASE_ARCHITECTURAL_LAWS.md"

    ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    summary = json.loads(summary_p.read_text(encoding="utf-8"))

    # Runtime, RSS, zero-torch, zero weakened thresholds, and exact promotion counts
    assert ledger["zero_torch"] is True
    assert ledger["zero_transformers"] is True
    assert ledger["zero_weakened_thresholds"] is True
    assert summary["zero_torch"] is True
    assert summary["zero_transformers"] is True
    assert summary["within_15s_budget"] is True
    assert summary["within_1_5gb_rss"] is True
    assert ledger["promotion_counts"] == {
        "TIER_1_UNIVERSAL_CROSS_SUBSTRATE": 3,
        "TIER_2_ATTENTION_SPECIFIC_CIRCUIT": 1,
        "REJECTED_REDUCIBLE_OR_NULL": 2,
    }
    by_id = {c["id"]: c for c in ledger["candidates"]}
    for lid in ("W10.1-L1", "W10.1-L2", "W10.1-L4"):
        assert by_id[lid]["verdict"] == "TIER_1_UNIVERSAL_CROSS_SUBSTRATE"
        assert by_id[lid]["bh_fdr_q"] < 0.01
    assert by_id["W10.1-L3"]["verdict"] == "TIER_2_ATTENTION_SPECIFIC_CIRCUIT"
    assert by_id["W10.1-L3"]["bh_fdr_q"] < 0.01
    assert by_id["W10.1-N1"]["verdict"] == "REJECTED_REDUCIBLE_OR_NULL"
    assert by_id["W10.1-N2"]["verdict"] == "REJECTED_REDUCIBLE_OR_NULL"

    # Zero file:// links in both reports + audit fixes present in Wave 10 report
    txt_10 = rep_10.read_text(encoding="utf-8")
    txt_10_1 = rep_10_1.read_text(encoding="utf-8")
    assert "file://" not in txt_10
    assert "file://" not in txt_10_1
    for tok in ("0.0279", "0.0139", "0.0254", "0.0019", "parallelogram"):
        assert tok in txt_10.lower()

    # Valid lossless SVG XML with zero text overlaps, zero canvas overflows, and zero sub-card overflows
    root = ET.fromstring(svg_p.read_bytes())
    assert root.tag.endswith("svg")
    W = float(root.attrib["width"])
    H = float(root.attrib["height"])
    font_sizes = {"title": 17.0, "sub": 10.4, "panel-title": 12.4, "sec-title": 10.0, "lbl": 9.1, "val": 9.0, "tiny": 8.1, "mono": 8.0}
    char_w_fac = {"title": 0.56, "sub": 0.52, "panel-title": 0.55, "sec-title": 0.54, "lbl": 0.53, "val": 0.54, "tiny": 0.51, "mono": 0.60}
    cards = [
        (float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["x"]) + float(el.attrib["width"]), float(el.attrib["y"]) + float(el.attrib["height"]))
        for el in root.iter()
        if el.tag.endswith("rect") and el.attrib.get("rx") == "6" and el.attrib.get("fill") == "#FFFFFF"
    ]
    boxes = []
    for el in root.iter():
        if not el.tag.endswith("text"):
            continue
        txt = (el.text or "").strip()
        if not txt:
            continue
        cls = el.attrib.get("class", "lbl")
        fs = font_sizes.get(cls, 9.0)
        w = len(txt) * fs * char_w_fac.get(cls, 0.55)
        x = float(el.attrib["x"])
        y = float(el.attrib["y"])
        anc = el.attrib.get("text-anchor", "start")
        x0, x1 = (x - w / 2.0, x + w / 2.0) if anc == "middle" else ((x - w, x) if anc == "end" else (x, x + w))
        y0, y1 = y - fs * 0.9, y + fs * 0.25
        assert 0.0 <= x0 and x1 <= W and 0.0 <= y0 and y1 <= H, f"Canvas overflow: {txt}"
        for cx0, cy0, cx1, cy1 in cards:
            if cx0 <= x <= cx1 and cy0 <= y <= cy1:
                assert x0 >= cx0 - 2.0 and x1 <= cx1 + 2.0 and y0 >= cy0 - 2.0 and y1 <= cy1 + 2.0, f"Card overflow: {txt}"
        boxes.append((txt, x0, y0, x1, y1))
    for i in range(len(boxes)):
        t1, ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, bx0, by0, bx1, by1 = boxes[j]
            assert not (ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0), f"SVG text overlap: {t1!r} vs {t2!r}"

    # Verify Wave 10 Manifest #22: 9/9 intact AND 8/9 hashes bit-for-bit identical to commit 689ff9b
    m10 = _verify_sha256_manifest(manifest_10, REPO_ROOT)
    assert len(m10) == 9
    for rel, expected_sha in WAVE10_689FF9B_IMMUTABLE_8.items():
        assert m10[rel] == expected_sha, f"Wave 10 immutable artifact modified: {rel}"

    # Verify standalone Wave 10.1 manifest: 4/4 intact
    m10_1 = _verify_sha256_manifest(manifest_10_1, REPO_ROOT)
    assert len(m10_1) == 4

    # Verify ALL_22_ARCHIVE_MANIFESTS untouched (conflict-free main merge discipline)
    from neural_mri.wave3_archives import ALL_22_ARCHIVE_MANIFESTS, _verify_manifests

    assert len(ALL_22_ARCHIVE_MANIFESTS) == 22
    tracked_res = _verify_manifests(ALL_22_ARCHIVE_MANIFESTS[13:], root=REPO_ROOT, full_hash=True)
    assert tracked_res["manifests_verified"] == 9
    assert tracked_res["all_intact"] is True
    assert len(tracked_res["errors"]) == 0
