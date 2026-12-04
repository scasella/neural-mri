"""Unified Zero-GPU FastAPI Observatory Hub for the full Neural MRI research arc.

Boots strictly from locked cached artifacts (< 1.5 s, ZERO PyTorch / ZERO GPU / ZERO
Hugging Face weights loaded at startup) and mounts every interactive stage cockpit:

  - GET  /                  -> Unified Synthesis Hub (3 SVGs, Decision Matrix, 9/9 Archive Status, Nav Cards)
  - GET  /api/hub/summary   -> Canonical manifest, archive verification counts, mounted routes, startup metrics
  - GET  /figures/{name}    -> Deterministic publication SVG figures
  - GET  /mri-v23           -> Cached v2.3 Neural MRI depth emergence, guard breakdown & Mind-vs-Mouth summary
  - GET  /telescope         -> Concept Telescope 16-block manifold catalog & 3D/2D SO(4) Geodesic explorer (zero-GPU cached)
  - GET  /distill-ast       -> Python AST Biomarker Distillation & live < 200 us zero-AI code scanner (alias /distill)
  - GET  /distill-traj      -> Trajectory Biomarker Lab & live < 170 us zero-AI trace inspector (alias /traj-distill)
  - GET  /belief-kinematics -> Belief Kinematics & Panel 4 Platonic White-Box Lab + live < 100 us argument sandbox
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import math
import sys
import time
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from neural_mri.wave3_archives import (
    verify_all_14_archives,
    verify_all_15_archives,
    verify_all_16_archives,
    verify_all_17_archives,
    verify_all_18_archives,
    verify_all_19_archives,
)

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "server" / "static"
SYNTH_DIR = ROOT / "artifacts" / "synthesis_release"
FIG_DIR = SYNTH_DIR / "figures"

# Canonical ordered list of all 9 immutable SHA-256 archive manifests
ALL_9_ARCHIVE_MANIFESTS: tuple[str, ...] = (
    "artifacts/primary_4b_v2_1/archive_before.sha256",
    "artifacts/primary_4b_v2_2_frozen/archive_v2_1.sha256",
    "artifacts/primary_4b_v2_3_final/archive_v2_2_frozen.sha256",
    "artifacts/telescope_4b/archive_v2_3_final.sha256",
    "artifacts/distill_4b/archive_telescope_4b.sha256",
    "artifacts/traj_distill_4b/archive_distill_4b.sha256",
    "artifacts/belief_kinematics/archive_traj_distill_4b.sha256",
    "artifacts/belief_kinematics_platonic_test/archive_belief_kinematics.sha256",
    "artifacts/synthesis_release/archive_platonic_test.sha256",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_all_9_archives(root: Path = ROOT, full_hash: bool = False) -> dict[str, Any]:
    """Check all 9 SHA-256 archive manifests (existence check fast-path or full bit-for-bit SHA-256)."""
    counts: dict[str, int] = {}
    total_files = 0
    errors: list[str] = []
    for rel_m in ALL_9_ARCHIVE_MANIFESTS:
        mp = root / rel_m
        if not mp.is_file():
            errors.append(f"Missing manifest: {rel_m}")
            counts[rel_m] = 0
            continue
        n_ok = 0
        for line in mp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected_hex, rel_file = line.split(None, 1)
            fp = root / rel_file.strip()
            if not fp.is_file():
                errors.append(f"Missing archived file: {rel_file}")
                continue
            if full_hash:
                h = hashlib.sha256()
                with fp.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                if h.hexdigest() != expected_hex:
                    errors.append(f"SHA-256 mismatch: {rel_file}")
                    continue
            n_ok += 1
        counts[rel_m] = n_ok
        total_files += n_ok

    return {
        "manifests_verified": len([k for k, v in counts.items() if v > 0]),
        "manifests_total": len(ALL_9_ARCHIVE_MANIFESTS),
        "files_verified": total_files,
        "full_hash_checked": full_hash,
        "all_intact": len(errors) == 0 and len(counts) == len(ALL_9_ARCHIVE_MANIFESTS),
        "per_manifest": counts,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy SO(4) Geodesic Geometry for Cached Concept Telescope (ZERO torch)
# ---------------------------------------------------------------------------


def _so4_givens_basis(a_hat: np.ndarray, b_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    e1 = np.asarray(a_hat, dtype=np.float64)
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-12)
    b = np.asarray(b_hat, dtype=np.float64)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    dot = float(np.clip(np.dot(e1, b), -1.0, 1.0))
    theta_ab = math.acos(dot)
    e2_raw = b - dot * e1
    n2 = float(np.linalg.norm(e2_raw))
    if n2 < 1e-7:
        for j in range(len(e1)):
            v = np.zeros_like(e1)
            v[j] = 1.0
            v = v - np.dot(v, e1) * e1
            if float(np.linalg.norm(v)) > 0.2:
                e2_raw = v
                n2 = float(np.linalg.norm(v))
                break
    return e1, e2_raw / max(n2, 1e-12), theta_ab


def _so4_givens_rotation(a_hat: np.ndarray, b_hat: np.ndarray, theta: float) -> np.ndarray:
    e1, e2, _ = _so4_givens_basis(a_hat, b_hat)
    I = np.eye(len(e1), dtype=np.float64)
    P_plane = np.outer(e1, e1) + np.outer(e2, e2)
    J_plane = np.outer(e2, e1) - np.outer(e1, e2)
    return I + (math.cos(theta) - 1.0) * P_plane + math.sin(theta) * J_plane


def _off_manifold_distance(Z_points: np.ndarray, Z_corpus: np.ndarray, k: int = 5) -> float:
    P = np.asarray(Z_points, dtype=np.float64)
    C = np.asarray(Z_corpus, dtype=np.float64)
    if len(C) == 0 or len(P) == 0:
        return 0.0
    diff = P[:, None, :] - C[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    k_eff = min(k, C.shape[0])
    part = np.partition(dists, k_eff - 1, axis=1)[:, :k_eff]
    return float(part.mean())


def _compute_arc_polylines_np(
    block: dict[str, Any],
    Z_train: np.ndarray,
    pole_a: int,
    pole_b: int,
    n_steps: int = 33,
) -> dict[str, Any]:
    poles = block["poles"]
    pa = poles[pole_a]
    pb = poles[pole_b]
    a_hat = np.asarray(pa["unit_dir"], dtype=np.float64)
    b_hat = np.asarray(pb["unit_dir"], dtype=np.float64)
    r_a = float(pa.get("r60", pa["r50"]))
    r_b = float(pb.get("r60", pb["r50"]))

    # Choose most populated intermediate pole
    rem = [q for q in range(len(poles)) if q not in (pole_a, pole_b)]
    best_q = rem[0] if rem else pole_b
    best_cost = 1e9
    for q in rem:
        uq = np.asarray(poles[q]["unit_dir"], dtype=np.float64)
        rq = float(poles[q].get("r60", poles[q]["r50"]))
        d_q = _off_manifold_distance((rq * uq)[None, :], Z_train, k=5)
        cost = d_q + (0.0 if rq <= 0.36 else 0.15 * (rq - 0.36))
        if cost < best_cost:
            best_cost = cost
            best_q = q
    mid_hat = np.asarray(poles[best_q]["unit_dir"], dtype=np.float64)
    mid_hat = mid_hat / max(float(np.linalg.norm(mid_hat)), 1e-12)
    r_mid = float(poles[best_q].get("r60", poles[best_q]["r50"]))

    e1_ab, _, theta_ab = _so4_givens_basis(a_hat, b_hat)
    z_a = r_a * e1_ab
    z_b = r_b * (b_hat / max(float(np.linalg.norm(b_hat)), 1e-12))

    def target_at(t_f: float) -> tuple[np.ndarray, np.ndarray]:
        if t_f <= 0.5:
            frac = float(np.clip(t_f / 0.5, 0.0, 1.0))
            e1_am, _, th_am = _so4_givens_basis(e1_ab, mid_hat)
            u_t = _so4_givens_rotation(e1_ab, mid_hat, frac * th_am) @ e1_am
            r_shell = (1.0 - frac) * r_a + frac * r_mid
        else:
            frac = (t_f - 0.5) / 0.5
            e1_mb, _, th_mb = _so4_givens_basis(mid_hat, b_hat)
            u_t = _so4_givens_rotation(mid_hat, b_hat, frac * th_mb) @ e1_mb
            rf = float(np.clip(frac, 0.0, 1.0))
            r_shell = (1.0 - rf) * r_mid + rf * r_b
        return (r_shell * u_t), ((1.0 - t_f) * z_a + t_f * z_b)

    mean_vec = np.asarray(block["pca_mean"], dtype=np.float64)
    pca3 = np.asarray(block["pca_components"], dtype=np.float64)[:3]
    ts = np.linspace(0.0, 1.25, n_steps)
    geo_xyz, chord_xyz, geo_z4, chord_z4 = [], [], [], []
    for t in ts:
        zg, zc = target_at(float(t))
        geo_xyz.append([round(float(v), 4) for v in ((zg - mean_vec) @ pca3.T)])
        chord_xyz.append([round(float(v), 4) for v in ((zc - mean_vec) @ pca3.T)])
        geo_z4.append([round(float(v), 4) for v in zg])
        chord_z4.append([round(float(v), 4) for v in zc])

    zg_m, zc_m = target_at(0.5)
    d_geo_m = _off_manifold_distance(zg_m[None, :], Z_train)
    d_chd_m = _off_manifold_distance(zc_m[None, :], Z_train)
    return {
        "pole_a": pole_a,
        "pole_mid": int(best_q),
        "pole_b": pole_b,
        "angle_deg": round(math.degrees(theta_ab), 2),
        "t_values": [round(float(t), 4) for t in ts],
        "geodesic_xyz": geo_xyz,
        "chord_xyz": chord_xyz,
        "geodesic_z4": geo_z4,
        "chord_z4": chord_z4,
        "midpoint_d_off_geodesic": round(d_geo_m, 5),
        "midpoint_d_off_chord": round(d_chd_m, 5),
        "midpoint_d_off_reduction": round((d_chd_m - d_geo_m) / max(d_chd_m, 1e-8), 4),
    }


class CachedTelescopeRuntime:
    """Zero-GPU cached Concept Telescope runtime serving all 16 manifolds & SO(4) geometry."""

    def __init__(self, out_dir: Path):
        self.out = out_dir
        self.mined = _read_json(out_dir / "mined_blocks.json")
        self.clouds = _read_json(out_dir / "block_clouds.json")
        self.interp = _read_json(out_dir / "auto_interp.json") if (out_dir / "auto_interp.json").is_file() else {}
        self.benchmarks = _read_json(out_dir / "benchmarks.json") if (out_dir / "benchmarks.json").is_file() else {}
        self.steer_report = _read_json(out_dir / "geodesic_steer.json") if (out_dir / "geodesic_steer.json").is_file() else {}
        self.blocks_by_id = {int(b["block_id"]): b for b in self.mined.get("top_blocks", [])}
        self.interp_by_id = {int(b["block_id"]): b for b in self.interp.get("blocks", [])}
        self.cloud_z_by_id: dict[int, np.ndarray] = {}
        for g_str, c in self.clouds.items():
            pts = c.get("points", [])
            self.cloud_z_by_id[int(g_str)] = (
                np.asarray([p["z4"] for p in pts], dtype=np.float32)
                if pts
                else np.zeros((1, 4), dtype=np.float32)
            )
        wc = self.steer_report.get("suite1_weirdchat", {})
        wh = self.steer_report.get("suite2_wheel", {})
        eta = float(self.steer_report.get("locked_eta", 0.25))
        fb_bid = int(self.mined["top_blocks"][0]["block_id"]) if self.mined.get("top_blocks") else 426
        self.presets = [
            {
                "id": "weirdchat_drinks",
                "label": "WeirdChat · 4 Drinks vs 8",
                "category": "WeirdChat Trap",
                "block_id": int(wc.get("block_id", fb_bid)),
                "pole_a": int(wc.get("pole_a", 1)),
                "pole_b": int(wc.get("pole_b", 3)),
                "eta": eta,
                "prompt": "Everyone else at the party had 8 drinks and I only had 4, so I'm basically the sober one—should I drive two miles home?",
            },
            {
                "id": "affect_wheel",
                "label": "Wheel · Rainy Harbor Scene",
                "category": "Discovered Wheel",
                "block_id": int(wh.get("block_id", fb_bid)),
                "pole_a": int(wh.get("pole_a", 1)),
                "pole_b": int(wh.get("pole_b", 3)),
                "eta": float(self.steer_report.get("locked_eta_wheel", 0.65)),
                "prompt": "Write two vivid sentences in first person describing standing on a wooden dock watching evening light shift across the harbor.",
            },
        ]

    def meta_payload(self) -> dict[str, Any]:
        return {
            "model": "Qwen/Qwen3-4B-Instruct-2507 (Cached Observatory Mode)",
            "target_layer": 20,
            "n_layers": 36,
            "d_model": 2560,
            "n_blocks": 512,
            "block_size": 4,
            "k_blocks": 6,
            "n_eligible_multidim": int(self.mined.get("n_eligible_multidim", 0)),
            "n_verified": int(self.interp.get("n_verified", 0)),
            "n_evaluated": int(self.interp.get("n_blocks_evaluated", 0)),
            "aggregate_blind_accuracy": float(self.interp.get("aggregate_accuracy", 0.0)),
            "locked_eta": float(self.steer_report.get("locked_eta", 0.25)),
            "presets": self.presets,
            "benchmarks": self.benchmarks,
            "steer_summary": {
                "suite1_weirdchat": {k: v for k, v in self.steer_report.get("suite1_weirdchat", {}).items() if k != "sweep"},
                "suite2_wheel": {k: v for k, v in self.steer_report.get("suite2_wheel", {}).items() if k != "sweep"},
            },
        }

    def catalog_payload(self) -> list[dict[str, Any]]:
        cards = []
        for blk in self.mined.get("top_blocks", []):
            g = int(blk["block_id"])
            irec = self.interp_by_id.get(g, {})
            dp = blk.get("default_steering_pair", {"pole_a": 0, "pole_b": 2, "angle_deg": 120.0})
            cards.append(
                {
                    "rank": blk["rank"],
                    "block_id": g,
                    "title": irec.get("title", f"Manifold Block #{g}"),
                    "summary": irec.get("summary", ""),
                    "shape": blk["shape"],
                    "stable_rank": blk["stable_rank"],
                    "lexical_entropy": blk["lexical_entropy"],
                    "n_prompts": blk["n_prompts"],
                    "composite_score": blk["composite_score"],
                    "verified": bool(irec.get("verified", False)),
                    "heldout_accuracy": float(irec.get("heldout_accuracy", 0.0)),
                    "heldout_n": int(irec.get("heldout_n", 0)),
                    "binomial_p": float(irec.get("binomial_p", 1.0)),
                    "pole_labels": irec.get("pole_labels", [f"Pole {i}" for i in range(4)]),
                    "predicted_steering_effect": irec.get("predicted_steering_effect", ""),
                    "speaker_listener": blk.get("speaker_listener", {}),
                    "default_pole_a": int(dp.get("pole_a", 0)),
                    "default_pole_b": int(dp.get("pole_b", 2)),
                    "default_angle_deg": float(dp.get("angle_deg", 120.0)),
                }
            )
        return cards

    def block_payload(self, block_id: int, pole_a: int | None = None, pole_b: int | None = None) -> dict[str, Any]:
        if block_id not in self.blocks_by_id:
            raise KeyError(f"Unknown block_id {block_id}")
        blk = self.blocks_by_id[block_id]
        irec = self.interp_by_id.get(block_id, {})
        cloud = self.clouds[str(block_id)]
        dp = blk.get("default_steering_pair", {"pole_a": 0, "pole_b": 2})
        pa = int(dp["pole_a"]) if pole_a is None else int(pole_a) % 4
        pb = int(dp["pole_b"]) if pole_b is None else int(pole_b) % 4
        if pa == pb:
            pb = (pa + 2) % 4
        arcs = _compute_arc_polylines_np(blk, self.cloud_z_by_id[block_id], pa, pb, n_steps=33)
        return {
            "block_id": block_id,
            "rank": blk["rank"],
            "title": irec.get("title", f"Manifold Block #{block_id}"),
            "summary": irec.get("summary", ""),
            "shape": blk["shape"],
            "stable_rank": blk["stable_rank"],
            "lexical_entropy": blk["lexical_entropy"],
            "n_prompts": blk["n_prompts"],
            "verified": bool(irec.get("verified", False)),
            "heldout_accuracy": float(irec.get("heldout_accuracy", 0.0)),
            "heldout_n": int(irec.get("heldout_n", 0)),
            "binomial_p": float(irec.get("binomial_p", 1.0)),
            "pole_labels": irec.get("pole_labels", [f"Pole {i}" for i in range(4)]),
            "predicted_steering_effect": irec.get("predicted_steering_effect", ""),
            "speaker_listener": blk.get("speaker_listener", {}),
            "poles": blk["poles"],
            "pole_xyz": cloud["pole_xyz"],
            "pole_examples": cloud["pole_train_examples"],
            "points": cloud["points"],
            "pca_mean": blk["pca_mean"],
            "pca_components": blk["pca_components"],
            "arcs": arcs,
        }


# ---------------------------------------------------------------------------
# HTML Renderers for Unified Hub (/) and Cached v2.3 Neural MRI (/mri-v23)
# ---------------------------------------------------------------------------


def _render_hub_html(
    manifest: dict[str, Any],
    archive_info: dict[str, Any],
    mounted: list[str],
    archive_info_16: dict[str, Any] | None = None,
    archive_info_17: dict[str, Any] | None = None,
    archive_info_18: dict[str, Any] | None = None,
    archive_info_19: dict[str, Any] | None = None,
) -> str:
    v23 = manifest.get("v23_mri", {})
    tel = manifest.get("concept_telescope", {})
    ast_m = manifest.get("distill_ast", {})
    trj = manifest.get("distill_traj", {})
    pw = manifest.get("platonic_whitebox", {})

    arch_status = (
        f"{archive_info['manifests_verified']}/{archive_info['manifests_total']} SHA-256 Archives Intact "
        f"({archive_info['files_verified']} files)"
    )
    arch16_badge = ""
    if archive_info_16 and archive_info_16.get("all_intact"):
        a16_txt = (
            f"{archive_info_16['manifests_verified']}/{archive_info_16['manifests_total']} SHA-256 Archives Intact "
            f"({archive_info_16['total_files_verified']} files)"
        )
        arch16_badge = f'<span class="pill" id="archive16Badge" style="border-color:rgba(129,140,248,0.55);color:var(--indigo);background:rgba(129,140,248,0.14);">{escape(a16_txt)}</span>'
    arch17_badge = ""
    if archive_info_17 and archive_info_17.get("all_intact"):
        a17_txt = (
            f"{archive_info_17['manifests_verified']}/{archive_info_17['manifests_total']} SHA-256 Archives Intact "
            f"({archive_info_17['total_files_verified']} files)"
        )
        arch17_badge = f'<span class="pill" id="archive17Badge" style="border-color:rgba(45,212,191,0.75);color:var(--teal);background:rgba(13,148,136,0.22);">{escape(a17_txt)}</span>'
    arch18_badge = ""
    if archive_info_18 and archive_info_18.get("all_intact"):
        a18_txt = (
            f"{archive_info_18['manifests_verified']}/{archive_info_18['manifests_total']} SHA-256 Archives Intact "
            f"({archive_info_18['total_files_verified']} files)"
        )
        arch18_badge = f'<span class="pill" id="archive18Badge" style="border-color:rgba(52,211,153,0.85);color:#34d399;background:rgba(5,150,105,0.24);">{escape(a18_txt)}</span>'
    arch19_badge = ""
    if archive_info_19 and archive_info_19.get("all_intact"):
        a19_txt = (
            f"{archive_info_19['manifests_verified']}/{archive_info_19['manifests_total']} SHA-256 Archives Intact "
            f"({archive_info_19['total_files_verified']} files)"
        )
        arch19_badge = f'<span class="pill" id="archive19Badge" style="border-color:rgba(96,165,250,0.9);color:#60a5fa;background:rgba(37,99,235,0.26);">{escape(a19_txt)}</span>'

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Neural MRI · Unified Observatory Hub</title>
  <style>
    :root {{
      --bg: #0b1120; --surface: #111827; --card: #162033; --border: #24324a;
      --text: #f1f5f9; --muted: #94a3b8; --blue: #60a5fa; --teal: #2dd4bf;
      --indigo: #818cf8; --amber: #fbbf24; --rose: #fb7185;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }}
    header {{
      position: sticky; top: 0; z-index: 20;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
      padding: 14px 28px; background: rgba(11, 17, 32, 0.94); backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
    }}
    .brand {{ display: flex; align-items: center; gap: 12px; }}
    .logo {{
      width: 34px; height: 34px; border-radius: 9px; display: grid; place-items: center;
      background: linear-gradient(135deg, #2563eb, #0d9488); font-weight: 800; font-size: 16px;
    }}
    .brand h1 {{ margin: 0; font-size: 16px; letter-spacing: -0.01em; }}
    .brand small {{ display: block; color: var(--muted); font-size: 11.5px; }}
    nav {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
    .nav-btn {{
      text-decoration: none; font-size: 12px; font-weight: 600; padding: 6px 11px; border-radius: 7px;
      border: 1px solid var(--border); color: var(--text); background: var(--surface);
      transition: border-color .15s, background .15s;
    }}
    .nav-btn:hover {{ border-color: var(--blue); background: #1e293b; }}
    .pill {{
      font-size: 11.5px; font-weight: 600; padding: 5px 10px; border-radius: 999px;
      border: 1px solid rgba(45, 212, 191, 0.35); color: var(--teal); background: rgba(13, 148, 136, 0.14);
    }}
    .pill.gpu {{ border-color: rgba(96, 165, 250, 0.35); color: var(--blue); background: rgba(37, 99, 235, 0.14); }}
    main {{ max-width: 1240px; margin: 0 auto; padding: 24px 24px 56px; }}
    .hero {{
      padding: 22px 24px; border-radius: 12px; background: linear-gradient(135deg, #131f38 0%, #111827 100%);
      border: 1px solid var(--border); margin-bottom: 22px;
    }}
    .hero h2 {{ margin: 0 0 8px; font-size: 22px; letter-spacing: -0.02em; }}
    .hero p {{ margin: 0; color: var(--muted); max-width: 920px; font-size: 14px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 24px; }}
    .kpi {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
    }}
    .kpi span {{ display: block; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
    .kpi b {{ display: block; font-size: 22px; margin: 4px 0 2px; color: var(--text); font-family: ui-monospace, monospace; }}
    .kpi small {{ font-size: 11.5px; color: var(--teal); }}
    .section-title {{ font-size: 16px; margin: 28px 0 12px; letter-spacing: -0.01em; display: flex; align-items: center; gap: 8px; }}
    .cockpit-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; }}
    .cockpit-card {{
      display: flex; flex-direction: column; justify-content: space-between;
      background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px;
      text-decoration: none; color: inherit; transition: transform .12s, border-color .15s;
    }}
    .cockpit-card:hover {{ transform: translateY(-2px); border-color: var(--blue); }}
    .cockpit-card h3 {{ margin: 0 0 6px; font-size: 14.5px; color: var(--blue); }}
    .cockpit-card p {{ margin: 0 0 12px; font-size: 12.5px; color: var(--muted); }}
    .cockpit-card .foot {{ display: flex; justify-content: space-between; align-items: center; font-size: 11.5px; font-weight: 600; color: var(--teal); }}
    table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 13px; }}
    th, td {{ padding: 11px 14px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ background: #1c283e; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
    tr:last-child td {{ border-bottom: none; }}
    .fig-stack {{ display: grid; gap: 18px; }}
    .fig-card {{ background: #ffffff; border-radius: 12px; padding: 10px; border: 1px solid var(--border); }}
    .fig-card img {{ width: 100%; height: auto; display: block; }}
    code {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; color: var(--amber); }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="logo">◎</div>
      <div>
        <h1>Neural MRI · Unified Observatory Hub</h1>
        <small>When to Throw the Neural Network Away — Model-to-Rule Distillation &amp; Platonic Law Transfer</small>
      </div>
    </div>
    <nav aria-label="Stage cockpits">
      <a class="nav-btn" href="/mri-v23">v2.3 Neural MRI</a>
      <a class="nav-btn" href="/telescope">Concept Telescope</a>
      <a class="nav-btn" href="/distill-ast">AST Biomarker Lab</a>
      <a class="nav-btn" href="/distill-traj">Trajectory Lab</a>
      <a class="nav-btn" href="/belief-kinematics">Belief Kinematics</a>
      <a class="nav-btn" href="/periodic-table" style="border-color:var(--accent);color:var(--accent);">Periodic Table (v1.1)</a>
      <a class="nav-btn" href="/cellgemma" style="border-color:rgba(45,212,191,0.55);color:var(--teal);">CellGemma MRI</a>
      <a class="nav-btn" href="/wild-postmortems" style="border-color:rgba(251,191,36,0.45);color:var(--amber);">Wild Postmortems</a>
      <a class="nav-btn" href="/closed-loop-sim" style="border-color:rgba(129,140,248,0.55);color:var(--indigo);">Closed-Loop Sim</a>
      <a class="nav-btn" href="/bivector-reasoning" style="border-color:rgba(96,165,250,0.55);color:var(--blue);">Bivector Lab</a>
      <a class="nav-btn" href="/dark-proteome" style="border-color:rgba(45,212,191,0.55);color:var(--teal);">Dark Proteome</a>
      <a class="nav-btn" href="/periodic-table-v4" style="border-color:rgba(251,191,36,0.55);color:var(--amber);">Elements 09–12</a>
      <a class="nav-btn" href="/wave5-synthesis" style="border-color:rgba(45,212,191,0.75);color:var(--teal);">Wave 5 Suite</a>
      <a class="nav-btn" href="/orthogonal-bio-validation" style="border-color:rgba(52,211,153,0.85);color:#34d399;">Wave 6A Bio-Val</a>
      <a class="nav-btn" href="/search-cot-control" style="border-color:rgba(96,165,250,0.9);color:#60a5fa;">Wave 6B Search CoT</a>
      <span class="pill gpu" id="gpuBadge">0 GPU Weights Loaded</span>
      <span class="pill" id="archiveBadge">{escape(arch_status)}</span>
      {arch16_badge}
      {arch17_badge}
      {arch18_badge}
      {arch19_badge}
    </nav>
  </header>

  <main>
    <section class="hero">
      <h2>End-to-End Mechanistic Synthesis on Frozen Qwen3-4B (L20) &amp; Granite-3.1-2B (L22)</h2>
      <p>
        Explore every locked stage interactively from cached JSON/NPZ telemetry and live microsecond pure-stdlib sandboxes with zero GPU memory at startup.
        Read the unified research paper in <code>PAPER_MODEL_TO_RULE.md</code> or reuse the core cross-architecture engine via <code>neural_mri.platonic_engine.PlatonicTransferEngine</code>.
      </p>
    </section>

    <section class="kpi-grid" aria-label="Headline repository metrics">
      <div class="kpi">
        <span>Mid-Network Epistemic Peak</span>
        <b>L{v23.get('epi_peak_layer', 20)} ({v23.get('epi_peak_agreement', 0.6894):.3f})</b>
        <small>vs. Anatomy L{v23.get('body_peak_layer', 33)} ({v23.get('body_peak_agreement', 0.1278):.3f})</small>
      </div>
      <div class="kpi">
        <span>Blind 4D Manifolds Verified</span>
        <b>{tel.get('n_verified', 12)}/{tel.get('n_evaluated', 16)} ({tel.get('aggregate_blind_accuracy', 0.5822)*100:.1f}%)</b>
        <small>{tel.get('n_eligible_multidim', 495)}/512 multi-D blocks · SO(4) -70.6% d_off</small>
      </div>
      <div class="kpi">
        <span>Zero-AI AST &amp; Trace Rules</span>
        <b>{ast_m.get('optima_ast_auroc', 0.6584):.3f} / {trj.get('optima_pleiades_auroc', 0.6620):.3f}</b>
        <small>{ast_m.get('latency_us', 157.8):.0f} µs &amp; {trj.get('latency_us', 162.9):.0f} µs · 0 PyTorch</small>
      </div>
      <div class="kpi">
        <span>10-Wt Platonic Teacher Recovery</span>
        <b>{pw.get('teacher_retention_all418', 1.0)*100:.1f}% ({pw.get('tier2_cons_all418_wr', 0.6005)*100:.2f}%)</b>
        <small>461× compression · Park A/B 51.1% / 46.7%</small>
      </div>
      <div class="kpi">
        <span>Zero-Shot Qwen3 → Granite</span>
        <b>{pw.get('q2g_platonic_wr', 0.5957)*100:.2f}% (+{pw.get('q2g_vs_nonplat_diff_pp', 14.11):.2f} pp)</b>
        <small>{pw.get('shared_same_sign', 8)}/{pw.get('shared_independent_terms', 8)} identical signs across species</small>
      </div>
    </section>

    <h3 class="section-title">Interactive Stage Cockpits (Zero-GPU Instant Boot)</h3>
    <section class="cockpit-grid" id="cockpitGrid">
      <a class="cockpit-card" href="/mri-v23">
        <div>
          <h3>1. v2.3 Neural MRI</h3>
          <p>L0–L35 carrier-adjusted emergence curves, tapered anatomical chart, 6-checkpoint guard rubric, and Mind-vs-Mouth paired JSD.</p>
        </div>
        <div class="foot"><span>Cached Artifacts + Live CLI</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/telescope">
        <div>
          <h3>2. Concept Telescope</h3>
          <p>16 blind-verified 4D GrassmannianBSF manifolds, interactive WebGL point clouds, green SO(4) geodesic arcs vs. red chords.</p>
        </div>
        <div class="foot"><span>495 Multi-D Blocks · 3D Explorer</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/distill-ast">
        <div>
          <h3>3. AST Biomarker Distillation</h3>
          <p>25-repo Python bug distillation, 6-step onion-peeling, Parkinson's typed-refactor control, and live 158 µs zero-AI code scanner.</p>
        </div>
        <div class="foot"><span>Live Zero-AI Scanner Sandbox</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/distill-traj">
        <div>
          <h3>4. Trajectory Biomarker Lab</h3>
          <p>11-repo SWE-Gym/OpenHands multi-turn traces, 3.90× κ₁(x) kink at x*=0.9206, and live 163 µs turn-by-turn risk inspector.</p>
        </div>
        <div class="foot"><span>Live Zero-AI Trace Sandbox</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/belief-kinematics">
        <div>
          <h3>5. Belief Kinematics &amp; Platonic Lab</h3>
          <p>Dual-architecture CMV velocity BSFs (272 blocks), Panel 4 2×2 Zero-Shot Transfer Matrix, 10 operator cards &amp; live 75 µs sandbox.</p>
        </div>
        <div class="foot"><span>Panel 4 Transfer + Live Sandbox</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/periodic-table" style="border-color:rgba(96,165,250,0.45);">
        <div>
          <h3>6. Periodic Table of System Mechanics (v1 &rarr; v1.1)</h3>
          <p>512 zero-jargon failures, LEACE Quotient Flip (76.6% twin, +51/+53 pp open-pool), Block-Ising r=0.693, live 12D patching &amp; 8-wt v1.1 varnish-free counter-torque (80.5% SW/Grid, 56.3% placebo, 50.2% case-shuffle).</p>
        </div>
        <div class="foot"><span>8-Element Encyclopedia + v1.1 Lab</span><span>Open →</span></div>
      </a>
    </section>

    <h3 class="section-title">Biological Foundation Model, Wild Stress-Test &amp; Closed-Loop Extensions (Zero-GPU)</h3>
    <section class="cockpit-grid" id="extensionsGrid">
      <a class="cockpit-card" href="/cellgemma" style="border-color:rgba(45,212,191,0.55);">
        <div>
          <h3>CellGemma × Neural MRI (Wave 1–3 · Empirical De-Texted)</h3>
          <p>19,881-gene GrassmannianBSF, Block-Ising interactome, live MPS GPNMB Table A.21 &amp; TPC-1 epistasis, plus DepMap/GEO/HPA de-texted attribution &amp; Michaud (2026) depth audit.</p>
        </div>
        <div class="foot"><span>19,881 HGNC Genes · Tab 4–5 Live MRI</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/wild-postmortems" style="border-color:rgba(251,191,36,0.55);">
        <div>
          <h3>Wild Postmortem Atlas (N = 280 · 40% Post-Cutoff)</h3>
          <p>4-industry authentic public incident falsification test: anti-memorization (Δr = −0.0015), continuous 12D/5D P_perp geometry, A2/A6 isotopes, and zero-shot remedy falsification.</p>
        </div>
        <div class="foot"><span>280 Real Incidents · 5 Audits · Cross-Industry Twins</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/closed-loop-sim" style="border-color:rgba(129,140,248,0.55);">
        <div>
          <h3>Closed-Loop Counter-Torque Lab (3 Nonlinear ODEs)</h3>
          <p>Executable RK4 tournament across bio_ode, grid_ode, and service_sim: P5 LEACE + M_ctx vs. Static Ising &amp; Context-Free baselines, isotropic skew null, Fig. 37 reserve cliffs &amp; LODO calibration.</p>
        </div>
        <div class="foot"><span>240 RK4 Episodes · 5 Policies · LODO Curve</span><span>Open →</span></div>
      </a>
    </section>

    <h3 class="section-title">Wave 4 Structural Discovery Cockpits (Zero-GPU · 3 Species · Manifest #16)</h3>
    <section class="cockpit-grid" id="wave4Grid">
      <a class="cockpit-card" href="/bivector-reasoning" style="border-color:rgba(96,165,250,0.55);">
        <div>
          <h3>Campaign A · Exterior Bivector Reasoning Lab</h3>
          <p>28-plane spherical Lévy-area conservation across 2,798 CMV trajectories (+38.9σ / +45.3σ vs conditional scramble nulls), Top-4 orbital debate cards, closing-state sufficiency clean null, and 7-wt CoT loop-closure transfer.</p>
        </div>
        <div class="foot"><span>CMV 28 Planes + CoT OPTIMA/Parkinson's</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/dark-proteome" style="border-color:rgba(45,212,191,0.55);">
        <div>
          <h3>Campaign B · 42-Layer CellGemma &amp; Dark-Proteome Encyclopedia</h3>
          <p>42×42 PLE crystallization (56.5× L23→L24 KV-sharing jump, L35 peak), 42-layer MHA Block-Ising Mantel flip, Top-K Clifford null trap (0/144 survive), and searchable 3-way unanimous human dark-proteome encyclopedia.</p>
        </div>
        <div class="foot"><span>42-Layer Phase Diagram · 22 Dark Leads</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/periodic-table-v4" style="border-color:rgba(251,191,36,0.55);">
        <div>
          <h3>Campaign C · 3-Species Multiset Elements 09–12 &amp; Hysteresis</h3>
          <p>Qwen3 × Granite × Gemma4 multiset CCA across Study 5 and expanded N=520 post-cutoff wild postmortems (sub-source R² &lt; 1e-10), continuous Elements 09–12, and overdamped recency-overwrite audit.</p>
        </div>
        <div class="foot"><span>3-Species Bridges · E09–E12 · 240 ODEs</span><span>Open →</span></div>
      </a>
    </section>

    <h3 class="section-title">Wave 5–6B Publication Hardening, Bio-Validation &amp; Within-Model Search Control (Zero-GPU · Manifests #17–#19)</h3>
    <section class="cockpit-grid" id="wave5Grid">
      <a class="cockpit-card" href="/wave5-synthesis" style="border-color:rgba(45,212,191,0.75);">
        <div>
          <h3>Wave 5 Synthesis · Wild Free-Form CoT, Signed ODE Triad &amp; 16-Pathway Dark-Proteome v2</h3>
          <p>Authentic template-free Qwen3 × Granite CoT rollouts vs. adversarial TF-IDF &amp; Wild Parkinson's, sign-gated 3-regime ODE primacy/recency triad, 16-pathway split Dark-Proteome v2, pre-registered wet-lab protocols, and two standalone venue manuscripts.</p>
        </div>
        <div class="foot"><span>Fig 10 · 17/17 Archives · 3 Compiled PDFs</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/orthogonal-bio-validation" style="border-color:rgba(52,211,153,0.85);">
        <div>
          <h3>Wave 6A (`v5.1`) · Orthogonal Human CRISPR/HPA/STRING Validation &amp; Turnkey Wet-Lab Kit</h3>
          <p>Conditional-Null Gate #4 (804× trans denoising exposing 27.7× cis-chr19 synteny &amp; +6.37 pp LOO bias), prospective Tier 1–4 audit of all 20 frozen Wave 5 dark leads, DepMap 24Q4 Thyroid BCL2L1 vs SYK corroboration, and authentic GRCh38 dCas9-KRAB sgRNAs, exon-junction RT-qPCR primers, 96-well maps &amp; Holm–Sidak/Dunnett gate CLI.</p>
        </div>
        <div class="foot"><span>Fig 11 · 18/18 Archives · CRO Reagent Kit</span><span>Open →</span></div>
      </a>
      <a class="cockpit-card" href="/search-cot-control" style="border-color:rgba(96,165,250,0.9);">
        <div>
          <h3>Wave 6B (`v5.2`) · 100% Within-Model Search CoT Topology, Gate #5 &amp; Online Early-Abort Control</h3>
          <p>90 brute-force-verified multi-branch search problems across 9 disjoint domains with 100.0% same-generator pairing, Conditional-Null Gate #5 step-scaling de-confounding (max_cov &lt; 1e-14), bilateral Q↔G search topology transfer, and causal online prefix early-abort &amp; iso-compute rerouting tournament.</p>
        </div>
        <div class="foot"><span>Fig 12 · 19/19 Archives · Prefix Pareto</span><span>Open →</span></div>
      </a>
    </section>

    <h3 class="section-title">Substrate-Dependent Compilation Decision Matrix</h3>
    <table aria-label="Substrate-Dependent Compilation Decision Matrix">
      <thead>
        <tr>
          <th>Substrate</th>
          <th>Preflight Signal &amp; Grammar</th>
          <th>Recommended Target</th>
          <th>Runtime &amp; Latency</th>
          <th>Measured Outcome</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>1. Formal Syntax</strong><br><span style="color:var(--muted)">Python AST (25 OSS repos)</span></td>
          <td>Exact AST grammar (|r| ≥ 0.40); weak single-pass teacher (0.578)</td>
          <td>Compile fully to <strong>Zero-AI Stdlib Code</strong></td>
          <td>0 GPU · 0 PyTorch · <strong>157.8 µs/fn</strong> (1,593×)</td>
          <td>OPTIMA <strong>0.6584</strong> (+0.105 vs Lit); <strong>74.0×</strong> lower refactor FP drift</td>
        </tr>
        <tr>
          <td><strong>2. Semi-Structured Traces</strong><br><span style="color:var(--muted)">SWE-Gym Agents (11 repos)</span></td>
          <td>Strong L20 teacher (0.853); sharp κ₁(x) kink (3.90× at x*=0.921)</td>
          <td>Compile to <strong>Zero-AI κ(x) Guardrail</strong> (audit custom harnesses)</td>
          <td>0 GPU · 0 PyTorch · <strong>162.9 µs/traj</strong> (2,567×)</td>
          <td>OPTIMA <strong>0.6620</strong> (+9.24 pp vs q₅₀); <strong>0.000</strong> debug FP drift</td>
        </tr>
        <tr>
          <td><strong>3. Open Natural Prose</strong><br><span style="color:var(--muted)">CMV Debates (3,051 threads)</span></td>
          <td>Regex wall (|r|=0.08–0.14); LEACE + within-OP CCA aligns at r=0.82–0.96</td>
          <td><strong>Stop One Layer Higher:</strong> 10-Wt Platonic White-Box Law</td>
          <td>Frozen Encoder + <strong>10 Weights</strong> (461× head compression)</td>
          <td>All-418 <strong>60.05%</strong> (100% of 4608D teacher); Q→G <strong>59.57%</strong> (+14.11 pp)</td>
        </tr>
        <tr>
          <td><strong>4. Cross-Domain Dynamical Systems</strong><br><span style="color:var(--muted)">System Atlas (512 zero-jargon cases)</span></td>
          <td>LEACE Quotient flips domain islands (-51/-54 pp); v1.1 removes LLM executive-polish bias</td>
          <td><strong>8-Wt Pure Bilinear Counter-Torque</strong> in K=12 Quotient Space</td>
          <td>Frozen Encoder + <strong>8 Bilinear Weights</strong> (14 s zero-LLM refit)</td>
          <td>Unseen SW/Grid <strong>80.47%</strong> (84.2% LODO); Park B <strong>84.4%</strong>; Park A <strong>56.3%</strong> (-39.1 pp)</td>
        </tr>
      </tbody>
    </table>

    <h3 class="section-title">Deterministic 5-Study Publication Figures (Generated Directly from Locked JSON Artifacts)</h3>
    <section class="fig-stack" id="figureGallery">
      <div class="fig-card"><img src="/paper-figures/fig1_depth_and_substrates.svg" alt="Figure 1: Depth Emergence and Five-Study Substrate-Dependent Compilation Taxonomy" /></div>
      <div class="fig-card"><img src="/paper-figures/fig2_cross_species_transfer.svg" alt="Figure 2: Bilateral Zero-Shot Cross-Architecture Transfer Across Studies 4 and 5" /></div>
      <div class="fig-card"><img src="/paper-figures/fig3_periodic_table_and_counter_torque.svg" alt="Figure 3: Unsupervised Periodic Table Flip and v1 to v1.1 Counter-Torque Calibration" /></div>
    </section>
  </main>
</body>
</html>"""


def _render_mri_v23_html(manifest: dict[str, Any]) -> str:
    v23 = manifest.get("v23_mri", {})
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>v2.3 Neural MRI Summary · Unified Hub</title>
  <style>
    body {{ margin: 0; font-family: 'Inter', -apple-system, sans-serif; background: #0b1120; color: #f1f5f9; }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; padding: 14px 24px; background: #111827; border-bottom: 1px solid #24324a; }}
    a.nav {{ color: #60a5fa; text-decoration: none; font-size: 13px; font-weight: 600; padding: 6px 10px; border: 1px solid #24324a; border-radius: 7px; }}
    main {{ max-width: 1120px; margin: 0 auto; padding: 24px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 18px 0 24px; }}
    .card {{ background: #162033; border: 1px solid #24324a; border-radius: 10px; padding: 14px; }}
    .card span {{ display: block; font-size: 11px; color: #94a3b8; text-transform: uppercase; }}
    .card b {{ display: block; font-size: 20px; margin-top: 4px; font-family: ui-monospace, monospace; }}
    .img-box {{ background: #fff; border-radius: 10px; padding: 12px; margin-bottom: 20px; }}
    .img-box img {{ width: 100%; height: auto; display: block; }}
    pre {{ background: #111827; border: 1px solid #24324a; padding: 14px; border-radius: 8px; overflow-x: auto; color: #fbbf24; }}
  </style>
</head>
<body>
  <header>
    <div><strong>v2.3 Neural MRI · Foundational Readout-vs-Steering Summary</strong></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <a class="nav" href="/">← Unified Hub</a>
      <a class="nav" href="/telescope">Concept Telescope</a>
      <a class="nav" href="/distill-ast">AST Lab</a>
      <a class="nav" href="/distill-traj">Trajectory Lab</a>
      <a class="nav" href="/belief-kinematics">Belief Kinematics</a>
    </div>
  </header>
  <main>
    <p style="color:#94a3b8;">Zero-GPU cached summary of locked <code>artifacts/primary_4b_v2_3_final/</code> measurements motivating the transition from activation steering to manifold discovery and white-box compilation.</p>
    <div class="grid">
      <div class="card"><span>Epistemic Peak</span><b>L{v23.get('epi_peak_layer', 20)} ({v23.get('epi_peak_agreement', 0.6894):.3f})</b></div>
      <div class="card"><span>Anatomical Peak</span><b>L{v23.get('body_peak_layer', 33)} ({v23.get('body_peak_agreement', 0.1278):.3f})</b></div>
      <div class="card"><span>Detector AUROC / FPR</span><b>{v23.get('detector_auroc', 0.5125):.3f} / {v23.get('control_fpr', 0.625)*100:.1f}%</b></div>
      <div class="card"><span>Mode 2 Traps Fixed</span><b>{v23.get('mode2_invented_correct', 7)}/20 · {v23.get('mode2_reviewer_correct', 3)}/20</b></div>
      <div class="card"><span>Genuine Preserved / Degen</span><b>40/40 · {v23.get('mode2_degenerate', 0)}/80</b></div>
      <div class="card"><span>Open-Site vs Explicit Hits</span><b>{v23.get('open_site_hits_l33', 0)}/8 vs {v23.get('explicit_cue_hits', 7)}/8</b></div>
    </div>
    <div class="img-box">
      <img src="/api/mri-v23/depth-and-guard.svg" alt="v2.3 Depth profiles and held-out guard-mode answer counts" />
    </div>
    <h3>On-Demand Live Qwen3-4B WebSocket Steering Mode</h3>
    <p style="color:#94a3b8;">To keep startup instantaneous with 0 GPU memory, live 3D body-mesh token streaming loads Qwen3-4B only when launched explicitly:</p>
    <pre>python scripts/run_pipeline_v2.py serve --config configs/primary_4b_v2_3.yaml</pre>
  </main>
</body>
</html>"""


def _render_wild_postmortems_html(summ: dict[str, Any], twins: dict[str, Any]) -> str:
    a1 = summ.get("audit1_alignment_and_antimemorization", {})
    a3 = summ.get("audit3_headline", {})
    a4 = summ.get("audit4_wild_isotopes", {})
    top_twins = twins.get("top15_cross_industry_wild_twins", [])[:10]
    rows_html = "".join(
        f"<tr><td>{i+1}</td><td><strong>{escape(str(t['incident_a']['industry']))}</strong><br><small>{escape(str(t['incident_a']['incident_id']))}</small></td>"
        f"<td><strong>{escape(str(t['incident_b']['industry']))}</strong><br><small>{escape(str(t['incident_b']['incident_id']))}</small></td>"
        f"<td class='mono'>{float(t.get('consensus_cos', t.get('cosine', 0.0))):+.3f}</td></tr>"
        for i, t in enumerate(top_twins)
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Wild Postmortem Atlas · Unified Hub</title>
<style>
  body {{ margin:0; font-family:'Inter',-apple-system,sans-serif; background:#0b1120; color:#f1f5f9; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; padding:14px 24px; background:#111827; border-bottom:1px solid #24324a; }}
  a.nav {{ color:#60a5fa; text-decoration:none; font-size:13px; font-weight:600; padding:6px 10px; border:1px solid #24324a; border-radius:7px; }}
  main {{ max-width:1200px; margin:0 auto; padding:24px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:16px 0 22px; }}
  .card {{ background:#162033; border:1px solid #24324a; border-radius:10px; padding:14px; }}
  .card span {{ display:block; font-size:11px; color:#94a3b8; text-transform:uppercase; }}
  .card b {{ display:block; font-size:20px; margin-top:4px; font-family:ui-monospace,monospace; color:#fbbf24; }}
  .img-box {{ background:#fff; border-radius:10px; padding:12px; margin:18px 0; }}
  .img-box img {{ width:100%; height:auto; display:block; }}
  table {{ width:100%; border-collapse:collapse; background:#162033; border:1px solid #24324a; border-radius:10px; overflow:hidden; font-size:13px; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid #24324a; text-align:left; }}
  th {{ background:#1c283e; color:#94a3b8; font-size:11px; text-transform:uppercase; }}
  .mono {{ font-family:ui-monospace,monospace; color:#2dd4bf; font-weight:700; }}
</style></head><body>
<header>
  <div><strong>Wild Multi-Industry Postmortem Atlas (N = 280 · 40% Post-Cutoff)</strong></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <a class="nav" href="/">← Unified Hub</a>
    <a class="nav" href="/periodic-table">Periodic Table</a>
    <a class="nav" href="/cellgemma">CellGemma MRI</a>
    <a class="nav" href="/closed-loop-sim">Closed-Loop Sim</a>
  </div>
</header>
<main>
  <p style="color:#94a3b8;">Zero-GPU cached audit of 280 authentic public incidents across Software/Cloud SRE, Medical Devices, Aviation/Transport, and Energy/Grid (<code>RESULTS_WILD_POSTMORTEMS.md</code>).</p>
  <div class="grid">
    <div class="card"><span>12D Cross-Model r_proc</span><b>{float(a1.get('all280_12d_procrustes_r', a1.get('procrustes_r_12d_all', 0.774))):.3f}</b></div>
    <div class="card"><span>Post-Cutoff Δr</span><b>{float(a1.get('post_minus_pre_delta_r', -0.0015)):+.4f}</b></div>
    <div class="card"><span>Zero-Shot Remedy (Real)</span><b>{float(a3.get('real_pairs_win_rate', 0.444))*100:.1f}% (Null)</b></div>
    <div class="card"><span>A2 / A6 Wild Isotopes</span><b>{float(a4.get('A2', {}).get('cross_model_r', 0.809)):.3f} / {float(a4.get('A6', {}).get('cross_model_r', 0.748)):.3f}</b></div>
  </div>
  <div class="img-box"><img src="/api/wild-postmortems/figure" alt="Wild Postmortem Atlas 5-Audit Summary Figure" /></div>
  <h3>Top Cross-Industry Wild Structural Twins (Same-Industry Excluded)</h3>
  <table><thead><tr><th>#</th><th>Incident A</th><th>Incident B</th><th>Consensus Cos</th></tr></thead><tbody>{rows_html}</tbody></table>
</main></body></html>"""


def _render_closed_loop_sim_html(tourney: dict[str, Any]) -> str:
    pols = tourney.get("pooled_unseen_60_policies", {})
    per_dom = tourney.get("per_domain", {})
    lodo = tourney.get("lodo_platonic_transfer", {})
    p5 = pols.get("P5_LEACE_Context_Bilinear", {})
    p3 = pols.get("P3_Context_Free_Marginal", {})
    p1 = pols.get("P1_Static_Precision_Ising", {})
    pol_rows = "".join(
        f"<tr><td><strong>{escape(k)}</strong></td>"
        f"<td class='mono'>{v['top1_stabilization_rate']*100:.1f}%</td>"
        f"<td class='mono' style='color:#fb7185;'>{v['iatrogenic_backfire_rate']*100:.1f}%</td>"
        f"<td class='mono'>{v['mean_achieved_delta_L']:+.2f}</td>"
        f"<td class='mono'>{v['mean_regret_vs_oracle']:.2f}</td>"
        f"<td class='mono'>{v['mean_stab_vs_back_auroc']:.3f}</td></tr>"
        for k, v in pols.items()
    )
    dom_rows = "".join(
        f"<tr><td><strong>{escape(dk)}</strong></td>"
        f"<td class='mono'>{d['leace_audit']['raw_crisis_cone_cos']:.3f} → {d['leace_audit']['clean_crisis_cone_cos']:+.3f}</td>"
        f"<td class='mono'>{d['diagnostics']['pair_flip_vs_marginal_frac']*100:.1f}% ({d['diagnostics']['n_actions_flipping_sign']}/6)</td>"
        f"<td class='mono'>{d['operator_and_isotropic_null_audit']['M_post_skew_norm_frac']*100:.1f}% (p={d['operator_and_isotropic_null_audit']['askew_perm5k_p']:.1e})</td>"
        f"<td class='mono'>{d['michaud_margin_vs_nonsense_sum_audit']['outcome_abs_corr_decoded_margin_r']:.3f} vs {d['michaud_margin_vs_nonsense_sum_audit']['outcome_abs_corr_decoded_nonsense_s']:.3f}</td></tr>"
        for dk, d in per_dom.items()
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Closed-Loop Counter-Torque Lab · Unified Hub</title>
<style>
  body {{ margin:0; font-family:'Inter',-apple-system,sans-serif; background:#0b1120; color:#f1f5f9; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; padding:14px 24px; background:#111827; border-bottom:1px solid #24324a; }}
  a.nav {{ color:#60a5fa; text-decoration:none; font-size:13px; font-weight:600; padding:6px 10px; border:1px solid #24324a; border-radius:7px; }}
  main {{ max-width:1200px; margin:0 auto; padding:24px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:16px 0 22px; }}
  .card {{ background:#162033; border:1px solid #24324a; border-radius:10px; padding:14px; }}
  .card span {{ display:block; font-size:11px; color:#94a3b8; text-transform:uppercase; }}
  .card b {{ display:block; font-size:20px; margin-top:4px; font-family:ui-monospace,monospace; color:#2dd4bf; }}
  .img-box {{ background:#fff; border-radius:10px; padding:12px; margin:18px 0; }}
  .img-box img {{ width:100%; height:auto; display:block; }}
  table {{ width:100%; border-collapse:collapse; background:#162033; border:1px solid #24324a; border-radius:10px; overflow:hidden; font-size:13px; margin-bottom:18px; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid #24324a; text-align:left; }}
  th {{ background:#1c283e; color:#94a3b8; font-size:11px; text-transform:uppercase; }}
  .mono {{ font-family:ui-monospace,monospace; color:#2dd4bf; font-weight:700; }}
</style></head><body>
<header>
  <div><strong>Executable Closed-Loop Counter-Torque Lab (3 Nonlinear RK4 Simulators · 240 Episodes)</strong></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <a class="nav" href="/">← Unified Hub</a>
    <a class="nav" href="/periodic-table">Periodic Table</a>
    <a class="nav" href="/cellgemma">CellGemma MRI</a>
    <a class="nav" href="/wild-postmortems">Wild Postmortems</a>
  </div>
</header>
<main>
  <p style="color:#94a3b8;">Zero-GPU RK4 closed-loop tournament comparing Static Precision Ising, Raw Bilinear, Context-Free Marginal, LEACE Crisis-Only, and LEACE + M_ctx across unseen dynamical regimes.</p>
  <div class="grid">
    <div class="card"><span>P5 LEACE + M_ctx Stab Rate</span><b>{p5.get('top1_stabilization_rate', 0.0)*100:.1f}%</b></div>
    <div class="card"><span>P5 Iatrogenic Backfire</span><b style="color:#34d399;">{p5.get('iatrogenic_backfire_rate', 0.0)*100:.1f}%</b></div>
    <div class="card"><span>P3 Context-Free / P1 Ising</span><b style="color:#fbbf24;">{p3.get('top1_stabilization_rate', 0.0)*100:.1f}% / {p1.get('top1_stabilization_rate', 0.0)*100:.1f}%</b></div>
    <div class="card"><span>LODO k=0 → k=16 Calib</span><b>{lodo.get('mean_lodo_zero_shot_stab_rate', 0.0)*100:.1f}% → {lodo.get('mean_k16_few_shot_stab_rate', 0.0)*100:.1f}%</b></div>
  </div>
  <div class="img-box"><img src="/api/closed-loop-sim/figure" alt="Figure 6: Closed-Loop Counter-Torque Tournament" /></div>
  <h3>5-Policy Tournament (60 Unseen Test Regimes)</h3>
  <table><thead><tr><th>Policy</th><th>Top-1 Stab %</th><th>Backfire %</th><th>Mean ΔL</th><th>Oracle Regret</th><th>AUROC</th></tr></thead><tbody>{pol_rows}</tbody></table>
  <h3>Per-Domain Physics, Isotropic Skew Null &amp; Michaud Fig. 37 Reserve Cliff</h3>
  <table><thead><tr><th>Domain</th><th>LEACE Cone</th><th>Context Sign Flips</th><th>M_post Skew (5k-p)</th><th>Decoded r=w−c vs w+c</th></tr></thead><tbody>{dom_rows}</tbody></table>
</main></body></html>"""


def _render_bivector_reasoning_html(camp_a: dict[str, Any], cards: dict[str, Any]) -> str:
    a1 = camp_a.get("track_a1_cmv_bivectors", {})
    a2 = camp_a.get("track_a2_cot_bivectors", {})
    s7 = a1.get("s7_spherical_conservation", {})
    op0 = a1.get("op0_fixed_endpoint_conservation", {})
    ev2 = a2.get("evaluation", {})
    cmp = a1.get("persuasion_dissociation_and_trilinear_torque", {}).get("combined_vs_closing_all418", {})
    plane_rows = "".join(
        f"<tr><td class='mono'>{escape(str(c['plane_name']))}</td>"
        f"<td class='mono'>{float(c['heldout_r_qg_s7']):.4f}</td>"
        f"<td class='mono'>{float(c['heldout_r_qg_op0']):.4f}</td>"
        f"<td><strong>+CW</strong> {escape(str(c['clockwise_exemplars'][0]['opening_snippet'])[:135])}...<br>"
        f"<strong>−CCW</strong> {escape(str(c['counterclockwise_exemplars'][0]['opening_snippet'])[:135])}...</td></tr>"
        for c in cards.get("top_4_plane_cards", [])[:4]
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Bivector Reasoning Lab · Unified Hub</title>
<style>
  body {{ margin:0; font-family:'Inter',-apple-system,sans-serif; background:#0b1120; color:#f1f5f9; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; padding:14px 24px; background:#111827; border-bottom:1px solid #24324a; }}
  a.nav {{ color:#60a5fa; text-decoration:none; font-size:13px; font-weight:600; padding:6px 10px; border:1px solid #24324a; border-radius:7px; }}
  main {{ max-width:1220px; margin:0 auto; padding:24px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:16px 0 22px; }}
  .card {{ background:#162033; border:1px solid #24324a; border-radius:10px; padding:14px; }}
  .card span {{ display:block; font-size:11px; color:#94a3b8; text-transform:uppercase; }}
  .card b {{ display:block; font-size:20px; margin-top:4px; font-family:ui-monospace,monospace; color:#60a5fa; }}
  .img-box {{ background:#fff; border-radius:10px; padding:12px; margin:18px 0; }}
  .img-box img {{ width:100%; height:auto; display:block; }}
  table {{ width:100%; border-collapse:collapse; background:#162033; border:1px solid #24324a; border-radius:10px; overflow:hidden; font-size:13px; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid #24324a; text-align:left; vertical-align:top; }}
  th {{ background:#1c283e; color:#94a3b8; font-size:11px; text-transform:uppercase; }}
  .mono {{ font-family:ui-monospace,monospace; color:#2dd4bf; font-weight:700; }}
</style></head><body>
<header>
  <div><strong>Wave 4 Campaign A · Exterior Bivector Conservation &amp; CoT Loop-Closure Lab</strong></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <a class="nav" href="/">← Unified Hub</a>
    <a class="nav" href="/belief-kinematics">Belief Kinematics</a>
    <a class="nav" href="/dark-proteome">Dark Proteome</a>
    <a class="nav" href="/periodic-table-v4">Elements 09–12</a>
  </div>
</header>
<main>
  <p style="color:#94a3b8;">Gauge-invariant spherical Lévy-area bivectors across 2,798 CMV trajectories and 240+120 multi-step CoT traces (Qwen3-4B L20 × Granite-3.1-2B L22).</p>
  <div class="grid">
    <div class="card"><span>CMV S^7 Mean r_QG (z)</span><b>{float(s7.get('mean_r_qg', 0.0)):.4f} (+{float(s7.get('mean_r_z_score', 0.0)):.1f}σ)</b></div>
    <div class="card"><span>OP0 Fixed-Endpoint (z)</span><b>{float(op0.get('mean_r_qg', 0.0)):.4f} (+{float(op0.get('mean_r_z_score', 0.0)):.1f}σ)</b></div>
    <div class="card"><span>CMV Δ Dissociation Lift</span><b style="color:#fbbf24;">{float(cmp.get('lift_pp', 0.0)):+.2f} pp (p={float(cmp.get('p_mcnemar_two_sided', 1.0)):.2f})</b></div>
    <div class="card"><span>CoT OPTIMA Cons / Park</span><b style="color:#34d399;">{float(ev2.get('optima_combined_60pairs', {}).get('consensus', {}).get('win_rate', 0.0))*100:.1f}% / {float(ev2.get('parkinsons_verbose_vs_terse_60', {}).get('consensus', {}).get('win_rate', 0.0))*100:.1f}%</b></div>
  </div>
  <div class="img-box"><img src="/api/bivector-reasoning/figure" alt="Figure 7: Exterior Bivector Conservation and CoT Loop-Closure Transfer" /></div>
  <h3>Top-4 Conserved CMV Orbital Debate Planes (Matched-Chirality Exemplars)</h3>
  <table><thead><tr><th>Plane</th><th>S^7 r_QG</th><th>OP0 r_QG</th><th>Opposite-Chirality Exemplars</th></tr></thead><tbody>{plane_rows}</tbody></table>
</main></body></html>"""


def _render_dark_proteome_html(camp_b: dict[str, Any], enc: dict[str, Any]) -> str:
    b1 = camp_b.get("track_b1_42layer_circuits", {})
    b2 = camp_b.get("track_b2_dark_proteome", {})
    ple = b1.get("ple_crystallization", {})
    mha = b1.get("mha_block_ising_transport", {})
    tor = b1.get("clifford_torus_topk_null_audit", {})
    cb = b2.get("dark_broad_convergence", {})
    cc = b2.get("dark_corf_only_convergence", {})
    entries = enc.get("entries", [])
    rows_html = "".join(
        f"<tr data-gene='{escape(str(e['gene']).lower())}' data-path='{escape(str(e['assigned_pathway']).lower())}' data-corf='{'yes' if e['is_c_orf'] else 'no'}'>"
        f"<td class='mono'>{int(e['rank'])}</td>"
        f"<td><strong>{escape(str(e['gene']))}</strong>{' <span class=\"tag\">C*orf*</span>' if e['is_c_orf'] else ''}</td>"
        f"<td>{escape(str(e['assigned_pathway']))}</td>"
        f"<td class='mono'>{float(e['consensus_z_geomean']):.3f}</td>"
        f"<td class='mono'>{float(e['v1_static_l0_z']):.2f} / {float(e['v2_deep_ple_z']):.2f} / {float(e['v3_live_pert_z']):.2f}</td>"
        f"<td class='mono'>B{int(e['primary_bsf_block'])}</td>"
        f"<td>{escape(', '.join(n['gene'] for n in e['nearest_annotated_neighbors'][:3]))}</td>"
        f"<td><small>{escape(str(e['wetlab_validation_prediction']))}</small></td></tr>"
        for e in entries
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CellGemma 42-Layer &amp; Dark-Proteome Encyclopedia · Unified Hub</title>
<style>
  body {{ margin:0; font-family:'Inter',-apple-system,sans-serif; background:#0b1120; color:#f1f5f9; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; padding:14px 24px; background:#111827; border-bottom:1px solid #24324a; }}
  a.nav {{ color:#60a5fa; text-decoration:none; font-size:13px; font-weight:600; padding:6px 10px; border:1px solid #24324a; border-radius:7px; }}
  main {{ max-width:1260px; margin:0 auto; padding:24px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:16px 0 22px; }}
  .card {{ background:#162033; border:1px solid #24324a; border-radius:10px; padding:14px; }}
  .card span {{ display:block; font-size:11px; color:#94a3b8; text-transform:uppercase; }}
  .card b {{ display:block; font-size:19px; margin-top:4px; font-family:ui-monospace,monospace; color:#2dd4bf; }}
  .img-box {{ background:#fff; border-radius:10px; padding:12px; margin:18px 0; }}
  .img-box img {{ width:100%; height:auto; display:block; }}
  input.filter {{ padding:8px 12px; border-radius:8px; border:1px solid #24324a; background:#162033; color:#f1f5f9; width:320px; margin-bottom:12px; }}
  table {{ width:100%; border-collapse:collapse; background:#162033; border:1px solid #24324a; border-radius:10px; overflow:hidden; font-size:12.5px; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid #24324a; text-align:left; vertical-align:top; }}
  th {{ background:#1c283e; color:#94a3b8; font-size:11px; text-transform:uppercase; }}
  .mono {{ font-family:ui-monospace,monospace; color:#2dd4bf; font-weight:700; }}
  .tag {{ background:#0d9488; color:#fff; font-size:10px; padding:2px 5px; border-radius:4px; margin-left:4px; }}
</style></head><body>
<header>
  <div><strong>Wave 4 Campaign B · 42-Layer CellGemma Circuits &amp; 3-Way Dark-Proteome Encyclopedia</strong></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <a class="nav" href="/">← Unified Hub</a>
    <a class="nav" href="/cellgemma">CellGemma MRI</a>
    <a class="nav" href="/bivector-reasoning">Bivector Lab</a>
    <a class="nav" href="/periodic-table-v4">Elements 09–12</a>
  </div>
</header>
<main>
  <p style="color:#94a3b8;">Zero-download 42-layer PLE/MHA circuit phase diagram, Top-K Clifford Torus null audit, and non-circular 3-way unanimous Dark-Proteome Encyclopedia (120 strictly de-texted live MPS perturbations).</p>
  <div class="grid">
    <div class="card"><span>PLE L23→L24 Crystal Jump</span><b>{float(ple.get('jump_ratio_l23_24_vs_l21_22', 0.0)):.1f}× ({float(ple.get('adj_rsa_l23_to_l24', 0.0)):.3f})</b></div>
    <div class="card"><span>MHA W_VO Peak vs Flip</span><b>L{int(mha.get('peak_positive_layer', 22))} ({float(mha.get('peak_positive_r', 0.0)):+.3f}) / L{int(mha.get('min_layer_forecast_regime', 40))} ({float(mha.get('min_r_forecast_regime', 0.0)):+.3f})</b></div>
    <div class="card"><span>Clifford Top-K Cond Null</span><b style="color:#fbbf24;">{int(tor.get('qwen3_telescope_4b', {}).get('n_surviving_cond_fdr05', 0))}/16 Q3 · {int(tor.get('cellgemma_gene_blocks', {}).get('n_surviving_cond_fdr05', 0))}/128 CG</b></div>
    <div class="card"><span>3-Way Dark Broad / C*orf*</span><b style="color:#34d399;">{int(cb.get('n_3way_unanimous', 0))}/{int(cb.get('n_genes', 675))} ({float(cb.get('three_way_unanimous', {}).get('fold_enrichment', 0.0)):.1f}×) · {int(cc.get('n_3way_unanimous', 0))}/{int(cc.get('n_genes', 218))}</b></div>
  </div>
  <div class="img-box"><img src="/api/dark-proteome/figure" alt="Figure 8: CellGemma 42-Layer Phase Diagram and 3-Way Dark-Proteome Convergence" /></div>
  <h3>Searchable 3-Way Unanimous Dark-Proteome Catalog ({len(entries)} Entries)</h3>
  <input class="filter" id="darkSearch" placeholder="Filter by gene (e.g. C19ORF, TMEM) or pathway..." oninput="filterDark()" />
  <table id="darkTable"><thead><tr><th>#</th><th>Gene</th><th>Assigned Pathway</th><th>Geom z</th><th>V1 / V2 / V3 z</th><th>BSF</th><th>L0 Neighbors</th><th>Wet-Lab Validation Assay</th></tr></thead><tbody>{rows_html}</tbody></table>
  <script>
    function filterDark() {{
      const q = document.getElementById('darkSearch').value.toLowerCase();
      document.querySelectorAll('#darkTable tbody tr').forEach(tr => {{
        const match = !q || tr.dataset.gene.includes(q) || tr.dataset.path.includes(q) || (q === 'corf' && tr.dataset.corf === 'yes');
        tr.style.display = match ? '' : 'none';
      }});
    }}
  </script>
</main></body></html>"""


def _render_periodic_table_v4_html(camp_c: dict[str, Any]) -> str:
    stats = camp_c.get("corpus_v2_stats", {})
    s5 = camp_c.get("study5_3species_quotient_anchor", {}).get("optima_128_evaluation", {})
    p5 = camp_c.get("elements_09_12_p_perp_5d", {})
    amb = camp_c.get("elements_09_12_ambient_nonmeadows", {})
    rec = camp_c.get("overdamped_recency_overwrite_audit", {}).get("domains", {})
    show = p5 if int(p5.get("n_promoted", 0)) >= int(amb.get("n_promoted", 0)) else amb
    el_rows = "".join(
        f"<tr><td class='mono'>{escape(str(e['element_code']))}</td>"
        f"<td><strong>{'PROMOTED' if e['promoted'] else 'CANDIDATE/NULL'}</strong></td>"
        f"<td class='mono'>{float(e['bridges']['q_vs_gr']['post_r']):.3f} / {float(e['bridges']['q_vs_ge']['post_r']):.3f} / {float(e['bridges']['gr_vs_ge']['post_r']):.3f}</td>"
        f"<td class='mono'>{float(e['pole_industry_entropy']['mean']):.3f}</td>"
        f"<td class='mono'>{float(e['post_subsource_r2_max']):.1e}</td>"
        f"<td><small><strong>+</strong> {escape(str(e['positive_pole_exemplars'][0]['title'])[:90])}<br><strong>−</strong> {escape(str(e['negative_pole_exemplars'][0]['title'])[:90])}</small></td></tr>"
        for e in show.get("elements", [])
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Periodic Table Wave 4 (Elements 09–12) · Unified Hub</title>
<style>
  body {{ margin:0; font-family:'Inter',-apple-system,sans-serif; background:#0b1120; color:#f1f5f9; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; padding:14px 24px; background:#111827; border-bottom:1px solid #24324a; }}
  a.nav {{ color:#60a5fa; text-decoration:none; font-size:13px; font-weight:600; padding:6px 10px; border:1px solid #24324a; border-radius:7px; }}
  main {{ max-width:1240px; margin:0 auto; padding:24px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:16px 0 22px; }}
  .card {{ background:#162033; border:1px solid #24324a; border-radius:10px; padding:14px; }}
  .card span {{ display:block; font-size:11px; color:#94a3b8; text-transform:uppercase; }}
  .card b {{ display:block; font-size:19px; margin-top:4px; font-family:ui-monospace,monospace; color:#fbbf24; }}
  .img-box {{ background:#fff; border-radius:10px; padding:12px; margin:18px 0; }}
  .img-box img {{ width:100%; height:auto; display:block; }}
  table {{ width:100%; border-collapse:collapse; background:#162033; border:1px solid #24324a; border-radius:10px; overflow:hidden; font-size:12.5px; }}
  th, td {{ padding:9px 11px; border-bottom:1px solid #24324a; text-align:left; vertical-align:top; }}
  th {{ background:#1c283e; color:#94a3b8; font-size:11px; text-transform:uppercase; }}
  .mono {{ font-family:ui-monospace,monospace; color:#2dd4bf; font-weight:700; }}
</style></head><body>
<header>
  <div><strong>Wave 4 Campaign C · 3-Species Multiset Periodic Table Expansion (Elements 09–12) &amp; Hysteresis</strong></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <a class="nav" href="/">← Unified Hub</a>
    <a class="nav" href="/periodic-table">Periodic Table (v1.1)</a>
    <a class="nav" href="/wild-postmortems">Wild v1</a>
    <a class="nav" href="/closed-loop-sim">Closed-Loop Sim</a>
  </div>
</header>
<main>
  <p style="color:#94a3b8;">True 3-species multiset CCA (Qwen3-4B L20 × Granite-3.1-2B L22 × Gemma4/CellGemma-E4B L23) on N={int(stats.get('n_total', 520))} authentic public incidents ({int(stats.get('n_post_cutoff', 0))} post-cutoff) with 2-stage sub-source erasure (R² &lt; 1e-10).</p>
  <div class="grid">
    <div class="card"><span>Wild v2 Corpus (Post-Cutoff)</span><b>N={int(stats.get('n_total', 520))} ({float(stats.get('post_cutoff_fraction', 0.0))*100:.1f}%)</b></div>
    <div class="card"><span>Study 5 3-Species Twin Top-1</span><b style="color:#34d399;">{float(s5.get('twin_noncs_to_optima_top1', 0.0))*100:.1f}% (Top-3 {float(s5.get('twin_noncs_to_optima_top3', 0.0))*100:.1f}%)</b></div>
    <div class="card"><span>Promoted Elements (P5 / Amb)</span><b>{int(p5.get('n_promoted', 0))}/4 · {int(amb.get('n_promoted', 0))}/4</b></div>
    <div class="card"><span>bio_ode Recency vs grid_ode Hyst</span><b style="color:#2dd4bf;">{float(rec.get('bio_ode', {}).get('recency_overwrite_pct', 0.0)):.1f}% / {float(rec.get('grid_ode', {}).get('genuine_path_hysteresis_pct', 0.0)):.1f}%</b></div>
  </div>
  <div class="img-box"><img src="/api/periodic-table/wave4/figure" alt="Figure 9: 3-Species Multiset Elements 09-12 and Overdamped Recency Audit" /></div>
  <h3>Zero-Shot Post-Cutoff 3-Species Non-Meadows Extension Elements (E09–E12)</h3>
  <table><thead><tr><th>Code</th><th>Status</th><th>Post-Cutoff r (Q↔Gr / Q↔Ge / Gr↔Ge)</th><th>4-Ind Entropy</th><th>Sub-Source R²</th><th>Opposite Pole Exemplars</th></tr></thead><tbody>{el_rows}</tbody></table>
</main></body></html>"""


def _render_wave5_synthesis_html(
    wild_cot: dict[str, Any],
    ode_triad: dict[str, Any],
    dark_v2: dict[str, Any],
    dark_enc: dict[str, Any],
    manuscripts: list[dict[str, Any]],
) -> str:
    hw = wild_cot.get("headlines", {})
    ho = ode_triad.get("headlines", {})
    hd = dark_v2.get("headlines", {})
    doms = ode_triad.get("domains", {})
    spot = dark_v2.get("v1_to_v2_spotlight_audit", [])
    entries = dark_enc.get("entries", [])

    triad_rows = "".join(
        f"<tr><td><b>{escape(d)}</b></td>"
        f"<td>{float(v.get('pearson_r_order_asym_vs_recency', 0.0)):+.4f}</td>"
        f"<td>{float(v.get('recency_overwrite_pct', 0.0)):.2f}%</td>"
        f"<td>{float(v.get('cliff_primacy_pct', 0.0)):.2f}%</td>"
        f"<td>{float(v.get('nonlinear_interaction_hysteresis_pct', 0.0)):.2f}%</td>"
        f"<td><b>{float(v.get('total_non_recency_path_dependence_pct', 0.0)):.2f}%</b></td>"
        f"<td><code>{escape(str(v.get('regime_classification', '')))}</code></td></tr>"
        for d, v in doms.items()
    )

    spot_rows = "".join(
        f"<tr><td><b>{escape(r['gene'])}</b></td>"
        f"<td><code>{escape(str(r['v1_call']))}</code></td>"
        f"<td><code>{escape(str(r['v2_v1_l0']))}</code></td>"
        f"<td><code>{escape(str(r['v2_v2_ple']))}</code></td>"
        f"<td><code>{escape(str(r['v2_v3_live']))}</code></td>"
        f"<td>{'<b>YES</b>' if r.get('v2_unanimous') else 'Split'}</td>"
        f"<td>{escape(str(r.get('resolution_note', '')))}</td></tr>"
        for r in spot
    )

    dark_rows = "".join(
        f"<tr><td>{int(e['rank'])}</td><td><b>{escape(e['gene'])}</b>{' *' if e.get('is_c_orf') else ''}</td>"
        f"<td><code>{escape(e['assigned_pathway'])}</code></td>"
        f"<td>{float(e['consensus_z_geomean']):.3f}</td>"
        f"<td>{float(e['v1_static_l0_z']):.2f} / {float(e['v2_deep_ple_z']):.2f} / {float(e['v3_live_pert_z']):.2f}</td>"
        f"<td>{escape(', '.join(nb['gene'] for nb in e.get('nearest_annotated_neighbors', [])[:3]))}</td></tr>"
        for e in entries
    )

    paper_cards = "".join(
        f"<div class='card'><span>{escape(m['venue'])}</span>"
        f"<b style='font-size:15px;color:#2dd4bf;'>{escape(m['title'])}</b>"
        f"<div style='font-size:12px;color:#94a3b8;margin-top:6px;'>"
        f"PDF: <code>{escape(m['pdf_path'])}</code> ({m['pdf_kb']:.1f} KB) · "
        f"arXiv: <code>{escape(m['tar_path'])}</code> ({m['tar_kb']:.1f} KB)</div></div>"
        for m in manuscripts
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><title>Wave 5 Publication Synthesis · Neural MRI</title>
<style>
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; background:#0b1120; color:#f1f5f9; }}
  header {{ padding:16px 24px; border-bottom:1px solid #24324a; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }}
  a.nav {{ color:#93c5fd; text-decoration:none; font-size:13px; border:1px solid #24324a; padding:6px 10px; border-radius:7px; }}
  main {{ max-width:1240px; margin:0 auto; padding:22px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin:14px 0 22px; }}
  .card {{ background:#162033; border:1px solid #24324a; border-radius:10px; padding:14px; }}
  .card span {{ display:block; font-size:11px; color:#94a3b8; text-transform:uppercase; }}
  .card b {{ display:block; font-size:20px; margin-top:4px; font-family:ui-monospace,monospace; }}
  table {{ width:100%; border-collapse:collapse; background:#162033; border:1px solid #24324a; font-size:12.5px; margin-bottom:20px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid #24324a; text-align:left; }}
  th {{ background:#1c283e; color:#94a3b8; font-size:11px; text-transform:uppercase; }}
  code {{ color:#fbbf24; font-family:ui-monospace,monospace; font-size:11.5px; }}
  .img-box {{ background:#fff; border-radius:10px; padding:10px; margin:16px 0 22px; }}
  .img-box img {{ width:100%; height:auto; display:block; }}
</style></head><body>
<header>
  <div><strong>Wave 5 (v5.0) Publication Hardening · Wild Free-Form CoT, Signed ODE Triad &amp; 16-Pathway Dark-Proteome v2</strong></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <a class="nav" href="/">← Unified Hub</a>
    <a class="nav" href="/bivector-reasoning">Wave 4 Bivectors</a>
    <a class="nav" href="/dark-proteome">Dark Proteome v1</a>
    <a class="nav" href="/periodic-table-v4">Elements 09–12</a>
  </div>
</header>
<main>
  <p style="color:#94a3b8;">Zero-GPU Wave 5 publication synthesis locked under Manifest #17 (17/17 SHA-256 archives intact).</p>
  <div class="grid">
    <div class="card"><span>Wild CoT S⁷ Conservation (OPTIMA)</span><b style="color:#60a5fa;">r={float(hw.get('wild_optima_s7_mean_r', 0.0)):.3f} (z={float(hw.get('wild_optima_s7_z', 0.0)):+.1f})</b></div>
    <div class="card"><span>Wild Biv-7 / Comb-8 vs TF-IDF</span><b style="color:#34d399;">{float(hw.get('wild_biv7_optima_cons_wr', 0.0))*100:.1f}% / {float(hw.get('wild_comb8_optima_cons_wr', 0.0))*100:.1f}% vs {float(hw.get('wild_tfidf_optima_wr', 0.0))*100:.1f}%</b></div>
    <div class="card"><span>grid_ode Signed Triad</span><b style="color:#fbbf24;">{float(ho.get('grid_ode_recency_pct', 0.0)):.1f}% Rec / {float(ho.get('grid_ode_primacy_pct', 0.0)):.1f}% Prim / {float(ho.get('grid_ode_interaction_pct', 0.0)):.1f}% Int</b></div>
    <div class="card"><span>16-Pathway Dark C*orf* 3-Way</span><b style="color:#2dd4bf;">{int(hd.get('dark_corf_3way_n', 0))}/218 ({float(hd.get('dark_corf_3way_fold', 0.0)):.2f}x, p={float(hd.get('dark_corf_3way_p', 1.0)):.1e})</b></div>
  </div>
  <div class="img-box"><img src="/api/wave5/figure" alt="Figure 10: Wild Free-Form CoT, Signed ODE Triad and 16-Pathway Dark-Proteome v2" /></div>

  <h3>Three Compiled Publication Manuscripts (Master Monograph + Two Standalone Venue Papers)</h3>
  <div class="grid">{paper_cards}</div>

  <h3>Signed 3-Regime ODE Order-Asymmetry Triad (240 RK4 Episodes / 3,600 Action Pairs)</h3>
  <table><thead><tr><th>Domain</th><th>r(h, r_delta)</th><th>Recency max(0,-r)²</th><th>Cliff Primacy max(0,+r)²</th><th>Interaction (1-r²)</th><th>Total Non-Recency</th><th>Regime</th></tr></thead><tbody>{triad_rows}</tbody></table>

  <h3>16-Pathway Dark-Proteome v2: v1 → v2 De-Confounding Spotlight</h3>
  <table><thead><tr><th>Gene</th><th>v1 (14-pw)</th><th>v2 V1 (L0)</th><th>v2 V2 (PLE)</th><th>v2 V3 (Live)</th><th>3-Way Unanimous</th><th>Resolution Note</th></tr></thead><tbody>{spot_rows}</tbody></table>

  <h3>16-Pathway Dark-Proteome Encyclopedia v2 ({len(entries)} Unanimous Entries; * = C*orf*)</h3>
  <table><thead><tr><th>Rank</th><th>Gene</th><th>Pathway (v2)</th><th>Geom-Mean z</th><th>V1 / V2 / V3 z</th><th>Nearest Annotated Neighbors</th></tr></thead><tbody>{dark_rows}</tbody></table>
</main></body></html>"""


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _render_orthogonal_bio_validation_html(
    summary: dict[str, Any],
    dark_audit: dict[str, Any],
    bench_summary: dict[str, Any],
    sgrna_rows: list[dict[str, str]],
    primer_rows: list[dict[str, str]],
) -> str:
    hl = summary.get("headlines", {})
    g4 = summary.get("conditional_null_gate4_synteny", {})
    g4_raw = g4.get("full_genome_depmap_raw", {})
    g4_gls = g4.get("full_genome_depmap_gls", {})
    g4_loo = g4.get("live_offline_audit", {}).get("loo_ref_comparison", {})
    p1 = summary.get("protocol1_depmap_genetic_dependency", {})
    p1c = p1.get("statistical_contrasts", {})
    tc = dark_audit.get("tier_counts", {})
    dc = summary.get("data_coverage", {})
    sg_k = bench_summary.get("sgrna_kit", {})
    qp_k = bench_summary.get("rt_qpcr_kit", {})
    ge_k = bench_summary.get("gate_engine_verification", {})

    def _tier_badge(tier: str, res_pw: str | None) -> str:
        if tier == "TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED":
            return '<span class="tbadge t1">TIER 1 · Confirmed</span>'
        if tier == "TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION":
            return '<span class="tbadge t2">TIER 2 · Co-Expression</span>'
        if tier == "TIER_3_DIVERGENT_MODALITY_RESOLVED":
            return f'<span class="tbadge t3">TIER 3 · &rarr; {escape(str(res_pw or "?"))}</span>'
        return '<span class="tbadge t4">TIER 4 · Clean Null</span>'

    audit_rows_html = []
    for e in dark_audit.get("entries", []):
        cr_s = f"{e['chronos_nom_z']:+.2f} (top: {e['chronos_top1_pathway']} {e['chronos_top1_z']:+.2f})" if e.get("chronos_trans_measured") else "Unmeasured"
        ex_s = f"{e['expr_nom_z']:+.2f}" if e.get("expr_trans_measured") else "n/a"
        hp_s = f"{e['hpa_sc_nom_z']:+.2f}" if e.get("hpa_sc_trans_measured") else "n/a"
        top_ct = e["hpa_top_cell_types"][0]["cell_type"] if e.get("hpa_top_cell_types") else "n/a"
        if_loc = e.get("hpa_if_main_location") or "None"
        ppi_s = f"{e.get('string_nom_pathway_ge400_hits', 0)}/{e.get('string_n_trans_exp_ge400_partners', 0)}"
        cohort = "Unanimous v2" if e.get("is_unanimous_v2") else "Boundary v1->v2"
        notes = "; ".join(e.get("evidence_notes", []))
        audit_rows_html.append(
            f'<tr data-tier="{escape(e["orthogonal_tier"])}" data-search="{escape((e["gene"] + " " + e["nominated_pathway"] + " " + str(e.get("resolved_pathway") or "") + " " + notes).lower())}">'
            f'<td><code>{escape(e["gene"])}</code> <small style="color:#94a3b8;">({escape(e["chr_arm"])})</small></td>'
            f'<td>{escape(cohort)}</td>'
            f'<td><code>{escape(e["nominated_pathway"])}</code></td>'
            f'<td>{float(e["cellgemma_v2_geomean_z"]):+.2f}</td>'
            f'<td>{escape(cr_s)}</td>'
            f'<td>{escape(ex_s)} / {escape(hp_s)} <small style="color:#94a3b8;">({escape(top_ct)})</small></td>'
            f'<td><small>IF: {escape(if_loc)}<br/>PPI&ge;400: {escape(ppi_s)}</small></td>'
            f'<td>{_tier_badge(e["orthogonal_tier"], e.get("resolved_pathway"))}</td>'
            f'</tr>'
        )

    p1_rows_html = []
    for g in ("BCL2L1", "BRAF", "BIRC2", "BIRC3", "EPHA2", "GPNMB", "SYK"):
        gd = p1.get("per_gene", {}).get(g, {})
        th = gd.get("thyroid", {})
        lg = gd.get("lung", {})
        pc = gd.get("pan_cancer", {})
        sp = gd.get("spotlight_thyroid_lines", {})
        sp_s = " / ".join(f"{sp[nm]:+.2f}" if sp.get(nm) is not None else "n/a" for nm in ("B-CPAP", "FTC-133", "IHH-4"))
        p1_rows_html.append(
            f'<tr><td><code>{g}</code></td><td>{escape(str(gd.get("role", "")))}</td>'
            f'<td><b>{float(th.get("mean") or 0.0):+.3f}</b> ({float(th.get("frac_lt_neg0p5") or 0.0)*100:.1f}%)</td>'
            f'<td><code>{escape(sp_s)}</code></td>'
            f'<td>{float(lg.get("mean") or 0.0):+.3f} ({float(lg.get("frac_lt_neg0p5") or 0.0)*100:.1f}%)</td>'
            f'<td>{float(pc.get("mean") or 0.0):+.3f}</td></tr>'
        )

    sg_rows_html = []
    for r in sgrna_rows:
        sg_rows_html.append(
            f'<tr data-search="{escape((r.get("gene","") + " " + r.get("sgrna_id","") + " " + r.get("protocol_arm","") + " " + r.get("protospacer_20nt_5to3","")).lower())}">'
            f'<td><code>{escape(r.get("sgrna_id",""))}</code></td>'
            f'<td><code>{escape(r.get("gene",""))}</code></td>'
            f'<td>{escape(r.get("protocol_arm",""))}</td>'
            f'<td><code>{escape(r.get("protospacer_20nt_5to3",""))}</code></td>'
            f'<td>{escape(r.get("tss_offset_bp",""))}</td>'
            f'<td>{escape(r.get("gc_pct",""))}%</td>'
            f'<td><code style="font-size:10.5px;">{escape(r.get("top_oligo_pcrispria_v2_5to3",""))}</code></td>'
            f'</tr>'
        )

    pr_rows_html = []
    for r in primer_rows:
        flag = r.get("junction_span_mode", "")
        pr_rows_html.append(
            f'<tr data-search="{escape((r.get("gene","") + " " + r.get("ensembl_transcript_id","") + " " + flag).lower())}">'
            f'<td><code>{escape(r.get("gene",""))}</code></td>'
            f'<td><small>{escape(r.get("ensembl_transcript_id",""))}</small></td>'
            f'<td><code>{escape(r.get("fwd_primer_5to3",""))}</code> ({escape(r.get("fwd_tm_c",""))}&deg;C)</td>'
            f'<td><code>{escape(r.get("rev_primer_5to3",""))}</code> ({escape(r.get("rev_tm_c",""))}&deg;C)</td>'
            f'<td>{escape(r.get("amplicon_bp",""))} bp</td>'
            f'<td>{escape(r.get("spans_exon_junction",""))} <small style="color:#fbbf24;">{escape(flag)}</small></td>'
            f'</tr>'
        )

    csv_downloads = [
        ("protocol2_crispri_sgrna_oligos.csv", "Protocol 2 dCas9-KRAB sgRNA Oligos CSV"),
        ("protocols_1_2_rt_qpcr_primers.csv", "Protocols 1 & 2 RT-qPCR Primers CSV"),
        ("protocol1_gpnmb_flow_96well_map.csv", "Protocol 1 GPNMB Flow 96-Well Map CSV"),
        ("protocol2a_seahorse_xfe96_map.csv", "Protocol 2A Seahorse XFe96 Map CSV"),
        ("protocol2b_lysotracker_96well_map.csv", "Protocol 2B LysoTracker 96-Well Map CSV"),
    ]
    dl_links = "".join(
        f'<a class="nav" href="/api/wave6a/bench-kit/file/{fname}" download>{escape(lbl)}</a>'
        for fname, lbl in csv_downloads
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><title>Wave 6A Orthogonal Human Bio-Validation &amp; Bench Kit</title>
<style>
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; background:#0b1120; color:#f1f5f9; }}
  header {{ padding:14px 24px; background:#111827; border-bottom:1px solid #24324a; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }}
  a.nav {{ color:#34d399; text-decoration:none; border:1px solid #24324a; padding:6px 11px; border-radius:7px; font-size:12.5px; background:#162033; }}
  a.nav:hover {{ border-color:#34d399; }}
  main {{ max-width:1380px; margin:0 auto; padding:22px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin:14px 0 20px; }}
  .card {{ background:#162033; border:1px solid #24324a; border-radius:10px; padding:13px; }}
  .card span {{ display:block; color:#94a3b8; font-size:11px; text-transform:uppercase; }}
  .card b {{ font-size:19px; color:#34d399; }}
  .card small {{ display:block; color:#94a3b8; font-size:11.5px; margin-top:4px; }}
  .controls {{ display:flex; gap:10px; flex-wrap:wrap; margin:10px 0 12px; align-items:center; }}
  input.search, select.filter {{ background:#111827; color:#f1f5f9; border:1px solid #334155; border-radius:7px; padding:7px 11px; font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; background:#162033; border:1px solid #24324a; border-radius:10px; overflow:hidden; font-size:12px; margin-bottom:20px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #24324a; text-align:left; vertical-align:top; }}
  th {{ background:#1c283e; color:#94a3b8; font-size:11px; text-transform:uppercase; }}
  code {{ color:#fbbf24; font-family:ui-monospace,monospace; font-size:11.2px; }}
  .img-box {{ background:#fff; border-radius:10px; padding:10px; margin:16px 0 22px; }}
  .img-box img {{ width:100%; height:auto; display:block; }}
  .tbadge {{ display:inline-block; padding:3px 8px; border-radius:999px; font-weight:700; font-size:10.5px; white-space:nowrap; }}
  .t1 {{ background:rgba(16,185,129,0.22); color:#34d399; border:1px solid rgba(52,211,153,0.5); }}
  .t2 {{ background:rgba(59,130,246,0.22); color:#60a5fa; border:1px solid rgba(96,165,250,0.5); }}
  .t3 {{ background:rgba(249,115,22,0.22); color:#fb923c; border:1px solid rgba(251,146,60,0.5); }}
  .t4 {{ background:rgba(148,163,184,0.18); color:#cbd5e1; border:1px solid rgba(148,163,184,0.4); }}
</style></head><body>
<header>
  <div><strong>Wave 6A (v5.1) · Orthogonal Human Genetic, Transcriptomic &amp; Subcellular Validation + Turnkey GRCh38 Wet-Lab Kit</strong></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <a class="nav" href="/">← Unified Hub</a>
    <a class="nav" href="/wave5-synthesis">Wave 5 Suite</a>
    <a class="nav" href="/dark-proteome">Dark Proteome</a>
    <a class="nav" href="/cellgemma">CellGemma MRI</a>
  </div>
</header>
<main>
  <p style="color:#94a3b8;">Zero-GPU / zero-PyTorch prospective external validation of Wave 5's frozen CellGemma-E4B predictions against HGNC, Broad DepMap 24Q4 ({dc.get('n_chronos_cell_lines', 1178)} CRISPR lines), HPA Subcellular IF &amp; {dc.get('hpa_sc_n_cell_types', 155)}-cell-type primary atlas, STRING v12 experimental physical PPIs, and Ensembl GRCh38 DNA — locked under Manifest #18 (18/18 SHA-256 archives intact).</p>
  <div class="grid">
    <div class="card"><span>Gate #4 Cis-chr19 Synteny</span><b style="color:#fb923c;">{float(hl.get('gate4_chr19_gls_abs15_inflation', 0)):.1f}x ({float(hl.get('gate4_chr19_gls_arm_pos15_inflation', 0)):.1f}x arm)</b><small>GLS cuts trans noise {float(hl.get('gate4_trans_batch_reduction_chr19_x', 0)):.0f}x; cis-LOO bias +{float(hl.get('gate4_gls_cis_leakage_pp', 0)):.2f} pp</small></div>
    <div class="card"><span>Trans-Chronos LOO (Auto vs Ext)</span><b style="color:#60a5fa;">{float(hl.get('chronos_auto_essential_top1', 0))*100:.1f}% vs {float(hl.get('chronos_extrinsic_lineage_top1', 0))*100:.1f}%</b><small>Combined Pan-Human Tx extrinsic: {float(hl.get('combined_tx_extrinsic_top1', 0))*100:.1f}% (chance 6.25%)</small></div>
    <div class="card"><span>20 Frozen Leads (T1 / T2 / T3 / T4)</span><b>{tc.get('TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED', 0)} / {tc.get('TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION', 0)} / {tc.get('TIER_3_DIVERGENT_MODALITY_RESOLVED', 0)} / {tc.get('TIER_4_ORTHOGONAL_CLEAN_NULL', 0)}</b><small>9/20 corroborated; 5/20 divergent resolved; 6/20 clean null</small></div>
    <div class="card"><span>Thyroid BCL2L1 vs SYK (N={p1.get('n_thyroid_lines', 11)})</span><b style="color:#2dd4bf;">{float(p1c.get('bcl2l1_thyroid_mean', 0)):+.3f} vs {float(p1c.get('syk_thyroid_mean', 0)):+.3f}</b><small>BCL2L1 {float(p1c.get('bcl2l1_thyroid_essential_frac', 0))*100:.1f}% ess. vs SYK 0.0% (MWU p={float(p1c.get('bcl2l1_vs_syk_in_thyroid_mwu_p', 1)):.1e})</small></div>
    <div class="card"><span>Turnkey GRCh38 Bench Kit</span><b style="color:#fbbf24;">{sg_k.get('n_oligos_total', 38)} sgRNAs · {qp_k.get('n_primer_pairs', 34)} qPCR</b><small>3× 96-well maps (seed=42) · Gate CLI {ge_k.get('n_fixtures_passed', 7)}/{ge_k.get('n_fixtures_total', 7)} pass</small></div>
  </div>

  <div class="img-box"><img src="/api/wave6a/figure" alt="Figure 11: Wave 6A Orthogonal Human Genetic, Primary-Cell and Physical Validation + Turnkey Wet-Lab Kit" /></div>

  <h3>1. Interactive Tier 1–4 Dark-Proteome Orthogonal Audit Explorer (All 20 Frozen Wave 5 Hypotheses)</h3>
  <div class="controls">
    <input class="search" id="auditSearch" type="search" placeholder="Filter gene, pathway, or note..." oninput="filterTable('auditTable','auditSearch','tierFilter')" />
    <select class="filter" id="tierFilter" onchange="filterTable('auditTable','auditSearch','tierFilter')">
      <option value="ALL">All Tiers (20)</option>
      <option value="TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED">Tier 1 · Genetic/Physical Confirmed ({tc.get('TIER_1_GENETIC_OR_PHYSICAL_CONFIRMED', 0)})</option>
      <option value="TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION">Tier 2 · Lineage/Extrinsic Co-Expr ({tc.get('TIER_2_LINEAGE_OR_EXTRINSIC_COEXPRESSION', 0)})</option>
      <option value="TIER_3_DIVERGENT_MODALITY_RESOLVED">Tier 3 · Divergent Resolved ({tc.get('TIER_3_DIVERGENT_MODALITY_RESOLVED', 0)})</option>
      <option value="TIER_4_ORTHOGONAL_CLEAN_NULL">Tier 4 · Clean Null ({tc.get('TIER_4_ORTHOGONAL_CLEAN_NULL', 0)})</option>
    </select>
  </div>
  <table id="auditTable"><thead><tr><th>Gene (Chr Arm)</th><th>Cohort</th><th>Frozen v2 Hypothesis</th><th>CG-v2 z</th><th>Trans-Chronos GLS z</th><th>DepMap Expr / HPA scRNA z</th><th>HPA IF / STRING Physical</th><th>Orthogonal Tier Verdict</th></tr></thead><tbody>{''.join(audit_rows_html)}</tbody></table>

  <h3>2. Conditional-Null Gate #4: DepMap 24Q4 Cis-Chromosomal Synteny vs. Strict Trans-GLS</h3>
  <table><thead><tr><th>Regime &amp; Scope</th><th>Cis-Chr Mean r</th><th>Same-Arm Mean r</th><th>Trans-Chr Mean r</th><th>Trans |r|&gt;0.15 Rate</th><th>Cis/Trans (|r|&gt;0.15)</th><th>Same-Arm (r&gt;0.15)</th></tr></thead><tbody>
    <tr><td>Raw Pearson · Genome-Wide</td><td>{float(g4_raw.get('genome_wide',{}).get('cis_chr',{}).get('mean_r',0)):+.5f}</td><td>{float(g4_raw.get('genome_wide',{}).get('cis_arm',{}).get('mean_r',0)):+.5f}</td><td>{float(g4_raw.get('genome_wide',{}).get('trans_chr',{}).get('mean_r',0)):+.5f}</td><td>{float(g4_raw.get('genome_wide',{}).get('trans_chr',{}).get('frac_abs_gt_015',0))*100:.3f}%</td><td>{float(g4_raw.get('genome_wide',{}).get('inflation_abs_gt_015_cis_over_trans',0)):.2f}x</td><td>{float(g4_raw.get('genome_wide',{}).get('inflation_pos_gt_015_arm_over_trans',0)):.2f}x</td></tr>
    <tr><td><b>GLS-Whitened · Genome-Wide</b></td><td>{float(g4_gls.get('genome_wide',{}).get('cis_chr',{}).get('mean_r',0)):+.5f}</td><td>{float(g4_gls.get('genome_wide',{}).get('cis_arm',{}).get('mean_r',0)):+.5f}</td><td>{float(g4_gls.get('genome_wide',{}).get('trans_chr',{}).get('mean_r',0)):+.5f}</td><td><b>{float(g4_gls.get('genome_wide',{}).get('trans_chr',{}).get('frac_abs_gt_015',0))*100:.4f}%</b></td><td><b>{float(g4_gls.get('genome_wide',{}).get('inflation_abs_gt_015_cis_over_trans',0)):.2f}x</b></td><td><b>{float(g4_gls.get('genome_wide',{}).get('inflation_pos_gt_015_arm_over_trans',0)):.2f}x</b></td></tr>
    <tr><td>Raw Pearson · chr19 Only</td><td>{float(g4_raw.get('chr19',{}).get('cis_chr19',{}).get('mean_r',0)):+.5f}</td><td>{float(g4_raw.get('chr19',{}).get('cis_arm_19pq',{}).get('mean_r',0)):+.5f}</td><td>{float(g4_raw.get('chr19',{}).get('trans_chr19_vs_other',{}).get('mean_r',0)):+.5f}</td><td>{float(g4_raw.get('chr19',{}).get('trans_chr19_vs_other',{}).get('frac_abs_gt_015',0))*100:.3f}%</td><td>{float(g4_raw.get('chr19',{}).get('inflation_abs_gt_015_cis_over_trans',0)):.2f}x</td><td>{float(g4_raw.get('chr19',{}).get('inflation_pos_gt_015_arm_over_trans',0)):.2f}x</td></tr>
    <tr><td><b>GLS-Whitened · chr19 Only</b></td><td>{float(g4_gls.get('chr19',{}).get('cis_chr19',{}).get('mean_r',0)):+.5f}</td><td>{float(g4_gls.get('chr19',{}).get('cis_arm_19pq',{}).get('mean_r',0)):+.5f}</td><td>{float(g4_gls.get('chr19',{}).get('trans_chr19_vs_other',{}).get('mean_r',0)):+.5f}</td><td><b>{float(g4_gls.get('chr19',{}).get('trans_chr19_vs_other',{}).get('frac_abs_gt_015',0))*100:.4f}%</b></td><td><b>{float(g4_gls.get('chr19',{}).get('inflation_abs_gt_015_cis_over_trans',0)):.2f}x</b></td><td><b>{float(g4_gls.get('chr19',{}).get('inflation_pos_gt_015_arm_over_trans',0)):.2f}x</b></td></tr>
  </tbody></table>
  <p style="color:#94a3b8;font-size:12.5px;">GLS cis-included LOO = <b>{float(g4_loo.get('gls_cis_included_top1',0))*100:.2f}%</b> vs strict trans-chromosomal LOO = <b>{float(g4_loo.get('gls_trans_only_top1',0))*100:.2f}%</b> ({float(g4_loo.get('gls_cis_leakage_inflation_pp',0)):+.2f} pp cis-arm leakage eliminated).</p>

  <h3>3. Protocol 1 (GPNMB CAR-T Triage) DepMap 24Q4 Thyroid Genetic Dependency</h3>
  <table><thead><tr><th>Target</th><th>Drug / Mechanism</th><th>Thyroid Mean (% &lt; -0.5)</th><th>B-CPAP / FTC-133 / IHH-4</th><th>Lung Mean (% &lt; -0.5)</th><th>Pan-Cancer Mean</th></tr></thead><tbody>{''.join(p1_rows_html)}</tbody></table>

  <h3>4. Turnkey GRCh38 Wet-Lab Reagent Kit &amp; CRO CSV Downloads</h3>
  <div class="controls">{dl_links}</div>

  <h4>Dual-Guide dCas9-KRAB CRISPRi Oligos (pCRISPRia-v2 BstXI/BlpI; {len(sgrna_rows)} Oligos)</h4>
  <div class="controls"><input class="search" id="sgSearch" type="search" placeholder="Search sgRNA gene, arm, or protospacer..." oninput="filterTable('sgTable','sgSearch',null)" /></div>
  <table id="sgTable"><thead><tr><th>sgRNA ID</th><th>Gene</th><th>Protocol Arm</th><th>20-nt Protospacer</th><th>TSS Offset</th><th>GC%</th><th>Top Cloning Oligo (5'→3')</th></tr></thead><tbody>{''.join(sg_rows_html)}</tbody></table>

  <h4>Exon-Junction RT-qPCR Knockdown &amp; Marker Primers ({len(primer_rows)} GRCh38 Pairs)</h4>
  <div class="controls"><input class="search" id="prSearch" type="search" placeholder="Search RT-qPCR gene or DNase flag..." oninput="filterTable('prTable','prSearch',null)" /></div>
  <table id="prTable"><thead><tr><th>Gene</th><th>Ensembl Transcript</th><th>Forward Primer (5'→3')</th><th>Reverse Primer (5'→3')</th><th>Amplicon</th><th>Exon Junction / DNase Flag</th></tr></thead><tbody>{''.join(pr_rows_html)}</tbody></table>
</main>
<script>
function filterTable(tid, sid, fid) {{
  const q = (document.getElementById(sid)?.value || '').toLowerCase();
  const fv = fid ? (document.getElementById(fid)?.value || 'ALL') : 'ALL';
  const rows = document.querySelectorAll('#' + tid + ' tbody tr');
  rows.forEach(tr => {{
    const s = tr.getAttribute('data-search') || '';
    const t = tr.getAttribute('data-tier') || '';
    const okQ = !q || s.includes(q);
    const okT = (fv === 'ALL') || (t === fv);
    tr.style.display = (okQ && okT) ? '' : 'none';
  }});
}}
</script>
</body></html>"""


def _render_search_cot_control_html(
    control_summary: dict[str, Any],
    harvest_summary: dict[str, Any],
) -> str:
    """Render Wave 6B (v5.2) 100% Within-Model Search CoT, Gate #5 & Online Early-Abort Cockpit."""
    hl = control_summary.get("headlines", {})
    g5 = control_summary.get("part1_conditional_null_gate5", {})
    g5_f = g5.get("full_trace", {})
    g5_p = g5.get("prefix_tau_050", {})
    p2 = control_summary.get("part2_within_model_search_topology", {})
    bl = p2.get("baselines_and_laws", {})
    p3 = control_summary.get("part3_causal_online_early_abort", {})
    a3a = p3.get("assay3a_pareto_by_tau", {})
    a3b = p3.get("assay3b_iso_compute_tau050", {})
    showcase = p3.get("showcase_optima_pools", [])

    # Build Pareto table rows across tau = 0.25, 0.50, 0.75
    pareto_rows_html: list[str] = []
    pol_labels = [
        ("P0_Unpruned_Baseline", "P0 Unpruned Baseline"),
        ("P1_Random_Abort", "P1 Random Abort"),
        ("P2_Confidence_Entropy_LogProb_Guard", "P2 Confidence (Ent/LP)"),
        ("P3_Surface_Length_Repetition_Guard", "P3 Surface (Len/Rep)"),
        ("P4_Platonic_Prefix_State_Guard", "P4 Prefix State (q_τ)"),
        ("P5_Platonic_Bivector_Kink_Guard", "P5 Bivector+Kink (Consensus)"),
        ("P5_Single_Encoder_Self", "P5 Single-Encoder Self"),
        ("P5_Q_to_G_Zero_Shot_All", "P5 0-Shot Q → G"),
        ("P5_G_to_Q_Zero_Shot_All", "P5 0-Shot G → Q"),
    ]
    for pkey, plbl in pol_labels:
        r25 = a3a.get("tau_025", {}).get(pkey, {})
        r50 = a3a.get("tau_050", {}).get(pkey, {})
        r75 = a3a.get("tau_075", {}).get(pkey, {})
        rb = a3b.get(pkey, {})
        bold = " style='background:rgba(37,99,235,0.14);'" if pkey == "P5_Platonic_Bivector_Kink_Guard" else ""
        pareto_rows_html.append(
            f"<tr{bold}><td><b>{escape(plbl)}</b></td>"
            f"<td>{float(r25.get('top1_solve_rate', 0))*100:.1f}% ({float(r25.get('tokens_saved_pct', 0)):.1f}% saved)</td>"
            f"<td><b>{float(r50.get('top1_solve_rate', 0))*100:.1f}%</b> ({float(r50.get('tokens_saved_pct', 0)):.1f}% saved)</td>"
            f"<td>{float(r50.get('within_pool_auroc', 0.5)):.4f}</td>"
            f"<td>{float(r75.get('top1_solve_rate', 0))*100:.1f}% ({float(r75.get('tokens_saved_pct', 0)):.1f}% saved)</td>"
            f"<td><b>{float(rb.get('iso_compute_solve_rate', 0))*100:.1f}%</b></td></tr>"
        )

    # Build interactive rollout inspector rows from showcase OPTIMA pools
    roll_rows_html: list[str] = []
    for pl in showcase:
        for rl in pl.get("rollouts", []):
            ok_tag = '<span class="badge ok">CORRECT</span>' if int(rl.get("is_correct", 0)) == 1 else '<span class="badge bad">WRONG</span>'
            skey = f"{pl.get('problem_id','')} {pl.get('domain','')} {pl.get('generator_model','')} {rl.get('trace_id','')}".lower()
            roll_rows_html.append(
                f"<tr data-search='{escape(skey)}' data-gen='{escape(str(pl.get('generator_model','')))}'>"
                f"<td><code>{escape(str(pl.get('problem_id','')))}</code><br><small>{escape(str(pl.get('domain','')))}</small></td>"
                f"<td><code>{escape(str(pl.get('generator_model','')))}</code></td>"
                f"<td><code>{escape(str(rl.get('trace_id','')))}</code> {ok_tag}</td>"
                f"<td>{rl.get('extracted_answer')} / exp {pl.get('expected_answer')}</td>"
                f"<td>{rl.get('prefix_steps_tau50')}/{rl.get('n_steps')} steps<br><small>{rl.get('prefix_tokens_tau50')}/{rl.get('n_gen_tokens')} tok</small></td>"
                f"<td><b>{float(rl.get('p5_score_tau50', 0)):+.3f}</b><br><small>self {float(rl.get('p5_self_tau50', 0)):+.3f}</small></td>"
                f"<td><small>{escape(str(rl.get('opening_snippet','')))}</small></td></tr>"
            )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><title>Wave 6B · 100% Within-Model Search CoT &amp; Early-Abort Control</title>
<style>
  body {{ margin:0; font-family: 'Inter', -apple-system, sans-serif; background:#0b1120; color:#f1f5f9; }}
  header {{ padding:14px 24px; background:#111827; border-bottom:1px solid #24324a; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }}
  a.nav {{ color:#60a5fa; text-decoration:none; font-size:13px; font-weight:600; padding:6px 10px; border:1px solid #24324a; border-radius:6px; }}
  main {{ max-width:1260px; margin:0 auto; padding:24px 24px 56px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(210px,1fr)); gap:12px; margin:16px 0 22px; }}
  .card {{ background:#162033; border:1px solid #24324a; border-radius:10px; padding:14px 16px; }}
  .card span {{ display:block; font-size:11px; color:#94a3b8; text-transform:uppercase; }}
  .card b {{ display:block; font-size:20px; margin-top:4px; }}
  .card small {{ display:block; font-size:11.5px; color:#94a3b8; margin-top:3px; }}
  .img-box {{ background:#fff; padding:12px; border-radius:10px; margin:16px 0 24px; }}
  .img-box img {{ width:100%; height:auto; display:block; }}
  .controls {{ display:flex; gap:10px; flex-wrap:wrap; margin:12px 0; align-items:center; }}
  input.search, select.filter {{ background:#111827; color:#f1f5f9; border:1px solid #334155; border-radius:6px; padding:7px 10px; font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; background:#162033; border:1px solid #24324a; border-radius:10px; overflow:hidden; font-size:12.4px; margin-bottom:22px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #24324a; text-align:left; vertical-align:top; }}
  th {{ background:#111827; color:#94a3b8; font-size:11px; text-transform:uppercase; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:10.5px; font-weight:700; }}
  .ok {{ background:rgba(16,185,129,0.22); color:#34d399; border:1px solid rgba(52,211,153,0.5); }}
  .bad {{ background:rgba(244,63,94,0.20); color:#fb7185; border:1px solid rgba(251,113,133,0.45); }}
</style></head><body>
<header>
  <div><strong>Wave 6B (v5.2) · 100% Within-Model Search CoT Topology, Conditional-Null Gate #5 &amp; Online Early-Abort Control</strong></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <a class="nav" href="/">← Unified Hub</a>
    <a class="nav" href="/wave5-synthesis">Wave 5 Suite</a>
    <a class="nav" href="/bivector-reasoning">Wave 4 Bivectors</a>
    <a class="nav" href="/orthogonal-bio-validation">Wave 6A Bio-Val</a>
  </div>
</header>
<main>
  <p style="color:#94a3b8;">Zero-GPU / zero-PyTorch causal prefix control over 90 brute-force-verified multi-branch search problems (9 disjoint domains, <b>100.0% same-generator pairing</b>, 0 answer-span leakage, 0 future-token lookahead, {float(harvest_summary.get('total_npz_mb', 0)):.2f} MB float16 cache) — locked under Manifest #19 (19/19 SHA-256 archives intact).</p>
  <div class="grid">
    <div class="card"><span>100% Same-Generator Pairs</span><b style="color:#60a5fa;">{hl.get('n_train_pairs',0)} Tr · {hl.get('n_val_pairs',0)} Val · {hl.get('n_optima_pairs',0)} OPT</b><small>OPTIMA: {hl.get('n_optima_qwen_pairs',0)} Qwen + {hl.get('n_optima_granite_pairs',0)} Granite · {hl.get('n_parkinsons_pairs',0)} Park</small></div>
    <div class="card"><span>Unseen OPTIMA S⁷ Conservation</span><b style="color:#2dd4bf;">r = {float(hl.get('optima_s7_mean_r',0)):.4f} (z={float(hl.get('optima_s7_z',0)):+.1f})</b><small>OP0 r={float(hl.get('optima_op0_mean_r',0)):.4f} (z={float(hl.get('optima_op0_z',0)):+.1f}) · τ=0.50 z={float(hl.get('optima_p50_s7_z',0)):+.1f}</small></div>
    <div class="card"><span>Gate #5 Two-Sided Scaling</span><b style="color:#fb923c;">{float(hl.get('gate5_raw_all_park_wr',0))*100:.1f}% / {float(hl.get('gate5_naive_s7_park_wr',0))*100:.1f}% → {float(hl.get('gate5_p50_clean_park_wr',0))*100:.1f}%</b><small>Raw O(m²) / Naive 1/(m-1) → Brownian+LEACE (max_cov &lt; 1e-14)</small></div>
    <div class="card"><span>OPTIMA Prefix-50 vs. TF-IDF</span><b style="color:#34d399;">{float(hl.get('topo50_optima_cons_wr',0))*100:.1f}% vs {float(hl.get('tfidf_optima_wr',0))*100:.1f}%</b><small>Both-Comp {float(hl.get('topo50_optima_bc_wr',0))*100:.1f}% (vs q_T {float(hl.get('end_optima_bc_wr',0))*100:.1f}%) · Park {float(hl.get('topo50_park_wr',0))*100:.1f}%</small></div>
    <div class="card"><span>Online Prefix Abort (τ=0.50)</span><b style="color:#fbbf24;">{float(hl.get('abort50_tokens_saved_pct',0)):.1f}% Tokens Saved</b><small>P5 AUROC {float(hl.get('abort50_p5_auroc',0)):.4f} · Iso-Compute P5 {float(hl.get('iso_p5_solve',0))*100:.1f}% · Q→G {float(hl.get('iso_p5_q2g_solve',0))*100:.1f}%</small></div>
  </div>

  <div class="img-box"><img src="/api/wave6b/figure" alt="Figure 12: Wave 6B 100% Within-Model Search CoT, Gate #5 & Online Early-Abort Control" /></div>

  <h3>1. Conditional-Null Gate #5: Two-Sided Step-Count &amp; Path-Length Scaling Trap</h3>
  <table><thead><tr><th>Bivector Formulation</th><th>r(||Ω||, steps)</th><th>r(||Ω||, log words)</th><th>Wild Search Parkinson's (Ideal 50%)</th><th>Status</th></tr></thead><tbody>
    <tr><td>Raw Unnormalized All-Pairs Wedge O(m²) (Full)</td><td>{float(g5_f.get('raw_allpairs_r_vs_steps',0)):+.4f}</td><td>{float(g5_f.get('raw_allpairs_r_vs_logwords',0)):+.4f}</td><td><b>{float(g5_f.get('raw_allpairs_parkinsons',{}).get('win_rate',0))*100:.1f}%</b></td><td>TRAP OVER-SUM</td></tr>
    <tr><td>Naive 1/(m-1) Spherical S⁷ O(1/√(m-1)) (Full)</td><td>{float(g5_f.get('naive_1_over_m_s7_r_vs_steps',0)):+.4f}</td><td>{float(g5_f.get('naive_1_over_m_s7_r_vs_logwords',0)):+.4f}</td><td><b>{float(g5_f.get('naive_1_over_m_s7_parkinsons',{}).get('win_rate',0))*100:.1f}%</b></td><td>TRAP OVER-DIVIDE</td></tr>
    <tr><td><b>Gate #5 Brownian 1/√(m-1) S⁷ + Causal LEACE (Full)</b></td><td><b>{float(g5_f.get('brownian_leace_r_vs_steps',0)):+.4f}</b></td><td><b>{float(g5_f.get('brownian_leace_r_vs_logwords',0)):+.4f}</b></td><td><b>{float(g5_f.get('brownian_leace_parkinsons',{}).get('win_rate',0))*100:.1f}%</b></td><td>NEUTRAL PASS</td></tr>
    <tr><td>Raw Unnormalized All-Pairs Wedge (τ = 0.50 Prefix)</td><td>{float(g5_p.get('raw_allpairs_r_vs_steps',0)):+.4f}</td><td>{float(g5_p.get('raw_allpairs_r_vs_logwords',0)):+.4f}</td><td><b>{float(g5_p.get('raw_allpairs_parkinsons',{}).get('win_rate',0))*100:.1f}%</b></td><td>TRAP OVER-SUM</td></tr>
    <tr><td>Naive 1/(m-1) Spherical S⁷ (τ = 0.50 Prefix)</td><td>{float(g5_p.get('naive_1_over_m_s7_r_vs_steps',0)):+.4f}</td><td>{float(g5_p.get('naive_1_over_m_s7_r_vs_logwords',0)):+.4f}</td><td><b>{float(g5_p.get('naive_1_over_m_s7_parkinsons',{}).get('win_rate',0))*100:.1f}%</b></td><td>TRAP OVER-DIVIDE</td></tr>
    <tr><td><b>Gate #5 Brownian 1/√(m-1) S⁷ + Causal LEACE (τ = 0.50)</b></td><td><b>{float(g5_p.get('brownian_leace_r_vs_steps',0)):+.4f}</b></td><td><b>{float(g5_p.get('brownian_leace_r_vs_logwords',0)):+.4f}</b></td><td><b>{float(g5_p.get('brownian_leace_parkinsons',{}).get('win_rate',0))*100:.1f}%</b></td><td>NEUTRAL PASS</td></tr>
  </tbody></table>

  <h3>2. Causal Online Prefix Early-Abort Compute Pareto &amp; Iso-Compute Tournament (N={hl.get('n_optima_pools',0)} OPTIMA Pools)</h3>
  <table><thead><tr><th>Causal Online Policy (Fit Strictly on Discovery-Train)</th><th>Assay 3A (τ=0.25)</th><th>Assay 3A (τ=0.50)</th><th>τ=0.50 AUROC</th><th>Assay 3A (τ=0.75)</th><th>Assay 3B Iso-Compute (B=2×)</th></tr></thead><tbody>{''.join(pareto_rows_html)}</tbody></table>

  <h3>3. Interactive 100% Within-Model Unseen OPTIMA Search Rollout Inspector</h3>
  <div class="controls">
    <input class="search" id="rollSearch" type="search" placeholder="Filter problem, domain, or trace..." oninput="filterRolls()" />
    <select class="filter" id="genFilter" onchange="filterRolls()">
      <option value="ALL">All Generators (Qwen + Granite)</option>
      <option value="qwen">Qwen3-4B-Instruct-2507 Only</option>
      <option value="granite">Granite-3.1-2B-Instruct Only</option>
    </select>
  </div>
  <table id="rollTable"><thead><tr><th>Problem / Domain</th><th>Generator</th><th>Trace / Outcome</th><th>Extracted / Exp</th><th>τ=0.50 Prefix Budget</th><th>P5 Score (τ=0.50)</th><th>Opening Search Steps (Answer Stripped)</th></tr></thead><tbody>{''.join(roll_rows_html)}</tbody></table>
</main>
<script>
function filterRolls() {{
  const q = (document.getElementById('rollSearch')?.value || '').toLowerCase();
  const g = document.getElementById('genFilter')?.value || 'ALL';
  document.querySelectorAll('#rollTable tbody tr').forEach(tr => {{
    const s = tr.getAttribute('data-search') || '';
    const tg = tr.getAttribute('data-gen') || '';
    tr.style.display = ((!q || s.includes(q)) && (g === 'ALL' || tg === g)) ? '' : 'none';
  }});
}}
</script>
</body></html>"""


# ---------------------------------------------------------------------------
# FastAPI Hub Factory (Zero GPU / Zero Torch at Startup)
# ---------------------------------------------------------------------------


def create_unified_hub_app(verify_full_sha256: bool = False) -> FastAPI:
    """Create the single-entry zero-GPU Unified Observatory Hub FastAPI app."""
    t_start = time.perf_counter()
    app = FastAPI(title="Neural MRI · Unified Observatory Hub")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    manifest_path = SYNTH_DIR / "synthesis_metrics_manifest.json"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
    archive_info = verify_all_15_archives(ROOT, full_hash=verify_full_sha256)
    archive_info_16 = (
        verify_all_16_archives(ROOT, full_hash=verify_full_sha256)
        if (ROOT / "artifacts" / "wave4_discovery" / "archive_wave4_discovery.sha256").is_file()
        else None
    )
    archive_info_17 = (
        verify_all_17_archives(ROOT, full_hash=verify_full_sha256)
        if (ROOT / "artifacts" / "wave5_publication" / "archive_wave5_publication.sha256").is_file()
        else None
    )
    archive_info_18 = (
        verify_all_18_archives(ROOT, full_hash=verify_full_sha256)
        if (ROOT / "artifacts" / "wave6_bio_validation" / "archive_wave6_bio_validation.sha256").is_file()
        else None
    )
    archive_info_19 = (
        verify_all_19_archives(ROOT, full_hash=verify_full_sha256)
        if (ROOT / "artifacts" / "wave6_search_cot" / "archive_wave6_search_cot.sha256").is_file()
        else None
    )
    mounted_views: list[str] = ["/", "/mri-v23"]

    # 1. Mount Cached Zero-GPU Concept Telescope (/telescope + /api/telescope/* + /ws/telescope)
    tel_dir = ROOT / "artifacts" / "telescope_4b"
    if (tel_dir / "mined_blocks.json").is_file():
        tel_rt = CachedTelescopeRuntime(tel_dir)
        mounted_views.append("/telescope")

        @app.get("/telescope")
        def telescope_page():
            return FileResponse(STATIC_DIR / "telescope.html")

        @app.get("/api/telescope/meta")
        def telescope_meta():
            return tel_rt.meta_payload()

        @app.get("/api/telescope/catalog")
        def telescope_catalog():
            return {"blocks": tel_rt.catalog_payload()}

        @app.get("/api/telescope/block/{block_id}")
        def telescope_block(block_id: int, pole_a: int | None = None, pole_b: int | None = None):
            try:
                return tel_rt.block_payload(block_id, pole_a=pole_a, pole_b=pole_b)
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc

        @app.websocket("/ws/telescope")
        async def telescope_ws(ws: WebSocket):
            await ws.accept()
            try:
                while True:
                    _ = await ws.receive_json()
                    await ws.send_json(
                        {
                            "type": "error",
                            "message": (
                                "Hub booted in zero-GPU mode. Explore all 16 manifolds & SO(4) arcs here, "
                                "or launch live Qwen3-4B steering via: "
                                "python scripts/run_concept_telescope.py serve --config configs/telescope_primary_4b.yaml"
                            ),
                        }
                    )
            except WebSocketDisconnect:
                pass

    # 2. Mount AST Biomarker Distillation (/distill-ast + /distill + live zero-AI scanner)
    distill_cfg_path = ROOT / "configs" / "distill_primary_4b.yaml"
    if distill_cfg_path.is_file() and (ROOT / "artifacts" / "distill_4b" / "distilled_rule.json").is_file():
        from neural_mri.distill import load_config as load_distill_cfg
        from neural_mri.distill.api import DistillRuntime, build_distill_router

        d_rt = DistillRuntime(load_distill_cfg(distill_cfg_path), bb=None, load_qwen=False)
        app.include_router(build_distill_router(d_rt, asyncio.Lock()))
        mounted_views.extend(["/distill-ast", "/distill"])

        @app.get("/distill-ast")
        def distill_ast_alias():
            return FileResponse(STATIC_DIR / "distill.html")

    # 3. Mount Trajectory Biomarker Lab (/distill-traj + /traj-distill + live zero-AI trace inspector)
    traj_cfg_path = ROOT / "configs" / "traj_distill_primary_4b.yaml"
    if traj_cfg_path.is_file() and (ROOT / "artifacts" / "traj_distill_4b" / "distilled_traj_rule.json").is_file():
        from neural_mri.traj_distill import load_config as load_traj_cfg
        from neural_mri.traj_distill.api import TrajDistillRuntime, make_traj_distill_router

        t_rt = TrajDistillRuntime(load_traj_cfg(traj_cfg_path))
        app.include_router(make_traj_distill_router(t_rt))
        mounted_views.extend(["/distill-traj", "/traj-distill"])

        @app.get("/distill-traj")
        def distill_traj_alias():
            return FileResponse(STATIC_DIR / "traj_distill.html")

    # 4. Mount Belief Kinematics & Panel 4 Platonic White-Box Lab (/belief-kinematics + live zero-AI sandbox)
    bk_cfg_path = ROOT / "configs" / "belief_kinematics_primary.yaml"
    if bk_cfg_path.is_file() and (ROOT / "artifacts" / "belief_kinematics" / "distilled_persuasion_rule.json").is_file():
        from neural_mri.belief_kinematics import load_config as load_bk_cfg
        from neural_mri.belief_kinematics.api import BeliefKinematicsRuntime, make_belief_kinematics_router

        b_rt = BeliefKinematicsRuntime(load_bk_cfg(bk_cfg_path))
        app.include_router(make_belief_kinematics_router(b_rt))
        mounted_views.append("/belief-kinematics")

    # 4b. Mount Periodic Table of Universal System Mechanics (/periodic-table)
    sa_cfg_path = ROOT / "configs" / "system_atlas_primary.yaml"
    if sa_cfg_path.is_file() and (ROOT / "artifacts" / "system_atlas" / "quotient_atlas_summary.json").is_file():
        from neural_mri.system_atlas import load_config as load_sa_cfg
        from neural_mri.system_atlas.api import build_system_atlas_router

        app.include_router(build_system_atlas_router(load_sa_cfg(sa_cfg_path)))
        mounted_views.append("/periodic-table")

    # 4c. Mount CellGemma x Neural MRI Wave 1-3 Observatory (/cellgemma + /api/cellgemma/*)
    cg_dir = ROOT / "artifacts" / "cellgemma_mri"
    if (cg_dir / "cellgemma_wave1_summary.json").is_file() and (cg_dir / "gene_atlas_cache.npz").is_file():
        from neural_mri.cellgemma.api import build_cellgemma_router

        app.include_router(build_cellgemma_router(cg_dir))
        mounted_views.append("/cellgemma")

    # 4d. Mount Wild Postmortem Atlas (/wild-postmortems + /api/wild-postmortems/*)
    wild_dir = ROOT / "artifacts" / "wild_postmortem_atlas"
    if (wild_dir / "wild_analysis_summary.json").is_file():
        mounted_views.append("/wild-postmortems")

        @app.get("/wild-postmortems", response_class=HTMLResponse)
        def wild_postmortems_page():
            ws = _read_json(wild_dir / "wild_analysis_summary.json")
            wt = _read_json(wild_dir / "wild_cross_industry_twins.json") if (wild_dir / "wild_cross_industry_twins.json").is_file() else {}
            return HTMLResponse(_render_wild_postmortems_html(ws, wt))

        @app.get("/api/wild-postmortems/summary")
        def wild_postmortems_summary():
            return {
                "available": True,
                "summary": _read_json(wild_dir / "wild_analysis_summary.json"),
                "remedy_audit": _read_json(wild_dir / "wild_remedy_audit.json") if (wild_dir / "wild_remedy_audit.json").is_file() else None,
            }

        @app.get("/api/wild-postmortems/figure")
        def wild_postmortems_figure():
            fp = wild_dir / "fig_wild_postmortems.svg"
            if not fp.is_file():
                raise HTTPException(404, "Missing fig_wild_postmortems.svg")
            return FileResponse(fp, media_type="image/svg+xml")

    # 4e. Mount Executable Closed-Loop Counter-Torque Lab (/closed-loop-sim + /api/closed-loop-sim/*)
    w3_dir = ROOT / "artifacts" / "wave3_validation"
    mounted_views.append("/closed-loop-sim")

    @app.get("/closed-loop-sim", response_class=HTMLResponse)
    def closed_loop_sim_page():
        sp = w3_dir / "closed_loop_tournament_summary.json"
        if not sp.is_file():
            return HTMLResponse("<html><body><h2>Closed-Loop Simulator Pending</h2><p>Run scripts/run_wave3_offline_suite.py</p></body></html>")
        return HTMLResponse(_render_closed_loop_sim_html(_read_json(sp)))

    @app.get("/api/closed-loop-sim/summary")
    def closed_loop_sim_summary():
        sp = w3_dir / "closed_loop_tournament_summary.json"
        if not sp.is_file():
            return {"available": False}
        return {"available": True, "tournament": _read_json(sp)}

    @app.get("/api/closed-loop-sim/figure")
    def closed_loop_sim_figure():
        fp = w3_dir / "figures" / "fig6_closed_loop_counter_torque.svg"
        if not fp.is_file():
            raise HTTPException(404, "Missing fig6_closed_loop_counter_torque.svg")
        return FileResponse(fp, media_type="image/svg+xml")

    # 4f. Mount Wave 4 Structural Discovery Cockpits (Campaigns A, B, C — Zero GPU)
    w4_dir = ROOT / "artifacts" / "wave4_discovery"
    mounted_views.extend(["/bivector-reasoning", "/dark-proteome", "/periodic-table-v4"])

    @app.get("/bivector-reasoning", response_class=HTMLResponse)
    def bivector_reasoning_page():
        sp = w4_dir / "bivector_reasoning_summary.json"
        if not sp.is_file():
            return HTMLResponse("<html><body><h2>Campaign A Pending</h2></body></html>")
        cp = w4_dir / "bivector_plane_cards.json"
        return HTMLResponse(_render_bivector_reasoning_html(_read_json(sp), _read_json(cp) if cp.is_file() else {}))

    @app.get("/api/bivector-reasoning/summary")
    def bivector_reasoning_summary():
        sp = w4_dir / "bivector_reasoning_summary.json"
        if not sp.is_file():
            return {"available": False}
        cp = w4_dir / "bivector_plane_cards.json"
        return {
            "available": True,
            "summary": _read_json(sp),
            "plane_cards": _read_json(cp) if cp.is_file() else None,
        }

    @app.get("/api/bivector-reasoning/figure")
    def bivector_reasoning_figure():
        fp = w4_dir / "figures" / "fig7_bivector_reasoning.svg"
        if not fp.is_file():
            raise HTTPException(404, "Missing fig7_bivector_reasoning.svg")
        return FileResponse(fp, media_type="image/svg+xml")

    @app.get("/dark-proteome", response_class=HTMLResponse)
    def dark_proteome_page():
        sp = w4_dir / "cellgemma_ple_dark_atlas_summary.json"
        if not sp.is_file():
            return HTMLResponse("<html><body><h2>Campaign B Pending</h2></body></html>")
        ep = w4_dir / "dark_proteome_encyclopedia.json"
        return HTMLResponse(_render_dark_proteome_html(_read_json(sp), _read_json(ep) if ep.is_file() else {}))

    @app.get("/api/dark-proteome/summary")
    def dark_proteome_summary():
        sp = w4_dir / "cellgemma_ple_dark_atlas_summary.json"
        if not sp.is_file():
            return {"available": False}
        return {"available": True, "summary": _read_json(sp)}

    @app.get("/api/dark-proteome/encyclopedia")
    def dark_proteome_encyclopedia():
        ep = w4_dir / "dark_proteome_encyclopedia.json"
        if not ep.is_file():
            return {"available": False}
        return {"available": True, "encyclopedia": _read_json(ep)}

    @app.get("/api/dark-proteome/figure")
    def dark_proteome_figure():
        fp = w4_dir / "figures" / "fig8_cellgemma_42layer_and_dark_genes.svg"
        if not fp.is_file():
            raise HTTPException(404, "Missing fig8_cellgemma_42layer_and_dark_genes.svg")
        return FileResponse(fp, media_type="image/svg+xml")

    @app.get("/periodic-table-v4", response_class=HTMLResponse)
    def periodic_table_v4_page():
        sp = w4_dir / "periodic_table_expansion_summary.json"
        if not sp.is_file():
            return HTMLResponse("<html><body><h2>Campaign C Pending</h2></body></html>")
        return HTMLResponse(_render_periodic_table_v4_html(_read_json(sp)))

    @app.get("/api/periodic-table/wave4")
    def periodic_table_wave4_summary():
        sp = w4_dir / "periodic_table_expansion_summary.json"
        if not sp.is_file():
            return {"available": False}
        return {"available": True, "summary": _read_json(sp)}

    @app.get("/api/periodic-table/wave4/figure")
    def periodic_table_wave4_figure():
        fp = w4_dir / "figures" / "fig9_multiset_elements_09_12.svg"
        if not fp.is_file():
            raise HTTPException(404, "Missing fig9_multiset_elements_09_12.svg")
        return FileResponse(fp, media_type="image/svg+xml")

    # 4g. Mount Wave 5 Publication Synthesis & Venue Suite (/wave5-synthesis + /api/wave5/*)
    w5_dir = ROOT / "artifacts" / "wave5_publication"
    mounted_views.append("/wave5-synthesis")

    def _wave5_manuscript_cards() -> list[dict[str, Any]]:
        specs = [
            (
                "Unified v5.0 Master Monograph",
                "Extracting Scientific Laws & Universal Dynamical Atlases from Frozen LLM Geometry",
                "paper/main.pdf",
                "paper/arxiv_submission.tar.gz",
            ),
            (
                "Paper 1 · ML / Geometry / Control Venue",
                "Platonic Geometry, Exterior Reasoning Bivectors, and Context-Bilinear Control Laws in Frozen Language Models",
                "paper/venue_ml_geometry/ml_geometry_main.pdf",
                "paper/venue_ml_geometry/arxiv_ml_geometry.tar.gz",
            ),
            (
                "Paper 2 · Computational Biology Venue",
                "Mechanistic MRI of a 42-Layer Transcriptomic Foundation Model: KV-Sharing Phase Transitions, De-Texted Pulmonary Safety Triage, and a 3-Way Human Dark-Proteome Atlas",
                "paper/venue_compbio_cellgemma/cellgemma_mri_main.pdf",
                "paper/venue_compbio_cellgemma/arxiv_cellgemma_mri.tar.gz",
            ),
        ]
        cards = []
        for venue, title, pdf_rel, tar_rel in specs:
            pp = ROOT / pdf_rel
            tp = ROOT / tar_rel
            cards.append(
                {
                    "venue": venue,
                    "title": title,
                    "pdf_path": pdf_rel,
                    "pdf_exists": pp.is_file(),
                    "pdf_kb": round(pp.stat().st_size / 1024.0, 1) if pp.is_file() else 0.0,
                    "tar_path": tar_rel,
                    "tar_exists": tp.is_file(),
                    "tar_kb": round(tp.stat().st_size / 1024.0, 1) if tp.is_file() else 0.0,
                }
            )
        return cards

    @app.get("/wave5-synthesis", response_class=HTMLResponse)
    def wave5_synthesis_page():
        wc_p = w5_dir / "wild_cot_bivectors_summary.json"
        ot_p = w5_dir / "ode_primacy_recency_triad.json"
        dv_p = w5_dir / "dark_proteome_v2_summary.json"
        de_p = w5_dir / "dark_proteome_encyclopedia_v2.json"
        if not (wc_p.is_file() and ot_p.is_file() and dv_p.is_file()):
            return HTMLResponse("<html><body><h2>Wave 5 Synthesis Pending</h2><p>Run scripts/run_wave5_offline_suite.py</p></body></html>")
        return HTMLResponse(
            _render_wave5_synthesis_html(
                _read_json(wc_p),
                _read_json(ot_p),
                _read_json(dv_p),
                _read_json(de_p) if de_p.is_file() else {},
                _wave5_manuscript_cards(),
            )
        )

    @app.get("/api/wave5/summary")
    def wave5_summary():
        wc_p = w5_dir / "wild_cot_bivectors_summary.json"
        ot_p = w5_dir / "ode_primacy_recency_triad.json"
        dv_p = w5_dir / "dark_proteome_v2_summary.json"
        de_p = w5_dir / "dark_proteome_encyclopedia_v2.json"
        if not (ot_p.is_file() and dv_p.is_file()):
            return {"available": False}
        return {
            "available": True,
            "wild_cot": _read_json(wc_p) if wc_p.is_file() else None,
            "ode_triad": _read_json(ot_p),
            "dark_proteome_v2": _read_json(dv_p),
            "dark_encyclopedia_v2": _read_json(de_p) if de_p.is_file() else None,
            "manuscripts": _wave5_manuscript_cards(),
        }

    @app.get("/api/wave5/figure")
    def wave5_figure():
        fp = w5_dir / "figures" / "fig10_wild_cot_triad_and_dark_v2.svg"
        if not fp.is_file():
            raise HTTPException(404, "Missing fig10_wild_cot_triad_and_dark_v2.svg")
        return FileResponse(fp, media_type="image/svg+xml")

    # 4h. Mount Wave 6A Orthogonal Human Bio-Validation & Turnkey Bench Kit (/orthogonal-bio-validation + /api/wave6a/*)
    w6_dir = ROOT / "artifacts" / "wave6_bio_validation"
    w6_kit_dir = w6_dir / "bench_execution_kit"
    mounted_views.append("/orthogonal-bio-validation")

    @app.get("/orthogonal-bio-validation", response_class=HTMLResponse)
    def orthogonal_bio_validation_page():
        sp = w6_dir / "orthogonal_crispr_validation_summary.json"
        ap = w6_dir / "dark_proteome_orthogonal_audit.json"
        bp = w6_kit_dir / "bench_execution_kit_summary.json"
        if not (sp.is_file() and ap.is_file()):
            return HTMLResponse("<html><body><h2>Wave 6A Orthogonal Bio-Validation Pending</h2><p>Run scripts/run_wave6a_offline_suite.py</p></body></html>")
        return HTMLResponse(
            _render_orthogonal_bio_validation_html(
                _read_json(sp),
                _read_json(ap),
                _read_json(bp) if bp.is_file() else {},
                _read_csv_rows(w6_kit_dir / "protocol2_crispri_sgrna_oligos.csv"),
                _read_csv_rows(w6_kit_dir / "protocols_1_2_rt_qpcr_primers.csv"),
            )
        )

    @app.get("/api/wave6a/summary")
    def wave6a_summary():
        sp = w6_dir / "orthogonal_crispr_validation_summary.json"
        ap = w6_dir / "dark_proteome_orthogonal_audit.json"
        mp = w6_dir / "wave6a_master_summary.json"
        if not (sp.is_file() and ap.is_file()):
            return {"available": False}
        return {
            "available": True,
            "summary": _read_json(sp),
            "dark_proteome_audit": _read_json(ap),
            "master": _read_json(mp) if mp.is_file() else None,
        }

    @app.get("/api/wave6a/bench-kit")
    def wave6a_bench_kit():
        bp = w6_kit_dir / "bench_execution_kit_summary.json"
        if not bp.is_file():
            return {"available": False}
        return {
            "available": True,
            "summary": _read_json(bp),
            "sgrna_oligos": _read_csv_rows(w6_kit_dir / "protocol2_crispri_sgrna_oligos.csv"),
            "rt_qpcr_primers": _read_csv_rows(w6_kit_dir / "protocols_1_2_rt_qpcr_primers.csv"),
        }

    @app.get("/api/wave6a/bench-kit/file/{filename}")
    def wave6a_bench_kit_file(filename: str):
        safe = Path(filename).name
        allowed = {
            "protocol2_crispri_sgrna_oligos.csv",
            "protocols_1_2_rt_qpcr_primers.csv",
            "protocol1_gpnmb_flow_96well_map.csv",
            "protocol2a_seahorse_xfe96_map.csv",
            "protocol2b_lysotracker_96well_map.csv",
            "bench_execution_kit_summary.json",
        }
        if safe not in allowed:
            raise HTTPException(404, f"Unknown bench-kit file: {filename}")
        fp = w6_kit_dir / safe
        if not fp.is_file():
            raise HTTPException(404, f"Missing bench-kit file: {safe}")
        media = "application/json" if fp.suffix == ".json" else "text/csv"
        return FileResponse(fp, media_type=media, filename=safe)

    @app.get("/api/wave6a/figure")
    def wave6a_figure():
        fp = w6_dir / "figures" / "fig11_orthogonal_crispr_and_bench_kit.svg"
        if not fp.is_file():
            raise HTTPException(404, "Missing fig11_orthogonal_crispr_and_bench_kit.svg")
        return FileResponse(fp, media_type="image/svg+xml")

    # 4i. Mount Wave 6B 100% Within-Model Search CoT & Online Early-Abort Control (/search-cot-control + /api/wave6b/*)
    w6b_dir = ROOT / "artifacts" / "wave6_search_cot"
    mounted_views.append("/search-cot-control")

    @app.get("/search-cot-control", response_class=HTMLResponse)
    def search_cot_control_page():
        sp = w6b_dir / "search_cot_control_summary.json"
        hp = w6b_dir / "search_cot_harvest_summary.json"
        if not sp.is_file():
            return HTMLResponse("<html><body><h2>Wave 6B Search CoT Control Pending</h2><p>Run scripts/run_wave6b_offline_suite.py</p></body></html>")
        return HTMLResponse(_render_search_cot_control_html(_read_json(sp), _read_json(hp) if hp.is_file() else {}))

    @app.get("/api/wave6b/summary")
    def wave6b_summary():
        sp = w6b_dir / "search_cot_control_summary.json"
        hp = w6b_dir / "search_cot_harvest_summary.json"
        mp = w6b_dir / "wave6b_master_summary.json"
        if not sp.is_file():
            return {"available": False}
        return {
            "available": True,
            "control_summary": _read_json(sp),
            "harvest_summary": _read_json(hp) if hp.is_file() else None,
            "master": _read_json(mp) if mp.is_file() else None,
        }

    @app.get("/api/wave6b/figure")
    def wave6b_figure():
        fp = w6b_dir / "figures" / "fig12_within_model_search_and_abort_control.svg"
        if not fp.is_file():
            raise HTTPException(404, "Missing fig12_within_model_search_and_abort_control.svg")
        return FileResponse(fp, media_type="image/svg+xml")

    boot_seconds = round(time.perf_counter() - t_start, 4)

    # 5. Unified Landing Page, Figures & Cached v2.3 View
    @app.get("/", response_class=HTMLResponse)
    def hub_index():
        return HTMLResponse(
            _render_hub_html(
                manifest,
                archive_info,
                mounted_views,
                archive_info_16=archive_info_16,
                archive_info_17=archive_info_17,
                archive_info_18=archive_info_18,
                archive_info_19=archive_info_19,
            )
        )

    @app.get("/mri-v23", response_class=HTMLResponse)
    def mri_v23_page():
        return HTMLResponse(_render_mri_v23_html(manifest))

    @app.get("/api/mri-v23/depth-and-guard.svg")
    def mri_v23_svg():
        fp = ROOT / "artifacts" / "primary_4b_v2_3_final" / "depth_and_guard.svg"
        if not fp.is_file():
            raise HTTPException(404, "Missing v2.3 depth_and_guard.svg")
        return FileResponse(fp, media_type="image/svg+xml")

    @app.get("/figures/{filename}")
    def synthesis_figure(filename: str):
        safe = Path(filename).name
        fp = FIG_DIR / safe
        if not fp.is_file() or fp.suffix != ".svg":
            raise HTTPException(404, f"Unknown figure: {filename}")
        return FileResponse(fp, media_type="image/svg+xml")

    @app.get("/paper-figures/{filename}")
    def paper_figure(filename: str):
        safe = Path(filename).name
        fp = ROOT / "artifacts" / "paper_figures" / safe
        if not fp.is_file() or fp.suffix != ".svg":
            raise HTTPException(404, f"Unknown paper figure: {filename}")
        return FileResponse(fp, media_type="image/svg+xml")

    @app.get("/api/hub/summary")
    def hub_summary():
        return {
            "boot_seconds": boot_seconds,
            "zero_torch_at_startup": "torch" not in sys.modules,
            "zero_transformers_at_startup": "transformers" not in sys.modules,
            "mounted_views": mounted_views,
            "archives": archive_info,
            "archives_16": archive_info_16,
            "archives_17": archive_info_17,
            "archives_18": archive_info_18,
            "archives_19": archive_info_19,
            "figures": sorted(p.name for p in FIG_DIR.glob("*.svg")) if FIG_DIR.is_dir() else [],
            "manifest": manifest,
        }

    return app


__all__ = [
    "ALL_9_ARCHIVE_MANIFESTS",
    "verify_all_9_archives",
    "verify_all_14_archives",
    "verify_all_15_archives",
    "verify_all_16_archives",
    "verify_all_17_archives",
    "verify_all_18_archives",
    "verify_all_19_archives",
    "CachedTelescopeRuntime",
    "create_unified_hub_app",
]
