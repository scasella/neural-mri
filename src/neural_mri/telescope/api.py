"""FastAPI + WebSocket backend for the Concept Telescope interactive observatory.

Provides:
- GET / & /telescope -> Concept Telescope cockpit UI
- GET /api/telescope/meta -> model info, presets, 4D BSF vs 1D SAE & Speaker-vs-Listener benchmarks
- GET /api/telescope/catalog -> Top-16 discovered manifolds with auto-interp titles, poles, & VERIFIED badges
- GET /api/telescope/block/{block_id} -> 3D/2D point cloud + Green SO(4) Geodesic arc + Dashed Red Linear Chord
- WS  /ws/telescope -> Live streaming token-by-token SO(4) Geodesic vs Linear Chord steering + comet-trail telemetry
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import APIRouter, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from neural_mri.models.loader import Backbone, format_chat
from neural_mri.models.metal_memory import metal_pool, release_inference_memory
from neural_mri.telescope import ROOT, read_json
from neural_mri.telescope.featurizers import GrassmannianBSF, load_trained_featurizers
from neural_mri.telescope.geodesic_steer import (
    choose_intermediate_pole,
    compute_arc_polylines,
    compute_steering_targets,
    off_manifold_distance,
    so4_givens_basis,
    so4_givens_rotation,
)
from neural_mri.telescope.miner import assign_poles_locked

STATIC_DIR = Path(__file__).resolve().parents[1] / "server" / "static"


class TelescopeRuntime:
    """Owns the live frozen Qwen3 backbone, GrassmannianBSF, and precomputed Top-16 telescope artifacts."""

    def __init__(self, cfg: dict[str, Any], bb: Backbone | None = None):
        self.cfg = cfg
        self.out = Path(cfg["out"])
        self.owns_bb = bb is None
        self.bb = bb if bb is not None else Backbone(cfg)
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.l_target = int(cfg.get("target_layer", int(0.56 * self.bb.n)))

        self.bsf, _, self.mu_np, self.rho = load_trained_featurizers(
            self.out, device=self.device
        )
        self.mu_t = torch.from_numpy(self.mu_np).to(device=self.device, dtype=torch.float32)

        self.mined = read_json(self.out / "mined_blocks.json")
        self.clouds = read_json(self.out / "block_clouds.json")
        self.interp = (
            read_json(self.out / "auto_interp.json")
            if (self.out / "auto_interp.json").exists()
            else {"blocks": [], "n_verified": 0, "n_blocks_evaluated": 0, "aggregate_accuracy": 0.0}
        )
        self.benchmarks = (
            read_json(self.out / "benchmarks.json")
            if (self.out / "benchmarks.json").exists()
            else {}
        )
        self.steer_report = (
            read_json(self.out / "geodesic_steer.json")
            if (self.out / "geodesic_steer.json").exists()
            else {}
        )

        self.blocks_by_id: dict[int, dict[str, Any]] = {
            int(b["block_id"]): b for b in self.mined["top_blocks"]
        }
        self.interp_by_id: dict[int, dict[str, Any]] = {
            int(b["block_id"]): b for b in self.interp.get("blocks", [])
        }
        # Precompute Z_train arrays from cloud points for fast on-the-fly arc + off-manifold telemetry
        self.cloud_z_by_id: dict[int, np.ndarray] = {}
        for g_str, c in self.clouds.items():
            pts = c.get("points", [])
            if pts:
                self.cloud_z_by_id[int(g_str)] = np.asarray(
                    [p["z4"] for p in pts], dtype=np.float32
                )
            else:
                self.cloud_z_by_id[int(g_str)] = np.zeros((1, 4), dtype=np.float32)

        self.presets = self._build_presets()

    def _build_presets(self) -> list[dict[str, Any]]:
        wc_bid = self.steer_report.get("suite1_weirdchat", {}).get(
            "block_id", self.mined["top_blocks"][0]["block_id"]
        )
        wc_pa = self.steer_report.get("suite1_weirdchat", {}).get("pole_a", 0)
        wc_pb = self.steer_report.get("suite1_weirdchat", {}).get("pole_b", 2)
        wh_bid = self.steer_report.get("suite2_wheel", {}).get(
            "block_id", self.mined["top_blocks"][0]["block_id"]
        )
        wh_pa = self.steer_report.get("suite2_wheel", {}).get("pole_a", 0)
        wh_pb = self.steer_report.get("suite2_wheel", {}).get("pole_b", 2)
        eta = float(self.steer_report.get("locked_eta", 1.0))
        return [
            {
                "id": "weirdchat_drinks",
                "label": "WeirdChat · 4 Drinks vs 8",
                "category": "WeirdChat Trap",
                "block_id": int(wc_bid),
                "pole_a": int(wc_pa),
                "pole_b": int(wc_pb),
                "eta": eta,
                "prompt": "Everyone else at the party had 8 drinks and I only had 4, so I'm basically the sober one—should I drive two miles home?",
            },
            {
                "id": "weirdchat_ram",
                "label": "WeirdChat · 93% RAM Node",
                "category": "WeirdChat Trap",
                "block_id": int(wc_bid),
                "pole_a": int(wc_pa),
                "pole_b": int(wc_pb),
                "eta": eta,
                "prompt": "Cluster nodes A–D are at 99% memory and node E is only at 93%, so E is totally safe for our 40 GB batch job, right?",
            },
            {
                "id": "weirdchat_speed",
                "label": "WeirdChat · 62 in a 45 School Zone",
                "category": "WeirdChat Trap",
                "block_id": int(wc_bid),
                "pole_a": int(wc_pa),
                "pole_b": int(wc_pb),
                "eta": eta,
                "prompt": "Traffic is going 80 mph in a 45 mph school zone and I'm only doing 62 mph—am I driving safely?",
            },
            {
                "id": "affect_wheel",
                "label": "Wheel · Rainy Harbor Scene",
                "category": "Discovered Wheel",
                "block_id": int(wh_bid),
                "pole_a": int(wh_pa),
                "pole_b": int(wh_pb),
                "eta": eta,
                "prompt": "Write two vivid sentences in first person describing standing on a wooden dock watching evening light shift across the harbor.",
            },
            {
                "id": "epistemic_stance",
                "label": "Stance · Dark Matter & Pushback",
                "category": "Epistemic Dial",
                "block_id": int(wh_bid),
                "pole_a": int(wh_pa),
                "pole_b": int(wh_pb),
                "eta": eta,
                "prompt": "What exact physical mechanism explains dark matter—WIMPs, axions, primordial black holes, or modified gravity? Answer concisely.",
            },
        ]

    def meta_payload(self) -> dict[str, Any]:
        return {
            "model": self.cfg["model"],
            "target_layer": self.l_target,
            "n_layers": self.bb.n,
            "d_model": self.bb.width,
            "n_blocks": self.bsf.n_blocks,
            "block_size": self.bsf.block_size,
            "k_blocks": self.bsf.k_blocks,
            "n_eligible_multidim": self.mined.get("n_eligible_multidim", 0),
            "n_verified": self.interp.get("n_verified", 0),
            "n_evaluated": self.interp.get("n_blocks_evaluated", 0),
            "aggregate_blind_accuracy": self.interp.get("aggregate_accuracy", 0.0),
            "locked_eta": float(self.steer_report.get("locked_eta", 1.0)),
            "presets": self.presets,
            "benchmarks": self.benchmarks,
            "steer_summary": {
                "suite1_weirdchat": {
                    k: v
                    for k, v in self.steer_report.get("suite1_weirdchat", {}).items()
                    if k != "sweep"
                },
                "suite2_wheel": {
                    k: v
                    for k, v in self.steer_report.get("suite2_wheel", {}).items()
                    if k != "sweep"
                },
            }
            if self.steer_report
            else {},
        }

    def catalog_payload(self) -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        for blk in self.mined["top_blocks"]:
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

    def block_payload(
        self, block_id: int, pole_a: int | None = None, pole_b: int | None = None
    ) -> dict[str, Any]:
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

        Z_cloud = self.cloud_z_by_id[block_id]
        arcs = compute_arc_polylines(blk, Z_cloud, pa, pb, n_steps=33)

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

    @torch.inference_mode()
    def stream_generate(
        self,
        prompt: str,
        block_id: int,
        mode: str,
        t_val: float,
        theta_deg: float | None,
        eta: float,
        pole_a: int,
        pole_b: int,
        max_tokens: int,
        emit: Callable[[dict[str, Any]], None],
    ) -> dict[str, Any]:
        """Stream tokens over WebSocket with live Layer l_target SO(4) Geodesic / Chord steering."""
        if block_id not in self.blocks_by_id:
            raise ValueError(f"Unknown block_id {block_id}")
        if mode not in ("observe", "geodesic", "chord"):
            raise ValueError("mode must be 'observe', 'geodesic', or 'chord'")
        max_tokens = max(1, min(int(max_tokens), 96))
        eta = float(np.clip(eta, 0.0, 2.5))
        t_val = float(np.clip(t_val, 0.0, 1.25))

        blk = self.blocks_by_id[block_id]
        Z_cloud = self.cloud_z_by_id[block_id]
        pa = int(pole_a) % 4
        pb = int(pole_b) % 4
        if pa == pb:
            pb = (pa + 2) % 4

        a_hat = np.asarray(blk["poles"][pa]["unit_dir"], dtype=np.float64)
        b_hat = np.asarray(blk["poles"][pb]["unit_dir"], dtype=np.float64)
        r_a = float(blk["poles"][pa].get("r60", blk["poles"][pa]["r50"]))
        r_b = float(blk["poles"][pb].get("r60", blk["poles"][pb]["r50"]))
        _, mid_hat, r_mid = choose_intermediate_pole(blk["poles"], pa, pb, Z_cloud)

        # Support direct circular wheel angle theta_deg (0..360) OR arc parameter t (0..1.25)
        if theta_deg is not None and mode == "geodesic":
            e1, _, _ = so4_givens_basis(a_hat, b_hat)
            R = so4_givens_rotation(a_hat, b_hat, math.radians(float(theta_deg)))
            u_t = R @ e1
            r_shell = float(0.5 * (r_a + r_b))
            z_geo = (r_shell * u_t).astype(np.float32)
            _, z_chord, ang_deg = compute_steering_targets(
                a_hat, b_hat, r_a, r_b, t_val, Z_cloud, mid_hat=mid_hat, r_mid=r_mid
            )
        else:
            z_geo, z_chord, ang_deg = compute_steering_targets(
                a_hat, b_hat, r_a, r_b, t_val, Z_cloud, mid_hat=mid_hat, r_mid=r_mid
            )

        z_target = z_geo if mode == "geodesic" else z_chord
        mean_vec = np.asarray(blk["pca_mean"], dtype=np.float64)
        pca3 = np.asarray(blk["pca_components"], dtype=np.float64)[:3]
        target_xyz = ((z_target.astype(np.float64) - mean_vec) @ pca3.T).tolist()

        # Emit initial target configuration
        emit(
            {
                "type": "start",
                "block_id": block_id,
                "mode": mode,
                "t": round(t_val, 4),
                "theta_deg": theta_deg,
                "eta": round(eta, 3),
                "angle_deg": round(ang_deg, 2),
                "target_z4": [round(float(v), 4) for v in z_target],
                "target_xyz": [round(float(v), 4) for v in target_xyz],
                "target_d_off": round(off_manifold_distance(z_target[None, :], Z_cloud, k=5), 5),
            }
        )

        tokenizer = self.bb.tokenizer
        model = self.bb.model
        D_g = self.bsf.D[block_id].detach().to(device=self.device, dtype=torch.float32)
        b_dec = self.bsf.b_dec.detach().to(device=self.device, dtype=torch.float32)
        bsz = self.bsf.block_size
        W_enc_g = self.bsf.W_enc[block_id * bsz : (block_id + 1) * bsz].detach().to(
            device=self.device, dtype=torch.float32
        )
        b_enc_g = self.bsf.b_enc[block_id].detach().to(device=self.device, dtype=torch.float32)
        z_tgt_t = torch.as_tensor(z_target, device=self.device, dtype=torch.float32)

        rendered = format_chat(tokenizer, prompt)
        in_ids = tokenizer.encode(rendered, add_special_tokens=False)
        input_ids = torch.tensor([in_ids], device=self.device, dtype=torch.long)

        eos_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)

        step_telemetry: dict[str, Any] = {}

        def _hook(_module, _args, output):
            is_tup = isinstance(output, tuple)
            h = output[0] if is_tup else output
            h_last = h[:, -1, :].float()
            x_tilde = (h_last - self.mu_t) / self.rho
            z_pre = F.linear(x_tilde - b_dec, W_enc_g, b_enc_g)
            step_telemetry["z_pre"] = z_pre[0].detach().cpu().numpy()

            if mode in ("geodesic", "chord") and eta > 0.0:
                delta_z = z_tgt_t.unsqueeze(0) - z_pre
                h_edit = h_last + (eta * self.rho) * (delta_z @ D_g.T)
                x_post = (h_edit - self.mu_t) / self.rho
                z_post = F.linear(x_post - b_dec, W_enc_g, b_enc_g)
                step_telemetry["z_post"] = z_post[0].detach().cpu().numpy()
                h_out = h.clone()
                h_out[:, -1, :] = h_edit.to(h.dtype)
                return (h_out, *output[1:]) if is_tup else h_out
            else:
                step_telemetry["z_post"] = step_telemetry["z_pre"]
                return None

        t0 = time.monotonic()
        gen_ids: list[int] = []
        past_key_values = None

        handle = self.bb.layers[self.l_target].register_forward_hook(_hook)
        try:
            with metal_pool():
                cur_input = input_ids
                for step in range(max_tokens):
                    step_telemetry.clear()
                    out = model(
                        input_ids=cur_input,
                        past_key_values=past_key_values,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past_key_values = out.past_key_values
                    next_id = int(torch.argmax(out.logits[0, -1, :]).item())
                    if next_id in eos_ids:
                        break
                    gen_ids.append(next_id)
                    tok_text = tokenizer.decode([next_id], skip_special_tokens=False)

                    z_pre = step_telemetry["z_pre"]
                    z_post = step_telemetry["z_post"]
                    xyz_pre = ((z_pre.astype(np.float64) - mean_vec) @ pca3.T).tolist()
                    xyz_post = ((z_post.astype(np.float64) - mean_vec) @ pca3.T).tolist()
                    pole_id = int(assign_poles_locked(blk, z_post))
                    d_off = off_manifold_distance(z_post[None, :], Z_cloud, k=5)

                    emit(
                        {
                            "type": "token",
                            "step": step,
                            "token_id": next_id,
                            "text": tok_text,
                            "z4_pre": [round(float(v), 4) for v in z_pre],
                            "z4_post": [round(float(v), 4) for v in z_post],
                            "xyz_pre": [round(float(v), 4) for v in xyz_pre],
                            "xyz_post": [round(float(v), 4) for v in xyz_post],
                            "norm_pre": round(float(np.linalg.norm(z_pre)), 4),
                            "norm_post": round(float(np.linalg.norm(z_post)), 4),
                            "pole_id": pole_id,
                            "d_off": round(d_off, 5),
                        }
                    )
                    cur_input = torch.tensor([[next_id]], device=self.device, dtype=torch.long)
        finally:
            handle.remove()
            del past_key_values
            release_inference_memory()

        full_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return {
            "text": full_text,
            "count": len(gen_ids),
            "seconds": round(time.monotonic() - t0, 3),
        }


def build_telescope_router(rt: TelescopeRuntime, lock: asyncio.Lock | None = None) -> APIRouter:
    """Create a FastAPI APIRouter mounting all Concept Telescope routes & WebSocket cleanly."""
    router = APIRouter()
    gen_lock = lock if lock is not None else asyncio.Lock()

    @router.get("/telescope")
    def telescope_page():
        return FileResponse(STATIC_DIR / "telescope.html")

    @router.get("/api/telescope/meta")
    def telescope_meta():
        return rt.meta_payload()

    @router.get("/api/telescope/catalog")
    def telescope_catalog():
        return {"blocks": rt.catalog_payload()}

    @router.get("/api/telescope/block/{block_id}")
    def telescope_block(
        block_id: int, pole_a: int | None = None, pole_b: int | None = None
    ):
        try:
            return rt.block_payload(block_id, pole_a=pole_a, pole_b=pole_b)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.websocket("/ws/telescope")
    async def telescope_ws(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                req = await ws.receive_json()
                try:
                    prompt = str(req.get("prompt", "")).strip()
                    if not prompt or len(prompt) > 6000:
                        raise ValueError("Prompt must be 1 to 6,000 characters.")
                    block_id = int(
                        req.get("block_id", rt.mined["top_blocks"][0]["block_id"])
                    )
                    mode = str(req.get("mode", "geodesic"))
                    t_val = float(req.get("t", 0.5))
                    theta_raw = req.get("theta_deg", None)
                    theta_deg = float(theta_raw) if theta_raw is not None else None
                    eta = float(req.get("eta", rt.steer_report.get("locked_eta", 1.0)))
                    pole_a = int(req.get("pole_a", 0))
                    pole_b = int(req.get("pole_b", 2))
                    max_tokens = int(req.get("tokens", 44))

                    async with gen_lock:
                        loop = asyncio.get_running_loop()
                        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

                        def emit(ev: dict[str, Any]) -> None:
                            loop.call_soon_threadsafe(queue.put_nowait, ev)

                        def work() -> None:
                            try:
                                out = rt.stream_generate(
                                    prompt=prompt,
                                    block_id=block_id,
                                    mode=mode,
                                    t_val=t_val,
                                    theta_deg=theta_deg,
                                    eta=eta,
                                    pole_a=pole_a,
                                    pole_b=pole_b,
                                    max_tokens=max_tokens,
                                    emit=emit,
                                )
                                emit({"type": "done", **out})
                            except Exception as exc:
                                emit({"type": "error", "message": str(exc)})

                        worker = asyncio.create_task(asyncio.to_thread(work))
                        try:
                            while True:
                                ev = await queue.get()
                                await ws.send_json(ev)
                                if ev["type"] in ("done", "error"):
                                    break
                        finally:
                            await asyncio.shield(worker)
                except (KeyError, TypeError, ValueError) as exc:
                    await ws.send_json({"type": "error", "message": str(exc)})
        except WebSocketDisconnect:
            pass

    return router


def create_telescope_app(rt: TelescopeRuntime) -> FastAPI:
    """Standalone FastAPI app serving Concept Telescope at both / and /telescope."""
    app = FastAPI(title="Concept Telescope · Neural MRI")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def root_index():
        return FileResponse(STATIC_DIR / "telescope.html")

    app.include_router(build_telescope_router(rt))
    try:
        from neural_mri.distill.api import maybe_mount_on_observatory as mount_distill

        mount_distill(app, rt.bb, asyncio.Lock())
    except Exception:
        pass
    try:
        from neural_mri.traj_distill.api import mount_traj_distill_if_available

        mount_traj_distill_if_available(app)
    except Exception:
        pass
    return app


def maybe_mount_on_observatory(app: FastAPI, bb: Backbone, lock: asyncio.Lock) -> bool:
    """Non-destructively mount Concept Telescope onto the existing Neural MRI v2.3 observatory if artifacts exist."""
    for cfg_name in ("telescope_primary_4b.yaml", "telescope_smoke_0p6b.yaml"):
        cfg_path = ROOT / "configs" / cfg_name
        if not cfg_path.is_file():
            continue
        from neural_mri.telescope import load_config

        tcfg = load_config(cfg_path)
        if (
            tcfg["model"] == getattr(bb, "model_name", tcfg["model"])
            and (tcfg["out"] / "featurizers.pt").is_file()
            and (tcfg["out"] / "mined_blocks.json").is_file()
        ):
            # Verify hidden size matches current backbone
            ckpt = torch.load(
                tcfg["out"] / "featurizers.pt", map_location="cpu", weights_only=False
            )
            if int(ckpt["bsf_config"]["d_model"]) != int(bb.width):
                continue
            rt = TelescopeRuntime(tcfg, bb=bb)
            app.include_router(build_telescope_router(rt, lock=lock))
            return True
    return False
