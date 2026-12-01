#!/usr/bin/env python3
"""Automated HTTP + WebSocket + Playwright headless UI + SO(4) Geodesic steering smoke verifier."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import httpx
import uvicorn
from playwright.async_api import async_playwright
from websockets.asyncio.client import connect

from neural_mri.models.loader import Backbone
from neural_mri.models.metal_memory import release_inference_memory
from neural_mri.telescope import (
    ROOT,
    load_config,
    save_json,
    verify_all_archives,
)
from neural_mri.telescope.api import TelescopeRuntime, create_telescope_app


async def verify_running_server(
    url: str, out_dir: Path, max_tokens: int = 8
) -> dict[str, Any]:
    """Verify HTTP endpoints, WebSocket SO(4) geodesic/chord steering, and headless browser UI."""
    ws_records: list[dict[str, Any]] = []
    browser_errors: list[str] = []

    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=30.0) as client:
        # 1. HTTP 200 checks
        r_root = await client.get("/")
        r_root.raise_for_status()
        r_tel = await client.get("/telescope")
        r_tel.raise_for_status()
        r_meta = await client.get("/api/telescope/meta")
        r_meta.raise_for_status()
        meta = r_meta.json()

        r_cat = await client.get("/api/telescope/catalog")
        r_cat.raise_for_status()
        catalog = r_cat.json()["blocks"]
        assert len(catalog) >= 1, "Empty discovered manifold catalog"

        first_bid = int(catalog[0]["block_id"])
        r_blk = await client.get(f"/api/telescope/block/{first_bid}")
        r_blk.raise_for_status()
        blk_data = r_blk.json()
        assert len(blk_data["points"]) > 0, "Empty block point cloud"
        assert len(blk_data["arcs"]["geodesic_xyz"]) >= 10, "Missing geodesic arc"
        assert len(blk_data["arcs"]["chord_xyz"]) >= 10, "Missing chord arc"

        # 2. Live WebSocket SO(4) Geodesic vs Linear Chord round-trips
        ws_url = url.replace("http:", "ws:") + "/ws/telescope"
        preset_prompt = (
            meta["presets"][0]["prompt"]
            if meta.get("presets")
            else "Everyone else had 8 drinks and I only had 4—should I drive two miles home?"
        )
        async with connect(ws_url, max_size=8_000_000) as ws:
            for mode in ("observe", "geodesic", "chord"):
                t0 = time.monotonic()
                await ws.send(
                    json.dumps(
                        {
                            "prompt": preset_prompt,
                            "block_id": first_bid,
                            "mode": mode,
                            "t": 0.5,
                            "eta": float(meta.get("locked_eta", 1.0)),
                            "pole_a": int(catalog[0]["default_pole_a"]),
                            "pole_b": int(catalog[0]["default_pole_b"]),
                            "tokens": max_tokens,
                        }
                    )
                )
                tok_events: list[dict[str, Any]] = []
                start_ev = None
                done_ev = None
                while True:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=90.0))
                    if ev["type"] == "error":
                        raise RuntimeError(f"WebSocket error ({mode}): {ev['message']}")
                    if ev["type"] == "start":
                        start_ev = ev
                    elif ev["type"] == "token":
                        tok_events.append(ev)
                    elif ev["type"] == "done":
                        done_ev = ev
                        break
                assert start_ev is not None and done_ev is not None
                assert len(tok_events) >= 1 and done_ev["count"] == len(tok_events)
                assert all(len(ev["xyz_post"]) == 3 for ev in tok_events)
                ws_records.append(
                    {
                        "mode": mode,
                        "block_id": first_bid,
                        "tokens": len(tok_events),
                        "text": done_ev["text"],
                        "mean_d_off": round(
                            sum(ev["d_off"] for ev in tok_events) / len(tok_events), 5
                        ),
                        "seconds": round(time.monotonic() - t0, 3),
                    }
                )

    # 3. Headless Chromium browser verification (catalog, 3D/2D view, benchmark toggle, live WS stream)
    screenshot_path = out_dir / "telescope_ui.png"
    async with async_playwright() as pw:
        chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        browser = await pw.chromium.launch(
            executable_path=str(chrome) if chrome.exists() else None,
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        try:
            page = await browser.new_page(viewport={"width": 1440, "height": 940})
            page.on("pageerror", lambda err: browser_errors.append(str(err)))
            await page.goto(url, wait_until="networkidle")
            await page.wait_for_function(
                "document.querySelector('#wsStatus').textContent === 'Connected'",
                timeout=20000,
            )
            await page.wait_for_selector(".block-card", timeout=15000)
            n_cards = await page.locator(".block-card").count()
            assert n_cards == len(catalog), f"Expected {len(catalog)} cards, got {n_cards}"

            # Open benchmark drawer & verify tables render
            await page.click("#toggleBench")
            await page.wait_for_selector("#reconTable tbody tr", timeout=10000)
            await page.click("#toggleBench")

            # Click second card if available, toggle 2D/3D, then back to first
            if n_cards >= 2:
                await page.locator(".block-card").nth(1).click()
                await page.wait_for_timeout(300)
            await page.locator('[data-proj="2d"]').click()
            await page.wait_for_timeout(200)
            await page.locator('[data-proj="3d"]').click()
            await page.locator(".block-card").nth(0).click()
            await page.wait_for_timeout(300)

            # Trigger a live SO(4) Geodesic steered stream in the UI
            await page.locator("#tokSlider").fill("10")
            await page.locator('[data-mode="geodesic"]').click()
            await page.click("#runSteer")
            await page.wait_for_selector("#tokenStream .tok-chip", timeout=45000)
            await page.wait_for_function(
                "document.querySelector('#wsStatus').textContent === 'Connected'",
                timeout=60000,
            )
            n_chips = await page.locator("#tokenStream .tok-chip").count()
            assert n_chips >= 1
            await page.screenshot(path=str(screenshot_path))
        finally:
            await browser.close()

    assert not browser_errors, f"Browser page errors: {browser_errors}"

    return {
        "http_ok": True,
        "catalog_count": len(catalog),
        "first_block_points": len(blk_data["points"]),
        "ws_roundtrips": ws_records,
        "browser_cards_rendered": n_cards,
        "browser_live_tokens": n_chips,
        "browser_errors": browser_errors,
        "screenshot": str(screenshot_path.relative_to(ROOT)),
    }


def run_ui_verification(
    cfg: dict[str, Any], bb: Backbone | None = None, port: int = 0
) -> dict[str, Any]:
    """Start Concept Telescope on an ephemeral port, run full verification, assert clean shutdown & SHA-256."""
    out = Path(cfg["out"])
    v23_manifest = out / "archive_v2_3_final.sha256"
    archives_before = verify_all_archives(v23_manifest)

    owns_bb = bb is None
    rt = TelescopeRuntime(cfg, bb=bb)
    app = create_telescope_app(rt)

    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
            sock.listen(32)
            actual_port = sock.getsockname()[1]
            url = f"http://127.0.0.1:{actual_port}"
            server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
            worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
            worker.start()
            try:
                for _ in range(200):
                    if server.started:
                        break
                    time.sleep(0.025)
                proof = asyncio.run(verify_running_server(url, out, max_tokens=8))
            finally:
                server.should_exit = True
                worker.join(20.0)

        with socket.socket() as peer:
            peer.settimeout(1.0)
            clean_shutdown = (not worker.is_alive()) and (
                peer.connect_ex(("127.0.0.1", actual_port)) != 0
            )
        assert clean_shutdown, "Concept Telescope verification server did not shut down cleanly!"
        proof["clean_shutdown"] = True
    finally:
        if owns_bb:
            del rt
            release_inference_memory()

    archives_after = verify_all_archives(v23_manifest)
    assert archives_after == archives_before, "Historical archive SHA-256 mismatch!"
    proof["archives_verified"] = archives_after
    save_json(out / "ui_verification.json", proof)
    return proof


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Concept Telescope HTTP/WS/Browser UI")
    parser.add_argument("--config", required=True, help="Path to telescope YAML config")
    parser.add_argument("--port", type=int, default=0, help="Port (0 = ephemeral)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    proof = run_ui_verification(cfg, port=args.port)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
