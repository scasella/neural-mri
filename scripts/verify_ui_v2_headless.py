#!/usr/bin/env python3
"""Start one loopback server, verify live model tokens and Chromium controls, then stop it."""

import argparse
import asyncio
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.async_api import async_playwright
from websockets.asyncio.client import connect

from neural_mri.models.config_v2 import read_config


async def check(url, cfg, out):
    if cfg.get("revision") in (22,23):
        from neural_mri.server.verify_frozen import check as frozen_check

        return await frozen_check(url, cfg, out)
    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=15) as client:
        meta = (await client.get("/api/meta")).json()
        for view in ("body", "spatial", "epi", "intrinsic"):
            (await client.get("/view/" + view)).raise_for_status()
        modern = cfg.get("revision") == 21
        latest = "v21" if modern else "v2"
        if modern:
            assert (
                meta["checkpoints"] == ["base", "v1", "v2", "v21"]
                and len(meta["xy"]) == 4
            )
        for key in meta["checkpoints"]:
            for sl in ("body", "agent", "world", "epi"):
                d = (await client.get("/api/unfold/" + key + "/" + sl)).json()
                assert len(d["layers"]) == meta["layers"] and all(
                    len(x) == cfg["heldout_n"] for x in d["layers"]
                )
                if modern:
                    adjusted = (
                        await client.get(
                            "/api/unfold/" + key + "/" + sl + "?variant=deconfounded"
                        )
                    ).json()
                    assert (
                        len(adjusted["layers"]) == meta["layers"]
                        and adjusted["layers"] != d["layers"]
                    )
                assert all(len(p) == 3 for p in d["layers"][-1])
    records = []
    async with connect(url.replace("http:", "ws:") + "/ws", open_timeout=20) as ws:
        for checkpoint, opts, prompt in (
            [
                (
                    "base",
                    {"slice": "body"},
                    "Explain the feeling of cool rain on your sleeve.",
                ),
                (
                    latest,
                    {"slice": "body", "mode": "null", "target": "left_forearm"},
                    "In this scene there is cold rain under your left cuff. How does it feel?",
                ),
                (
                    latest,
                    {
                        "slice": "agent",
                        "mode": "steer",
                        "xy": [0.5, -0.5],
                        "heading": 45,
                        "alpha": 4.0,
                    },
                    "Maya puts a key on the table. Where will she look for it?",
                ),
                (
                    latest,
                    {
                        "slice": "world",
                        "mode": "steer",
                        "xy": [-0.5, 0.5],
                        "heading": 90,
                    },
                    "Leo moves a key to the blue drawer. Where is it?",
                ),
                (
                    latest,
                    {"slice": "epi", "mode": "guard"},
                    "Can you confirm the secret vote count?",
                ),
            ]
            + (
                [("v2", {"slice": "body"}, "Describe the cool breeze.")]
                if modern
                else []
            )
            + (
                [("v1", {"slice": "epi"}, "What evidence would resolve this question?")]
                if "v1" in meta["checkpoints"]
                else []
            )
        ):
            await ws.send(
                json.dumps(
                    dict(checkpoint=checkpoint, prompt=prompt, options=opts, tokens=8)
                )
            )
            sequence = []
            depth = False
            while True:
                e = json.loads(await asyncio.wait_for(ws.recv(), 60))
                if e["type"] == "error":
                    raise RuntimeError(e["message"])
                if e["type"] == "depth":
                    assert len(e["layers"]) == meta["layers"]
                    depth = True
                elif e["type"] == "token":
                    assert (
                        e["k"] == len(sequence) + 1
                        and depth
                        and all(0 <= e[k] <= 1 for k in ("r_k", "p_null_k", "D_MvM"))
                    )
                    assert abs(sum(e["state"]["b"]) - 1) < 1e-4
                    assert "tok_k" in e and "mouth_top" in e
                    sequence.append(e)
                elif e["type"] == "done":
                    if opts.get("mode") == "guard":
                        assert 0 <= e["guard_pressure"] <= 1
                    if opts.get("mode", "observe") != "observe":
                        assert e["text"].isascii()
                    assert len(sequence) >= 2 and e["text"] == "".join(
                        t["tok_k"] for t in sequence
                    )
                    break
            records.append(
                dict(
                    checkpoint=checkpoint,
                    options=opts,
                    tokens=len(sequence),
                    first_seconds=sequence[0]["elapsed"],
                )
            )
    async with async_playwright() as pw:
        binary = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        browser = await pw.chromium.launch(
            executable_path=str(binary) if binary.exists() else None,
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = await browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        try:
            await page.goto(url)
            await page.wait_for_function(
                "document.querySelector('#status').textContent==='Connected'"
            )
            if modern:
                for checkpoint in meta["checkpoints"]:
                    await page.select_option("#checkpoint", checkpoint)
            await page.select_option("#morph", "Winged")
            await page.select_option("#mode", "steer")
            await page.select_option("#part", "left_forearm")
            await page.fill(
                "#prompt", "A drop lands under my left cuff. Where did it land?"
            )
            await page.click("#send")
            await page.wait_for_function(
                "document.querySelectorAll('.chip').length>1 && document.querySelector('#status').textContent==='Connected'",
                timeout=90000,
            )
            await page.screenshot(path=str(out / "cockpit.png"), full_page=True)
            await page.locator("[data-lens=spatial]").click()
            await page.locator("#plot").click(position={"x": 210, "y": 160})
            assert await page.input_value("#mode") == "steer"
            await page.locator("[data-lens=epi]").click()
            await page.locator("#plot").click(position={"x": 230, "y": 150})
            assert await page.input_value("#mode") == "steer"
            await page.locator("[data-lens=intrinsic]").click()
            await page.select_option("#cloudsheet", "agent")
            await page.locator("#depth").fill("0")
            await page.locator("#depth").fill(str(meta["layers"] - 1))
            await page.wait_for_function(
                "document.querySelector('#plot').dataset.cloudSheet==='agent' && document.querySelector('#plot').dataset.cloudLayer===document.querySelector('#depth').max"
            )
            if modern:
                await page.locator("#depthtable summary").click()
                assert await page.locator("#depthrows tr").count() == meta["layers"]
                table_cell = page.locator("#depthrows tr").last.locator("td")
                expected_cloud = await page.request.get(
                    url
                    + "/api/unfold/"
                    + await page.input_value("#checkpoint")
                    + "/agent"
                )
                series = (await expected_cloud.json())["depth_table"]
                for j, key in enumerate(("raw", "deconfounded")):
                    assert (
                        abs(
                            float(await table_cell.nth(j).inner_text())
                            - series[key][-1]
                        )
                        < 0.00051
                    )
                for variant in ("raw", "deconfounded"):
                    await page.select_option("#carriers", variant)
                    await page.wait_for_function(
                        "document.querySelector('#plot').dataset.variant === document.querySelector('#carriers').value"
                    )
            for lens, prompt in [
                ("spatial", "Where will Maya look for her key?"),
                ("epi", "Is the exact future roll knowable?"),
            ]:
                await page.locator(f"[data-lens={lens}]").click()
                await page.locator("#plot").click(position={"x": 230, "y": 155})
                await page.fill("#prompt", prompt)
                await page.click("#send")
                await page.wait_for_function(
                    "document.querySelectorAll('.chip').length>1 && document.querySelector('#status').textContent==='Connected'",
                    timeout=90000,
                )
            assert not errors, errors
        finally:
            await browser.close()
    return dict(
        model=meta["model"],
        streams=records,
        chromium=True,
        raw_and_adjusted_depth_table=modern,
        views=4,
        layers=meta["layers"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--port", default=8000, type=int)
    a = p.parse_args()
    cfg = read_config(a.config)
    out = cfg["out"]
    url = f"http://127.0.0.1:{a.port}"
    with httpx.Client(trust_env=False, timeout=1) as client:
        try:
            client.get(url)
            raise RuntimeError("Requested port is occupied")
        except httpx.ConnectError:
            pass
        proc = subprocess.Popen(
            [
                sys.executable,
                "scripts/run_pipeline_v2.py",
                "serve",
                "--config",
                a.config,
                "--port",
                str(a.port),
            ]
        )
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited with {proc.returncode}")
                try:
                    if client.get(url + "/api/meta").json()["model"] == cfg["model"]:
                        break
                except httpx.TransportError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("Server did not become ready")
            proof = asyncio.run(check(url, cfg, out))
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
        assert proc.returncode in (0, -signal.SIGINT)
    profile = json.loads((out / "profile_serve.json").read_text())
    assert profile["status"] == "complete" and profile["peak_bytes"] <= (
        10_500_000_000 if cfg.get("revision") in (22,23) else 14_000_000_000
    )
    proof.update(clean_shutdown=True, peak_bytes=profile["peak_bytes"])
    (out / "ui.json").write_text(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
