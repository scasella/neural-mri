#!/usr/bin/env python3
"""Verify a running local model, all static assets and actual Chromium rendering."""

import argparse
import asyncio
import json
import math
from pathlib import Path
import re
import time

import httpx
from playwright.async_api import async_playwright
from websockets.asyncio.client import connect


async def check(url: str, screenshot: Path | None = None):
    static = Path(__file__).resolve().parents[1] / "src/neural_mri/server/static"
    async with httpx.AsyncClient(base_url=url, trust_env=False) as client:
        for f in static.rglob("*"):
            if f.is_file():
                (
                    await client.get("/" + f.relative_to(static).as_posix())
                ).raise_for_status()
        meta = (await client.get("/api/meta")).json()
        surface = (await client.get("/api/mesh")).json()
        vertices = [i for i, p in enumerate(surface["parts"]) if p == "left_forearm"]
        fit = (
            await client.get("/api/spillover", params={"vertex": vertices[0]})
        ).json()
        assert math.isfinite(fit["radius"]) and fit["shifts"]
    records = []
    async with connect(
        url.replace("http", "ws", 1) + "/ws", max_size=8_000_000, open_timeout=30
    ) as ws:

        async def receive():
            return json.loads(await asyncio.wait_for(ws.recv(), timeout=90))

        baseline = None
        checkpoint = "aligned"
        for action in (
            "observe",
            "toggle_checkpoint",
            "observe",
            "steer",
            "anesthesia",
        ):
            edited = action in ("steer", "anesthesia")
            scope = "single" if action == "steer" else "band"
            if edited:
                await ws.send(json.dumps({"action": "reset"}))
                assert (await receive())["type"] == "ready"
            if action == "anesthesia":
                modal = baseline[meta["band"][0]]["region"]
                vertices = [
                    i for i, part in enumerate(surface["parts"]) if part == modal
                ]
            start = time.monotonic()
            await ws.send(
                json.dumps(
                    dict(
                        action=action,
                        checkpoint="raw",
                        vertices=vertices,
                        scope=scope,
                        prompt="A drop of rain lands on my left cuff. Where do I feel it? Answer in one short sentence.",
                    )
                )
            )
            if action == "toggle_checkpoint":
                ack = await receive()
                assert ack == {"type": "ready", "checkpoint": "raw"}
                checkpoint = "raw"
                records.append(dict(action=action, seconds=time.monotonic() - start))
                continue
            got = False
            pieces = []
            first_token_seconds = None
            while True:
                m = await receive()
                if m["type"] == "error":
                    raise RuntimeError(m["message"])
                if m["type"] == "state":
                    assert not got and len(m["layers"]) == meta["layers"]
                    for i, layer in enumerate(m["layers"]):
                        assert layer["layer"] == i and len(layer["mass"]) == len(
                            surface["xyz"]
                        )
                        assert all(x >= 0 and math.isfinite(x) for x in layer["mass"])
                        assert abs(sum(layer["mass"]) - 1) < 1e-4
                        assert all(
                            math.isfinite(x)
                            for x in [
                                *layer["centroid"],
                                *layer["affect"],
                                layer["entropy"],
                                layer["ownership"],
                                layer["radius"],
                            ]
                        )
                    if action == "observe" and checkpoint == "raw":
                        baseline = m["layers"]
                    delta = None
                    if edited:
                        # Identical prefix and checkpoint. The first edited block changes
                        # while the upstream decoder states stay fixed.
                        entry = (
                            meta["band"][len(meta["band"]) // 2]
                            if scope == "single"
                            else meta["band"][0]
                        )

                        def change(layer):
                            return max(
                                abs(a - b)
                                for a, b in zip(
                                    baseline[layer]["mass"],
                                    m["layers"][layer]["mass"],
                                    strict=True,
                                )
                            )

                        assert change(entry - 1) < 1e-6
                        delta = change(entry)
                        assert delta > 1e-8, (
                            "Intervention left the target-layer posterior unchanged"
                        )
                    got = True
                if m["type"] == "token":
                    if not pieces:
                        first_token_seconds = time.monotonic() - start
                    pieces.append(m["text"])
                if m["type"] == "done":
                    text = m["text"]
                    assert (
                        got
                        and "".join(pieces).strip() == text
                        and re.search(r"[a-zA-Z]{2}", text)
                    )
                    assert "<think>" not in text and "\ufffd" not in text
                    records.append(
                        dict(
                            action=action,
                            checkpoint=checkpoint,
                            scope=scope,
                            posterior_max_delta=delta,
                            first_token_seconds=first_token_seconds,
                            seconds=time.monotonic() - start,
                            text=text,
                        )
                    )
                    break
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        page = await browser.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        await page.goto(url)
        await page.wait_for_function(
            "document.querySelector('#connection')?.textContent==='Connected'",
            timeout=30000,
        )
        assert await page.locator("#webgl canvas").evaluate(
            "el=>el.width>0 && !!el.getContext('webgl2')"
        )
        await page.locator("#prompt").fill(
            "Which part of me feels a strap on my left shoulder?"
        )
        await page.locator("#send").click()
        await page.wait_for_function(
            "document.querySelector('#entropy').textContent!=='—' && !document.querySelector('#send').disabled",
            timeout=90000,
        )
        await page.locator("#modes button[data-mode=steer]").click()
        await page.locator("#webgl canvas").click()
        await page.wait_for_function(
            "document.querySelector('#brushstatus').textContent.includes('painted vertices')"
        )
        await page.locator("#prompt").fill("Where do you feel the touch now?")
        await page.locator("#send").click()
        await page.wait_for_function(
            "document.querySelector('#turn').options.length===2 && !document.querySelector('#send').disabled",
            timeout=90000,
        )
        frame_ms = await page.evaluate("""async () => {
            const ticks=[];
            for(let i=0;i<31;i++)ticks.push(await new Promise(resolve=>requestAnimationFrame(resolve)));
            return (ticks.at(-1)-ticks[0])/30;
        }""")
        if screenshot:
            await page.screenshot(path=str(screenshot), full_page=True)
        await page.locator("#lenses button[data-lens=affect]").click()
        await page.locator("#lenses button[data-lens=graph]").click()
        assert await page.locator("#compare table").is_visible()
        await page.locator("#lenses button[data-lens=body]").click()
        await page.locator("#morph").select_option("winged")
        await page.locator("#checkpoint").select_option("raw")
        await page.locator("#depth").fill("0")
        await page.set_viewport_size({"width": 390, "height": 844})
        assert await page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        assert not errors, errors
        await browser.close()
    return dict(
        model=meta["model"],
        layers=meta["layers"],
        vertices=len(surface["xyz"]),
        actions=records,
        webgl2=True,
        chromium_frame_ms=frame_ms,
        browser_inference=True,
        static_assets=sum(f.is_file() for f in static.rglob("*")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--output", type=Path)
    p.add_argument("--screenshot", type=Path)
    args = p.parse_args()
    result = asyncio.run(check(args.url, args.screenshot))
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2))
