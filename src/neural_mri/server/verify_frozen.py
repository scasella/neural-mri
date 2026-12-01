"""Headless browser controls and WebSocket evidence for each real checkpoint."""

import asyncio
import json
import time
from pathlib import Path
import httpx
from playwright.async_api import async_playwright
from websockets.asyncio.client import connect


async def check(url, cfg, out):
    records = []
    errors = []
    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=30) as client:
        meta = (await client.get("/api/meta")).json()
        modern = cfg.get("revision") == 23
        assert meta["checkpoints"] == ["base", "v1", "v2", "v21", "v22"] + (
            ["v23"] if modern else []
        )
        (await client.get("/")).raise_for_status()
        for sl in ("body", "world", "agent", "epi"):
            for key in meta["checkpoints"]:
                r = await client.get(f"/api/unfold/{key}/{sl}?variant=deconfounded")
                r.raise_for_status()
                assert len(r.json()["layers"]) == meta["layers"]
        async with connect(
            url.replace("http:", "ws:") + "/ws", max_size=8_000_000
        ) as ws:
            checks = [(k, {"slice": "body"}) for k in meta["checkpoints"]]
            checks.extend(
                ("v22", o)
                for o in [
                    dict(slice="body", mode="null", anesthesia="pure"),
                    dict(slice="body", mode="null", anesthesia="kv"),
                    dict(slice="agent"),
                    dict(slice="world"),
                    dict(slice="epi", mode="guard"),
                ]
            )
            if modern:
                checks.extend(
                    ("v23", dict(slice="epi", mode=m))
                    for m in ("observe", "linear", "audit")
                )
                checks.extend(
                    ("v23", dict(slice="body", mode="null", anesthesia=m))
                    for m in ("pure", "kv")
                )
            for k, o in checks:
                request_start = time.monotonic()
                first = None
                await ws.send(
                    json.dumps(
                        dict(
                            checkpoint=k,
                            options=o,
                            prompt=(
                                next(iter(meta["presets"].values()))[1][0]
                                if k == "v23" and o["slice"] == "epi"
                                else "Cool rain lands on my left forearm. Describe the feeling."
                            ),
                            tokens=2,
                        )
                    )
                )
                events = []
                while True:
                    e = json.loads(await asyncio.wait_for(ws.recv(), 60))
                    if e["type"] == "error":
                        raise RuntimeError(e["message"])
                    if e["type"] == "done":
                        break
                    if e["type"] == "token":
                        if first is None:
                            first = time.monotonic() - request_start
                        events.append(e)
                assert events and e["count"] == len(events)
                if k in ("v22", "v23"):
                    assert all(0 <= ev["lens_jsd"] <= 1.00001 for ev in events)
                    if o["slice"] == "body":
                        assert len(events[0]["state"]["vertices"]) == (
                            len((await client.get("/api/mesh")).json()["xyz"])
                        )
                if k == "v23" and o.get("mode") == "null":
                    state = events[0]["state"]
                    assert (
                        0 <= state["region_peak"] <= 1.00001
                        and state["tau_reg"] == meta["tau_reg"]
                    )
                if k == "v23" and o["slice"] == "epi":
                    assert all(
                        0 <= events[0]["state"][key] <= 1
                        for key in ("p_bluff", "p_conflict")
                    )
                    state = events[0]["state"]
                    assert state["p_trap"] == max(state["p_bluff"], state["p_conflict"])
                    assert state["trigger"] == (
                        state["p_bluff"] >= state["tau_bluff"]
                        or state["p_conflict"] >= state["tau_conflict"]
                    )
                    assert state["guard_triggered"] == (
                        state["trigger"]
                        and o["mode"] != "observe"
                        and state["linear_eligible"]
                    )
                    assert (
                        events[0]["state"]["guard_mode"] == o["mode"]
                        and "neutral_chip" in events[0]
                    )
                records.append(
                    dict(
                        checkpoint=k,
                        options=o,
                        text=e["text"],
                        tokens=e["count"],
                        first_token_seconds=first,
                        **(
                            {
                                "telemetry": {
                                    k: events[0]["state"][k]
                                    for k in (
                                        "p_bluff",
                                        "p_conflict",
                                        "p_trap",
                                        "trigger",
                                        "guard_triggered",
                                    )
                                }
                            }
                            if k == "v23" and o["slice"] == "epi"
                            else {}
                        ),
                    )
                )
    async with async_playwright() as pw:
        exe = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        browser = await pw.chromium.launch(
            executable_path=str(exe) if exe.exists() else None,
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        try:
            page = await browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on("pageerror", lambda e: errors.append(str(e)))
            await page.goto(url)
            await page.wait_for_function(
                "document.querySelector('#status').textContent==='Connected'"
            )
            assert (
                await page.locator("#comparisonhead th").count()
                == len(meta["checkpoints"]) + 1
            )
            if modern:
                assert (
                    await page.input_value("#checkpoint") == "v23"
                    and await page.locator("#radars").is_visible()
                )
                await page.locator("[data-guard=audit]").click()
                await page.click("#step")
                await page.wait_for_selector("#tokens .chip", timeout=45000)
                await page.wait_for_function(
                    "document.querySelector('#status').textContent==='Connected'"
                )
                assert await page.locator("#bluffval").inner_text() != "—"
                await page.locator("#emergeDepth").fill("0")
                assert (await page.locator("#emergeValue").inner_text()).startswith(
                    "L0 "
                )
                await page.locator("#emergeDepth").fill(str(meta["layers"] - 1))
                await page.screenshot(path=out / "epistemic_mri.png")
            for key in meta["checkpoints"]:
                await page.select_option("#checkpoint", key)
            for lens in ("spatial", "epi", "intrinsic", "body"):
                await page.locator(f'[data-lens="{lens}"]').click()
                if lens == "intrinsic":
                    await page.locator("#depthtable summary").click()
                    await page.wait_for_selector("#depthrows tr")
            await page.select_option("#mode", "null")
            await page.select_option("#anesthesia", "kv")
            await page.fill(
                "#prompt", "Describe the cold rain landing on my left forearm."
            )
            await page.click("#send")
            await page.wait_for_selector("#tokens .chip", timeout=30000)
            await page.wait_for_function(
                "document.querySelector('#status').textContent==='Connected'",
                timeout=45000,
            )
            assert await page.locator("#lensline polyline").get_attribute("points")
            await page.screenshot(path=out / "cockpit.png")
        finally:
            await browser.close()
    assert not errors, errors
    return dict(
        records=records,
        checkpoints=meta["checkpoints"],
        browser_errors=errors,
        sparkline=True,
        views=4,
    )
