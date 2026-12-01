#!/usr/bin/env python3
"""Headless Playwright UI & API Verifier for /periodic-table Observatory Cockpit."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import uvicorn  # noqa: E402
from neural_mri.system_atlas import (  # noqa: E402
    load_config,
    save_json,
    verify_all_system_atlas_archives,
)
from neural_mri.system_atlas.api import create_system_atlas_app  # noqa: E402


def main() -> int:
    cfg = load_config(ROOT / "configs" / "system_atlas_primary.yaml")
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)

    port = 8029
    host = "127.0.0.1"
    base = f"http://{host}:{port}"

    app = create_system_atlas_app(cfg)
    assert "torch" not in sys.modules, "Server startup unexpectedly imported torch!"

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()

    ready = False
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"{base}/api/system-atlas/summary", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.25)
    if not ready:
        server.should_exit = True
        raise RuntimeError(f"Periodic Table server failed to boot on {base}")

    results: dict = {
        "zero_torch_at_boot": "torch" not in sys.modules,
        "http_200": False,
        "api_summary_ok": False,
        "api_scatter_ok": False,
        "api_twins_ok": False,
        "api_element_ok": False,
    }
    try:
        with urllib.request.urlopen(f"{base}/periodic-table", timeout=5) as r:
            html = r.read().decode("utf-8")
            results["http_200"] = r.status == 200 and "panelEncyclopedia" in html

        with urllib.request.urlopen(f"{base}/api/system-atlas/summary", timeout=5) as r:
            s_data = json.loads(r.read().decode("utf-8"))
            results["api_summary_ok"] = (
                r.status == 200
                and len(s_data.get("encyclopedia", {}).get("elements", [])) == 8
                and bool(s_data.get("causal", {}).get("models"))
                and bool(s_data.get("remedy", {}).get("benchmark"))
            )

        with urllib.request.urlopen(f"{base}/api/system-atlas/scatter", timeout=5) as r:
            sc = json.loads(r.read().decode("utf-8"))
            results["api_scatter_ok"] = r.status == 200 and len(sc.get("points", [])) == 512

        with urllib.request.urlopen(f"{base}/api/system-atlas/twins", timeout=5) as r:
            tw = json.loads(r.read().decode("utf-8"))
            results["api_twins_ok"] = r.status == 200 and len(tw.get("consensus", [])) == 128

        with urllib.request.urlopen(f"{base}/api/system-atlas/element/A1", timeout=5) as r:
            el = json.loads(r.read().decode("utf-8"))
            results["api_element_ok"] = r.status == 200 and el.get("short_code") == "A1"

        from playwright.sync_api import sync_playwright

        console_errors: list[str] = []
        page_errors: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            resp = page.goto(f"{base}/periodic-table", wait_until="networkidle", timeout=20000)
            results["playwright_http"] = resp.status if resp else 0
            page.wait_for_selector(".el-tile", timeout=10000)
            page.wait_for_selector("#scatterSvg circle", timeout=10000)
            page.wait_for_selector("#doseSvg polyline", timeout=10000)

            n_tiles = page.locator(".el-tile").count()
            n_scatter_pts = page.locator("#scatterSvg circle").count()
            n_ising_nodes = page.locator("#isingSvg circle").count()
            n_lodo_cells = page.locator("#lodoHeatmap .heat-cell").count()
            n_bench_rows = page.locator("#benchmarkTable tbody tr").count()

            # Test interactive toggles: Raw vs Quotient, Element A3 click, Granite Patch toggle
            page.click("#btnRawQ")
            page.click("#btnColDom")
            page.click("#btnQuotient")
            page.click("#btnColArch")
            page.locator('.el-tile[data-code="A3"]').click()
            drawer_text = page.locator("#elementDrawer").inner_text()
            page.click("#btnPatchGranite")
            page.click("#btnPatchQwen")

            shot_path = out / "periodic_table_ui.png"
            page.screenshot(path=str(shot_path), full_page=True)
            browser.close()

        results["console_errors"] = console_errors
        results["page_errors"] = page_errors
        results["dom_checks"] = {
            "n_element_tiles": n_tiles,
            "n_scatter_points": n_scatter_pts,
            "n_ising_nodes": n_ising_nodes,
            "n_lodo_cells": n_lodo_cells,
            "n_benchmark_rows": n_bench_rows,
            "element_a3_drawer_loaded": "A3_Delayed_Oscillation" in drawer_text,
        }
        results["screenshot"] = str(shot_path.relative_to(ROOT))
        results["archives"] = verify_all_system_atlas_archives()
        results["all_passed"] = bool(
            results["zero_torch_at_boot"]
            and results["http_200"]
            and results["api_summary_ok"]
            and results["api_scatter_ok"]
            and results["api_twins_ok"]
            and results["api_element_ok"]
            and results["playwright_http"] == 200
            and len(console_errors) == 0
            and len(page_errors) == 0
            and n_tiles == 8
            and n_scatter_pts == 512
            and n_ising_nodes >= 6
            and n_lodo_cells == 8
            and n_bench_rows == 9
            and results["dom_checks"]["element_a3_drawer_loaded"]
            and results["archives"]["all_intact"]
        )
    finally:
        server.should_exit = True
        th.join(timeout=3.0)

    save_json(out / "ui_verification.json", results)
    print(json.dumps(results, indent=2))
    return 0 if results["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
