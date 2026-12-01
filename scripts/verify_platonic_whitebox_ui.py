#!/usr/bin/env python3
"""Automated API, Playwright UI & 8-Archive Verifier for Panel 4 (Platonic Coordinate White-Box Test)."""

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
from neural_mri.belief_kinematics import load_config, save_json  # noqa: E402
from neural_mri.belief_kinematics.api import belief_kinematics_app  # noqa: E402
from neural_mri.belief_kinematics.platonic_whitebox import (  # noqa: E402
    PLATONIC_TEST_OUT,
    verify_all_8_archives,
)


def main() -> int:
    cfg = load_config(ROOT / "configs" / "belief_kinematics_primary.yaml")
    out = PLATONIC_TEST_OUT
    out.mkdir(parents=True, exist_ok=True)

    port = 8019
    host = "127.0.0.1"
    base = f"http://{host}:{port}"

    app = belief_kinematics_app(cfg)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()

    ready = False
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"{base}/api/belief-kinematics/platonic-whitebox", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.25)
    if not ready:
        server.should_exit = True
        raise RuntimeError(f"Server failed to boot on {base}")

    results: dict = {
        "http_200": False,
        "api_summary_ok": False,
        "api_platonic_whitebox_ok": False,
    }
    try:
        # 1. GET /belief-kinematics
        with urllib.request.urlopen(f"{base}/belief-kinematics", timeout=5) as r:
            html = r.read().decode("utf-8")
            results["http_200"] = r.status == 200 and "panelPlatonicWhitebox" in html

        # 2. GET /api/belief-kinematics/summary
        with urllib.request.urlopen(f"{base}/api/belief-kinematics/summary", timeout=5) as r:
            summary = json.loads(r.read().decode("utf-8"))
            pw_in_sum = summary.get("platonic_whitebox", {})
            results["api_summary_ok"] = (
                r.status == 200
                and bool(pw_in_sum.get("benchmark"))
                and len(pw_in_sum.get("operator_cards_tier2", [])) >= 6
            )

        # 3. GET /api/belief-kinematics/platonic-whitebox
        with urllib.request.urlopen(f"{base}/api/belief-kinematics/platonic-whitebox", timeout=5) as r:
            pw = json.loads(r.read().decode("utf-8"))
            results["api_platonic_whitebox_ok"] = (
                r.status == 200
                and len(pw.get("benchmark", {})) == 9
                and len(pw.get("operator_cards_tier2", [])) <= 12
                and len(pw.get("optima_decompositions", [])) >= 4
            )
            results["n_cards"] = len(pw.get("operator_cards_tier2", []))
            results["n_decomps"] = len(pw.get("optima_decompositions", []))

        # 4. Headless Playwright Chromium check + Panel 4 visual screenshot
        from playwright.sync_api import sync_playwright

        console_errors: list[str] = []
        page_errors: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1080})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.goto(f"{base}/belief-kinematics", wait_until="networkidle", timeout=15000)

            # Wait for Panel 4 dynamic elements to render
            page.wait_for_selector("#pwTransferMatrix .tm-cell", timeout=10000)
            page.wait_for_selector("#pwCardTabs button.peel-tab", timeout=10000)
            page.wait_for_selector("#pwDecompSvg rect", timeout=10000)

            tm_cells = page.locator("#pwTransferMatrix .tm-cell")
            card_tabs = page.locator("#pwCardTabs button.peel-tab")
            gap_rects = page.locator("#pwGapSvg rect")
            results["dom_transfer_cells"] = tm_cells.count()
            results["dom_card_tabs"] = card_tabs.count()
            results["dom_gap_bars"] = gap_rects.count()
            assert results["dom_transfer_cells"] == 4
            assert 4 <= results["dom_card_tabs"] <= 12
            assert results["dom_gap_bars"] >= 7

            # Exercise interactive operator card switching (click T03 Markov, then T02 close_cca_01)
            card_tabs.nth(2).click()
            page.wait_for_timeout(150)
            title_t3 = page.locator("#pwCardTitle").inner_text()
            assert "T03" in title_t3
            results["clicked_card_t3_title"] = title_t3

            # Exercise OPTIMA debate decomposition selector (switch to index 1 = t3_2l3xj1, then back to 0 = t3_3atkce)
            page.select_option("#pwDecompSelect", "1")
            page.wait_for_timeout(150)
            decomp_1 = page.locator("#pwDecompTitle").inner_text()
            results["decomp_opt_1"] = decomp_1
            assert "t3_2l3xj1" in decomp_1

            page.select_option("#pwDecompSelect", "0")
            page.wait_for_timeout(150)
            decomp_0 = page.locator("#pwDecompTitle").inner_text()
            results["decomp_opt_0"] = decomp_0
            assert "t3_3atkce" in decomp_0

            # Capture crisp screenshot of Panel 4 itself for visual inspection
            shot_path = out / "platonic_whitebox_ui.png"
            page.locator("#panelPlatonicWhitebox").scroll_into_view_if_needed()
            page.wait_for_timeout(150)
            page.locator("#panelPlatonicWhitebox").screenshot(path=str(shot_path))
            browser.close()

        results["browser_console_errors"] = console_errors
        results["browser_page_errors"] = page_errors
        results["screenshot_path"] = str(shot_path)
    finally:
        server.should_exit = True

    archives = verify_all_8_archives()
    results["archives_verified"] = archives
    results["n_archives"] = len(archives)
    results["n_archived_files"] = sum(archives.values())
    results["all_passed"] = bool(
        results["http_200"]
        and results["api_summary_ok"]
        and results["api_platonic_whitebox_ok"]
        and len(results.get("browser_console_errors", [])) == 0
        and len(results.get("browser_page_errors", [])) == 0
        and results["n_archives"] == 8
    )

    save_json(out / "ui_verification.json", results)
    print(json.dumps(results, indent=2))
    return 0 if results["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
