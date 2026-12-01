#!/usr/bin/env python3
"""Automated UI, API, Playwright, Zero-Torch CLI & Archive Verifier for Belief Kinematics Lab."""

from __future__ import annotations

import json
import os
import subprocess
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
from neural_mri.belief_kinematics import (  # noqa: E402
    load_config,
    save_json,
    verify_belief_kinematics_archives,
)
from neural_mri.belief_kinematics.api import belief_kinematics_app  # noqa: E402


def main() -> int:
    cfg = load_config(ROOT / "configs" / "belief_kinematics_primary.yaml")
    out = Path(cfg["out"])
    port = 8018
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
            with urllib.request.urlopen(f"{base}/api/belief-kinematics/summary", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.25)
    if not ready:
        server.should_exit = True
        raise RuntimeError("Belief Kinematics server failed to boot on port 8018")

    results: dict = {"http_200": False, "api_summary_ok": False, "api_inspect_ok": False}
    try:
        # 1. HTTP GET /belief-kinematics
        with urllib.request.urlopen(f"{base}/belief-kinematics", timeout=5) as r:
            html = r.read().decode("utf-8")
            results["http_200"] = r.status == 200 and "Belief Kinematics Lab" in html

        # 2. HTTP GET /api/belief-kinematics/summary
        with urllib.request.urlopen(f"{base}/api/belief-kinematics/summary", timeout=5) as r:
            summary = json.loads(r.read().decode("utf-8"))
            results["api_summary_ok"] = (
                r.status == 200
                and len(summary.get("bound_platonic_peels", [])) == 5
                and len(summary.get("ui_optima_presets", [])) >= 4
            )

        # 3. HTTP POST /api/belief-kinematics/inspect
        payload = json.dumps(
            {
                "op_text": "Title: Congestion pricing hurts commuters and should never be used.\nCommuters have no choice about driving to work, so tolls are just an unfair tax on workers.",
                "reply_a": (
                    "It makes sense why commuters worry about paying extra just to reach their jobs. "
                    "However, consider how transit funding works in cities like Stockholm where toll revenue directly expanded bus lanes. "
                    "When toll revenue funds frequent transit alternatives, commuters gain a faster option while road bottlenecks shrink. "
                    "Because total travel time drops for buses and deliveries alike, the net cost to working commuters depends heavily on whether revenue is reinvested into transit."
                ),
                "reply_b": (
                    "You are completely wrong about congestion pricing. "
                    "Drivers are selfish and pollute cities everywhere. "
                    "Taxes are always good and everyone should just ride a bicycle instead."
                ),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/belief-kinematics/inspect",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            insp = json.loads(r.read().decode("utf-8"))
            results["api_inspect_ok"] = (
                r.status == 200
                and "argument_a" in insp
                and "argument_b" in insp
                and "comparison" in insp
            )
            results["api_inspect_us"] = insp.get("scorer_us")

        # 4. Headless Playwright Chromium verification + screenshot
        from playwright.sync_api import sync_playwright

        console_errors: list[str] = []
        page_errors: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 980})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.goto(f"{base}/belief-kinematics", wait_until="networkidle", timeout=15000)
            page.wait_for_selector("#peelTabs button.peel-tab", timeout=10000)
            page.wait_for_selector("#benchTable tbody tr", timeout=10000)
            tabs = page.locator("#peelTabs button.peel-tab")
            assert tabs.count() == 5
            tabs.nth(1).click()
            page.wait_for_timeout(200)
            tabs.nth(0).click()
            page.wait_for_timeout(200)
            shot_path = out / "belief_kinematics_ui.png"
            page.screenshot(path=str(shot_path), full_page=True)
            browser.close()

        results["browser_console_errors"] = console_errors
        results["browser_page_errors"] = page_errors
        results["screenshot_path"] = str(shot_path)
    finally:
        server.should_exit = True

    # 5. Standalone Zero-Torch CLI subprocess test
    cli_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "argument_kinematics_scan.py"),
            str(out / "optima_pairs.jsonl"),
            "--json",
            "--top",
            "3",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_json = json.loads(cli_proc.stdout)
    results["cli_zero_torch"] = bool(
        cli_json["summary"]["zero_torch"] and cli_json["summary"]["zero_numpy"]
    )
    results["cli_args_per_sec"] = cli_json["summary"]["args_per_sec"]
    results["cli_optima_wr"] = cli_json["summary"]["paired_win_rate"]

    # 6. Historical archive integrity
    archives = verify_belief_kinematics_archives()
    results["archives_verified"] = archives
    results["all_passed"] = bool(
        results["http_200"]
        and results["api_summary_ok"]
        and results["api_inspect_ok"]
        and not results["browser_console_errors"]
        and not results["browser_page_errors"]
        and results["cli_zero_torch"]
    )
    save_json(out / "ui_verification.json", results)
    print(json.dumps(results, indent=2))
    return 0 if results["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
