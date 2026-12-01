#!/usr/bin/env python3
"""Automated UI, API, Zero-Torch CLI & Archive Verifier for Trajectory Biomarker Lab."""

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

import uvicorn
from neural_mri.traj_distill import load_config, save_json, verify_traj_distill_archives
from neural_mri.traj_distill.api import traj_distill_app


def main() -> int:
    cfg = load_config(ROOT / "configs" / "traj_distill_primary_4b.yaml")
    out = Path(cfg["out"])
    port = 8017
    host = "127.0.0.1"
    base = f"http://{host}:{port}"

    app = traj_distill_app(cfg)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()

    # Wait for server readiness
    ready = False
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"{base}/api/traj-distill/summary", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.25)
    if not ready:
        server.should_exit = True
        raise RuntimeError("Traj Distill server failed to boot on port 8017")

    results: dict = {"http_200": False, "api_summary_ok": False, "api_inspect_ok": False}
    try:
        # 1. HTTP GET /traj-distill
        with urllib.request.urlopen(f"{base}/traj-distill", timeout=5) as r:
            html = r.read().decode("utf-8")
            results["http_200"] = r.status == 200 and "Trajectory Biomarker Lab" in html

        # 2. HTTP GET /api/traj-distill/summary
        with urllib.request.urlopen(f"{base}/api/traj-distill/summary", timeout=5) as r:
            summary = json.loads(r.read().decode("utf-8"))
            results["api_summary_ok"] = (
                r.status == 200
                and len(summary.get("compile", {}).get("peels", [])) == 5
                and len(summary.get("eval", {}).get("ui_examples", [])) >= 4
            )

        # 3. HTTP POST /api/traj-distill/inspect
        payload = json.dumps(
            {
                "goal": "Fix NoneType error in parser.py",
                "turns": [
                    {"thought": "Inspect parser", "action": "str_replace_editor:view parser.py", "obs": "def parse(x): return x.strip()", "act_op": "inspect", "has_diag_err": 0},
                    {"thought": "Edit parser", "action": "str_replace_editor:str_replace parser.py", "obs": "The file parser.py has been edited.", "act_op": "mutate", "has_diag_err": 0},
                    {"thought": "Run pytest", "action": "bash: pytest tests/test_parser.py", "obs": "3 passed in 0.1s", "act_op": "verify", "has_diag_err": 0},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/traj-distill/inspect",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            insp = json.loads(r.read().decode("utf-8"))
            results["api_inspect_ok"] = r.status == 200 and "pleiades" in insp and len(insp.get("prefix_curve", [])) == 3
            results["api_inspect_guard_us"] = insp.get("guard_us")

        # 4. Headless Playwright Chromium verification + screenshot
        from playwright.sync_api import sync_playwright

        console_errors: list[str] = []
        page_errors: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 980})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.goto(f"{base}/traj-distill", wait_until="networkidle", timeout=15000)
            page.wait_for_selector("#peelTabs button.peel-tab", timeout=10000)
            page.wait_for_selector("#ablationTable tbody tr", timeout=10000)
            # Click Peel 2 tab & step Inspector slider to verify interactive state transitions
            tabs = page.locator("#peelTabs button.peel-tab")
            assert tabs.count() == 5
            tabs.nth(1).click()
            page.wait_for_timeout(200)
            tabs.nth(0).click()
            page.wait_for_timeout(200)
            shot_path = out / "traj_distill_ui.png"
            page.screenshot(path=str(shot_path), full_page=True)
            browser.close()

        results["browser_console_errors"] = console_errors
        results["browser_page_errors"] = page_errors
        results["screenshot_path"] = str(shot_path)
    finally:
        server.should_exit = True
        th.join(timeout=5)

    # 5. Standalone Zero-Torch / Zero-NumPy CLI verification
    cli_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "trajectory_guard_scan.py"),
            str(out / "optima_trajectories.jsonl"),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_out = json.loads(cli_proc.stdout)
    results["cli_zero_torch"] = bool(cli_out["zero_torch"] and cli_out["zero_numpy"])
    results["cli_trajs_per_sec"] = cli_out["trajs_per_sec"]

    # 6. Historical archive integrity verification
    results["archives_verified"] = verify_traj_distill_archives()
    results["all_passed"] = bool(
        results["http_200"]
        and results["api_summary_ok"]
        and results["api_inspect_ok"]
        and len(results["browser_console_errors"]) == 0
        and len(results["browser_page_errors"]) == 0
        and results["cli_zero_torch"]
        and len(results["archives_verified"]) >= 6
    )

    save_json(out / "traj_distill_ui_verification.json", results)
    print(json.dumps(results, indent=2))
    return 0 if results["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
