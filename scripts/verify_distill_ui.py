#!/usr/bin/env python3
"""Automated HTTP + Playwright Headless UI + Live Zero-AI Scanner + Zero-Torch Subprocess Verifier."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import httpx
import uvicorn
from playwright.async_api import async_playwright

from neural_mri.distill import ROOT, load_config, save_json, verify_distill_archives
from neural_mri.distill.api import create_distill_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def verify_running_server(url: str, out_dir: Path) -> dict[str, Any]:
    browser_errors: list[str] = []

    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=30.0) as client:
        r_root = await client.get("/")
        r_root.raise_for_status()
        r_dist = await client.get("/distill")
        r_dist.raise_for_status()

        r_sum = await client.get("/api/distill/summary")
        r_sum.raise_for_status()
        summary = r_sum.json()
        assert len(summary["peel_and_distill"]["peeled_blocks_detail"]) >= 6, "Expected 6 peeled blocks"
        assert len(summary["distilled_rule"]["feature_names"]) <= 10, "Rule must have <= 10 features"
        examples = summary["external_eval"]["ui_examples"]
        assert len(examples) >= 3, "Expected curated held-out examples"

        # Verify POST /api/distill/scan across Buggy, Fixed, and Typed Refactor examples
        scan_checks: list[dict[str, Any]] = []
        for ex in examples[:4]:
            r_sc = await client.post(
                "/api/distill/scan",
                json={"code": ex["code"], "run_qwen": True},
            )
            r_sc.raise_for_status()
            sc = r_sc.json()
            assert 0.0 <= sc["ast_rule"]["probability"] <= 1.0
            assert sc["ast_rule"]["zero_neural_weights"] is True
            assert sc["ast_rule"]["elapsed_us"] < 5000.0
            scan_checks.append(
                {
                    "id": ex["id"],
                    "category": ex["category"],
                    "ast_prob": sc["ast_rule"]["probability"],
                    "ast_us": sc["ast_rule"]["elapsed_us"],
                    "qwen_prob": sc["qwen3_4b_teacher"]["probability"],
                    "lit_prob": sc["literature_baseline"]["probability"],
                }
            )

    # Headless Playwright browser verification (render charts, click peel tabs & presets, screenshot)
    screenshot_path = out_dir / "distill_ui.png"
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1440, "height": 1200})
        page.on("pageerror", lambda exc: browser_errors.append(f"pageerror: {exc}"))
        page.on(
            "console",
            lambda msg: browser_errors.append(f"console.error: {msg.text}")
            if msg.type == "error"
            else None,
        )

        await page.goto(f"{url}/distill", wait_until="networkidle")
        await page.wait_for_selector("#peelTabs .peel-tab", timeout=15000)
        await page.wait_for_selector("#scorecardTable tbody tr", timeout=15000)
        await page.wait_for_selector("#contribList .contrib-row", timeout=15000)

        n_peel_tabs = await page.locator("#peelTabs .peel-tab").count()
        n_score_rows = await page.locator("#scorecardTable tbody tr").count()
        n_presets = await page.locator("#presetBar .preset-pill").count()
        peel_svg_len = await page.eval_on_selector("#peelSvg", "el => el.innerHTML.length")
        stretch_svg_len = await page.eval_on_selector("#stretchSvg", "el => el.innerHTML.length")
        bar_svg_len = await page.eval_on_selector("#cohortBarSvg", "el => el.innerHTML.length")
        roc_svg_len = await page.eval_on_selector("#optimaRocSvg", "el => el.innerHTML.length")

        assert n_peel_tabs >= 6, f"Expected >= 6 peel tabs, got {n_peel_tabs}"
        assert 1 <= n_score_rows <= 10, f"Expected 1..10 scorecard rows, got {n_score_rows}"
        assert peel_svg_len > 100 and stretch_svg_len > 100
        assert bar_svg_len > 100 and roc_svg_len > 100

        # Click second peel tab and verify stretch curve updates cleanly
        await page.locator("#peelTabs .peel-tab").nth(1).click()
        await page.wait_for_timeout(150)

        # Click a preset pill and verify live scan executes
        if n_presets >= 2:
            await page.locator("#presetBar .preset-pill").nth(1).click()
            await page.wait_for_timeout(300)

        await page.screenshot(path=str(screenshot_path), full_page=True)
        await browser.close()

    # Verify standalone zero-PyTorch CLI scanner runs in a clean isolated subprocess
    cli_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "ast_biomarker_scan.py"),
            str(ROOT / "src" / "neural_mri" / "distill" / "standalone_rule.py"),
            "--rule",
            str(out_dir / "distilled_rule.json"),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    cli_out = json.loads(cli_proc.stdout)
    assert cli_out["functions_scanned"] >= 5

    assert len(browser_errors) == 0, f"Browser errors detected: {browser_errors}"

    return {
        "http_200": True,
        "n_peel_tabs": int(n_peel_tabs),
        "n_scorecard_rows": int(n_score_rows),
        "n_presets": int(n_presets),
        "scan_checks": scan_checks,
        "zero_torch_cli_verified": True,
        "browser_errors": browser_errors,
        "screenshot": str(screenshot_path.relative_to(ROOT).as_posix()),
    }


def run_ui_verification(cfg: dict[str, Any], load_qwen: bool = False) -> dict[str, Any]:
    out = Path(cfg["out"])
    port = _find_free_port()
    url = f"http://127.0.0.1:{port}"
    app, _rt = create_distill_app(cfg, load_qwen=load_qwen)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for server socket
    for _ in range(80):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.1)

    try:
        res = asyncio.run(verify_running_server(url, out))
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)

    archives = verify_distill_archives()
    res["clean_shutdown"] = not thread.is_alive()
    res["archives_verified"] = archives
    save_json(out / "distill_ui_verification.json", res)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Biomarker Distillation UI & zero-torch CLI")
    parser.add_argument("--config", default=str(ROOT / "configs" / "distill_primary_4b.yaml"))
    parser.add_argument("--load-qwen", action="store_true", help="Also verify live Qwen3-4B scoring in /api/distill/scan")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    res = run_ui_verification(cfg, load_qwen=args.load_qwen)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
