#!/usr/bin/env python3
"""Headless Playwright + Bit-for-Bit 10-Archive + Provenance Verifier for Unified Observatory Hub & v1.1."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (SRC, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import uvicorn  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

from neural_mri.observatory_hub import create_unified_hub_app  # noqa: E402
from neural_mri.system_atlas import save_json  # noqa: E402
from neural_mri.system_atlas.counter_torque_v1_1 import verify_all_10_archives  # noqa: E402
from verify_paper_provenance import run_provenance_audit  # noqa: E402


def _free_port(preferred: int = 8158) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError("No free loopback port available")


def main() -> int:
    out_dir = ROOT / "artifacts" / "system_atlas_v1_1"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    app = create_unified_hub_app(verify_full_sha256=False)
    boot_s = round(time.perf_counter() - t0, 4)
    zero_torch_at_boot = "torch" not in sys.modules

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError(f"Unified Hub failed to start on 127.0.0.1:{port}")

    base = f"http://127.0.0.1:{port}"
    routes = [
        ("/", "hub"),
        ("/mri-v23", "mri_v23"),
        ("/telescope", "telescope"),
        ("/distill-ast", "distill_ast"),
        ("/distill-traj", "distill_traj"),
        ("/belief-kinematics", "belief_kinematics"),
        ("/periodic-table", "periodic_table"),
    ]
    route_results: dict[str, Any] = {}
    all_console_errors: list[dict[str, str]] = []
    all_page_errors: list[dict[str, str]] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})

            for path, tag in routes:
                c_errs: list[str] = []
                p_errs: list[str] = []

                def on_console(msg, _e=c_errs):
                    if msg.type == "error":
                        _e.append(msg.text)

                def on_pageerr(exc, _e=p_errs):
                    _e.append(str(exc))

                page.on("console", on_console)
                page.on("pageerror", on_pageerr)

                resp = page.goto(base + path, wait_until="networkidle", timeout=20000)
                page.wait_for_timeout(450)
                status = resp.status if resp is not None else 0

                extra: dict[str, Any] = {}
                if path == "/":
                    n_imgs = page.locator("#figureGallery img").count()
                    imgs_loaded = page.evaluate(
                        "() => Array.from(document.querySelectorAll('#figureGallery img')).every(i => i.complete && i.naturalWidth > 400)"
                    )
                    n_cards = page.locator("#cockpitGrid a.cockpit-card").count()
                    extra = {
                        "paper_svg_images_count": n_imgs,
                        "paper_svg_images_loaded": bool(imgs_loaded),
                        "cockpit_cards": n_cards,
                    }
                    page.screenshot(path=str(out_dir / "hub_landing_v1_1.png"), full_page=True)
                elif path == "/periodic-table":
                    page.wait_for_selector(".el-tile", timeout=10000)
                    page.wait_for_selector("#scatterSvg circle", timeout=10000)
                    page.wait_for_selector("#openPoolTable tbody tr", timeout=10000)
                    n_tiles = page.locator(".el-tile").count()
                    n_pts = page.locator("#scatterSvg circle").count()
                    n_lodo = page.locator("#lodoHeatmap .heat-cell").count()
                    n_v11_rows = page.locator("#benchmarkTable tbody tr").count()
                    n_op_rows = page.locator("#openPoolTable tbody tr").count()
                    n_geo_rows = page.locator("#geodesicTable tbody tr").count()

                    # Test v1.1 <-> v1 toggle interactively
                    page.click("#btnLawV1")
                    n_v1_rows = page.locator("#benchmarkTable tbody tr").count()
                    page.click("#btnLawV11")
                    n_v11_back = page.locator("#benchmarkTable tbody tr").count()
                    page.screenshot(path=str(out_dir / "periodic_table_v1_1_ui.png"), full_page=True)
                    extra = {
                        "n_tiles": n_tiles,
                        "n_scatter_points": n_pts,
                        "n_lodo_cells": n_lodo,
                        "n_v11_benchmark_rows": n_v11_rows,
                        "n_v1_benchmark_rows": n_v1_rows,
                        "n_v11_rows_restored": n_v11_back,
                        "n_open_pool_rows": n_op_rows,
                        "n_geodesic_rows": n_geo_rows,
                    }

                page.remove_listener("console", on_console)
                page.remove_listener("pageerror", on_pageerr)
                for e in c_errs:
                    all_console_errors.append({"route": path, "error": e})
                for e in p_errs:
                    all_page_errors.append({"route": path, "error": e})
                route_results[tag] = {
                    "route": path,
                    "http_status": status,
                    "console_errors": len(c_errs),
                    "page_errors": len(p_errs),
                    **extra,
                }
            browser.close()
    finally:
        server.should_exit = True
        th.join(timeout=3.0)

    provenance = run_provenance_audit(full_hash=True)
    archives_10 = verify_all_10_archives()

    hub_ok = all(r["http_status"] == 200 and r["console_errors"] == 0 and r["page_errors"] == 0 for r in route_results.values())
    pt = route_results["periodic_table"]
    pt_ok = (
        pt["n_tiles"] == 8
        and pt["n_scatter_points"] == 512
        and pt["n_lodo_cells"] == 8
        and pt["n_v11_benchmark_rows"] == 10
        and pt["n_v1_benchmark_rows"] == 9
        and pt["n_open_pool_rows"] == 6
        and pt["n_geodesic_rows"] == 4
    )
    landing_ok = (
        route_results["hub"]["cockpit_cards"] == 6
        and route_results["hub"]["paper_svg_images_count"] == 3
        and route_results["hub"]["paper_svg_images_loaded"] is True
    )

    report = {
        "all_passed": bool(
            zero_torch_at_boot
            and boot_s < 1.5
            and hub_ok
            and pt_ok
            and landing_ok
            and provenance["all_passed"]
            and archives_10["all_intact"]
        ),
        "boot_seconds": boot_s,
        "zero_torch_at_boot": zero_torch_at_boot,
        "routes": route_results,
        "console_errors": all_console_errors,
        "page_errors": all_page_errors,
        "provenance_all_passed": provenance["all_passed"],
        "provenance_paper_checks": provenance["paper_checks_total"],
        "provenance_readme_checks": provenance["readme_checks_total"],
        "provenance_discrepancies": provenance["n_discrepancies"],
        "provenance_broken_links": provenance["n_broken_links"],
        "archives_10_manifests": archives_10["manifests_verified"],
        "archives_10_files": archives_10["total_files_verified"],
        "archives_10_intact": archives_10["all_intact"],
    }
    save_json(out_dir / "hub_verification_v1_1.json", report)
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
