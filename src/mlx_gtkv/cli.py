"""Self-contained CLI entrypoints for ``mlx-gtkv-demo`` and ``mlx-gtkv-bench``."""

from __future__ import annotations

import argparse
import json
import math
import runpy
import sys
from pathlib import Path
from typing import Optional

import numpy as np


def _find_repo_benchmark_script() -> Optional[Path]:
    """Locate the full repository dual-regime benchmark script when inside a source checkout."""
    for base in (Path.cwd(), *Path(__file__).resolve().parents):
        cand_v13 = base / "scripts" / "benchmark_mlx_gtkv_v1_3.py"
        if cand_v13.is_file():
            return cand_v13
        cand_v12 = base / "scripts" / "benchmark_mlx_gtkv_m4pro.py"
        if cand_v12.is_file():
            return cand_v12
    return None


def main_demo(argv: list[str] | None = None) -> int:
    """Launch the self-contained MLX-GTKV Observatory web GUI (``mlx-gtkv-demo``)."""
    from mlx_gtkv.server import main as server_main

    return int(server_main(argv))


def _run_standalone_wheel_bench(argv: list[str] | None = None) -> int:
    """Self-contained verification & micro-benchmark when installed as a standalone wheel."""
    from mlx_gtkv import (
        DEFAULT_4BIT_PARITY_SLOTS,
        DEFAULT_4BIT_ULTRA_SLOTS,
        LOCKED_LAW_SHA256,
        __version__,
        bytes_per_token_kv,
    )
    from mlx_gtkv.rotor import build_so4_group_matrix_np

    parser = argparse.ArgumentParser(description="Standalone mlx-gtkv verification & micro-benchmark.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    args, _ = parser.parse_known_args(argv)

    r64 = build_so4_group_matrix_np(64).astype(np.float64)
    ortho_err = float(np.max(np.abs(r64.T @ r64 - np.eye(64))))
    det_r64 = float(np.linalg.det(r64))
    bpt_4bit = bytes_per_token_kv(quantize_bits=4, quantize_group_size=64)
    bpt_16bit = bytes_per_token_kv(quantize_bits=None)

    report = {
        "package": "mlx-gtkv",
        "version": __version__,
        "mode": "standalone_wheel_verification",
        "locked_law_sha256": LOCKED_LAW_SHA256,
        "so4_r64_ortho_max_err": ortho_err,
        "so4_r64_det": round(det_r64, 8),
        "bytes_per_token_16bit": bpt_16bit,
        "bytes_per_token_4bit": bpt_4bit,
        "ultra_4096_mib": round((DEFAULT_4BIT_ULTRA_SLOTS * bpt_4bit) / (1024.0**2), 4),
        "parity_14560_mib": round((DEFAULT_4BIT_PARITY_SLOTS * bpt_4bit) / (1024.0**2), 4),
    }
    if not (ortho_err < 1e-12 and math.isclose(det_r64, 1.0, abs_tol=1e-9)):
        raise RuntimeError(f"SO(4) rotor verification failed: {report}")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"mlx-gtkv v{__version__} standalone check OK | "
            f"SO(4) ortho_err={ortho_err:.1e}, det={det_r64:.6f} | "
            f"4D-Ultra={report['ultra_4096_mib']} MiB ({DEFAULT_4BIT_ULTRA_SLOTS} slots) | "
            f"4D-Parity={report['parity_14560_mib']} MiB ({DEFAULT_4BIT_PARITY_SLOTS} slots)"
        )
    return 0


def main_bench(argv: list[str] | None = None) -> int:
    """Run the dual-regime M4 Pro benchmark suite (or standalone wheel check outside the repo)."""
    eff_argv = list(argv) if argv is not None else sys.argv[1:]
    if "--standalone-check" in eff_argv:
        filtered = [a for a in eff_argv if a != "--standalone-check"]
        return _run_standalone_wheel_bench(filtered)

    script = _find_repo_benchmark_script()
    if script is not None:
        if argv is not None:
            sys.argv = ["mlx-gtkv-bench", *argv]
        ns = runpy.run_path(str(script), run_name="__mlx_gtkv_cli__")
        return int(ns["main"](argv))

    return _run_standalone_wheel_bench(eff_argv)
