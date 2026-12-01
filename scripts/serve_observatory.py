#!/usr/bin/env python3
"""Single-command Unified Observatory Hub launcher (zero GPU / zero LLM weights at boot).

Usage:
  python scripts/serve_observatory.py --port 8000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import uvicorn  # noqa: E402

from neural_mri.observatory_hub import create_unified_hub_app  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch the Neural MRI Unified Observatory Hub (zero GPU memory at startup)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--full-hash",
        action="store_true",
        help="Verify full bit-for-bit SHA-256 of all 953 archived files on boot",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    app = create_unified_hub_app(verify_full_sha256=args.full_hash)
    dt = time.perf_counter() - t0
    assert "torch" not in sys.modules, "Hub startup unexpectedly imported torch!"
    print(
        f"Neural MRI Unified Observatory Hub ready in {dt:.2f}s (0 GPU weights loaded) "
        f"-> http://{args.host}:{args.port}"
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
