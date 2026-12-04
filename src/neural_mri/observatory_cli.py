"""Package console-script entry point for `neural-mri-observatory` (zero PyTorch at boot)."""

from __future__ import annotations

import argparse
import sys
import time


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neural-mri-observatory",
        description="Launch the Neural MRI Unified Observatory Hub (zero GPU / zero PyTorch at boot).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--full-hash",
        action="store_true",
        help="Verify full bit-for-bit SHA-256 across all locked manifests on startup.",
    )
    args = parser.parse_args(argv)

    import uvicorn
    from neural_mri.observatory_hub import create_unified_hub_app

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
