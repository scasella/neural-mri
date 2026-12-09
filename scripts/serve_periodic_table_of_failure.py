#!/usr/bin/env python3
"""Lightweight zero-dependency local HTTP server for A Periodic Table of Failure (WebGL2 Relief).

Serves ``docs/periodic-table-of-failure/`` by default on ``127.0.0.1:8191``.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "docs" / "periodic-table-of-failure"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


class _ReusableTCPServer(socketserver.TCPServer):
    allow_reuse_address = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve A Periodic Table of Failure (WebGL2 HDR Volumetric Relief) locally."
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8191,
        help="TCP port to bind (default: 8191).",
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=str(DEFAULT_DIR),
        help="Directory to serve (default: docs/periodic-table-of-failure).",
    )
    args = parser.parse_args(argv)

    serve_dir = Path(args.dir).expanduser().resolve()
    if not (serve_dir / "index.html").is_file():
        print(
            f"[serve_periodic_table_of_failure] Missing {serve_dir / 'index.html'}.",
            file=sys.stderr,
        )
        return 1

    handler = functools.partial(_QuietHandler, directory=str(serve_dir))
    with _ReusableTCPServer((args.host, int(args.port)), handler) as httpd:
        print("========================================================================")
        print(" A Periodic Table of Failure — WebGL2 HDR Volumetric Relief")
        print(f" Directory : {serve_dir}")
        print(f" URL       : http://{args.host}:{args.port}/index.html")
        print(" Controls  : Press Ctrl+C to stop")
        print("========================================================================", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[serve_periodic_table_of_failure] Stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
