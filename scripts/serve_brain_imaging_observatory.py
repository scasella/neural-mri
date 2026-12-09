#!/usr/bin/env python3
"""Multi-threaded local HTTP server for the High-Dimensional Brain Imaging Observatory.

Serves ``docs/brain-imaging/`` by default (or the local private vault preview under
``artifacts/brain_imaging_observatory/vault_site/`` when ``--vault`` is passed) and
exposes the live grounded Gemini 4 Neon (Medium) analyst endpoints:

  - ``GET  /api/ask-neon/health`` -> JSON health & model status
  - ``POST /api/ask-neon``        -> Streaming NDJSON or JSON scientific analysis via `agy`
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _neon_analyst_backend import (  # noqa: E402
    EFFORT_LEVEL,
    MAX_BODY_BYTES,
    MODEL_ID,
    find_agy_binary,
    get_cached_bundles,
    is_valid_uuid,
    run_neon_query,
    stream_neon_query,
)

PUBLIC_DIR = ROOT / "docs" / "brain-imaging"
VAULT_DIR = ROOT / "artifacts" / "brain_imaging_observatory" / "vault_site"


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send_json(self, status_code: int, payload: dict) -> None:
        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed_path = urllib.parse.urlsplit(self.path).path
        if parsed_path == "/api/ask-neon/health":
            agy_bin = find_agy_binary()
            self._send_json(
                200,
                {
                    "ok": True,
                    "model": MODEL_ID,
                    "effort": EFFORT_LEVEL,
                    "agy_available": bool(agy_bin),
                },
            )
            return
        super().do_GET()

    def do_POST(self) -> None:
        parsed_path = urllib.parse.urlsplit(self.path).path
        if parsed_path != "/api/ask-neon":
            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {parsed_path}"})
            return

        # Enforce strict 512 KB request body limit
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"ok": False, "error": "Invalid Content-Length header."})
            return

        if content_length <= 0:
            self._send_json(400, {"ok": False, "error": "Empty request body."})
            return
        if content_length > MAX_BODY_BYTES:
            self._send_json(
                413,
                {"ok": False, "error": f"Request body exceeds {MAX_BODY_BYTES} byte limit."},
            )
            return

        raw_body = self.rfile.read(content_length)
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"ok": False, "error": "Malformed JSON request body."})
            return

        if not isinstance(body, dict):
            self._send_json(400, {"ok": False, "error": "JSON body must be an object."})
            return

        question = str(body.get("question") or "").strip()
        if not question:
            self._send_json(400, {"ok": False, "error": "Field 'question' is required."})
            return

        conv_id = body.get("conversationId")
        if conv_id is not None and str(conv_id).strip() != "":
            if not is_valid_uuid(conv_id):
                self._send_json(400, {"ok": False, "error": "Invalid conversationId UUID."})
                return
            conv_id = str(conv_id).strip()
        else:
            conv_id = None

        context = body.get("context") if isinstance(body.get("context"), dict) else {}
        want_stream = bool(body.get("stream", True))

        if not want_stream:
            res = run_neon_query(question, context, conversation_id=conv_id, root=ROOT)
            status = 200 if res.get("ok") else 502
            self._send_json(status, res)
            return

        # Streaming NDJSON response with clean subprocess cancellation on client disconnect
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

        gen = stream_neon_query(question, context, conversation_id=conv_id, root=ROOT)
        try:
            for event in gen:
                chunk = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            # Client aborted or closed socket — closing generator terminates child `agy` cleanly
            pass
        finally:
            try:
                gen.close()
            except Exception:
                pass


class _ReusableTCPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve the High-Dimensional Brain Imaging 2.5D Observatory locally."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8090,
        help="TCP port to bind on 127.0.0.1 (default: 8090).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--vault",
        action="store_true",
        help="Serve the local private vault preview (artifacts/brain_imaging_observatory/vault_site).",
    )
    args = parser.parse_args(argv)

    serve_dir = VAULT_DIR if args.vault else PUBLIC_DIR
    if not (serve_dir / "index.html").is_file():
        tier = "vault" if args.vault else "public"
        print(
            f"[serve_brain_imaging_observatory] Missing {serve_dir / 'index.html'}.\n"
            f"Run: python3 scripts/build_brain_imaging_observatory.py --tier {tier}",
            file=sys.stderr,
        )
        return 1

    # Pre-warm locked ground-truth bundles into RAM once at startup
    get_cached_bundles(str(ROOT))
    agy_ready = bool(find_agy_binary())

    handler = functools.partial(_QuietHandler, directory=str(serve_dir))
    tier_label = "PRIVATE VAULT PREVIEW" if args.vault else "PUBLIC MIT RELEASE"
    with _ReusableTCPServer((args.host, int(args.port)), handler) as httpd:
        print("========================================================================")
        print(f" High-Dimensional Brain Imaging Observatory ({tier_label})")
        print(f" Directory : {serve_dir}")
        print(f" URL       : http://{args.host}:{args.port}/index.html")
        print(f" Neon API  : POST /api/ask-neon ({MODEL_ID}, effort={EFFORT_LEVEL}, agy={'OK' if agy_ready else 'MISSING'})")
        print(" Controls  : Press Ctrl+C to stop")
        print("========================================================================", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[serve_brain_imaging_observatory] Stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
