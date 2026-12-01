"""Start the requested model for the test, then wait for graceful shutdown."""

import json
import signal
import subprocess
import sys
import time
from pathlib import Path
import httpx
import yaml


def verify(command, args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    model = args.model or cfg["model"]
    out = Path("artifacts") / cfg["name"]
    if args.model:
        out = out / args.model.replace("/", "--")
    url = f"http://127.0.0.1:{args.port}"
    with httpx.Client(trust_env=False, timeout=1.0) as client:
        try:
            client.get(url + "/api/meta")
        except httpx.ConnectError:
            pass
        else:
            raise RuntimeError(f"Port {args.port} is occupied")
        process = subprocess.Popen(command)
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Server exited during startup ({process.returncode})"
                    )
                try:
                    if client.get(url + "/api/meta").json()["model"] == model:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("Model startup exceeded 120 seconds")
            subprocess.run(
                [
                    sys.executable,
                    "scripts/verify_ui_headless.py",
                    "--url",
                    url,
                    "--output",
                    str(out / "ui.json"),
                    "--screenshot",
                    str(out / "cockpit.png"),
                ],
                check=True,
            )
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise RuntimeError("Server did not shut down cleanly")
        if process.returncode not in (0, -signal.SIGINT):
            raise RuntimeError(f"Server exited with {process.returncode}")
        proof = json.loads((out / "ui.json").read_text())
        proof["clean_shutdown"] = True
        (out / "ui.json").write_text(json.dumps(proof, indent=2))
