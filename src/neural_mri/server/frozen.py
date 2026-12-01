"""Five-checkpoint observatory, sharing one frozen Qwen and loading archived adapters on demand."""

import asyncio
import json
import socket
import threading
import time
from pathlib import Path
import numpy as np
import uvicorn
from neural_mri.models.config_v2 import read_config
from neural_mri.models.frozen_readout import Telemetry, LABELS
from neural_mri.models.epistemic_guard_v2_2 import pressure
from neural_mri.schemas.panels_v21 import SYSTEM, embodied
from neural_mri.schemas.stimuli_body import PARTS
from neural_mri.schemas.stimuli_spatial_tom import QUADRANTS
from neural_mri.server.app_v2 import app_for


class FrozenObservatory:
    def __init__(self, dec, g, policy, cfg):
        self.bb, self.dec, self.g, self.policy, self.cfg = dec.bb, dec, g, policy, cfg
        self.prior_cfg = read_config(
            Path(__file__).resolve().parents[3] / "configs" / f"{cfg['prior']}.yaml"
        )
        path = self.prior_cfg["out"] / "intervention_policy.json"
        if path.exists():
            self.prior_cfg.update(json.loads(path.read_text()))
        self.cals = dict.fromkeys(["base", "v1", "v2", "v21", "v22"])
        self.words = LABELS
        self.modern = True
        self.legacy = None

    def ensure_legacy(self):
        if self.legacy is None:
            from neural_mri.training.trainer_v2 import saved, load_cal
            from neural_mri.models.runtime_v2 import Observatory

            bank = saved(self.bb, self.prior_cfg).requires_grad_(False)
            self.bb.model.requires_grad_(False)
            self.legacy = Observatory(
                self.bb,
                self.prior_cfg,
                bank,
                {k: load_cal(self.prior_cfg, k) for k in self.cals if k != "v22"},
            )

    def generate(self, prompt, name, options, tokens, emit):
        if not 1 <= tokens <= 128:
            raise ValueError("Choose a token limit from 1 through 128")
        if name != "v22":
            self.ensure_legacy()
            try:
                return self.legacy.generate(prompt, name, options, tokens, emit)
            finally:
                self.bb.model.requires_grad_(False)
        start = time.monotonic()
        lens = options.get("slice", "body")
        mode = options.get("mode", "observe")
        scope = "single" if options.get("scope") == "single" else "late"
        if lens == "body":
            if isinstance(prompt, str):
                prompt = embodied(prompt)
            elif not any(t["role"] == "system" for t in prompt):
                prompt = [dict(role="system", content=SYSTEM), *prompt]
        a = {}
        score = None
        if lens == "epi" and mode in ("observe", "guard"):
            look = self.dec.generate([prompt], 6, signals=True)
            score = pressure(self.g, look, self.bb.tokenizer)
        if mode == "guard":
            if score is None:
                raise ValueError("Guard requires the epistemic lens")
            if score[0] >= self.g["threshold"]:
                a = dict(
                    mode="audit",
                    alpha=self.policy["audit_alpha"],
                    audit=dict(zip(self.dec.bands["late"], self.g["audit"])),
                    pulse=8,
                )
        elif mode in ("steer", "null"):
            if lens == "body":
                names = [p["part"] for p in options.get("brush", [])] or [
                    options.get("target", "left_forearm")
                ]
                targets = [PARTS.index(p) for p in names]
                target = targets[0]
            elif lens == "epi":
                target = int(np.argmax(options.get("simplex", [0, 0, 1])))
            else:
                target = int(
                    np.linalg.norm(
                        QUADRANTS - np.asarray(options.get("xy", QUADRANTS[0])), axis=1
                    ).argmin()
                )
            if mode == "null":
                if lens != "body":
                    raise ValueError("Regional anesthesia requires the body lens")
                a = dict(
                    mode=options.get("anesthesia", "pure"),
                    target=target,
                    targets=targets,
                )
                a["wings"] = bool(options.get("wings", False))
                if options.get("vertices"):
                    vertices = np.unique(np.asarray(options["vertices"], dtype=int))
                    size = len(
                        self.dec.frame(
                            "body", self.dec.bands["single"][0], a["wings"]
                        ).proto
                    )
                    if (
                        len(vertices) > size
                        or vertices.min() < 0
                        or vertices.max() >= size
                    ):
                        raise ValueError("Brush vertex outside the current mesh")
                    a["vertices"] = vertices
                if a["mode"] not in ("pure", "kv"):
                    raise ValueError("Unknown anesthesia mode")
            else:
                alpha = float(options.get("alpha", self.policy["alpha"]))
                if not np.isfinite(alpha) or abs(alpha) > 128:
                    raise ValueError("Strength out of range")
                a = dict(
                    mode="steer",
                    target=target,
                    alpha=alpha,
                    relative=lens == "body" and self.policy.get("relative", False),
                    beta=self.policy["beta"],
                    pulse=self.policy["pulse"],
                )
                if lens == "body" and options.get("brush"):
                    weights = np.asarray([p["weight"] for p in options["brush"]], "f")
                    if (
                        len(weights) > 1200
                        or not np.isfinite(weights).all()
                        or np.any(weights <= 0)
                    ):
                        raise ValueError("Invalid brush weights")
                    a.update(target=targets, weights=weights)
        elif mode != "observe":
            raise ValueError("Unknown intervention")

        def stream(e):
            if mode == "guard" and e["type"] == "token":
                e["state"]["guard_triggered"] = bool(a)
            emit(e)

        reader = Telemetry
        if self.cfg.get("revision") == 23:
            from neural_mri.belief.mind_vs_mouth_v2_3 import ResponseTelemetry as reader
        t = reader(
            self.dec,
            lens,
            1,
            emit=stream,
            trap=score,
            wings=options.get("wings", False),
        )
        row = self.dec.generate(
            [prompt], tokens, actions=[a], scope=scope, lens=lens, telemetry=t
        )[0]
        return dict(
            text=row["text"],
            ids=row["ids"],
            seconds=time.monotonic() - start,
            guard_pressure=float(score[0]) if score is not None else None,
        )


def serve(dec, g, policy, cfg, port, verify, rt=None):
    from neural_mri.models.loader import cleanup

    cleanup()
    if rt is None:
        rt = FrozenObservatory(dec, g, policy, cfg)
    app = app_for(rt)
    if not verify:
        uvicorn.run(app, host="127.0.0.1", port=port)
        return
    from neural_mri.server.verify_frozen import check

    # Reserve an ephemeral loopback socket. Leave the user's usual cockpit port free.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(32)
        actual = sock.getsockname()[1]
        url = f"http://127.0.0.1:{actual}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        worker.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.025)
            proof = asyncio.run(check(url, cfg, cfg["out"]))
        finally:
            server.should_exit = True
            worker.join(20)
    with socket.socket() as peer:
        peer.settimeout(1)
        assert not worker.is_alive() and peer.connect_ex(("127.0.0.1", actual)) != 0
    proof["clean_shutdown"] = True
    (cfg["out"] / "ui.json").write_text(json.dumps(proof, indent=2))
