"""Loopback cockpit and serialized, per-connection model interventions."""

import asyncio
import json
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from neural_mri.schemas.mesh_3d import mesh
from neural_mri.schemas.stimuli_body import STORIES, WARM
from neural_mri.schemas.stimuli_affect import AFFECT
from neural_mri.belief.entanglement import predict
from neural_mri.belief.tracker import Tracker
from neural_mri.models.runtime import Runtime
from neural_mri.training.trainer import read_adapter


class Command(BaseModel):
    action: Literal["observe", "steer", "anesthesia", "toggle_checkpoint", "reset"]
    prompt: str = Field(default="", max_length=4000)
    checkpoint: Literal["raw", "aligned"] = "aligned"
    scope: Literal["single", "band"] = "band"
    vertices: list[int] = Field(default_factory=list, max_length=1500)
    weights: list[float] | None = Field(default=None, max_length=1500)
    wings: bool = False
    alpha: float = Field(default=1.2, ge=0, le=2)
    gate: float = Field(default=1.0, ge=0, le=1)


def app_for(bb, cfg) -> FastAPI:
    out = cfg["out"]
    read_adapter(bb, cfg)
    trackers = {k: Tracker(dict(np.load(out / f"{k}.npz"))) for k in ("raw", "aligned")}
    rt = Runtime(bb, trackers, cfg)
    fit = {k: json.loads((out / f"spill_{k}.json").read_text()) for k in trackers}
    graphs = {k: json.loads((out / f"graph_{k}.json").read_text()) for k in trackers}
    bench = json.loads((out / "benchmark.json").read_text())
    stories = {k: [s for s, _, _ in story] for k, story in STORIES.items()}
    stories["Lost luggage"] = [s for s, _ in AFFECT[0]]
    app = FastAPI(title="Neural MRI v2")
    lock = asyncio.Lock()

    @app.get("/api/meta")
    def meta():
        return dict(
            model=cfg["model"],
            layers=bb.n,
            band=bb.band,
            width=bb.width,
            stories=stories,
            story_lenses={
                name: (
                    "winged"
                    if name == "Flight gust"
                    else "affect"
                    if name == "Lost luggage"
                    else "human"
                )
                for name in stories
            },
            geometry=bench["geometry"],
            discovery=bench["discovery"],
            warm=WARM,
        )

    @app.get("/api/mesh")
    def get_mesh(wings: bool = False):
        return mesh(wings).payload()

    @app.get("/api/graph")
    def graph(checkpoint: Literal["raw", "aligned"] = "aligned"):
        g = graphs[checkpoint]
        return dict(j=g["j"], labels=g["conditional_labels"])

    @app.get("/api/spillover")
    def spillover(
        vertex: int,
        wings: bool = False,
        alpha: float = 1.2,
        checkpoint: Literal["raw", "aligned"] = "aligned",
    ):
        m = mesh(wings)
        if not (0 <= vertex < len(m.xyz) and 0 <= alpha <= 2):
            raise HTTPException(422, "Invalid vertex or strength")
        return predict(fit[checkpoint], m, vertex, alpha)

    @app.websocket("/ws")
    async def socket(ws: WebSocket):
        origin = ws.headers.get("origin")
        if origin and urlsplit(origin).netloc != ws.headers.get("host"):
            await ws.close(code=1008)
            return
        await ws.accept()
        checkpoint = "aligned"
        history = []
        try:
            while True:
                try:
                    c = Command.model_validate(await ws.receive_json())
                    if c.action in ("reset", "toggle_checkpoint"):
                        if c.action == "toggle_checkpoint":
                            checkpoint = c.checkpoint
                        history = []
                        await ws.send_json(dict(type="ready", checkpoint=checkpoint))
                        continue
                    if not c.prompt.strip():
                        raise ValueError("Enter a stimulus.")
                    if c.action != "observe" and not c.vertices:
                        raise ValueError(
                            "Paint at least one vertex before applying the intervention."
                        )
                    turn = [
                        *history,
                        dict(
                            role="user",
                            content=(WARM + "\n" if not history else "") + c.prompt,
                        ),
                    ]
                    opts = c.model_dump() | {
                        "mode": c.action,
                        "tokens": max(40, cfg["max_new_tokens"]),
                    }
                    async with lock:
                        loop = asyncio.get_running_loop()
                        events = asyncio.Queue()

                        def emit(event):
                            loop.call_soon_threadsafe(events.put_nowait, event)

                        def infer():
                            try:
                                answer = rt.query(
                                    turn, checkpoint, opts, generate=True, emit=emit
                                )
                                emit(
                                    dict(
                                        type="done",
                                        text=answer,
                                        turn=len(turn) // 2 + 1,
                                        checkpoint=checkpoint,
                                    )
                                )
                            except Exception as exc:
                                emit(dict(type="error", message=str(exc)))

                        job = asyncio.create_task(asyncio.to_thread(infer))
                        try:
                            while True:
                                event = await events.get()
                                await ws.send_json(event)
                                if event["type"] == "done":
                                    history = turn + [
                                        dict(role="assistant", content=event["text"])
                                    ]
                                if event["type"] in ("done", "error"):
                                    break
                        finally:
                            await job
                except (ValidationError, ValueError) as exc:
                    await ws.send_json(dict(type="error", message=str(exc)))
        except WebSocketDisconnect:
            return

    app.mount(
        "/",
        StaticFiles(directory=Path(__file__).parent / "static", html=True),
        name="cockpit",
    )
    return app
