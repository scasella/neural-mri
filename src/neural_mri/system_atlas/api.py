"""FastAPI backend for the Periodic Table of Universal System Mechanics (/periodic-table).

Zero PyTorch / zero GPU imports at server startup. Serves strictly from locked JSON artifacts:
  - GET /periodic-table                       -> Interactive 3-panel Periodic Table & Encyclopedia Cockpit
  - GET /api/system-atlas/summary             -> Complete summary payload (Corpus, Quotient Flip, Ising, Belief, Remedy Law, LODO, Causal Patching, Encyclopedia)
  - GET /api/system-atlas/scatter             -> 512 case coordinates for Raw Domain Islands vs LEACE Quotient Periodic Table
  - GET /api/system-atlas/twins               -> Cross-domain twins lookup for all 128 unseen Software & PowerGrid outages
  - GET /api/system-atlas/element/{short_id}  -> Full encyclopedia page payload for one element (A1..A8)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from neural_mri.system_atlas import ROOT, load_config, read_json

STATIC_DIR = Path(__file__).resolve().parents[1] / "server" / "static"


class SystemAtlasRuntime:
    """Zero-GPU cached artifact runtime serving the /periodic-table observatory."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.out = Path(cfg["out"])
        self.corpus_audit = self._load_opt("corpus_audit_summary.json")
        self.harvest = self._load_opt("dual_harvest_summary.json")
        self.quotient = self._load_opt("quotient_atlas_summary.json")
        self.belief = self._load_opt("belief_manifold_summary.json")
        self.remedy = self._load_opt("remedy_law_summary.json")
        self.causal = self._load_opt("causal_patching_summary.json")
        self.encyclopedia = self._load_opt("encyclopedia_elements.json")
        self.scatter = self._load_opt("atlas_scatter_points.json", default=[])
        self.twins = self._load_opt("cross_domain_twins.json")
        v1_1_path = ROOT / "artifacts" / "system_atlas_v1_1" / "counter_torque_v1_1_summary.json"
        self.v1_1 = read_json(v1_1_path) if v1_1_path.is_file() else {}

    def _load_opt(self, fname: str, default: Any = None) -> Any:
        p = self.out / fname
        if p.is_file():
            return read_json(p)
        return {} if default is None else default

    def summary_payload(self) -> dict[str, Any]:
        return {
            "corpus_audit": self.corpus_audit,
            "harvest": self.harvest,
            "quotient": self.quotient,
            "belief": self.belief,
            "remedy": self.remedy,
            "v1_1": self.v1_1,
            "causal": self.causal,
            "encyclopedia": self.encyclopedia,
        }


def build_system_atlas_router(cfg: dict[str, Any]) -> APIRouter:
    rt = SystemAtlasRuntime(cfg)
    router = APIRouter()

    @router.get("/periodic-table")
    def periodic_table_page() -> FileResponse:
        page = STATIC_DIR / "periodic_table.html"
        if not page.is_file():
            raise HTTPException(status_code=404, detail="periodic_table.html not found")
        return FileResponse(page)

    @router.get("/api/system-atlas/summary")
    def api_summary() -> dict[str, Any]:
        return rt.summary_payload()

    @router.get("/api/system-atlas/scatter")
    def api_scatter() -> dict[str, Any]:
        return {
            "points": rt.scatter,
            "flip": rt.quotient.get("periodic_table_flip", {}),
            "ising_top_edges_qwen": rt.quotient.get("block_ising", {}).get("qwen", {}).get("top_edges", []),
            "ising_alignment": rt.quotient.get("block_ising", {}).get("cross_species_alignment", {}),
        }

    @router.get("/api/system-atlas/twins")
    def api_twins() -> dict[str, Any]:
        return {
            "consensus": rt.twins.get("quotient_consensus", []),
            "qwen": rt.twins.get("quotient_qwen", []),
            "granite": rt.twins.get("quotient_granite", []),
        }

    @router.get("/api/system-atlas/v1-1")
    def api_v1_1() -> dict[str, Any]:
        return rt.v1_1

    @router.get("/api/system-atlas/element/{code}")
    def api_element(code: str) -> dict[str, Any]:
        c_up = code.strip().upper()
        for el in rt.encyclopedia.get("elements", []):
            if el["short_code"].upper() == c_up or el["symbol"].upper() == c_up:
                return el
        raise HTTPException(status_code=404, detail=f"Element {code!r} not found")

    return router


def create_system_atlas_app(cfg: dict[str, Any] | None = None) -> FastAPI:
    if cfg is None:
        cfg = load_config(ROOT / "configs" / "system_atlas_primary.yaml")
    app = FastAPI(title="Periodic Table of Universal System Mechanics")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.include_router(build_system_atlas_router(cfg))

    @app.get("/")
    def root_redirect() -> FileResponse:
        return FileResponse(STATIC_DIR / "periodic_table.html")

    return app
