"""Zero-GPU FastAPI Router for CellGemma x Neural MRI (/cellgemma + /api/cellgemma/*).

ZERO-TORCH GUARANTEE:
  Loads only lightweight cached JSON summaries and the compact 8.6 MB
  ``gene_atlas_cache.npz`` via pure NumPy + stdlib (< 0.05 s boot, 0 PyTorch).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from neural_mri.cellgemma import CELLGEMMA_OUT_DIR, FIGURES_DIR, read_json
from neural_mri.cellgemma.gene_atlas import build_curated_hgnc_pathways
from neural_mri.wave3_archives import verify_all_14_archives

STATIC_DIR = Path(__file__).resolve().parents[1] / "server" / "static"


class CellGemmaObservatoryRuntime:
    """Instant-boot zero-GPU runtime serving all 19,881 HGNC genes, Table A.21 & 4-paper synthesis."""

    def __init__(self, out_dir: Path = CELLGEMMA_OUT_DIR):
        self.out_dir = out_dir
        self.fig_dir = out_dir / "figures"
        self.wave1 = read_json(out_dir / "cellgemma_wave1_summary.json")
        self.gene_atlas = read_json(out_dir / "gene_atlas_summary.json")
        self.gpnmb_scout = read_json(out_dir / "gpnmb_scout_summary.json")
        self.theory_bridge = read_json(out_dir / "theory_bridge_summary.json")
        self.wave2_readiness = read_json(out_dir / "wave2_readiness.json")

        cache = np.load(out_dir / "gene_atlas_cache.npz", allow_pickle=False)
        try:
            self.gene_symbols = [str(s) for s in cache["gene_symbols"]]
            self.gene_ids = cache["gene_ids"].astype(np.int64)
            self.is_dedicated = cache["is_dedicated"].astype(bool)
            self.Z_sig = cache["Z_sig_f16"].astype(np.float32)
            self.Z_unit = self.Z_sig / np.clip(np.linalg.norm(self.Z_sig, axis=1, keepdims=True), 1e-8, None)
            self.bsf_top_idx = cache["bsf_top_idx"].astype(np.int32)
            self.bsf_top_r = cache["bsf_top_r_f16"].astype(np.float32)
            self.bsf_top_z = cache["bsf_top_z_f16"].astype(np.float32)
            self.ising_J = cache["ising_J"].astype(np.float32)
            self.ising_comm = cache["ising_comm"].astype(np.int32)
            self.knn_idx = cache["knn_idx"].astype(np.int32)
            self.knn_cos = cache["knn_cos_f16"].astype(np.float32)
            self.sign_plus = cache["sign_cos_plus_f16"].astype(np.float32)
            self.sign_minus = cache["sign_cos_minus_f16"].astype(np.float32)
            self.sign_diff = cache["sign_cos_diff_f16"].astype(np.float32)
            self.tahoe_delta = cache["tahoe_mean_delta_f16"].astype(np.float32)
            self.raw_norms = cache["raw_norms_f16"].astype(np.float32)
        finally:
            cache.close()

        self.sym_to_idx: dict[str, int] = {s.upper(): i for i, s in enumerate(self.gene_symbols)}
        self.gpnmb_idx = self.sym_to_idx.get("GPNMB", 0)
        self.pathways = build_curated_hgnc_pathways(self.gene_symbols)
        self.gene_to_pathways: dict[int, list[str]] = {}
        for pname, idxs in self.pathways.items():
            for gi in idxs:
                self.gene_to_pathways.setdefault(gi, []).append(pname)

        pw_comp = self.gene_atlas["featurizer_benchmark"]["pathway_compactness"]
        self.block_top_genes: dict[str, list[str]] = pw_comp["block_top_genes"]
        self.block_to_pws: dict[int, list[str]] = {}
        for pname, info in pw_comp["per_pathway"].items():
            self.block_to_pws.setdefault(int(info["bsf_top1_block_id"]), []).append(pname)

        self.table_a21_by_gene: dict[str, dict[str, Any]] = {}
        for lead in self.gpnmb_scout["table_a21_leads"]:
            self.table_a21_by_gene[lead["primary_target"].upper()] = lead

        self.wave2_dir = out_dir / "wave2"
        self.depmap_dir = out_dir / "depmap_ablation"

    def _load_wave2_files(self) -> dict[str, Any]:
        """Read precomputed Wave 2 JSON summaries on demand (strictly zero-torch, < 5 ms)."""
        w2_sum_p = self.wave2_dir / "cellgemma_wave2_summary.json"
        m2_p = self.wave2_dir / "live_gpnmb_mri_summary.json"
        m3_p = self.wave2_dir / "cross_kingdom_summary.json"
        bio_p = self.wave2_dir / "bio_perturbation_atlas_64.json"
        if not (w2_sum_p.exists() and m2_p.exists() and m3_p.exists()):
            return {"available": False}
        return {
            "available": True,
            "summary": read_json(w2_sum_p),
            "move2": read_json(m2_p),
            "move3": read_json(m3_p),
            "bio_atlas_64": read_json(bio_p) if bio_p.exists() else None,
        }

    def wave2_payload(self) -> dict[str, Any]:
        return self._load_wave2_files()

    def depmap_ablation_payload(self) -> dict[str, Any]:
        """Read precomputed Track 2C empirical de-texted ablation summary on demand (< 5 ms)."""
        p = self.depmap_dir / "depmap_ablation_summary.json"
        if not p.is_file():
            return {"available": False}
        return {
            "available": True,
            "ablation": read_json(p),
        }

    def summary_payload(self) -> dict[str, Any]:
        w2_sum_p = self.wave2_dir / "cellgemma_wave2_summary.json"
        w2_brief = read_json(w2_sum_p) if w2_sum_p.exists() else None
        dm_p = self.depmap_dir / "depmap_ablation_summary.json"
        arch14 = verify_all_14_archives(full_hash=False)
        return {
            "wave1": self.wave1,
            "wave2_available": bool(w2_brief is not None),
            "depmap_ablation_available": bool(dm_p.is_file()),
            "wave2_headlines": w2_brief.get("key_headlines") if w2_brief else None,
            "wave2_archives_12": w2_brief.get("archives_exit") if w2_brief else None,
            "archives_14": arch14,
            "gene_atlas": {
                "vocab_audit": self.gene_atlas["vocab_audit"],
                "cone_opening_audit": self.gene_atlas["cone_opening_audit"],
                "marchenko_pastur_bulk_audit": self.gene_atlas["spectral_factoredness"]["marchenko_pastur_bulk_audit"],
                "ple_depth_emergence": {
                    k: v for k, v in self.gene_atlas["ple_depth_emergence"].items() if k != "layers"
                },
                "featurizer_benchmark": {
                    "bsf": self.gene_atlas["featurizer_benchmark"]["bsf"],
                    "sae": self.gene_atlas["featurizer_benchmark"]["sae"],
                    "mean_bsf_n80": self.gene_atlas["featurizer_benchmark"]["pathway_compactness"]["mean_bsf_n80"],
                    "mean_sae_n80": self.gene_atlas["featurizer_benchmark"]["pathway_compactness"]["mean_sae_n80"],
                    "mean_fragmentation_ratio": self.gene_atlas["featurizer_benchmark"]["pathway_compactness"]["mean_fragmentation_ratio"],
                    "global_block_stable_rank_median": self.gene_atlas["featurizer_benchmark"]["pathway_compactness"]["global_block_stable_rank_median"],
                    "per_pathway": self.gene_atlas["featurizer_benchmark"]["pathway_compactness"]["per_pathway"],
                },
                "block_ising_interactome": self.gene_atlas["block_ising_interactome"],
            },
            "gpnmb_scout": self.gpnmb_scout,
            "theory_bridge": self.theory_bridge,
            "wave2_readiness": self.wave2_readiness,
            "featured_genes": ["GPNMB", "EPHA2", "BCL2L1", "SYK", "MMP2", "BMPR1B", "PPARA", "PIK3CB", "TP53", "SLC7A11", "CD274", "MITF"],
        }

    def search_genes(self, q: str, limit: int = 25) -> list[dict[str, Any]]:
        query = q.strip().upper()
        if not query:
            picks = ["GPNMB", "EPHA2", "BCL2L1", "SYK", "MMP2", "BMPR1B", "PPARA", "PIK3CB", "TP53", "SLC7A11", "CD274", "MITF"]
            out = []
            for sym in picks:
                if sym in self.sym_to_idx:
                    i = self.sym_to_idx[sym]
                    out.append(self._compact_gene_row(i))
            return out[:limit]

        prefix = []
        contains = []
        for i, sym in enumerate(self.gene_symbols):
            u = sym.upper()
            if u == query:
                prefix.insert(0, i)
            elif u.startswith(query):
                prefix.append(i)
            elif query in u:
                contains.append(i)
        ordered = (prefix + contains)[:limit]
        return [self._compact_gene_row(i) for i in ordered]

    def _compact_gene_row(self, idx: int) -> dict[str, Any]:
        return {
            "symbol": self.gene_symbols[idx],
            "vocab_id": int(self.gene_ids[idx]),
            "primary_block": int(self.bsf_top_idx[idx, 0]),
            "pathways": self.gene_to_pathways.get(idx, []),
            "cos_gpnmb": round(float(self.Z_unit[idx] @ self.Z_unit[self.gpnmb_idx]), 4),
        }

    def gene_payload(self, symbol: str) -> dict[str, Any]:
        key = symbol.strip().upper()
        if key not in self.sym_to_idx:
            raise KeyError(f"Unknown HGNC gene symbol: {symbol}")
        idx = self.sym_to_idx[key]

        # Active 4D GrassmannianBSF blocks + coupled Ising neighbor blocks
        blocks = []
        for slot in range(self.bsf_top_idx.shape[1]):
            b = int(self.bsf_top_idx[idx, slot])
            j_row = self.ising_J[b].copy()
            j_row[b] = -999.0
            top_j = np.argsort(j_row)[-3:][::-1]
            blocks.append(
                {
                    "block_id": b,
                    "rank_in_gene": slot + 1,
                    "norm_r": round(float(self.bsf_top_r[idx, slot]), 4),
                    "coords_4d": [round(float(x), 4) for x in self.bsf_top_z[idx, slot]],
                    "ising_community": int(self.ising_comm[b]),
                    "enriched_pathways": self.block_to_pws.get(b, []),
                    "top_genes": self.block_top_genes.get(str(b), [])[:6],
                    "top_ising_linked_blocks": [
                        {"block_id": int(nb), "J_gh": round(float(j_row[nb]), 4)}
                        for nb in top_j
                    ],
                }
            )

        # Nearest 15 denoised neighbors (with shared BSF block indicator)
        g_blk_set = {b["block_id"] for b in blocks}
        neighbors = []
        for ni, ncos in zip(self.knn_idx[idx], self.knn_cos[idx]):
            ni_i = int(ni)
            nb_blks = [int(x) for x in self.bsf_top_idx[ni_i]]
            neighbors.append(
                {
                    "symbol": self.gene_symbols[ni_i],
                    "cos": round(float(ncos), 4),
                    "primary_block": nb_blks[0],
                    "shared_blocks": sorted(g_blk_set & set(nb_blks)),
                    "pathways": self.gene_to_pathways.get(ni_i, []),
                }
            )

        return {
            "symbol": self.gene_symbols[idx],
            "vocab_id": int(self.gene_ids[idx]),
            "is_dedicated_token": bool(self.is_dedicated[idx]),
            "raw_embed_norm": round(float(self.raw_norms[idx]), 4),
            "tahoe_mean_delta": round(float(self.tahoe_delta[idx]), 5),
            "cos_gpnmb_denoised": round(float(self.Z_unit[idx] @ self.Z_unit[self.gpnmb_idx]), 4),
            "sign_coupling": {
                "cos_plus_token": round(float(self.sign_plus[idx]), 5),
                "cos_minus_token": round(float(self.sign_minus[idx]), 5),
                "cos_plus_minus_diff": round(float(self.sign_diff[idx]), 5),
                "bias_direction": "+UP" if float(self.sign_diff[idx]) >= 0 else "-DOWN",
            },
            "curated_pathways": self.gene_to_pathways.get(idx, []),
            "table_a21_entry": self.table_a21_by_gene.get(key),
            "active_bsf_blocks": blocks,
            "nearest_neighbors": neighbors,
        }

    def pathway_payload(self, name: str) -> dict[str, Any]:
        per_pw = self.gene_atlas["featurizer_benchmark"]["pathway_compactness"]["per_pathway"]
        matched = None
        for k in per_pw:
            if k.lower() == name.strip().lower():
                matched = k
                break
        if matched is None:
            raise KeyError(f"Unknown pathway: {name}")
        idxs = self.pathways[matched]
        return {
            "pathway": matched,
            "metrics": per_pw[matched],
            "genes": [self._compact_gene_row(i) for i in idxs],
        }


def build_cellgemma_router(out_dir: Path = CELLGEMMA_OUT_DIR) -> APIRouter:
    """Build zero-GPU FastAPI router for /cellgemma and /api/cellgemma/*."""
    rt = CellGemmaObservatoryRuntime(out_dir=out_dir)
    router = APIRouter(tags=["cellgemma"])

    @router.get("/cellgemma")
    def cellgemma_page():
        return FileResponse(STATIC_DIR / "cellgemma.html")

    @router.get("/api/cellgemma/summary")
    def cellgemma_summary():
        return rt.summary_payload()

    @router.get("/api/cellgemma/wave2")
    def cellgemma_wave2():
        return rt.wave2_payload()

    @router.get("/api/cellgemma/depmap-ablation")
    def cellgemma_depmap_ablation():
        return rt.depmap_ablation_payload()

    @router.get("/api/cellgemma/search")
    def cellgemma_search(q: str = Query(default=""), limit: int = Query(default=25, ge=1, le=100)):
        return {"query": q, "results": rt.search_genes(q, limit=limit)}

    @router.get("/api/cellgemma/gene/{symbol}")
    def cellgemma_gene(symbol: str):
        try:
            return rt.gene_payload(symbol)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.get("/api/cellgemma/pathway/{name}")
    def cellgemma_pathway(name: str):
        try:
            return rt.pathway_payload(name)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.get("/api/cellgemma/figures/{filename}")
    def cellgemma_figure(filename: str):
        safe = Path(filename).name
        fp = rt.fig_dir / safe
        if not fp.is_file() or fp.suffix != ".svg":
            raise HTTPException(404, f"Unknown CellGemma figure: {filename}")
        return FileResponse(fp, media_type="image/svg+xml")

    return router
