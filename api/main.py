"""
api/main.py
─────────────────────────────────────────────────────────────
FastAPI backend for CAD search.

Endpoints:
  POST /search/upload   Upload mesh → get top-k results
  GET  /model/{id}      Get model metadata
  GET  /model/{id}/stl  Serve processed mesh file
  GET  /health          System status + index stats
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# Internal imports
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from embedders.base import EmbedderRegistry, FusedEmbedder
from embedders.physics import (  # noqa: F401 – registers on import
    MinkowskiFunctionalEmbedder,
    ShapeDistributionEmbedder,
    SphericalHarmonicsEmbedder,
    GlobalGeometricEmbedder,
)
from embedders.hunyuan3d import Hunyuan3DEmbedder  # noqa: F401 – registers on import
from indexer.faiss_index import CADIndex

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ─────────────────────────────────────────────────────────────
# Config (override via env vars)
# ─────────────────────────────────────────────────────────────

PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", "data/processed"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", "data/index"))
DB_PATH = Path(os.getenv("DB_PATH", "data/catalogue.db"))
DEFAULT_K = int(os.getenv("DEFAULT_K", "20"))
USE_HUNYUAN = os.getenv("USE_HUNYUAN", "0") == "1"

# ─────────────────────────────────────────────────────────────
# Startup: load indices + embedders
# ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="CAD Semantic Search",
    version="0.1.0",
    description="Upload a mesh → find similar CAD models in ABC dataset",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
_index: CADIndex | None = None
_embedders: dict = {}  # {name: BaseEmbedder}


@app.on_event("startup")
async def startup():
    global _index, _embedders

    _index = CADIndex(INDEX_DIR, DB_PATH)
    _index.load_all()

    # Instantiate physics embedders (always available)
    for name in ["global_geom", "shape_dist", "minkowski", "sph_harmonics"]:
        try:
            _embedders[name] = EmbedderRegistry.get(name)
        except Exception as e:
            log.warning(f"Could not load embedder '{name}': {e}")

    # Optional: Hunyuan3D neural embedder
    if USE_HUNYUAN:
        try:
            from embedders.hunyuan3d import Hunyuan3DEmbedder  # noqa

            _embedders["hunyuan3d"] = EmbedderRegistry.get("hunyuan3d")
            log.info("Hunyuan3D embedder loaded.")
        except Exception as e:
            log.warning(f"Hunyuan3D not available: {e}")

    log.info(f"Available embedders: {list(_embedders.keys())}")
    log.info(f"Available indices:   {list(_index._indices.keys())}")


# ─────────────────────────────────────────────────────────────
# Response models
# ─────────────────────────────────────────────────────────────


class SearchHit(BaseModel):
    model_id: str
    name: str
    score: float
    n_vertices: int
    n_faces: int
    mesh_url: str  # URL to fetch the mesh


class SearchResponse(BaseModel):
    query_model_id: Optional[str]
    results: list[SearchHit]
    embedder_used: str
    n_results: int


class ModelInfo(BaseModel):
    model_id: str
    name: str
    n_vertices: int
    n_faces: int
    surface_area: float
    volume: float
    is_watertight: bool


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────


def _load_uploaded_mesh(data: bytes, filename: str) -> trimesh.Trimesh:
    suffix = Path(filename).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        mesh = trimesh.load(tmp_path, force="mesh")
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
        return mesh
    finally:
        os.unlink(tmp_path)


def _normalize_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    m.vertices -= m.centroid
    s = np.max(np.linalg.norm(m.vertices, axis=1))
    if s > 0:
        m.vertices /= s
    return m


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "embedders": list(_embedders.keys()),
        "indices": _index.stats() if _index else {},
    }


@app.post("/search/upload", response_model=SearchResponse)
async def search_upload(
    file: UploadFile = File(...),
    k: int = Form(DEFAULT_K),
    embedder: str = Form("fused"),  # "fused" or specific embedder name
):
    """
    Upload a mesh file (OBJ, STL, PLY, STEP) and get similar CAD models.
    """
    data = await file.read()
    if len(data) == 0:
        raise HTTPException(400, "Empty file")

    try:
        mesh = _load_uploaded_mesh(data, file.filename)
    except Exception as e:
        raise HTTPException(422, f"Could not parse mesh: {e}")

    mesh = _normalize_mesh(mesh)

    # ── embed query ───────────────────────────────────────────
    if embedder == "fused":
        # Use all available embedders as a fused query
        results = []
        queries = {}
        for name, emb in _embedders.items():
            if name in _index._indices:
                try:
                    queries[name] = emb.embed(mesh)
                except Exception as e:
                    log.warning(f"Embed failed for {name}: {e}")

        if not queries:
            raise HTTPException(503, "No index available for search")

        raw_results = _index.search_fused(queries, k=k)
        embedder_used = "fused:" + "+".join(queries.keys())

    else:
        if embedder not in _embedders:
            raise HTTPException(404, f"Embedder '{embedder}' not available")
        if embedder not in _index._indices:
            raise HTTPException(404, f"No index for embedder '{embedder}'")

        try:
            q = _embedders[embedder].embed(mesh)
        except Exception as e:
            raise HTTPException(500, f"Embedding failed: {e}")

        raw_results = _index.search(embedder, q, k=k)
        embedder_used = embedder

    # ── format response ───────────────────────────────────────
    hits = [
        SearchHit(
            model_id=r.model_id,
            name=r.name,
            score=round(r.score, 4),
            n_vertices=r.n_vertices,
            n_faces=r.n_faces,
            mesh_url=f"/model/{r.model_id}/mesh",
        )
        for r in raw_results
    ]

    return SearchResponse(
        query_model_id=None,
        results=hits,
        embedder_used=embedder_used,
        n_results=len(hits),
    )


@app.get("/model/{model_id}", response_model=ModelInfo)
async def get_model(model_id: str):
    """Get metadata for a specific model."""
    import sqlite3

    conn = sqlite3.connect(str(DB_PATH))
    row = conn.execute(
        "SELECT model_id, name, n_vertices, n_faces, surface_area, volume, is_watertight "
        "FROM models WHERE model_id=?",
        (model_id,),
    ).fetchone()
    conn.close()

    if not row:
        raise HTTPException(404, f"Model '{model_id}' not found")

    return ModelInfo(
        model_id=row[0],
        name=row[1] or model_id,
        n_vertices=row[2] or 0,
        n_faces=row[3] or 0,
        surface_area=row[4] or 0.0,
        volume=row[5] or 0.0,
        is_watertight=bool(row[6]),
    )


@app.get("/model/{model_id}/mesh")
async def get_mesh(model_id: str):
    """Serve the processed mesh file for a model."""
    import sqlite3

    conn = sqlite3.connect(str(DB_PATH))
    row = conn.execute(
        "SELECT mesh_path FROM models WHERE model_id=?",
        (model_id,),
    ).fetchone()
    conn.close()

    if not row or not row[0]:
        raise HTTPException(404, f"No mesh for model '{model_id}'")

    full_path = PROCESSED_DIR / row[0]
    if not full_path.exists():
        raise HTTPException(404, f"Mesh file not found on disk: {full_path}")

    ext = full_path.suffix.lower().lstrip(".")
    media_types = {"stl": "model/stl", "ply": "model/ply", "obj": "model/obj"}
    media_type = media_types.get(ext, "application/octet-stream")

    return FileResponse(
        str(full_path),
        media_type=media_type,
        filename=f"{model_id}.{ext}",
        headers={"X-Mesh-Format": ext},  # frontend can read this
    )


# ─────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
