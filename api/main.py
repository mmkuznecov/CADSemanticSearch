"""
api/main.py
─────────────────────────────────────────────────────────────
FastAPI backend for CAD search.

Endpoints:
  POST /search/upload        Upload mesh -> get top-k results
  GET  /model/{id}           Get model metadata
  GET  /model/{id}/mesh      Serve processed mesh file
  GET  /health               System status + index stats
  POST /features/voxelize    Per-voxel Yarotsky feature data (for 3-D viz)
  POST /feedback             Save comparison feedback entry
  GET  /feedback             List saved feedback entries

Normalisation note
──────────────────
/search/upload  uses _normalize_mesh  (sphere norm, max ||v|| = 1)
                consistent scale for cosine-similarity FAISS search.

/features/voxelize  does NOT normalise here; compute_voxel_features_viz
                    applies _normalize_for_voxels (bbox norm) internally,
                    which fills the voxel grid to +-0.9 in the longest axis.
                    This prevents the sparse-grid issue with flat / elongated
                    parts that unit-sphere norm produces.
"""

from __future__ import annotations

import json as _json
import logging
import os
import tempfile
import uuid as _uuid
from datetime import datetime as _dt
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from embedders.base import EmbedderRegistry, FusedEmbedder
from embedders.physics import (  # noqa: F401 – registers on import
    MinkowskiFunctionalEmbedder,
    ShapeDistributionEmbedder,
    SphericalHarmonicsEmbedder,
    GlobalGeometricEmbedder,
    YarotskyEmbedder,
    compute_voxel_features_viz,
)
from embedders.hunyuan3d import Hunyuan3DEmbedder  # noqa: F401
from indexer.faiss_index import CADIndex

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────

PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", "data/processed"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", "data/index"))
DB_PATH = Path(os.getenv("DB_PATH", "data/catalogue.db"))
DEFAULT_K = int(os.getenv("DEFAULT_K", "20"))
USE_HUNYUAN = os.getenv("USE_HUNYUAN", "0") == "1"

FEEDBACK_DIR = Path(os.getenv("FEEDBACK_DIR", "data/feedback"))

# ─────────────────────────────────────────────────────────────
# App + CORS
# ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="CAD Semantic Search",
    version="0.3.0",
    description="Upload a mesh -> find similar CAD models in ABC dataset",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_index: CADIndex | None = None
_embedders: dict = {}


@app.on_event("startup")
async def startup():
    global _index, _embedders

    _index = CADIndex(INDEX_DIR, DB_PATH)
    _index.load_all()

    for name in ["global_geom", "shape_dist", "minkowski", "sph_harmonics", "yarotsky"]:
        try:
            _embedders[name] = EmbedderRegistry.get(name)
        except Exception as e:
            log.warning(f"Could not load embedder '{name}': {e}")

    if USE_HUNYUAN:
        try:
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
    mesh_url: str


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
# Mesh loading / normalisation helpers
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
    """
    Sphere normalisation: centre on vertex centroid, scale to unit sphere
    (max ||v|| = 1).  Used for FAISS search so cosine similarities are
    comparable across all uploaded meshes.

    NOT used for voxel visualisation — see compute_voxel_features_viz,
    which applies _normalize_for_voxels (bbox norm) internally.
    """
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
    embedder: str = Form("fused"),
):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")

    try:
        mesh = _load_uploaded_mesh(data, file.filename)
    except Exception as e:
        raise HTTPException(422, f"Could not parse mesh: {e}")

    mesh = _normalize_mesh(mesh)  # sphere norm for search

    if embedder == "fused":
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
    return FileResponse(
        str(full_path),
        media_type=media_types.get(ext, "application/octet-stream"),
        filename=f"{model_id}.{ext}",
        headers={"X-Mesh-Format": ext},
    )


# ─────────────────────────────────────────────────────────────
# Voxel feature visualisation
# ─────────────────────────────────────────────────────────────


@app.post("/features/voxelize")
async def voxelize_mesh(
    file: UploadFile = File(...),
    resolution: int = Form(16),
):
    """
    Compute per-voxel Yarotsky features for interactive 3-D visualisation.

    Returns JSON with occupied voxel positions and seven feature channels
    (SA, EV0, EV1, EV2, VAD, EAD, VE) ready for Three.js InstancedMesh.

    Normalisation is handled inside compute_voxel_features_viz:
      - Bbox norm (margin=0.9): fills the grid to +-0.9 in the longest axis.
      - For a 16^3 grid this gives 4–15x more occupied voxels than sphere norm
        for non-spherical parts, and a visually accurate shape impression.

    Parameters
    ----------
    file       : mesh file (STL / OBJ / PLY)
    resolution : grid size per axis, clamped to [4, 32] (default: 16)
    """
    resolution = max(4, min(32, int(resolution)))

    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")

    try:
        # Load raw mesh — DO NOT normalise here.
        # compute_voxel_features_viz applies bbox norm internally.
        mesh = _load_uploaded_mesh(data, file.filename)
    except Exception as e:
        raise HTTPException(422, f"Could not parse mesh: {e}")

    try:
        result = compute_voxel_features_viz(mesh, resolution)
    except Exception as e:
        log.warning(f"Voxelisation failed: {e}")
        raise HTTPException(500, f"Voxelisation failed: {e}")

    return JSONResponse(content=result)


# ─────────────────────────────────────────────────────────────
# Feedback
# ─────────────────────────────────────────────────────────────


@app.post("/feedback")
async def save_feedback(
    query_file: UploadFile = File(...),
    metadata: str = Form(...),
):
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    feedback_id = str(_uuid.uuid4())[:8]
    ts = _dt.utcnow().isoformat()
    mesh_data = await query_file.read()
    ext = Path(query_file.filename or "mesh.stl").suffix.lower().lstrip(".")
    mesh_filename = f"{feedback_id}_query.{ext}"
    mesh_path = FEEDBACK_DIR / mesh_filename
    with open(mesh_path, "wb") as fh:
        fh.write(mesh_data)

    try:
        meta = _json.loads(metadata)
    except Exception:
        meta = {"raw": metadata}

    try:
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tf:
            tf.write(mesh_data)
            tf_path = tf.name
        m = trimesh.load(tf_path, force="mesh")
        os.unlink(tf_path)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(list(m.geometry.values()))
        meta.setdefault("query", {})
        meta["query"].update(
            n_vertices=int(len(m.vertices)),
            n_faces=int(len(m.faces)),
            surface_area=float(m.area),
            is_watertight=bool(m.is_watertight),
        )
    except Exception:
        pass

    payload = {
        "feedback_id": feedback_id,
        "timestamp": ts,
        "query_mesh_file": mesh_filename,
        **meta,
    }
    json_path = FEEDBACK_DIR / f"{feedback_id}.json"
    with open(json_path, "w") as fh:
        _json.dump(payload, fh, indent=2, ensure_ascii=False)

    log.info(f"Feedback saved: {feedback_id}  ({mesh_filename})")
    return {
        "feedback_id": feedback_id,
        "timestamp": ts,
        "files": {"json": str(json_path), "mesh": str(mesh_path)},
    }


@app.get("/feedback")
async def list_feedback(limit: int = 50):
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        FEEDBACK_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    entries = []
    for p in files[:limit]:
        try:
            with open(p) as fh:
                d = _json.load(fh)
            entries.append(
                {
                    "feedback_id": d.get("feedback_id"),
                    "timestamp": d.get("timestamp"),
                    "comment": d.get("comment", ""),
                    "comparison": d.get("comparison", {}),
                    "query": d.get("query", {}),
                }
            )
        except Exception:
            pass
    return {"count": len(entries), "entries": entries}


# ─────────────────────────────────────────────────────────────
# Dev server
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app", host="0.0.0.0", port=8000, reload=True, log_level="info"
    )
