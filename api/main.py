"""
api/main.py
─────────────────────────────────────────────────────────────
FastAPI backend for CAD search.

Endpoints
─────────
  POST /search/upload            Upload mesh -> get top-k results
  GET  /model/{id}               Get model metadata
  GET  /model/{id}/mesh          Serve processed mesh file
  GET  /health                   System status + index stats
  POST /features/voxelize        Per-voxel Yarotsky feature data (upload)
  POST /features/voxelize_by_id  Same, but by catalogue id  ← NEW
  POST /align                    Rigid mesh-to-mesh alignment       ← NEW
  POST /feedback                 Save comparison feedback entry
  GET  /feedback                 List saved feedback entries

Normalisation
─────────────
/search/upload  uses _normalize_mesh  (sphere norm, max ||v|| = 1)
                consistent scale for cosine-similarity FAISS search.

/features/voxelize[_by_id]
                does NOT normalise here; compute_voxel_features_viz
                applies _normalize_for_voxels (bbox norm) internally.

/align          uses _normalize_for_display, which mirrors the React UI's
                geo.center() + geo.scale(1.8/maxDim) on BOTH meshes — this
                way the 4×4 matrix returned can be applied directly to
                the client geometry without further coord-frame fixups.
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
from embedders.registration import (  # ← NEW
    align_meshes,
    load_points_by_id,
    normalize_for_display,
)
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

# Pre-computed point clouds for /align (built by scripts/build_pointclouds.py).
# If this directory exists and contains {shard}/{model_id}.npy, /align will
# load target points from it; otherwise it falls back to live sampling.
POINTCLOUDS_DIR = Path(os.getenv("POINTCLOUDS_DIR", "data/processed/pointclouds"))

FEEDBACK_DIR = Path(os.getenv("FEEDBACK_DIR", "data/feedback"))

# ─────────────────────────────────────────────────────────────
# App + CORS
# ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="CAD Semantic Search",
    version="0.4.0",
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
    (max ||v|| = 1).  Used for FAISS search.
    """
    m = mesh.copy()
    m.vertices -= m.centroid
    s = np.max(np.linalg.norm(m.vertices, axis=1))
    if s > 0:
        m.vertices /= s
    return m


def _normalize_for_display(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Compat shim: forwards to embedders.registration.normalize_for_display.

    The canonical implementation lives in registration.py so the API,
    the build_pointclouds script, and the alignment module all use
    exactly the same display frame.
    """
    return normalize_for_display(mesh)


def _load_target_mesh_by_id(model_id: str) -> trimesh.Trimesh:
    """Look up a catalogue model_id and return its parsed mesh."""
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
    try:
        mesh = trimesh.load(str(full_path), force="mesh")
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
        return mesh
    except Exception as e:
        raise HTTPException(500, f"Could not parse target mesh: {e}")


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    # Count cached point clouds (cheap dir scan)
    pc_cached = 0
    if POINTCLOUDS_DIR.exists():
        try:
            pc_cached = sum(1 for _ in POINTCLOUDS_DIR.rglob("*.npy"))
        except Exception:
            pc_cached = 0
    return {
        "status": "ok",
        "embedders": list(_embedders.keys()),
        "indices": _index.stats() if _index else {},
        "pointclouds": {
            "dir": str(POINTCLOUDS_DIR),
            "exists": POINTCLOUDS_DIR.exists(),
            "n_cached": pc_cached,
        },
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

    mesh = _normalize_mesh(mesh)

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
    """Per-voxel Yarotsky features for an uploaded mesh."""
    resolution = max(4, min(32, int(resolution)))

    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")

    try:
        mesh = _load_uploaded_mesh(data, file.filename)
    except Exception as e:
        raise HTTPException(422, f"Could not parse mesh: {e}")

    try:
        result = compute_voxel_features_viz(mesh, resolution)
    except Exception as e:
        log.warning(f"Voxelisation failed: {e}")
        raise HTTPException(500, f"Voxelisation failed: {e}")

    return JSONResponse(content=result)


@app.post("/features/voxelize_by_id")
async def voxelize_by_id(
    model_id: str = Form(...),
    resolution: int = Form(16),
):
    """
    Same as `/features/voxelize` but for a catalogue mesh.
    Used by the side-by-side voxel feature comparison view so the
    comparison mesh doesn't need to be re-uploaded by the client.
    """
    resolution = max(4, min(32, int(resolution)))
    mesh = _load_target_mesh_by_id(model_id)
    try:
        result = compute_voxel_features_viz(mesh, resolution)
    except Exception as e:
        log.warning(f"Voxelisation by id failed: {e}")
        raise HTTPException(500, f"Voxelisation failed: {e}")
    result["model_id"] = model_id
    return JSONResponse(content=result)


# ─────────────────────────────────────────────────────────────
# Mesh alignment
# ─────────────────────────────────────────────────────────────


@app.post("/align")
async def align_endpoint(
    source_file: UploadFile = File(...),
    target_model_id: str = Form(...),
    rotation_only: bool = Form(False),
    n_points: int = Form(4096),
    trimmed_ratio: float = Form(0.8),
):
    """
    Find the rigid transform aligning the uploaded `source_file` onto the
    catalogue mesh `target_model_id`.

    Operates in the **client display frame** (mesh-centered, max-bbox-dim
    scaled to 1.8) so the returned matrix can be applied directly to the
    React `BufferGeometry` after its existing `.center()` + `.scale()`.

    Pipeline (see embedders/registration.py):
      1. Sample 16384 surface points per mesh, FPS-subsample to n_points.
      2. PCA coarse: try 4 axis-flip candidates (det=+1), pick lowest RMS.
      3. Trimmed ICP (default keep-ratio 0.8) refines the body alignment
         while ignoring asymmetric attachments.

    Form fields
    ───────────
    source_file       : uploaded mesh (STL / OBJ / PLY)
    target_model_id   : catalogue id of the comparison mesh
    rotation_only     : true → suppress translation. Used by the
                        "Align rotation" checkbox: re-orient the source
                        without moving it across the canvas.
    n_points          : surface samples per mesh after FPS subsampling.
    trimmed_ratio     : ICP correspondence keep ratio. Defaults to 0.8 —
                        lower values are more robust to asymmetric
                        attachments but can converge to wrong local
                        minima on strong partial overlap.

    Returns
    ───────
    JSON
        matrix         : list[16] row-major 4x4 source→target transform
        rms_initial    : NN RMS before alignment
        rms_pca        : NN RMS after PCA coarse step
        rms_final      : NN RMS after ICP refinement
        pca_signs      : (s0, s1, s2) eigenvector signs of chosen candidate
        iterations     : ICP iteration count
        n_points       : actual samples per mesh used
        fpsample_used  : whether fpsample-accelerated FPS was used
        target_cached  : whether pre-computed target points were used
        source_cached  : always false (source is always uploaded fresh)
    """
    data = await source_file.read()
    if not data:
        raise HTTPException(400, "Empty source file")
    try:
        source = _load_uploaded_mesh(data, source_file.filename)
    except Exception as e:
        raise HTTPException(422, f"Could not parse source mesh: {e}")

    # Normalise source to display frame
    source_disp = _normalize_for_display(source)

    # ── Try precomputed target points first ─────────────────
    target_points = load_points_by_id(target_model_id, POINTCLOUDS_DIR)

    try:
        if target_points is not None:
            # Cache hit: skip target mesh load + sampling entirely.
            # target_points are already in the display frame (written by
            # build_pointclouds.py using the same normalize_for_display).
            result = align_meshes(
                source_disp,
                target=None,
                target_points=target_points,
                n_points=int(n_points),
                trimmed_ratio=float(trimmed_ratio),
                rotation_only=bool(rotation_only),
            )
        else:
            # Cache miss: live-sample the target.
            target = _load_target_mesh_by_id(target_model_id)
            target_disp = _normalize_for_display(target)
            result = align_meshes(
                source_disp,
                target_disp,
                n_points=int(n_points),
                trimmed_ratio=float(trimmed_ratio),
                rotation_only=bool(rotation_only),
            )
    except Exception as e:
        log.warning(f"Alignment failed: {e}")
        raise HTTPException(500, f"Alignment failed: {e}")

    log.info(
        f"Align {source_file.filename} → {target_model_id}: "
        f"RMS {result['rms_initial']:.3f} → {result['rms_pca']:.3f} → "
        f"{result['rms_final']:.4f}  ({result['iterations']} iters, "
        f"rot_only={rotation_only}, "
        f"target_cached={result.get('target_cached', False)})"
    )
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
