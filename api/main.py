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
  POST /features/voxelize_by_id  Same, but by catalogue id
  POST /align                    Rigid mesh-to-mesh alignment
  POST /feedback                 Save comparison feedback entry
  GET  /feedback                 List saved feedback entries

Normalisation
─────────────
/search/upload          uses common.normalize.unit_sphere
/features/voxelize[_by_id]  delegates to compute_voxel_features_viz, which
                        applies common.normalize.unit_bbox internally.
/align                  uses common.normalize.for_display, which mirrors
                        the React UI's geo.center() + geo.scale(1.8/maxDim)
                        on BOTH meshes — the returned 4×4 matrix can be
                        applied directly to the client BufferGeometry.
"""

from __future__ import annotations

import json as _json
import logging
import os
import sys
import uuid as _uuid
from datetime import datetime as _dt
from pathlib import Path
from typing import Optional

import trimesh
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# Make project root importable when running with `uvicorn api.main:app`
sys.path.insert(0, str(Path(__file__).parent.parent))

# Importing the embedders package auto-registers everything.
import embedders  # noqa: F401
from embedders.base import EmbedderRegistry
from embedders.physics import compute_voxel_features_viz
from embedders.registration import align_meshes, load_points_by_id
from indexer import CADIndex

from common import db as catalog_db
from common.mesh_io import load_mesh, load_mesh_from_bytes
from common.normalize import for_display, unit_sphere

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
    version="0.5.0",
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

    wanted = ["global_geom", "shape_dist", "minkowski", "sph_harmonics", "yarotsky"]
    if USE_HUNYUAN:
        wanted.append("hunyuan3d")
    for name in wanted:
        try:
            _embedders[name] = EmbedderRegistry.get(name)
        except Exception as e:
            log.warning(f"Could not load embedder '{name}': {e}")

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
# Helpers (thin — most of the work moved to common.*)
# ─────────────────────────────────────────────────────────────


def _load_target_mesh(model_id: str) -> trimesh.Trimesh:
    """Look up a catalogue model_id and return its parsed mesh."""
    rel = catalog_db.get_mesh_path(DB_PATH, model_id)
    if not rel:
        raise HTTPException(404, f"No mesh for model '{model_id}'")
    full = PROCESSED_DIR / rel
    if not full.exists():
        raise HTTPException(404, f"Mesh file not found on disk: {full}")
    mesh = load_mesh(full)
    if mesh is None:
        raise HTTPException(500, f"Could not parse target mesh: {full}")
    return mesh


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────


@app.get("/health")
async def health():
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
        mesh = load_mesh_from_bytes(data, file.filename)
    except Exception as e:
        raise HTTPException(422, f"Could not parse mesh: {e}")

    mesh = unit_sphere(mesh)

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
    row = catalog_db.get_model(DB_PATH, model_id)
    if row is None:
        raise HTTPException(404, f"Model '{model_id}' not found")
    return ModelInfo(
        model_id=row.model_id,
        name=row.name,
        n_vertices=row.n_vertices,
        n_faces=row.n_faces,
        surface_area=row.surface_area,
        volume=row.volume,
        is_watertight=row.is_watertight,
    )


@app.get("/model/{model_id}/mesh")
async def get_mesh(model_id: str):
    rel = catalog_db.get_mesh_path(DB_PATH, model_id)
    if not rel:
        raise HTTPException(404, f"No mesh for model '{model_id}'")
    full = PROCESSED_DIR / rel
    if not full.exists():
        raise HTTPException(404, f"Mesh file not found on disk: {full}")
    ext = full.suffix.lower().lstrip(".")
    media_types = {"stl": "model/stl", "ply": "model/ply", "obj": "model/obj"}
    return FileResponse(
        str(full),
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
        mesh = load_mesh_from_bytes(data, file.filename)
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
    """Same as /features/voxelize but for a catalogue mesh."""
    resolution = max(4, min(32, int(resolution)))
    mesh = _load_target_mesh(model_id)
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
    """Find the rigid transform aligning `source_file` onto `target_model_id`.

    Operates in the client display frame so the returned matrix can be
    applied directly to the React BufferGeometry after its existing
    .center() + .scale(). See common.normalize.for_display for details.
    """
    data = await source_file.read()
    if not data:
        raise HTTPException(400, "Empty source file")
    try:
        source = load_mesh_from_bytes(data, source_file.filename)
    except Exception as e:
        raise HTTPException(422, f"Could not parse source mesh: {e}")

    source_disp = for_display(source)

    # Try precomputed target points first; fall back to live sampling.
    target_points = load_points_by_id(target_model_id, POINTCLOUDS_DIR)
    try:
        if target_points is not None:
            # Cache hit: skip target mesh load + sampling entirely.
            result = align_meshes(
                source_disp,
                target=None,
                target_points=target_points,
                n_points=int(n_points),
                trimmed_ratio=float(trimmed_ratio),
                rotation_only=bool(rotation_only),
            )
        else:
            target_disp = for_display(_load_target_mesh(target_model_id))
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

    # Best-effort: enrich metadata with query mesh stats. Failure here
    # shouldn't break the save, since the raw mesh is already on disk.
    try:
        m = load_mesh_from_bytes(mesh_data, query_file.filename or "mesh.stl")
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
