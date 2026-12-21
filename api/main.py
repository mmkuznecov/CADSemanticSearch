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

import hashlib
import json as _json
import logging
import os
import uuid as _uuid
from contextlib import asynccontextmanager
from datetime import datetime as _dt
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal, Optional

import numpy as np
import trimesh
from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

# Importing the embedders package auto-registers everything.
import embedders  # noqa: F401
from common import db as catalog_db
from common.mesh_io import load_mesh, load_mesh_from_bytes, surface_genus
from common.normalize import for_display, unit_sphere
from embedders.base import EmbedderRegistry
from embedders.physics import compute_voxel_features_viz
from embedders.registration import align_meshes, load_points_by_id
from indexer import CADIndex
from scripts.duplicates import candidate_pairs
from scripts.fit_weights import MIN_RATINGS, fit_rows, read_entries, training_rows

from .search import DEFAULT_WEIGHTS, channel_weights, mirror, search, target_cloud, target_genus

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────

ROOT = Path(os.getenv("CAD_DATA", "data"))
PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", ROOT / "processed"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", ROOT / "index"))
DB_PATH = Path(os.getenv("DB_PATH", ROOT / "catalogue.db"))
DEFAULT_K = int(os.getenv("DEFAULT_K", "20"))
USE_HUNYUAN = os.getenv("USE_HUNYUAN", "0") == "1"

# Pre-computed point clouds for /align (built by scripts/build_pointclouds.py).
# If this directory exists and contains {shard}/{model_id}.npy, /align will
# load target points from it; otherwise it falls back to live sampling.
POINTCLOUDS_DIR = Path(os.getenv("POINTCLOUDS_DIR", ROOT / "processed/pointclouds"))
FEEDBACK_DIR = Path(os.getenv("FEEDBACK_DIR", ROOT / "feedback"))

# ─────────────────────────────────────────────────────────────
# App + CORS
# ─────────────────────────────────────────────────────────────

_vectors = {}
_lock = Lock()
_weights = dict(DEFAULT_WEIGHTS)


@asynccontextmanager
async def lifespan(app):
    startup()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="CAD Semantic Search",
    version="0.6.0",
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


def startup():
    global _index, _embedders

    _vectors.clear()
    target_cloud.cache_clear()
    target_genus.cache_clear()
    _embedders.clear()
    _weights.clear()
    _weights.update(DEFAULT_WEIGHTS)
    if (INDEX_DIR / "weights.json").is_file():
        custom = _json.loads((INDEX_DIR / "weights.json").read_text())
        if not all(
            isinstance(w, (int, float)) and np.isfinite(w) and w > 0 for w in custom.values()
        ):
            raise ValueError("Weights must be positive finite numbers")
        _weights.update(custom)
    _index = CADIndex(INDEX_DIR, DB_PATH)
    _index.load_all()

    wanted = ["global_geom", "shape_dist", "minkowski", "sph_harmonics", "yarotsky"]
    if USE_HUNYUAN:
        wanted.append("hunyuan3d")
    for name in wanted:
        if name not in _index._indices:
            continue
        try:
            instance = EmbedderRegistry.get(name)
            if instance.dim != _index._indices[name].d:
                raise ValueError("Index dimension mismatch")
            _embedders[name] = instance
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
    components: dict[str, float] = Field(default_factory=dict)
    geometry: dict | None = None
    retrieval_score: float | None = None
    dimensions_mm: list[float] | None = None


class SearchResponse(BaseModel):
    query_model_id: Optional[str]
    results: list[SearchHit]
    embedder_used: str
    weights_used: dict[str, float]
    n_results: int
    timings_ms: dict
    query: dict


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


def read_upload(file):
    data = file.file.read(64 * 1024 * 1024 + 1)
    if len(data) > 64 * 1024 * 1024:
        raise HTTPException(413, "Максимальный размер файла 64 МБ")
    if not data:
        raise HTTPException(400, "Empty file")
    return data


def parse(data, filename):
    try:
        return load_mesh_from_bytes(data, filename or "")
    except Exception as exc:
        raise HTTPException(422, f"Не удалось прочитать модель. {exc}") from exc


@app.get("/health")
def health():
    ready = bool(_embedders and DB_PATH.exists())
    return {
        "status": "ok" if ready else "needs_index",
        "embedders": list(_embedders),
        "indices": _index.stats() if _index else {},
        "rebuild": _index.incompatible if _index else [],
        "demo": (ROOT / "demo.flag").exists(),
        "pointclouds": {"exists": POINTCLOUDS_DIR.exists(), "dir": str(POINTCLOUDS_DIR)},
    }


@app.get("/model")
def models(limit: int = 60, offset: int = 0, q: str = ""):
    if not DB_PATH.is_file():
        raise HTTPException(503, "Каталог не найден")
    with catalog_db.catalogue(DB_PATH) as db:
        db.create_function("fold", 1, lambda t: (t or "").casefold())
        like = f"%{q.casefold()}%"
        cond = " FROM models WHERE mesh_path != '' AND (fold(model_id) LIKE ? OR fold(name) LIKE ?)"
        count = db.execute("SELECT count(*)" + cond, (like, like)).fetchone()[0]
        rows = db.execute(
            "SELECT model_id,name,n_vertices,n_faces"
            + cond
            + " ORDER BY model_id LIMIT ? OFFSET ?",
            (like, like, min(max(limit, 1), 100), max(0, offset)),
        )
        return {
            "count": count,
            "models": [
                dict(model_id=i, name=n or i, n_vertices=v, n_faces=f, mesh_url=f"/model/{i}/mesh")
                for i, n, v, f in rows
            ],
        }


@app.get("/search/duplicates")
def duplicates(offset: int = Query(0, ge=0), limit: int = Query(24, ge=1, le=24)):
    """Scan a bounded page of source models against the full active catalogue."""
    if not DB_PATH.is_file() or not _index or not _index.stats():
        raise HTTPException(503, "Для проверки пар нужен готовый индекс")
    with catalog_db.catalogue(DB_PATH) as db:
        where = " FROM models WHERE mesh_path != ''"
        total = db.execute("SELECT COUNT(*)" + where).fetchone()[0]
        rows = db.execute(
            "SELECT model_id, mesh_path, name" + where + " ORDER BY model_id LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
    sources = {mid: name or mid for mid, _, name in rows}
    pairs = []
    try:
        for mid, hit, chamfer, hausdorff in candidate_pairs(
            _index, [(i, p) for i, p, _ in rows], PROCESSED_DIR, POINTCLOUDS_DIR, threshold=0.08
        ):
            pairs.append(
                {
                    "source": dict(model_id=mid, name=sources[mid], mesh_url=f"/model/{mid}/mesh"),
                    "target": dict(
                        model_id=hit.model_id,
                        name=hit.name,
                        mesh_url=f"/model/{hit.model_id}/mesh",
                        components=hit.components,
                        score=hit.score,
                    ),
                    "chamfer": chamfer,
                    "hausdorff": hausdorff,
                }
            )
    except (OSError, ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(409, "Не удалось проверить пары. Проверьте сетки и индексы.") from exc
    return {
        "total": total,
        "scanned": len(rows),
        "pairs": sorted(pairs, key=lambda p: p["chamfer"]),
    }


@app.post("/features/preview")
def preview(file: UploadFile = File(...)):
    m = parse(read_upload(file), file.filename)
    return Response(content=m.export(file_type="ply"), media_type="model/ply")


def query_vectors(data, filename, mesh, names, mode):
    key = (hashlib.sha256(data).digest(), Path(filename).suffix.lower(), mode == "mirror")
    with _lock:
        vectors = dict(_vectors.get(key, {}))
    normalized = unit_sphere(mesh)
    for name in names:
        if name not in vectors:
            try:
                v = _embedders[name].embed(normalized)
                if not np.isfinite(v).all() or np.linalg.norm(v) < 1e-10:
                    raise ValueError("Invalid embedding")
                vectors[name] = v
            except Exception as exc:
                log.warning("Failed to embed %s: %s", name, exc)
    with _lock:
        if len(_vectors) >= 128:
            _vectors.pop(next(iter(_vectors)))
        _vectors[key] = vectors
    return {n: vectors[n] for n in names if n in vectors}


def request_weights(raw, mode, embedder):
    if raw is None:
        return _weights
    if mode != "shape" or embedder != "fused":
        raise HTTPException(422, "Свои веса доступны для поиска по форме со всеми признаками")
    try:
        values = _json.loads(raw)
        if not isinstance(values, dict) or not values or not values.keys() <= _embedders.keys():
            raise ValueError
        if any(type(w) not in (int, float) or not 0 < w <= 20 for w in values.values()):
            raise ValueError
    except (TypeError, ValueError, RecursionError) as exc:
        raise HTTPException(422, "Укажите доступные признаки и положительные веса до 20") from exc
    return {**_weights, **values}


@app.get("/feedback/weights")
def suggest_weights():
    """Read all eligible local ratings. Never change the serving profile."""
    rows = list(training_rows(read_entries(FEEDBACK_DIR)))
    positives = sum(label for _, label in rows)
    negatives = len(rows) - positives
    available = DEFAULT_WEIGHTS.keys() <= _embedders.keys()
    suggested = None
    if available and min(positives, negatives) >= MIN_RATINGS:
        try:
            suggested = fit_rows(rows)
        except ValueError as exc:
            raise HTTPException(422, "Не удалось подобрать веса по этим оценкам") from exc
    return {
        "current": channel_weights("shape", _embedders, _weights),
        "suggested": suggested,
        "positive": positives,
        "negative": negatives,
        "minimum": MIN_RATINGS,
        "available": available,
    }


@app.post("/search/upload", response_model=SearchResponse)
def search_upload(
    file: UploadFile = File(...),
    k: int = Form(DEFAULT_K, ge=1, le=100),
    embedder: str = Form("fused"),
    mode: Literal["shape", "exact", "dimensions", "features", "partial", "mirror"] = Form("shape"),
    refine: bool = Form(False),
    source_id: str | None = Form(None),
    exclude_source: bool = Form(False),
    same_genus: bool = Form(False),
    weights: str | None = Form(None),
):
    start = perf_counter()
    if exclude_source and not source_id:
        raise HTTPException(422, "Для исключения исходной детали укажите source_id")
    if same_genus and mode in {"dimensions", "partial"}:
        raise HTTPException(422, "Фильтр по проходам недоступен для этого режима")
    active_weights = request_weights(weights, mode, embedder)
    data = read_upload(file)
    mesh = parse(data, file.filename)
    genus = surface_genus(mesh)
    if same_genus and genus is None:
        raise HTTPException(
            422,
            "Для подсчёта проходов нужна одна замкнутая согласованно ориентированная поверхность",
        )
    brep = mesh.metadata.get("brep")
    unit = "mm" if brep else None
    if source_id:
        with catalog_db.catalogue(DB_PATH) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='dimensions'").fetchone():
                row = db.execute(
                    "SELECT unit,brep FROM dimensions WHERE model_id=?", (source_id,)
                ).fetchone()
                if row:
                    unit, brep = row[0], _json.loads(row[1])
        if mode == "dimensions" and unit != "mm":
            raise HTTPException(409, "В каталоге нет сведений о единицах измерения этой детали")
    if mode == "mirror":
        mesh = mirror(mesh)
    if embedder != "fused" and embedder not in _embedders:
        raise HTTPException(404, "Дескриптор недоступен")
    names = list(_embedders) if embedder == "fused" else [embedder]
    queries = {} if mode == "dimensions" else query_vectors(data, file.filename, mesh, names, mode)
    if not queries and mode != "dimensions":
        raise HTTPException(503, "Индекс недоступен. Запустите scripts.build_index")
    if weights is not None and set(queries) != set(names):
        raise HTTPException(503, "Не удалось вычислить все признаки для выбранных весов")
    embedded = perf_counter()
    results, timings = search(
        _index,
        queries,
        mesh,
        k,
        mode,
        refine,
        PROCESSED_DIR,
        POINTCLOUDS_DIR,
        active_weights,
        exclude_id=source_id if exclude_source else None,
        genus=genus if same_genus else None,
    )
    hits = [
        SearchHit(
            model_id=r.model_id,
            name=r.name,
            score=round(r.score, 6),
            n_vertices=r.n_vertices,
            n_faces=r.n_faces,
            mesh_url=f"/model/{r.model_id}/mesh",
            components=r.components,
            geometry=r.geometry,
            retrieval_score=r.retrieval_score,
            dimensions_mm=r.dimensions_mm,
        )
        for r in results
    ]
    timings.update(
        prepare=round(1000 * (embedded - start), 1), total=round(1000 * (perf_counter() - start), 1)
    )
    used = ("fused:" + "+".join(queries)) if embedder == "fused" else embedder
    return SearchResponse(
        query_model_id=source_id,
        results=hits,
        n_results=len(hits),
        embedder_used=used if queries else "dimensions",
        weights_used=channel_weights(mode, queries, active_weights),
        timings_ms=timings,
        query={
            "vertices": len(mesh.vertices),
            "faces": len(mesh.faces),
            "watertight": bool(mesh.is_watertight),
            "genus": genus,
            "extents": mesh.extents.tolist(),
            "brep": brep,
            "unit": unit,
        },
    )


@app.get("/model/{model_id}", response_model=ModelInfo)
def get_model(model_id: str):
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
def get_mesh(model_id: str):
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
def voxelize_mesh(
    file: UploadFile = File(...),
    resolution: int = Form(16),
):
    """Per-voxel Yarotsky features for an uploaded mesh."""
    resolution = max(4, min(32, int(resolution)))
    data = read_upload(file)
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
def voxelize_by_id(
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
def align_endpoint(
    source_file: UploadFile = File(...),
    target_model_id: str = Form(...),
    rotation_only: bool = Form(False),
    n_points: int = Form(4096, ge=128, le=16384),
    trimmed_ratio: float = Form(0.8, gt=0, le=1),
    deviations: bool = Form(False),
    tolerance: float = Form(0.04, gt=0, le=2),
    mirrored: bool = Form(False),
):
    """Find the rigid transform aligning `source_file` onto `target_model_id`.

    Operates in the client display frame so the returned matrix can be
    applied directly to the React BufferGeometry after its existing
    .center() + .scale(). See common.normalize.for_display for details.
    """
    data = read_upload(source_file)
    if not data:
        raise HTTPException(400, "Empty source file")
    try:
        source = load_mesh_from_bytes(data, source_file.filename)
    except Exception as e:
        raise HTTPException(422, f"Could not parse source mesh: {e}")

    if not catalog_db.get_mesh_path(DB_PATH, target_model_id):
        raise HTTPException(404, "Model not found")
    source_disp = for_display(mirror(source) if mirrored else source)
    points = load_points_by_id(target_model_id, POINTCLOUDS_DIR)
    if points is not None and len(points) != n_points:
        points = None
    target = None if points is not None else for_display(_load_target_mesh(target_model_id))
    result = align_meshes(
        source_disp,
        target,
        target_points=points,
        n_points=n_points,
        trimmed_ratio=trimmed_ratio,
        rotation_only=rotation_only,
        deviations=deviations,
        tolerance=tolerance,
    )
    if mirrored:
        result["matrix"] = (
            (np.array(result["matrix"]).reshape(4, 4) @ np.diag([-1, 1, 1, 1])).ravel().tolist()
        )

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
def save_feedback(
    query_file: UploadFile = File(...),
    metadata: str = Form(...),
):
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    feedback_id = str(_uuid.uuid4())[:8]
    ts = _dt.now().astimezone().isoformat()
    mesh_data = read_upload(query_file)
    m = parse(mesh_data, query_file.filename)
    ext = Path(query_file.filename or "mesh.stl").suffix.lower().lstrip(".")
    mesh_filename = f"{feedback_id}_query.{ext}"
    mesh_path = FEEDBACK_DIR / mesh_filename
    with open(mesh_path, "wb") as fh:
        fh.write(mesh_data)

    try:
        meta = _json.loads(metadata)
    except Exception:
        meta = {"raw": metadata}

    if not isinstance(meta, dict):
        meta = {"raw": metadata}
    # Best-effort: enrich metadata with query mesh stats. Failure here
    # shouldn't break the save, since the raw mesh is already on disk.
    try:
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
        **meta,
        "feedback_id": feedback_id,
        "timestamp": ts,
        "query_mesh_file": mesh_filename,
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
def list_feedback(limit: int = Query(50, ge=1, le=500)):
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(FEEDBACK_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    entries = []
    for p in files[:limit]:
        try:
            with open(p) as fh:
                d = _json.load(fh)
            entries.append(
                {
                    "feedback_id": d.get("feedback_id"),
                    "rating": d.get("rating"),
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

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
