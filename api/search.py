"""Fixed retrieval budget followed by deterministic geometric verification."""

import json
import logging
from functools import lru_cache
from time import perf_counter

import numpy as np
from fastapi import HTTPException

from common.db import catalogue
from common.mesh_io import load_mesh, surface_genus
from common.normalize import for_display
from common.surface import sample_fps
from embedders.registration import align_meshes, load_points_by_id
from indexer import SearchResult

log = logging.getLogger(__name__)
SHORTLIST = 20
DEFAULT_WEIGHTS: dict[str, float] = {
    "shape_dist": 2,
    "global_geom": 1,
    "minkowski": 1,
    "sph_harmonics": 1,
    "yarotsky": 1,
}


@lru_cache(maxsize=256)
def target_cloud(mid, path, cache):
    cloud = load_points_by_id(mid, cache)
    if cloud is not None and len(cloud) >= 512:
        return cloud[:512]
    mesh = load_mesh(path)
    if mesh is None:
        raise ValueError(f"Missing mesh for {mid}")
    return sample_fps(for_display(mesh), 4096)[:512]


def mirror(mesh):
    return mesh.copy().apply_transform(np.diag([-1.0, 1.0, 1.0, 1.0]))


def by_size(index, mesh, k, exclude_id=None):
    with catalogue(index.db_path) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='dimensions'").fetchone():
            raise HTTPException(409, "Нет данных о размерах в миллиметрах")
        rows = db.execute("SELECT model_id, extents FROM dimensions WHERE unit='mm'").fetchall()
    if not rows:
        raise HTTPException(409, "Нет моделей с известными размерами в мм")
    if exclude_id is not None:
        rows = [row for row in rows if row[0] != exclude_id]
        if not rows:
            return []
    query = np.sort(mesh.extents)[::-1]
    extents = np.array([json.loads(r[1]) for r in rows])
    diff = np.linalg.norm(extents - query, axis=1) / max(np.linalg.norm(query), 1e-8)
    order = np.argsort(diff, kind="stable")[:k]
    scores = {rows[i][0]: float(np.exp(-diff[i])) for i in order}
    hits = index._enrich_from_db(list(scores), scores)
    sizes = {rows[i][0]: extents[i].tolist() for i in order}
    for hit in hits:
        hit.dimensions_mm = sizes[hit.model_id]
    return hits


def radial_frame(points):
    # A rotated bounding box changes the display scale. Use a radial measure
    # before comparing shape. Keep /align rigid in the actual viewer frame.
    centered = points - points.mean(axis=0)
    return centered * (0.65 / max(float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))), 1e-8))


def rerank(hits: list[SearchResult], query, processed, cache, mode):
    source = radial_frame(sample_fps(for_display(query), 4096)[:512])
    verified = []
    for hit in hits[:SHORTLIST]:
        try:
            target = target_cloud(hit.model_id, processed / hit.mesh_path, cache)
            metrics = align_meshes(
                None,
                source_points=source,
                target_points=radial_frame(target),
                max_iter=16,
                trimmed_ratio=0.65 if mode == "partial" else 0.85,
            )
        except (ValueError, OSError, np.linalg.LinAlgError) as exc:
            log.warning("Skipping %s: %s", hit.model_id, exc)
            continue
        hit.geometry = {
            key: metrics[key] for key in ("chamfer", "hausdorff", "directed", "rms_final")
        }
        dist = metrics["directed" if mode == "partial" else "chamfer"]
        # Monotone geometric similarity. We do not interpret scores as probabilities.
        geom = float(np.exp(-dist / 0.15))
        alpha = 0.8 if mode == "partial" else 0.55
        hit.geometry.update(similarity=geom, weight=alpha)
        hit.score = (1 - alpha) * hit.score + alpha * geom
        if mode == "exact" and (dist > 0.025 or metrics["hausdorff"] > 0.12):
            continue
        verified.append(hit)
    verified.sort(key=lambda hit: (-hit.score, hit.model_id))
    if mode == "exact":
        return verified
    return verified + hits[SHORTLIST:]


def channel_weights(mode, names, weights):
    if mode == "features":
        weights = {"yarotsky": 4, "sph_harmonics": 3, "shape_dist": 0.5, "minkowski": 2}
    return {name: weights.get(name, 1.0) for name in names}


@lru_cache(maxsize=8192)
def target_genus(path):
    mesh = load_mesh(path)
    return surface_genus(mesh) if mesh is not None else None


def search(
    index, queries, mesh, k, mode, refine, processed, cache, weights, exclude_id=None, genus=None
):
    t = perf_counter()
    if mode == "dimensions":
        return by_size(index, mesh, k, exclude_id), {"size": round(1000 * (perf_counter() - t), 1)}
    verify = mode in {"partial", "exact", "mirror"} or refine
    count = max(k, SHORTLIST) if verify else k
    hits = index.search_fused(
        queries,
        channel_weights(mode, queries, weights),
        300 if genus is not None else count,
        exclude_id=exclude_id,
    )
    retrieved = perf_counter()
    if genus is not None:
        # Filter before the ICP shortlist, so mismatches cannot crowd out good candidates.
        selected = []
        for hit in hits:
            if target_genus(processed / hit.mesh_path) == genus:
                selected.append(hit)
                if len(selected) == count:
                    break
        hits = selected
    mid = perf_counter()
    if verify and hits:
        hits = rerank(hits, mesh, processed, cache, mode)
    end = perf_counter()
    return hits[:k], {
        "faiss": round(1000 * (retrieved - t), 1),
        "topology": round(1000 * (mid - retrieved), 1),
        "geometry": round(1000 * (end - mid), 1),
    }
