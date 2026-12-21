"""Surface sampling utilities — points + normals + optional FPS subsampling.

Replaces inline sampling code in hunyuan3d.py, physics.py (SH embedder),
registration.py, build_pointclouds.py, and the two visualization scripts.
"""

from __future__ import annotations

import fpsample
import numpy as np
import trimesh
from beartype import beartype


@beartype
def sample_points(mesh: trimesh.Trimesh, n: int = 4096) -> np.ndarray:
    """Plain uniform surface sample, returns (n, 3) float32."""
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=42)
    return pts.astype(np.float32)


@beartype
def sample_points_with_normals(
    mesh: trimesh.Trimesh,
    n: int = 4096,
    normalize: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample n surface points with per-point face normals.

    Returns
    -------
    pts     : (n, 3) float32
    normals : (n, 3) float32 (unit length)

    If `normalize` is 'sphere', recenters pts and scales to unit sphere
    AFTER sampling (in-place on the local copy).
    """
    pts, face_idx = trimesh.sample.sample_surface(mesh, n, seed=42)
    pts = pts.astype(np.float32)
    normals = mesh.face_normals[face_idx].astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8

    if normalize == "sphere":
        pts -= pts.mean(axis=0)
        s = float(np.max(np.linalg.norm(pts, axis=1))) + 1e-8
        pts /= s
    return pts, normals


@beartype
def sample_fps(
    mesh: trimesh.Trimesh,
    n_points: int = 4096,
    oversample: int = 4,
) -> np.ndarray:
    """Oversample uniformly, then refine with farthest-point sampling.

    Improves PCA-axis stability on elongated parts because FPS gives
    much more uniform spatial coverage than uniform random sampling.

    Always returns exactly `n_points` points — falls back to topping up
    via uniform sampling if FPS returned fewer than requested.
    """
    n_request = int(n_points * oversample)
    pts = sample_points(mesh, n_request)

    if len(pts) > n_points:
        idx = fpsample.bucket_fps_kdline_sampling(pts, n_points, h=5, start_idx=0)
        pts = pts[np.asarray(idx, dtype=np.int64)]

    # rare meshes give back too few points — top up
    if len(pts) < n_points:
        extra = sample_points(mesh, n_points - len(pts))
        pts = np.vstack([pts, extra])
    elif len(pts) > n_points:
        pts = pts[:n_points]
    return pts.astype(np.float32, copy=False)
