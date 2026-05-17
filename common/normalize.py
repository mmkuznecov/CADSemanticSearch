"""Three canonical mesh frames used across the project.

Pick one based on what you're doing:

    unit_sphere(mesh)
        Centroid-centered, max ||v|| = 1. Used for FAISS-search queries
        and embedders that consume "the whole mesh" as a single
        normalised chunk (Yarotsky, hunyuan3d input).

    unit_bbox(mesh, margin=0.9)
        Bbox-centered, longest bbox edge mapped to ±margin within
        (-1, 1)^3. Used for voxel feature grids — guarantees every voxel
        a mapping into a fixed-size lattice.

    for_display(mesh, target_max_dim=1.8)
        Bbox-centered, longest bbox edge mapped to target_max_dim.
        Mirrors THREE.js BufferGeometry.center() + .scale(1.8/maxDim).
        Used everywhere the server has to produce coordinates that the
        React client applies directly (alignment, voxelize_by_id).

All three preserve aspect ratio and never reflect.
"""

from __future__ import annotations

import numpy as np
import trimesh


def unit_sphere(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Centroid-centered, max-vertex-norm scaled to 1."""
    m = mesh.copy()
    m.vertices = m.vertices - m.centroid
    s = float(np.max(np.linalg.norm(m.vertices, axis=1)))
    if s > 0:
        m.vertices = m.vertices / s
    return m


def unit_bbox(mesh: trimesh.Trimesh, margin: float = 0.9) -> trimesh.Trimesh:
    """Bbox-centered, longest edge → 2*margin (fits inside ±margin)."""
    m = mesh.copy()
    verts = m.vertices.astype(np.float64)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = (vmin + vmax) * 0.5
    max_extent = float((vmax - vmin).max())
    if max_extent > 1e-12:
        m.vertices = (verts - center) * (2.0 * margin / max_extent)
    else:
        m.vertices = verts - center
    return m


def for_display(mesh: trimesh.Trimesh, target_max_dim: float = 1.8) -> trimesh.Trimesh:
    """Match THREE.js's geo.center() + geo.scale(target_max_dim / maxDim).

    Uses BBOX CENTER, not vertex mean — important for asymmetric meshes
    (cones, long parts with heavy heads) where the two differ noticeably.
    The React client uses geo.center() which is bbox-based, so the server
    must match.
    """
    m = mesh.copy()
    verts = m.vertices.astype(np.float64)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = (vmin + vmax) * 0.5
    verts = verts - center
    max_dim = float((vmax - vmin).max())
    if max_dim > 1e-12:
        verts = verts * (target_max_dim / max_dim)
    m.vertices = verts
    return m
