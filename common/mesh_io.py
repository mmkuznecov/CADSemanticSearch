"""Single point of truth for loading meshes.

Every previous call site did the same dance:
    trimesh.load → if Scene: concatenate → check faces > 0

This module exposes that as one function plus two byte-overloads (for
FastAPI uploads and in-memory archive members).
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional, Union

import numpy as np
import trimesh

log = logging.getLogger(__name__)

PathLike = Union[str, Path]


def _flatten_and_check(mesh) -> Optional[trimesh.Trimesh]:
    """Concatenate Scenes and reject empties. Returns None on failure."""
    if isinstance(mesh, trimesh.Scene):
        try:
            mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
        except Exception:
            return None
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        return None
    if not np.isfinite(mesh.vertices).all() or len(mesh.faces) > 2_000_000:
        return None
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        return None
    # STL has independent corners per triangle, OBJ may split seams.
    # Repair connectivity before measuring topology in every ingestion path.
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh if len(mesh.faces) and mesh.area > 0 else None


def load_mesh(
    source: PathLike,
    *,
    process: bool = False,
    file_type: Optional[str] = None,
) -> Optional[trimesh.Trimesh]:
    """Load a mesh from a file path. Returns None on failure or empty mesh.

    Scenes are flattened by concatenating all geometries. Pass `file_type`
    when the extension is missing or ambiguous.
    """
    try:
        mesh = trimesh.load(str(source), force="mesh", process=process, file_type=file_type)
    except Exception as e:
        log.debug(f"trimesh.load failed for {source}: {e}")
        return None
    return _flatten_and_check(mesh)


def load_mesh_from_bytes(
    data: bytes,
    filename: str,
    *,
    process: bool = False,
) -> trimesh.Trimesh:
    """Load a mesh from raw bytes (used by FastAPI UploadFile).

    Raises on failure (callers want an HTTP 422). Uses a tempfile so
    trimesh can dispatch on the suffix — BytesIO works for OBJ but
    isn't reliable for STL/PLY format detection.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in {".ply", ".stl", ".obj", ".step", ".stp", ".iges", ".igs"}:
        raise ValueError("Expected PLY, STL, OBJ, STEP or IGES")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        if suffix in {".step", ".stp", ".iges", ".igs"}:
            from common.brep import tessellate

            mesh = tessellate(tmp_path)
        else:
            mesh = trimesh.load(tmp_path, force="mesh", process=process, skip_materials=True)
        mesh = _flatten_and_check(mesh)
        if mesh is None:
            raise ValueError("empty or invalid mesh")
        return mesh
    finally:
        os.unlink(tmp_path)


def load_mesh_from_buffer(
    buf: io.BytesIO | bytes,
    file_type: str,
) -> Optional[trimesh.Trimesh]:
    """In-memory loader for known file types (used by dataset processor)."""
    if isinstance(buf, bytes):
        buf = io.BytesIO(buf)
    try:
        mesh = trimesh.load(buf, file_type=file_type, force="mesh", process=False)
    except Exception as e:
        log.debug(f"trimesh.load (buffer) failed: {e}")
        return None
    return _flatten_and_check(mesh)


def surface_genus(mesh: trimesh.Trimesh) -> int | None:
    """Genus of a single closed oriented surface, including any central bore."""
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        return None
    chi = int(mesh.euler_number)
    if chi > 2 or chi % 2:
        return None
    labels = trimesh.graph.connected_component_labels(
        mesh.face_adjacency, node_count=len(mesh.faces)
    )
    if len(labels) == 0 or np.any(labels != labels[0]):
        return None
    return (2 - chi) // 2
