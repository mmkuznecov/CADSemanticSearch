"""Lightweight wrappers around the catalogue SQLite database.

The API was doing the same connect/execute/fetchone/close boilerplate
in five places. This module centralises that pattern and adds typed
helpers for the queries we actually run.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelRow:
    model_id: str
    name: str
    n_vertices: int
    n_faces: int
    surface_area: float
    volume: float
    is_watertight: bool
    mesh_path: str


@contextmanager
def catalogue(db_path: str | Path) -> Generator[sqlite3.Connection, None, None]:
    """Read-only connection context manager. Closes on exit."""
    conn = sqlite3.connect(str(db_path))
    try:
        yield conn
    finally:
        conn.close()


def get_model(db_path: str | Path, model_id: str) -> ModelRow | None:
    """Full model row, or None if not found."""
    with catalogue(db_path) as conn:
        row = conn.execute(
            "SELECT model_id, name, n_vertices, n_faces, surface_area, volume, "
            "is_watertight, mesh_path FROM models WHERE model_id=?",
            (model_id,),
        ).fetchone()
    if not row:
        return None
    return ModelRow(
        model_id=row[0],
        name=row[1] or row[0],
        n_vertices=row[2] or 0,
        n_faces=row[3] or 0,
        surface_area=row[4] or 0.0,
        volume=row[5] or 0.0,
        is_watertight=bool(row[6]),
        mesh_path=row[7] or "",
    )


def get_mesh_path(db_path: str | Path, model_id: str) -> str | None:
    """Just the mesh_path column — cheaper when that's all you need."""
    with catalogue(db_path) as conn:
        row = conn.execute(
            "SELECT mesh_path FROM models WHERE model_id=?",
            (model_id,),
        ).fetchone()
    return row[0] if row and row[0] else None


def list_indexable_models(db_path: str | Path) -> list[tuple[str, str]]:
    """All (model_id, mesh_path) pairs with a non-empty mesh_path."""
    with catalogue(db_path) as conn:
        rows = conn.execute(
            "SELECT model_id, mesh_path FROM models WHERE mesh_path != ''"
        ).fetchall()
    return [(r[0], r[1]) for r in rows]


def discover_meshes(
    db_path: Path,
    processed_dir: Path,
    limit: int | None = None,
) -> list[tuple[str, Path]]:
    """Return paths to meshes present both in the catalogue and on disk."""
    out: list[tuple[str, Path]] = []
    for mid, rel in list_indexable_models(db_path):
        full = processed_dir / rel
        if full.is_file():
            out.append((mid, full))
        if limit and len(out) >= limit:
            break
    return out
