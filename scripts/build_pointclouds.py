"""
scripts/build_pointclouds.py
─────────────────────────────────────────────────────────────
Pre-compute farthest-point-sampled point clouds for every processed mesh,
mirroring what /align needs at query time.

Saves to:
    {pointclouds_dir}/{shard}/{model_id}.npy        # (N, 3) float32

Sharding (first 2 chars of model_id) matches data/processed/meshes/.

At /align time the API loads these via embedders.registration.load_points_by_id,
skipping ~30-60% of the alignment cost per request.

  python -m scripts.build_pointclouds --workers -1 --n-points 4096

Heavy lifting (FPS, mesh I/O, parallel orchestration) is in common.*.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _PROJECT_ROOT)

from common import db as catalog_db
from common.normalize import for_display
from common.parallel import chunked, ensure_path, run_chunks

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Worker (top-level so loky can pickle it)
# ─────────────────────────────────────────────────────────────


def _sample_chunk(
    chunk: list[tuple[str, str]],
    pointclouds_dir_str: str,
    processed_dir_str: str,
    n_points: int,
    oversample: int,
    project_root: str,
) -> list[tuple[str, bool, str]]:
    """Sample point clouds for one chunk of meshes.

    Returns list of (model_id, ok, message). `message` is empty on
    success or contains the failure reason.
    """
    ensure_path(project_root)

    from common.mesh_io import load_mesh as _load_mesh
    from common.normalize import for_display as _for_display
    from common.surface import sample_fps as _sample_fps

    pointclouds_dir = Path(pointclouds_dir_str)
    processed_dir = Path(processed_dir_str)
    out: list[tuple[str, bool, str]] = []

    for model_id, mesh_rel in chunk:
        mesh_path = processed_dir / mesh_rel
        try:
            mesh = _load_mesh(mesh_path)
            if mesh is None:
                out.append((model_id, False, "load_mesh returned None"))
                continue

            # /align operates in the display frame; match it here so
            # cached points and live target points are interchangeable.
            mesh_disp = _for_display(mesh)
            pts = _sample_fps(mesh_disp, n_points=n_points, oversample=oversample)

            shard = model_id[:2]
            out_dir = pointclouds_dir / shard
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(str(out_dir / f"{model_id}.npy"), pts.astype(np.float32))
            out.append((model_id, True, ""))

        except Exception as e:
            out.append((model_id, False, repr(e)))

    return out


# ─────────────────────────────────────────────────────────────
# Discovery
# ─────────────────────────────────────────────────────────────


def discover_pending(
    db_path: Path,
    processed_dir: Path,
    pointclouds_dir: Path,
    limit: int | None,
    force: bool,
) -> list[tuple[str, str]]:
    """Return (model_id, mesh_rel) pairs that need point clouds built."""
    pairs = catalog_db.list_indexable_models(db_path)
    todo: list[tuple[str, str]] = []
    for mid, rel in pairs:
        # quick sanity check that the mesh actually exists
        if not (processed_dir / rel).exists():
            continue
        out_path = pointclouds_dir / mid[:2] / f"{mid}.npy"
        if not force and out_path.exists():
            continue
        todo.append((mid, rel))
        if limit and len(todo) >= limit:
            break
    return todo


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Pre-compute FPS point clouds for /align"
    )
    parser.add_argument("--db", default="data/catalogue.db")
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument(
        "--pointclouds",
        default="data/processed/pointclouds",
        help="Output directory (will be sharded by first 2 chars of model_id)",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=4096,
        help="Final FPS sample size (default matches /align default)",
    )
    parser.add_argument(
        "--oversample",
        type=int,
        default=4,
        help="Uniform oversample factor before FPS (higher = more uniform but slower)",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="joblib workers (-1 = all CPUs)"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=32, help="Meshes per worker chunk"
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--force", action="store_true", help="Re-sample even if cached file exists"
    )
    args = parser.parse_args()

    db_path = Path(args.db)
    processed_dir = Path(args.processed)
    pc_dir = Path(args.pointclouds)
    pc_dir.mkdir(parents=True, exist_ok=True)

    todo = discover_pending(
        db_path, processed_dir, pc_dir, limit=args.limit, force=args.force
    )
    log.info(f"{len(todo)} meshes pending point-cloud generation")
    if not todo:
        log.info("Nothing to do — exiting.")
        return

    ok = 0
    fail = 0

    def _on_result(item):
        nonlocal ok, fail
        _, success, _ = item
        if success:
            ok += 1
        else:
            fail += 1

    chunks = list(chunked(todo, args.chunk_size))
    run_chunks(
        chunks,
        _sample_chunk,
        str(pc_dir),
        str(processed_dir),
        int(args.n_points),
        int(args.oversample),
        _PROJECT_ROOT,
        n_jobs=args.workers,
        desc="pointclouds",
        unit="mesh",
        on_result=_on_result,
    )

    log.info(f"Done: {ok} ok, {fail} failed")


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
