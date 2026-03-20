"""
Build FAISS search indices from processed meshes.
Run this after processor.py to make the search API work.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --workers 8 --batch 64
"""

import argparse
import logging
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── import embedders (registers them on import) ───────────────
from embedders.physics import (  # noqa: F401
    GlobalGeometricEmbedder,
    ShapeDistributionEmbedder,
    MinkowskiFunctionalEmbedder,
    SphericalHarmonicsEmbedder,
)
from embedders.hunyuan3d import Hunyuan3DEmbedder  # noqa: F401  — registers on import
from embedders.base import EmbedderRegistry
from indexer.faiss_index import CADIndex


def load_mesh(path: Path) -> trimesh.Trimesh | None:
    try:
        m = trimesh.load(str(path), force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(list(m.geometry.values()))
        return m if isinstance(m, trimesh.Trimesh) and len(m.faces) > 0 else None
    except Exception:
        return None


def iter_meshes(processed_dir: Path, db_path: Path, skip_ids: set[str]):
    """Yield (model_id, mesh) from the catalogue, skipping already-indexed."""
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT model_id, mesh_path FROM models WHERE mesh_path != ''"
    ).fetchall()
    conn.close()

    for model_id, mesh_path in rows:
        if model_id in skip_ids:
            continue
        full = processed_dir / mesh_path
        if not full.exists():
            continue
        yield model_id, full


def main():
    ap = argparse.ArgumentParser(description="Build FAISS search indices")
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--index", type=Path, default=Path("data/index"))
    ap.add_argument("--db", type=Path, default=Path("data/catalogue.db"))
    ap.add_argument(
        "--batch",
        type=int,
        default=128,
        help="Meshes per index-add batch (default: 128)",
    )
    ap.add_argument(
        "--embedders",
        nargs="+",
        default=["global_geom", "shape_dist", "minkowski"],
        help="Which embedders to run",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max models to index (0=all, useful for quick smoke-test)",
    )
    args = ap.parse_args()

    if not args.db.exists():
        log.error(f"DB not found: {args.db}")
        sys.exit(1)

    # ── load index, find what's already done ──────────────────
    index = CADIndex(args.index, args.db)
    index.load_all()

    # ── instantiate embedders ─────────────────────────────────
    embedders = []
    for name in args.embedders:
        try:
            emb = EmbedderRegistry.get(name)
            embedders.append(emb)
            log.info(f"  Embedder: {name}  dim={emb.dim}")
        except KeyError:
            log.warning(f"  Embedder '{name}' not found, skipping")

    if not embedders:
        log.error("No embedders available. Aborting.")
        sys.exit(1)

    # ── process each embedder ─────────────────────────────────
    for emb in embedders:
        existing = set(index._id_maps.get(emb.name, []))
        log.info(f"\n{'─'*50}")
        log.info(f"Embedder: {emb.name}  ({len(existing)} already indexed)")

        pairs = list(iter_meshes(args.processed, args.db, existing))
        if args.limit > 0:
            pairs = pairs[: args.limit]

        if not pairs:
            log.info("  Nothing new to index.")
            continue

        log.info(f"  {len(pairs)} meshes to embed")
        t0 = time.perf_counter()

        batch_ids: list[str] = []
        batch_vecs: list[np.ndarray] = []
        ok = 0
        fail = 0

        pbar = tqdm(pairs, desc=f"  {emb.name}", unit="mesh")
        for model_id, mesh_path in pbar:
            mesh = load_mesh(mesh_path)
            if mesh is None:
                fail += 1
                continue
            try:
                vec = emb.embed(mesh).astype(np.float32)
                batch_ids.append(model_id)
                batch_vecs.append(vec)
                ok += 1
            except Exception as e:
                log.debug(f"  embed failed {model_id}: {e}")
                fail += 1

            if len(batch_ids) >= args.batch:
                index.add_vectors(emb.name, batch_ids, np.stack(batch_vecs))
                batch_ids.clear()
                batch_vecs.clear()

            pbar.set_postfix(ok=ok, fail=fail)

        # flush remaining
        if batch_ids:
            index.add_vectors(emb.name, batch_ids, np.stack(batch_vecs))

        index.save(emb.name)
        elapsed = time.perf_counter() - t0
        log.info(
            f"  Done: {ok} indexed, {fail} failed  "
            f"({elapsed:.1f}s, {ok/max(elapsed,1):.0f} mesh/s)"
        )

    log.info(f"\n{'='*50}")
    log.info(f"Index stats: {index.stats()}")
    log.info(f"{'='*50}")


if __name__ == "__main__":
    main()
