"""
Build FAISS search indices from processed meshes.
Run this after processor.py to make the search API work.

Parallelism
-----------
Mesh loading + embedding is farmed out to worker processes via joblib
(loky backend, spawn-safe).  Each worker receives a *chunk* of
(model_id, mesh_path) pairs, instantiates the embedder once, and returns
a list of (model_id, float32-vec | None).  FAISS insertion always happens
in the main process (not thread/process-safe to share indices).

GPU / neural embedders (hunyuan3d) are automatically run single-threaded
to avoid loading the model N-workers times.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --embedders global_geom shape_dist minkowski yarotsky
    python scripts/build_index.py --workers 8 --chunk-size 64 --batch 256
    python scripts/build_index.py --workers 1   # sequential, easy debugging
"""

from __future__ import annotations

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

# ── project root on sys.path ──────────────────────────────────
_PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, _PROJECT_ROOT)

# ── import + register all embedders ──────────────────────────
from embedders.physics import (  # noqa: F401
    GlobalGeometricEmbedder,
    ShapeDistributionEmbedder,
    MinkowskiFunctionalEmbedder,
    SphericalHarmonicsEmbedder,
    YarotskyEmbedder,
)
from embedders.hunyuan3d import Hunyuan3DEmbedder  # noqa: F401
from embedders.base import EmbedderRegistry
from indexer.faiss_index import CADIndex

# ── joblib import (optional — graceful fallback) ──────────────
try:
    from joblib import Parallel, delayed as jdelayed

    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False
    log.warning(
        "joblib not installed — running sequentially.  "
        "Install with: pip install joblib"
    )

# Embedders that must run single-threaded (heavy model load per worker
# would be prohibitively slow / OOM)
_SEQUENTIAL_ONLY_EMBEDDERS = {"hunyuan3d"}


# ─────────────────────────────────────────────────────────────
# Worker function  (module-level so loky/spawn can pickle it)
# ─────────────────────────────────────────────────────────────


def _embed_chunk(
    chunk: list[tuple[str, str]],
    embedder_name: str,
    project_root: str,
) -> list[tuple[str, np.ndarray | None]]:
    """
    Worker function called in a subprocess by joblib.

    Parameters
    ----------
    chunk         : list of (model_id, mesh_path_str)
    embedder_name : registered embedder name
    project_root  : absolute path to project root (for sys.path in spawned
                    processes that don't inherit the parent's path)

    Returns
    -------
    list of (model_id, float32 ndarray | None)
      None means the mesh failed to load or embed.
    """
    # Ensure imports work in spawned processes (macOS / Windows loky).
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Re-register embedders inside the worker process.
    from embedders.physics import (  # noqa: F401
        GlobalGeometricEmbedder,
        ShapeDistributionEmbedder,
        MinkowskiFunctionalEmbedder,
        SphericalHarmonicsEmbedder,
        YarotskyEmbedder,
    )
    from embedders.base import EmbedderRegistry as _Reg

    try:
        emb = _Reg.get(embedder_name)
    except Exception as exc:
        log.debug(f"worker: could not instantiate '{embedder_name}': {exc}")
        return [(mid, None) for mid, _ in chunk]

    results: list[tuple[str, np.ndarray | None]] = []
    for model_id, mesh_path_str in chunk:
        try:
            m = trimesh.load(mesh_path_str, force="mesh", process=False)
            if isinstance(m, trimesh.Scene):
                m = trimesh.util.concatenate(list(m.geometry.values()))
            if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
                results.append((model_id, None))
                continue
            vec = emb.embed(m).astype(np.float32)
            results.append((model_id, vec))
        except Exception as exc:
            log.debug(f"worker: {model_id} failed — {exc}")
            results.append((model_id, None))

    return results


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────


def load_mesh(path: Path) -> trimesh.Trimesh | None:
    """Load a single mesh (used in the sequential fallback path)."""
    try:
        m = trimesh.load(str(path), force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(list(m.geometry.values()))
        return m if isinstance(m, trimesh.Trimesh) and len(m.faces) > 0 else None
    except Exception:
        return None


def iter_meshes(
    processed_dir: Path,
    db_path: Path,
    skip_ids: set[str],
) -> list[tuple[str, Path]]:
    """Return list of (model_id, full_mesh_path) skipping already-indexed."""
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT model_id, mesh_path FROM models WHERE mesh_path != ''"
    ).fetchall()
    conn.close()

    result = []
    for model_id, mesh_path in rows:
        if model_id in skip_ids:
            continue
        full = processed_dir / mesh_path
        if full.exists():
            result.append((model_id, full))
    return result


def _chunked(lst: list, size: int):
    """Yield successive fixed-size chunks from lst."""
    for i in range(0, len(lst), size):
        yield lst[i : i + size]


# ─────────────────────────────────────────────────────────────
# Per-embedder index build  (parallel or sequential)
# ─────────────────────────────────────────────────────────────


def build_one_embedder(
    emb,
    pairs: list[tuple[str, Path]],
    index: CADIndex,
    batch_size: int,
    n_jobs: int,
    chunk_size: int,
) -> tuple[int, int]:
    """
    Embed all meshes in ``pairs`` with ``emb`` and add them to ``index``.

    Returns
    -------
    (ok, fail) counts
    """
    ok = fail = 0
    batch_ids: list[str] = []
    batch_vecs: list[np.ndarray] = []

    def _flush():
        if batch_ids:
            index.add_vectors(emb.name, batch_ids, np.stack(batch_vecs))
            batch_ids.clear()
            batch_vecs.clear()

    def _record(model_id: str, vec: np.ndarray | None):
        nonlocal ok, fail
        if vec is not None:
            batch_ids.append(model_id)
            batch_vecs.append(vec)
            ok += 1
            if len(batch_ids) >= batch_size:
                _flush()
        else:
            fail += 1

    force_sequential = (
        not _HAS_JOBLIB or n_jobs == 1 or emb.name in _SEQUENTIAL_ONLY_EMBEDDERS
    )

    if force_sequential:
        # ── Sequential path ───────────────────────────────────
        if emb.name in _SEQUENTIAL_ONLY_EMBEDDERS and n_jobs != 1:
            log.info(
                f"  [{emb.name}] neural embedder detected — "
                "forcing single-threaded mode"
            )

        pbar = tqdm(pairs, desc=f"  {emb.name}", unit="mesh")
        for model_id, mesh_path in pbar:
            mesh = load_mesh(mesh_path)
            if mesh is None:
                fail += 1
            else:
                try:
                    vec = emb.embed(mesh).astype(np.float32)
                    _record(model_id, vec)
                except Exception as exc:
                    log.debug(f"  embed failed {model_id}: {exc}")
                    fail += 1
            pbar.set_postfix(ok=ok, fail=fail)

    else:
        # ── Parallel path (joblib loky) ───────────────────────
        # Convert Paths to strings — plain strings pickle better across
        # process boundaries than pathlib.Path objects.
        chunks_str = [
            [(mid, str(p)) for mid, p in chunk] for chunk in _chunked(pairs, chunk_size)
        ]
        n_chunks = len(chunks_str)
        log.info(
            f"  [{emb.name}] {len(pairs)} meshes → "
            f"{n_chunks} chunks × {chunk_size}  "
            f"(n_jobs={n_jobs})"
        )

        pbar = tqdm(total=len(pairs), desc=f"  {emb.name}", unit="mesh")

        # return_as="generator" lets tqdm update as each chunk finishes
        # rather than waiting for all chunks to complete.
        results_gen = Parallel(
            n_jobs=n_jobs,
            backend="loky",
            return_as="generator",
            verbose=0,
        )(
            jdelayed(_embed_chunk)(chunk, emb.name, _PROJECT_ROOT)
            for chunk in chunks_str
        )

        for chunk_results in results_gen:
            for model_id, vec in chunk_results:
                _record(model_id, vec)
                pbar.update(1)
            pbar.set_postfix(ok=ok, fail=fail)

        pbar.close()

    _flush()
    return ok, fail


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description="Build FAISS search indices (with optional joblib parallelism)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--index", type=Path, default=Path("data/index"))
    ap.add_argument("--db", type=Path, default=Path("data/catalogue.db"))
    ap.add_argument(
        "--batch",
        type=int,
        default=256,
        help="Vectors per FAISS add_vectors call (default: 256)",
    )
    ap.add_argument(
        "--embedders",
        nargs="+",
        default=["global_geom", "shape_dist", "minkowski", "yarotsky"],
        help="Which embedders to run",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=0,
        help=(
            "Parallel worker processes for embedding.  "
            "0 = all CPUs (default),  1 = sequential,  N = exactly N workers.  "
            "Neural embedders (hunyuan3d) always run sequentially regardless."
        ),
    )
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=32,
        help=(
            "Meshes per worker job (default: 32).  "
            "Larger chunks → less IPC overhead, but coarser progress updates."
        ),
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max models to index per embedder (0 = all).  Useful for smoke-tests.",
    )
    args = ap.parse_args()

    if not args.db.exists():
        log.error(f"DB not found: {args.db}")
        sys.exit(1)

    # joblib -1 means "all CPUs"; 0 is our sentinel for that
    n_jobs = args.workers if args.workers > 0 else -1

    # ── Load existing index ───────────────────────────────────
    index = CADIndex(args.index, args.db)
    index.load_all()

    # ── Instantiate requested embedders ───────────────────────
    embedders = []
    for name in args.embedders:
        try:
            emb = EmbedderRegistry.get(name)
            embedders.append(emb)
            log.info(f"  Embedder: {name}  dim={emb.dim}")
        except KeyError:
            log.warning(f"  Embedder '{name}' not found, skipping")

    if not embedders:
        log.error("No embedders available.  Aborting.")
        sys.exit(1)

    # ── Process each embedder ─────────────────────────────────
    for emb in embedders:
        existing = set(index._id_maps.get(emb.name, []))
        log.info(f"\n{'─'*52}")
        log.info(f"Embedder: {emb.name}  ({len(existing)} already indexed)")

        pairs = iter_meshes(args.processed, args.db, existing)
        if args.limit > 0:
            pairs = pairs[: args.limit]

        if not pairs:
            log.info("  Nothing new to index.")
            continue

        log.info(f"  {len(pairs)} meshes to embed")
        t0 = time.perf_counter()

        ok, fail = build_one_embedder(
            emb=emb,
            pairs=pairs,
            index=index,
            batch_size=args.batch,
            n_jobs=n_jobs,
            chunk_size=args.chunk_size,
        )

        index.save(emb.name)
        elapsed = time.perf_counter() - t0
        rate = ok / max(elapsed, 1e-3)
        log.info(
            f"  Done: {ok} indexed, {fail} failed  "
            f"({elapsed:.1f}s, {rate:.0f} mesh/s)"
        )

    log.info(f"\n{'='*52}")
    log.info(f"Index stats: {index.stats()}")
    log.info(f"{'='*52}")


if __name__ == "__main__":
    # Required on macOS / Windows where the default multiprocessing start
    # method is "spawn" — without this guard child processes re-run main().
    from multiprocessing import freeze_support

    freeze_support()
    main()
