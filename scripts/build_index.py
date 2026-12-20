"""
scripts/build_index.py
─────────────────────────────────────────────────────────────
Build FAISS indices for all processed meshes.

  python -m scripts.build_index --embedders yarotsky minkowski shape_dist

Parallelism: --workers N (joblib loky). Some neural embedders (Hunyuan3D)
hold large GPU/CPU resources and must stay single-threaded; they're
auto-detected via `_SEQUENTIAL_ONLY_EMBEDDERS` and forced to n_jobs=1.

The actual chunking + loky scaffolding lives in `common.parallel`.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

# `import embedders` registers everything (physics + hunyuan3d).
import embedders  # noqa: F401
from common import db as catalog_db
from common.normalize import unit_sphere
from common.parallel import chunked, ensure_path, run_chunks
from embedders.base import EmbedderRegistry
from indexer import CADIndex

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
log = logging.getLogger(__name__)

# Embedders that must run sequentially (heavy GPU model or single-threaded
# inference). Build with --workers 1 implicitly for these.
_SEQUENTIAL_ONLY_EMBEDDERS = {"hunyuan3d"}


# ─────────────────────────────────────────────────────────────
# Worker  (top-level so joblib/loky can pickle it)
# ─────────────────────────────────────────────────────────────


def _embed_chunk(chunk, embedder_name, project_root: str):
    """Embed a chunk of (model_id, mesh_path_str) tuples.

    Returns list of (model_id, vector_or_None). Failures yield None.
    """
    ensure_path(project_root)

    import embedders as _embedders  # noqa: F401  (registers in worker)
    from common.mesh_io import load_mesh as _load_mesh
    from embedders.base import EmbedderRegistry as _Reg

    try:
        emb = _Reg.get(embedder_name) if isinstance(embedder_name, str) else embedder_name
    except Exception:
        return [(mid, None) for mid, _ in chunk]

    out = []
    for model_id, mesh_path_str in chunk:
        mesh = _load_mesh(mesh_path_str)
        if mesh is None:
            out.append((model_id, None))
            continue
        try:
            vec = emb.embed(unit_sphere(mesh)).astype(np.float32)
            if not np.isfinite(vec).all() or np.linalg.norm(vec) < 1e-10:
                raise ValueError("invalid vector")
            out.append((model_id, vec))
        except Exception as exc:
            log.warning("%s/%s: %s", embedder_name, model_id, exc)
            out.append((model_id, None))
    return out


# ─────────────────────────────────────────────────────────────
# Per-embedder driver
# ─────────────────────────────────────────────────────────────


def build_one_embedder(
    emb,
    pairs: list[tuple[str, Path]],
    index: CADIndex,
    batch_size: int,
    n_jobs: int,
    chunk_size: int,
) -> tuple[int, int]:
    """Drive build for one embedder; returns (ok, fail) counts.

    Vectors are buffered up to `batch_size` and then handed to FAISS
    via `index.add_vectors` so we don't re-allocate on every result.
    """
    ok = 0
    fail = 0
    batch_ids: list[str] = []
    batch_vecs: list[np.ndarray] = []

    def _flush():
        if batch_ids:
            index.add_vectors(emb.name, batch_ids, np.stack(batch_vecs))
            if ok % (32 * batch_size) == 0:
                index.save(emb.name)
            batch_ids.clear()
            batch_vecs.clear()

    def _record(item):
        nonlocal ok, fail
        mid, vec = item
        if vec is not None:
            batch_ids.append(mid)
            batch_vecs.append(vec)
            ok += 1
            if len(batch_ids) >= batch_size:
                _flush()
        else:
            fail += 1

    force_seq = emb.name in _SEQUENTIAL_ONLY_EMBEDDERS or n_jobs == 1
    if force_seq and emb.name in _SEQUENTIAL_ONLY_EMBEDDERS and n_jobs != 1:
        log.info(f"  [{emb.name}] neural embedder — forcing single-threaded mode")

    chunks_str = list(
        chunked(
            [(mid, str(p)) for mid, p in pairs],
            chunk_size,
        )
    )
    run_chunks(
        chunks_str,
        _embed_chunk,
        emb if force_seq else emb.name,
        _PROJECT_ROOT,
        n_jobs=1 if force_seq else n_jobs,
        desc=f"  {emb.name}",
        unit="mesh",
        on_result=_record,
        collect=False,
    )

    _flush()
    return ok, fail


# ─────────────────────────────────────────────────────────────
# Discover meshes from catalogue
# ─────────────────────────────────────────────────────────────


def discover_meshes(
    db_path: Path,
    processed_dir: Path,
    limit: int | None = None,
) -> list[tuple[str, Path]]:
    pairs_raw = catalog_db.list_indexable_models(db_path)
    out: list[tuple[str, Path]] = []
    for mid, rel in pairs_raw:
        full = processed_dir / rel
        if full.exists():
            out.append((mid, full))
        if limit and len(out) >= limit:
            break
    return out


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Build FAISS indices")
    parser.add_argument("--db", default="data/catalogue.db")
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument(
        "--embedders",
        nargs="+",
        default=None,
        help="Embedders to build (default: all registered)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only process this many meshes")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Vectors per add_vectors() call (memory tradeoff)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel workers per embedder (default 1; 'auto' = -1 in joblib)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="Meshes per worker chunk (smaller = better load balancing)",
    )
    parser.add_argument("--backend", choices=["flat", "hnsw", "ivf"], default="flat")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    if args.embedders is None:
        args.embedders = [n for n in EmbedderRegistry.list() if n != "hunyuan3d"]

    db_path = Path(args.db)
    processed_dir = Path(args.processed)
    index_dir = Path(args.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    pairs = discover_meshes(db_path, processed_dir, limit=args.limit)
    log.info(f"Found {len(pairs)} indexable meshes")
    if not pairs:
        log.warning("Nothing to index — exiting.")
        return

    index = CADIndex(index_dir, db_path, args.backend)
    if not args.rebuild:
        index.load_all()
    failures = 0

    for emb_name in args.embedders:
        try:
            emb = EmbedderRegistry.get(emb_name)
        except KeyError as e:
            log.warning(f"Skipping unknown embedder: {e}")
            continue

        # Skip models already in this index
        existing = set(index._id_maps.get(emb_name, []))
        todo = [(mid, p) for mid, p in pairs if mid not in existing]
        log.info(f"[{emb_name}] {len(todo)} to build, {len(existing)} already indexed")
        if not todo:
            continue

        ok, fail = build_one_embedder(
            emb,
            todo,
            index,
            batch_size=args.batch_size,
            n_jobs=args.workers,
            chunk_size=args.chunk_size,
        )
        log.info(f"[{emb_name}] done: {ok} ok, {fail} failed")
        index.save(emb_name)
        failures += fail

    if failures:
        raise SystemExit(f"{failures} failed embeddings")
    log.info("All done.")
    log.info(f"Final index stats: {index.stats()}")


if __name__ == "__main__":
    # joblib loky needs freeze_support() on Windows/macOS
    from multiprocessing import freeze_support

    freeze_support()
    main()
