"""
scripts/build_pointclouds.py
─────────────────────────────────────────────────────────────
Pre-compute FPS-subsampled surface point clouds for every catalogue mesh.

Consumed by ``api.main`` /align — when the target mesh's pre-computed
points exist, the endpoint skips per-request sampling and just loads
``(n_points, 3) float32`` from disk (typical 2× speedup, more if FPS is
the live bottleneck).

Output layout (mirrors data/processed/meshes/):

    data/processed/pointclouds/
        00/
            00000014.npy       ← (n_points, 3) float32, display-frame
            00000042.npy
            ...
        01/
        ...

Each .npy holds the FPS-subsampled surface of the **display-normalised**
mesh (centered on its vertex centroid, scaled so max bbox dim = 1.8) —
matching exactly the frame the /align endpoint operates in.

Each file is ~48 KB at n_points=4096. For a 14,608-mesh catalogue:
~700 MB total.

Parallelism
───────────
Mesh loading + FPS sampling is farmed out to joblib worker processes
(loky backend, spawn-safe). The main process only handles dispatch and
progress reporting; workers do the heavy lifting.

Resumability
────────────
Already-cached models are skipped by default. Use ``--force`` to
regenerate everything.

Usage
─────
    python scripts/build_pointclouds.py
    python scripts/build_pointclouds.py --workers 8 --n-points 4096
    python scripts/build_pointclouds.py --force         # overwrite existing
    python scripts/build_pointclouds.py --limit 100     # smoke test
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── project root on sys.path ─────────────────────────────────
_PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, _PROJECT_ROOT)

# ── joblib import (optional — graceful fallback) ─────────────
try:
    from joblib import Parallel, delayed as jdelayed

    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False
    log.warning(
        "joblib not installed — running sequentially. "
        "Install with: pip install joblib"
    )


# ─────────────────────────────────────────────────────────────
# Worker function (module-level so loky/spawn can pickle it)
# ─────────────────────────────────────────────────────────────


def _sample_one_chunk(
    chunk: list[tuple[str, str]],
    out_dir_str: str,
    n_points: int,
    oversample: int,
    force: bool,
    project_root: str,
) -> list[tuple[str, str, int]]:
    """
    Worker function called in a subprocess by joblib.

    Each chunk holds many (model_id, mesh_path_str) pairs. For each, the
    worker:
      1. Loads the mesh.
      2. Display-normalises it (center + scale to max-bbox-dim=1.8).
      3. Surface-samples ``n_points * oversample`` uniform points.
      4. FPS-subsamples to ``n_points`` (if fpsample installed).
      5. Saves to ``{out_dir}/{shard}/{model_id}.npy``.

    Returns list of (model_id, status, npoints) where status is one of:
        "ok"      : freshly computed and saved
        "skip"    : cache file already exists, --force not passed
        "empty"   : mesh had no faces / failed to parse
        "error: …": exception during sampling
    """
    # Ensure imports work in spawned processes
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    import trimesh  # noqa: WPS433
    from embedders.registration import normalize_for_display  # noqa: WPS433

    try:
        import fpsample  # noqa: WPS433

        has_fps = True
    except ImportError:
        has_fps = False

    out_dir = Path(out_dir_str)
    results: list[tuple[str, str, int]] = []

    for model_id, mesh_path_str in chunk:
        shard = model_id[:2]
        out_path = out_dir / shard / f"{model_id}.npy"

        if out_path.exists() and not force:
            results.append((model_id, "skip", 0))
            continue

        try:
            mesh = trimesh.load(mesh_path_str, force="mesh", process=False)
            if isinstance(mesh, trimesh.Scene):
                mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
                results.append((model_id, "empty", 0))
                continue

            # ── Display-frame normalisation (shared with api._normalize_for_display)
            mesh_disp = normalize_for_display(mesh)

            # ── Surface sample + FPS subsample
            n_request = int(n_points * oversample) if has_fps else int(n_points)
            pts, _ = trimesh.sample.sample_surface(mesh_disp, n_request)
            pts = pts.astype(np.float32)

            if has_fps and len(pts) > n_points:
                idx = fpsample.bucket_fps_kdline_sampling(
                    pts,
                    n_points,
                    h=5,
                    start_idx=0,
                )
                pts = pts[np.asarray(idx, dtype=np.int64)]

            # ── Ensure fixed shape (rare meshes might fall short)
            if len(pts) < n_points:
                extra, _ = trimesh.sample.sample_surface(
                    mesh_disp,
                    n_points - len(pts),
                )
                pts = np.vstack([pts, extra.astype(np.float32)])
            elif len(pts) > n_points:
                pts = pts[:n_points]

            # ── Save
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(out_path), pts.astype(np.float32, copy=False))
            results.append((model_id, "ok", int(len(pts))))

        except Exception as exc:  # noqa: BLE001
            results.append((model_id, f"error: {exc!r}", 0))

    return results


# ─────────────────────────────────────────────────────────────
# Dispatcher helpers
# ─────────────────────────────────────────────────────────────


def _gather_pairs(
    processed_dir: Path,
    db_path: Path,
    out_dir: Path,
    force: bool,
    limit: int,
) -> list[tuple[str, str]]:
    """Pull (model_id, full_mesh_path) from the DB, skipping already-cached
    rows (unless --force). Returns string paths for clean cross-process
    pickling."""
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT model_id, mesh_path FROM models WHERE mesh_path != ''",
    ).fetchall()
    conn.close()

    pairs: list[tuple[str, str]] = []
    for model_id, mesh_path in rows:
        full = processed_dir / mesh_path
        if not full.exists():
            continue
        if not force:
            shard = model_id[:2]
            if (out_dir / shard / f"{model_id}.npy").exists():
                continue
        pairs.append((model_id, str(full)))

    if limit > 0:
        pairs = pairs[:limit]
    return pairs


def _chunked(lst: list, size: int):
    for i in range(0, len(lst), size):
        yield lst[i : i + size]


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description="Pre-compute FPS-subsampled point clouds for /align",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--processed",
        type=Path,
        default=Path("data/processed"),
        help="Where data/processed/meshes/ lives (default: data/processed)",
    )
    ap.add_argument(
        "--db",
        type=Path,
        default=Path("data/catalogue.db"),
        help="SQLite catalogue (default: data/catalogue.db)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: <processed>/pointclouds)",
    )
    ap.add_argument(
        "--n-points",
        type=int,
        default=4096,
        help="Points per mesh after FPS subsampling (default: 4096)",
    )
    ap.add_argument(
        "--oversample",
        type=int,
        default=4,
        help="Uniform-sample this multiple of n_points first, then FPS to "
        "n_points. Larger → more uniform spatial coverage, slower. "
        "Default: 4 → sample 16384 then FPS-subsample to 4096.",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel worker processes. 0 = all CPUs (default), 1 = "
        "sequential (easy debugging), N = exactly N workers.",
    )
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=32,
        help="Meshes per worker job (default: 32). Larger → less IPC "
        "overhead, coarser progress updates.",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing .npy files (default: skip them).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max meshes to process (0 = all). Useful for smoke tests.",
    )
    args = ap.parse_args()

    if not args.db.exists():
        log.error(f"DB not found: {args.db}")
        sys.exit(1)
    if not (args.processed / "meshes").exists():
        log.error(f"meshes dir not found: {args.processed / 'meshes'}")
        sys.exit(1)

    out_dir = args.out if args.out is not None else (args.processed / "pointclouds")
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"Output: {out_dir}")
    log.info(
        f"n_points={args.n_points}  oversample={args.oversample}  "
        f"force={args.force}"
    )

    # joblib uses -1 to mean "all CPUs"
    n_jobs = args.workers if args.workers > 0 else -1

    # ── Gather pending work ─────────────────────────────────
    pairs = _gather_pairs(
        args.processed,
        args.db,
        out_dir,
        force=args.force,
        limit=args.limit,
    )
    if not pairs:
        log.info("Nothing to do (everything already cached, or DB empty).")
        return

    log.info(f"{len(pairs)} meshes to process")

    # ── Run ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    counts = {"ok": 0, "skip": 0, "empty": 0, "error": 0}
    errors: list[tuple[str, str]] = []

    force_sequential = (not _HAS_JOBLIB) or (n_jobs == 1)

    if force_sequential:
        if not _HAS_JOBLIB:
            log.info("Sequential mode (joblib not installed)")
        else:
            log.info("Sequential mode (--workers 1)")
        pbar = tqdm(pairs, desc="  pointclouds", unit="mesh")
        for model_id, mesh_path in pbar:
            results = _sample_one_chunk(
                [(model_id, mesh_path)],
                str(out_dir),
                args.n_points,
                args.oversample,
                args.force,
                _PROJECT_ROOT,
            )
            for mid, status, _ in results:
                if status == "ok":
                    counts["ok"] += 1
                elif status == "skip":
                    counts["skip"] += 1
                elif status == "empty":
                    counts["empty"] += 1
                else:
                    counts["error"] += 1
                    errors.append((mid, status))
            pbar.set_postfix(**counts)
    else:
        chunks = list(_chunked(pairs, args.chunk_size))
        log.info(
            f"Parallel mode: {len(chunks)} chunks × {args.chunk_size} "
            f"meshes, n_jobs={n_jobs}"
        )

        pbar = tqdm(total=len(pairs), desc="  pointclouds", unit="mesh")
        results_gen = Parallel(
            n_jobs=n_jobs,
            backend="loky",
            return_as="generator",
            verbose=0,
        )(
            jdelayed(_sample_one_chunk)(
                chunk,
                str(out_dir),
                args.n_points,
                args.oversample,
                args.force,
                _PROJECT_ROOT,
            )
            for chunk in chunks
        )
        for chunk_results in results_gen:
            for mid, status, _ in chunk_results:
                if status == "ok":
                    counts["ok"] += 1
                elif status == "skip":
                    counts["skip"] += 1
                elif status == "empty":
                    counts["empty"] += 1
                else:
                    counts["error"] += 1
                    errors.append((mid, status))
                pbar.update(1)
            pbar.set_postfix(**counts)
        pbar.close()

    elapsed = time.perf_counter() - t0
    rate = counts["ok"] / max(elapsed, 1e-3)

    log.info(f"\n{'=' * 60}")
    log.info(
        f"Done in {elapsed:.1f}s — "
        f"ok={counts['ok']}  skip={counts['skip']}  "
        f"empty={counts['empty']}  error={counts['error']}  "
        f"({rate:.0f} mesh/s)"
    )

    if errors:
        log.warning(f"\n{len(errors)} failures (first 10):")
        for mid, status in errors[:10]:
            log.warning(f"  {mid}: {status}")

    # ── Quick storage summary ───────────────────────────────
    total_bytes = 0
    n_files = 0
    for p in out_dir.rglob("*.npy"):
        total_bytes += p.stat().st_size
        n_files += 1
    log.info(
        f"\nCache size: {n_files} files, "
        f"{total_bytes / (1024**2):.1f} MB total "
        f"(avg {total_bytes / max(n_files, 1) / 1024:.1f} KB/file)"
    )
    log.info(f"{'=' * 60}")


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
