"""
scripts/visualize_embeddings.py
─────────────────────────────────────────────────────────────
Run embedders over a handful of meshes and plot 2D projections (PCA + UMAP).

  python -m scripts.visualize_embeddings \\
      --processed data/processed --db data/catalogue.db \\
      --embedders yarotsky minkowski \\
      --limit 500 --out figs/

Each embedder gets its own subdirectory under --out with a PCA plot
and a UMAP plot (unless --skip-umap is given).

Requires the [viz] extra: matplotlib and umap-learn.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import umap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import embedders  # noqa: F401  (registers everything)  # noqa: E402
from common import db as catalog_db  # noqa: E402
from common.mesh_io import load_mesh  # noqa: E402
from embedders.base import EmbedderRegistry  # noqa: E402

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Embedding collection
# ─────────────────────────────────────────────────────────────


def compute_embeddings(
    pairs: list[tuple[str, Path]],
    embedder_name: str,
) -> tuple[list[str], np.ndarray]:
    """Run a single embedder over `pairs`. Returns (ids, matrix)."""
    emb = EmbedderRegistry.get(embedder_name)
    ids: list[str] = []
    vecs: list[np.ndarray] = []
    for mid, p in pairs:
        mesh = load_mesh(p)
        if mesh is None:
            continue
        try:
            v = emb.embed(mesh).astype(np.float32)
            ids.append(mid)
            vecs.append(v)
        except Exception as e:
            log.debug(f"{mid}: {e}")
    if not vecs:
        return [], np.zeros((0, emb.dim), dtype=np.float32)
    return ids, np.stack(vecs)


# ─────────────────────────────────────────────────────────────
# Projections
# ─────────────────────────────────────────────────────────────


def project_pca(X: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Plain PCA projection; X centred + scaled per column for stability."""
    X = X.astype(np.float64)
    Xc = X - X.mean(axis=0)
    std = Xc.std(axis=0) + 1e-12
    Xs = Xc / std
    cov = (Xs.T @ Xs) / max(len(Xs), 1)
    w, V = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    V = V[:, order[:n_components]]
    return (Xs @ V).astype(np.float32)


def project_umap(X: np.ndarray, n_neighbors: int = 15) -> np.ndarray:
    reducer = umap.UMAP(
        n_neighbors=min(n_neighbors, max(2, len(X) - 1)),
        min_dist=0.1,
        n_components=2,
        metric="cosine",
        random_state=42,
    )
    return reducer.fit_transform(X.astype(np.float32))


# ─────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────


def plot_scatter(proj: np.ndarray, ids: list[str], title: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(proj[:, 0], proj[:, 1], s=4, alpha=0.6, c="tab:blue", edgecolors="none")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    log.info(f"  → {out_path}")


# ─────────────────────────────────────────────────────────────
# Discovery
# ─────────────────────────────────────────────────────────────


def discover_meshes(
    db_path: Path,
    processed_dir: Path,
    limit: int | None,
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

    parser = argparse.ArgumentParser(
        description="Visualize 2D projections of embeddings"
    )
    parser.add_argument("--db", default="data/catalogue.db")
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--out", default="figs/")
    parser.add_argument(
        "--embedders",
        nargs="+",
        default=None,
        help="Embedders to visualize (default: all registered)",
    )
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument(
        "--skip-umap", action="store_true", help="Only plot PCA (skip UMAP step)"
    )
    args = parser.parse_args()

    if args.embedders is None:
        args.embedders = [n for n in EmbedderRegistry.list() if n != "hunyuan3d"]

    pairs = discover_meshes(Path(args.db), Path(args.processed), args.limit)
    log.info(f"Visualising over {len(pairs)} meshes (limit={args.limit})")
    if not pairs:
        log.error("No meshes found.")
        return

    out_root = Path(args.out)

    for emb_name in args.embedders:
        log.info(f"[{emb_name}] computing embeddings …")
        try:
            ids, X = compute_embeddings(pairs, emb_name)
        except KeyError as e:
            log.warning(f"Skipping unknown embedder: {e}")
            continue
        if len(X) == 0:
            log.warning(f"[{emb_name}] no embeddings produced")
            continue
        log.info(f"[{emb_name}] X shape = {X.shape}")

        emb_out = out_root / emb_name
        # PCA
        try:
            proj = project_pca(X)
            plot_scatter(proj, ids, f"{emb_name} — PCA", emb_out / "pca.png")
        except Exception as e:
            log.warning(f"[{emb_name}] PCA failed: {e}")

        # UMAP
        if not args.skip_umap and len(X) >= 4:
            try:
                proj = project_umap(X)
                plot_scatter(proj, ids, f"{emb_name} — UMAP", emb_out / "umap.png")
            except Exception as e:
                log.warning(f"[{emb_name}] UMAP failed: {e}")

    log.info("Done.")


if __name__ == "__main__":
    main()
