"""
scripts/visualize_embeddings.py
────────────────────────────────────────────────────────────────────────────────
Embedding space visualisation for CADFind.

What this script produces (all saved to --outdir, default: viz_output/):

  1. pca_2d_{embedder}.png        — 2-D PCA scatter of N meshes per embedder
  2. tsne_{embedder}.png          — t-SNE scatter per embedder
  3. umap_{embedder}.png          — UMAP scatter per embedder
  4. dim_dist_{embedder}.png      — distribution of each embedding dimension
  5. embedder_correlation.png     — cross-embedder similarity matrix
  6. pointcloud_pca_{model_id}.png — per-point PCA colouring on a single mesh
                                     (one per embedder that supports per-point viz)
  7. nn_grid_{model_id}.png       — query mesh + top-5 nearest neighbours

Usage:
    python scripts/visualize_embeddings.py                      # 200 random samples
    python scripts/visualize_embeddings.py --n 500 --seed 42
    python scripts/visualize_embeddings.py --model-id 00000042  # specific query mesh
    python scripts/visualize_embeddings.py --outdir my_plots/
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import trimesh

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── register all embedders ────────────────────────────────────────────────────
from embedders.physics import (  # noqa: F401
    GlobalGeometricEmbedder,
    ShapeDistributionEmbedder,
    MinkowskiFunctionalEmbedder,
    SphericalHarmonicsEmbedder,
)
from embedders.hunyuan3d import Hunyuan3DEmbedder  # noqa: F401
from embedders.base import EmbedderRegistry

# ── style ─────────────────────────────────────────────────────────────────────
PALETTE = [
    "#e85d26",
    "#f09b5a",
    "#4ade80",
    "#60a5fa",
    "#a78bfa",
    "#f472b6",
    "#34d399",
    "#fbbf24",
]
plt.rcParams.update(
    {
        "figure.facecolor": "#0a0a0f",
        "axes.facecolor": "#12121a",
        "axes.edgecolor": "#2a2a3f",
        "axes.labelcolor": "#e8e8f0",
        "xtick.color": "#6b6b8a",
        "ytick.color": "#6b6b8a",
        "text.color": "#e8e8f0",
        "grid.color": "#2a2a3f",
        "grid.alpha": 0.5,
        "font.family": "monospace",
        "figure.dpi": 120,
    }
)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────


def load_catalogue(db_path: Path, n: int, seed: int) -> list[dict]:
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT model_id, name, n_vertices, n_faces, surface_area, volume, mesh_path "
        "FROM models WHERE mesh_path != '' ORDER BY model_id"
    ).fetchall()
    conn.close()

    rng = np.random.default_rng(seed)
    if len(rows) > n:
        idx = rng.choice(len(rows), n, replace=False)
        rows = [rows[i] for i in sorted(idx)]

    return [
        dict(
            model_id=r[0],
            name=r[1],
            n_vertices=r[2],
            n_faces=r[3],
            surface_area=r[4],
            volume=r[5],
            mesh_path=r[6],
        )
        for r in rows
    ]


def load_mesh(processed_dir: Path, mesh_path: str) -> trimesh.Trimesh | None:
    path = processed_dir / mesh_path
    if not path.exists():
        return None
    try:
        m = trimesh.load(str(path), force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(list(m.geometry.values()))
        return m if isinstance(m, trimesh.Trimesh) and len(m.faces) > 0 else None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Embedding computation
# ─────────────────────────────────────────────────────────────────────────────


def compute_embeddings(
    records: list[dict],
    processed_dir: Path,
    embedder_names: list[str],
) -> dict[str, tuple[np.ndarray, list[dict]]]:
    """
    Returns {embedder_name: (matrix (N, D), valid_records)}
    """
    embedders = {}
    for name in embedder_names:
        try:
            embedders[name] = EmbedderRegistry.get(name)
            log.info(f"  Loaded embedder: {name}  dim={embedders[name].dim}")
        except KeyError:
            log.warning(f"  Embedder '{name}' not registered — skipping")

    if not embedders:
        log.error("No embedders available.")
        sys.exit(1)

    # load all meshes once
    log.info(f"Loading {len(records)} meshes ...")
    meshes, valid_records = [], []
    for rec in records:
        m = load_mesh(processed_dir, rec["mesh_path"])
        if m is not None:
            meshes.append(m)
            valid_records.append(rec)

    log.info(f"  {len(meshes)} meshes loaded successfully")

    results = {}
    for name, emb in embedders.items():
        log.info(f"Embedding with {name} ...")
        t0 = time.perf_counter()
        vecs = []
        for m in meshes:
            try:
                vecs.append(emb.embed(m).astype(np.float32))
            except Exception as e:
                log.debug(f"  {name} failed on mesh: {e}")
                vecs.append(np.zeros(emb.dim, dtype=np.float32))
        matrix = np.stack(vecs)
        elapsed = time.perf_counter() - t0
        log.info(f"  {name}: shape={matrix.shape}  ({elapsed:.1f}s)")
        results[name] = (matrix, valid_records)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 — 2-D PCA scatter
# ─────────────────────────────────────────────────────────────────────────────


def plot_pca_2d(matrix: np.ndarray, records: list[dict], name: str, outdir: Path):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    X = StandardScaler().fit_transform(matrix)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)

    # colour by log surface area (geometric property, not label)
    areas = np.array([r["surface_area"] or 1.0 for r in records])
    areas = np.log1p(areas)
    areas = (areas - areas.min()) / (areas.max() - areas.min() + 1e-8)

    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=areas,
        cmap="plasma",
        s=8,
        alpha=0.7,
        linewidths=0,
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("log(surface area) normalised", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1  ({var[0]*100:.1f}% var)", fontsize=9)
    ax.set_ylabel(f"PC2  ({var[1]*100:.1f}% var)", fontsize=9)
    ax.set_title(
        f"PCA 2-D — {name}  (n={len(records)})", fontsize=11, color="#e85d26", pad=10
    )
    ax.grid(True)

    out = outdir / f"pca_2d_{name}.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 — t-SNE
# ─────────────────────────────────────────────────────────────────────────────


def plot_tsne(matrix: np.ndarray, records: list[dict], name: str, outdir: Path):
    from sklearn.preprocessing import StandardScaler
    from sklearn.manifold import TSNE

    n = len(matrix)
    perplexity = min(30, n // 4)
    if n < 10:
        log.warning(f"  Too few samples for t-SNE ({n}), skipping")
        return

    X = StandardScaler().fit_transform(matrix)

    # pre-reduce with PCA if high-dim (speeds up t-SNE a lot)
    if X.shape[1] > 50:
        from sklearn.decomposition import PCA

        X = PCA(n_components=50, random_state=42).fit_transform(X)

    log.info(f"  Running t-SNE (n={n}, perplexity={perplexity}) ...")
    coords = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=42,
        n_iter=1000,
    ).fit_transform(X)

    sizes = np.array([r["n_faces"] or 1 for r in records], dtype=float)
    sizes = np.log1p(sizes)
    sizes = (sizes - sizes.min()) / (sizes.max() - sizes.min() + 1e-8)

    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=sizes,
        cmap="viridis",
        s=8,
        alpha=0.75,
        linewidths=0,
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("log(n_faces) normalised", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    ax.set_xlabel("t-SNE 1", fontsize=9)
    ax.set_ylabel("t-SNE 2", fontsize=9)
    ax.set_title(f"t-SNE — {name}  (n={n})", fontsize=11, color="#e85d26", pad=10)
    ax.grid(True)

    out = outdir / f"tsne_{name}.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3 — UMAP
# ─────────────────────────────────────────────────────────────────────────────


def plot_umap(matrix: np.ndarray, records: list[dict], name: str, outdir: Path):
    try:
        import umap as umap_lib
    except ImportError:
        log.warning("  umap-learn not installed, skipping UMAP plot")
        return

    from sklearn.preprocessing import StandardScaler

    n = len(matrix)
    if n < 15:
        log.warning(f"  Too few samples for UMAP ({n}), skipping")
        return

    X = StandardScaler().fit_transform(matrix)
    n_neighbors = min(15, n - 1)
    log.info(f"  Running UMAP (n={n}, n_neighbors={n_neighbors}) ...")

    reducer = umap_lib.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        random_state=42,
    )
    coords = reducer.fit_transform(X)

    # colour by volume (watertight models only, rest = 0)
    vols = np.array([r["volume"] or 0.0 for r in records])
    has_vol = vols > 0
    color_vals = np.zeros(n)
    if has_vol.any():
        v = np.log1p(np.abs(vols[has_vol]))
        v = (v - v.min()) / (v.max() - v.min() + 1e-8)
        color_vals[has_vol] = v

    fig, ax = plt.subplots(figsize=(9, 7))
    # non-watertight in grey
    if (~has_vol).any():
        ax.scatter(
            coords[~has_vol, 0],
            coords[~has_vol, 1],
            c="#2a2a3f",
            s=6,
            alpha=0.4,
            linewidths=0,
            label="no volume",
        )
    if has_vol.any():
        sc = ax.scatter(
            coords[has_vol, 0],
            coords[has_vol, 1],
            c=color_vals[has_vol],
            cmap="magma",
            s=9,
            alpha=0.8,
            linewidths=0,
            label="watertight",
        )
        cb = fig.colorbar(sc, ax=ax, pad=0.01)
        cb.set_label("log(volume) normalised", fontsize=8)
        cb.ax.tick_params(labelsize=7)

    ax.set_xlabel("UMAP 1", fontsize=9)
    ax.set_ylabel("UMAP 2", fontsize=9)
    ax.set_title(f"UMAP — {name}  (n={n})", fontsize=11, color="#e85d26", pad=10)
    ax.legend(fontsize=7, framealpha=0.2)
    ax.grid(True)

    out = outdir / f"umap_{name}.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4 — Dimension distributions
# ─────────────────────────────────────────────────────────────────────────────


def plot_dim_distributions(matrix: np.ndarray, name: str, outdir: Path):
    D = matrix.shape[1]
    # for high-dim embedders show first 32 dims + summary stats
    show_dims = min(D, 32)
    subset = matrix[:, :show_dims]

    cols = min(8, show_dims)
    rows = (show_dims + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 1.8))
    axes = np.array(axes).flatten() if rows * cols > 1 else [axes]

    for i in range(show_dims):
        ax = axes[i]
        vals = subset[:, i]
        rng = float(vals.max() - vals.min())
        color = PALETTE[i % len(PALETTE)]
        if rng < 1e-6:
            ax.axvline(float(vals.mean()), color=color, lw=2)
        else:
            lo = float(vals.min()) - rng * 0.05
            hi = float(vals.max()) + rng * 0.05
            ax.hist(
                vals, bins=15, range=(lo, hi), color=color, alpha=0.85, edgecolor="none"
            )
        ax.set_title(f"dim {i}", fontsize=7, pad=2)
        ax.tick_params(labelsize=5)
        ax.set_yticks([])

    # hide unused axes
    for j in range(show_dims, len(axes)):
        axes[j].set_visible(False)

    extra = f"  (showing first {show_dims} of {D})" if D > show_dims else ""
    fig.suptitle(
        f"Dimension distributions — {name}{extra}",
        fontsize=11,
        color="#e85d26",
        y=1.01,
    )
    fig.tight_layout()
    out = outdir / f"dim_dist_{name}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 5 — Cross-embedder correlation
# ─────────────────────────────────────────────────────────────────────────────


def plot_embedder_correlation(
    all_embeddings: dict[str, tuple[np.ndarray, list]],
    outdir: Path,
):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    names = list(all_embeddings.keys())
    if len(names) < 2:
        log.warning("  Need at least 2 embedders for correlation plot")
        return

    # project each embedder to 2-D PCA, then measure Kendall rank correlation
    # of pairwise distances between models
    n_models = len(next(iter(all_embeddings.values()))[0])
    projections = {}
    for name, (matrix, _) in all_embeddings.items():
        X = StandardScaler().fit_transform(matrix)
        pca = PCA(n_components=min(10, X.shape[1]), random_state=42)
        projections[name] = pca.fit_transform(X)

    # pairwise distance matrices → flatten → correlation
    from scipy.spatial.distance import pdist

    dist_vectors = {}
    for name, proj in projections.items():
        dist_vectors[name] = pdist(proj, metric="euclidean")

    corr = np.zeros((len(names), len(names)))
    from scipy.stats import spearmanr

    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            r, _ = spearmanr(dist_vectors[ni], dist_vectors[nj])
            corr[i, j] = r

    fig, ax = plt.subplots(figsize=(max(5, len(names) * 1.4), max(4, len(names) * 1.2)))
    im = ax.imshow(corr, vmin=0, vmax=1, cmap="plasma", aspect="auto")
    fig.colorbar(im, ax=ax, label="Spearman rank correlation of pairwise distances")

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)

    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j,
                i,
                f"{corr[i,j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if corr[i, j] < 0.7 else "black",
            )

    ax.set_title(
        "Cross-embedder correlation\n(Spearman of pairwise distances in PCA-10 space)",
        fontsize=10,
        color="#e85d26",
        pad=10,
    )

    out = outdir / "embedder_correlation.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 6 — Per-point PCA colouring on a single mesh
# ─────────────────────────────────────────────────────────────────────────────


def _local_geometry_features(
    mesh: trimesh.Trimesh,
    n_pts: int = 4096,
    k_neighbours: int = 32,
) -> np.ndarray:
    """
    Compute local geometric features for each sampled surface point.
    Returns (n_pts, D) float32 — features inspired by Yarotsky 2017.

    Per point we compute:
        - xyz  (3)
        - normal (3)
        - local planarity, linearity, scattering from neighbourhood PCA (3)
        - local surface area estimate (1)
        - local mean curvature proxy via normal variation (1)
        - local density (1)  → D = 12
    """
    from sklearn.neighbors import NearestNeighbors

    pts, face_idx = trimesh.sample.sample_surface(mesh, n_pts)
    pts = pts.astype(np.float32)
    normals = mesh.face_normals[face_idx].astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8

    # centre + scale
    pts -= pts.mean(axis=0)
    s = np.max(np.linalg.norm(pts, axis=1)) + 1e-8
    pts /= s

    nn = NearestNeighbors(n_neighbors=k_neighbours, algorithm="kd_tree")
    nn.fit(pts)
    dists, indices = nn.kneighbors(pts)

    feats = np.zeros((n_pts, 12), dtype=np.float32)
    feats[:, :3] = pts
    feats[:, 3:6] = normals

    for i in range(n_pts):
        nb_pts = pts[indices[i]]  # (k, 3)
        nb_normals = normals[indices[i]]  # (k, 3)

        # PCA of neighbourhood
        centered = nb_pts - nb_pts.mean(axis=0)
        cov = (centered.T @ centered) / k_neighbours
        eigvals = np.linalg.eigvalsh(cov)  # ascending
        eigvals = np.abs(eigvals) + 1e-10
        eigvals /= eigvals.sum()
        l1, l2, l3 = eigvals[2], eigvals[1], eigvals[0]  # descending

        feats[i, 6] = (l1 - l2) / (l1 + 1e-8)  # linearity
        feats[i, 7] = (l2 - l3) / (l1 + 1e-8)  # planarity
        feats[i, 8] = l3 / (l1 + 1e-8)  # scattering (sphericity)

        # local surface area proxy
        feats[i, 9] = dists[i].mean()

        # mean curvature proxy: average angle between centre normal and neighbours
        cos_a = np.clip((nb_normals * normals[i]).sum(axis=1), -1, 1)
        feats[i, 10] = np.arccos(cos_a).mean()

        # local point density
        feats[i, 11] = k_neighbours / (np.pi * (dists[i].max() ** 2) + 1e-8)

    return feats, pts, normals


def _pca_to_rgb(
    feats: np.ndarray, start: int = 0, brightness: float = 1.25
) -> np.ndarray:
    """Project (N, D) features onto 3 PCs → RGB in [0,1].  Pure numpy."""
    F = feats.astype(np.float32)
    F = F - F.mean(axis=0, keepdims=True)
    # truncated SVD — we only need a few components
    n_comp = 3 * (start + 1)
    _, _, Vt = np.linalg.svd(F, full_matrices=False)
    V = Vt[:n_comp].T  # (D, n_comp)
    proj = F @ V  # (N, n_comp)
    proj = proj[:, 3 * start : 3 * (start + 1)]  # pick 3 dims
    mn = proj.min(axis=0, keepdims=True)
    mx = proj.max(axis=0, keepdims=True)
    rgb = (proj - mn) / (mx - mn + 1e-8) * brightness
    return rgb.clip(0, 1)


def plot_pointcloud_pca(
    mesh: trimesh.Trimesh,
    model_id: str,
    outdir: Path,
    n_pts: int = 4096,
):
    """
    Visualise local geometry via PCA colouring — 3 panels:
      PC group 0 (structure), PC group 1 (texture), PC group 2 (fine detail)
    Plus raw feature channels in a bottom row.
    """
    log.info(f"  Computing per-point local features for {model_id} ...")
    feats, pts, normals = _local_geometry_features(mesh, n_pts=n_pts)

    # project to 2D for display (top-down XY, side XZ)
    views = {
        "top (XY)": (pts[:, 0], pts[:, 1]),
        "front (XZ)": (pts[:, 0], pts[:, 2]),
        "side (YZ)": (pts[:, 1], pts[:, 2]),
    }
    pca_groups = [
        ("PC 0-2 (structure)", 0),
        ("PC 3-5 (texture)", 1),
        ("PC 6-8 (detail)", 2),
    ]

    # ── top section: PCA colour groups × 3 views ──────────────
    n_rows = len(pca_groups) + 2  # pca groups + raw normals + raw geometry
    n_cols = len(views)
    fig = plt.figure(figsize=(n_cols * 4, n_rows * 3.5))
    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.4, wspace=0.1)

    for row, (pca_label, start) in enumerate(pca_groups):
        rgb = _pca_to_rgb(feats, start=start)
        for col, (view_label, (xv, yv)) in enumerate(views.items()):
            ax = fig.add_subplot(gs[row, col])
            ax.scatter(xv, yv, c=rgb, s=1.5, alpha=0.7, linewidths=0)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(pca_label, fontsize=8, labelpad=4)
            if row == 0:
                ax.set_title(view_label, fontsize=8, pad=4, color="#f09b5a")

    # ── row: normal directions coloured ──────────────────────
    row = len(pca_groups)
    norm_rgb = (normals * 0.5 + 0.5).clip(0, 1)  # map [-1,1] → [0,1]
    for col, (view_label, (xv, yv)) in enumerate(views.items()):
        ax = fig.add_subplot(gs[row, col])
        ax.scatter(xv, yv, c=norm_rgb, s=1.5, alpha=0.7, linewidths=0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel("Surface normals\n(RGB=XYZ)", fontsize=8, labelpad=4)

    # ── row: individual feature channels ─────────────────────
    row = len(pca_groups) + 1
    feat_labels = [
        "linearity",
        "planarity",
        "scattering",
        "local scale",
        "curvature",
        "density",
    ]
    feat_indices = [6, 7, 8, 9, 10, 11]
    # use only first 3 feature channels to fill 3 cols as RGB
    f_rgb = np.zeros((n_pts, 3), dtype=np.float32)
    for ci, fi in enumerate(feat_indices[:3]):
        v = feats[:, fi]
        v = (v - v.min()) / (v.max() - v.min() + 1e-8)
        f_rgb[:, ci] = v

    label = " / ".join(feat_labels[:3])
    for col, (view_label, (xv, yv)) in enumerate(views.items()):
        ax = fig.add_subplot(gs[row, col])
        ax.scatter(xv, yv, c=f_rgb, s=1.5, alpha=0.7, linewidths=0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel(f"Geo features\n({label})", fontsize=7, labelpad=4)

    fig.suptitle(
        f"Per-point PCA colouring — ABC-{model_id}  "
        f"({len(mesh.faces):,} faces, {n_pts:,} sampled points)",
        fontsize=11,
        color="#e85d26",
        y=1.005,
    )

    out = outdir / f"pointcloud_pca_{model_id}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 7 — Nearest-neighbour grid
# ─────────────────────────────────────────────────────────────────────────────


def plot_nn_grid(
    query_idx: int,
    matrix: np.ndarray,
    records: list[dict],
    meshes_dir: Path,
    processed_dir: Path,
    name: str,
    outdir: Path,
    k: int = 5,
):
    """Show query mesh + top-k nearest neighbours in embedding space."""
    import faiss

    query = matrix[query_idx].astype(np.float32).reshape(1, -1)
    M = matrix.astype(np.float32).copy()
    faiss.normalize_L2(query)
    faiss.normalize_L2(M)

    index = faiss.IndexFlatIP(M.shape[1])
    index.add(M)
    scores, idxs = index.search(query, k + 1)  # +1 because query itself is in the index
    scores, idxs = scores[0], idxs[0]

    # exclude the query itself
    neighbours = [
        (idxs[i], scores[i]) for i in range(len(idxs)) if idxs[i] != query_idx
    ][:k]

    show = [(query_idx, 1.0, "QUERY")] + [
        (ni, s, f"score {s:.3f}") for ni, s in neighbours
    ]

    n_show = len(show)
    fig, axes = plt.subplots(1, n_show, figsize=(n_show * 3.5, 4.5))
    if n_show == 1:
        axes = [axes]

    for ax, (idx, score, label) in zip(axes, show):
        rec = records[idx]
        mesh = load_mesh(processed_dir, rec["mesh_path"])
        if mesh is None:
            ax.text(
                0.5,
                0.5,
                "mesh not found",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=8,
            )
        else:
            # render top-down projection of vertices
            pts = mesh.vertices.copy()
            pts -= pts.mean(axis=0)
            s = np.max(np.linalg.norm(pts, axis=1)) + 1e-8
            pts /= s
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=0.5,
                alpha=0.4,
                c="#e85d26" if label == "QUERY" else "#f09b5a",
                linewidths=0,
            )
            ax.set_aspect("equal")

        ax.set_xticks([])
        ax.set_yticks([])
        color = "#e85d26" if label == "QUERY" else "#6b6b8a"
        ax.set_title(
            f"ABC-{rec['model_id']}\n{label}\n" f"{rec['n_faces']:,} faces",
            fontsize=7,
            color=color,
            pad=3,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(1.5 if label == "QUERY" else 0.5)

    fig.suptitle(
        f"Nearest neighbours — {name}  (query: ABC-{records[query_idx]['model_id']})",
        fontsize=10,
        color="#e85d26",
        y=1.02,
    )

    out = outdir / f"nn_grid_{name}_{records[query_idx]['model_id']}.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 8 — Summary dashboard
# ─────────────────────────────────────────────────────────────────────────────


def plot_summary_dashboard(
    all_embeddings: dict[str, tuple[np.ndarray, list]],
    outdir: Path,
):
    """Single figure showing PCA-2D for every embedder side by side."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    names = list(all_embeddings.keys())
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(n * 5, 4.5))
    if n == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        matrix, records = all_embeddings[name]
        X = StandardScaler().fit_transform(matrix)
        coords = PCA(n_components=2, random_state=42).fit_transform(X)

        areas = np.array([r["surface_area"] or 1.0 for r in records])
        areas = np.log1p(areas)
        areas = (areas - areas.min()) / (areas.max() - areas.min() + 1e-8)

        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=areas,
            cmap="plasma",
            s=5,
            alpha=0.7,
            linewidths=0,
        )
        ax.set_title(
            f"{name}\ndim={matrix.shape[1]}", fontsize=9, color="#f09b5a", pad=4
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(True)

    fig.suptitle(
        f"Embedding space comparison — PCA 2-D  (n={len(records)})",
        fontsize=12,
        color="#e85d26",
        y=1.02,
    )
    out = outdir / "summary_dashboard.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description="Visualise CADFind embedding spaces",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--db", type=Path, default=Path("data/catalogue.db"))
    ap.add_argument("--outdir", type=Path, default=Path("viz_output"))
    ap.add_argument(
        "--n", type=int, default=200, help="Number of meshes to sample (default: 200)"
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Model ID to use as NN query + pointcloud viz",
    )
    ap.add_argument(
        "--embedders",
        nargs="+",
        default=["global_geom", "shape_dist", "minkowski", "sph_harmonics"],
        help="Embedders to run",
    )
    ap.add_argument(
        "--skip-tsne", action="store_true", help="Skip t-SNE (slow for n > 1000)"
    )
    ap.add_argument("--skip-umap", action="store_true")
    ap.add_argument(
        "--n-pts",
        type=int,
        default=2048,
        help="Points to sample for per-point viz (default: 2048)",
    )
    args = ap.parse_args()

    if not args.db.exists():
        log.error(f"DB not found: {args.db}")
        sys.exit(1)

    args.outdir.mkdir(parents=True, exist_ok=True)
    log.info(f"Output directory: {args.outdir}")

    # ── load data ─────────────────────────────────────────────
    log.info(f"Loading catalogue (n={args.n}) ...")
    records = load_catalogue(args.db, args.n, args.seed)
    log.info(f"  {len(records)} records loaded")

    # ── compute embeddings ────────────────────────────────────
    all_embeddings = compute_embeddings(records, args.processed, args.embedders)

    # ── plots per embedder ────────────────────────────────────
    for name, (matrix, valid_records) in all_embeddings.items():
        log.info(f"\n── Plots for {name} ──")
        plot_pca_2d(matrix, valid_records, name, args.outdir)
        plot_dim_distributions(matrix, name, args.outdir)

        if not args.skip_tsne:
            plot_tsne(matrix, valid_records, name, args.outdir)
        if not args.skip_umap:
            plot_umap(matrix, valid_records, name, args.outdir)

        # NN grid
        if args.model_id:
            ids = [r["model_id"] for r in valid_records]
            if args.model_id in ids:
                qi = ids.index(args.model_id)
            else:
                log.warning(f"  model-id {args.model_id} not in sample, using index 0")
                qi = 0
        else:
            qi = 0

        try:
            import faiss

            plot_nn_grid(
                qi,
                matrix,
                valid_records,
                args.processed / "meshes",
                args.processed,
                name,
                args.outdir,
            )
        except ImportError:
            log.warning("  faiss not available, skipping NN grid")

    # ── cross-embedder plots ──────────────────────────────────
    if len(all_embeddings) > 1:
        log.info("\n── Cross-embedder plots ──")
        plot_embedder_correlation(all_embeddings, args.outdir)

    plot_summary_dashboard(all_embeddings, args.outdir)

    # ── per-point PCA on one mesh ─────────────────────────────
    log.info("\n── Per-point PCA colouring ──")
    first_record = list(all_embeddings.values())[0][1]

    if args.model_id:
        ids = [r["model_id"] for r in first_record]
        target_id = (
            args.model_id if args.model_id in ids else first_record[0]["model_id"]
        )
    else:
        target_id = first_record[0]["model_id"]

    target_rec = next(r for r in first_record if r["model_id"] == target_id)
    mesh = load_mesh(args.processed, target_rec["mesh_path"])
    if mesh is not None:
        plot_pointcloud_pca(mesh, target_id, args.outdir, n_pts=args.n_pts)
    else:
        log.warning(f"  Could not load mesh for {target_id}")

    # ── summary ───────────────────────────────────────────────
    plots = list(args.outdir.glob("*.png"))
    log.info(f"\n{'='*50}")
    log.info(f"Done!  {len(plots)} plots saved to: {args.outdir}/")
    for p in sorted(plots):
        log.info(f"  {p.name}")
    log.info(f"{'='*50}")


if __name__ == "__main__":
    main()
