"""
embedders/registration.py
─────────────────────────────────────────────────────────────
Rigid (or rotation-free) mesh-to-mesh alignment.

Pipeline:
    1. Sample surface points from each mesh (oversample, then FPS-subsample
       via fpsample if available — gives more uniform spatial coverage
       than uniform random surface sampling, which directly improves PCA
       axis stability on long/elongated parts).
    2. PCA coarse alignment. Build 4 axis-flip candidates (sign ambiguity
       of eigenvectors), force det(R) = +1 so we never reflect, pick the
       candidate with smallest nearest-neighbour RMS to target.
    3. Trimmed point-to-point ICP refinement (default keep-ratio 0.8 —
       robust against asymmetric attachments).
    4. Return the full source → target affine as a 4×4 matrix.

Modes
─────
    * full rigid (default):  returns R, t
    * rotation_only=True:    returns R, t such that R is applied about the
                             source mesh's vertex centroid (translation 0
                             in world space — re-orients without moving).

Pre-computed point clouds
─────────────────────────
For the catalogue (target) side, point clouds can be pre-computed offline
by ``scripts/build_pointclouds.py`` and loaded at /align time, skipping
the per-request sampling step. Pass them via ``target_points=...``
(and optionally ``source_points=...``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

log = logging.getLogger(__name__)


try:
    import fpsample

    _HAS_FPSAMPLE = True
except ImportError:
    _HAS_FPSAMPLE = False


# ─────────────────────────────────────────────────────────────
# Display-frame normalisation
# ─────────────────────────────────────────────────────────────


def normalize_for_display(
    mesh: trimesh.Trimesh, target_max_dim: float = 1.8
) -> trimesh.Trimesh:
    """
    Mirror the client-side display normalisation in App.jsx:

        geo.center()                          # bbox center → origin
        geo.scale(target_max_dim / maxDim)    # bbox max dim → 1.8

    Important: THREE.js ``BufferGeometry.center()`` translates by the
    **bounding-box centre**, NOT the vertex mean. For most CAD meshes
    these are close, but for strongly asymmetric meshes (cones, long
    parts with heavy heads) the vertex mean is biased toward the dense
    side and the resulting frame doesn't match the UI's frame.

    Sampling, alignment, and voxelization-by-id should all use this
    function so the server's display frame matches the client's exactly,
    which lets us return 4×4 matrices that apply directly to the React
    BufferGeometry without coordinate-frame gymnastics.
    """
    m = mesh.copy()
    verts = m.vertices.astype(np.float64)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = (vmin + vmax) * 0.5  # ← bbox center, matches THREE.js
    verts = verts - center
    extents = vmax - vmin
    max_dim = float(extents.max())
    if max_dim > 1e-12:
        verts = verts * (target_max_dim / max_dim)
    m.vertices = verts
    return m


# ─────────────────────────────────────────────────────────────
# Sampling
# ─────────────────────────────────────────────────────────────


def sample_mesh_points(
    mesh: trimesh.Trimesh,
    n_points: int = 4096,
    oversample: int = 4,
) -> np.ndarray:
    """
    Surface-sample a mesh and (if fpsample is installed) refine the
    distribution via farthest-point sampling.

    Strategy: draw ``n_points * oversample`` uniform surface points, then
    keep the FPS-selected subset of size ``n_points``. FPS gives much more
    uniform spatial coverage than uniform sampling — important here
    because PCA on a non-uniformly-sampled long part biases the long axis
    toward whichever region got oversampled by chance.

    If fpsample is not installed, falls back to plain uniform sampling.
    """
    n_request = int(n_points * oversample) if _HAS_FPSAMPLE else n_points
    pts, _ = trimesh.sample.sample_surface(mesh, n_request)
    pts = pts.astype(np.float32)

    if _HAS_FPSAMPLE and len(pts) > n_points:
        # bucket_fps_kdline is the fastest variant. h=5 is a good default
        # for point clouds in the 4k-50k range per the fpsample bench.
        try:
            idx = fpsample.bucket_fps_kdline_sampling(
                pts,
                n_points,
                h=5,
                start_idx=0,
            )
            pts = pts[np.asarray(idx, dtype=np.int64)]
        except Exception as e:
            log.debug(f"fpsample failed, using uniform sampling: {e}")

    return pts


# ─────────────────────────────────────────────────────────────
# Pre-computed point cloud loader
# ─────────────────────────────────────────────────────────────


def points_path_for(model_id: str, pointclouds_dir: Path | str) -> Path:
    """Return the .npy path where ``model_id``'s cached point cloud lives.

    Uses the same 2-character sharding as ``data/processed/meshes/``
    (e.g. model_id ``00000014`` → ``{pc_dir}/00/00000014.npy``).
    """
    shard = model_id[:2]
    return Path(pointclouds_dir) / shard / f"{model_id}.npy"


def load_points_by_id(
    model_id: str,
    pointclouds_dir: Path | str,
) -> np.ndarray | None:
    """Load a pre-computed FPS point cloud from the cache, or None on miss.

    Returns float32 array of shape (N, 3). Never raises on missing/corrupt
    files — caller can fall back to live sampling.
    """
    p = points_path_for(model_id, pointclouds_dir)
    if not p.exists():
        return None
    try:
        pts = np.load(str(p))
    except Exception as e:
        log.debug(f"Failed to load {p}: {e}")
        return None
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        log.debug(f"Cached points {p} have unexpected shape {pts.shape}")
        return None
    return pts.astype(np.float32, copy=False)


# ─────────────────────────────────────────────────────────────
# Rigid transform utilities
# ─────────────────────────────────────────────────────────────


def _apply_rt(P: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """y = R @ p + t  for every row p in P (row-form: P @ R.T + t)."""
    return P @ R.T + t


def _pca_frame(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (centroid, orthonormal axes as columns descending, eigvals desc).
    Right-handedness is forced so det(V) = +1 — otherwise the composed
    rotation R = V_Q @ S @ V_P.T can have determinant -1 (a reflection).
    """
    c = P.mean(axis=0)
    X = P - c
    cov = (X.T @ X) / max(len(P), 1)
    w, V = np.linalg.eigh(cov)  # ascending
    order = np.argsort(w)[::-1]
    V = V[:, order]
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1
    return c, V, w[order]


def _pca_candidates(P: np.ndarray, Q: np.ndarray) -> list[dict]:
    """4 PCA-flip candidates (det = +1 for each)."""
    cP, VP, _ = _pca_frame(P)
    cQ, VQ, _ = _pca_frame(Q)
    cands = []
    for s0 in (+1, -1):
        for s1 in (+1, -1):
            S = np.diag([s0, s1, s0 * s1])  # third sign keeps det = +1
            R = VQ @ S @ VP.T
            t = cQ - R @ cP
            cands.append(
                dict(
                    R=R,
                    t=t,
                    P_aligned=_apply_rt(P, R, t),
                    signs=(s0, s1, s0 * s1),
                )
            )
    return cands


def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Optimal rigid R,t mapping P → Q for matched rows."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    H = (P - cP).T @ (Q - cQ)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    t = cQ - R @ cP
    return R, t


def _icp(
    P: np.ndarray,
    Q: np.ndarray,
    max_iter: int = 80,
    tol: float = 1e-7,
    trimmed_ratio: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Point-to-point ICP. Returns (R_total, t_total, P_final, rms_history)."""
    tQ = cKDTree(Q)
    P_curr = P.copy()
    R_tot, t_tot = np.eye(3), np.zeros(3)
    history: list[float] = []

    for it in range(max_iter):
        d, idx = tQ.query(P_curr)
        Q_corr = Q[idx]

        if trimmed_ratio < 1.0:
            k = max(10, int(len(d) * trimmed_ratio))
            keep = np.argpartition(d, k - 1)[:k]
            R, t = _kabsch(P_curr[keep], Q_corr[keep])
            used = d[keep]
        else:
            R, t = _kabsch(P_curr, Q_corr)
            used = d

        P_curr = _apply_rt(P_curr, R, t)
        R_tot = R @ R_tot
        t_tot = R @ t_tot + t

        rms = float(np.sqrt(np.mean(used**2)))
        history.append(rms)
        if it > 0 and abs(history[-2] - history[-1]) < tol:
            break

    return R_tot, t_tot, P_curr, history


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────


def align_meshes(
    source: trimesh.Trimesh | None,
    target: trimesh.Trimesh | None = None,
    n_points: int = 4096,
    trimmed_ratio: float = 0.8,
    rotation_only: bool = False,
    target_points: np.ndarray | None = None,
    source_points: np.ndarray | None = None,
) -> dict:
    """
    Find the rigid transform mapping ``source`` onto ``target``.

    Parameters
    ──────────
    source, target    : input meshes (target may be ``None`` if
                        ``target_points`` is given).
    n_points          : surface samples per mesh after FPS subsampling
                        (ignored for sides where points are pre-computed).
    trimmed_ratio     : keep ratio for trimmed ICP (1.0 = full ICP).
    rotation_only     : if True, return only the rotational part —
                        translation is set so the rotation pivots around
                        the source mesh's vertex centroid (or, if no
                        source mesh is provided, the source point cloud's
                        centroid).
    target_points     : optional (N, 3) float32 array. When given, skip
                        sampling for the target — used to consume cached
                        FPS clouds from ``scripts/build_pointclouds.py``.
                        Points are expected to be in the same coordinate
                        frame as the source mesh's points (the API layer
                        handles display-frame normalisation on both sides
                        before calling this).
    source_points     : same idea for the source side (rarely used —
                        sources are usually fresh uploads).

    Returns
    ───────
    dict with:
        matrix         : list[16] floats, row-major 4x4 (source→target)
        rms_initial    : NN RMS before alignment
        rms_pca        : NN RMS after PCA coarse step
        rms_final      : NN RMS after ICP refinement
        pca_signs      : (s0, s1, s2) eigenvector signs of chosen candidate
        iterations     : ICP iteration count
        n_points       : min(|source|, |target|) actually used
        fpsample_used  : whether fpsample-accelerated FPS was used
        target_cached  : whether target_points were pre-computed
        source_cached  : whether source_points were pre-computed
    """
    # ── Resolve source points ────────────────────────────────
    if source_points is not None:
        P = np.ascontiguousarray(source_points, dtype=np.float32)
        source_cached = True
    elif source is not None:
        P = sample_mesh_points(source, n_points=n_points)
        source_cached = False
    else:
        raise ValueError("align_meshes needs either `source` or `source_points`")

    # ── Resolve target points ────────────────────────────────
    if target_points is not None:
        Q = np.ascontiguousarray(target_points, dtype=np.float32)
        target_cached = True
    elif target is not None:
        Q = sample_mesh_points(target, n_points=n_points)
        target_cached = False
    else:
        raise ValueError("align_meshes needs either `target` or `target_points`")

    # ── Pre-alignment RMS ────────────────────────────────────
    tQ = cKDTree(Q)
    rms_initial = float(np.sqrt(np.mean(tQ.query(P)[0] ** 2)))

    # ── PCA coarse ───────────────────────────────────────────
    cands = _pca_candidates(P, Q)
    for c in cands:
        c["rms"] = float(np.sqrt(np.mean(tQ.query(c["P_aligned"])[0] ** 2)))
    best = min(cands, key=lambda c: c["rms"])

    # ── ICP refinement ──────────────────────────────────────
    R_icp, t_icp, _, hist = _icp(
        best["P_aligned"],
        Q,
        max_iter=80,
        tol=1e-7,
        trimmed_ratio=trimmed_ratio,
    )
    rms_final = hist[-1] if hist else best["rms"]

    # ── Compose full transform ──────────────────────────────
    R_tot = R_icp @ best["R"]
    t_tot = R_icp @ best["t"] + t_icp

    if rotation_only:
        # Pivot rotation around source vertex centroid (fallback: sample
        # centroid) so the source stays put in world space — only its
        # orientation matches the target.
        if source is not None:
            c_src = source.vertices.mean(axis=0).astype(np.float64)
        else:
            c_src = P.mean(axis=0).astype(np.float64)
        t_tot = c_src - R_tot @ c_src

    M = np.eye(4)
    M[:3, :3] = R_tot
    M[:3, 3] = t_tot

    return {
        "matrix": M.flatten().tolist(),  # row-major 16 floats
        "rms_initial": rms_initial,
        "rms_pca": best["rms"],
        "rms_final": rms_final,
        "pca_signs": best["signs"],
        "iterations": len(hist),
        "n_points": int(min(len(P), len(Q))),
        "fpsample_used": _HAS_FPSAMPLE,
        "target_cached": target_cached,
        "source_cached": source_cached,
    }
