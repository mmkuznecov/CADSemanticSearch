"""
embedders/registration.py
─────────────────────────────────────────────────────────────
Rigid (or rotation-free) mesh-to-mesh alignment.

Pipeline:
    1. Sample surface points from each mesh via common.surface.sample_fps
       (oversample uniformly + FPS subsample for more uniform spatial
       coverage — directly improves PCA-axis stability).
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

Display-frame normalisation
───────────────────────────
``normalize_for_display`` is re-exported from ``common.normalize`` for
back-compat. New code should import directly from common.normalize.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TypedDict

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from common.normalize import for_display as normalize_for_display  # back-compat
from common.surface import sample_fps

log = logging.getLogger(__name__)


# Re-export so existing imports keep working:
#     from embedders.registration import normalize_for_display
__all__ = [
    "align_meshes",
    "load_points_by_id",
    "normalize_for_display",
    "points_path_for",
    "sample_mesh_points",
]


# ─────────────────────────────────────────────────────────────
# Sampling (thin wrapper for back-compat)
# ─────────────────────────────────────────────────────────────


def sample_mesh_points(
    mesh: trimesh.Trimesh,
    n_points: int = 4096,
    oversample: int = 4,
) -> np.ndarray:
    """Back-compat wrapper for common.surface.sample_fps."""
    return sample_fps(mesh, n_points=n_points, oversample=oversample)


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
    if not model_id or not model_id.replace("-", "").replace("_", "").isalnum():
        return None
    p = points_path_for(model_id, pointclouds_dir)
    if not p.exists():
        return None
    try:
        pts = np.load(str(p))
    except Exception as e:
        log.debug(f"Failed to load {p}: {e}")
        return None
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0 or not np.isfinite(pts).all():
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


class _Candidate(TypedDict):
    R: np.ndarray
    t: np.ndarray
    P_aligned: np.ndarray
    signs: tuple[int, int, int] | None
    rms: float


def _pca_candidates(P: np.ndarray, Q: np.ndarray) -> list[_Candidate]:
    """4 PCA-flip candidates (det = +1 for each)."""
    cP, VP, _ = _pca_frame(P)
    cQ, VQ, _ = _pca_frame(Q)
    cands: list[_Candidate] = []
    for s0 in (+1, -1):
        for s1 in (+1, -1):
            S = np.diag([s0, s1, s0 * s1])  # third sign keeps det = +1
            R = VQ @ S @ VP.T
            t = cQ - R @ cP
            cands.append(
                {
                    "R": R,
                    "t": t,
                    "P_aligned": _apply_rt(P, R, t),
                    "signs": (s0, s1, s0 * s1),
                    "rms": float("inf"),
                }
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
        distances, idx = tQ.query(P_curr)
        d = np.asarray(distances)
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
    deviations: bool = False,
    tolerance: float = 0.04,
    max_iter: int = 80,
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
        target_cached  : whether target_points were pre-computed
        source_cached  : whether source_points were pre-computed
    """
    # ── Resolve source points ────────────────────────────────
    if source_points is not None:
        P = np.ascontiguousarray(source_points, dtype=np.float32)
        source_cached = True
    elif source is not None:
        P = sample_fps(source, n_points=n_points)
        source_cached = False
    else:
        raise ValueError("align_meshes needs either `source` or `source_points`")

    # ── Resolve target points ────────────────────────────────
    if target_points is not None:
        Q = np.ascontiguousarray(target_points, dtype=np.float32)
        target_cached = True
    elif target is not None:
        Q = sample_fps(target, n_points=n_points)
        target_cached = False
    else:
        raise ValueError("align_meshes needs either `target` or `target_points`")

    if min(len(P), len(Q)) < 10 or not 0 < trimmed_ratio <= 1:
        raise ValueError("Need at least ten points and 0 < trimmed_ratio <= 1")
    # ── Pre-alignment RMS ────────────────────────────────────
    tQ = cKDTree(Q)
    rms_initial = float(np.sqrt(np.mean(tQ.query(P)[0] ** 2)))

    # ── PCA coarse ───────────────────────────────────────────
    cands = _pca_candidates(P, Q)
    for c in cands:
        c["rms"] = float(np.sqrt(np.mean(tQ.query(c["P_aligned"])[0] ** 2)))
    best: _Candidate = min(cands, key=lambda c: c["rms"])
    # Near-symmetric objects can have unstable PCA axes.
    if rms_initial <= best["rms"]:
        best = {"R": np.eye(3), "t": np.zeros(3), "P_aligned": P, "signs": None, "rms": rms_initial}

    # ── ICP refinement ──────────────────────────────────────
    R_icp, t_icp, _, hist = _icp(
        best["P_aligned"],
        Q,
        max_iter=max_iter,
        tol=1e-7,
        trimmed_ratio=trimmed_ratio,
    )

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

    # Always report all-point distances *after* applying the returned matrix.
    final = _apply_rt(P, R_tot, t_tot)
    d = np.asarray(tQ.query(final)[0])
    reverse = np.asarray(cKDTree(final).query(Q)[0])
    rms_final = float(np.sqrt(np.mean(d**2)))
    extra = {}
    if deviations:
        extra = {
            "samples": final.round(6).ravel().tolist(),
            "distances": d.round(6).tolist(),
            "target_samples": Q.round(6).ravel().tolist(),
            "target_distances": reverse.round(6).tolist(),
        }
    return {
        **extra,
        "chamfer": float((d.mean() + reverse.mean()) / 2),
        "directed": float(d.mean()),
        "hausdorff": float(max(d.max(), reverse.max())),
        "coverage": float(((d <= tolerance).mean() + (reverse <= tolerance).mean()) / 2),
        "tolerance": tolerance,
        "matrix": M.flatten().tolist(),  # row-major 16 floats
        "rms_initial": rms_initial,
        "rms_pca": best["rms"],
        "rms_final": rms_final,
        "pca_signs": best["signs"],
        "iterations": len(hist),
        "n_points": int(min(len(P), len(Q))),
        "target_cached": target_cached,
        "source_cached": source_cached,
    }
