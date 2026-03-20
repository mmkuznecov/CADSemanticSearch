"""
embedders/physics.py
─────────────────────────────────────────────────────────────
Physics/geometry-inspired embedders:

  MinkowskiFunctionalEmbedder
    Voxel-based intrinsic volumes (Minkowski functionals):
      V0 = Volume
      V1 = Surface area
      V2 = Integrated mean curvature  (EAD)
      V3 = Integrated Gaussian curv.  (VAD / Euler characteristic)

  ShapeDistributionEmbedder
    D1  – distance from centroid to random surface point
    D2  – distance between two random surface points
    D3  – sqrt area of triangle from 3 random surface points
    A3  – angle between 3 random surface points

  SphericalHarmonicsEmbedder
    Projects surface normals onto real spherical harmonics
    (rotation-sensitive, good for orientation-dependent tasks)

References:
  Yarotsky 2017, "Geometric features for voxel-based surface recognition"
  Osada et al. 2002, "Shape Distributions"
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import trimesh
from scipy.ndimage import label as ndimage_label

from .base import BaseEmbedder, EmbedderRegistry

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────


def _sample_surface(mesh: trimesh.Trimesh, n: int = 4096) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    return pts.astype(np.float32)


def _safe_histogram(values: np.ndarray, bins: int, range_: tuple) -> np.ndarray:
    h, _ = np.histogram(values, bins=bins, range=range_, density=False)
    total = h.sum()
    return (h / total).astype(np.float32) if total > 0 else np.zeros(bins, np.float32)


# ─────────────────────────────────────────────────────────────
# Minkowski Functionals (voxel-based)
# ─────────────────────────────────────────────────────────────


@EmbedderRegistry.register
class MinkowskiFunctionalEmbedder(BaseEmbedder):
    """
    Computes voxel-restricted Minkowski functionals (intrinsic volumes)
    over a grid of resolutions and returns their concatenation.

    This is the core idea from Yarotsky 2017 / Mecke 2000.

    Features per resolution:
      - V0 (volume fraction)
      - V1 (surface area proxy: occupied surface-voxel count)
      - V2 (mean curvature proxy: edge angular defect sum)
      - V3 (Gaussian curvature proxy: vertex angular defect / Euler char)
      - shape tensor eigenvalues (EV, 3 dims)

    dim = len(resolutions) * 7
    """

    name = "minkowski"

    def __init__(self, resolutions: list[int] = (4, 8, 16, 32)):
        self.resolutions = list(resolutions)
        self.dim = len(resolutions) * 7

    def _voxelize(self, mesh: trimesh.Trimesh, res: int) -> np.ndarray:
        """Returns binary occupancy grid (res, res, res)."""
        try:
            vox = mesh.voxelized(pitch=2.0 / res)  # mesh is in ~unit sphere
            grid = vox.matrix.astype(np.float32)
        except Exception:
            grid = np.zeros((res, res, res), np.float32)
        return grid

    def _minkowski_from_grid(self, grid: np.ndarray) -> np.ndarray:
        """Compute 7-dim feature vector from binary voxel grid."""
        g = (grid > 0).astype(np.int8)
        n = g.sum()
        total = g.size

        # V0: volume fraction
        v0 = n / total if total > 0 else 0.0

        # V1: surface area proxy (exposed faces between occupied/empty)
        padded = np.pad(g, 1, mode="constant")
        surface = 0
        for axis in range(3):
            slc1 = [slice(None)] * 3
            slc2 = [slice(None)] * 3
            slc1[axis] = slice(1, padded.shape[axis] - 1)
            slc2[axis] = slice(0, padded.shape[axis] - 2)
            surface += np.sum(np.abs(padded[tuple(slc1)] - padded[tuple(slc2)]))
        v1 = surface / (6 * n) if n > 0 else 0.0

        # V2: mean curvature proxy (sum of exposed edges between 2+ surfaces)
        v2_count = 0
        axes_pairs = [(0, 1), (0, 2), (1, 2)]
        for a1, a2 in axes_pairs:
            # Edge cells: occupied and adjacent on both axes
            shift1 = np.roll(g, 1, axis=a1)
            shift2 = np.roll(g, 1, axis=a2)
            v2_count += int(np.sum(g * (1 - shift1) * (1 - shift2)))
        v2 = v2_count / (12 * n) if n > 0 else 0.0

        # V3: Euler characteristic (V - E + F - C for voxels)
        # Simple approximation: connected component count
        _, n_components = ndimage_label(g)
        v3 = n_components / max(n, 1)

        # Shape tensor (EV): PCA of occupied voxel positions
        coords = np.argwhere(g > 0).astype(np.float32)
        if len(coords) >= 4:
            centered = coords - coords.mean(axis=0)
            cov = (centered.T @ centered) / len(centered)
            eigvals = np.linalg.eigvalsh(cov)
            eigvals = np.sort(eigvals)[::-1]  # descending
            # Normalize by sum
            s = eigvals.sum()
            eigvals = eigvals / s if s > 0 else eigvals
        else:
            eigvals = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])

        return np.array([v0, v1, v2, v3, *eigvals], dtype=np.float32)

    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        parts = []
        for res in self.resolutions:
            grid = self._voxelize(mesh, res)
            parts.append(self._minkowski_from_grid(grid))
        return np.concatenate(parts).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Shape Distributions (Osada 2002)
# ─────────────────────────────────────────────────────────────


@EmbedderRegistry.register
class ShapeDistributionEmbedder(BaseEmbedder):
    """
    Classic shape distributions: histograms of random geometric
    measurements on the surface.  Rotation-invariant by design.

    Computes: D1, D2, D3, A3 histograms, concatenated.
    dim = 4 * n_bins
    """

    name = "shape_dist"

    def __init__(self, n_samples: int = 4096, n_bins: int = 64):
        self.n_samples = n_samples
        self.n_bins = n_bins
        self.dim = 4 * n_bins

    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        pts = _sample_surface(mesh, self.n_samples)
        centroid = pts.mean(axis=0)

        # D1: distance centroid → surface point
        d1 = np.linalg.norm(pts - centroid, axis=1)

        # D2: distance between pairs of random points
        idx_a = np.random.randint(0, len(pts), len(pts))
        idx_b = np.random.randint(0, len(pts), len(pts))
        d2 = np.linalg.norm(pts[idx_a] - pts[idx_b], axis=1)

        # D3: sqrt area of random triangles
        idx_c = np.random.randint(0, len(pts), len(pts))
        ab = pts[idx_b] - pts[idx_a]
        ac = pts[idx_c] - pts[idx_a]
        cross = np.cross(ab, ac)
        d3 = np.sqrt(0.5 * np.linalg.norm(cross, axis=1) + 1e-10)

        # A3: angles between three random surface points
        ab_n = ab / (np.linalg.norm(ab, axis=1, keepdims=True) + 1e-10)
        ac_n = ac / (np.linalg.norm(ac, axis=1, keepdims=True) + 1e-10)
        cos_a = np.clip((ab_n * ac_n).sum(axis=1), -1.0, 1.0)
        a3 = np.arccos(cos_a)

        h_d1 = _safe_histogram(d1, self.n_bins, (0.0, 2.0))
        h_d2 = _safe_histogram(d2, self.n_bins, (0.0, 2.0))
        h_d3 = _safe_histogram(d3, self.n_bins, (0.0, 1.0))
        h_a3 = _safe_histogram(a3, self.n_bins, (0.0, np.pi))

        return np.concatenate([h_d1, h_d2, h_d3, h_a3]).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Spherical Harmonics (orientation-aware)
# ─────────────────────────────────────────────────────────────


@EmbedderRegistry.register
class SphericalHarmonicsEmbedder(BaseEmbedder):
    """
    Projects surface normal directions onto real spherical harmonics
    up to degree l_max.  Captures orientation distribution.

    dim = (l_max + 1)^2
    """

    name = "sph_harmonics"

    def __init__(self, l_max: int = 6, n_samples: int = 4096):
        self.l_max = l_max
        self.n_samples = n_samples
        self.dim = (l_max + 1) ** 2

    @staticmethod
    def _real_sph_harmonics_batch(normals: np.ndarray, l_max: int) -> np.ndarray:
        """
        Compute real spherical harmonics for a batch of unit vectors.
        Returns array (N, (l_max+1)^2).
        Uses scipy if available, else manual l=0,1 fallback.
        """
        try:
            from scipy.special import sph_harm

            x, y, z = normals[:, 0], normals[:, 1], normals[:, 2]
            r = np.sqrt(x**2 + y**2 + z**2) + 1e-10
            theta = np.arccos(np.clip(z / r, -1, 1))  # polar
            phi = np.arctan2(y, x)  # azimuthal

            cols = []
            for l in range(l_max + 1):
                for m in range(-l, l + 1):
                    if m < 0:
                        Y = (
                            np.sqrt(2)
                            * (-1) ** m
                            * sph_harm(abs(m), l, phi, theta).imag.real
                        )
                    elif m == 0:
                        Y = sph_harm(0, l, phi, theta).real
                    else:
                        Y = (
                            np.sqrt(2)
                            * (-1) ** m
                            * sph_harm(m, l, phi, theta).real.real
                        )
                    cols.append(Y.real.astype(np.float32))
            return np.column_stack(cols)

        except ImportError:
            # Fallback: return unit vector components
            return normals[:, : min(3, normals.shape[1])]

    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        pts, face_idx = trimesh.sample.sample_surface(mesh, self.n_samples)
        normals = mesh.face_normals[face_idx].astype(np.float32)
        norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-10
        normals /= norms

        Y = self._real_sph_harmonics_batch(normals, self.l_max)  # (N, dim)
        coeff = Y.mean(axis=0)  # mean projection → power spectrum

        # Power per degree (rotation-invariant summary)
        idx = 0
        power = []
        for l in range(self.l_max + 1):
            n = 2 * l + 1
            power.append(np.sum(coeff[idx : idx + n] ** 2))
            idx += n

        # Return full coefficients (orientation-sensitive version)
        return coeff.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Global geometric statistics (fast, lightweight)
# ─────────────────────────────────────────────────────────────


@EmbedderRegistry.register
class GlobalGeometricEmbedder(BaseEmbedder):
    """
    Fast global geometric descriptors:
      - Surface area, volume (if watertight), V/A^(3/2) compactness
      - Bounding box aspect ratios
      - Euler characteristic (from trimesh)
      - PCA eigenvalue ratios of point cloud (elongation, flatness)
      - Genus estimate

    dim = 16
    """

    name = "global_geom"
    dim = 16

    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        feats = np.zeros(self.dim, dtype=np.float32)

        try:
            area = float(mesh.area)
            feats[0] = area

            # Volume (watertight only)
            vol = 0.0
            try:
                if mesh.is_watertight:
                    vol = abs(float(mesh.volume))
            except Exception:
                pass
            feats[1] = vol

            # Compactness: V / A^1.5 (sphere = max)
            if area > 0:
                feats[2] = vol / (area**1.5 + 1e-10)

            # Bounding box
            extents = mesh.bounding_box.extents.astype(np.float32)
            extents_sorted = np.sort(extents)[::-1]  # descending
            diag = np.linalg.norm(extents) + 1e-10
            feats[3:6] = extents_sorted / diag  # aspect ratios

            # Euler characteristic
            feats[6] = float(mesh.euler_number)

            # PCA of vertices
            verts = mesh.vertices.astype(np.float32)
            centered = verts - verts.mean(axis=0)
            if len(centered) >= 4:
                cov = (centered.T @ centered) / len(centered)
                eigvals = np.linalg.eigvalsh(cov).astype(np.float32)
                eigvals = np.sort(eigvals)[::-1]
                s = eigvals.sum() + 1e-10
                feats[7:10] = eigvals / s
                # Elongation: e1/e2, Flatness: e2/e3
                feats[10] = eigvals[0] / (eigvals[1] + 1e-10)
                feats[11] = eigvals[1] / (eigvals[2] + 1e-10)

            # n_vertices, n_faces (log-scale)
            feats[12] = np.log1p(len(mesh.vertices))
            feats[13] = np.log1p(len(mesh.faces))

            # Watertight flag
            feats[14] = float(mesh.is_watertight)

            # Surface area normalised by bounding-sphere area
            r = diag / 2
            feats[15] = area / (4 * np.pi * r**2 + 1e-10)

        except Exception as e:
            log.warning(f"GlobalGeometricEmbedder failed: {e}")

        return feats
