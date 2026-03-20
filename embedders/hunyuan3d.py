"""
embedders/hunyuan3d.py
─────────────────────────────────────────────────────────────
Neural embedder using Hunyuan3D-2 latent space.

Hunyuan3D-2 is a large 3D generation model from Tencent.
We use its shape encoder (VAE encoder) to extract a compact
latent representation of meshes.

GitHub: https://github.com/Tencent-Hunyuan/Hunyuan3D-2

Installation:
  git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2
  cd Hunyuan3D-2 && pip install -e .

The model expects either:
  (a) Point cloud input: (N, 3) float32
  (b) Occupancy / SDF grid

We use point cloud input (sampled surface points).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

from .base import BaseEmbedder, EmbedderRegistry

log = logging.getLogger(__name__)


@EmbedderRegistry.register
class Hunyuan3DEmbedder(BaseEmbedder):
    """
    Wraps the Hunyuan3D-2 shape VAE encoder.

    The encoder maps a point cloud to a latent vector.
    We use mean-pooling over the latent tokens as the embedding.

    Args:
        model_path: Path to the Hunyuan3D-2 checkpoint directory.
                    If None, tries to load from HuggingFace Hub.
        n_points:   Number of surface points to sample.
        device:     "cuda" or "cpu".
        latent_dim: Expected output dimensionality (model-dependent).
    """

    name = "hunyuan3d"
    dim = 512  # Hunyuan3D-2 latent dim (update if different checkpoint)

    def __init__(
        self,
        model_path: str | Path | None = None,
        n_points: int = 4096,
        device: str = "cuda",
        latent_dim: int = 512,
    ):
        self.n_points = n_points
        self.device = device
        self.dim = latent_dim
        self._model = None
        self._model_path = str(model_path) if model_path else None
        self._load_model()

    def _load_model(self):
        """Lazy-load the Hunyuan3D encoder."""
        try:
            import torch

            self._torch = torch

            # Try importing Hunyuan3D
            try:
                # Standard install path
                from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
                from hy3dgen.shapegen.models.autoencoders import ShapeVAE

                model_id = self._model_path or "tencent/Hunyuan3D-2"
                log.info(f"Loading Hunyuan3D-2 encoder from: {model_id}")

                # Load only the VAE encoder (lighter than full pipeline)
                self._vae = ShapeVAE.from_pretrained(model_id, subfolder="shapegen").to(
                    device=self.device, dtype=torch.float32
                )
                self._vae.eval()
                self._mode = "vae"
                log.info("Hunyuan3D-2 VAE encoder loaded.")

            except ImportError:
                # Fallback: try the older API
                log.warning(
                    "hy3dgen not found. "
                    "Install: git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2 "
                    "&& pip install -e ./Hunyuan3D-2"
                )
                self._mode = "mock"

        except ImportError:
            log.warning("PyTorch not found. Hunyuan3DEmbedder will return zeros.")
            self._mode = "mock"

    def _points_to_tensor(self, pts: np.ndarray):
        """Convert (N,3) array to (1,3,N) torch tensor on device."""
        t = self._torch.from_numpy(pts.T[np.newaxis]).float().to(self.device)
        return t

    def _encode_vae(self, pts: np.ndarray) -> np.ndarray:
        """Run VAE encoder and return latent mean vector."""
        import torch

        with torch.no_grad():
            x = self._points_to_tensor(pts)  # (1, 3, N)

            # Encode → posterior
            posterior = self._vae.encode(x)

            # Use mean of posterior as deterministic embedding
            z = posterior.mean  # (1, latent_tokens, latent_dim) or (1, dim)

            if z.dim() == 3:
                # Pool over tokens
                z = z.mean(dim=1)  # (1, dim)

            z = z.squeeze(0)  # (dim,)
            return z.cpu().float().numpy()

    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        if self._mode == "mock":
            log.debug("Hunyuan3D in mock mode, returning zeros.")
            return np.zeros(self.dim, dtype=np.float32)

        pts, _ = trimesh.sample.sample_surface(mesh, self.n_points)
        pts = pts.astype(np.float32)

        # Normalise point cloud to unit sphere
        centroid = pts.mean(axis=0)
        pts -= centroid
        scale = np.max(np.linalg.norm(pts, axis=1)) + 1e-10
        pts /= scale

        try:
            if self._mode == "vae":
                vec = self._encode_vae(pts)
            else:
                vec = np.zeros(self.dim, dtype=np.float32)

            self.dim = len(vec)  # update in case model dim differs
            return vec.astype(np.float32)

        except Exception as e:
            log.warning(f"Hunyuan3D encoding failed: {e}")
            return np.zeros(self.dim, dtype=np.float32)

    def embed_batch(self, meshes: list[trimesh.Trimesh]) -> np.ndarray:
        """Batch encode for GPU efficiency."""
        if self._mode == "mock" or self._mode != "vae":
            return super().embed_batch(meshes)

        import torch

        pts_list = []
        for mesh in meshes:
            pts, _ = trimesh.sample.sample_surface(mesh, self.n_points)
            pts = pts.astype(np.float32)
            pts -= pts.mean(axis=0)
            s = np.max(np.linalg.norm(pts, axis=1)) + 1e-10
            pts /= s
            pts_list.append(pts)

        # Batch tensor: (B, 3, N)
        batch = np.stack([p.T for p in pts_list])  # (B, 3, N)
        t = torch.from_numpy(batch).float().to(self.device)

        try:
            with torch.no_grad():
                posterior = self._vae.encode(t)
                z = posterior.mean
                if z.dim() == 3:
                    z = z.mean(dim=1)
                return z.cpu().float().numpy()
        except Exception as e:
            log.warning(f"Hunyuan3D batch encode failed: {e}")
            return np.zeros((len(meshes), self.dim), dtype=np.float32)
