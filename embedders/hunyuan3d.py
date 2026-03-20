"""
embedders/hunyuan3d.py
─────────────────────────────────────────────────────────────
Hunyuan3D-2 ShapeVAE encoder as a mesh embedder.

The ShapeVAE encoder takes a point cloud (positions + normals)
sampled from a mesh surface and produces a latent vector.
We use the posterior mean as a deterministic embedding.

Setup (one-time):
    git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2 vendor/Hunyuan3D-2
    cd vendor/Hunyuan3D-2 && pip install -r requirements.txt && pip install -e .
    cd ../..
    huggingface-cli download tencent/Hunyuan3D-2 \
        --include "hunyuan3d-dit-v2-0/*" --local-dir ./data/hunyuan3d

Enable in API:
    USE_HUNYUAN=1 uvicorn api.main:app --port 8000

The embedder gracefully falls back to zeros if hy3dgen is not installed,
so the rest of the system continues to work without it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

from .base import BaseEmbedder, EmbedderRegistry

log = logging.getLogger(__name__)

# Default HuggingFace model id
_DEFAULT_MODEL = "tencent/Hunyuan3D-2"
_DEFAULT_SUBFOLDER = "hunyuan3d-dit-v2-0"


@EmbedderRegistry.register
class Hunyuan3DEmbedder(BaseEmbedder):
    """
    Wraps Hunyuan3D-2 ShapeVAE encoder.

    Input  : trimesh.Trimesh
    Output : float32 array of shape (dim,)
               = mean-pooled VAE posterior mean over latent tokens

    Args:
        model_path  : HuggingFace repo id OR local directory containing
                      the checkpoint.  Default: "tencent/Hunyuan3D-2"
        subfolder   : subfolder inside the repo.  Default: "hunyuan3d-dit-v2-0"
        n_points    : number of surface points to sample (default 4096)
        device      : "cuda" or "cpu"
    """

    name = "hunyuan3d"
    dim = 512  # ShapeVAE latent dim (updated after first encode if different)

    def __init__(
        self,
        model_path: str | Path | None = None,
        subfolder: str = _DEFAULT_SUBFOLDER,
        n_points: int = 4096,
        device: str = "cuda",
    ):
        self.n_points = n_points
        self.device = device
        self._vae = None
        self._model_path = str(model_path or _DEFAULT_MODEL)
        self._subfolder = subfolder
        self._load()

    # ── load ─────────────────────────────────────────────────

    def _load(self):
        try:
            import torch

            self._torch = torch
        except ImportError:
            log.warning("PyTorch not installed — Hunyuan3DEmbedder will return zeros.")
            return

        try:
            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        except ImportError:
            log.warning(
                "hy3dgen not found. Install:\n"
                "  git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2 vendor/Hunyuan3D-2\n"
                "  cd vendor/Hunyuan3D-2 && pip install -r requirements.txt && pip install -e ."
            )
            return

        try:
            log.info(
                f"Loading Hunyuan3D-2 VAE from {self._model_path}/{self._subfolder} …"
            )

            # Load only the VAE part of the pipeline (much lighter than the full DiT)
            pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                self._model_path,
                subfolder=self._subfolder,
                use_safetensors=True,
            )
            self._vae = pipeline.vae.to(device=self.device).eval()

            # probe actual latent dim
            with self._torch.no_grad():
                dummy = self._torch.zeros(1, 6, self.n_points).to(self.device)
                try:
                    z = self._vae.encode(dummy).mean
                    if z.dim() == 3:
                        z = z.mean(1)
                    self.dim = z.shape[-1]
                except Exception:
                    pass  # keep default dim=512

            log.info(f"Hunyuan3D VAE loaded — latent dim={self.dim}")

        except Exception as e:
            log.warning(f"Could not load Hunyuan3D VAE: {e}")
            self._vae = None

    # ── sampling ──────────────────────────────────────────────

    def _mesh_to_pointcloud(self, mesh: trimesh.Trimesh) -> "torch.Tensor":
        """
        Sample n_points from mesh surface with normals.
        Returns (1, 6, N) float32 tensor on self.device.
          channels: [x, y, z, nx, ny, nz]
        """
        pts, face_idx = trimesh.sample.sample_surface(mesh, self.n_points)
        normals = mesh.face_normals[face_idx].astype(np.float32)
        pts = pts.astype(np.float32)

        # normalise to unit sphere
        pts -= pts.mean(axis=0)
        scale = np.max(np.linalg.norm(pts, axis=1)) + 1e-8
        pts /= scale

        # normalise normals
        norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
        normals /= norms

        # shape: (1, 6, N)
        pc = np.concatenate([pts, normals], axis=1).T[np.newaxis]  # (1, 6, N)
        return self._torch.from_numpy(pc).float().to(self.device)

    # ── embed ─────────────────────────────────────────────────

    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        if self._vae is None:
            log.debug("Hunyuan3D VAE not loaded — returning zeros")
            return np.zeros(self.dim, dtype=np.float32)

        try:
            pc = self._mesh_to_pointcloud(mesh)  # (1, 6, N)

            with self._torch.no_grad():
                posterior = self._vae.encode(pc)
                z = posterior.mean  # (1, T, D) or (1, D)
                if z.dim() == 3:
                    z = z.mean(dim=1)  # mean-pool over tokens → (1, D)
                z = z.squeeze(0)  # (D,)

            vec = z.cpu().float().numpy()
            self.dim = len(vec)
            return vec.astype(np.float32)

        except Exception as e:
            log.warning(f"Hunyuan3D encode failed: {e}")
            return np.zeros(self.dim, dtype=np.float32)

    def embed_batch(self, meshes: list[trimesh.Trimesh]) -> np.ndarray:
        """GPU-batched encode for build_index speed."""
        if self._vae is None:
            return np.zeros((len(meshes), self.dim), dtype=np.float32)

        try:
            pcs = self._torch.cat(
                [self._mesh_to_pointcloud(m) for m in meshes], dim=0
            )  # (B, 6, N)

            with self._torch.no_grad():
                posterior = self._vae.encode(pcs)
                z = posterior.mean
                if z.dim() == 3:
                    z = z.mean(dim=1)

            return z.cpu().float().numpy().astype(np.float32)

        except Exception as e:
            log.warning(f"Hunyuan3D batch encode failed: {e}")
            return np.zeros((len(meshes), self.dim), dtype=np.float32)
