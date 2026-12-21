"""
embedders/base.py
─────────────────────────────────────────────────────────────
Unified embedder interface. Every embedder takes a trimesh.Trimesh
and returns a 1-D numpy float32 vector.

The registry tracks all available implementations and exposes a
combined/fused embedder for multi-signal search.
"""

from __future__ import annotations

import builtins
import logging
from abc import ABC, abstractmethod
from typing import ClassVar, TypeVar

import numpy as np
import trimesh

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Abstract base
# ─────────────────────────────────────────────────────────────


class BaseEmbedder(ABC):
    """
    Contract:
      embed(mesh)   → np.ndarray shape (dim,) float32
      dim           → int
      name          → str (unique, used as registry key)
    """

    name: ClassVar[str] = "base"
    dim: int = 0

    @abstractmethod
    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        """Compute embedding for one mesh. Must return float32 array of shape (dim,)."""
        ...

    def embed_batch(self, meshes: list[trimesh.Trimesh]) -> np.ndarray:
        """Default: loop. Override for GPU-batched embedders."""
        return np.stack([self.embed(m) for m in meshes]).astype(np.float32)

    def __repr__(self):
        return f"<{self.__class__.__name__} name={self.name!r} dim={self.dim}>"


# ─────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────


E = TypeVar("E", bound=BaseEmbedder)


class EmbedderRegistry:
    """Singleton registry of all available embedder classes."""

    _registry: ClassVar[dict[str, type[BaseEmbedder]]] = {}

    @classmethod
    def register(cls, embedder_cls: type[E]) -> type[E]:
        """Decorator: @EmbedderRegistry.register"""
        cls._registry[embedder_cls.name] = embedder_cls
        return embedder_cls

    @classmethod
    def get(cls, name: str, **kwargs) -> BaseEmbedder:
        """Instantiate a registered embedder by name."""
        if name not in cls._registry:
            raise KeyError(f"Embedder '{name}' not found. Available: {list(cls._registry)}")
        return cls._registry[name](**kwargs)

    @classmethod
    def list(cls) -> builtins.list[str]:
        return list(cls._registry)

    @classmethod
    def all_instances(cls, **kwargs) -> builtins.list[BaseEmbedder]:
        """Instantiate all registered embedders (useful for fused search)."""
        return [klass(**kwargs) for klass in cls._registry.values()]


# ─────────────────────────────────────────────────────────────
# Fused / concatenated embedder
# ─────────────────────────────────────────────────────────────


class FusedEmbedder(BaseEmbedder):
    """
    Concatenates embeddings from multiple child embedders.

    Each child's output is L2-normalised before concatenation so that
    embedders with different natural scales contribute equally. Can
    optionally apply per-embedder weights.
    """

    name = "fused"

    def __init__(
        self,
        children: list[BaseEmbedder],
        weights: list[float] | None = None,
        normalize_children: bool = True,
    ):
        self.children = children
        if not children:
            raise ValueError("FusedEmbedder needs at least one child")
        if weights is not None and len(weights) != len(children):
            raise ValueError("Expected one weight per embedder")
        self.weights = weights if weights is not None else [1.0] * len(children)
        self.normalize_children = normalize_children
        self.dim = sum(c.dim for c in children)

    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        parts = []
        for child, w in zip(self.children, self.weights, strict=True):
            try:
                v = child.embed(mesh).astype(np.float32)
                if self.normalize_children:
                    n = np.linalg.norm(v)
                    if n > 0:
                        v = v / n
                parts.append(v * w)
            except Exception as e:
                log.warning(f"Embedder {child.name} failed: {e}")
                parts.append(np.zeros(child.dim, dtype=np.float32))
        return np.concatenate(parts)

    def __repr__(self):
        names = [c.name for c in self.children]
        return f"<FusedEmbedder children={names} dim={self.dim}>"
