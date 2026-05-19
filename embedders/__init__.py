"""Embedder package.

Importing this module auto-registers every embedder defined in the
submodules below. Public surface:

    EmbedderRegistry  — registry of all embedders
    BaseEmbedder      — ABC for new embedders
    FusedEmbedder     — concat-with-L2-normalisation combiner

All physics/geometry/neural embedders register on import, so callers
just need:

    import embedders                              # all auto-register
    emb = embedders.EmbedderRegistry.get("yarotsky")

Note: `registration` is NOT imported here — it pulls in scipy.cKDTree
and fpsample, and isn't needed for plain embedding/indexing flows.
Import it explicitly if you need `align_meshes` / `load_points_by_id`.
"""

from .base import BaseEmbedder, EmbedderRegistry, FusedEmbedder

# Side-effect imports — each module registers its embedders on import.
from . import physics  # noqa: F401  (Minkowski, ShapeDist, SH, Global, Yarotsky)
from . import hunyuan3d  # noqa: F401  (gracefully degrades without hy3dgen)

__all__ = ["BaseEmbedder", "EmbedderRegistry", "FusedEmbedder"]
