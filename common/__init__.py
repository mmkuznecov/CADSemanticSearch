"""Shared utilities used across api/, dataset/, embedders/, indexer/, scripts/.

Import what you need:

    from common.mesh_io   import load_mesh, load_mesh_from_bytes
    from common.normalize import unit_sphere, unit_bbox, for_display
    from common.surface   import sample_points, sample_points_with_normals, sample_fps
    from common.db        import catalogue, get_model, get_mesh_path, list_indexable_models
    from common.parallel  import chunked, run_chunks, ensure_path
"""

from . import db, mesh_io, normalize, parallel, surface  # noqa: F401

__all__ = ["db", "mesh_io", "normalize", "parallel", "surface"]
