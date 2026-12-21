"""Regression tests for package imports and geometry boundaries."""

import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import trimesh
from beartype.roar import BeartypeCallHintParamViolation

from common.db import discover_meshes
from common.normalize import for_display, unit_bbox
from common.surface import sample_fps
from embedders import EmbedderRegistry, FusedEmbedder


@pytest.mark.parametrize("module", ["scripts.duplicates", "scripts.fit_weights"])
def test_cli_can_import_before_http_app(module):
    # The suite has already imported api.main during collection, so use a fresh interpreter.
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"import {module}; from api import app; from api.main import app as http_app; assert app is http_app",
        ],
        check=True,
    )


def test_mesh_contracts_and_frames():
    mesh = trimesh.creation.box([2, 3, 4]).apply_translation([20, -4, 10])
    vertices = mesh.vertices.copy()
    displayed = for_display(mesh, target_max_dim=2)
    np.testing.assert_allclose(displayed.vertices, unit_bbox(mesh, margin=1).vertices)
    np.testing.assert_allclose(displayed.bounds, [[-0.5, -0.75, -1], [0.5, 0.75, 1]])
    np.testing.assert_array_equal(mesh.vertices, vertices)
    invalid: Any = "mesh.stl"
    with pytest.raises(BeartypeCallHintParamViolation):
        for_display(invalid)
    with pytest.raises(BeartypeCallHintParamViolation):
        sample_fps(mesh, n_points=invalid)


def test_fusion_rejects_incomplete_weights():
    child = EmbedderRegistry.get("global_geom")
    with pytest.raises(ValueError, match="one weight"):
        FusedEmbedder([child, child], weights=[1.0])
    assert FusedEmbedder([child]).embed(trimesh.creation.box()).shape == (child.dim,)


def test_discovery_skips_missing_files_before_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "common.db.list_indexable_models",
        lambda _: [("missing", "missing.ply"), ("directory", "."), ("a", "a.ply"), ("b", "b.ply")],
    )
    for filename in ("a.ply", "b.ply"):
        (tmp_path / filename).touch()
    assert discover_meshes(tmp_path / "db", tmp_path, 1) == [("a", tmp_path / "a.ply")]
