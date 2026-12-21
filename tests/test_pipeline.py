import sqlite3
import tarfile
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from scipy.spatial import cKDTree

from api import main
from common.mesh_io import load_mesh, load_mesh_from_bytes
from common.normalize import unit_sphere
from dataset.processor import SCHEMA
from embedders import EmbedderRegistry
from embedders.physics import MinkowskiFunctionalEmbedder
from embedders.registration import align_meshes
from indexer import CADIndex
from scripts.collection import build
from scripts.download_abc import parse_url_list
from scripts.pull_from_hf import _load_progress, unpack_shards


@pytest.mark.parametrize("path", sorted(Path("test_samples").glob("*.ply")), ids=lambda p: p.stem)
def test_mesh_connectivity_survives_stl(path):
    m = load_mesh(path)
    assert m is not None
    data = m.export(file_type="stl")
    assert isinstance(data, bytes)
    copy = load_mesh_from_bytes(data, "copy.stl")
    assert len(m.vertices) == len(copy.vertices)
    assert m.euler_number == copy.euler_number
    assert m.is_watertight == copy.is_watertight
    assert np.isclose(m.area, copy.area)


def test_channels():
    mesh = unit_sphere(trimesh.creation.box([1, 2, 3]))
    for name in EmbedderRegistry.list():
        if name == "hunyuan3d":
            continue
        e = EmbedderRegistry.get(name)
        vector = e.embed(mesh)
        assert vector.shape == (e.dim,)
        assert np.isfinite(vector).all() and np.linalg.norm(vector) > 0
        np.testing.assert_allclose(vector, e.embed(mesh), atol=1e-6)
    e = EmbedderRegistry.get("minkowski")
    assert isinstance(e, MinkowskiFunctionalEmbedder)
    assert e._minkowski_from_grid(np.ones((1, 1, 1)))[1] == 1


@pytest.mark.parametrize("backend", ["flat", "ivf", "hnsw"])
def test_exact_fusion(tmp_path, backend):
    db = tmp_path / "db"
    ids = [str(n) for n in range(20)]
    with sqlite3.connect(db) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("insert into models(model_id) values (?)", [(i,) for i in ids])
    idx = CADIndex(tmp_path, db, backend)
    # A shared contender is sixth in both channels, excluded by k*5 with k=1.
    for n, first in enumerate([0, 5]):
        values = np.zeros(20)
        values[first : first + 5] = 1
        values[14] = 0.9
        rows = np.stack([values, np.sqrt(1 - values**2)], axis=1)
        order = np.roll(np.arange(20), n)
        idx.add_vectors(str(n), [ids[i] for i in order], rows[order])
        idx.save(str(n))
    idx = CADIndex(tmp_path, db)
    idx.load_all()
    q = {"0": np.array([1.0, 0.0]), "1": np.array([1.0, 0.0])}
    for k in [1, 5, 20]:
        winner = idx.search_fused(q, k=k)[0]
        assert winner.model_id == "14"
        assert winner.score == pytest.approx(0.9)
    with pytest.raises(ValueError):
        idx.add_vectors("zero", ["0"], np.zeros((1, 2)))
    (tmp_path / "0.manifest.json").unlink()
    assert not CADIndex(tmp_path, db).load("0")


@pytest.mark.parametrize("rot_only", [True, False])
def test_rms_uses_returned_transform(rot_only):
    x = np.random.default_rng(40).normal(size=(512, 3)) * [4, 2, 1]
    y = x + [0.75, 0.0, 0.0]
    y[:50] += 1
    info = align_meshes(
        None, source_points=x, target_points=y, rotation_only=rot_only, deviations=True
    )
    mat = np.array(info["matrix"]).reshape(4, 4)
    aligned = x @ mat[:3, :3].T + mat[:3, 3]
    d = np.asarray(cKDTree(y).query(aligned)[0])
    assert np.sqrt(np.mean(d**2)) == pytest.approx(info["rms_final"], abs=1e-6)
    assert info["hausdorff"] >= d.max() - 1e-6
    assert len(info["distances"]) == 512


def test_downloads(tmp_path):
    urls = parse_url_list(Path("all_v00.txt"))
    assert len(urls) == 800 and ("obj", 0) in urls
    source = Path("test_samples/00003683.ply")
    shards = tmp_path / "shards"
    shards.mkdir()
    with tarfile.open(shards / "cad-0.tar", "w") as archive:
        archive.add(source, arcname=source.name)
    (shards / "cad-1.tar").write_bytes(b"failed")
    with pytest.raises(RuntimeError):
        unpack_shards(shards, tmp_path / "processed", tmp_path, False)
    assert _load_progress(tmp_path) == {"cad-0.tar"}
    assert (shards / "cad-1.tar").exists()


def test_api(tmp_path, monkeypatch):
    m = trimesh.creation.box([10, 20, 30])
    build(tmp_path, [("box", "Box", m, "mm"), ("ball", "Ball", trimesh.creation.icosphere(), "mm")])
    for key, path in {
        "DB_PATH": "catalogue.db",
        "INDEX_DIR": "index",
        "PROCESSED_DIR": "processed",
        "FEEDBACK_DIR": "feedback",
        "POINTCLOUDS_DIR": "processed/pointclouds",
    }.items():
        monkeypatch.setattr(main, key, tmp_path / path)
    stl = ("box.stl", m.export(file_type="stl"))
    with TestClient(main.app) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/model").json()["count"] == 2
        assert c.get("/model/box/mesh").status_code == 200

        def search(**kwargs):
            return c.post("/search/upload", data=kwargs, files={"file": stl})

        assert search(k=0).status_code == 422
        assert search(k=101).status_code == 422
        for mode in ["shape", "features", "dimensions", "partial", "exact", "mirror"]:
            result = search(k=1, mode=mode, refine=True)
            assert result.status_code == 200
            assert result.json()["results"][0]["model_id"] == "box"
        hit = search(k=1, mode="shape", refine=True).json()["results"][0]
        geo = hit["geometry"]
        assert hit["score"] == pytest.approx(
            (1 - geo["weight"]) * hit["retrieval_score"] + geo["weight"] * geo["similarity"],
            abs=1e-6,
        )
        assert search(k=1, mode="dimensions").json()["results"][0]["dimensions_mm"] == [30, 20, 10]
        assert search(embedder="hunyuan3d").status_code == 404
        assert (
            c.post(
                "/align", data={"target_model_id": "missing"}, files={"source_file": stl}
            ).status_code
            == 404
        )
        assert (
            c.post(
                "/align", data={"target_model_id": "box", "n_points": 0}, files={"source_file": stl}
            ).status_code
            == 422
        )
        info = c.post(
            "/align",
            data={"target_model_id": "box", "deviations": True},
            files={"source_file": stl},
        ).json()
        assert info["target_cached"] and info["rms_final"] < 1e-5
        assert c.post("/features/voxelize", files={"file": stl}).json()["n_voxels"] > 0
        assert (
            c.post(
                "/feedback",
                data={"metadata": '{"rating":1,"query":"box.stl"}'},
                files={"query_file": stl},
            ).status_code
            == 200
        )
        assert c.get("/feedback").json()["count"] == 1
        entry = c.get("/feedback").json()["entries"][0]
        assert entry["rating"] == 1
        assert entry["query"]["n_faces"] == len(m.faces)


@pytest.mark.parametrize("fmt", ["step", "iges"])
def test_cad_formats(tmp_path, fmt):
    pytest.importorskip("OCP")
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.IGESControl import IGESControl_Writer
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    shape = BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape()
    if fmt == "step":
        w = STEPControl_Writer()
        w.Transfer(shape, STEPControl_AsIs)
    else:
        w = IGESControl_Writer()
        w.AddShape(shape)
    p = tmp_path / f"test.{fmt}"
    w.Write(str(p))
    mesh = load_mesh_from_bytes(p.read_bytes(), p.name)
    assert mesh.metadata["brep"]["area_mm2"] == pytest.approx(150 * np.pi, rel=0.001)
    assert mesh.extents == pytest.approx([10.0, 10.0, 10.0], abs=0.1)


def test_duplicates_and_training(tmp_path, monkeypatch):
    from api.search import DEFAULT_WEIGHTS
    from scripts.duplicates import find_pairs
    from scripts.fit_weights import fit

    box = trimesh.creation.box()
    build(tmp_path, [(mid, mid, box, "mm") for mid in ["a", "b"]])
    assert next(find_pairs(tmp_path))[:2] == ("a", "b")
    for key, path in {
        "DB_PATH": "catalogue.db",
        "INDEX_DIR": "index",
        "PROCESSED_DIR": "processed",
        "POINTCLOUDS_DIR": "processed/pointclouds",
    }.items():
        monkeypatch.setattr(main, key, tmp_path / path)
    with TestClient(main.app) as client:
        report = client.get("/search/duplicates").json()
        assert report["total"] == report["scanned"] == 2
        (pair,) = report["pairs"]
        assert pair["source"]["model_id"] == "a" and pair["target"]["model_id"] == "b"
        assert pair["chamfer"] < 1e-5
        assert client.get("/search/duplicates?limit=25").status_code == 422
        assert client.get("/search/duplicates?offset=2").json()["pairs"] == []
    examples = [
        {
            "rating": r,
            "comparison": {"mode": "shape", "components": dict.fromkeys(DEFAULT_WEIGHTS, float(r))},
        }
        for r in [1, 0] * 3
    ]
    assert all(w > 0 for w in fit(examples).values())
    with pytest.raises(ValueError):
        fit([])


def test_format_regression():
    from tempfile import TemporaryDirectory

    from evaluation.benchmark import run

    with TemporaryDirectory() as tmp:
        report = run(Path(tmp), quick=True)
    assert report["winner_changes"] == 0
    for mode in ["ply", "stl", "ply+ICP", "stl+ICP"]:
        assert report["metrics"][mode]["R@1"] == 1


def test_real_7z_reader(tmp_path):
    import py7zr

    from dataset.processor import iter_archive_members

    path = tmp_path / "chunk.7z"
    with py7zr.SevenZipFile(path, "w") as f:
        f.writestr(b"v 1 2 3", "00000000.obj")
    assert list(iter_archive_members(path)) == [("00000000.obj", b"v 1 2 3")]


def test_resume_range_ignored(monkeypatch, tmp_path):
    from scripts import download_abc

    class Response:
        status_code = 200
        headers: ClassVar = {"Content-Length": "4"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_content(self, chunk_size):
            yield b"full"

    monkeypatch.setattr(download_abc.requests, "get", lambda *_args, **_kwargs: Response())
    dest = tmp_path / "partial"
    dest.write_bytes(b"fu")
    download_abc.download_with_resume("mock", dest)
    assert dest.read_bytes() == b"full"


def test_missing_neural_weights(monkeypatch):
    from embedders.hunyuan3d import Hunyuan3DEmbedder

    monkeypatch.setattr(Hunyuan3DEmbedder, "_load", lambda self: None)
    with pytest.raises(RuntimeError):
        Hunyuan3DEmbedder()
