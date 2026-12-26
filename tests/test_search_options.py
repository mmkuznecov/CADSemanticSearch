"""The optional search controls must not change other searches or the index."""

import json
import os

import pytest
import trimesh
from fastapi.testclient import TestClient

from api import main
from api.search import DEFAULT_WEIGHTS
from common.mesh_io import surface_genus
from evaluation.analogues import quality
from scripts.collection import build, flange


@pytest.fixture(scope="module")
def catalogue(tmp_path_factory):
    root = tmp_path_factory.mktemp("filters")
    box = trimesh.creation.box()
    build(
        root,
        [
            ("box", "Box", box, "mm"),
            ("round", "Round", trimesh.creation.icosphere(), "mm"),
            ("ring", "Ring", trimesh.creation.torus(major_radius=1, minor_radius=0.25), "mm"),
        ],
    )
    return root


@pytest.fixture
def client(catalogue, monkeypatch, tmp_path):
    for key, subpath in {
        "DB_PATH": "catalogue.db",
        "INDEX_DIR": "index",
        "PROCESSED_DIR": "processed",
        "POINTCLOUDS_DIR": "processed/pointclouds",
    }.items():
        monkeypatch.setattr(main, key, catalogue / subpath)
    monkeypatch.setattr(main, "FEEDBACK_DIR", tmp_path)
    with TestClient(main.app) as c:
        yield c


def search(client, mesh=None, **options):
    if mesh is None:
        mesh = trimesh.creation.box()
    return client.post(
        "/search/upload", data=options, files={"file": ("part.stl", mesh.export(file_type="stl"))}
    )


def test_surface_genus():
    assert surface_genus(flange(holes=8)) == 9
    assert surface_genus(flange(holes=6)) == 7
    box = trimesh.creation.box()
    assert surface_genus(box) == 0
    other = box.copy().apply_translation([2, 0, 0])
    assert surface_genus(box + other) is None
    box.update_faces(range(len(box.faces) - 1))
    assert surface_genus(box) is None


@pytest.mark.parametrize("mode", ["shape", "features", "mirror", "dimensions"])
def test_exclude_before_limit(client, mode):
    result = search(client, k=1, mode=mode, source_id="box", exclude_source=True)
    assert result.status_code == 200
    assert result.json()["results"][0]["model_id"] != "box"


def test_genus_zero_and_empty_results(client):
    response = search(client, source_id="box", exclude_source=True, same_genus=True, refine=True)
    assert response.json()["query"]["genus"] == 0
    assert [h["model_id"] for h in response.json()["results"]] == ["round"]
    ring = trimesh.creation.torus(major_radius=1, minor_radius=0.25)
    response = search(client, ring, source_id="ring", exclude_source=True, same_genus=True)
    assert response.json()["query"]["genus"] == 1
    assert response.json()["results"] == []


def test_bad_filter_combinations(client):
    assert search(client, exclude_source=True).status_code == 422
    for mode in ("partial", "dimensions"):
        assert search(client, mode=mode, same_genus=True).status_code == 422
    open_mesh = trimesh.creation.box()
    open_mesh.update_faces(range(11))
    assert search(client, open_mesh, same_genus=True).status_code == 422


def test_weights_are_local_to_request(client):
    actual = search(client, weights='{"yarotsky":10}').json()
    weights = {**DEFAULT_WEIGHTS, "yarotsky": 10}
    assert actual["weights_used"] == weights
    for hit in actual["results"]:
        score = sum(weights[n] * v for n, v in hit["components"].items()) / sum(weights.values())
        assert hit["score"] == pytest.approx(score, abs=1e-6)
    assert search(client).json()["weights_used"] == DEFAULT_WEIGHTS
    assert search(client, mode="features").json()["weights_used"]["yarotsky"] == 4
    assert search(client, mode="dimensions").json()["weights_used"] == {}
    for raw in [
        "{}",
        "[]",
        '{"x":1}',
        '{"yarotsky":NaN}',
        '{"shape_dist":0}',
        '{"yarotsky":true}',
        '{"yarotsky":21}',
    ]:
        assert search(client, weights=raw).status_code == 422
    assert search(client, mode="features", weights='{"yarotsky":1}').status_code == 422


def test_feedback_limit_counts_only_readable_entries(client, tmp_path):
    for timestamp, value in enumerate(
        ['{"feedback_id":"old"}', '{"feedback_id":"recent","comment":"Подходит"}', "[]", "{"],
        start=1,
    ):
        path = tmp_path / f"{timestamp}.json"
        path.write_text(value, encoding="utf-8")
        os.utime(path, (timestamp, timestamp))

    result = client.get("/feedback", params={"limit": 1}).json()
    assert result["count"] == 1
    assert result["entries"][0]["feedback_id"] == "recent"
    assert result["entries"][0]["comment"] == "Подходит"


def test_training_preview_does_not_apply_weights(client, tmp_path, catalogue):
    assert client.get("/feedback/weights").json()["suggested"] is None
    (tmp_path / "broken.json").write_text("{")
    for i, rating in enumerate([0, 1, 0, 2, 0, 1, 0]):
        entry = {
            "rating": rating,
            "comparison": {
                "mode": "shape" if i < 6 else "partial",
                "components": dict.fromkeys(DEFAULT_WEIGHTS, 0.8 if rating else 0.3),
            },
        }
        (tmp_path / f"{i}.json").write_text(json.dumps(entry))
    preview = client.get("/feedback/weights").json()
    assert preview["positive"] == preview["negative"] == 3
    assert preview["suggested"] != DEFAULT_WEIGHTS
    assert (
        search(client, weights=json.dumps(preview["suggested"])).json()["weights_used"]
        == preview["suggested"]
    )
    assert search(client).json()["weights_used"] == DEFAULT_WEIGHTS
    assert not (catalogue / "index/weights.json").exists()


def test_missing_relevant_parts_reduce_average_precision():
    report = quality(["x", "a", "b"], {"a", "b", "absent"})
    assert report["hit@1"] == 0
    assert report["recall@5"] == pytest.approx(2 / 3)
    assert report["AP"] == pytest.approx((1 / 2 + 2 / 3) / 3)
