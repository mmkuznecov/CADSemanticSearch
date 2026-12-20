"""Build an independent, local CADFind catalogue from a folder or bundled demo."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import trimesh

from common.mesh_io import load_mesh_from_bytes
from common.normalize import for_display
from common.surface import sample_fps
from dataset.processor import SCHEMA
from embedders import EmbedderRegistry
from indexer import CADIndex
from scripts.build_index import build_one_embedder

FORMATS = {".ply", ".stl", ".obj", ".step", ".stp", ".iges", ".igs"}
DEFAULTS = ["global_geom", "shape_dist", "minkowski", "sph_harmonics", "yarotsky"]


def flange(holes=8, hub=28, bore=18, flange_radius=60, counter=True):
    """Turn a stepped, chamfered profile, then subtract a circular bolt pattern."""
    r = flange_radius
    profile = [
        (bore, 1),
        (bore + 1, 0),
        (r - 1, 0),
        (r, 1),
        (r, 12),
        (r - 1, 13),
        (r - 4, 13),
        (r - 4, 12.35),
        (r - 5, 12.35),
        (r - 5, 13),
        (36, 13),
        (36, 15),
        (35, 16),
        (32, 16),
        (30, 18),
        (30, hub - 1),
        (29, hub),
        (bore + 4, hub),
        (bore + 4, hub - 2),
        (bore + 1, hub - 2),
        (bore, hub - 3),
        (bore, 1),
    ]
    body = trimesh.creation.revolve(profile, sections=144)
    cuts = []
    for a in np.arange(holes) * 2 * np.pi / holes:
        outer = 7 if counter else 4.6
        p = [
            (0, -2),
            (4.6, -2),
            (4.6, 9),
            (outer, 9),
            (outer, 12.4),
            (outer + 0.6, 13),
            (outer + 0.6, 17),
            (0, 17),
        ]
        cut = trimesh.creation.revolve(p, sections=48)
        cuts.append(cut.apply_translation([46 * np.cos(a), 46 * np.sin(a), 0]))
    return trimesh.boolean.difference([body, *cuts], engine="manifold")


def examples():
    variants = [
        ("Фланец с буртом", {}),
        ("Фланец с высокой шейкой", dict(hub=38)),
        ("Фланец проходной", dict(counter=False)),
        ("Фланец на 6 отверстий", dict(holes=6)),
        ("Фланец усиленный", dict(bore=12, flange_radius=66)),
        ("Фланец на 4 отверстия", dict(holes=4, hub=24)),
    ]
    for i, (title, opts) in enumerate(variants):
        yield f"FL-{101 + i}", title, flange(**opts), "mm"
    for path in sorted(Path("test_samples").glob("*.ply")):
        yield (
            path.stem,
            "ABC · " + path.stem,
            load_mesh_from_bytes(path.read_bytes(), path.name),
            None,
        )


def folder(root, unit):
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in FORMATS and path.is_file():
            mid = hashlib.sha256(str(path.relative_to(root)).encode()).hexdigest()[:16]
            mesh = load_mesh_from_bytes(path.read_bytes(), path.name)
            yield mid, path.stem, mesh, "mm" if "brep" in mesh.metadata else unit


def build(dst, items, backend="flat"):
    db = dst / "catalogue.db"
    if db.exists():
        raise FileExistsError(f"{db} already exists. Choose a fresh --dst.")
    dst.mkdir(parents=True, exist_ok=True)
    pairs = []
    with sqlite3.connect(db) as con:
        con.executescript(SCHEMA)
        con.execute(
            "CREATE TABLE dimensions (model_id TEXT PRIMARY KEY, extents TEXT, unit TEXT, brep TEXT)"
        )
        for mid, name, m, unit in items:
            path = Path("meshes") / mid[:2] / (mid + ".ply")
            out = dst / "processed" / path
            out.parent.mkdir(exist_ok=True, parents=True)
            out.write_bytes(m.export(file_type="ply"))
            cloud = dst / "processed" / "pointclouds" / mid[:2] / (mid + ".npy")
            cloud.parent.mkdir(exist_ok=True, parents=True)
            np.save(cloud, sample_fps(for_display(m)))
            con.execute(
                "INSERT INTO models VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    mid,
                    name,
                    len(m.vertices),
                    len(m.faces),
                    float(m.area),
                    abs(float(m.volume)) if m.is_watertight else 0,
                    float(np.linalg.norm(m.extents)),
                    int(m.is_watertight),
                    "",
                    str(path),
                    "",
                ),
            )
            con.execute(
                "INSERT INTO dimensions VALUES (?,?,?,?)",
                (
                    mid,
                    json.dumps(sorted(m.extents.tolist(), reverse=True)),
                    unit,
                    json.dumps(m.metadata.get("brep")),
                ),
            )
            pairs.append((mid, out))
    con.close()
    if not pairs:
        raise ValueError("No supported models")
    idx = CADIndex(dst / "index", db, backend)
    for name in DEFAULTS:
        emb = EmbedderRegistry.get(name)
        ok, fail = build_one_embedder(emb, pairs, idx, 512, 1, 32)
        if fail:
            raise ValueError(f"{name}: {fail} failed")
        idx.save(name)
    print(idx.stats())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--folder", type=Path)
    parser.add_argument("--dst", type=Path, default=Path("data/demo"))
    parser.add_argument("--unit", choices=["mm"], help="Declare mesh coordinates in millimetres")
    parser.add_argument("--backend", choices=["flat", "hnsw", "ivf"], default="flat")
    args = parser.parse_args()
    build(args.dst, examples() if args.demo else folder(args.folder, args.unit), args.backend)
    if args.demo:
        (args.dst / "demo.flag").touch()
