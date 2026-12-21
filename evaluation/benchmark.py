"""Deterministic identity retrieval and descriptor ablation on test_samples."""

import argparse
import json
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import trimesh

from api.search import DEFAULT_WEIGHTS, rerank, target_cloud
from common.mesh_io import load_mesh, load_mesh_from_bytes
from common.normalize import unit_sphere
from embedders import EmbedderRegistry
from indexer import CADIndex
from scripts.collection import DEFAULTS, build


def cases(mesh):
    yield "ply", mesh
    yield "stl", load_mesh_from_bytes(mesh.export(file_type="stl"), "q.stl")
    pose = trimesh.transformations.rotation_matrix(0.76, [1, 2, 3])
    yield "rotation", mesh.copy().apply_transform(pose)
    yield "scale", mesh.copy().apply_scale(3.1).apply_translation([3, 4, 5])
    noisy = mesh.copy()
    noisy.vertices += np.random.default_rng(42).normal(0, 0.001, mesh.vertices.shape)
    yield "noise", noisy
    partial = mesh.copy()
    partial.update_faces(np.arange(len(mesh.faces)) < int(len(mesh.faces) * 0.9))
    partial.remove_unreferenced_vertices()
    yield "partial", partial
    yield "subdivide", mesh.subdivide()


def metrics(ranks, latencies):
    ranks = np.array(ranks)
    return {
        "n": len(ranks),
        **{f"R@{k}": round(float(np.mean(ranks <= k)), 4) for k in [1, 5, 10]},
        "MRR": round(float(np.mean(1 / ranks)), 4),
        "mAP": round(float(np.mean(1 / ranks)), 4),  # one relevant item per query
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def run(root, quick=False):
    files = sorted(Path("test_samples").glob("*.ply"))
    if not files:
        raise ValueError("Run from the project root")
    start = perf_counter()
    build(root, ((p.stem, p.stem, load_mesh(p), None) for p in files))
    build_time = perf_counter() - start
    idx = CADIndex(root / "index", root / "catalogue.db")
    idx.load_all()
    methods = {n: EmbedderRegistry.get(n) for n in DEFAULTS}
    results = {}
    changes = 0
    for path in files:
        for case, m in cases(load_mesh(path)):
            start = perf_counter()
            sphere = unit_sphere(m)
            q = {name: e.embed(sphere) for name, e in methods.items()}
            hits = idx.search_fused(q, DEFAULT_WEIGHTS, k=20)
            t1 = perf_counter()
            verified = rerank(hits, m, root / "processed", root / "processed/pointclouds", "shape")
            t2 = perf_counter()

            def record(name, ranking, ms, target_id=path.stem):
                ranks, times = results.setdefault(name, ([], []))
                ranks.append(
                    next(
                        (i for i, h in enumerate(ranking, 1) if h.model_id == target_id),
                        float("inf"),
                    )
                )
                times.append(ms)

            record(case, hits, 1000 * (t1 - start))
            record(case + "+ICP", verified, 1000 * (t2 - start))
            changes += int(idx.search_fused(q, DEFAULT_WEIGHTS, 1)[0].model_id != hits[0].model_id)
            if not quick:
                for name in q:
                    t = perf_counter()
                    ranking = idx.search_fused(
                        {n: v for n, v in q.items() if n != name}, DEFAULT_WEIGHTS, 20
                    )
                    record("without_" + name, ranking, 1000 * (perf_counter() - t))
            if quick and case == "stl":
                break
    target_cloud.cache_clear()
    return {
        "build_s": round(build_time, 2),
        "peak_memory_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            1,
        ),
        "winner_changes": changes,
        "metrics": {name: metrics(*args) for name, args in results.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("benchmark.json"))
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        report = run(Path(tmp), args.quick)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
