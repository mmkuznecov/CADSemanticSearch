"""Find near duplicate mesh pairs within a local collection. Never deletes files."""

import argparse
import csv
from pathlib import Path

from api.search import DEFAULT_WEIGHTS, radial_frame, target_cloud
from common.db import list_indexable_models
from embedders.registration import align_meshes
from indexer import CADIndex


def find_pairs(root, threshold=0.055, neighbours=10):
    db = root / "catalogue.db"
    idx = CADIndex(root / "index", db)
    idx.load_all()
    if not idx.stats():
        raise ValueError("No compatible indices")
    processed = root / "processed"
    for mid, hit, chamfer, hausdorff in candidate_pairs(
        idx, list_indexable_models(db), processed, processed / "pointclouds", threshold, neighbours
    ):
        yield (*sorted((mid, hit.model_id)), hit.score, chamfer, hausdorff)


def candidate_pairs(idx, rows, processed, cache, threshold=0.055, neighbours=10):
    """Check each unordered pair at most once within the requested source set."""
    checked = set()
    for mid, path in rows:
        query = {
            name: index.reconstruct(idx._rows[name][mid])
            for name, index in idx._indices.items()
            if mid in idx._rows[name] and name in DEFAULT_WEIGHTS
        }
        hits = idx.search_fused(query, DEFAULT_WEIGHTS, neighbours + 1)
        for hit in [h for h in hits if h.model_id != mid][:neighbours]:
            pair = tuple(sorted((mid, hit.model_id)))
            if pair in checked:
                continue
            checked.add(pair)
            p = radial_frame(target_cloud(mid, processed / path, cache))
            q = radial_frame(target_cloud(hit.model_id, processed / hit.mesh_path, cache))
            result = align_meshes(None, source_points=p, target_points=q, max_iter=20)
            if result["chamfer"] <= threshold:
                yield mid, hit, result["chamfer"], result["hausdorff"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/demo"))
    parser.add_argument("--threshold", type=float, default=0.055)
    parser.add_argument("--out", type=Path, default=Path("pairs.csv"))
    args = parser.parse_args()
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["first", "second", "descriptor_similarity", "chamfer", "hausdorff"])
        writer.writerows(find_pairs(args.root, args.threshold))
