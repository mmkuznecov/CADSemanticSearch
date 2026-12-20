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
    checked = set()
    for mid, path in list_indexable_models(db):
        query = {
            name: index.reconstruct(idx._rows[name][mid])
            for name, index in idx._indices.items()
            if mid in idx._rows[name] and name in DEFAULT_WEIGHTS
        }
        for hit in idx.search_fused(query, DEFAULT_WEIGHTS, neighbours + 1):
            pair = tuple(sorted((mid, hit.model_id)))
            if mid == hit.model_id or pair in checked:
                continue
            checked.add(pair)
            p = radial_frame(target_cloud(mid, processed / path, processed / "pointclouds"))
            q = radial_frame(
                target_cloud(hit.model_id, processed / hit.mesh_path, processed / "pointclouds")
            )
            result = align_meshes(None, source_points=p, target_points=q, max_iter=20)
            if result["chamfer"] <= threshold:
                yield (*pair, hit.score, result["chamfer"], result["hausdorff"])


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
