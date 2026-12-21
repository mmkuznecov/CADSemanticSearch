"""Leave each query out of the ranking and measure retrieval of other flanges."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from api.search import DEFAULT_WEIGHTS, search
from common.db import get_mesh_path
from common.mesh_io import load_mesh, surface_genus
from common.normalize import unit_sphere
from embedders import EmbedderRegistry
from indexer import CADIndex
from scripts.collection import DEFAULTS, build, examples

# Ground truth by construction in scripts.collection.examples(). The 15 ABC
# samples are distractors. No assertion of engineering interchangeability.
FLANGES = {"FL-101", "FL-102", "FL-103", "FL-104", "FL-105", "FL-106"}
EIGHT_HOLES = {"FL-101", "FL-102", "FL-103", "FL-105"}


def quality(order, relevant):
    ranks = [i for i, mid in enumerate(order, 1) if mid in relevant]
    return {
        "hit@1": int(1 in ranks),
        "recall@5": sum(r <= 5 for r in ranks) / len(relevant),
        "AP": sum(i / rank for i, rank in enumerate(ranks, 1)) / len(relevant),
    }


def evaluate(root):
    rows = list(examples())
    build(root, rows)
    index = CADIndex(root / "index", root / "catalogue.db")
    index.load_all()
    methods = {n: EmbedderRegistry.get(n) for n in DEFAULTS}
    orders = {"descriptors": {}, "refined": {}, "same_genus": {}}
    for mid in sorted(FLANGES):
        # The browser queries the stored PLY, which can differ from procedural float64 vertices.
        mesh = load_mesh(root / "processed" / get_mesh_path(index.db_path, mid))
        if mesh is None or surface_genus(mesh) is None:
            raise ValueError(f"Invalid flange in demo: {mid}")
        normalized = unit_sphere(mesh)
        q = {name: emb.embed(normalized) for name, emb in methods.items()}
        for name, rankings in orders.items():
            hits, _ = search(
                index,
                q,
                mesh,
                len(rows),
                "shape",
                name != "descriptors",
                root / "processed",
                root / "processed/pointclouds",
                DEFAULT_WEIGHTS,
                exclude_id=mid,
                genus=surface_genus(mesh) if name == "same_genus" else None,
            )
            rankings[mid] = [hit.model_id for hit in hits]
            if mid in rankings[mid]:
                raise AssertionError(f"Source leaked into ranking: {mid}")

    report = {"catalogue_size": len(rows), "tasks": {}, "rankings": orders}
    for task, group in [("other_flanges", FLANGES), ("eight_holes", EIGHT_HOLES)]:
        result = {"query_ids": sorted(group)}
        for name, rankings in orders.items():
            scores = [quality(rankings[mid], group - {mid}) for mid in sorted(group)]
            result[name] = {
                ("mAP" if metric == "AP" else metric): round(
                    float(np.mean([score[metric] for score in scores])), 4
                )
                for metric in scores[0]
            }
        report["tasks"][task] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("analogues.json"))
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        result = evaluate(Path(tmp))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["tasks"])
