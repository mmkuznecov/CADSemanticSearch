"""
scripts/pull_from_hf.py
─────────────────────────────────────────────────────────────
Pull a CADFind WebDataset-packed dataset from a Hugging Face Hub
dataset repo and unpack the tar shards back into the sharded layout
the local API expects.

Final layout under --dst
────────────────────────
    catalogue.db
    index/*.faiss + *_ids.json
    processed/meshes/{shard}/{id}.{ply,obj,stl}
    processed/pointclouds/{shard}/{id}.npy

This is a drop-in for the API — point DB_PATH and PROCESSED_DIR at
--dst and everything works without code changes.

Usage
─────
    pip install huggingface_hub tqdm
    huggingface-cli login                       # if the repo is private

    python -m scripts.pull_from_hf \\
        --repo mmkuznecov/cad-search-50k \\
        --dst  data

    # Re-unpack without re-downloading (e.g. you tweaked logic):
    python -m scripts.pull_from_hf --repo mmkuznecov/cad-search-50k \\
        --dst data --skip-download

    # Keep the shards on disk (debugging / repeated unpack):
    python -m scripts.pull_from_hf --repo mmkuznecov/cad-search-50k \\
        --dst data --keep-shards
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import tarfile
from pathlib import Path

from tqdm import tqdm

log = logging.getLogger(__name__)


# Extensions we know how to route. Everything else in a tar gets logged
# and skipped rather than silently dropped.
_MESH_EXTS = {"ply", "obj", "stl"}
_PC_EXTS = {"npy"}


# ─────────────────────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────────────────────


def download(repo: str, dst: Path, token: str | None) -> None:
    """Snapshot the full repo into dst/.

    Uses local_dir so files land directly at dst/ rather than going
    through HF's central cache (we want a self-contained, portable
    directory). snapshot_download is resumable — re-running with the
    same dst picks up partially-downloaded files via HF's metadata
    cache inside dst/.cache/.
    """
    from huggingface_hub import snapshot_download

    log.info(f"Downloading {repo} -> {dst}")
    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        local_dir=str(dst),
        token=token,
    )


# ─────────────────────────────────────────────────────────────
# Unpack
# ─────────────────────────────────────────────────────────────


def _route(model_id: str, ext: str, processed: Path) -> Path | None:
    """Decide where a tar member should end up on disk.

    Sharding mirrors dataset/processor.py and scripts/sample_dataset.py:
    two-char prefix of the model_id.
    """
    shard = model_id[:2]
    if ext in _MESH_EXTS:
        return processed / "meshes" / shard / f"{model_id}.{ext}"
    if ext in _PC_EXTS:
        return processed / "pointclouds" / shard / f"{model_id}.{ext}"
    return None


def unpack_shards(shards_dir: Path, processed: Path) -> tuple[int, int]:
    """Extract every tar in shards_dir into processed/.

    Returns (files_extracted, distinct_model_ids).
    """
    tars = sorted(shards_dir.glob("cad-*.tar"))
    if not tars:
        log.error(f"No shards found in {shards_dir}")
        return 0, 0

    total_size = sum(p.stat().st_size for p in tars)
    log.info(f"Unpacking {len(tars)} shard(s), {total_size / 1e9:.2f} GB on disk")

    n_files = 0
    n_skipped = 0
    seen: set[str] = set()

    for tar_path in tqdm(tars, unit="shard", desc="shards"):
        with tarfile.open(tar_path, "r") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                base = os.path.basename(member.name)
                # WebDataset entries are flat: "00012345.ply" / "00012345.npy"
                if "." not in base:
                    n_skipped += 1
                    continue
                model_id, _, ext = base.partition(".")
                ext = ext.lower()
                dst = _route(model_id, ext, processed)
                if dst is None:
                    log.debug(f"  unknown extension, skipped: {base}")
                    n_skipped += 1
                    continue

                dst.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(member)
                if src is None:
                    n_skipped += 1
                    continue
                with open(dst, "wb") as out:
                    shutil.copyfileobj(src, out, length=1 << 20)

                seen.add(model_id)
                n_files += 1

    if n_skipped:
        log.warning(f"Skipped {n_skipped} tar member(s) with unknown shape")
    return n_files, len(seen)


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    p = argparse.ArgumentParser(
        description="Pull a HF dataset and unpack WebDataset shards into the "
        "sharded layout the local API expects."
    )
    p.add_argument(
        "--repo", required=True, help="HF repo id, e.g. 'mmkuznecov/cad-search-50k'"
    )
    p.add_argument(
        "--dst", required=True, type=Path, help="Local destination dir (e.g. 'data')"
    )
    p.add_argument(
        "--token",
        default=None,
        help="HF token; falls back to HF_TOKEN env or `huggingface-cli login`",
    )
    p.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip the download step; just unpack what's already in --dst",
    )
    p.add_argument(
        "--keep-shards",
        action="store_true",
        help="Don't delete the shards/ directory after unpacking",
    )
    args = p.parse_args()

    dst = args.dst.resolve()
    token = args.token or os.getenv("HF_TOKEN")

    # ── Download.
    if not args.skip_download:
        dst.mkdir(parents=True, exist_ok=True)
        try:
            download(args.repo, dst, token)
        except Exception as e:
            log.error(f"Download failed: {e}")
            return 1
    else:
        log.info(f"--skip-download: looking for shards in {dst}")
        if not dst.exists():
            log.error(f"{dst} does not exist")
            return 2

    # ── Sanity check what landed.
    shards_dir = dst / "shards"
    processed_dir = dst / "processed"
    if not shards_dir.is_dir():
        log.error(
            f"No shards/ directory at {shards_dir}\n"
            f"  Did the upload actually use WebDataset packing?"
        )
        return 1

    # ── Unpack.
    n_files, n_models = unpack_shards(shards_dir, processed_dir)
    if n_files == 0:
        log.error("No files extracted — something is off with the shards.")
        return 1
    log.info(f"Extracted {n_files} file(s) for {n_models} distinct model(s)")

    # ── Cleanup the redundant shards.
    if not args.keep_shards:
        size = sum(p.stat().st_size for p in shards_dir.rglob("*") if p.is_file())
        log.info(f"Removing shards/ ({size / 1e9:.2f} GB)")
        shutil.rmtree(shards_dir)

    # ── Summary.
    log.info("")
    log.info(f"Done. Layout at {dst}:")
    for entry in sorted(dst.iterdir()):
        if entry.name.startswith("."):
            continue
        kind = "dir " if entry.is_dir() else "file"
        log.info(f"  {kind}  {entry.name}")

    log.info("")
    log.info("Point the API at this directory:")
    log.info(f"  export DB_PATH={dst}/catalogue.db")
    log.info(f"  export PROCESSED_DIR={dst}/processed")
    log.info(f"  export INDEX_DIR={dst}/index")
    log.info(f"  export POINTCLOUDS_DIR={dst}/processed/pointclouds")
    log.info(f"  uvicorn api.main:app --host 0.0.0.0 --port 8000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
