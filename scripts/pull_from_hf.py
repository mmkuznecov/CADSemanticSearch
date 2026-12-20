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

Rebuild legacy FAISS indices using scripts.build_index before serving.

Usage
─────
    # First run (downloads + unpacks):
    docker compose run --rm pull

    # Resume an interrupted run (skip re-download, continue unpacking):
    docker compose run --rm pull --skip-download

    # Keep the shards on disk (debugging):
    docker compose run --rm pull --keep-shards

Disk usage notes
────────────────
By default the script:
  1. Downloads shards to {dst}/shards/
  2. Deletes {dst}/.cache/ (HF tracking metadata) immediately after download
  3. Extracts each shard, then deletes it before moving to the next
     → peak extra usage = ~1 shard (~1 GB), not the full 70 GB

If interrupted, re-run with --skip-download. Progress is tracked in
{dst}/.unpack_progress.json — already-extracted shards are skipped.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sqlite3
import sys
import tarfile
from pathlib import Path

from tqdm import tqdm

log = logging.getLogger(__name__)

# Extensions we know how to route.
_MESH_EXTS = {"ply", "obj", "stl"}
_PC_EXTS = {"npy"}

# Name of the per-shard progress file written inside dst/.
_PROGRESS_FILE = ".unpack_progress.json"


# ─────────────────────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────────────────────


def download(repo: str, dst: Path, token: str | None) -> None:
    """Snapshot the full repo into dst/.

    snapshot_download is resumable — re-running with the same dst
    picks up where it left off via HF's metadata cache inside dst/.cache/.
    We delete that cache immediately after download completes (step below).
    """
    from huggingface_hub import snapshot_download

    log.info(f"Downloading {repo} -> {dst}")
    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        local_dir=str(dst),
        token=token,
    )
    _clean_hf_cache(dst)


def _clean_hf_cache(dst: Path) -> None:
    """Remove HF's download-tracking cache stored inside local_dir.

    snapshot_download writes .cache/ next to the downloaded files.
    It's only needed while downloading; once complete it's pure waste.
    """
    hf_cache = dst / ".cache"
    if hf_cache.exists():
        try:
            size_mb = sum(f.stat().st_size for f in hf_cache.rglob("*") if f.is_file()) / 1e6
            shutil.rmtree(hf_cache)
            log.info(f"Removed .cache/ ({size_mb:.0f} MB freed)")
        except Exception as e:
            log.warning(f"Could not remove .cache/: {e}")


# ─────────────────────────────────────────────────────────────
# Progress tracking
# ─────────────────────────────────────────────────────────────


def _load_progress(dst: Path) -> set[str]:
    """Return the set of shard filenames already successfully extracted."""
    p = dst / _PROGRESS_FILE
    if not p.exists():
        return set()
    try:
        return set(json.loads(p.read_text()))
    except Exception:
        return set()


def _save_progress(dst: Path, done: set[str]) -> None:
    """Persist the set of completed shard names to disk."""
    temp = dst / (_PROGRESS_FILE + ".tmp")
    temp.write_text(json.dumps(sorted(done), indent=2))
    temp.replace(dst / _PROGRESS_FILE)


def _clear_progress(dst: Path) -> None:
    p = dst / _PROGRESS_FILE
    if p.exists():
        p.unlink()


# ─────────────────────────────────────────────────────────────
# Unpack
# ─────────────────────────────────────────────────────────────


def _route(model_id: str, ext: str, processed: Path) -> Path | None:
    """Decide where a tar member should land.

    Sharding: two-char prefix of model_id, matching data/processed/meshes/.
    """
    shard = model_id[:2]
    if ext in _MESH_EXTS:
        return processed / "meshes" / shard / f"{model_id}.{ext}"
    if ext in _PC_EXTS:
        return processed / "pointclouds" / shard / f"{model_id}.{ext}"
    return None


def unpack_shards(
    shards_dir: Path,
    processed: Path,
    dst: Path,
    keep_shards: bool,
) -> tuple[int, int]:
    """Extract every tar shard, tracking progress so restarts resume cleanly.

    Each shard is deleted immediately after successful extraction (unless
    --keep-shards). This keeps peak extra disk usage to ~1 shard at a time.

    Returns (files_extracted, distinct_model_ids).
    """
    tars = sorted(shards_dir.glob("cad-*.tar"))
    if not tars:
        log.error(f"No shards found in {shards_dir}")
        return 0, 0

    # Resume: skip shards we already finished.
    done = _load_progress(dst)
    pending = [t for t in tars if t.name not in done]

    if done:
        log.info(f"Resuming: {len(done)} shard(s) already extracted, {len(pending)} remaining")
    else:
        log.info(f"Starting fresh: {len(tars)} shard(s) to unpack")

    if not pending:
        log.info("All shards already extracted.")
        return 0, 0

    pending_size = sum(p.stat().st_size for p in pending)
    log.info(f"Unpacking {len(pending)} shard(s), {pending_size / 1e9:.2f} GB")

    n_files = 0
    n_skipped = 0
    seen: set[str] = set()
    n_errors = 0

    for tar_path in tqdm(pending, unit="shard", desc="shards"):
        shard_files = 0
        shard_seen: set[str] = set()
        shard_ok = True

        try:
            with tarfile.open(tar_path, "r") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    base = os.path.basename(member.name)
                    if "." not in base:
                        n_skipped += 1
                        continue
                    model_id, _, ext = base.partition(".")
                    ext = ext.lower()
                    dst_path = _route(model_id, ext, processed)
                    if dst_path is None:
                        log.debug(f"  unknown extension, skipped: {base}")
                        n_skipped += 1
                        continue

                    dst_path.parent.mkdir(parents=True, exist_ok=True)
                    src = tar.extractfile(member)
                    if src is None:
                        n_skipped += 1
                        continue
                    with open(dst_path, "wb") as out:
                        shutil.copyfileobj(src, out, length=1 << 20)

                    shard_seen.add(model_id)
                    shard_files += 1

        except OSError as e:
            log.error(f"OSError extracting {tar_path.name}: {e}")
            log.error(
                "  Likely out of disk space. Free up space and re-run with "
                "--skip-download to resume from this shard."
            )
            shard_ok = False
            n_errors += 1
        except Exception as e:
            log.error(f"Failed to extract {tar_path.name}: {e}")
            shard_ok = False
            n_errors += 1

        if not shard_files and shard_ok:
            raise RuntimeError(f"No recognized files in {tar_path.name}")
        if shard_ok:
            seen.update(shard_seen)
            n_files += shard_files
            done.add(tar_path.name)
            _save_progress(dst, done)  # persist before deleting shard
            if not keep_shards:
                try:
                    tar_path.unlink()
                    log.debug(f"Deleted {tar_path.name}")
                except Exception as e:
                    log.warning(f"Could not delete {tar_path.name}: {e}")
        else:
            # Stop immediately — further extraction will likely also fail
            # (e.g. disk full), and the progress file lets the user resume.
            log.error(
                f"Stopping after {n_errors} error(s). "
                f"Progress saved — re-run with --skip-download to resume."
            )
            raise RuntimeError(f"Incomplete extraction of {tar_path.name}")

    if n_skipped:
        log.warning(f"Skipped {n_skipped} tar member(s) with unrecognised extension")

    return n_files, len(seen)


# ─────────────────────────────────────────────────────────────
# Layout verification
# ─────────────────────────────────────────────────────────────


def verify_layout(dst: Path) -> list[str]:
    """Check expected files are present and non-empty.

    Returns a list of problem strings; empty list = all good.
    """
    problems: list[str] = []

    # catalogue.db
    db = dst / "catalogue.db"
    if not db.exists():
        problems.append("catalogue.db is missing")
    else:
        try:
            conn = sqlite3.connect(str(db))
            n_models = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
            missing = sum(
                not (dst / "processed" / path).is_file()
                for (path,) in conn.execute("SELECT mesh_path FROM models WHERE mesh_path != ''")
            )
            if missing:
                problems.append(f"{missing} catalogued meshes missing")
            conn.close()
            log.info(f"catalogue.db  : {n_models:,} models")
            if n_models == 0:
                problems.append("catalogue.db has 0 models")
        except Exception as e:
            problems.append(f"catalogue.db unreadable: {e}")

    # index/
    index_dir = dst / "index"
    if not index_dir.is_dir():
        problems.append("index/ directory is missing")
    else:
        faiss_files = list(index_dir.glob("*.faiss"))
        if not faiss_files:
            problems.append("index/ has no .faiss files")
        else:
            for f in faiss_files:
                if not f.with_name(f.stem + "_ids.json").is_file():
                    problems.append(f"{f.name} missing ID map")
            log.info(f"index/        : {len(faiss_files)} embedder index(es)")

    # processed/meshes/
    meshes_dir = dst / "processed" / "meshes"
    if not meshes_dir.is_dir():
        problems.append("processed/meshes/ is missing")
    else:
        n_meshes = sum(
            1 for _ in meshes_dir.rglob("*") if _.suffix.lower() in {".ply", ".stl", ".obj"}
        )
        log.info(f"processed/meshes/: {n_meshes:,} mesh files")
        if n_meshes == 0:
            problems.append("processed/meshes/ is empty")

    # processed/pointclouds/ (optional but worth reporting)
    pc_dir = dst / "processed" / "pointclouds"
    if pc_dir.is_dir():
        n_pc = sum(1 for _ in pc_dir.rglob("*.npy"))
        log.info(f"processed/pointclouds/: {n_pc:,} .npy files")

    return problems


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
    p.add_argument("--repo", required=True, help="HF repo id, e.g. 'mmkuznecov/cad-search-50k'")
    p.add_argument("--dst", required=True, type=Path, help="Local destination dir (e.g. 'data')")
    p.add_argument(
        "--token",
        default=None,
        help="HF token; falls back to HF_TOKEN env or `huggingface-cli login`",
    )
    p.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip the download step; resume unpacking from what's already in --dst",
    )
    p.add_argument(
        "--keep-shards",
        action="store_true",
        help="Don't delete tar shards after extraction (uses ~2x disk space)",
    )
    args = p.parse_args()

    dst = args.dst.resolve()
    token = args.token or os.getenv("HF_TOKEN") or None

    # ── Download ────────────────────────────────────────────
    if not args.skip_download:
        dst.mkdir(parents=True, exist_ok=True)
        try:
            download(args.repo, dst, token)
        except Exception as e:
            log.error(f"Download failed: {e}")
            return 1
    else:
        log.info(f"--skip-download: working with existing contents of {dst}")
        if not dst.exists():
            log.error(f"{dst} does not exist")
            return 2
        # Still clean any leftover cache if present.
        _clean_hf_cache(dst)

    # ── Sanity-check shards dir ─────────────────────────────
    shards_dir = dst / "shards"
    if not shards_dir.is_dir():
        # If all shards were already extracted+deleted there's nothing to do.
        progress = _load_progress(dst)
        if progress:
            log.info(
                f"shards/ not found but progress file lists {len(progress)} "
                f"completed shard(s) — assuming extraction already finished."
            )
        else:
            log.error(
                f"No shards/ directory at {shards_dir}\n"
                f"  Did the upload actually use WebDataset packing?"
            )
            return 1

    # ── Unpack ──────────────────────────────────────────────
    if shards_dir.is_dir():
        processed_dir = dst / "processed"
        try:
            n_files, n_models = unpack_shards(
                shards_dir, processed_dir, dst, keep_shards=args.keep_shards
            )
        except (RuntimeError, OSError) as exc:
            log.error("%s", exc)
            return 1

        if n_files == 0 and not _load_progress(dst):
            log.error("No files extracted — something is off with the shards.")
            return 1

        if n_files > 0:
            log.info(f"Extracted {n_files:,} file(s) for {n_models:,} distinct model(s)")

        # Remove empty shards dir if all shards were deleted.
        if not args.keep_shards and shards_dir.is_dir():
            try:
                remaining = list(shards_dir.glob("cad-*.tar"))
                if not remaining:
                    shards_dir.rmdir()
            except Exception:
                pass

    # ── Verify layout ───────────────────────────────────────
    log.info("")
    log.info("Verifying layout …")
    problems = verify_layout(dst)

    if problems:
        log.error("Layout verification FAILED:")
        for prob in problems:
            log.error(f"  • {prob}")
        log.error("Re-run with --skip-download to resume extraction, or check disk space.")
        return 1

    # Clean up progress file on successful completion.
    _clear_progress(dst)

    # ── Summary ─────────────────────────────────────────────
    log.info("")
    log.info(f"Done. Layout at {dst}:")
    for entry in sorted(dst.iterdir()):
        if entry.name.startswith("."):
            continue
        kind = "dir " if entry.is_dir() else "file"
        log.info(f"  {kind}  {entry.name}")

    log.info("")
    log.info("Start the stack:")
    log.info("  docker compose up")
    return 0


if __name__ == "__main__":
    sys.exit(main())
