"""
dataset/processor.py
─────────────────────────────────────────────────────────────
Extract ABC dataset archives, normalize meshes, write SQLite catalogue.

Key design choices (unchanged from v1):
  1. SQLite WAL mode + per-archive transactions (no per-row commits)
  2. Processed-ID cache in memory (no per-file SELECT)
  3. Buffered log writes with executemany (errors only on hot path)
  4. Multiprocessing for CPU-heavy OBJ parse/normalise/export
  5. In-memory .7z extraction via WriterFactory (no temp-dir I/O)
  6. BytesIO instead of StringIO/decode for OBJ loading
  7. Single-pass mesh property evaluation (no double access)
  8. Sharded mesh output directories (2-char prefix)
  9. executemany for feature path updates

Refactored: mesh parsing + normalisation now go through common.mesh_io
and common.normalize.unit_sphere instead of inline trimesh.load + manual
centroid/scale code.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import re
import sqlite3
import sys
import tarfile
import time
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator

import numpy as np
from tqdm import tqdm

# Ensure project root is importable when running this module directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.mesh_io import load_mesh_from_buffer
from common.normalize import unit_sphere

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────


@dataclass
class ModelRecord:
    model_id: str
    name: str
    n_vertices: int
    n_faces: int
    surface_area: float
    volume: float
    bbox_diagonal: float
    is_watertight: bool
    feat_path: str
    mesh_path: str


# ─────────────────────────────────────────────────────────────
# Archive extraction (in-memory .7z, no disk thrash)
# ─────────────────────────────────────────────────────────────


def _make_mem_factory():
    """Return a py7zr WriterFactory that captures files into BytesIO buffers."""
    import io as _io
    from py7zr.io import WriterFactory

    class _MemFactory(WriterFactory):
        def __init__(self):
            self.files: dict[str, _io.BytesIO] = {}

        def create(self, filename: str):
            buf = _io.BytesIO()
            self.files[filename] = buf
            return buf

    return _MemFactory()


def iter_archive_members(archive_path: Path) -> Iterator[tuple[str, bytes]]:
    """Yield (filename, raw_bytes) for every file inside the archive."""
    suffix = archive_path.suffix.lower()
    suffixes = [s.lower() for s in archive_path.suffixes]

    if suffix == ".zip":
        with zipfile.ZipFile(archive_path) as zf:
            for name in zf.namelist():
                yield name, zf.read(name)

    elif suffix == ".7z":
        import py7zr

        factory = _make_mem_factory()
        with py7zr.SevenZipFile(archive_path, mode="r") as zf:
            zf.extract(factory=factory)  # fully in-memory, no disk I/O

        for fname, buf in factory.files.items():
            yield fname, buf.getvalue()

    elif suffix in (".gz", ".bz2", ".xz") or ".tar" in suffixes:
        with tarfile.open(archive_path) as tf:
            for member in tf.getmembers():
                if member.isfile():
                    fobj = tf.extractfile(member)
                    if fobj:
                        yield member.name, fobj.read()

    else:
        yield archive_path.name, archive_path.read_bytes()


# ─────────────────────────────────────────────────────────────
# SQLite catalogue
# ─────────────────────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    model_id      TEXT PRIMARY KEY,
    name          TEXT,
    n_vertices    INTEGER,
    n_faces       INTEGER,
    surface_area  REAL,
    volume        REAL,
    bbox_diagonal REAL,
    is_watertight INTEGER,
    feat_path     TEXT,
    mesh_path     TEXT,
    embedding_key TEXT
);
CREATE TABLE IF NOT EXISTS processing_log (
    model_id  TEXT,
    stage     TEXT,
    status    TEXT,
    message   TEXT,
    ts        DATETIME DEFAULT CURRENT_TIMESTAMP
);
"""


class Catalogue:
    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

        # WAL mode + relaxed sync for bulk ingestion
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA temp_store=MEMORY;")
        self.conn.execute("PRAGMA cache_size=-50000;")  # ~50 MB page cache

        # load all processed IDs once at startup
        self._processed: set[str] = self._load_processed_ids()

    def _load_processed_ids(self) -> set[str]:
        rows = self.conn.execute("SELECT model_id FROM models").fetchall()
        return {r[0] for r in rows}

    def is_processed(self, model_id: str) -> bool:
        return model_id in self._processed

    # no commit here — caller controls transaction boundary
    def upsert(self, record: ModelRecord):
        d = asdict(record)
        d["is_watertight"] = int(d["is_watertight"])
        cols = ", ".join(d.keys())
        params = ", ".join(["?"] * len(d))
        self.conn.execute(
            f"INSERT OR REPLACE INTO models ({cols}) VALUES ({params})",
            list(d.values()),
        )
        self._processed.add(record.model_id)

    def update_feat_paths(self, updates: list[tuple[str, str]]):
        """Batch-update feat_path for many models. updates = [(feat_rel, model_id), ...]"""
        self.conn.executemany(
            "UPDATE models SET feat_path=? WHERE model_id=?",
            updates,
        )

    def flush_log(self, events: list[tuple[str, str, str, str]]):
        """Write buffered log events in one shot."""
        if events:
            self.conn.executemany(
                "INSERT INTO processing_log (model_id, stage, status, message) VALUES (?,?,?,?)",
                events,
            )

    def commit(self):
        self.conn.commit()

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]

    def close(self):
        self.conn.commit()
        self.conn.close()


# ─────────────────────────────────────────────────────────────
# Mesh worker (top-level so multiprocessing can pickle it)
# ─────────────────────────────────────────────────────────────


def _mesh_task(args: tuple) -> dict | None:
    """
    Pure function: parse + normalise + export one OBJ.
    Returns a dict (not a dataclass) so it crosses process boundaries cleanly.
    """
    model_id, data, normalize, processed_dir_str, save_format = args
    processed_dir = Path(processed_dir_str)

    # In-memory parse via common.mesh_io — handles Scene flattening and
    # empty-mesh rejection so we don't have to.
    mesh = load_mesh_from_buffer(data, file_type="obj")
    if mesh is None:
        return None

    if normalize:
        mesh = unit_sphere(mesh)

    # Evaluate each property exactly once
    is_watertight = bool(mesh.is_watertight)
    surface_area = float(mesh.area)
    volume = float(mesh.volume) if is_watertight else 0.0
    bbox_diagonal = float(np.linalg.norm(mesh.bounding_box.extents))
    n_vertices = len(mesh.vertices)
    n_faces = len(mesh.faces)

    # Sharded output directory (avoids huge flat dirs)
    shard = model_id[:2]
    out_dir = processed_dir / "meshes" / shard
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model_id}.{save_format}"

    try:
        mesh.export(str(out_path))
    except Exception as e:
        log.debug(f"{model_id} export error: {e}")
        return None

    rel_path = str(out_path.relative_to(processed_dir))

    return dict(
        model_id=model_id,
        name=model_id,
        n_vertices=n_vertices,
        n_faces=n_faces,
        surface_area=surface_area,
        volume=volume,
        bbox_diagonal=bbox_diagonal,
        is_watertight=is_watertight,
        feat_path="",
        mesh_path=rel_path,
    )


# ─────────────────────────────────────────────────────────────
# Dataset processor
# ─────────────────────────────────────────────────────────────


class DatasetProcessor:

    def __init__(
        self,
        raw_dir: Path,
        processed_dir: Path,
        db_path: Path,
        normalize: bool = True,
        save_format: str = "ply",
        workers: int = 0,  # 0 → os.cpu_count()
    ):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.db = Catalogue(db_path)
        self.normalize = normalize
        self.save_format = save_format
        self.workers = workers or os.cpu_count() or 1

        (self.processed_dir / "meshes").mkdir(parents=True, exist_ok=True)
        (self.processed_dir / "feats").mkdir(parents=True, exist_ok=True)

    # ── helpers ───────────────────────────────────────────────

    @staticmethod
    def _model_id(filename: str) -> str | None:
        m = re.search(r"(\d{8})", filename)
        return m.group(1) if m else None

    def _process_feat_bytes(self, model_id: str, data: bytes) -> str:
        try:
            import yaml

            feat = yaml.safe_load(data.decode("utf-8", errors="replace"))
        except Exception:
            feat = {}

        shard = model_id[:2]
        out_dir = self.processed_dir / "feats" / shard
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{model_id}.json"
        with open(out_path, "w") as f:
            json.dump(feat, f, default=str)
        return str(out_path.relative_to(self.processed_dir))

    # ── OBJ chunk (multiprocessing) ───────────────────────────

    def _process_obj_chunk(self, archive_path: Path) -> int:
        """
        Extract all OBJ members, farm mesh work out to a process pool,
        write DB records in the main process under one transaction.
        """
        log.info(f"  [obj] {archive_path.name}")
        t0 = time.perf_counter()

        # gather tasks, skipping already-processed models
        tasks: list[tuple] = []
        for member_name, data in iter_archive_members(archive_path):
            if not member_name.endswith(".obj"):
                continue
            model_id = self._model_id(member_name)
            if not model_id:
                continue
            if self.db.is_processed(model_id):
                continue
            tasks.append(
                (
                    model_id,
                    data,
                    self.normalize,
                    str(self.processed_dir),
                    self.save_format,
                )
            )

        if not tasks:
            log.info(f"  [obj] {archive_path.name} — nothing new")
            return 0

        log.info(f"  [obj] {len(tasks)} models to process with {self.workers} workers")

        ok_count = 0
        log_events: list[tuple[str, str, str, str]] = []

        pbar = tqdm(total=len(tasks), desc=f"    {archive_path.name[:30]}", unit="mesh")

        # one transaction for the whole archive
        try:
            with self.db.conn:
                with mp.Pool(processes=self.workers) as pool:
                    for result in pool.imap_unordered(_mesh_task, tasks, chunksize=8):
                        if result is not None:
                            self.db.upsert(ModelRecord(**result))
                            log_events.append((result["model_id"], "obj", "ok", ""))
                            ok_count += 1
                        else:
                            log_events.append(
                                ("unknown", "obj", "error", "parse failed")
                            )
                        pbar.update(1)

                self.db.flush_log(log_events)
        finally:
            pbar.close()

        elapsed = time.perf_counter() - t0
        log.info(
            f"  [obj] {archive_path.name} — "
            f"{ok_count}/{len(tasks)} ok  ({elapsed:.1f}s, "
            f"{ok_count/max(elapsed,0.001):.0f} mesh/s)"
        )
        return ok_count

    # ── FEAT chunk ────────────────────────────────────────────

    def _process_feat_chunk(self, archive_path: Path) -> int:
        log.info(f"  [feat] {archive_path.name}")
        t0 = time.perf_counter()

        feat_updates: list[tuple[str, str]] = []  # (feat_rel, model_id)
        processed = 0

        # count members first for accurate bar (cheap)
        members = list(iter_archive_members(archive_path))
        pbar = tqdm(
            total=len(members), desc=f"    {archive_path.name[:30]}", unit="feat"
        )

        # single transaction per archive
        try:
            with self.db.conn:
                for member_name, data in members:
                    if not member_name.endswith((".yml", ".yaml")):
                        pbar.update(1)
                        continue
                    model_id = self._model_id(member_name)
                    if not model_id:
                        pbar.update(1)
                        continue

                    feat_rel = self._process_feat_bytes(model_id, data)
                    feat_updates.append((feat_rel, model_id))
                    processed += 1
                    pbar.update(1)

                # batch update all feat paths in one call
                self.db.update_feat_paths(feat_updates)
        finally:
            pbar.close()

        elapsed = time.perf_counter() - t0
        log.info(f"  [feat] {archive_path.name} — {processed} feats ({elapsed:.1f}s)")
        return processed

    # ── public API ────────────────────────────────────────────

    def process_all(self, formats: list[str] = ("obj", "feat")):
        t_start = time.perf_counter()

        for fmt in formats:
            fmt_dir = self.raw_dir / fmt
            if not fmt_dir.exists():
                log.warning(f"No raw data for '{fmt}' at {fmt_dir}")
                continue

            archives = sorted(fmt_dir.glob("*.zip")) + sorted(fmt_dir.glob("*.7z"))
            log.info(f"Format '{fmt}': {len(archives)} archives")

            for arc in tqdm(archives, desc=f"[{fmt}] archives", unit="arc"):
                if fmt == "obj":
                    self._process_obj_chunk(arc)
                elif fmt == "feat":
                    self._process_feat_chunk(arc)
                else:
                    log.warning(f"Unknown format '{fmt}', skipping {arc.name}")

        elapsed = time.perf_counter() - t_start
        total = self.db.count()
        log.info(
            f"Done — {total} models in catalogue  " f"(total wall-time {elapsed:.1f}s)"
        )


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    p = argparse.ArgumentParser(description="Process ABC dataset chunks")
    p.add_argument("--raw", default="data/raw", help="Raw downloads dir")
    p.add_argument("--processed", default="data/processed", help="Output dir")
    p.add_argument("--db", default="data/catalogue.db")
    p.add_argument("--formats", nargs="+", default=["obj", "feat"])
    p.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker processes for mesh parsing (0=all CPUs)",
    )
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--save-format", default="ply", choices=["ply", "obj", "stl"])
    args = p.parse_args()

    proc = DatasetProcessor(
        raw_dir=Path(args.raw),
        processed_dir=Path(args.processed),
        db_path=Path(args.db),
        normalize=not args.no_normalize,
        save_format=args.save_format,
        workers=args.workers,
    )
    proc.process_all(args.formats)
