"""
indexer/faiss_index.py
─────────────────────────────────────────────────────────────
Builds and queries FAISS indices for each registered embedder.

Structure:
  index/
    hunyuan3d.faiss
    minkowski.faiss
    shape_dist.faiss
    global_geom.faiss
    fused.faiss        ← optional combined index
    id_map.json        ← maps FAISS int id → model_id string
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

log = logging.getLogger(__name__)

try:
    import faiss

    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    log.warning("faiss not found. Install: pip install faiss-cpu  or  faiss-gpu")


# ─────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────


@dataclass
class SearchResult:
    model_id: str
    score: float  # cosine similarity [0,1] or L2 distance
    n_vertices: int
    n_faces: int
    mesh_path: str
    name: str


# ─────────────────────────────────────────────────────────────
# Index
# ─────────────────────────────────────────────────────────────


class CADIndex:
    """
    Manages one FAISS index per embedder.
    All vectors are L2-normalised before storage → inner product = cosine sim.
    """

    def __init__(self, index_dir: Path, db_path: Path):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path)

        # Loaded indices: {embedder_name: faiss.Index}
        self._indices: dict[str, "faiss.IndexFlatIP"] = {}
        # ID mapping: {embedder_name: [model_id, ...]}
        self._id_maps: dict[str, list[str]] = {}

    # ── persistence ──────────────────────────────────────────

    def _index_path(self, name: str) -> Path:
        return self.index_dir / f"{name}.faiss"

    def _idmap_path(self, name: str) -> Path:
        return self.index_dir / f"{name}_ids.json"

    def save(self, name: str):
        if not HAS_FAISS:
            return
        if name not in self._indices:
            return
        faiss.write_index(self._indices[name], str(self._index_path(name)))
        with open(self._idmap_path(name), "w") as f:
            json.dump(self._id_maps[name], f)
        log.info(f"Saved index '{name}' ({len(self._id_maps[name])} vectors)")

    def load(self, name: str) -> bool:
        if not HAS_FAISS:
            return False
        p = self._index_path(name)
        mp = self._idmap_path(name)
        if not (p.exists() and mp.exists()):
            return False
        self._indices[name] = faiss.read_index(str(p))
        with open(mp) as f:
            self._id_maps[name] = json.load(f)
        log.info(f"Loaded index '{name}' ({len(self._id_maps[name])} vectors)")
        return True

    def load_all(self):
        for p in self.index_dir.glob("*.faiss"):
            name = p.stem
            self.load(name)

    # ── build ─────────────────────────────────────────────────

    def add_vectors(self, name: str, model_ids: list[str], vectors: np.ndarray):
        """
        Add embeddings to the named index.
        vectors: float32 (N, dim), will be L2-normalised in place.
        """
        if not HAS_FAISS:
            log.error("FAISS not available, cannot add vectors.")
            return

        vecs = vectors.astype(np.float32).copy()
        faiss.normalize_L2(vecs)  # in-place L2 normalisation

        dim = vecs.shape[1]

        if name not in self._indices:
            # Inner product index (cosine after normalisation)
            self._indices[name] = faiss.IndexFlatIP(dim)
            self._id_maps[name] = []

        self._indices[name].add(vecs)
        self._id_maps[name].extend(model_ids)

    # ── query ─────────────────────────────────────────────────

    def search(
        self,
        name: str,
        query_vec: np.ndarray,
        k: int = 20,
    ) -> list[SearchResult]:
        """
        Search an index by name.
        Returns top-k SearchResult objects with DB metadata filled in.
        """
        if not HAS_FAISS or name not in self._indices:
            log.warning(f"Index '{name}' not available.")
            return []

        q = query_vec.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(q)

        scores, indices = self._indices[name].search(q, k)
        scores = scores[0]
        indices = indices[0]

        id_map = self._id_maps[name]
        model_ids = [id_map[i] for i in indices if 0 <= i < len(id_map)]
        score_map = {
            id_map[i]: float(scores[j])
            for j, i in enumerate(indices)
            if 0 <= i < len(id_map)
        }

        return self._enrich_from_db(model_ids, score_map)

    def search_fused(
        self,
        queries: dict[str, np.ndarray],
        weights: dict[str, float] | None = None,
        k: int = 20,
    ) -> list[SearchResult]:
        """
        Multi-index fusion search.
        queries: {embedder_name: query_vec}
        weights: per-embedder score weights (default: equal)
        Returns re-ranked top-k results.
        """
        if not HAS_FAISS:
            return []

        weights = weights or {name: 1.0 for name in queries}
        # Collect candidates from all indices
        candidate_scores: dict[str, float] = {}
        fetch_k = k * 5  # over-fetch for re-ranking

        for name, q in queries.items():
            w = weights.get(name, 1.0)
            if name not in self._indices:
                continue
            results = self.search(name, q, k=fetch_k)
            for r in results:
                candidate_scores[r.model_id] = (
                    candidate_scores.get(r.model_id, 0.0) + w * r.score
                )

        # Sort by fused score
        top_ids = sorted(candidate_scores, key=lambda x: -candidate_scores[x])[:k]
        score_map = {mid: candidate_scores[mid] for mid in top_ids}
        return self._enrich_from_db(top_ids, score_map)

    # ── DB enrichment ─────────────────────────────────────────

    def _enrich_from_db(
        self, model_ids: list[str], score_map: dict[str, float]
    ) -> list[SearchResult]:
        if not model_ids:
            return []

        conn = sqlite3.connect(str(self.db_path))
        placeholders = ",".join(["?"] * len(model_ids))
        rows = conn.execute(
            f"SELECT model_id, name, n_vertices, n_faces, mesh_path "
            f"FROM models WHERE model_id IN ({placeholders})",
            model_ids,
        ).fetchall()
        conn.close()

        row_map = {r[0]: r for r in rows}
        results = []
        for mid in model_ids:
            row = row_map.get(mid)
            if row:
                results.append(
                    SearchResult(
                        model_id=row[0],
                        name=row[1] or mid,
                        n_vertices=row[2] or 0,
                        n_faces=row[3] or 0,
                        mesh_path=row[4] or "",
                        score=score_map.get(mid, 0.0),
                    )
                )
        return results

    def stats(self) -> dict:
        return {
            name: {"n_vectors": idx.ntotal, "dim": idx.d}
            for name, idx in self._indices.items()
        }


# ─────────────────────────────────────────────────────────────
# Index Builder
# ─────────────────────────────────────────────────────────────


class IndexBuilder:
    """
    Iterates over processed meshes, runs embedders, and builds FAISS indices.
    Supports checkpointing (already-embedded models are skipped).
    """

    def __init__(
        self,
        index: CADIndex,
        embedders: list,  # list[BaseEmbedder]
        processed_dir: Path,
        db_path: Path,
        batch_size: int = 64,
    ):
        self.index = index
        self.embedders = embedders
        self.processed_dir = Path(processed_dir)
        self.db_path = Path(db_path)
        self.batch_size = batch_size

    def _load_mesh(self, mesh_path: str) -> trimesh.Trimesh | None:
        full = self.processed_dir / mesh_path
        if not full.exists():
            return None
        try:
            m = trimesh.load(str(full), force="mesh")
            if isinstance(m, trimesh.Scene):
                m = trimesh.util.concatenate(list(m.geometry.values()))
            return m
        except Exception as e:
            log.warning(f"Could not load {full}: {e}")
            return None

    def _iter_unembedded(self, embedder_name: str):
        """Yield (model_id, mesh_path) for models not yet embedded."""
        conn = sqlite3.connect(str(self.db_path))
        rows = conn.execute(
            "SELECT model_id, mesh_path FROM models WHERE mesh_path != ''",
        ).fetchall()
        conn.close()

        # Check which are already in the index
        existing = set(self.index._id_maps.get(embedder_name, []))
        for model_id, mesh_path in rows:
            if model_id not in existing:
                yield model_id, mesh_path

    def build(self):
        """Run all embedders over all models."""
        for embedder in self.embedders:
            log.info(f"Building index for embedder: {embedder.name}")
            pending = list(self._iter_unembedded(embedder.name))
            log.info(f"  {len(pending)} models to embed")

            batch_ids = []
            batch_meshes = []

            for i, (model_id, mesh_path) in enumerate(pending):
                mesh = self._load_mesh(mesh_path)
                if mesh is None:
                    continue

                batch_ids.append(model_id)
                batch_meshes.append(mesh)

                if len(batch_meshes) >= self.batch_size or i == len(pending) - 1:
                    try:
                        vecs = embedder.embed_batch(batch_meshes)
                        self.index.add_vectors(embedder.name, batch_ids, vecs)
                        log.info(
                            f"  [{i+1}/{len(pending)}] "
                            f"Embedded {len(batch_meshes)} models"
                        )
                    except Exception as e:
                        log.error(f"Batch embed failed: {e}")
                    batch_ids = []
                    batch_meshes = []

            self.index.save(embedder.name)

        log.info("Index build complete.")
        log.info(f"Index stats: {self.index.stats()}")
