"""
indexer/faiss_index.py
─────────────────────────────────────────────────────────────
Builds and queries FAISS indices for each registered embedder.

Each generation has an index, ordered IDs and a manifest describing
the feature pipeline. Unversioned indices require a rebuild.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import faiss
import numpy as np

from common.mesh_io import load_mesh
from common.normalize import unit_sphere

PIPELINE = "weld-sphere-power-log-v2"

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────


@dataclass
class SearchResult:
    model_id: str
    score: float  # cosine similarity, optionally refined by geometric similarity
    n_vertices: int
    n_faces: int
    mesh_path: str
    name: str
    components: dict[str, float] = field(default_factory=dict)
    geometry: dict | None = None
    retrieval_score: float | None = None
    dimensions_mm: list[float] | None = None


# ─────────────────────────────────────────────────────────────
# Index
# ─────────────────────────────────────────────────────────────


class CADIndex:
    """
    Manages one FAISS index per embedder.
    All vectors are L2-normalised before storage → inner product = cosine sim.
    """

    def __init__(self, index_dir: Path, db_path: Path, backend: str = "flat"):
        self.backend = backend
        self.incompatible = []
        self._rows = {}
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
        if name not in self._indices:
            return
        index = self._indices[name]
        ip, mp = self._index_path(name), self._idmap_path(name)
        manifest = ip.with_suffix(".manifest.json")
        faiss.write_index(index, str(ip.with_suffix(".tmp")))
        mp.with_suffix(".tmp").write_text(json.dumps(self._id_maps[name]))
        meta = {
            "pipeline": PIPELINE,
            "size": index.ntotal,
            "dim": index.d,
            "backend": type(index).__name__,
        }
        manifest.with_suffix(".tmp").write_text(json.dumps(meta))
        manifest.unlink(missing_ok=True)
        ip.with_suffix(".tmp").replace(ip)
        mp.with_suffix(".tmp").replace(mp)
        manifest.with_suffix(".tmp").replace(manifest)
        log.info(f"Saved index '{name}' ({len(self._id_maps[name])} vectors)")

    def load(self, name: str) -> bool:
        p = self._index_path(name)
        mp = self._idmap_path(name)
        if not (p.exists() and mp.exists()):
            return False
        manifest = p.with_suffix(".manifest.json")
        meta = json.loads(manifest.read_text()) if manifest.exists() else {}
        if meta.get("pipeline") != PIPELINE:
            self.incompatible.append(name)
            log.warning("%s needs rebuilding with scripts.build_index", name)
            return False
        index = faiss.read_index(str(p))
        ids = json.loads(mp.read_text())
        if (
            index.ntotal != len(ids)
            or len(set(ids)) != len(ids)
            or meta["size"] != index.ntotal
            or meta["dim"] != index.d
        ):
            raise ValueError(f"Inconsistent index and ID map: {name}")
        self._indices[name] = index
        self._id_maps[name] = ids
        self._rows[name] = {mid: i for i, mid in enumerate(ids)}
        log.info(f"Loaded index '{name}' ({len(self._id_maps[name])} vectors)")
        return True

    def load_all(self):
        for p in self.index_dir.glob("*.faiss"):
            self.load(p.stem)

    # ── build ─────────────────────────────────────────────────

    def add_vectors(self, name: str, model_ids: list[str], vectors: np.ndarray):
        """
        Add embeddings to the named index.
        vectors: float32 (N, dim), will be L2-normalised in place.
        """
        vecs = vectors.astype(np.float32).copy()
        if (
            vecs.ndim != 2
            or len(vecs) != len(model_ids)
            or not np.isfinite(vecs).all()
            or np.any(np.linalg.norm(vecs, axis=1) < 1e-10)
            or len(set(model_ids)) != len(model_ids)
            or any(mid in self._rows.get(name, {}) for mid in model_ids)
        ):
            raise ValueError(f"Invalid vectors or duplicate IDs for {name}")
        faiss.normalize_L2(vecs)  # in-place L2 normalisation

        dim = vecs.shape[1]

        if name not in self._indices:
            # Inner product index (cosine after normalisation)
            idx = faiss.IndexFlatIP(dim)
            if self.backend == "hnsw":
                idx = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
                idx.hnsw.efSearch = 300
            elif self.backend == "ivf":
                # Train only on the initial batch. Use a large --batch-size for IVF.
                cells = max(1, min(512, len(vecs) // 40))
                idx = faiss.IndexIVFFlat(idx, dim, cells, faiss.METRIC_INNER_PRODUCT)
                idx.train(vecs)
                idx.nprobe = min(16, cells)
                idx.make_direct_map()
            self._indices[name] = idx
            self._rows[name] = {}
            self._id_maps[name] = []

        self._indices[name].add(vecs)
        self._rows[name].update(
            {mid: i for i, mid in enumerate(model_ids, len(self._id_maps[name]))}
        )
        self._id_maps[name].extend(model_ids)

    # ── query ─────────────────────────────────────────────────

    def search(
        self,
        name: str,
        query_vec: np.ndarray,
        k: int = 20,
    ) -> list[SearchResult]:
        """Search an index by name. Returns top-k SearchResult objects."""
        if name not in self._indices:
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
            id_map[i]: float(scores[j]) for j, i in enumerate(indices) if 0 <= i < len(id_map)
        }

        return self._enrich_from_db(model_ids, score_map)

    def search_fused(
        self,
        queries: dict[str, np.ndarray],
        weights: dict[str, float] | None = None,
        k: int = 20,
        *,
        exclude_id: str | None = None,
    ) -> list[SearchResult]:
        """
        Multi-index fusion search.
        queries: {embedder_name: query_vec}
        weights: per-embedder score weights (default: equal)
        Returns re-ranked top-k results.
        """
        if not 1 <= k <= 300:
            raise ValueError("k must be in 1..300")
        weights = weights or {}
        active = {}
        candidates = set()
        for name, vec in queries.items():
            idx = self._indices.get(name)
            weight = float(weights.get(name, 1.0))
            if idx is None or weight <= 0:
                continue
            q = np.asarray(vec, dtype=np.float32).reshape(-1)
            norm = np.linalg.norm(q)
            if not np.isfinite(norm) or norm < 1e-10 or q.size != idx.d:
                raise ValueError(f"Invalid query for {name}")
            q = q / norm
            active[name] = (q, weight)
            # Candidate generation is independent of the requested result count.
            _, rows = idx.search(q[None, :], min(300, idx.ntotal))
            candidates.update(self._id_maps[name][i] for i in rows[0] if i >= 0)

        # Only compare models for which the same channels are available.
        candidates.discard(exclude_id)
        ids = sorted(mid for mid in candidates if all(mid in self._rows[n] for n in active))
        if not ids:
            return []
        columns = {}
        total = np.zeros(len(ids))
        for name, (q, weight) in active.items():
            rows = np.array([self._rows[name][mid] for mid in ids], dtype=np.int64)
            vectors = self._indices[name].reconstruct_batch(rows)
            columns[name] = np.clip(vectors @ q, -1, 1)
            total += columns[name] * weight
        total /= sum(w for _, w in active.values())
        order = np.argsort(-total, kind="stable")[:k]
        scores = {ids[i]: float(total[i]) for i in order}
        components = {ids[i]: {n: float(col[i]) for n, col in columns.items()} for i in order}
        hits = self._enrich_from_db(list(scores), scores)
        for hit in hits:
            hit.components = components[hit.model_id]
            hit.retrieval_score = hit.score
        return hits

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
            name: {"n_vectors": idx.ntotal, "dim": idx.d} for name, idx in self._indices.items()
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

    def _load_mesh(self, mesh_path: str):
        full = self.processed_dir / mesh_path
        if not full.exists():
            return None
        mesh = load_mesh(full)
        return unit_sphere(mesh) if mesh is not None else None

    def _iter_unembedded(self, embedder_name: str):
        """Yield (model_id, mesh_path) for models not yet embedded."""
        conn = sqlite3.connect(str(self.db_path))
        rows = conn.execute(
            "SELECT model_id, mesh_path FROM models WHERE mesh_path != ''",
        ).fetchall()
        conn.close()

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
                        log.info(f"  [{i + 1}/{len(pending)}] Embedded {len(batch_meshes)} models")
                    except Exception as e:
                        log.error(f"Batch embed failed: {e}")
                    batch_ids = []
                    batch_meshes = []

            self.index.save(embedder.name)

        log.info("Index build complete.")
        log.info(f"Index stats: {self.index.stats()}")
