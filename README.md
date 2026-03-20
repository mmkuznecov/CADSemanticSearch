# CADFind — Semantic Search for CAD Models

> Upload a mesh → find similar models across 1M ABC CAD models using physics-informed + neural embeddings.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        CADFind System                       │
├─────────────┬───────────────────────┬───────────────────────┤
│  Data Layer │   Embedding Layer     │   Search Layer        │
│             │                       │                       │
│  ABC Dataset│  ┌─────────────────┐  │  ┌─────────────────┐ │
│  (1M models)│  │ EmbedderRegistry│  │  │  FAISS Index    │ │
│             │  ├─────────────────┤  │  │  (per embedder) │ │
│  Processor  │  │ MinkowskiFunct. │  │  │                 │ │
│  (extract + │  │ ShapeDistrib.   │  │  │  FusedSearch    │ │
│   normalize)│  │ SphHarmonics    │  │  │  (score merge)  │ │
│             │  │ GlobalGeom.     │  │  └─────────────────┘ │
│  SQLite     │  │ Hunyuan3D-2 ★  │  │                       │
│  Catalogue  │  └─────────────────┘  │  FastAPI Backend     │
└─────────────┴───────────────────────┴───────────────────────┘
                                                ↓
                               ┌────────────────────────────┐
                               │       React UI             │
                               │  ┌──────┐  ┌───────────┐  │
                               │  │Upload│  │ 3D Viewer │  │
                               │  │Panel │  │(Three.js) │  │
                               │  └──────┘  └───────────┘  │
                               │  ┌──────────────────────┐  │
                               │  │   Results Scroll     │  │
                               │  └──────────────────────┘  │
                               └────────────────────────────┘
```

---

## Project Structure

```
cad-search/
├── scripts/
│   ├── download_abc.sh        ← Bash downloader (wget/curl)
│   └── download_abc.py        ← Python downloader (resumable, parallel)
│
├── dataset/
│   └── processor.py           ← Extract archives → normalize meshes → SQLite
│
├── embedders/
│   ├── base.py                ← BaseEmbedder ABC + EmbedderRegistry + FusedEmbedder
│   ├── physics.py             ← Minkowski functionals, shape distributions, SH, global geom
│   └── hunyuan3d.py           ← Hunyuan3D-2 VAE encoder wrapper
│
├── indexer/
│   └── faiss_index.py         ← FAISS index build + search + fused re-ranking
│
├── api/
│   └── main.py                ← FastAPI: /search/upload, /model/{id}, /health
│
├── ui/
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       └── App.jsx            ← Full React UI with Three.js viewer
│
├── requirements.txt
└── README.md
```

---

## Embedder Comparison

| Embedder              | Type       | dim  | Speed  | Rotation invariant | Notes                              |
|-----------------------|------------|------|--------|--------------------|------------------------------------|
| `global_geom`         | Geometric  | 16   | ⚡⚡⚡  | ✓                  | Fast baseline; volume, area, PCA   |
| `shape_dist`          | Statistical| 256  | ⚡⚡    | ✓                  | D1/D2/D3/A3 histograms (Osada02)   |
| `minkowski`           | Physics    | 28   | ⚡⚡    | ✓                  | Minkowski functionals per voxel res|
| `sph_harmonics`       | Geometric  | 49   | ⚡⚡    | ~                  | Normal distribution via SH         |
| `hunyuan3d`           | Neural ★   | 512  | ⚡      | ~                  | Hunyuan3D-2 VAE latent space       |
| `fused`               | Combined   | 860  | ⚡      | ✓                  | L2-normalised concat of all above  |

---

## Quickstart

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Download ABC dataset (start small!)

```bash
# Download first 5 chunks of meta + obj + feat  (~1.8 GB)
python scripts/download_abc.py --formats meta obj feat --start 1 --end 5

# Or bash version
chmod +x scripts/download_abc.sh
./download_abc.sh --formats meta,obj,feat --end 5
```

### 3. Process downloaded data

```bash
python dataset/processor.py \
  --raw data/raw \
  --processed data/processed \
  --db data/catalogue.db \
  --formats obj feat
```

### 4. Build search index

```python
# scripts/build_index.py
from pathlib import Path
from embedders.physics import *      # registers all physics embedders
from indexer.faiss_index import CADIndex, IndexBuilder

index = CADIndex(Path("data/index"), Path("data/catalogue.db"))

from embedders.base import EmbedderRegistry
embedders = [
    EmbedderRegistry.get("global_geom"),
    EmbedderRegistry.get("shape_dist"),
    EmbedderRegistry.get("minkowski"),
]

builder = IndexBuilder(
    index=index,
    embedders=embedders,
    processed_dir=Path("data/processed"),
    db_path=Path("data/catalogue.db"),
    batch_size=32,
)
builder.build()
```

### 5. Start API server

```bash
python -m uvicorn api.main:app --reload --port 8000
```

### 6. Start UI

```bash
cd ui && npm install && npm run dev
```

Open http://localhost:5173

---

## Detailed Implementation Plan

### Phase 1: Data (Week 1)
- [x] Download scripts with resume + parallelism
- [x] Archive extraction (zip, 7z, tar)
- [x] Mesh normalisation (center + scale to unit sphere)
- [x] SQLite catalogue for fast metadata queries
- [ ] Verify checksums on all chunks
- [ ] Handle failed/corrupted models gracefully

### Phase 2: Physics Embedders (Week 2)
- [x] Minkowski functional voxelizer (multi-resolution)
- [x] Shape distributions D1/D2/D3/A3
- [x] Spherical harmonics normal projections
- [x] Global geometric statistics
- [ ] Haar wavelet aggregation (Yarotsky 2017)
- [ ] Multi-scale feature percentiles (Yarotsky §3)
- [ ] Point cloud moments (PCA-based)

### Phase 3: Neural Embedder (Week 2-3)
- [x] Hunyuan3D-2 VAE encoder wrapper
- [ ] Clone + install Hunyuan3D-2 from GitHub
- [ ] Download model weights from HuggingFace
- [ ] Validate latent space quality
- [ ] Optional: PointNet++ fallback if Hunyuan3D too heavy

### Phase 4: Index (Week 3)
- [x] FAISS IndexFlatIP (cosine via L2 normalisation)
- [x] Per-embedder index files
- [x] ID mapping (FAISS int → model_id string)
- [x] Fused search with score merging
- [ ] Upgrade to FAISS HNSW for million-scale
- [ ] Approximate nearest neighbour (IVF + PQ quantisation)

### Phase 5: API + UI (Week 3-4)
- [x] FastAPI upload endpoint
- [x] Model metadata + mesh serve endpoint
- [x] React UI with Three.js viewer
- [x] Drag-and-drop upload
- [x] Scrollable result cards with previews
- [ ] Thumbnail generation server-side
- [ ] Multi-embedder comparison view
- [ ] "Explain why similar" feature using feature attribution

---

## Adding New Embedders

```python
from embedders.base import BaseEmbedder, EmbedderRegistry
import numpy as np
import trimesh

@EmbedderRegistry.register
class MyEmbedder(BaseEmbedder):
    name = "my_embedder"
    dim  = 128

    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        # ... compute your representation ...
        return np.random.randn(self.dim).astype(np.float32)
```

Import your module anywhere before the index builder runs and it auto-registers.

---

## Dataset Scale Reference

| Format | ~Chunks | Models per chunk | Total models | Est. size |
|--------|---------|------------------|--------------|-----------|
| meta   | 100     | 10,000           | 1,000,000    | ~500 MB   |
| obj    | 75      | 10,000           | 750,000      | ~11 GB    |
| feat   | 75      | 10,000           | 750,000      | ~2.3 GB   |
| stl2   | 100     | 10,000           | 1,000,000    | ~8 GB     |

For development, **5 chunks of obj + feat** gives you **50,000 models** — plenty to validate the full pipeline.

---

## References

- Koch et al. (2019) — *ABC: A Big CAD Model Dataset For Geometric Deep Learning* (CVPR)
- Yarotsky (2017) — *Geometric features for voxel-based surface recognition*
- Osada et al. (2002) — *Shape Distributions* (ACM TOG)
- Hunyuan3D-2: https://github.com/Tencent-Hunyuan/Hunyuan3D-2