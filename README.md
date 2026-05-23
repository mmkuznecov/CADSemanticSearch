# CADFind

Semantic search over CAD models. Upload a mesh and get back visually-similar parts ranked by a fused score across physics-inspired voxel features, shape distributions, spherical harmonics, global geometry, and (optionally) a Hunyuan3D-2 neural latent.

Built against the ABC dataset (Koch et al., 2019; ~1M parametric CAD models).

<p align="center">
  <img src="figures/project_scheme.png" alt="CADFind system architecture" width="100%">
</p>

---

## Quick start

### Disk requirements

| Stage | Space needed |
|---|---|
| Downloading shards | ~70 GB (shards land in `data/shards/`) |
| During extraction | ~1 GB extra headroom (each shard is deleted after it is unpacked) |
| After extraction | ~35 GB (meshes + point clouds + index + catalogue) |
| **Minimum free space to start recommendations** | **~90-100 GB** |

The `.cache/` directory written by `huggingface_hub` is deleted automatically once the download finishes (~few hundred MB freed).

### 1 · Pull the dataset

The easiest way is with the Docker `pull` service, which runs the pull script inside the same image the API uses:

```bash
docker compose run --rm pull
```

Or run it directly in your local Python environment (requires `pip install -e .` first):

```bash
python -m scripts.pull_from_hf \
    --repo mmkuznecov/cad-search-50k \
    --dst  data
```

For private repos, pass a token:

```bash
HF_TOKEN=hf_... docker compose run --rm pull
# or locally:
python -m scripts.pull_from_hf --repo mmkuznecov/cad-search-50k --dst data --token hf_...
```

### Resuming an interrupted download / extraction

If the process is interrupted (power loss, disk full, Ctrl-C), progress is tracked in `data/.unpack_progress.json`. Re-run with `--skip-download` to skip re-downloading the shards and continue unpacking from where it stopped:

```bash
docker compose run --rm pull --skip-download
# or locally:
python -m scripts.pull_from_hf --repo mmkuznecov/cad-search-50k --dst data --skip-download
```

The script will report how many shards were already completed and extract only the remainder.

If you ran out of disk space during extraction, free up space first, then re-run with `--skip-download`. The partially-extracted shard that failed will be retried from the beginning (its files may be incomplete), but all previously completed shards are skipped.

### 2 · Start the stack

```bash
docker compose up
```

Open **http://localhost:8080** for the UI, or **http://localhost:8000/docs** for the API.

That is the entire setup. The HF repo ships with pre-built FAISS indices, the catalogue database, meshes, and point clouds — nothing else to build.

---

## Building from raw ABC data

Only needed if you want to index your own ABC chunks or a custom dataset.

```bash
# 1. Download ABC chunks
python -m scripts.download_abc --formats obj feat --chunks 0 1 2

# 2. Extract + normalise + write catalogue
python -m dataset.processor --raw data/raw --processed data/processed \
    --db data/catalogue.db --workers 8

# 3. Build FAISS indices
python -m scripts.build_index \
    --embedders yarotsky minkowski shape_dist global_geom \
    --workers -1 --batch-size 256

# 4. (Optional) Pre-compute /align point clouds for sub-second alignment
python -m scripts.build_pointclouds --workers -1 --n-points 4096

# 5. Run the API
uvicorn api.main:app --reload --port 8000

# 6. Run the UI (separate terminal)
cd ui && npm run dev
```

---

## Repository layout

```
cad-search/
  common/                       Shared utilities consumed by every other package.
    __init__.py                 Auto-imports all five submodules below.
    mesh_io.py                  load_mesh, load_mesh_from_bytes, load_mesh_from_buffer.
    normalize.py                unit_sphere, unit_bbox, for_display.
    surface.py                  sample_points, sample_points_with_normals, sample_fps.
    db.py                       ModelRow, catalogue() ctx mgr, get_model, get_mesh_path,
                                list_indexable_models.
    parallel.py                 chunked, ensure_path, run_chunks (joblib + tqdm).

  api/
    __init__.py                 Exports `app`.
    main.py                     FastAPI: /search/upload, /model/{id}, /model/{id}/mesh,
                                /health, /features/voxelize[_by_id], /align, /feedback.

  dataset/
    __init__.py                 Exports DatasetProcessor, ModelRecord, Catalogue.
    processor.py                ABC archive extraction, mesh normalisation, SQLite
                                catalogue ingest. Multiprocess worker pool, sharded
                                output dirs, WAL-mode SQLite, batched commits.

  embedders/
    __init__.py                 Eagerly imports physics + hunyuan3d so EmbedderRegistry
                                is populated by `import embedders`.
    base.py                     BaseEmbedder ABC, EmbedderRegistry, FusedEmbedder.
    physics.py                  MinkowskiFunctionalEmbedder, ShapeDistributionEmbedder,
                                SphericalHarmonicsEmbedder, GlobalGeometricEmbedder,
                                YarotskyEmbedder, plus the per-voxel feature grid
                                used by /features/voxelize. Numba JIT kernels.
    hunyuan3d.py                Wraps Hunyuan3D-2 ShapeVAE encoder as an embedder.
                                Degrades to zeros if hy3dgen is not installed.
    registration.py             PCA coarse-align + trimmed point-to-point ICP, with
                                an optional cached-point-cloud fast path.

  indexer/
    __init__.py                 Exports CADIndex, IndexBuilder, SearchResult.
    faiss_index.py              One FAISS IndexFlatIP per embedder; cosine similarity
                                via L2-normalisation at write+query time. Fused
                                multi-index re-ranking with per-embedder weights.

  scripts/
    __init__.py                 (empty)
    pull_from_hf.py             Download + unpack the pre-built dataset from HF Hub.
                                Resumes interrupted runs via .unpack_progress.json.
    download_abc.py             Resumable HTTP downloader for raw ABC chunk archives.
    build_index.py              Embed all catalogued meshes, write FAISS files.
    build_pointclouds.py        Pre-compute FPS point clouds for /align target side.
    visualize_embeddings.py     PCA + UMAP scatter plots, one per embedder.
    export_pointcloud_pca.py    Single-mesh PCA-RGB point cloud + standalone HTML.
    pack_and_upload_hf.py       Pack processed data into WebDataset shards and
                                push to a HF Hub dataset repo.

  ui/
    index.html
    package.json
    vite.config.js              Proxies /search, /model, /features, /align, /feedback,
                                /health to the FastAPI dev server.
    src/
      App.jsx                   ~350-line composition root. State + callbacks + tree.
      main.jsx                  React entry; imports styles.css.
      styles.css                Externalised stylesheet (was inline in App.jsx).
      constants.js              API_BASE, EMBEDDERS, FEATURE_CHANNELS, CHANNEL_LABELS,
                                CHANNEL_HELP, FEAT_RES_OPTIONS, DISPLAY_MAX_DIM.
      hooks/
        useLocalMesh.js         Uploaded File -> BufferGeometry.
        useRemoteMesh.js        URL -> BufferGeometry with AbortController + GPU
                                resource disposal on URL change.
        useFeatureData.js       Unified hook for /features/voxelize and
                                /features/voxelize_by_id.
      components/
        ErrorBoundary.jsx       Catches THREE crashes inside <Canvas> trees.
        MeshCanvas.jsx          <Canvas> + lighting rig + orbit + sync, single
                                component replacing five inline duplicates.
        EmptyCanvas.jsx         Centered placeholder for empty viewer panes.
        CameraSync.jsx          Bridges OrbitControls to a shared {position, target,
                                zoom} object across split viewers.
        SpinningMesh.jsx        Single mesh, optional spin + raw 4x4 matrix.
        VoxelGrid.jsx           Instanced mesh of voxel cubes coloured by channel.
        FeatureMapView.jsx      MeshCanvas + VoxelGrid + FeatureLegend composition.
        FeatureLegend.jsx       Gradient colour key.
        FeatureControls.jsx     Channel buttons + resolution selector + help text.
        ResultCard.jsx          Search result with spinning thumbnail.
        SplitMeshViewer.jsx     Two synchronised MeshCanvas panes.
        SplitFeatureViewer.jsx  Two synchronised FeatureMapView panes.

  figures/
    project_scheme.png          System architecture diagram (shown above).

  pyproject.toml
  .gitignore
  README.md
```

---

## How the pieces fit together

The architecture diagram above shows the full pipeline at a glance: meshes flow from the ABC archive through the dataset processor into the sharded mesh store and catalogue DB; each registered embedder produces a vector for every mesh, which lands in its own FAISS index; at query time the React UI uploads a mesh, the API embeds it with the same pipeline and runs fused FAISS search across all per-embedder indices, returning ranked hits with optional rigid alignment.

A query flows through the system end-to-end:

```
User drags STL/PLY  ->  ui/meshLoader.parseGeometry            (centre + scale 1.8)
                  ->  POST /search/upload                       (multipart upload)
                  ->  common.mesh_io.load_mesh_from_bytes
                  ->  common.normalize.unit_sphere
                  ->  EmbedderRegistry.get("fused").embed(mesh) (per-embedder vec)
                  ->  CADIndex.search_fused(queries, k)         (cosine via FAISS IP)
                  ->  catalogue lookup (n_vertices, mesh_path)  (common.db)
                  ->  SearchResponse JSON
                  ->  React ResultCard cards
                  ->  click -> /model/{id}/mesh + /align
                  ->  4x4 matrix applied to query BufferGeometry
```

Three coordinate frames matter, all in `common/normalize.py`:

| Function      | Centring        | Scale                              | Used for                                        |
|---------------|-----------------|------------------------------------|------------------------------------------------|
| `unit_sphere` | vertex centroid | `max(‖v‖) = 1`                    | FAISS query embeddings; whole-mesh embedders.  |
| `unit_bbox`   | bbox centre     | `longest_edge → 2*margin` (m=0.9) | Voxel feature grids (Yarotsky, /features/…).  |
| `for_display` | bbox centre     | `longest_edge → 1.8`              | Anything the client renders or transforms.     |

The third frame matches THREE.js `BufferGeometry.center() + .scale(1.8 / maxDim)` exactly (bbox-based, not vertex-mean-based). This is what makes `/align` matrices work: server and client agree on the input frame to within floating-point error, so the returned matrix can be applied directly to the client-side `BufferGeometry` with no compensating transform.

---

## Embedders

All embedders implement `BaseEmbedder` and register themselves via `@EmbedderRegistry.register` at module import time. Importing `embedders` populates the registry.

### `global_geom` (`GlobalGeometricEmbedder`)

Dim = 16. Cheap closed-form features: surface area, volume (if watertight), volume/area^1.5 (compactness), three sorted bbox extents normalised by bounding-box diagonal, Euler number, three normalised principal-axis variances, two consecutive eigenvalue ratios, log of vertex/face counts, watertightness flag, sphericity. No sampling, no voxelisation. Fast enough to embed millions of meshes in minutes.

### `shape_dist` (`ShapeDistributionEmbedder`)

Dim = `4 * n_bins` (default 256). Implements Osada et al. (2002) Shape Distributions: histograms of D1 (point-to-centroid distance), D2 (point-to-point distance), D3 (sqrt of triangle area between three random points), A3 (angle at one corner of a random triangle). Bins are histogrammed with fixed ranges and L1-normalised so a `len(values)==0` mesh contributes a zero vector instead of a NaN one.

### `minkowski` (`MinkowskiFunctionalEmbedder`)

Dim = `7 * len(resolutions)` (default 28). For each resolution in `(4, 8, 16, 32)`, voxelises with `trimesh.voxelized(pitch=2/res)` and computes seven scalar Minkowski-functional-style aggregates: occupied fraction (V0), surface estimate (V1) via padded difference along each axis, corner count (V2), connected-component count via `scipy.ndimage.label` (V3), plus three normalised PCA eigenvalues of the occupied-voxel coordinates.

### `sph_harmonics` (`SphericalHarmonicsEmbedder`)

Dim = `(l_max + 1)^2` (default 49). Samples `n_samples` surface normals, projects them onto real spherical harmonics up to `l_max` via `scipy.special.sph_harm`, mean-pools across samples. Sensitive to rotation, but the normal-distribution shape is informative about how anisotropic a surface is.

### `yarotsky` (`YarotskyEmbedder`)

Dim = `7 + 7 * len(resolutions) * 5` (default 112). Multi-resolution voxel features inspired by Yarotsky (2017). Seven global scalars (total area, three normalised normal-quadform eigenvalues, total angle defect, total signed edge-angle defect, total volume element) plus, at each resolution in `(4, 8, 16)`, the five percentiles `(0, 25, 50, 75, 100)` of each of seven per-voxel channels (SA, EV0/1/2, VAD, EAD, VE). See "Voxel features" below for what those channels mean.

### `hunyuan3d` (`Hunyuan3DEmbedder`)

Dim = ShapeVAE latent dim (probed at load, typically 512). Samples 4096 surface points with normals, normalises to unit sphere, feeds the `(1, 6, 4096)` point cloud through the Hunyuan3D-2 ShapeVAE encoder, takes the posterior mean and mean-pools over latent tokens. Requires installing `hy3dgen` from source (see "Optional: Hunyuan3D"). Without it, returns zeros and the rest of the system keeps working.

### `fused` (`FusedEmbedder`)

Concatenates L2-normalised outputs from any subset of the above, with optional per-embedder weights. The API exposes this via the `embedder=fused` query parameter and does the more accurate variant: search each individual index for `k*5` candidates, sum weighted scores, return the top `k`. That's better than building a single concatenated index because each per-embedder cosine stays exact instead of being diluted by other channels' magnitudes.

---

## Voxel features (Yarotsky channels)

`embedders/physics.py::compute_voxel_feature_grid(mesh, res)` produces a `(7, R, R, R)` float32 grid and a `(R, R, R)` bool occupancy mask. Mesh must be pre-normalised to `(-1, 1)^3`; the public API does this via `unit_bbox(mesh, margin=0.9)`.

| Channel | Meaning |
|---------|---------|
| `SA`  | Per-voxel surface area: total area of triangle pieces clipped into the voxel. |
| `EV0` | Smallest normalised eigenvalue of the area-weighted normal quadform. High on planar voxels. |
| `EV1` | Middle eigenvalue. High where the surface curves in two directions equally. |
| `EV2` | Largest eigenvalue. Concentrates on corners and scattered/anisotropic voxels. |
| `VAD` | Aggregated vertex angle defect (Gaussian curvature proxy). Spikes at tips. |
| `EAD` | Signed dihedral defect along edges passing through the voxel (mean curvature proxy). Positive = convex, negative = concave. |
| `VE`  | Volume element: signed enclosed volume contributed by triangle pieces in the voxel. |

Computation: each triangle is clipped against each voxel it overlaps using Sutherland-Hodgman with ping-pong buffers. Each edge with non-zero signed dihedral defect is walked through the grid, splitting at axis crossings, contributing `defect * length_in_voxel` to each cell. Both inner loops are Numba `@njit(cache=True, fastmath=True)`; persisted JIT cache means joblib workers pay zero recompile cost after the first run.

Reported speeds, ~14k-face ABC meshes:

| Configuration | Per-mesh time |
|---|---|
| sequential, pure Python kernels | 12–15 s |
| sequential, Numba JIT | 50–150 ms |
| 8-worker joblib + Numba JIT | 6–20 ms |

To disable JIT for debugging, set `NUMBA_DISABLE_JIT=1` — `@njit` becomes a no-op and the kernels run as plain Python.

---

## HTTP API

The API is a FastAPI application served by uvicorn. By default it listens on `0.0.0.0:8000` and accepts requests from any origin (`CORSMiddleware` with `allow_origins=["*"]`) — fine for local use, lock that down before exposing publicly. Interactive Swagger docs are at `http://localhost:8000/docs`, OpenAPI JSON at `/openapi.json`.

### Conventions

- **Request bodies**: all POST endpoints take `multipart/form-data` (file + form fields). There are no JSON-body endpoints — keeps the upload path uniform with FastAPI's `UploadFile`.
- **Response bodies**: JSON for everything except `GET /model/{id}/mesh`, which streams the raw mesh file with the appropriate `model/*` MIME type and an `X-Mesh-Format` header so the client can dispatch the right loader without sniffing.
- **Mesh formats accepted**: PLY, STL, OBJ. The server dispatches on filename suffix via `trimesh.load`; the suffix is what makes `BytesIO`-based loading unreliable, so uploads land in a tempfile (see `common.mesh_io.load_mesh_from_bytes`).
- **Coordinate frames** depend on the endpoint — `/search/upload` normalises with `unit_sphere`, `/features/voxelize*` with `unit_bbox`, `/align` with `for_display`. See the table in "How the pieces fit together" above.
- **Concurrency model**: FastAPI is async-capable but every endpoint here does CPU-bound numpy/Numba/FAISS work inside the request. To serve concurrent users, run uvicorn with `--workers N` (separate processes); within one process the Numba kernels release the GIL so multithreading on the C-extension side also helps. The FAISS `IndexFlatIP` itself is thread-safe for queries.
- **Auth**: none. The app is designed for a single-tenant local/internal deployment. Put it behind an authenticating reverse proxy for any other use.

### Status codes

| Code | When |
|------|------|
| `200` | Success. |
| `400` | Empty upload body (no bytes read from `file`/`source_file`/`query_file`). |
| `404` | Unknown `model_id`, no `mesh_path` row in the catalogue, or the mesh file is missing from disk. |
| `422` | Mesh could not be parsed by trimesh (corrupt file, unknown format, empty after flattening). |
| `500` | Internal failure — embedding raised, alignment raised, voxelisation raised. The exception message is included in the response `detail`. |
| `503` | No FAISS index available for the requested embedder (e.g. you queried `embedder=hunyuan3d` but didn't build that index). |

### Endpoint overview

| Method | Path | Purpose | Request body | Response |
|--------|------|---------|--------------|----------|
| `GET`  | `/health` | Service status, loaded embedders, per-index size + dim, point-cloud cache stats | — | JSON status |
| `POST` | `/search/upload` | Mesh upload → top-k similar models | `file`, `k`, `embedder` | `SearchResponse` |
| `GET`  | `/model/{model_id}` | Catalogue metadata (vertex/face counts, area, volume, watertight flag) | path param | `ModelInfo` |
| `GET`  | `/model/{model_id}/mesh` | Stream the raw mesh file from disk | path param | mesh bytes (`model/*`) |
| `POST` | `/features/voxelize` | Per-voxel Yarotsky feature grid from an uploaded mesh | `file`, `resolution` | feature dict |
| `POST` | `/features/voxelize_by_id` | Same as above but for a catalogue model | `model_id`, `resolution` | feature dict |
| `POST` | `/align` | Rigid alignment of an uploaded source onto a catalogue target | `source_file`, `target_model_id`, `rotation_only`, `n_points`, `trimmed_ratio` | alignment result |
| `POST` | `/feedback` | Save a comparison feedback entry (mesh + JSON metadata) | `query_file`, `metadata` | save receipt |
| `GET`  | `/feedback` | List the N most recent feedback entries | `limit` (query) | `{count, entries}` |

### `GET /health`

Returns service status, loaded embedder names, per-index size/dim from `CADIndex.stats()`, and a count of cached point clouds under `POINTCLOUDS_DIR`. Cheap; safe to poll.

```json
{
  "status": "ok",
  "embedders": ["global_geom", "shape_dist", "minkowski", "sph_harmonics", "yarotsky"],
  "indices": {
    "global_geom":  {"n_vectors": 50000, "dim": 16},
    "shape_dist":   {"n_vectors": 50000, "dim": 256},
    "minkowski":    {"n_vectors": 50000, "dim": 28},
    "sph_harmonics":{"n_vectors": 50000, "dim": 49},
    "yarotsky":     {"n_vectors": 50000, "dim": 112}
  },
  "pointclouds": {
    "dir": "/app/data/processed/pointclouds",
    "exists": true,
    "n_cached": 50000
  }
}
```

### `POST /search/upload`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `file` | upload | — required | PLY / STL / OBJ. Loaded via tempfile + trimesh, flattened if it's a Scene. |
| `k` | int | `DEFAULT_K` (20) | Number of results to return. |
| `embedder` | str | `"fused"` | One of `EmbedderRegistry.list()` or the literal `"fused"`. |

Pipeline: parse → `unit_sphere` → embed → FAISS search → catalogue lookup. For `embedder=fused`, each registered embedder produces a vector independently, each FAISS index is queried for `k*5` candidates, scores are summed (per-embedder weights default to 1), and the top `k` distinct `model_id`s are returned. This is more accurate than building a single concatenated index because each per-embedder cosine stays exact instead of being diluted by the other channels' magnitudes.

Response:
```json
{
  "query_model_id": null,
  "results": [
    {"model_id": "00000014", "name": "00000014", "score": 0.8421,
     "n_vertices": 12384, "n_faces": 24768,
     "mesh_url": "/model/00000014/mesh"}
  ],
  "embedder_used": "fused:global_geom+shape_dist+minkowski+sph_harmonics+yarotsky",
  "n_results": 20
}
```

`score` is cosine similarity in `[-1, 1]`, rounded to 4 decimals — `IndexFlatIP` with L2-normalised vectors at write+query time.

### `GET /model/{model_id}`

Catalogue metadata for one model. 404 if the id isn't in the `models` table.

```json
{
  "model_id": "00000014",
  "name": "00000014",
  "n_vertices": 12384,
  "n_faces": 24768,
  "surface_area": 12.43,
  "volume": 1.07,
  "is_watertight": true
}
```

### `GET /model/{model_id}/mesh`

Streams the mesh file from `PROCESSED_DIR/{mesh_path}`. The `mesh_path` column in the catalogue is relative — sharded by the first two characters of `model_id` (e.g. `meshes/00/00000014.ply`).

Response headers:

| Header | Example | Notes |
|--------|---------|-------|
| `Content-Type` | `model/ply` | Picked from extension. Falls back to `application/octet-stream`. |
| `Content-Disposition` | `attachment; filename="00000014.ply"` | FastAPI default for `FileResponse`. |
| `X-Mesh-Format` | `ply` | Custom — UI dispatches on this rather than sniffing bytes. |

### `POST /features/voxelize`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `file` | upload | — required | PLY / STL / OBJ. |
| `resolution` | int | 16 | Clamped to `[4, 32]`. |

Internally normalises with `unit_bbox(margin=0.9)`, then runs `compute_voxel_feature_grid` (the Numba-JIT'd Sutherland-Hodgman clip + per-edge rasterisation described in "Voxel features"). Returns a sparse representation suitable for direct rendering by `<VoxelGrid>`:

```json
{
  "resolution": 16,
  "n_voxels": 1742,
  "channels": ["SA", "EV0", "EV1", "EV2", "VAD", "EAD", "VE"],
  "positions": [0, 0, 0, 0, 0, 1],
  "features": {"SA": [0.0123, 0.0456], "EV0": [0.31, 0.22]},
  "bbox_scale": 0.243
}
```

`positions` is a flat int array of length `3 * n_voxels` (xyz triples in `[0, resolution)`). `features` has one entry per channel, each a float array of length `n_voxels` in the same order as `positions`. `bbox_scale` is the longest bbox edge of the pre-normalisation mesh in original units — the client multiplies by this to recover real-world scale if needed.

### `POST /features/voxelize_by_id`

Same response shape, takes `model_id` instead of `file`. Adds a `model_id` field to the response. Useful for inspecting catalogue meshes without round-tripping the mesh bytes through the browser.

### `POST /align`

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `source_file` | upload | — required | The query mesh. |
| `target_model_id` | str | — required | Catalogue id to align onto. |
| `rotation_only` | bool | `False` | If true, translation is set so rotation pivots around the source's vertex centroid (the source stays put in world space, only its orientation changes). |
| `n_points` | int | 4096 | FPS sample size per side. |
| `trimmed_ratio` | float | 0.8 | ICP correspondence keep ratio (1.0 = full ICP, no trimming). |

Both meshes are first normalised through `for_display` so the returned matrix applies directly to the client-side `BufferGeometry`. Pipeline:

1. FPS-sample both sides (skipped on the target side if a cached `.npy` exists in `POINTCLOUDS_DIR`).
2. Build 4 PCA-flip candidates with `det(R) = +1` (never reflect), pick the one with smallest nearest-neighbour RMS to target.
3. Trimmed point-to-point ICP refinement (max 80 iters, tol `1e-7`).
4. Compose source→target affine into a 4×4 matrix.

```json
{
  "matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  "rms_initial": 0.34,
  "rms_pca": 0.09,
  "rms_final": 0.012,
  "pca_signs": [1, -1, -1],
  "iterations": 14,
  "n_points": 4096,
  "target_cached": true,
  "source_cached": false
}
```

`matrix` is row-major, ready to feed into `THREE.Matrix4.fromArray()`. The RMS triple (`initial → pca → final`) is the standard sanity check — `pca` should always be lower than `initial`, and `final` lower than `pca`. If `rms_final > 0.1` on display-scale (~1.8) meshes, the alignment likely failed and the matrix should be treated as untrusted.

### `POST /feedback`

| Field | Type | Notes |
|-------|------|-------|
| `query_file` | upload | The mesh shown in the comparison. |
| `metadata` | str | JSON string with `comment`, `comparison: {...}`, etc. Parsed loosely — if it isn't valid JSON it's stored as `{"raw": "..."}`. |

Writes `<feedback_id>.json` and `<feedback_id>_query.<ext>` to `FEEDBACK_DIR`. The JSON is enriched best-effort with `query.{n_vertices, n_faces, surface_area, is_watertight}` derived from the uploaded mesh.

```json
{
  "feedback_id": "a1b2c3d4",
  "timestamp": "2024-05-24T12:34:56.789",
  "files": {"json": "data/feedback/a1b2c3d4.json", "mesh": "data/feedback/a1b2c3d4_query.stl"}
}
```

### `GET /feedback?limit=N`

Lists the `N` most recent entries (by `mtime`, default 50), each containing `feedback_id`, `timestamp`, `comment`, `comparison`, and `query` blocks. Unreadable JSON files are silently skipped.

```json
{
  "count": 3,
  "entries": [
    {"feedback_id": "a1b2c3d4", "timestamp": "2024-05-24T12:34:56.789",
     "comment": "Top result is a clear match",
     "comparison": {"model_id": "00000014", "rank": 1, "score": 0.84},
     "query": {"n_vertices": 12384, "n_faces": 24768,
               "surface_area": 12.43, "is_watertight": true}}
  ]
}
```

---

## Frontend design notes

### `<MeshCanvas>`

One component replaces five inline `<Canvas>` blocks (drop-zone preview, result-card thumbnail, hero view, two split-compare halves, feature-map). The props are: `geometry`, optional row-major `matrix`, `spin` flag, optional `sync` props for camera mirroring, `camera`, `rig`, `controls`, `shadows`, `background`, and a `children` slot for additional scene nodes such as `<VoxelGrid>`.

Three lighting rigs, each a pre-built JSX fragment:
- `soft`: ambient + key + cool fill. Used for thumbnails and comparison panes.
- `hero`: soft + shadow-casting key (2048-res shadow map) + warm rim point light. Used for the main model view.
- `voxel`: brighter ambient, no warm rim. Used for feature-map viewers so the colour ramp reads cleanly.

### Camera sync without echo loops

Split viewers share a `{position, target, zoom}` state. `<CameraSync>` is mounted in both canvases, listens to `OrbitControls.change` to push its own camera state out, and applies incoming peer state on every render. Two guards prevent ping-pong: an `applyingRef` flag set true during the apply pass and cleared on the next microtask (so the synthetic `change` event from `controls.update()` is ignored), and a same-view comparison (`distanceToSquared < 1e-10`) that short-circuits applies that wouldn't actually move anything.

### `useFeatureData` collapses two near-identical effects

The original `App.jsx` had two ~30-line `useEffect` blocks: one POSTing the uploaded file to `/features/voxelize`, one POSTing `model_id` to `/features/voxelize_by_id`. They differed only in endpoint + form field. The unified hook takes `{ file, modelId, resolution, enabled }` and picks the endpoint from whichever of `file`/`modelId` is non-null. The `enabled` flag gates the request without forcing the consumer to unmount.

---

## `common/` API surface

### `common.mesh_io`
- `load_mesh(path, *, process=False, file_type=None) -> Trimesh | None` — flattens Scenes, rejects empty meshes.
- `load_mesh_from_bytes(data, filename, *, process=False) -> Trimesh` — for FastAPI `UploadFile`. Uses a tempfile so trimesh can dispatch on suffix (BytesIO is unreliable for STL/PLY).
- `load_mesh_from_buffer(buf, file_type) -> Trimesh | None` — pure in-memory loader for known types (used by the dataset processor).

### `common.normalize`
- `unit_sphere(mesh) -> Trimesh`
- `unit_bbox(mesh, margin=0.9) -> Trimesh`
- `for_display(mesh, target_max_dim=1.8) -> Trimesh`

### `common.surface`
- `sample_points(mesh, n=4096) -> (n, 3) float32`
- `sample_points_with_normals(mesh, n=4096, normalize=None) -> (pts, normals)`
- `sample_fps(mesh, n_points=4096, oversample=4) -> (n_points, 3) float32` — uniform oversample + farthest-point subsample (`fpsample.bucket_fps_kdline_sampling`).

### `common.db`
- `ModelRow` dataclass.
- `catalogue(db_path)` — read-only `sqlite3.Connection` context manager.
- `get_model(db_path, model_id) -> ModelRow | None`
- `get_mesh_path(db_path, model_id) -> str | None`
- `list_indexable_models(db_path) -> list[(model_id, mesh_path)]`

### `common.parallel`
- `chunked(seq, size)` — fixed-size chunks iterator.
- `ensure_path(project_root)` — worker-side `sys.path` reinsertion for spawn-based loky.
- `run_chunks(chunks, worker_fn, *worker_args, n_jobs, desc, unit, on_result)` — joblib loky runner with tqdm progress and an optional per-item callback for live counters. Workers must be top-level picklable functions.

---

## Configuration

The API reads these environment variables on startup:

| Variable | Default | Purpose |
|---|---|---|
| `PROCESSED_DIR` | `data/processed` | Where catalogued meshes live. |
| `INDEX_DIR` | `data/index` | FAISS files + per-embedder id-maps. |
| `DB_PATH` | `data/catalogue.db` | SQLite catalogue. |
| `DEFAULT_K` | `20` | Default top-k for /search/upload. |
| `USE_HUNYUAN` | `0` | Set to `1` to load the neural embedder. |
| `POINTCLOUDS_DIR` | `data/processed/pointclouds` | Pre-computed /align target clouds. |
| `FEEDBACK_DIR` | `data/feedback` | Where /feedback writes JSON + meshes. |

The Vite dev server reads `VITE_API_PROXY` (default `http://localhost:8000`) and proxies `/search`, `/model`, `/features`, `/align`, `/feedback`, `/health` to that origin so the UI uses plain relative URLs in production builds.

---

## Data layout on disk

```
data/
  processed/
    meshes/
      00/00000014.ply                      (sharded by first 2 chars of model_id)
      01/...
    pointclouds/
      00/00000014.npy                      (4096×3 float32 FPS sample, display frame)
  index/
    yarotsky.faiss                         (one per embedder)
    yarotsky_ids.json                      (FAISS row → model_id)
    ...
  catalogue.db                             (SQLite, WAL mode)
  feedback/
    <uuid>.json
    <uuid>_query.stl
```

Sharding meshes by the first two characters of the model_id avoids huge flat directories (ABC has up to 1M models; 256 shards × ~4k each is manageable on every filesystem). The pointclouds cache uses the same sharding so a model_id maps to its cached cloud by a string prefix.

When building from raw ABC data, `data/raw/` also appears:
```
data/
  raw/
    obj/   abc_chunk_0000_obj_v00.7z, ...
    feat/  abc_chunk_0000_feat_v00.7z, ...
```

---

## Local development (dev overlay)

Hot-reload for both the API and the UI:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up
```

The UI is served by Vite at **http://localhost:5173**. The API stays on **http://localhost:8000** with `--reload` enabled. Source directories are bind-mounted so edits take effect without rebuilding images.

Install locally (outside Docker):

```bash
pip install -e .              # core deps (includes huggingface_hub)
pip install -e .[viz]         # adds matplotlib + umap-learn
pip install -e .[neural]      # adds torch (Hunyuan3D requires hy3dgen separately)
cd ui && npm install
```

Inspect embeddings:

```bash
python -m scripts.visualize_embeddings \
    --embedders yarotsky minkowski --limit 1000 --out figs/
```

Per-mesh PCA-RGB point-cloud HTML viewer:

```bash
python -m scripts.export_pointcloud_pca \
    --mesh data/processed/meshes/00/00000014.ply \
    --out  out/pca_00000014.html
```

---

## Optional: Hunyuan3D

The neural embedder wraps the Hunyuan3D-2 ShapeVAE. It is genuinely optional: `embedders/hunyuan3d.py` keeps a try/except around the `hy3dgen` import and returns zeros from `embed()` if loading fails, so the rest of the system stays operational. To enable it:

```bash
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2 vendor/Hunyuan3D-2
cd vendor/Hunyuan3D-2
pip install -r requirements.txt
pip install -e .
cd ../..
huggingface-cli download tencent/Hunyuan3D-2 \
    --include "hunyuan3d-dit-v2-0/*" --local-dir ./data/hunyuan3d
USE_HUNYUAN=1 uvicorn api.main:app --port 8000
```

The latent dim is probed at load time (a forward pass on a dummy `(1, 6, 4096)` tensor) so the embedder reports the actual dim of whichever checkpoint is installed.

---

## Adding a new embedder

```python
# embedders/my_embedder.py
import numpy as np
import trimesh

from common.surface import sample_points
from .base import BaseEmbedder, EmbedderRegistry


@EmbedderRegistry.register
class MyEmbedder(BaseEmbedder):
    name = "my_embedder"
    dim  = 128

    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        pts = sample_points(mesh, 4096)
        # ... compute a 128-d float32 representation ...
        return np.zeros(self.dim, dtype=np.float32)
```

Then add a side-effect import to `embedders/__init__.py`:

```python
from . import my_embedder  # noqa: F401
```

After that, `EmbedderRegistry.get("my_embedder")` works everywhere, `scripts/build_index.py --embedders my_embedder ...` builds an index, and the `embedder=my_embedder` query parameter on `/search/upload` uses it. The fused search will include it automatically if a built index exists.

---

## Refactor changelog

Documented here because half the design decisions only make sense in contrast to what came before.

**New `common/` package.** The old code had eight inline copies of the trimesh-load / Scene-flatten / validity-check dance, five reinvented normalisations, surface-sampling-with-normals duplicated in four places, joblib parallel scaffolding copy-pasted between two scripts, and `sqlite3.connect`/`execute`/`fetchone`/`close` boilerplate in five API handlers. All consolidated.

**Eager embedder registration.** `embedders/__init__.py` now imports `physics` and `hunyuan3d` at package load, so `import embedders` populates the registry. The `# noqa: F401 -- registers on import` lines scattered across every script and the API are gone. `registration` is deliberately not auto-imported (pulls scipy.cKDTree + fpsample, not needed for embedding-only flows).

**`api/main.py` is ~80 lines shorter.** All four "load mesh / normalise / look up by id" helpers collapsed into `common.mesh_io` + `common.normalize` + `common.db`.

**React: five `<Canvas>` blocks collapsed into one `<MeshCanvas>`.** Three lighting presets, an optional `children` slot for the voxel grid, optional camera sync, optional row-major 4x4. Saves ~150 LOC across the UI.

**`useFeatureData`.** One hook replaces two near-identical fetch effects; `App.jsx` shrinks from ~1100 lines to ~350.

**External `styles.css`.** The ~250-line inline `<style>` block lifted out of `App.jsx` so it stops dirtying React diffs.

---

## References

- Koch, S. et al. (2019). *ABC: A Big CAD Model Dataset For Geometric Deep Learning.* CVPR.
- Yarotsky, D. (2017). *Geometric features for voxel-based surface recognition.*
- Osada, R., Funkhouser, T., Chazelle, B., & Dobkin, D. (2002). *Shape distributions.* ACM TOG.
- Hunyuan3D-2: https://github.com/Tencent-Hunyuan/Hunyuan3D-2