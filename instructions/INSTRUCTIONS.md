# CADFind — Semantic Search for CAD Models

Upload a mesh → find similar models across the ABC dataset using physics-informed + neural embeddings.

**Live demo:** https://cadsemanticsearch.xyz

---

## Table of Contents

1. [Architecture](#architecture)
2. [Requirements](#requirements)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Dataset Download](#dataset-download)
6. [Processing Pipeline](#processing-pipeline)
7. [Building the Search Index](#building-the-search-index)
8. [Running Locally](#running-locally)
9. [Embedders](#embedders)
10. [Hunyuan3D-2 Setup](#hunyuan3d-2-setup)
11. [Production Deployment](#production-deployment)
12. [Environment Variables](#environment-variables)
13. [Troubleshooting](#troubleshooting)

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     CADFind System                      │
├──────────────┬──────────────────────┬───────────────────┤
│  Data Layer  │   Embedding Layer    │   Search Layer    │
│              │                      │                   │
│  ABC Dataset │  EmbedderRegistry    │  FAISS Index      │
│  (1M models) │  ┌────────────────┐  │  (per embedder)   │
│              │  │ global_geom    │  │                   │
│  processor   │  │ shape_dist     │  │  FusedSearch      │
│  → PLY files │  │ minkowski      │  │  (score merge)    │
│              │  │ sph_harmonics  │  └───────────────────┤
│  SQLite      │  │ hunyuan3d ★   │                      │
│  catalogue   │  └────────────────┘   FastAPI :8000      │
└──────────────┴──────────────────────┴───────────────────┘
                                              ↓
                          ┌───────────────────────────────┐
                          │   React UI  (Vite + Three.js) │
                          │   drag-and-drop mesh upload   │
                          │   3D viewer  ·  result cards  │
                          └───────────────────────────────┘
```

### Request flow

```
Browser uploads mesh
    → POST /api/search/upload
    → embed query with all available embedders
    → FAISS cosine search per embedder
    → fuse + re-rank scores
    → return top-k model IDs + metadata
    → browser fetches each mesh via GET /api/model/{id}/mesh
    → Three.js renders results
```

---

## Requirements

- Python 3.10 (faiss-gpu requires exactly 3.10)
- Node.js 18+
- CUDA GPU recommended for Hunyuan3D embedder (optional)
- ~1 GB disk for 5 chunks (50k models) · ~20 GB for full dataset

---

## Project Structure

```
CADSemanticSearch/
├── all_v00.txt               ← full ABC download URL list (100 chunks × 8 formats)
├── pyproject.toml            ← uv/pip dependencies
├── .python-version           ← pins Python 3.10 for uv
├── .gitignore
├── README.md
│
├── scripts/
│   ├── download_abc.py       ← download dataset chunks from archive.nyu.edu
│   └── build_index.py        ← embed meshes and build FAISS indices
│
├── dataset/
│   └── processor.py          ← extract .7z → normalise → PLY + SQLite catalogue
│
├── embedders/
│   ├── base.py               ← BaseEmbedder ABC + EmbedderRegistry + FusedEmbedder
│   ├── physics.py            ← Minkowski, shape distributions, SH, global geom
│   └── hunyuan3d.py          ← Hunyuan3D-2 VAE encoder (optional)
│
├── indexer/
│   └── faiss_index.py        ← FAISS index build / search / fused re-ranking
│
├── api/
│   └── main.py               ← FastAPI: /search/upload  /model/{id}/mesh  /health
│
└── ui/
    ├── index.html
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── main.jsx
        └── App.jsx
```

---

## Installation

### 1. Clone the repo

```bash
git clone https://github.com/yourname/CADSemanticSearch
cd CADSemanticSearch
```

### 2. Create Python environment

```bash
# with uv (recommended)
pip install uv
uv sync                  # GPU machine
uv sync --extra cpu      # CPU-only machine (uses faiss-cpu instead)

# OR with plain pip + venv
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Install Node dependencies

```bash
cd ui && npm install && cd ..
```

---

## Dataset Download

The ABC dataset lives at NYU's DSpace archive. `all_v00.txt` (included in this repo) contains every download URL for all 100 chunks × 8 formats.

> ⚠️ The GitHub Pages URL lists (`meta_v00.txt` etc.) are currently 404. Always use `all_v00.txt`.

### Download first 5 chunks (~925 MB, 50k models)

```bash
python scripts/download_abc.py --formats meta obj feat --end 4
```

### Options

```bash
# see what would download without downloading
python scripts/download_abc.py --formats obj feat --end 4 --dry-run

# specific chunk range
python scripts/download_abc.py --formats obj feat --start 5 --end 9

# all 100 chunks (~2 TB total)
python scripts/download_abc.py --all

# more parallel workers
python scripts/download_abc.py --formats obj feat --end 4 --workers 16
```

### Format reference

| Format | Description                               | ~Size/chunk |
|--------|-------------------------------------------|-------------|
| `obj`  | OBJ mesh + ground-truth normals ← CORE   | 150 MB      |
| `feat` | Surface patch + curve annotations ← CORE | 30 MB       |
| `meta` | YAML metadata (author, timestamps)        | 5 MB        |
| `stl2` | Merged STL meshes                         | 80 MB       |
| `step` | Parametric STEP files                     | 200 MB      |

Downloaded files land in `data/raw/{format}/`.

---

## Processing Pipeline

Converts raw `.7z` archives into normalised PLY meshes + SQLite catalogue.

```bash
python dataset/processor.py --formats obj feat
```

### What it does per model

1. Extracts `.7z` in-memory (no temp files)
2. Loads OBJ mesh with trimesh
3. Normalises to unit sphere (centre + scale)
4. Exports to `data/processed/meshes/{shard}/{model_id}.ply`
5. Parses feature YAML → `data/processed/feats/{shard}/{model_id}.json`
6. Writes record to `data/catalogue.db`

### Options

```bash
# limit worker processes (default: all CPUs)
python dataset/processor.py --formats obj --workers 8

# skip normalisation
python dataset/processor.py --formats obj --no-normalize

# save as STL instead of PLY
python dataset/processor.py --formats obj --save-format stl

# resume after interruption — already-processed models are skipped
python dataset/processor.py --formats obj feat
```

### Performance notes

- Uses multiprocessing for CPU-heavy OBJ → PLY work
- One SQLite transaction per archive (not per model)
- Processed-ID cache avoids per-file SELECT queries
- Sharded output dirs (`meshes/00/`, `meshes/01/`…) avoid large flat directories

---

## Building the Search Index

```bash
python scripts/build_index.py
```

This loads every PLY from `data/processed/`, runs all embedders, and writes FAISS indices to `data/index/`.

### Options

```bash
# smoke-test with first 200 models (~30 seconds)
python scripts/build_index.py --limit 200

# choose specific embedders
python scripts/build_index.py --embedders global_geom shape_dist minkowski

# include neural embedder (requires Hunyuan3D setup, see below)
python scripts/build_index.py --embedders global_geom shape_dist minkowski hunyuan3d

# larger batch size for faster GPU throughput
python scripts/build_index.py --batch 256
```

### Resume

Already-indexed models are skipped automatically. Safe to re-run after adding more data.

---

## Running Locally

### Start the API

```bash
source .venv/bin/activate
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

# with Hunyuan3D enabled
USE_HUNYUAN=1 uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### Start the UI dev server

```bash
cd ui && npm run dev
# → http://localhost:5173
```

### API endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/search/upload` | Upload mesh → top-k similar models |
| GET | `/model/{id}/mesh` | Serve processed PLY file |
| GET | `/model/{id}` | Model metadata (JSON) |
| GET | `/health` | Index stats + available embedders |

### Search API example

```bash
curl -X POST http://localhost:8000/search/upload \
  -F "file=@my_part.stl" \
  -F "k=20" \
  -F "embedder=fused"
```

---

## Embedders

| Name            | Type       | Dim | Rotation invariant | Notes                                      |
|-----------------|------------|-----|--------------------|--------------------------------------------|
| `global_geom`   | geometric  | 16  | ✓                  | area, volume, PCA eigenvalues, Euler char  |
| `shape_dist`    | statistical| 256 | ✓                  | D1/D2/D3/A3 histograms (Osada 2002)        |
| `minkowski`     | physics    | 28  | ✓                  | Minkowski functionals at 4 voxel scales    |
| `sph_harmonics` | geometric  | 49  | ~                  | spherical harmonic projections of normals  |
| `hunyuan3d`     | neural ★   | 512 | ~                  | Hunyuan3D-2 ShapeVAE latent space          |
| `fused`         | combined   | —   | ✓                  | L2-normalised concat, all available        |

### Adding a custom embedder

```python
# embedders/my_embedder.py
from embedders.base import BaseEmbedder, EmbedderRegistry
import numpy as np, trimesh

@EmbedderRegistry.register
class MyEmbedder(BaseEmbedder):
    name = "my_embedder"
    dim  = 64

    def embed(self, mesh: trimesh.Trimesh) -> np.ndarray:
        # your feature extraction here
        return np.zeros(self.dim, dtype=np.float32)
```

Then import it in `scripts/build_index.py`:

```python
from embedders.my_embedder import MyEmbedder  # noqa: F401
```

---

## Hunyuan3D-2 Setup

The neural embedder uses the ShapeVAE encoder from Hunyuan3D-2 to produce rich latent representations.

### Install

```bash
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2 vendor/Hunyuan3D-2
cd vendor/Hunyuan3D-2
pip install -r requirements.txt
pip install -e .
cd ../..
```

> Only shape generation is needed. Skip the texture C++ extensions (`custom_rasterizer`, `differentiable_renderer`).

### Download weights (~6 GB)

```bash
pip install huggingface-hub
huggingface-cli download tencent/Hunyuan3D-2 \
    --include "hunyuan3d-dit-v2-0/*" \
    --local-dir ./data/hunyuan3d
```

### Build index with it

```bash
python scripts/build_index.py --embedders global_geom shape_dist minkowski hunyuan3d
```

### Enable in API

```bash
USE_HUNYUAN=1 uvicorn api.main:app --port 8000
```

### GPU requirements

- Minimum 6 GB VRAM for encoding
- Falls back to zeros gracefully if CUDA unavailable or hy3dgen not installed

---

## Production Deployment

This setup runs inside a Docker container behind NAT using **Cloudflare Tunnel** — no port forwarding required.

```
Browser → Cloudflare edge → Tunnel → nginx :80 → uvicorn :8000
```

### Prerequisites

- Domain managed by Cloudflare (free plan is fine)
- `cloudflared` installed in container

### 1. Install cloudflared

```bash
curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    -o /usr/local/bin/cloudflared
chmod +x /usr/local/bin/cloudflared
```

### 2. Authenticate

```bash
cloudflared tunnel login
# opens browser → select your domain → authorize
```

### 3. Create tunnel

```bash
cloudflared tunnel create cad-search
# note the UUID printed — you'll need it

export TUNNEL_ID=<your-uuid-here>
```

### 4. Route domain

```bash
# delete any existing A/AAAA records for @ and www in Cloudflare DNS first
cloudflared tunnel route dns cad-search cadsemanticsearch.xyz
cloudflared tunnel route dns cad-search www.cadsemanticsearch.xyz
```

### 5. Write tunnel config

```bash
cat > ~/.cloudflared/config.yml << EOF
tunnel: ${TUNNEL_ID}
credentials-file: /root/.cloudflared/${TUNNEL_ID}.json
protocol: http2

ingress:
  - hostname: cadsemanticsearch.xyz
    service: http://localhost:80
  - hostname: www.cadsemanticsearch.xyz
    service: http://localhost:80
  - service: http_status:404
EOF
```

### 6. Configure nginx

```bash
rm -f /etc/nginx/sites-enabled/default

cat > /etc/nginx/sites-available/cadsemanticsearch << 'EOF'
server {
    listen 80;
    server_name cadsemanticsearch.xyz www.cadsemanticsearch.xyz;

    root /home/container/shared/CLEAN_CAD/CADSemanticSearch/ui/dist;
    index index.html;

    location / {
        try_files $uri $uri/ /index.html;
    }

    location /assets/ {
        expires 1y;
        add_header Cache-Control "public, immutable";
    }

    location /api/ {
        proxy_pass         http://127.0.0.1:8000/;
        proxy_set_header   Host $host;
        proxy_set_header   X-Real-IP $remote_addr;
        proxy_read_timeout 300;
        proxy_send_timeout 300;
        client_max_body_size 100M;
    }
}
EOF

ln -s /etc/nginx/sites-available/cadsemanticsearch /etc/nginx/sites-enabled/
nginx -t && nginx -s reload
```

### 7. Build UI for production

```bash
cd ui
# empty VITE_API_URL = use relative /api/ path via nginx proxy
echo "VITE_API_URL=" > .env.production
npm run build
cd ..
```

### 8. Run everything with supervisor

```bash
apt install -y supervisor

UVICORN_PATH=$(which uvicorn)

cat > /etc/supervisor/conf.d/cad-search.conf << EOF
[supervisord]
nodaemon=false
logfile=/var/log/supervisord.log
pidfile=/var/run/supervisord.pid

[unix_http_server]
file=/var/run/supervisor.sock

[rpcinterface:supervisor]
supervisor.rpcinterface_factory = supervisor.rpcinterface:make_main_rpcinterface

[supervisorctl]
serverurl=unix:///var/run/supervisor.sock

[program:nginx]
command=/usr/sbin/nginx -g "daemon off;"
autostart=true
autorestart=true
stdout_logfile=/var/log/nginx.log
stderr_logfile=/var/log/nginx-err.log

[program:cad-api]
command=${UVICORN_PATH} api.main:app --host 127.0.0.1 --port 8000
directory=/home/container/shared/CLEAN_CAD/CADSemanticSearch
environment=PROCESSED_DIR="data/processed",INDEX_DIR="data/index",DB_PATH="data/catalogue.db"
autostart=true
autorestart=true
stdout_logfile=/var/log/cad-api.log
stderr_logfile=/var/log/cad-api-err.log

[program:cloudflared]
command=/usr/local/bin/cloudflared tunnel --config /root/.cloudflared/config.yml run cad-search
autostart=true
autorestart=true
stdout_logfile=/var/log/cloudflared.log
stderr_logfile=/var/log/cloudflared-err.log
EOF

# stop anything running manually
nginx -s stop 2>/dev/null || true
kill $(lsof -t -i:8000) 2>/dev/null || true

# launch everything
supervisord -c /etc/supervisor/conf.d/cad-search.conf
supervisorctl status
```

Expected output:
```
cad-api       RUNNING   pid XXXXX, uptime 0:00:05
cloudflared   RUNNING   pid XXXXX, uptime 0:00:05
nginx         RUNNING   pid XXXXX, uptime 0:00:05
```

### 9. Verify

```bash
curl http://localhost/api/health
# {"status":"ok","embedders":[...],"indices":{...}}

curl https://cadsemanticsearch.xyz/api/health
# same response from outside
```

### On container restart

```bash
# add to your provider's startup script / hook
supervisord -c /etc/supervisor/conf.d/cad-search.conf
```

---

## Environment Variables

| Variable        | Default              | Description                            |
|-----------------|----------------------|----------------------------------------|
| `PROCESSED_DIR` | `data/processed`     | Where PLY meshes are stored            |
| `INDEX_DIR`     | `data/index`         | Where FAISS indices are stored         |
| `DB_PATH`       | `data/catalogue.db`  | SQLite catalogue path                  |
| `DEFAULT_K`     | `20`                 | Default number of search results       |
| `USE_HUNYUAN`   | `0`                  | Set to `1` to load Hunyuan3D-2 encoder |

---

## Day-to-day Commands

```bash
# view live API logs
supervisorctl tail -f cad-api

# restart API after code change
supervisorctl restart cad-api

# reload nginx after config change
nginx -s reload

# check all services
supervisorctl status

# view cloudflare tunnel logs
supervisorctl tail -f cloudflared

# rebuild UI after frontend changes
cd ui && npm run build && cd ..
```

---

## Troubleshooting

### `Embedder 'hunyuan3d' not found`
The embedder module was never imported so it never registered. Make sure `build_index.py` and `api/main.py` both have:
```python
from embedders.hunyuan3d import Hunyuan3DEmbedder  # noqa: F401
```

### White screen after search
Almost always a mesh format mismatch. The processor saves `.ply` files but the old UI used `STLLoader`. The updated `App.jsx` auto-detects format from the `X-Mesh-Format` response header and uses `PLYLoader` or `STLLoader` accordingly.

### `cloudflared: timeout: no recent network activity`
UDP/QUIC is blocked by the container network. Force HTTP/2:
```bash
# add to ~/.cloudflared/config.yml
protocol: http2
```

### `faiss not found`
```bash
pip install faiss-cpu      # CPU
pip install faiss-gpu==1.7.2  # GPU (Python 3.10 only)
```

### `py7zr readall() AttributeError`
Old API. Fixed in current `processor.py` — uses `extractall()` + `WriterFactory` for in-memory extraction.

### Nginx shows default welcome page
Your site config isn't enabled:
```bash
rm -f /etc/nginx/sites-enabled/default
ln -s /etc/nginx/sites-available/cadsemanticsearch /etc/nginx/sites-enabled/
nginx -s reload
```

### `systemctl` not found in container
No systemd in Docker containers. Use supervisor instead — see [Production Deployment](#production-deployment).

---

## References

- Koch et al. (2019) — [ABC: A Big CAD Model Dataset For Geometric Deep Learning](https://deep-geometry.github.io/abc-dataset/) (CVPR)
- Yarotsky (2017) — [Geometric features for voxel-based surface recognition](https://arxiv.org/abs/1701.04249)
- Osada et al. (2002) — Shape Distributions (ACM TOG)
- [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) — Tencent 3D generation model
- [Cloudflare Tunnel docs](https://developers.cloudflare.com/cloudflare-one/connections/connect-apps/)