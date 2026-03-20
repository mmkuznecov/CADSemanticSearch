"""
scripts/export_pointcloud_pca.py
────────────────────────────────────────────────────────────────────────────────
Export per-point PCA data for the interactive 3D viewer.

Each model is saved as a compact binary .bin file (raw float32).
The viewer fetches only the currently selected model — instant initial load.

Output structure:
  viz_3d/
    index.json          ← tiny manifest (model list, labels, stats)
    data/
      00000014.bin      ← binary: xyz(N*3) + raw_rgb(N*3) + pca_0(N*3) + pca_1(N*3) + pca_2(N*3)
      00000042.bin
      …
    index.html          ← self-contained viewer (Three.js from CDN)

Usage:
    python scripts/export_pointcloud_pca.py --n 6 --pts 8192
    python scripts/export_pointcloud_pca.py --n 6 --pts 8192 --serve
    python scripts/export_pointcloud_pca.py --model-ids 00000014 00000042
"""

from __future__ import annotations

import argparse
import http.server
import json
import logging
import os
import sqlite3
import struct
import sys
import threading
import webbrowser
from pathlib import Path

import numpy as np
import trimesh

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─────────────────────────────────────────────────────────────
# Geometry
# ─────────────────────────────────────────────────────────────


def local_geometry_features(mesh: trimesh.Trimesh, n_pts: int, k: int = 24):
    from sklearn.neighbors import NearestNeighbors

    pts, face_idx = trimesh.sample.sample_surface(mesh, n_pts)
    pts = pts.astype(np.float32)
    normals = mesh.face_normals[face_idx].astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8

    pts -= pts.mean(axis=0)
    pts /= np.max(np.linalg.norm(pts, axis=1)) + 1e-8

    dists, indices = (
        NearestNeighbors(n_neighbors=k, algorithm="kd_tree").fit(pts).kneighbors(pts)
    )

    feats = np.zeros((n_pts, 12), np.float32)
    feats[:, :3] = pts
    feats[:, 3:6] = normals

    for i in range(n_pts):
        nb = pts[indices[i]]
        nb_n = normals[indices[i]]
        centered = nb - nb.mean(axis=0)
        ev = np.abs(np.linalg.eigvalsh((centered.T @ centered) / k)) + 1e-10
        ev /= ev.sum()
        l1, l2, l3 = ev[2], ev[1], ev[0]
        feats[i, 6] = (l1 - l2) / (l1 + 1e-8)
        feats[i, 7] = (l2 - l3) / (l1 + 1e-8)
        feats[i, 8] = l3 / (l1 + 1e-8)
        feats[i, 9] = dists[i].mean()
        feats[i, 10] = np.arccos(np.clip((nb_n * normals[i]).sum(1), -1, 1)).mean()
        feats[i, 11] = k / (np.pi * dists[i].max() ** 2 + 1e-8)

    return pts, normals, feats


def pca_to_rgb(
    feats: np.ndarray, start: int = 0, brightness: float = 1.2
) -> np.ndarray:
    F = feats.astype(np.float32)
    F -= F.mean(axis=0)
    _, _, Vt = np.linalg.svd(F, full_matrices=False)
    proj = F @ Vt[: 3 * (start + 1)].T
    proj = proj[:, 3 * start : 3 * (start + 1)]
    mn, mx = proj.min(0, keepdims=True), proj.max(0, keepdims=True)
    return ((proj - mn) / (mx - mn + 1e-8) * brightness).clip(0, 1)


# ─────────────────────────────────────────────────────────────
# Binary format
# ─────────────────────────────────────────────────────────────
# Header: 4 bytes magic "PCA\x01" + 4 bytes uint32 n_points
# Then 5 consecutive float32 arrays each of shape (n_points, 3):
#   xyz, raw_rgb, pca_0, pca_1, pca_2
# Total bytes = 8 + 5 * n_points * 3 * 4

MAGIC = b"PCA\x01"


def write_bin(path: Path, xyz, raw_rgb, pca_0, pca_1, pca_2):
    n = len(xyz)
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", n))
        for arr in (xyz, raw_rgb, pca_0, pca_1, pca_2):
            f.write(arr.astype(np.float32).flatten().tobytes())


# ─────────────────────────────────────────────────────────────
# DB helpers
# ─────────────────────────────────────────────────────────────


def pick_models(db_path: Path, n: int, seed: int) -> list[dict]:
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT model_id, n_vertices, n_faces, surface_area, mesh_path "
        "FROM models WHERE mesh_path != '' AND n_faces > 100 "
        "ORDER BY n_faces DESC LIMIT 500"
    ).fetchall()
    conn.close()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(rows), min(n, len(rows)), replace=False)
    return [
        dict(
            model_id=rows[i][0],
            n_vertices=rows[i][1],
            n_faces=rows[i][2],
            surface_area=rows[i][3],
            mesh_path=rows[i][4],
        )
        for i in sorted(chosen)
    ]


def load_mesh(processed_dir: Path, mesh_path: str) -> trimesh.Trimesh | None:
    p = processed_dir / mesh_path
    if not p.exists():
        return None
    try:
        m = trimesh.load(str(p), force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(list(m.geometry.values()))
        return m if isinstance(m, trimesh.Trimesh) and len(m.faces) > 0 else None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# Export pipeline
# ─────────────────────────────────────────────────────────────


def export_all(
    records: list[dict], processed_dir: Path, outdir: Path, n_pts: int
) -> dict:
    data_dir = outdir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    manifest_objects = []

    for rec in records:
        mid = rec["model_id"]
        log.info(f"  {mid} …")
        mesh = load_mesh(processed_dir, rec["mesh_path"])
        if mesh is None:
            log.warning(f"    skip — mesh not found")
            continue

        pts, normals, feats = local_geometry_features(mesh, n_pts=n_pts)

        raw_rgb = (normals * 0.5 + 0.5).clip(0, 1).astype(np.float32)
        pca_0 = pca_to_rgb(feats, start=0).astype(np.float32)
        pca_1 = pca_to_rgb(feats, start=1).astype(np.float32)
        pca_2 = pca_to_rgb(feats, start=2).astype(np.float32)

        bin_path = data_dir / f"{mid}.bin"
        write_bin(bin_path, pts, raw_rgb, pca_0, pca_1, pca_2)

        size_kb = bin_path.stat().st_size // 1024
        log.info(f"    {len(pts)} pts → {size_kb} KB")

        manifest_objects.append(
            {
                "model_id": mid,
                "label": f"ABC-{mid}",
                "stats": f"{rec['n_faces']:,} faces · {len(pts):,} pts",
                "n_pts": len(pts),
                "n_faces": rec["n_faces"],
                "bin": f"data/{mid}.bin",
            }
        )

    return {"objects": manifest_objects}


# ─────────────────────────────────────────────────────────────
# Self-contained HTML viewer
# ─────────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CADFind · PCA Viewer</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --bg:#0a0a0f;--surface:#12121a;--surface2:#1a1a27;
  --border:#2a2a3f;--accent:#e85d26;--accent2:#f09b5a;
  --text:#e8e8f0;--muted:#6b6b8a;
  --mono:'JetBrains Mono',monospace;
  --sans:'Space Grotesk',system-ui,sans-serif;
}
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@400;600&display=swap');
html,body{height:100%;overflow:hidden;background:var(--bg);color:var(--text);font-family:var(--sans)}

/* header */
.header{padding:12px 24px;border-bottom:1px solid var(--border);
  background:var(--surface);display:flex;align-items:center;gap:14px}
.logo{font-family:var(--mono);font-size:12px;font-weight:600;
  letter-spacing:.15em;color:var(--accent);text-transform:uppercase}
.sep{flex:1}
.stat{font-size:10px;color:var(--muted);font-family:var(--mono)}
.stat b{color:var(--accent2)}

/* thumb strip */
.thumbs{display:flex;gap:8px;padding:10px 24px;overflow-x:auto;
  background:var(--surface);border-bottom:1px solid var(--border);
  scrollbar-width:thin;scrollbar-color:var(--border) transparent}
.thumb{flex:0 0 100px;cursor:pointer;border-radius:6px;
  border:2px solid var(--border);overflow:hidden;background:var(--surface2);
  transition:border-color .15s,transform .12s}
.thumb:hover{border-color:var(--accent2);transform:translateY(-2px)}
.thumb.active{border-color:var(--accent)}
.thumb canvas{width:100px;height:72px;display:block}
.thumb-lbl{padding:3px 6px;font-size:9px;font-family:var(--mono);
  color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

/* controls */
.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;
  padding:8px 24px;background:var(--surface);border-bottom:1px solid var(--border)}
.ctrl-lbl{font-size:10px;color:var(--muted);font-family:var(--mono)}
.btns{display:flex;gap:4px}
.btn{padding:4px 11px;border:1px solid var(--border);border-radius:4px;
  background:var(--surface2);color:var(--text);font-family:var(--mono);
  font-size:10px;cursor:pointer;transition:all .1s;white-space:nowrap}
.btn:hover{border-color:var(--accent2);color:var(--accent2)}
.btn.active{background:var(--accent);border-color:var(--accent);color:#fff}

/* viewers */
.viewers{display:grid;grid-template-columns:1fr 1fr;
  height:calc(100vh - 164px)}
.vwrap{position:relative;overflow:hidden}
.vwrap+.vwrap{border-left:1px solid var(--border)}
canvas.main{width:100%;height:100%;display:block;outline:none}
.vlabel{position:absolute;bottom:14px;left:50%;transform:translateX(-50%);
  background:rgba(10,10,15,.8);backdrop-filter:blur(6px);
  border:1px solid var(--border);border-radius:4px;
  padding:4px 12px;font-family:var(--mono);font-size:10px;
  color:var(--text);pointer-events:none;white-space:nowrap}
.vhint{position:absolute;top:10px;right:10px;font-size:9px;
  color:var(--muted);font-family:var(--mono);pointer-events:none}
.loading{position:absolute;inset:0;display:flex;align-items:center;
  justify-content:center;gap:10px;background:var(--bg);z-index:20}
.sp{width:20px;height:20px;border:2px solid var(--border);
  border-top-color:var(--accent);border-radius:50%;
  animation:spin .7s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.loading-txt{font-family:var(--mono);font-size:10px;color:var(--muted)}
</style>
</head>
<body>
<div class="header">
  <span class="logo">⬡ CADFind</span>
  <span class="sep"></span>
  <span class="stat" id="statTxt">Loading…</span>
</div>
<div class="thumbs" id="thumbs"></div>
<div class="controls">
  <span class="ctrl-lbl">Right view:</span>
  <div class="btns" id="modeBtns">
    <button class="btn active" data-m="pca_0">PC 0-2 Structure</button>
    <button class="btn"        data-m="pca_1">PC 3-5 Texture</button>
    <button class="btn"        data-m="pca_2">PC 6-8 Detail</button>
    <button class="btn"        data-m="raw">Normals</button>
  </div>
</div>
<div class="viewers">
  <div class="vwrap">
    <div class="loading" id="ll"><div class="sp"></div><span class="loading-txt">Loading…</span></div>
    <canvas class="main" id="lc" tabindex="0"></canvas>
    <span class="vlabel">Raw (surface normals)</span>
    <span class="vhint">drag · scroll · right-drag pan</span>
  </div>
  <div class="vwrap">
    <div class="loading" id="rl"><div class="sp"></div><span class="loading-txt">Loading…</span></div>
    <canvas class="main" id="rc" tabindex="0"></canvas>
    <span class="vlabel" id="rlabel">PC 0-2 (structure)</span>
    <span class="vhint">drag · scroll · right-drag pan</span>
  </div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
// ─── Binary loader ──────────────────────────────────────────────────────────
// Format: 4 magic + 4 uint32 n_pts + 5*(n_pts*3) float32 arrays
// Arrays: xyz, raw, pca0, pca1, pca2
async function loadBin(url) {
  const buf = await fetch(url).then(r => r.arrayBuffer());
  const view = new DataView(buf);
  const n = view.getUint32(4, true);          // little-endian
  const stride = n * 3;
  const floats = new Float32Array(buf, 8);    // skip 8-byte header
  return {
    n,
    xyz:   floats.slice(0 * stride, 1 * stride),
    raw:   floats.slice(1 * stride, 2 * stride),
    pca_0: floats.slice(2 * stride, 3 * stride),
    pca_1: floats.slice(3 * stride, 4 * stride),
    pca_2: floats.slice(4 * stride, 5 * stride),
  };
}

// ─── PCViewer ────────────────────────────────────────────────────────────────
class PCViewer {
  constructor(canvasId, loadingId) {
    this.cvs   = document.getElementById(canvasId);
    this.ldg   = document.getElementById(loadingId);
    this.pts   = null;

    this.ren = new THREE.WebGLRenderer({canvas:this.cvs, antialias:true});
    this.ren.setPixelRatio(devicePixelRatio);
    this.ren.setClearColor(0x0a0a0f);

    this.scene  = new THREE.Scene();
    this.cam    = new THREE.PerspectiveCamera(50, 1, 0.001, 100);
    this.cam.position.set(0, 0.4, 2.5);

    this.sph    = {th:0, ph:Math.PI/2.5, r:2.5};
    this.target = new THREE.Vector3();
    this._drag  = false; this._rdrag = false;
    this._ox = 0; this._oy = 0;

    this.cvs.addEventListener('mousedown', e => {
      if (e.button===0) this._drag=true;
      if (e.button===2) this._rdrag=true;
      this._ox=e.clientX; this._oy=e.clientY;
    });
    window.addEventListener('mouseup', ()=>{ this._drag=false; this._rdrag=false; });
    window.addEventListener('mousemove', e => {
      const dx=e.clientX-this._ox, dy=e.clientY-this._oy;
      this._ox=e.clientX; this._oy=e.clientY;
      if(this._drag){
        this.sph.th -= dx*0.008;
        this.sph.ph  = Math.max(0.05, Math.min(Math.PI-0.05, this.sph.ph+dy*0.008));
      }
      if(this._rdrag){
        const r=new THREE.Vector3().crossVectors(
          this.cam.position.clone().sub(this.target), new THREE.Vector3(0,1,0)).normalize();
        this.target.addScaledVector(r, -dx*0.002);
        this.target.y += dy*0.002;
      }
    });
    this.cvs.addEventListener('wheel', e=>{
      this.sph.r = Math.max(0.5, Math.min(10, this.sph.r*(1+e.deltaY*0.001)));
      e.preventDefault();
    },{passive:false});
    this.cvs.addEventListener('contextmenu', e=>e.preventDefault());
  }

  _resize(){
    const w=this.cvs.clientWidth, h=this.cvs.clientHeight;
    this.ren.setSize(w,h,false);
    this.cam.aspect=w/h; this.cam.updateProjectionMatrix();
  }

  setPoints(xyz, rgb){
    if(this.pts){ this.scene.remove(this.pts);
      this.pts.geometry.dispose(); this.pts.material.dispose(); }
    const g=new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(xyz,3));
    g.setAttribute('color',    new THREE.BufferAttribute(rgb,3));
    this.pts=new THREE.Points(g,
      new THREE.PointsMaterial({size:0.02,vertexColors:true,sizeAttenuation:true}));
    this.scene.add(this.pts);
    this.ldg.style.display='none';
  }

  updateColors(rgb){
    if(!this.pts) return;
    this.pts.geometry.setAttribute('color',new THREE.BufferAttribute(rgb,3));
    this.pts.geometry.attributes.color.needsUpdate=true;
  }

  showLoading(){ this.ldg.style.display='flex'; }

  tick(){
    const s=this.sph;
    this.cam.position.set(
      this.target.x + s.r*Math.sin(s.ph)*Math.sin(s.th),
      this.target.y + s.r*Math.cos(s.ph),
      this.target.z + s.r*Math.sin(s.ph)*Math.cos(s.th));
    this.cam.lookAt(this.target);
    this._resize();
    this.ren.render(this.scene,this.cam);
  }
}

// ─── Thumb viewer ────────────────────────────────────────────────────────────
class ThumbViewer {
  constructor(canvas){
    this.ren=new THREE.WebGLRenderer({canvas,antialias:true,alpha:true});
    this.ren.setPixelRatio(1); this.ren.setSize(100,72,false);
    this.ren.setClearColor(0x12121a);
    this.scene=new THREE.Scene();
    this.cam=new THREE.PerspectiveCamera(50,100/72,0.001,100);
    this.cam.position.set(0,0.4,2.5); this.cam.lookAt(0,0,0);
    this.pts=null; this.loaded=false;
  }
  setPoints(xyz,rgb){
    if(this.pts){this.scene.remove(this.pts);this.pts.geometry.dispose();this.pts.material.dispose();}
    const g=new THREE.BufferGeometry();
    g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(xyz),3));
    g.setAttribute('color',   new THREE.BufferAttribute(new Float32Array(rgb),3));
    this.pts=new THREE.Points(g,new THREE.PointsMaterial({size:0.03,vertexColors:true,sizeAttenuation:true}));
    this.scene.add(this.pts); this.loaded=true;
  }
  tick(){ if(this.pts) this.pts.rotation.y+=0.01; this.ren.render(this.scene,this.cam); }
}

// ─── App state ───────────────────────────────────────────────────────────────
let manifest = null;
let currentData = null;       // loaded bin data for active model
let currentMode = 'pca_0';
let thumbViewers = [];
let activeIdx = 0;

const LV = new PCViewer('lc','ll');
const RV = new PCViewer('rc','rl');

// ─── Boot ────────────────────────────────────────────────────────────────────
fetch('./index.json')
  .then(r=>r.json())
  .then(m=>{
    manifest=m;
    buildThumbs();
    selectModel(0);
    animate();
    // pre-load thumb bin data lazily
    manifest.objects.forEach((obj,i) => {
      loadBin(obj.bin).then(d => {
        thumbViewers[i].setPoints(d.xyz, d.pca_0);
      }).catch(()=>{});
    });
  })
  .catch(e=>{ document.getElementById('statTxt').textContent='Error: '+e; });

function buildThumbs(){
  const strip=document.getElementById('thumbs');
  manifest.objects.forEach((obj,i)=>{
    const div=document.createElement('div');
    div.className='thumb'+(i===0?' active':'');
    div.onclick=()=>selectModel(i);

    const c=document.createElement('canvas');
    c.width=100; c.height=72;

    const lbl=document.createElement('div');
    lbl.className='thumb-lbl'; lbl.textContent=obj.label;

    div.appendChild(c); div.appendChild(lbl);
    strip.appendChild(div);

    thumbViewers.push(new ThumbViewer(c));
  });
}

async function selectModel(idx){
  if(idx===activeIdx && currentData) return;
  activeIdx=idx;

  document.querySelectorAll('.thumb').forEach((el,i)=>
    el.classList.toggle('active',i===idx));

  LV.showLoading(); RV.showLoading();

  const obj=manifest.objects[idx];
  document.getElementById('statTxt').innerHTML=
    `<b>${obj.label}</b> &nbsp;${obj.stats}`;

  currentData = await loadBin(obj.bin);

  LV.setPoints(currentData.xyz, currentData.raw);
  applyMode(currentMode);
}

function applyMode(mode){
  currentMode=mode;
  if(!currentData) return;

  const map={pca_0:currentData.pca_0, pca_1:currentData.pca_1,
             pca_2:currentData.pca_2, raw:currentData.raw};
  RV.setPoints(currentData.xyz, map[mode]||currentData.raw);

  const labels={pca_0:'PC 0-2 (structure)',pca_1:'PC 3-5 (texture)',
                pca_2:'PC 6-8 (detail)',raw:'Surface normals'};
  document.getElementById('rlabel').textContent=labels[mode]||mode;

  document.querySelectorAll('#modeBtns .btn').forEach(b=>
    b.classList.toggle('active',b.dataset.m===mode));
}

document.querySelectorAll('#modeBtns .btn').forEach(b=>
  b.addEventListener('click',()=>applyMode(b.dataset.m)));

// ─── Render loop ─────────────────────────────────────────────────────────────
function animate(){
  requestAnimationFrame(animate);
  LV.tick(); RV.tick();
  thumbViewers.forEach(tv=>tv.tick());
}
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(description="Export 3D PCA viewer (binary format)")
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--db", type=Path, default=Path("data/catalogue.db"))
    ap.add_argument("--outdir", type=Path, default=Path("viz_3d"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--pts", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--model-ids",
        nargs="+",
        default=None,
        help="Specific model IDs instead of random",
    )
    ap.add_argument(
        "--serve", action="store_true", help="Start HTTP server and open browser"
    )
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    if not args.db.exists():
        log.error(f"DB not found: {args.db}")
        sys.exit(1)

    args.outdir.mkdir(parents=True, exist_ok=True)

    # pick models
    if args.model_ids:
        conn = sqlite3.connect(str(args.db))
        records = []
        for mid in args.model_ids:
            row = conn.execute(
                "SELECT model_id, n_vertices, n_faces, surface_area, mesh_path "
                "FROM models WHERE model_id=?",
                (mid,),
            ).fetchone()
            if row:
                records.append(
                    dict(
                        model_id=row[0],
                        n_vertices=row[1],
                        n_faces=row[2],
                        surface_area=row[3],
                        mesh_path=row[4],
                    )
                )
        conn.close()
    else:
        records = pick_models(args.db, args.n, args.seed)

    if not records:
        log.error("No models found.")
        sys.exit(1)

    log.info(f"Exporting {len(records)} models  ({args.pts} pts each) …")
    manifest = export_all(records, args.processed, args.outdir, args.pts)

    # write index.json
    idx_path = args.outdir / "index.json"
    with open(idx_path, "w") as f:
        json.dump(manifest, f, indent=2)
    log.info(f"Saved {idx_path}")

    # write HTML
    html_path = args.outdir / "index.html"
    with open(html_path, "w") as f:
        f.write(HTML)
    log.info(f"Saved {html_path}")

    # summary
    bins = list((args.outdir / "data").glob("*.bin"))
    total_mb = sum(b.stat().st_size for b in bins) / 1024 / 1024
    log.info(f"\n{'='*50}")
    log.info(f"  {len(bins)} models  ·  {total_mb:.1f} MB total")
    log.info(
        f"  Per-model: {total_mb/max(len(bins),1):.1f} MB  →  loads in ~{total_mb/len(bins)/10:.0f}s on 10Mbps"
    )
    log.info(f"\n  Open: {html_path.resolve()}")
    log.info(f"  or:   python scripts/export_pointcloud_pca.py --serve")
    log.info(f"{'='*50}")

    if args.serve:
        os.chdir(args.outdir)
        url = f"http://localhost:{args.port}"
        log.info(f"\nServing at {url}  (Ctrl+C to stop)")
        threading.Thread(
            target=lambda: (__import__("time").sleep(0.6), webbrowser.open(url)),
            daemon=True,
        ).start()
        handler = http.server.SimpleHTTPRequestHandler
        handler.log_message = lambda *a: None
        with http.server.HTTPServer(("", args.port), handler) as srv:
            srv.serve_forever()


if __name__ == "__main__":
    main()
