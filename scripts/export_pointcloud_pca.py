"""
scripts/export_pointcloud_pca.py
─────────────────────────────────────────────────────────────
Export a single mesh as a point cloud coloured by per-vertex PCA→RGB
projection, and produce a small standalone HTML viewer for it.

Useful for inspecting where the alignment PCA axes "point" on a specific
model — the RGB colouring directly visualises the eigenvectors.

  python -m scripts.export_pointcloud_pca \\
      --mesh data/processed/meshes/00/00000014.ply \\
      --out  out/pca_00000014.html
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.mesh_io import load_mesh
from common.surface import sample_fps

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# PCA → RGB
# ─────────────────────────────────────────────────────────────


def pca_to_rgb(pts: np.ndarray) -> np.ndarray:
    """Project pts onto their 3 principal axes, rescale each to [0, 1], stack as RGB.

    Returns (N, 3) float32 in [0, 1].
    """
    c = pts.mean(axis=0)
    X = pts - c
    cov = (X.T @ X) / max(len(pts), 1)
    w, V = np.linalg.eigh(cov)  # ascending eigenvalues
    order = np.argsort(w)[::-1]
    V = V[:, order]  # descending principal axes
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1

    proj = X @ V  # (N, 3) in PCA frame
    p_min = proj.min(axis=0)
    p_max = proj.max(axis=0)
    spread = (p_max - p_min) + 1e-12
    rgb = (proj - p_min) / spread
    return rgb.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Tiny standalone Three.js viewer (inlined template)
# ─────────────────────────────────────────────────────────────


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  html, body {{ margin:0; height:100%; background:#0a0a0f; color:#ddd;
                font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }}
  #info {{ position:absolute; top:10px; left:14px; pointer-events:none; }}
</style>
</head>
<body>
<div id="info">{title} — {n_points} points (PCA→RGB)</div>
<script type="importmap">
{{
  "imports": {{
    "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
  }}
}}
</script>
<script type="module">
import * as THREE from "three";
import {{ OrbitControls }} from "three/addons/controls/OrbitControls.js";

const data = {payload};

const scene = new THREE.Scene();
scene.background = new THREE.Color("#0a0a0f");
const camera = new THREE.PerspectiveCamera(45, innerWidth/innerHeight, 0.01, 100);
camera.position.set(2.5, 1.8, 3.0);

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

const positions = new Float32Array(data.points.flat());
const colors    = new Float32Array(data.colors.flat());
const geo = new THREE.BufferGeometry();
geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
geo.setAttribute("color",    new THREE.BufferAttribute(colors, 3));
const mat = new THREE.PointsMaterial({{ size: 0.012, vertexColors: true }});
scene.add(new THREE.Points(geo, mat));

const axes = new THREE.AxesHelper(0.7);
scene.add(axes);

addEventListener("resize", () => {{
  camera.aspect = innerWidth/innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
}});

(function loop() {{
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}})();
</script>
</body>
</html>
"""


def write_html(out_path: Path, title: str, pts: np.ndarray, rgb: np.ndarray):
    payload = json.dumps(
        {
            "points": pts.tolist(),
            "colors": rgb.tolist(),
        }
    )
    html = _HTML_TEMPLATE.format(title=title, n_points=len(pts), payload=payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(html)
    log.info(f"Wrote {out_path} ({len(pts)} points)")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    p = argparse.ArgumentParser(description="Export PCA→RGB point cloud HTML viewer")
    p.add_argument("--mesh", required=True, help="Path to mesh file (stl/ply/obj)")
    p.add_argument("--out", required=True, help="Output HTML path")
    p.add_argument("--n-points", type=int, default=4096)
    p.add_argument("--oversample", type=int, default=4)
    p.add_argument("--title", default=None, help="Override title (default: mesh name)")
    args = p.parse_args()

    mesh_path = Path(args.mesh)
    mesh = load_mesh(mesh_path)
    if mesh is None:
        log.error(f"Failed to load mesh: {mesh_path}")
        sys.exit(1)

    pts = sample_fps(mesh, n_points=int(args.n_points), oversample=int(args.oversample))
    rgb = pca_to_rgb(pts)

    write_html(
        Path(args.out),
        title=args.title or mesh_path.stem,
        pts=pts,
        rgb=rgb,
    )


if __name__ == "__main__":
    main()
