// Single source of truth for loading meshes into a normalised
// BufferGeometry. Used by useLocalMesh (uploaded files) and
// useRemoteMesh (catalogue model fetches).
//
// The normalisation MUST match server-side common.normalize.for_display
// so that /align matrices apply cleanly to the geometry.
//
import * as THREE from "three";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";

import { DISPLAY_MAX_DIM } from "../constants";

/** Build the right loader instance for a given format string. */
function makeLoader(format) {
  switch (format) {
    case "ply": return new PLYLoader();
    case "stl": return new STLLoader();
    default:    return new STLLoader();
  }
}

/**
 * Parse a raw ArrayBuffer into a normalised BufferGeometry.
 *
 *  1. Decode with the appropriate loader.
 *  2. Compute vertex normals (most STL/PLYs ship without them).
 *  3. .center() — translate so bbox centre sits at the origin.
 *     IMPORTANT: this uses BBOX center, matching common.normalize.for_display.
 *  4. Uniform scale so the longest bbox edge = DISPLAY_MAX_DIM.
 *
 * Returns the same geometry, mutated.
 */
export function parseGeometry(buffer, format /* "stl" | "ply" */) {
  const loader = makeLoader(format);
  const geo = loader.parse(buffer);
  geo.computeVertexNormals();
  geo.center();

  // bbox-based uniform scale
  geo.computeBoundingBox();
  const sz = new THREE.Vector3();
  geo.boundingBox.getSize(sz);
  const maxDim = Math.max(sz.x, sz.y, sz.z);
  if (maxDim > 0) {
    const s = DISPLAY_MAX_DIM / maxDim;
    geo.scale(s, s, s);
  }
  // refresh derived caches after the scale
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/** Sniff the format from response headers or URL extension. */
function detectFormat(response, url) {
  const hdr = response?.headers?.get?.("X-Mesh-Format");
  if (hdr) return hdr.toLowerCase();
  const ctype = response?.headers?.get?.("Content-Type") || "";
  if (ctype.includes("ply")) return "ply";
  if (ctype.includes("stl")) return "stl";
  if (url) {
    const m = url.match(/\.(stl|ply|obj)(?:\?|$)/i);
    if (m) return m[1].toLowerCase();
  }
  return "stl";
}

/** Fetch from URL, parse, normalise. */
export async function loadGeometryFromUrl(url, { signal } = {}) {
  const resp = await fetch(url, { signal });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
  const fmt = detectFormat(resp, url);
  const buf = await resp.arrayBuffer();
  return parseGeometry(buf, fmt);
}

/** Parse, normalise an in-memory uploaded File. */
export function loadGeometryFromFile(file) {
  return new Promise((resolve, reject) => {
    const ext = (file.name.split(".").pop() || "stl").toLowerCase();
    const reader = new FileReader();
    reader.onload = (e) => {
      try { resolve(parseGeometry(e.target.result, ext)); }
      catch (err) { reject(err); }
    };
    reader.onerror = () => reject(new Error("FileReader failed"));
    reader.readAsArrayBuffer(file);
  });
}
