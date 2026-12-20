import * as THREE from "three";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import {
  mergeGeometries,
  toCreasedNormals,
} from "three/addons/utils/BufferGeometryUtils.js";
import { API_BASE, DISPLAY_MAX_DIM } from "../constants";

function readObj(buffer) {
  const root = new OBJLoader().parse(new TextDecoder().decode(buffer));
  root.updateMatrixWorld(true);
  const parts = [];
  root.traverse((obj) => {
    if (!obj.isMesh) return;
    const g = obj.geometry.index ? obj.geometry.toNonIndexed() : obj.geometry;
    const part = new THREE.BufferGeometry();
    part.setAttribute("position", g.getAttribute("position").clone());
    parts.push(part.applyMatrix4(obj.matrixWorld));
  });
  if (!parts.length) throw Error("OBJ не содержит поверхностей");
  return mergeGeometries(parts);
}

export function parseGeometry(buffer, format) {
  let g;
  if (format === "ply") g = new PLYLoader().parse(buffer);
  else if (format === "stl") g = new STLLoader().parse(buffer);
  else if (format === "obj") g = readObj(buffer);
  else throw Error("Неизвестный формат модели");
  if (!g.attributes.position?.count) throw Error("Пустая модель");
  g.center();
  g.computeBoundingBox();
  const size = g.boundingBox.getSize(new THREE.Vector3());
  const max = Math.max(...size.toArray());
  if (!Number.isFinite(max) || max <= 0) throw Error("Некорректная геометрия");
  g.scale(...Array(3).fill(DISPLAY_MAX_DIM / max));
  if (g.attributes.position.count < 90000) g = toCreasedNormals(g, Math.PI / 5);
  else g.computeVertexNormals();
  g.computeBoundingSphere();
  return g;
}

export async function loadGeometryFromUrl(url, { signal } = {}) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw Error("Не удалось загрузить модель");
  const type =
    response.headers.get("X-Mesh-Format") ||
    response.headers.get("Content-Type")?.match(/ply|stl|obj/i)?.[0] ||
    url.split(".").pop();
  return parseGeometry(await response.arrayBuffer(), type.toLowerCase());
}

export async function loadGeometryFromFile(file, signal) {
  const ext = file.name.split(".").pop().toLowerCase();
  if (["stp", "step", "igs", "iges"].includes(ext)) {
    const body = new FormData();
    body.append("file", file);
    const resp = await fetch(API_BASE + "/features/preview", {
      method: "POST",
      body,
      signal,
    });
    if (!resp.ok) throw Error((await resp.json()).detail);
    return parseGeometry(await resp.arrayBuffer(), "ply");
  }
  const buf = await file.arrayBuffer();
  signal.throwIfAborted();
  return parseGeometry(buf, ext);
}
