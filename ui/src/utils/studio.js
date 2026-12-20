import * as T from "three";

// A local studio reflection map with broad overhead panels and two soft boxes.
function reflectionMap() {
  const w = 256,
    h = 128,
    pixels = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const u = x / w,
        v = y / h;
      const panel = (a, b, s, t) =>
        Math.exp(-(((u - a) / s) ** 4 + ((v - b) / t) ** 4));
      const l =
        0.045 +
        0.4 * v +
        1.9 * panel(0.48, 0.77, 0.095, 0.18) +
        3 * panel(0.78, 0.57, 0.036, 0.26) +
        1.8 * panel(0.1, 0.65, 0.065, 0.25) +
        0.92 * panel(0.27, 0.23, 0.24, 0.035);
      pixels.set([l * 0.88, l * 0.95, l * 1.08, 1], 4 * (y * w + x));
    }
  const t = new T.DataTexture(pixels, w, h, T.RGBAFormat, T.FloatType);
  t.mapping = T.EquirectangularReflectionMapping;
  t.needsUpdate = true;
  return t;
}
export const environment = reflectionMap();
export const steel = {
  color: "#9caec6",
  metalness: 0.62,
  roughness: 0.31,
  side: T.DoubleSide,
  envMap: environment,
  envMapIntensity: 1.14,
};
export const camera = { position: [1.65, -2.3, 2.05], up: [0, 0, 1], fov: 37 };

let renderer;
const previews = new Map();
export function thumbnail(id, geometry) {
  if (previews.has(id)) return previews.get(id);
  if (!renderer) {
    renderer = new T.WebGLRenderer({ alpha: true, antialias: true });
    renderer.setSize(240, 180);
    renderer.toneMapping = T.ACESFilmicToneMapping;
  }
  const scene = new T.Scene();
  const cam = new T.PerspectiveCamera(37, 4 / 3, 0.01, 100);
  cam.up.set(...camera.up);
  cam.position.set(...camera.position);
  cam.lookAt(0, 0, 0);
  const mat = new T.MeshStandardMaterial(steel);
  scene.add(new T.Mesh(geometry, mat));
  const key = new T.DirectionalLight("white", 2.6);
  key.position.set(-3, -4, 7);
  scene.add(key, new T.HemisphereLight(0xffffff, 0xbacbe8, 1.2));
  renderer.render(scene, cam);
  const url = renderer.domElement.toDataURL();
  mat.dispose();
  if (previews.size > 120) previews.delete(previews.keys().next().value);
  previews.set(id, url);
  return url;
}
export function cached(id) {
  return previews.get(id);
}
