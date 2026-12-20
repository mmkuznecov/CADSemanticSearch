import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { MeshBVH } from "three-mesh-bvh";

// Evaluate the aligned query against triangles, independently of FPS sampling.
// Split large triangles for the colour interpolation within a bounded budget.
function deviationGeometry(query, target, matrix) {
  const transform = new THREE.Matrix4().set(...matrix);
  const input = query.index ? query.toNonIndexed() : query.clone();
  input.applyMatrix4(transform);
  const mesh = target.clone();
  const tree = new MeshBVH(mesh, { indirect: true });
  const points = input.attributes.position,
    positions = [],
    distances = [],
    hit = {};
  const maxDepth = points.count < 60000 ? 2 : 0;
  const cache = new Map();
  function append(v) {
    positions.push(v.x, v.y, v.z);
    const key = v.toArray().join(",");
    if (!cache.has(key))
      cache.set(key, tree.closestPointToPoint(v, hit).distance);
    distances.push(cache.get(key));
  }
  function triangle(a, b, c, level) {
    if (
      level &&
      Math.max(
        a.distanceToSquared(b),
        b.distanceToSquared(c),
        a.distanceToSquared(c),
      ) > 0.01
    ) {
      const ab = a.clone().lerp(b, 0.5),
        bc = b.clone().lerp(c, 0.5),
        ca = c.clone().lerp(a, 0.5);
      triangle(a, ab, ca, level - 1);
      triangle(ab, b, bc, level - 1);
      triangle(ca, bc, c, level - 1);
      triangle(ab, bc, ca, level - 1);
    } else {
      append(a);
      append(b);
      append(c);
    }
  }
  const read = (i) => new THREE.Vector3().fromBufferAttribute(points, i);
  for (let i = 0; i < points.count; i += 3)
    triangle(read(i), read(i + 1), read(i + 2), maxDepth);
  input.dispose();
  mesh.dispose();
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  g.computeVertexNormals();
  return { g, distances };
}
export default function SurfaceMap({ query, target, stats, tolerance }) {
  const { g, distances } = useMemo(
    () => deviationGeometry(query, target, stats.matrix),
    [query, target, stats],
  );
  useEffect(() => () => g.dispose(), [g]);
  const colors = useMemo(() => {
    const a = new Float32Array(distances.length * 3);
    distances.forEach((d, i) =>
      a.set(
        d <= tolerance
          ? [0.013, 0.52, 0.32]
          : d < 2 * tolerance
            ? [1, 0.53, 0.012]
            : [1, 0.035, 0.012],
        i * 3,
      ),
    );
    return a;
  }, [distances, tolerance]);
  const missing = useMemo(() => {
    const a = [];
    stats.target_distances.forEach((d, i) => {
      if (d > tolerance)
        a.push(...stats.target_samples.slice(3 * i, 3 * i + 3));
    });
    return new Float32Array(a);
  }, [stats, tolerance]);
  return (
    <>
      <mesh>
        <primitive object={g} attach="geometry">
          <bufferAttribute attach="attributes-color" args={[colors, 3]} />
        </primitive>
        <meshStandardMaterial
          vertexColors
          side={THREE.DoubleSide}
          roughness={0.52}
          metalness={0.1}
        />
      </mesh>
      {missing.length > 0 && (
        <points>
          <bufferGeometry>
            <bufferAttribute attach="attributes-position" args={[missing, 3]} />
          </bufferGeometry>
          <pointsMaterial size={0.029} color="#2861ed" toneMapped={false} />
        </points>
      )}
    </>
  );
}
