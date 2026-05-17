import { useRef, useEffect } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

/**
 * One mesh, optionally:
 *   - auto-rotated about Y (spin)
 *   - transformed by a raw row-major 4x4 (matrix prop), used for /align
 *     results. When matrix is supplied, matrixAutoUpdate is disabled so
 *     spin and matrix don't fight each other.
 */
export default function SpinningMesh({ geometry, matrix = null, spin = false }) {
  const ref = useRef();

  // Apply alignment matrix when it changes.
  useEffect(() => {
    if (!ref.current) return;
    if (matrix && matrix.length === 16) {
      const m = new THREE.Matrix4();
      // Server returns row-major; THREE's fromArray expects column-major.
      m.set(
        matrix[0],  matrix[1],  matrix[2],  matrix[3],
        matrix[4],  matrix[5],  matrix[6],  matrix[7],
        matrix[8],  matrix[9],  matrix[10], matrix[11],
        matrix[12], matrix[13], matrix[14], matrix[15],
      );
      ref.current.matrixAutoUpdate = false;
      ref.current.matrix.copy(m);
    } else {
      ref.current.matrixAutoUpdate = true;
      ref.current.matrix.identity();
      ref.current.position.set(0, 0, 0);
      ref.current.rotation.set(0, 0, 0);
      ref.current.scale.set(1, 1, 1);
    }
  }, [matrix]);

  useFrame((_, delta) => {
    if (spin && ref.current && (!matrix || matrix.length !== 16)) {
      ref.current.rotation.y += delta * 0.4;
    }
  });

  if (!geometry) return null;

  return (
    <mesh ref={ref} geometry={geometry} castShadow receiveShadow>
      <meshStandardMaterial
        color="#c6cad4"
        metalness={0.15}
        roughness={0.55}
        flatShading={false}
      />
    </mesh>
  );
}
