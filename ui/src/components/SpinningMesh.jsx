import * as THREE from "three";
import { useMemo } from "react";
import { steel } from "../utils/studio";
export default function Part({
  geometry,
  matrix,
  wire = false,
  ghost = false,
}) {
  const transform = useMemo(
    () => (matrix ? new THREE.Matrix4().set(...matrix) : new THREE.Matrix4()),
    [matrix],
  );
  return (
    <mesh geometry={geometry} matrixAutoUpdate={false} matrix={transform}>
      <meshStandardMaterial
        {...steel}
        wireframe={wire}
        transparent={ghost}
        opacity={ghost ? 0.16 : 1}
        depthWrite={!ghost}
        color={wire ? "#314b68" : steel.color}
      />
    </mesh>
  );
}
