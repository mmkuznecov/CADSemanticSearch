import { useMemo, useRef, useEffect } from "react";
import * as THREE from "three";

import { DISPLAY_MAX_DIM } from "../constants";

/**
 * Render an instanced mesh of small cubes — one per occupied voxel.
 * Cube size derives from the voxel grid resolution + DISPLAY_MAX_DIM
 * so it lines up with the underlying mesh in MeshCanvas.
 *
 * Colouring: each voxel's value in the selected channel is normalised
 * to [0, 1] then mapped through an HSL ramp (blue → cyan → green →
 * yellow → red). The same gradient is shown in <FeatureLegend />.
 *
 * Props
 * ─────
 *   data     : { resolution, positions:[i0,j0,k0,...], features:{ch:[...]}, bbox_scale }
 *   channel  : string             which channel from data.features to show
 *   matrix   : number[16] | null  optional 4x4 (for compare-aligned views)
 */
export default function VoxelGrid({ data, channel, matrix = null }) {
  const meshRef = useRef();

  const { count, voxelSize, halfSize } = useMemo(() => {
    if (!data) return { count: 0, voxelSize: 0, halfSize: 0 };
    const res = data.resolution;
    const positions = data.positions;
    const cnt = (positions?.length ?? 0) / 3 | 0;
    // The voxel grid is normalised to span ±0.9 (margin in unit_bbox),
    // then displayed by the mesh's for_display scale. The two pieces
    // are independent — the grid is anchored at the mesh bbox centre
    // and the mesh has already been scaled to DISPLAY_MAX_DIM, so we
    // use DISPLAY_MAX_DIM/res as the voxel pitch for visual size match.
    const vSize = DISPLAY_MAX_DIM / res;
    return { count: cnt, voxelSize: vSize, halfSize: DISPLAY_MAX_DIM / 2 };
  }, [data]);

  // Push positions + colours into instance attributes.
  useEffect(() => {
    if (!data || !meshRef.current) return;
    const inst = meshRef.current;
    const res = data.resolution;
    const positions = data.positions;
    const values = data.features?.[channel] || [];
    if (!positions || positions.length === 0) return;

    // Find non-trivial value range for this channel.
    let vmin = Infinity, vmax = -Infinity;
    for (const v of values) {
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
    const range = vmax - vmin;
    const denom = range > 1e-12 ? range : 1;

    const dummy = new THREE.Object3D();
    const colour = new THREE.Color();
    const pitch = DISPLAY_MAX_DIM / res;

    for (let n = 0; n < count; n++) {
      const i = positions[n * 3];
      const j = positions[n * 3 + 1];
      const k = positions[n * 3 + 2];

      // voxel centre, shifted so grid spans [-halfSize, +halfSize]
      const x = -halfSize + (i + 0.5) * pitch;
      const y = -halfSize + (j + 0.5) * pitch;
      const z = -halfSize + (k + 0.5) * pitch;

      dummy.position.set(x, y, z);
      dummy.scale.setScalar(voxelSize * 0.92);
      dummy.updateMatrix();
      inst.setMatrixAt(n, dummy.matrix);

      const norm = (values[n] - vmin) / denom; // 0..1
      // Hue 240 → 0 (blue → red) makes the range read intuitively.
      const hue = (240 - 240 * norm) / 360;
      colour.setHSL(hue, 0.8, 0.55);
      inst.setColorAt(n, colour);
    }

    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
  }, [data, channel, count, voxelSize, halfSize]);

  // Apply optional alignment matrix to the whole grid.
  useEffect(() => {
    if (!meshRef.current) return;
    if (matrix && matrix.length === 16) {
      const m = new THREE.Matrix4();
      m.set(
        matrix[0],  matrix[1],  matrix[2],  matrix[3],
        matrix[4],  matrix[5],  matrix[6],  matrix[7],
        matrix[8],  matrix[9],  matrix[10], matrix[11],
        matrix[12], matrix[13], matrix[14], matrix[15],
      );
      meshRef.current.matrixAutoUpdate = false;
      meshRef.current.matrix.copy(m);
    } else {
      meshRef.current.matrixAutoUpdate = true;
      meshRef.current.matrix.identity();
    }
  }, [matrix]);

  if (!data || count === 0) return null;

  return (
    <instancedMesh
      ref={meshRef}
      args={[undefined, undefined, count]}
      castShadow={false}
      receiveShadow={false}
    >
      <boxGeometry args={[1, 1, 1]} />
      <meshStandardMaterial vertexColors metalness={0.05} roughness={0.7} />
    </instancedMesh>
  );
}
