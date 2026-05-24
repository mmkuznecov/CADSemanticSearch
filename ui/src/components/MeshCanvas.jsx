import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";

import ErrorBoundary from "./ErrorBoundary";
import CameraSync from "./CameraSync";
import SpinningMesh from "./SpinningMesh";

/**
 * Standard mesh canvas: background + lighting rig + optional orbit
 * controls + optional camera sync. Drop-in for every 3D viewer in the
 * app — replaces ~5 near-identical `<Canvas>` setups.
 *
 * Props
 * ─────
 *   geometry    BufferGeometry | null   the main mesh to display
 *   matrix      number[16] | null       4x4 row-major transform (e.g. /align)
 *   spin        bool                    auto-rotate about Y
 *   sync        {sharedView,setSharedView,enabled} | null  camera sync
 *   camera      {position:[x,y,z], fov:n}
 *   rig         "soft" | "hero" | "voxel"
 *   controls    bool                    show OrbitControls
 *   shadows     bool                    enable shadow casting
 *   background  string                  canvas clear colour
 *   style       CSS object              passthrough to <Canvas>
 *   children    ReactNode               additional scene nodes
 *                                       (e.g. <VoxelGrid />)
 *
 * Rigs
 * ────
 *   soft   ambient + key + cool fill            (default, comparison/thumb)
 *   hero   soft + shadow-caster + warm rim       (main model view)
 *   voxel  brighter ambient, no rim              (feature map viewer)
 */
const RIGS = {
  soft: (
    <>
      <ambientLight intensity={0.35} />
      <directionalLight position={[8, 10, 6]} intensity={1.5} />
      <directionalLight position={[-6, -4, -4]} intensity={0.4} color="#4060ff" />
    </>
  ),
  hero: (
    <>
      <ambientLight intensity={0.3} />
      <directionalLight
        position={[8, 10, 6]}
        intensity={1.5}
        castShadow
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
      />
      <directionalLight position={[-6, -4, -4]} intensity={0.4} color="#4060ff" />
      <pointLight position={[0, 4, 0]} intensity={0.55} color="#ff8040" />
    </>
  ),
  voxel: (
    <>
      <ambientLight intensity={0.55} />
      <directionalLight position={[6, 9, 6]} intensity={0.9} />
      <directionalLight position={[-4, -2, -4]} intensity={0.25} color="#4060ff" />
    </>
  ),
};

export default function MeshCanvas({
  geometry,
  matrix = null,
  spin = false,
  sync = null,
  camera = { position: [0, 0, 3], fov: 50 },
  rig = "soft",
  controls = true,
  shadows = false,
  background = "#0a0a0f",
  style,
  children,
}) {
  return (
    <ErrorBoundary>
      <Canvas
        camera={camera}
        gl={{ antialias: true, preserveDrawingBuffer: false }}
        shadows={shadows}
        style={style ?? { width: "100%", height: "100%" }}
      >
        <color attach="background" args={[background]} />
        {RIGS[rig] || RIGS.soft}

        {geometry && (
          <SpinningMesh geometry={geometry} matrix={matrix} spin={spin} />
        )}

        {children}

        {controls && (
          <OrbitControls
            makeDefault
            enableDamping
            dampingFactor={0.08}
            minDistance={0.5}
            maxDistance={20}
          />
        )}

        {sync?.enabled && <CameraSync {...sync} />}
      </Canvas>
    </ErrorBoundary>
  );
}