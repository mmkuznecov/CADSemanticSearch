import { useLayoutEffect } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls, GizmoHelper, GizmoViewport } from "@react-three/drei";
import ErrorBoundary from "./ErrorBoundary";
import CameraSync from "./CameraSync";
import Part from "./SpinningMesh";
import { camera as initial } from "../utils/studio";

// On portrait screens the horizontal field of view would crop a circular part.
function FitViewport() {
  const { size, camera, invalidate } = useThree();
  useLayoutEffect(() => {
    const aspect = Math.max(size.width, 1) / Math.max(size.height, 1);
    camera.fov =
      (2 *
        Math.atan(
          Math.tan((initial.fov * Math.PI) / 360) / Math.min(1, aspect),
        ) *
        180) /
      Math.PI;
    camera.updateProjectionMatrix();
    invalidate();
  }, [size, camera, invalidate]);
  return null;
}

export default function MeshCanvas({
  geometry,
  matrix = null,
  sync,
  wire,
  ghost,
  children,
  axis = false,
}) {
  return (
    <ErrorBoundary>
      <Canvas
        camera={initial}
        frameloop="demand"
        dpr={[1, 2]}
        gl={{ antialias: true, alpha: true }}
        style={{ width: "100%", height: "100%" }}
      >
        <FitViewport />
        <hemisphereLight intensity={1.1} groundColor="#afbee2" />
        <directionalLight position={[-3, -4, 7]} intensity={2.6} />
        <directionalLight
          position={[1, 4, 2]}
          intensity={1.4}
          color="#c2deff"
        />
        {geometry && (
          <Part geometry={geometry} matrix={matrix} wire={wire} ghost={ghost} />
        )}
        {children}
        <OrbitControls
          makeDefault
          enableDamping
          dampingFactor={0.12}
          minDistance={0.6}
          maxDistance={16}
        />
        {sync?.enabled && <CameraSync {...sync} />}
        {axis && (
          <GizmoHelper alignment="bottom-left" margin={[55, 52]}>
            <GizmoViewport
              scale={28}
              axisColors={["#ed7469", "#12a587", "#4884fa"]}
              labelColor="white"
              hideNegativeAxes
            />
          </GizmoHelper>
        )}
      </Canvas>
    </ErrorBoundary>
  );
}
