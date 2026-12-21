import { useEffect, useRef } from "react";
import { useThree } from "@react-three/fiber";
import * as THREE from "three";

/**
 * Mirrors orbit-controls camera state into a shared {position, target,
 * zoom} object so split viewers stay in lockstep.
 *
 * Two-way binding: this component both pushes its own camera state into
 * `setSharedView` AND consumes `sharedView` from peer canvases. The
 * `applyingRef` flag plus `queueMicrotask` guard prevents echo loops
 * where one canvas's apply triggers a change event that pushes back out.
 *
 * Props:
 *   sharedView    : { position: [x,y,z], target: [x,y,z], zoom } | null
 *   setSharedView : (state) => void
 *   enabled       : boolean — turn off to decouple this canvas
 */
export default function CameraSync({
  sharedView,
  setSharedView,
  enabled = true,
}) {
  const { camera, controls } = useThree(({ camera, controls }) => ({
    camera,
    controls,
  }));
  const applyingRef = useRef(false);

  // Push outgoing changes.
  useEffect(() => {
    if (!enabled || !controls) return;
    const onChange = () => {
      if (applyingRef.current) return;
      const pos = camera.position.toArray();
      const tgt = controls.target?.toArray?.() ?? [0, 0, 0];
      setSharedView?.({ position: pos, target: tgt, zoom: camera.zoom });
    };
    controls.addEventListener("change", onChange);
    return () => controls.removeEventListener("change", onChange);
  }, [enabled, controls, camera, setSharedView]);

  // Apply incoming changes (skip identical state to avoid spurious updates).
  useEffect(() => {
    if (!enabled || !sharedView || !controls) return;

    const pos = new THREE.Vector3().fromArray(sharedView.position);
    const tgt = new THREE.Vector3().fromArray(sharedView.target);
    const sameView =
      camera.position.distanceToSquared(pos) < 1e-10 &&
      controls.target.distanceToSquared(tgt) < 1e-10 &&
      Math.abs((camera.zoom ?? 1) - (sharedView.zoom ?? 1)) < 1e-6;
    if (sameView) return;

    applyingRef.current = true;
    camera.position.copy(pos);
    controls.target.copy(tgt);
    if (typeof sharedView.zoom === "number") {
      camera.zoom = sharedView.zoom;
      camera.updateProjectionMatrix();
    }
    controls.update();
    // release on the next microtask so OrbitControls' own 'change'
    // event (which our handler ignores while applying) has fired first.
    queueMicrotask(() => {
      applyingRef.current = false;
    });
  }, [enabled, sharedView, controls, camera]);

  return null;
}
