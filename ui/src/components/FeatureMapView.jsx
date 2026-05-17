import { useMemo } from "react";
import MeshCanvas from "./MeshCanvas";
import EmptyCanvas from "./EmptyCanvas";
import VoxelGrid from "./VoxelGrid";
import FeatureLegend from "./FeatureLegend";

/**
 * Renders a feature-map (voxel grid coloured by selected channel)
 * inside a standard MeshCanvas. Optionally overlays a faded version
 * of the source mesh for context.
 */
export default function FeatureMapView({
  data,            // result of useFeatureData
  geometry = null, // optional mesh outline for context
  channel,
  matrix = null,
  sync = null,
  loading = false,
  cameraPos = [1.7, 1.3, 2.6],
}) {
  // Compute display range for the legend.
  const range = useMemo(() => {
    if (!data) return null;
    const vals = data.features?.[channel];
    if (!vals || vals.length === 0) return null;
    let lo = Infinity, hi = -Infinity;
    for (const v of vals) { if (v < lo) lo = v; if (v > hi) hi = v; }
    return [lo, hi];
  }, [data, channel]);

  if (!data && loading) {
    return <EmptyCanvas icon="⏳">computing voxel features…</EmptyCanvas>;
  }
  if (!data) {
    return <EmptyCanvas>no feature data yet</EmptyCanvas>;
  }

  return (
    <div style={{ width: "100%", height: "100%", position: "relative" }}>
      <MeshCanvas
        geometry={geometry}
        matrix={matrix}
        sync={sync}
        camera={{ position: cameraPos, fov: 46 }}
        rig="voxel"
      >
        <VoxelGrid data={data} channel={channel} matrix={matrix} />
      </MeshCanvas>
      <FeatureLegend channel={channel} range={range} />
    </div>
  );
}
