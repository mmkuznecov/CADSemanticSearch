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
  data, // result of useFeatureData
  geometry = null, // optional mesh outline for context
  channel,
  matrix = null,
  sync = null,
  loading = false,
}) {
  // Compute display range for the legend.
  const range = useMemo(() => {
    if (!data) return null;
    const vals = data.features?.[channel];
    if (!vals || vals.length === 0) return null;
    let lo = Infinity,
      hi = -Infinity;
    for (const v of vals) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    return [lo, hi];
  }, [data, channel]);

  if (!data && loading) {
    return <EmptyCanvas icon="⏳">Вычисляем признаки…</EmptyCanvas>;
  }
  if (!data) {
    return <EmptyCanvas>Нет данных</EmptyCanvas>;
  }

  return (
    <div style={{ width: "100%", height: "100%", position: "relative" }}>
      <MeshCanvas geometry={geometry} matrix={matrix} sync={sync} ghost>
        <VoxelGrid data={data} channel={channel} matrix={matrix} />
      </MeshCanvas>
      <FeatureLegend channel={channel} range={range} />
    </div>
  );
}
