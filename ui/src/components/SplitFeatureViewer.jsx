import { useEffect, useMemo, useState } from "react";
import FeatureMapView from "./FeatureMapView";

/**
 * Two FeatureMapView panes. Same channel + resolution on both sides.
 * Camera sync is controlled by `syncEnabled`.
 *
 * The query side can optionally apply `alignMatrix` so the voxel grids
 * line up after alignment — useful when comparing features in a common
 * frame.
 */
export default function SplitFeatureViewer({
  queryData,
  compareData,
  queryGeometry = null,
  compareGeometry = null,
  channel,
  alignMatrix = null,
  syncEnabled = false,
  queryLoading = false,
  compareLoading = false,
}) {
  const [sharedView, setSharedView] = useState(null);

  useEffect(() => {
    if (!syncEnabled) setSharedView(null);
  }, [syncEnabled]);

  const sync = useMemo(
    () => (syncEnabled ? { sharedView, setSharedView, enabled: true } : null),
    [sharedView, syncEnabled],
  );

  return (
    <div className="split">
      <div className="pane">
        <div className="pane-label">Запрос · {channel}</div>
        <FeatureMapView
          data={queryData}
          geometry={queryGeometry}
          channel={channel}
          matrix={alignMatrix}
          sync={sync}
          loading={queryLoading}
        />
      </div>
      <div className="pane">
        <div className="pane-label">Аналог · {channel}</div>
        <FeatureMapView
          data={compareData}
          geometry={compareGeometry}
          channel={channel}
          sync={sync}
          loading={compareLoading}
        />
      </div>
    </div>
  );
}
