import { useState, useMemo } from "react";
import FeatureMapView from "./FeatureMapView";

/**
 * Two synchronised FeatureMapView panes. Same channel + resolution on
 * both sides; camera sync on by default.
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
  syncEnabled = true,
  queryLoading = false,
  compareLoading = false,
}) {
  const [sharedView, setSharedView] = useState(null);
  const sync = useMemo(
    () => ({ sharedView, setSharedView, enabled: syncEnabled }),
    [sharedView, syncEnabled]
  );

  return (
    <div className="split">
      <div className="pane">
        <div className="pane-label">query — {channel}</div>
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
        <div className="pane-label">match — {channel}</div>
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
