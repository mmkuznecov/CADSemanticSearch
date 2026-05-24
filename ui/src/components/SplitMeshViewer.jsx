import { useEffect, useMemo, useState } from "react";
import MeshCanvas from "./MeshCanvas";
import EmptyCanvas from "./EmptyCanvas";

/**
 * Two MeshCanvas panes for side-by-side comparison.
 * Camera sync is controlled by `syncEnabled`.
 *
 * Left pane shows `queryGeometry` (optionally transformed by `alignMatrix`).
 * Right pane shows `compareGeometry`.
 */
export default function SplitMeshViewer({
  queryGeometry,
  compareGeometry,
  alignMatrix = null,
  syncEnabled = false,
  leftLabel = "query",
  rightLabel = "match",
}) {
  const [sharedView, setSharedView] = useState(null);

  useEffect(() => {
    if (!syncEnabled) setSharedView(null);
  }, [syncEnabled]);

  const sync = useMemo(
    () => (syncEnabled ? { sharedView, setSharedView, enabled: true } : null),
    [sharedView, syncEnabled]
  );

  return (
    <div className="split">
      <div className="pane">
        <div className="pane-label">{leftLabel}</div>
        {queryGeometry ? (
          <MeshCanvas
            geometry={queryGeometry}
            matrix={alignMatrix}
            sync={sync}
            camera={{ position: [0, 0, 3], fov: 50 }}
            rig="soft"
          />
        ) : (
          <EmptyCanvas>upload a mesh on the left</EmptyCanvas>
        )}
      </div>
      <div className="pane">
        <div className="pane-label">{rightLabel}</div>
        {compareGeometry ? (
          <MeshCanvas
            geometry={compareGeometry}
            sync={sync}
            camera={{ position: [0, 0, 3], fov: 50 }}
            rig="soft"
          />
        ) : (
          <EmptyCanvas>pick a result to compare</EmptyCanvas>
        )}
      </div>
    </div>
  );
}