import useCameraSync from "../hooks/useCameraSync";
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
  const sync = useCameraSync(syncEnabled);

  return (
    <div className="split">
      <div className="pane">
        <div className="pane-label">{leftLabel}</div>
        {queryGeometry ? (
          <MeshCanvas
            geometry={queryGeometry}
            matrix={alignMatrix}
            sync={sync}
          />
        ) : (
          <EmptyCanvas>Загружаем деталь…</EmptyCanvas>
        )}
      </div>
      <div className="pane">
        <div className="pane-label">{rightLabel}</div>
        {compareGeometry ? (
          <MeshCanvas geometry={compareGeometry} sync={sync} />
        ) : (
          <EmptyCanvas>Загружаем деталь…</EmptyCanvas>
        )}
      </div>
    </div>
  );
}
