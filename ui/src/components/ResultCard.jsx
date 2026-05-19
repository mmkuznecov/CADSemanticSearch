import useRemoteMesh from "../hooks/useRemoteMesh";
import MeshCanvas from "./MeshCanvas";
import EmptyCanvas from "./EmptyCanvas";
import { fmtNum, fmtInt } from "../utils/format";
import { API_BASE } from "../constants";

/**
 * One search result. Auto-fetches the thumbnail mesh via useRemoteMesh
 * and shows it in a small spinning MeshCanvas with no orbit controls.
 *
 * onClick goes to the parent — typically promotes this result to the
 * compare view.
 */
export default function ResultCard({ result, active = false, onClick }) {
  const meshUrl = result.mesh_url ? `${API_BASE}${result.mesh_url}` : null;
  const { geometry, loading } = useRemoteMesh(meshUrl);

  return (
    <div
      className={`result-card ${active ? "active" : ""}`}
      onClick={() => onClick?.(result)}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => { if (e.key === "Enter") onClick?.(result); }}
      title={result.model_id}
    >
      <div className="thumb">
        {geometry ? (
          <MeshCanvas
            geometry={geometry}
            spin
            camera={{ position: [0, 0, 2.6], fov: 45 }}
            controls={false}
            background="#0d0d14"
          />
        ) : (
          <EmptyCanvas icon={loading ? "⏳" : "⬡"} style={{ height: "100%" }}>
            {loading ? "loading…" : "no preview"}
          </EmptyCanvas>
        )}
      </div>
      <div className="meta mono">
        <div className="id">{result.model_id}</div>
        <div className="score">score {fmtNum(result.score)}</div>
        <div className="stat">
          {fmtInt(result.n_vertices)} v · {fmtInt(result.n_faces)} f
        </div>
      </div>
    </div>
  );
}
