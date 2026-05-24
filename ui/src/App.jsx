// App.jsx — composition root.
// All heavy lifting lives in lib/, hooks/, and components/. This file is
// just state + callbacks + JSX glue.
import { useState, useCallback, useRef, useEffect } from "react";

import { API_BASE, EMBEDDERS, FEATURE_CHANNELS } from "./constants";
import { fmtNum, fmtInt } from "./utils/format";

import useLocalMesh    from "./hooks/useLocalMesh";
import useRemoteMesh   from "./hooks/useRemoteMesh";
import useFeatureData  from "./hooks/useFeatureData";

import MeshCanvas         from "./components/MeshCanvas";
import EmptyCanvas        from "./components/EmptyCanvas";
import ResultCard         from "./components/ResultCard";
import SplitMeshViewer    from "./components/SplitMeshViewer";
import SplitFeatureViewer from "./components/SplitFeatureViewer";
import FeatureMapView     from "./components/FeatureMapView";
import FeatureControls    from "./components/FeatureControls";

export default function App() {
  // ── upload + query state ───────────────────────────────
  const [queryFile, setQueryFile] = useState(null);
  const [dragging, setDragging]   = useState(false);
  const fileInputRef = useRef(null);
  const queryMesh = useLocalMesh();

  // ── search state ───────────────────────────────────────
  const [embedder, setEmbedder] = useState("fused");
  const [k, setK]               = useState(20);
  const [results, setResults]   = useState([]);
  const [searching, setSearching] = useState(false);
  const [searchInfo, setSearchInfo] = useState(null);

  // ── compare state ──────────────────────────────────────
  const [compareResult, setCompareResult] = useState(null);
  const compareMesh = useRemoteMesh(
    compareResult ? `${API_BASE}${compareResult.mesh_url}` : null
  );
  const [alignMatrix, setAlignMatrix] = useState(null);
  const [alignInfo, setAlignInfo]     = useState(null);
  const [aligning, setAligning]       = useState(false);
  const [syncModelMove, setSyncModelMove] = useState(false);

  // ── view modes ─────────────────────────────────────────
  const [viewMode, setViewMode]       = useState("model");    // "model" | "features"
  const [compareMode, setCompareMode] = useState("mesh");     // "mesh" | "features"
  const comparing = !!compareResult;

  // ── feature state ──────────────────────────────────────
  const [featChannel, setFeatChannel]       = useState("SA");
  const [featResolution, setFeatResolution] = useState(16);
  const featQuery = useFeatureData({
    file: queryFile,
    resolution: featResolution,
    enabled: viewMode === "features" || (comparing && compareMode === "features"),
  });
  const featCompare = useFeatureData({
    modelId: compareResult?.model_id,
    resolution: featResolution,
    enabled: comparing && compareMode === "features",
  });

  // ── feedback ───────────────────────────────────────────
  const [feedbackComment, setFeedbackComment] = useState("");
  const [feedbackStatus, setFeedbackStatus]   = useState(null);

  // ── file handling ──────────────────────────────────────
  const handleFile = useCallback(async (file) => {
    if (!file) return;
    setQueryFile(file);
    setResults([]);
    setCompareResult(null);
    setAlignMatrix(null);
    setAlignInfo(null);
    await queryMesh.load(file);
  }, [queryMesh]);

  const onPickFile = () => fileInputRef.current?.click();
  const onFileInput = (e) => handleFile(e.target.files?.[0]);
  const onDragOver  = (e) => { e.preventDefault(); setDragging(true); };
  const onDragLeave = (e) => { e.preventDefault(); setDragging(false); };
  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) handleFile(f);
  };

  // ── search ─────────────────────────────────────────────
  const runSearch = useCallback(async () => {
    if (!queryFile) return;
    setSearching(true);
    setResults([]);
    try {
      const form = new FormData();
      form.append("file", queryFile);
      form.append("k", String(k));
      form.append("embedder", embedder);
      const resp = await fetch(`${API_BASE}/search/upload`, {
        method: "POST", body: form,
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const d = await resp.json();
      setResults(d.results || []);
      setSearchInfo({ embedder_used: d.embedder_used, n: d.n_results });
    } catch (e) {
      console.error(e);
      setSearchInfo({ error: e.message });
    } finally {
      setSearching(false);
    }
  }, [queryFile, k, embedder]);

  // ── compare ────────────────────────────────────────────
  const handleCompare = useCallback((r) => {
    setCompareResult(r);
    setAlignMatrix(null);
    setAlignInfo(null);
  }, []);

  // ── align ──────────────────────────────────────────────
  const runAlign = useCallback(async () => {
    if (!queryFile || !compareResult) return;
    setAligning(true);
    setAlignMatrix(null);
    setAlignInfo(null);
    try {
      const form = new FormData();
      form.append("source_file", queryFile);
      form.append("target_model_id", compareResult.model_id);

      // UI "sync model move" is camera/view sync only.
      // Keep backend mesh alignment as full rigid alignment.
      form.append("rotation_only", "false");

      const resp = await fetch(`${API_BASE}/align`, {
        method: "POST", body: form,
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const d = await resp.json();
      setAlignMatrix(d.matrix);
      setAlignInfo(d);
    } catch (e) {
      console.error(e);
      setAlignInfo({ error: e.message });
    } finally {
      setAligning(false);
    }
  }, [queryFile, compareResult]);

  // ── feedback ───────────────────────────────────────────
  const saveFeedback = useCallback(async () => {
    if (!queryFile || !compareResult) return;
    setFeedbackStatus("sending");
    try {
      const form = new FormData();
      form.append("query_file", queryFile);
      form.append("metadata", JSON.stringify({
        comment: feedbackComment,
        comparison: {
          target_model_id: compareResult.model_id,
          score: compareResult.score,
          embedder: searchInfo?.embedder_used,
          sync_model_move: syncModelMove,
          align: alignInfo
            ? { rms_initial: alignInfo.rms_initial,
                rms_final: alignInfo.rms_final,
                iterations: alignInfo.iterations }
            : null,
        },
      }));
      const resp = await fetch(`${API_BASE}/feedback`, {
        method: "POST", body: form,
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const d = await resp.json();
      setFeedbackStatus({ ok: true, id: d.feedback_id });
      setFeedbackComment("");
    } catch (e) {
      setFeedbackStatus({ error: e.message });
    }
  }, [queryFile, compareResult, feedbackComment, searchInfo, alignInfo, syncModelMove]);

  // Clear feedback "sent" status after a few seconds.
  useEffect(() => {
    if (feedbackStatus?.ok) {
      const t = setTimeout(() => setFeedbackStatus(null), 3000);
      return () => clearTimeout(t);
    }
  }, [feedbackStatus]);

  // ── render ─────────────────────────────────────────────
  return (
    <div className="app">
      {/* ─── Sidebar ───────────────────────────────────── */}
      <aside className="sidebar">
        <h1>CADFind</h1>
        <p className="tagline">Semantic search over ABC CAD parts.</p>

        <section className="section">
          <h2>1 · Upload mesh</h2>
          <div
            className={`drop-zone ${dragging ? "dragging" : ""}`}
            onClick={onPickFile}
            onDragOver={onDragOver}
            onDragLeave={onDragLeave}
            onDrop={onDrop}
          >
            <div className="preview">
              {queryMesh.geometry ? (
                <MeshCanvas
                  geometry={queryMesh.geometry}
                  spin
                  camera={{ position: [0, 0, 2.5], fov: 45 }}
                  controls={false}
                />
              ) : (
                <EmptyCanvas icon="⬇">
                  drag &amp; drop a .stl / .ply / .obj
                </EmptyCanvas>
              )}
            </div>
            <div className="hint">
              {queryFile
                ? <span className="filename">{queryFile.name}</span>
                : "or click to browse"}
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept=".stl,.ply,.obj"
              style={{ display: "none" }}
              onChange={onFileInput}
            />
          </div>
        </section>

        <section className="section">
          <h2>2 · Search</h2>
          <div className="stack">
            <select value={embedder} onChange={(e) => setEmbedder(e.target.value)}>
              {EMBEDDERS.map((e) => (
                <option key={e.value} value={e.value}>{e.label}</option>
              ))}
            </select>
            <div className="row">
              <label className="muted">k</label>
              <input
                type="number" min={1} max={100} value={k}
                onChange={(e) => setK(parseInt(e.target.value, 10) || 1)}
                style={{ width: 64 }}
              />
              <button
                className="primary"
                onClick={runSearch}
                disabled={!queryFile || searching}
                style={{ flex: 1 }}
              >
                {searching ? <span className="spinner" /> : "Search"}
              </button>
            </div>
            {searchInfo?.embedder_used && (
              <div className="dim mono" style={{ fontSize: 11 }}>
                {searchInfo.embedder_used} · {searchInfo.n} hits
              </div>
            )}
            {searchInfo?.error && (
              <div style={{ color: "var(--error)", fontSize: 11 }}>
                {searchInfo.error}
              </div>
            )}
          </div>
        </section>

        {comparing && (
          <section className="section">
            <h2>3 · Compare</h2>
            <div className="compare-controls">
              <label className="row" style={{ gap: 4 }}>
                <input
                  type="checkbox"
                  checked={syncModelMove}
                  onChange={(e) => setSyncModelMove(e.target.checked)}
                />
                <span>sync model move</span>
              </label>
              <button
                className="primary"
                onClick={runAlign}
                disabled={aligning}
              >
                {aligning ? <span className="spinner" /> : "Align"}
              </button>
            </div>
            {alignInfo && !alignInfo.error && (
              <dl className="metric-row">
                <dt>RMS init</dt> <dd>{fmtNum(alignInfo.rms_initial)}</dd>
                <dt>RMS PCA</dt>  <dd>{fmtNum(alignInfo.rms_pca)}</dd>
                <dt>RMS final</dt><dd>{fmtNum(alignInfo.rms_final)}</dd>
                <dt>iters</dt>    <dd>{alignInfo.iterations}</dd>
              </dl>
            )}
            {alignInfo?.error && (
              <div style={{ color: "var(--error)", fontSize: 11 }}>
                {alignInfo.error}
              </div>
            )}
          </section>
        )}

        {comparing && (
          <section className="section">
            <h2>Feedback</h2>
            <textarea
              rows={3}
              placeholder="what's right or wrong about this match?"
              value={feedbackComment}
              onChange={(e) => setFeedbackComment(e.target.value)}
              style={{ width: "100%", resize: "vertical" }}
            />
            <button
              className="ghost"
              onClick={saveFeedback}
              disabled={feedbackStatus === "sending"}
              style={{ marginTop: 6, width: "100%" }}
            >
              {feedbackStatus === "sending"
                ? <span className="spinner" />
                : feedbackStatus?.ok
                  ? `saved · ${feedbackStatus.id}`
                  : "Save feedback"}
            </button>
            {feedbackStatus?.error && (
              <div style={{ color: "var(--error)", fontSize: 11 }}>
                {feedbackStatus.error}
              </div>
            )}
          </section>
        )}
      </aside>

      {/* ─── Main pane ───────────────────────────────── */}
      <main className="main">
        <div className="toolbar">
          {!comparing && (
            <div className="tabs">
              <button
                className={viewMode === "model" ? "active" : ""}
                onClick={() => setViewMode("model")}
              >Model</button>
              <button
                className={viewMode === "features" ? "active" : ""}
                onClick={() => setViewMode("features")}
              >Features</button>
            </div>
          )}
          {comparing && (
            <div className="tabs">
              <button
                className={compareMode === "mesh" ? "active" : ""}
                onClick={() => setCompareMode("mesh")}
              >Mesh compare</button>
              <button
                className={compareMode === "features" ? "active" : ""}
                onClick={() => setCompareMode("features")}
              >Feature compare</button>
            </div>
          )}

          {((viewMode === "features" && !comparing) ||
            (comparing && compareMode === "features")) && (
            <FeatureControls
              channel={featChannel}
              setChannel={setFeatChannel}
              resolution={featResolution}
              setResolution={setFeatResolution}
            />
          )}

          <div className="spacer" />

          {comparing && (
            <button className="ghost" onClick={() => {
              setCompareResult(null);
              setAlignMatrix(null);
              setAlignInfo(null);
            }}>← back to results</button>
          )}
        </div>

        <div className="viewport">
          {comparing ? (
            compareMode === "mesh" ? (
              <SplitMeshViewer
                queryGeometry={queryMesh.geometry}
                compareGeometry={compareMesh.geometry}
                alignMatrix={alignMatrix}
                leftLabel={`query · ${queryFile?.name ?? ""}`}
                rightLabel={`match · ${compareResult.model_id}`}
                syncEnabled={syncModelMove}
              />
            ) : (
              <SplitFeatureViewer
                queryData={featQuery.data}
                compareData={featCompare.data}
                queryGeometry={queryMesh.geometry}
                compareGeometry={compareMesh.geometry}
                channel={featChannel}
                alignMatrix={alignMatrix}
                queryLoading={featQuery.loading}
                compareLoading={featCompare.loading}
                syncEnabled={syncModelMove}
              />
            )
          ) : viewMode === "model" ? (
            queryMesh.geometry ? (
              <MeshCanvas
                geometry={queryMesh.geometry}
                rig="hero"
                shadows
                camera={{ position: [0, 0, 3], fov: 50 }}
              />
            ) : (
              <EmptyCanvas>upload a mesh to begin</EmptyCanvas>
            )
          ) : (
            <FeatureMapView
              data={featQuery.data}
              geometry={queryMesh.geometry}
              channel={featChannel}
              loading={featQuery.loading}
            />
          )}
        </div>

        {results.length > 0 && (
          <div className="results-strip">
            {results.map((r) => (
              <ResultCard
                key={r.model_id}
                result={r}
                active={compareResult?.model_id === r.model_id}
                onClick={handleCompare}
              />
            ))}
          </div>
        )}
      </main>
    </div>
  );
}