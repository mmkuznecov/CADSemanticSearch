import { useState, useRef, useCallback, useEffect, Component } from "react";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";

// ─── Config ──────────────────────────────────────────────────
const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";
const EMBEDDERS = ["fused", "global_geom", "shape_dist", "minkowski"];

// ─── Error Boundary ───────────────────────────────────────────
class ErrorBoundary extends Component {
  constructor(props) { super(props); this.state = { error: null }; }
  static getDerivedStateFromError(e) { return { error: e }; }
  render() {
    if (this.state.error) {
      return (
        <div style={{
          position: "absolute", inset: 0, display: "flex",
          alignItems: "center", justifyContent: "center",
          background: "#0a0a0f", flexDirection: "column", gap: 12,
        }}>
          <div style={{ color: "#ff8080", fontFamily: "monospace", fontSize: 12 }}>
            render error: {this.state.error.message}
          </div>
          <button
            onClick={() => this.setState({ error: null })}
            style={{
              background: "#e85d26", color: "#fff", border: "none",
              padding: "6px 16px", borderRadius: 4, cursor: "pointer",
              fontFamily: "monospace", fontSize: 11,
            }}
          >retry</button>
        </div>
      );
    }
    return this.props.children;
  }
}

// ─── Styles ───────────────────────────────────────────────────
const CSS = `
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700&family=Space+Grotesk:wght@300;400;500;700&display=swap');
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  :root {
    --bg: #0a0a0f; --surface: #12121a; --surface2: #1a1a27;
    --border: #2a2a3f; --accent: #e85d26; --accent2: #f09b5a;
    --text: #e8e8f0; --muted: #6b6b8a;
    --mono: 'JetBrains Mono', monospace;
    --sans: 'Space Grotesk', sans-serif;
  }
  html, body, #root { height: 100%; width: 100%; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 14px; overflow: hidden; }
  .app { display: grid; grid-template-columns: 380px 1fr; grid-template-rows: 56px 1fr; height: 100vh; overflow: hidden; }
  .header { grid-column: 1 / -1; display: flex; align-items: center; gap: 16px; padding: 0 24px; border-bottom: 1px solid var(--border); background: var(--surface); }
  .header-logo { font-family: var(--mono); font-size: 13px; font-weight: 700; letter-spacing: 0.15em; color: var(--accent); text-transform: uppercase; }
  .header-sep { flex: 1; }
  .header-stat { font-family: var(--mono); font-size: 11px; color: var(--muted); }
  .header-stat span { color: var(--accent2); }
  .panel { display: flex; flex-direction: column; border-right: 1px solid var(--border); background: var(--surface); overflow: hidden; }
  .drop-zone { flex: 0 0 auto; margin: 16px; border: 1.5px dashed var(--border); border-radius: 8px; padding: 20px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; cursor: pointer; transition: all 0.2s; min-height: 180px; position: relative; }
  .drop-zone:hover, .drop-zone.drag-over { border-color: var(--accent); background: rgba(232,93,38,0.04); }
  .drop-zone .mesh-preview { width: 100%; height: 160px; border-radius: 4px; overflow: hidden; }
  .drop-icon { font-size: 28px; opacity: 0.4; }
  .drop-label { font-size: 12px; color: var(--muted); text-align: center; }
  .drop-label strong { color: var(--text); display: block; margin-bottom: 2px; }
  .controls { flex: 0 0 auto; padding: 0 16px 12px; display: flex; flex-direction: column; gap: 10px; }
  .control-row { display: flex; gap: 8px; align-items: center; }
  .control-label { font-size: 11px; color: var(--muted); font-family: var(--mono); min-width: 72px; }
  select, input[type=range] { flex: 1; background: var(--surface2); border: 1px solid var(--border); border-radius: 4px; color: var(--text); font-family: var(--mono); font-size: 11px; padding: 5px 8px; outline: none; cursor: pointer; }
  select:focus { border-color: var(--accent); }
  .search-btn { width: 100%; padding: 11px; background: var(--accent); color: #fff; border: none; border-radius: 6px; font-family: var(--mono); font-size: 12px; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; cursor: pointer; transition: background 0.15s; display: flex; align-items: center; justify-content: center; gap: 8px; }
  .search-btn:hover:not(:disabled) { background: #f07040; }
  .search-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .results-panel { padding: 0 16px; overflow-y: auto; flex: 1; scrollbar-width: thin; scrollbar-color: var(--border) transparent; }
  .results-header { display: flex; align-items: center; padding: 12px 0 8px; gap: 8px; font-family: var(--mono); font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.12em; border-bottom: 1px solid var(--border); margin-bottom: 8px; }
  .results-header .count { background: var(--accent); color: #fff; border-radius: 3px; padding: 1px 6px; font-size: 9px; }
  .result-card { display: flex; gap: 10px; align-items: center; padding: 8px; border-radius: 6px; cursor: pointer; transition: background 0.12s; margin-bottom: 4px; border: 1px solid transparent; }
  .result-card:hover { background: var(--surface2); }
  .result-card.active { background: rgba(232,93,38,0.1); border-color: rgba(232,93,38,0.25); }
  .result-thumb { width: 54px; height: 54px; border-radius: 4px; background: var(--surface2); border: 1px solid var(--border); flex: 0 0 auto; overflow: hidden; display: flex; align-items: center; justify-content: center; }
  .result-info { flex: 1; min-width: 0; }
  .result-id { font-family: var(--mono); font-size: 10px; color: var(--accent); font-weight: 600; }
  .result-score { font-family: var(--mono); font-size: 11px; color: var(--accent2); float: right; }
  .result-meta { font-size: 10px; color: var(--muted); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .score-bar { height: 2px; background: var(--border); border-radius: 1px; margin-top: 5px; overflow: hidden; }
  .score-bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); border-radius: 1px; transition: width 0.4s ease; }
  .canvas-area { position: relative; background: var(--bg); overflow: hidden; }
  .canvas-area canvas { display: block; }
  .canvas-overlay { position: absolute; top: 16px; right: 16px; display: flex; flex-direction: column; gap: 8px; pointer-events: none; z-index: 10; }
  .canvas-badge { background: var(--surface); border: 1px solid var(--border); border-radius: 4px; padding: 6px 10px; font-family: var(--mono); font-size: 10px; color: var(--muted); pointer-events: all; }
  .canvas-badge span { color: var(--accent2); }
  .canvas-empty { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 12px; pointer-events: none; }
  .canvas-empty-icon { font-size: 48px; opacity: 0.08; }
  .canvas-empty-text { font-size: 12px; color: var(--muted); font-family: var(--mono); text-align: center; line-height: 1.8; }
  .spinner { width: 14px; height: 14px; border: 2px solid rgba(255,255,255,0.2); border-top-color: #fff; border-radius: 50%; animation: spin 0.7s linear infinite; display: inline-block; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .error-banner { margin: 0 16px 8px; padding: 8px 12px; background: rgba(220,50,50,0.1); border: 1px solid rgba(220,50,50,0.3); border-radius: 4px; font-size: 11px; color: #ff8080; font-family: var(--mono); }
  ::-webkit-scrollbar { width: 4px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
`;

// ─── Mesh loader: auto-detects PLY vs STL ─────────────────────
async function loadGeometryFromUrl(url) {
  // fetch to inspect Content-Type / X-Mesh-Format header
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

  const fmt = resp.headers.get("X-Mesh-Format") || "";
  const contentType = resp.headers.get("Content-Type") || "";
  const isPly = fmt === "ply" || contentType.includes("ply");

  const buffer = await resp.arrayBuffer();

  let geo;
  if (isPly) {
    const loader = new PLYLoader();
    geo = loader.parse(buffer);
  } else {
    const loader = new STLLoader();
    geo = loader.parse(buffer);
  }

  geo.computeVertexNormals();
  geo.center();
  const box = new THREE.Box3().setFromObject(new THREE.Mesh(geo));
  const size = new THREE.Vector3();
  box.getSize(size);
  const maxDim = Math.max(size.x, size.y, size.z);
  if (maxDim > 0) geo.scale(1.8 / maxDim, 1.8 / maxDim, 1.8 / maxDim);
  return geo;
}

// ─── Hooks ───────────────────────────────────────────────────

// Load a mesh from a remote URL (PLY or STL)
function useRemoteMesh(url) {
  const [geometry, setGeometry] = useState(null);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState(null);

  useEffect(() => {
    if (!url) { setGeometry(null); return; }
    let cancelled = false;
    setLoading(true);
    setError(null);
    loadGeometryFromUrl(url)
      .then(geo  => { if (!cancelled) { setGeometry(geo); setLoading(false); } })
      .catch(err => { if (!cancelled) { setError(err.message); setLoading(false); } });
    return () => { cancelled = true; };
  }, [url]);

  return { geometry, loading, error };
}

// Load a mesh from a local File object (STL only from upload)
function useLocalMesh() {
  const [geometry, setGeometry] = useState(null);
  const [file, setFile]         = useState(null);

  const load = useCallback((f) => {
    setFile(f);
    const ext = f.name.split(".").pop().toLowerCase();
    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        let geo;
        if (ext === "ply") {
          geo = new PLYLoader().parse(e.target.result);
        } else {
          geo = new STLLoader().parse(e.target.result);
        }
        geo.computeVertexNormals();
        geo.center();
        const box = new THREE.Box3().setFromObject(new THREE.Mesh(geo));
        const size = new THREE.Vector3();
        box.getSize(size);
        const maxDim = Math.max(size.x, size.y, size.z);
        if (maxDim > 0) geo.scale(1.8 / maxDim, 1.8 / maxDim, 1.8 / maxDim);
        setGeometry(geo);
      } catch (err) {
        console.error("mesh parse error:", err);
        setGeometry(null);
      }
    };
    reader.readAsArrayBuffer(f);
  }, []);

  return { geometry, file, load };
}

// ─── 3D Components ────────────────────────────────────────────

function SpinningMesh({ geometry, spin = true }) {
  const ref = useRef();
  useFrame((_, dt) => {
    if (spin && ref.current) ref.current.rotation.y += dt * 0.35;
  });
  return (
    <mesh ref={ref} geometry={geometry}>
      <meshStandardMaterial color="#e85d26" roughness={0.4} metalness={0.1} side={THREE.DoubleSide} />
    </mesh>
  );
}

function SceneSetup({ geometry, interactive = false, spin = true }) {
  return (
    <>
      <ambientLight intensity={0.4} />
      <directionalLight position={[5, 8, 5]}   intensity={1.2} castShadow />
      <directionalLight position={[-5, -3, -2]} intensity={0.3} color="#4080ff" />
      <SpinningMesh geometry={geometry} spin={spin} />
      {interactive && <OrbitControls makeDefault enableDamping dampingFactor={0.05} />}
    </>
  );
}

// ─── Result Card ─────────────────────────────────────────────

function ResultCard({ result, isActive, onClick, maxScore }) {
  const meshUrl = `${API_BASE}${result.mesh_url}`;
  // only load mesh for the active card (keeps WebGL context count low)
  const { geometry } = useRemoteMesh(isActive ? meshUrl : null);
  const ratio = maxScore > 0 ? result.score / maxScore : 0;

  return (
    <div className={`result-card${isActive ? " active" : ""}`} onClick={onClick}>
      <div className="result-thumb">
        {isActive && geometry ? (
          <ErrorBoundary>
            <Canvas
              camera={{ position: [0, 0, 2.5], fov: 45 }}
              gl={{ antialias: true, alpha: true }}
              style={{ width: "100%", height: "100%" }}
            >
              <SceneSetup geometry={geometry} spin={true} />
            </Canvas>
          </ErrorBoundary>
        ) : (
          <span style={{ fontSize: 20, opacity: 0.2 }}>⬡</span>
        )}
      </div>
      <div className="result-info">
        <div>
          <span className="result-id">ABC-{result.model_id}</span>
          <span className="result-score">{result.score.toFixed(3)}</span>
        </div>
        <div className="result-meta">
          {result.n_vertices.toLocaleString()} verts · {result.n_faces.toLocaleString()} faces
        </div>
        <div className="score-bar">
          <div className="score-bar-fill" style={{ width: `${ratio * 100}%` }} />
        </div>
      </div>
    </div>
  );
}

// ─── Main App ─────────────────────────────────────────────────

export default function App() {
  const [results,       setResults]       = useState([]);
  const [selectedId,    setSelectedId]    = useState(null);
  const [searching,     setSearching]     = useState(false);
  const [error,         setError]         = useState(null);
  const [isDragOver,    setIsDragOver]    = useState(false);
  const [embedder,      setEmbedder]      = useState("fused");
  const [resultCount,   setResultCount]   = useState(20);
  const [embedderUsed,  setEmbedderUsed]  = useState(null);
  const [indexStats,    setIndexStats]    = useState(null);

  const fileInputRef = useRef();
  const { geometry: queryGeom, file: queryFile, load: loadLocal } = useLocalMesh();

  const selected = results.find(r => r.model_id === selectedId) ?? results[0] ?? null;
  const { geometry: mainGeom, loading: mainLoading } = useRemoteMesh(
    selected ? `${API_BASE}${selected.mesh_url}` : null
  );
  const maxScore = results.length > 0 ? Math.max(...results.map(r => r.score)) : 1;

  // health check on mount
  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then(r => r.json())
      .then(d => setIndexStats(d))
      .catch(() => {});
  }, []);

  const handleFile = useCallback((f) => {
    if (!f) return;
    loadLocal(f);
    setResults([]);
    setSelectedId(null);
    setError(null);
    setEmbedderUsed(null);
  }, [loadLocal]);

  const onDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  };

  const runSearch = async () => {
    if (!queryFile) return;
    setSearching(true);
    setError(null);

    const form = new FormData();
    form.append("file", queryFile);
    form.append("k", resultCount);
    form.append("embedder", embedder);

    try {
      const res = await fetch(`${API_BASE}/search/upload`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setResults(data.results ?? []);
      setEmbedderUsed(data.embedder_used ?? null);
      setSelectedId(data.results?.[0]?.model_id ?? null);
    } catch (err) {
      setError(err.message);
    } finally {
      setSearching(false);
    }
  };

  return (
    <>
      <style dangerouslySetInnerHTML={{ __html: CSS }} />
      <div className="app">

        {/* Header */}
        <header className="header">
          <div className="header-logo">⬡ CADFind</div>
          <div className="header-sep" />
          {indexStats && (
            <div className="header-stat">
              index:{" "}
              {Object.entries(indexStats.indices || {}).map(([name, v]) => (
                <span key={name}>&nbsp;{name}:{v.n_vectors}</span>
              ))}
            </div>
          )}
          {embedderUsed && (
            <div className="header-stat" style={{ marginLeft: 16 }}>
              via <span>{embedderUsed}</span>
            </div>
          )}
        </header>

        {/* Left panel */}
        <aside className="panel">
          {/* Drop zone */}
          <div
            className={`drop-zone${isDragOver ? " drag-over" : ""}`}
            onDragOver={e => { e.preventDefault(); setIsDragOver(true); }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={onDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".stl,.obj,.ply"
              style={{ display: "none" }}
              onChange={e => handleFile(e.target.files[0])}
            />
            {queryGeom ? (
              <div className="mesh-preview">
                <ErrorBoundary>
                  <Canvas camera={{ position: [0, 0, 2.5], fov: 45 }} gl={{ antialias: true, alpha: true }} style={{ width: "100%", height: "100%" }}>
                    <SceneSetup geometry={queryGeom} interactive spin />
                  </Canvas>
                </ErrorBoundary>
              </div>
            ) : (
              <>
                <div className="drop-icon">⬡</div>
                <div className="drop-label">
                  <strong>Drop mesh here</strong>
                  STL · OBJ · PLY
                </div>
              </>
            )}
            {queryFile && (
              <div style={{ fontSize: 10, color: "var(--muted)", textAlign: "center", marginTop: 4 }}>
                {queryFile.name}
              </div>
            )}
          </div>

          {/* Controls */}
          <div className="controls">
            <div className="control-row">
              <span className="control-label">Embedder</span>
              <select value={embedder} onChange={e => setEmbedder(e.target.value)}>
                {EMBEDDERS.map(e => <option key={e} value={e}>{e}</option>)}
              </select>
            </div>
            <div className="control-row">
              <span className="control-label">Results: {resultCount}</span>
              <input type="range" min={5} max={50} step={5}
                value={resultCount} onChange={e => setResultCount(Number(e.target.value))} />
            </div>
            {error && <div className="error-banner">{error}</div>}
            <button className="search-btn" onClick={runSearch} disabled={!queryFile || searching}>
              {searching ? <><span className="spinner" />&nbsp;Searching…</> : "Search"}
            </button>
          </div>

          {/* Results list */}
          <div className="results-panel">
            {results.length > 0 && (
              <div className="results-header">
                Results <span className="count">{results.length}</span>
              </div>
            )}
            {results.map(r => (
              <ResultCard
                key={r.model_id}
                result={r}
                isActive={r.model_id === selectedId}
                onClick={() => setSelectedId(r.model_id)}
                maxScore={maxScore}
              />
            ))}
          </div>
        </aside>

        {/* Main 3D viewer */}
        <main className="canvas-area">
          {mainLoading && (
            <div style={{ position: "absolute", bottom: 0, left: 0, height: 2,
              width: "60%", background: "var(--accent)", zIndex: 100 }} />
          )}
          {mainGeom ? (
            <ErrorBoundary>
              <Canvas
                camera={{ position: [0, 0, 3], fov: 50 }}
                gl={{ antialias: true }}
                shadows
                style={{ width: "100%", height: "100%" }}
              >
                <color attach="background" args={["#0a0a0f"]} />
                <ambientLight intensity={0.3} />
                <directionalLight position={[8, 10, 6]} intensity={1.5} castShadow shadow-mapSize={[2048, 2048]} />
                <directionalLight position={[-6, -4, -4]} intensity={0.4} color="#4060ff" />
                <pointLight position={[0, 4, 0]} intensity={0.6} color="#ff8040" />
                <SpinningMesh geometry={mainGeom} spin={false} />
                <OrbitControls makeDefault enableDamping dampingFactor={0.05} minDistance={1} maxDistance={10} />
              </Canvas>
            </ErrorBoundary>
          ) : (
            <div className="canvas-empty">
              <div className="canvas-empty-icon">⬡</div>
              <div className="canvas-empty-text">
                {results.length > 0
                  ? "Select a result to preview"
                  : "Upload a mesh and search\nto find similar CAD models"}
              </div>
            </div>
          )}

          {selected && (
            <div className="canvas-overlay">
              <div className="canvas-badge"><span>ABC-{selected.model_id}</span></div>
              <div className="canvas-badge">score <span>{selected.score.toFixed(4)}</span></div>
              <div className="canvas-badge">{selected.n_vertices.toLocaleString()} verts</div>
              <div className="canvas-badge" style={{ fontSize: 9 }}>drag · scroll to zoom</div>
            </div>
          )}
        </main>
      </div>
    </>
  );
}