import { useState, useRef, useCallback, useEffect, useMemo, Component } from "react";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";

// ─── Config ───────────────────────────────────────────────────
const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";
const EMBEDDERS = ["fused", "global_geom", "shape_dist", "minkowski", "yarotsky"];

// ─── Feature-map constants ────────────────────────────────────
const FEATURE_CHANNELS = ["SA", "EV0", "EV1", "EV2", "VAD", "EAD", "VE"];
const FEAT_RES_OPTIONS = [8, 16, 24];

const CHANNEL_LABELS = {
  SA:  "Surface Area",
  EV0: "EV₀ (scatter)",
  EV1: "EV₁ (middle)",
  EV2: "EV₂ (planar)",
  VAD: "Gaussian Curv.",
  EAD: "Mean Curv.",
  VE:  "Vol Element",
};

// Longer help text shown in the legend panel. One short sentence per
// channel, written so a CAD engineer can skim them.
const CHANNEL_HELP = {
  SA:  "Per-voxel surface area. Bright = lots of mesh surface passes through this cell. Sum across voxels = total mesh area.",
  EV0: "Smallest eigenvalue (normalised) of the local quadratic form of surface normals. High in voxels where normals span all 3 directions — corners and complex regions.",
  EV1: "Middle eigenvalue (normalised). High where normals lie roughly in a plane (curved sheets, fillets, tubes).",
  EV2: "Largest eigenvalue (normalised). High where all normals point the same way — flat planar regions.",
  VAD: "Vertex angular defect (proxy for Gaussian curvature). Concentrated at sharp corners. Sum / (2π) ≈ Euler characteristic.",
  EAD: "Signed dihedral × edge-length-in-voxel (proxy for mean curvature). Positive on convex edges, negative on concave. Bright on every sharp ridge.",
  VE:  "Volume-element from the divergence theorem (v · n dA / 6). Per-voxel partial contribution to total enclosed volume.",
};

function fmtNum(v) {
  if (v === undefined || v === null || isNaN(v)) return "—";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a < 0.001) return v.toExponential(1);
  if (a < 10)    return v.toFixed(3);
  return v.toFixed(1);
}

// ─── Error Boundary ───────────────────────────────────────────
class ErrorBoundary extends Component {
  constructor(props) { super(props); this.state = { error: null }; }
  static getDerivedStateFromError(e) { return { error: e }; }
  render() {
    if (this.state.error) return (
      <div style={{ position:"absolute", inset:0, display:"flex", alignItems:"center",
        justifyContent:"center", background:"#0a0a0f", flexDirection:"column", gap:12 }}>
        <div style={{ color:"#ff8080", fontFamily:"monospace", fontSize:12 }}>
          render error: {this.state.error.message}
        </div>
        <button onClick={() => this.setState({ error: null })}
          style={{ background:"#e85d26", color:"#fff", border:"none",
            padding:"6px 16px", borderRadius:4, cursor:"pointer",
            fontFamily:"monospace", fontSize:11 }}>retry</button>
      </div>
    );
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
    --green: #4ade80; --blue: #60a5fa; --text: #e8e8f0; --muted: #6b6b8a;
    --mono: 'JetBrains Mono', monospace; --sans: 'Space Grotesk', sans-serif;
  }
  html, body, #root { height:100%; width:100%; background:var(--bg); color:var(--text); font-family:var(--sans); font-size:14px; overflow:hidden; }
  .app { display:grid; grid-template-columns:360px 1fr; grid-template-rows:52px 1fr; height:100vh; overflow:hidden; }
  .header { grid-column:1/-1; display:flex; align-items:center; gap:16px; padding:0 24px; border-bottom:1px solid var(--border); background:var(--surface); }
  .header-logo { font-family:var(--mono); font-size:13px; font-weight:700; letter-spacing:.15em; color:var(--accent); text-transform:uppercase; }
  .header-sep { flex:1; }
  .header-stat { font-family:var(--mono); font-size:11px; color:var(--muted); }
  .header-stat span { color:var(--accent2); }
  .compare-badge { background:rgba(74,222,128,.15); border:1px solid rgba(74,222,128,.35); border-radius:3px; padding:2px 8px; font-size:10px; font-family:var(--mono); color:var(--green); }
  .panel { display:flex; flex-direction:column; border-right:1px solid var(--border); background:var(--surface); overflow:hidden; }
  .drop-zone { flex:0 0 auto; margin:14px; border:1.5px dashed var(--border); border-radius:8px; padding:16px; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:8px; cursor:pointer; transition:all .2s; min-height:160px; position:relative; }
  .drop-zone:hover,.drop-zone.drag-over { border-color:var(--accent); background:rgba(232,93,38,0.04); }
  .drop-zone .mesh-preview { width:100%; height:140px; border-radius:4px; overflow:hidden; }
  .drop-icon { font-size:24px; opacity:.4; }
  .drop-label { font-size:12px; color:var(--muted); text-align:center; }
  .drop-label strong { color:var(--text); display:block; margin-bottom:2px; }
  .controls { flex:0 0 auto; padding:0 14px 10px; display:flex; flex-direction:column; gap:8px; }
  .control-row { display:flex; gap:8px; align-items:center; }
  .control-label { font-size:11px; color:var(--muted); font-family:var(--mono); min-width:72px; }
  select,input[type=range] { flex:1; background:var(--surface2); border:1px solid var(--border); border-radius:4px; color:var(--text); font-family:var(--mono); font-size:11px; padding:5px 8px; outline:none; cursor:pointer; }
  select:focus { border-color:var(--accent); }
  .search-btn { width:100%; padding:10px; background:var(--accent); color:#fff; border:none; border-radius:6px; font-family:var(--mono); font-size:12px; font-weight:600; letter-spacing:.1em; text-transform:uppercase; cursor:pointer; transition:background .15s; display:flex; align-items:center; justify-content:center; gap:8px; }
  .search-btn:hover:not(:disabled) { background:#f07040; }
  .search-btn:disabled { opacity:.45; cursor:not-allowed; }
  .results-panel { padding:0 14px; overflow-y:auto; flex:1; scrollbar-width:thin; scrollbar-color:var(--border) transparent; }
  .results-header { display:flex; align-items:center; padding:10px 0 6px; gap:8px; font-family:var(--mono); font-size:10px; color:var(--muted); text-transform:uppercase; letter-spacing:.12em; border-bottom:1px solid var(--border); margin-bottom:6px; }
  .results-header .count { background:var(--accent); color:#fff; border-radius:3px; padding:1px 6px; font-size:9px; }
  .result-card { display:flex; gap:8px; align-items:center; padding:7px; border-radius:6px; cursor:pointer; transition:background .12s; margin-bottom:3px; border:1px solid transparent; }
  .result-card:hover { background:var(--surface2); }
  .result-card.active { background:rgba(232,93,38,.1); border-color:rgba(232,93,38,.25); }
  .result-card.compared { background:rgba(74,222,128,.08); border-color:rgba(74,222,128,.3); }
  .result-thumb { width:50px; height:50px; border-radius:4px; background:var(--surface2); border:1px solid var(--border); flex:0 0 auto; overflow:hidden; display:flex; align-items:center; justify-content:center; }
  .result-info { flex:1; min-width:0; }
  .result-id { font-family:var(--mono); font-size:10px; color:var(--accent); font-weight:600; }
  .result-score { font-family:var(--mono); font-size:11px; color:var(--accent2); float:right; }
  .result-meta { font-size:10px; color:var(--muted); margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .score-bar { height:2px; background:var(--border); border-radius:1px; margin-top:4px; overflow:hidden; }
  .score-bar-fill { height:100%; background:linear-gradient(90deg,var(--accent),var(--accent2)); border-radius:1px; transition:width .4s ease; }
  .compare-btn { flex:0 0 auto; padding:3px 7px; background:transparent; border:1px solid var(--border); border-radius:3px; color:var(--muted); font-family:var(--mono); font-size:9px; cursor:pointer; transition:all .12s; white-space:nowrap; }
  .compare-btn:hover { border-color:var(--green); color:var(--green); }
  .compare-btn.active { background:rgba(74,222,128,.15); border-color:var(--green); color:var(--green); }

  .canvas-area { position:relative; background:var(--bg); overflow:hidden; display:flex; flex-direction:column; }
  .canvas-area canvas { display:block; }
  .viewers-row { flex:1; display:flex; overflow:hidden; min-height:0; }
  .viewer-half { flex:1; position:relative; overflow:hidden; }
  .viewer-half + .viewer-half { border-left:1px solid var(--border); }
  .viewer-label { position:absolute; bottom:10px; left:50%; transform:translateX(-50%); background:rgba(10,10,15,.8); backdrop-filter:blur(6px); border:1px solid var(--border); border-radius:4px; padding:3px 10px; font-family:var(--mono); font-size:9px; color:var(--muted); pointer-events:none; white-space:nowrap; }
  .canvas-overlay { position:absolute; top:12px; right:12px; display:flex; flex-direction:column; gap:6px; pointer-events:none; z-index:10; }
  .canvas-badge { background:var(--surface); border:1px solid var(--border); border-radius:4px; padding:5px 9px; font-family:var(--mono); font-size:10px; color:var(--muted); pointer-events:all; }
  .canvas-badge span { color:var(--accent2); }
  .canvas-empty { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:12px; pointer-events:none; }
  .canvas-empty-icon { font-size:48px; opacity:.08; }
  .canvas-empty-text { font-size:12px; color:var(--muted); font-family:var(--mono); text-align:center; line-height:1.8; }

  /* ── Tab bars ── */
  .view-tab-bar, .compare-sub-bar { flex:0 0 auto; display:flex; align-items:center; gap:4px; padding:5px 10px; background:var(--surface); border-bottom:1px solid var(--border); flex-wrap:wrap; row-gap:4px; }
  .view-tab-btn { padding:4px 12px; border:1px solid var(--border); border-radius:4px; background:transparent; color:var(--muted); font-family:var(--mono); font-size:10px; cursor:pointer; transition:all .15s; white-space:nowrap; }
  .view-tab-btn:hover { color:var(--text); }
  .view-tab-btn.active { background:var(--accent); border-color:var(--accent); color:#fff; }
  .tab-divider { width:1px; height:18px; background:var(--border); margin:0 4px; flex-shrink:0; }
  .feat-ch-btn { padding:3px 8px; border:1px solid var(--border); border-radius:3px; background:transparent; color:var(--muted); font-family:var(--mono); font-size:9px; cursor:pointer; transition:all .12s; white-space:nowrap; }
  .feat-ch-btn:hover { color:var(--accent2); border-color:rgba(240,155,90,.4); }
  .feat-ch-btn.active { background:rgba(240,155,90,.12); border-color:var(--accent2); color:var(--accent2); }
  .feat-res-btn { padding:3px 8px; border:1px solid var(--border); border-radius:3px; background:transparent; color:var(--muted); font-family:var(--mono); font-size:9px; cursor:pointer; transition:all .12s; white-space:nowrap; }
  .feat-res-btn:hover { color:var(--text); }
  .feat-res-btn.active { background:var(--surface2); border-color:var(--accent); color:var(--accent); }
  .feat-help-btn { padding:3px 8px; border:1px solid var(--border); border-radius:3px; background:transparent; color:var(--muted); font-family:var(--mono); font-size:9px; cursor:pointer; transition:all .12s; white-space:nowrap; }
  .feat-help-btn:hover, .feat-help-btn.active { color:var(--accent2); border-color:rgba(240,155,90,.4); background:rgba(240,155,90,.06); }

  .feat-wrap { flex:1; position:relative; overflow:hidden; min-height:0; }
  .feat-colorbar { position:absolute; right:14px; top:50%; transform:translateY(-50%); display:flex; flex-direction:column; align-items:center; gap:4px; pointer-events:none; z-index:10; }
  .feat-colorbar-gradient { width:13px; height:110px; border-radius:3px; border:1px solid rgba(255,255,255,.08); background:linear-gradient(to top,hsl(240,100%,20%),hsl(180,100%,33%),hsl(120,100%,43%),hsl(60,100%,54%),hsl(0,100%,65%)); }
  .feat-colorbar-val { font-family:var(--mono); font-size:8px; color:var(--muted); }
  .feat-stats { position:absolute; bottom:12px; left:50%; transform:translateX(-50%); background:rgba(10,10,15,.8); backdrop-filter:blur(6px); border:1px solid var(--border); border-radius:4px; padding:3px 10px; font-family:var(--mono); font-size:9px; color:var(--muted); pointer-events:none; white-space:nowrap; }

  /* ── Feature legend panel ── */
  .feat-legend { background:var(--surface); border-bottom:1px solid var(--border); padding:10px 16px; display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:8px 18px; }
  .feat-legend-item { display:flex; gap:8px; align-items:flex-start; }
  .feat-legend-key { font-family:var(--mono); font-size:10px; font-weight:600; color:var(--accent2); min-width:36px; flex:0 0 auto; padding-top:1px; }
  .feat-legend-body { font-size:10px; color:var(--text); line-height:1.45; }
  .feat-legend-body strong { color:var(--accent2); }

  /* ── Feedback / align bar ── */
  .feedback-bar { flex:0 0 auto; border-top:1px solid var(--border); background:var(--surface); padding:10px 16px; display:flex; gap:10px; align-items:flex-end; flex-wrap:wrap; }
  .feedback-textarea { flex:1 1 220px; background:var(--surface2); border:1px solid var(--border); border-radius:6px; color:var(--text); font-family:var(--mono); font-size:11px; padding:8px 10px; resize:none; outline:none; min-height:52px; max-height:120px; line-height:1.5; }
  .feedback-textarea:focus { border-color:var(--accent); }
  .feedback-textarea::placeholder { color:var(--muted); }
  .feedback-actions { display:flex; flex-direction:column; gap:6px; flex:0 0 auto; }
  .save-btn { padding:8px 14px; background:var(--green); color:#0a0a0f; border:none; border-radius:5px; font-family:var(--mono); font-size:11px; font-weight:700; cursor:pointer; transition:opacity .15s; white-space:nowrap; }
  .save-btn:hover:not(:disabled) { opacity:.85; }
  .save-btn:disabled { opacity:.45; cursor:not-allowed; }
  .clear-compare-btn { padding:6px 14px; background:transparent; border:1px solid var(--border); border-radius:5px; color:var(--muted); font-family:var(--mono); font-size:10px; cursor:pointer; }
  .clear-compare-btn:hover { border-color:var(--accent); color:var(--accent); }
  .feedback-saved { font-size:10px; font-family:var(--mono); color:var(--green); text-align:center; }
  .feedback-error { font-size:10px; font-family:var(--mono); color:#ff8080; text-align:center; }

  /* ── Align controls ── */
  .align-group { display:flex; flex-direction:column; gap:6px; flex:0 0 auto; padding:6px 10px; background:var(--surface2); border:1px solid var(--border); border-radius:6px; }
  .align-row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  .align-btn { padding:6px 14px; background:var(--blue); color:#0a0a0f; border:none; border-radius:5px; font-family:var(--mono); font-size:11px; font-weight:700; cursor:pointer; transition:opacity .15s; white-space:nowrap; display:flex; align-items:center; gap:6px; }
  .align-btn:hover:not(:disabled) { opacity:.85; }
  .align-btn:disabled { opacity:.45; cursor:not-allowed; }
  .align-btn.reset { background:transparent; color:var(--muted); border:1px solid var(--border); font-weight:400; }
  .align-btn.reset:hover { border-color:var(--accent); color:var(--accent); background:transparent; opacity:1; }
  .align-check { display:flex; align-items:center; gap:6px; font-family:var(--mono); font-size:10px; color:var(--muted); cursor:pointer; user-select:none; padding:3px 6px; border-radius:4px; transition:background .12s; }
  .align-check:hover { background:rgba(96,165,250,.08); color:var(--text); }
  .align-check.on { color:var(--blue); }
  .align-check input { cursor:pointer; accent-color:var(--blue); }
  .align-stats { font-family:var(--mono); font-size:9px; color:var(--muted); line-height:1.5; }
  .align-stats b { color:var(--accent2); }
  .align-stats .rms-final { color:var(--green); }

  .spinner { width:14px; height:14px; border:2px solid rgba(255,255,255,.2); border-top-color:#fff; border-radius:50%; animation:spin .7s linear infinite; display:inline-block; }
  @keyframes spin { to { transform:rotate(360deg); } }
  .error-banner { margin:0 14px 6px; padding:7px 10px; background:rgba(220,50,50,.1); border:1px solid rgba(220,50,50,.3); border-radius:4px; font-size:11px; color:#ff8080; font-family:var(--mono); }
  ::-webkit-scrollbar { width:4px; }
  ::-webkit-scrollbar-track { background:transparent; }
  ::-webkit-scrollbar-thumb { background:var(--border); border-radius:2px; }
`;

// ─── Mesh loading ─────────────────────────────────────────────

async function loadGeometryFromUrl(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const fmt   = resp.headers.get("X-Mesh-Format") || "";
  const ct    = resp.headers.get("Content-Type")  || "";
  const isPly = fmt === "ply" || ct.includes("ply");
  const buf   = await resp.arrayBuffer();
  const geo   = isPly ? new PLYLoader().parse(buf) : new STLLoader().parse(buf);
  geo.computeVertexNormals();
  geo.center();
  const box = new THREE.Box3().setFromObject(new THREE.Mesh(geo));
  const sz  = new THREE.Vector3(); box.getSize(sz);
  const maxDim = Math.max(sz.x, sz.y, sz.z);
  if (maxDim > 0) geo.scale(1.8/maxDim, 1.8/maxDim, 1.8/maxDim);
  return geo;
}

function useRemoteMesh(url) {
  const [geometry, setGeometry] = useState(null);
  const [loading,  setLoading]  = useState(false);
  const [error,    setError]    = useState(null);
  useEffect(() => {
    if (!url) { setGeometry(null); return; }
    let cancelled = false;
    setLoading(true); setError(null);
    loadGeometryFromUrl(url)
      .then(g  => { if (!cancelled) { setGeometry(g); setLoading(false); } })
      .catch(e => { if (!cancelled) { setError(e.message); setLoading(false); } });
    return () => { cancelled = true; };
  }, [url]);
  return { geometry, loading, error };
}

function useLocalMesh() {
  const [geometry, setGeometry] = useState(null);
  const [file,     setFile]     = useState(null);
  const load = useCallback((f) => {
    setFile(f);
    const ext    = f.name.split(".").pop().toLowerCase();
    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const geo = ext === "ply"
          ? new PLYLoader().parse(e.target.result)
          : new STLLoader().parse(e.target.result);
        geo.computeVertexNormals(); geo.center();
        const box = new THREE.Box3().setFromObject(new THREE.Mesh(geo));
        const sz  = new THREE.Vector3(); box.getSize(sz);
        const m   = Math.max(sz.x, sz.y, sz.z);
        if (m > 0) geo.scale(1.8/m, 1.8/m, 1.8/m);
        setGeometry(geo);
      } catch(err) { console.error(err); setGeometry(null); }
    };
    reader.readAsArrayBuffer(f);
  }, []);
  return { geometry, file, load };
}

// ─── Camera sync helper ───────────────────────────────────────
//
// Mounted INSIDE a <Canvas>, this component bridges the local OrbitControls
// to an app-level shared view state {position, target, zoom} so multiple
// canvases can move in lockstep.
//
// Two responsibilities:
//   • Push: subscribe to local 'change' events, broadcast our view to shared
//   • Pull: when shared state changes externally, apply it to our camera
//
// Echo-loop prevention:
//   When we apply a pulled state, controls.update() fires 'change'
//   synchronously. We set applyingRef.current=true *before* update() and
//   release on the next microtask — any 'change' fired during apply is
//   ignored by our push handler. Released-microtask timing matters because
//   user-initiated 'change' events are always followed by an event-loop
//   tick (macrotask), so legitimate user broadcasts are never blocked.
//
// "Same view" guard:
//   Before applying, compare current camera to shared state. If they match
//   (typical when WE just broadcast this state), skip apply. Prevents an
//   unnecessary re-render + spurious 'change' event.

function CameraSync({ enabled, sharedView, setSharedView }) {
  const camera     = useThree(s => s.camera);
  const controls   = useThree(s => s.controls);
  const applyingRef = useRef(false);

  // ── Push: local change → shared state ────────────────────
  useEffect(() => {
    if (!controls || !enabled) return;
    const onChange = () => {
      if (applyingRef.current) return;          // echo from our own apply
      setSharedView({
        position: camera.position.toArray(),
        target:   controls.target.toArray(),
        zoom:     camera.zoom,
      });
    };
    controls.addEventListener("change", onChange);
    return () => controls.removeEventListener("change", onChange);
  }, [controls, camera, enabled, setSharedView]);

  // ── Pull: shared state → local camera ───────────────────
  useEffect(() => {
    if (!sharedView || !controls || !enabled) return;
    const cp = camera.position, ct = controls.target;
    const sp = sharedView.position, st = sharedView.target;
    const same =
      Math.abs(cp.x - sp[0]) < 1e-5 && Math.abs(cp.y - sp[1]) < 1e-5 &&
      Math.abs(cp.z - sp[2]) < 1e-5 &&
      Math.abs(ct.x - st[0]) < 1e-5 && Math.abs(ct.y - st[1]) < 1e-5 &&
      Math.abs(ct.z - st[2]) < 1e-5 &&
      (sharedView.zoom == null || Math.abs(camera.zoom - sharedView.zoom) < 1e-5);
    if (same) return;

    applyingRef.current = true;
    camera.position.fromArray(sharedView.position);
    controls.target.fromArray(sharedView.target);
    if (sharedView.zoom != null && camera.zoom !== sharedView.zoom) {
      camera.zoom = sharedView.zoom;
      camera.updateProjectionMatrix();
    }
    controls.update();  // fires 'change' synchronously — flag blocks echo
    queueMicrotask(() => { applyingRef.current = false; });
  }, [sharedView, camera, controls, enabled]);

  return null;
}

// ─── 3D Components ────────────────────────────────────────────

function SpinningMesh({ geometry, spin = true, matrix = null }) {
  const ref = useRef();
  useFrame((_, dt) => { if (spin && ref.current) ref.current.rotation.y += dt * 0.35; });

  const m4 = useMemo(() => {
    if (!matrix || matrix.length !== 16) return null;
    const m = new THREE.Matrix4();
    m.set(...matrix);
    return m;
  }, [matrix]);

  useEffect(() => {
    if (!ref.current) return;
    if (m4) {
      ref.current.matrix.copy(m4);
      ref.current.matrixAutoUpdate = false;
    } else {
      ref.current.matrix.identity();
      ref.current.matrixAutoUpdate = true;
      ref.current.position.set(0, 0, 0);
      ref.current.rotation.set(0, 0, 0);
      ref.current.scale.set(1, 1, 1);
    }
  }, [m4]);

  return (
    <mesh ref={ref} geometry={geometry}>
      <meshStandardMaterial color="#e85d26" roughness={0.4} metalness={0.1}
        side={THREE.DoubleSide} />
    </mesh>
  );
}

function Scene({ geometry, interactive = false, spin = true }) {
  return (
    <>
      <ambientLight intensity={0.4} />
      <directionalLight position={[5,8,5]} intensity={1.2} castShadow />
      <directionalLight position={[-5,-3,-2]} intensity={0.3} color="#4080ff" />
      <SpinningMesh geometry={geometry} spin={spin} />
      {interactive && <OrbitControls makeDefault enableDamping dampingFactor={0.05} />}
    </>
  );
}

// ─── Voxel Grid ───────────────────────────────────────────────

function VoxelGrid({ data, channel, matrix = null }) {
  const instanceRef = useRef();
  const { n_voxels: count, resolution: res, positions } = data;

  const m4 = useMemo(() => {
    if (!matrix || matrix.length !== 16) return null;
    const m = new THREE.Matrix4();
    m.set(...matrix);
    return m;
  }, [matrix]);

  useEffect(() => {
    if (!instanceRef.current) return;
    if (m4) {
      instanceRef.current.matrix.copy(m4);
      instanceRef.current.matrixAutoUpdate = false;
    } else {
      instanceRef.current.matrix.identity();
      instanceRef.current.matrixAutoUpdate = true;
    }
  }, [m4]);

  const matrices = useMemo(() => {
    const voxelSz = (2.0 / res) * 0.88;
    const mats    = [];
    for (let i = 0; i < count; i++) {
      const m = new THREE.Matrix4();
      m.makeScale(voxelSz, voxelSz, voxelSz);
      m.setPosition(
        (positions[i*3    ] + 0.5) / res * 2 - 1,
        (positions[i*3 + 1] + 0.5) / res * 2 - 1,
        (positions[i*3 + 2] + 0.5) / res * 2 - 1,
      );
      mats.push(m);
    }
    return mats;
  }, [data]);  // eslint-disable-line react-hooks/exhaustive-deps

  const colors = useMemo(() => {
    const vals = data.features[channel] ?? [];
    if (!vals.length) return [];
    const sorted = Float64Array.from(vals).sort();
    const lo_idx = Math.floor(sorted.length * 0.02);
    const hi_idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.98));
    const vmin = sorted[lo_idx];
    const vmax = sorted[hi_idx];
    const range = (vmax - vmin) || 1;
    return vals.map(v => {
      const t = Math.max(0, Math.min(1, (v - vmin) / range));
      return new THREE.Color().setHSL((1 - t) * 0.667, 1.0, 0.2 + 0.45 * t);
    });
  }, [data, channel]);

  useEffect(() => {
    const mesh = instanceRef.current;
    if (!mesh || !count) return;
    matrices.forEach((m, i) => mesh.setMatrixAt(i, m));
    colors.forEach((c, i)   => mesh.setColorAt(i, c));
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [matrices, colors]);

  if (!count) return null;
  return (
    <instancedMesh ref={instanceRef}
      key={`${res}_${count}`}
      args={[undefined, undefined, count]}>
      <boxGeometry args={[1, 1, 1]} />
      <meshStandardMaterial roughness={0.35} metalness={0.05} />
    </instancedMesh>
  );
}

// ─── Feature Map View ─────────────────────────────────────────
// Accepts optional `sync` prop = { enabled, sharedView, setSharedView }.
// When given, mounts CameraSync inside the Canvas.

function FeatureMapView({ data, channel, loading, queryFile, alignMatrix = null,
                          label = null, sync = null }) {
  const { vmin, vmax } = useMemo(() => {
    const vals = data?.features?.[channel] ?? [];
    if (!vals.length) return { vmin: 0, vmax: 1 };
    const sorted = Float64Array.from(vals).sort();
    const lo_idx = Math.floor(sorted.length * 0.02);
    const hi_idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.98));
    return { vmin: sorted[lo_idx], vmax: sorted[hi_idx] };
  }, [data, channel]);

  const hasData = data && data.n_voxels > 0;

  return (
    <div className="feat-wrap">
      {hasData && (
        <ErrorBoundary>
          <Canvas
            camera={{ position: [1.7, 1.3, 2.6], fov: 46 }}
            gl={{ antialias: true }}
            style={{ width: "100%", height: "100%", position: "absolute", inset: 0 }}
          >
            <color attach="background" args={["#0a0a0f"]} />
            <ambientLight intensity={0.55} />
            <directionalLight position={[6, 9, 6]}   intensity={0.9} />
            <directionalLight position={[-4,-2,-4]}   intensity={0.25} color="#4060ff" />
            <VoxelGrid data={data} channel={channel} matrix={alignMatrix} />
            <OrbitControls makeDefault enableDamping dampingFactor={0.05}
              target={[0, 0, 0]} />
            {sync && <CameraSync {...sync} />}
          </Canvas>
        </ErrorBoundary>
      )}

      {(!hasData) && (
        <div className="canvas-empty">
          {loading ? (
            <>
              <div className="spinner"
                style={{ width:28, height:28, borderWidth:3, borderTopColor:"var(--accent2)" }} />
              <div className="canvas-empty-text">computing voxel features…</div>
            </>
          ) : !queryFile ? (
            <>
              <div className="canvas-empty-icon">◈</div>
              <div className="canvas-empty-text">
                upload a mesh,{"\n"}then switch to Feature Map
              </div>
            </>
          ) : (
            <>
              <div className="canvas-empty-icon">◈</div>
              <div className="canvas-empty-text">
                no occupied voxels found{"\n"}try a different resolution
              </div>
            </>
          )}
        </div>
      )}

      {loading && hasData && (
        <div style={{
          position:"absolute", top:10, left:"50%", transform:"translateX(-50%)",
          background:"rgba(10,10,15,.85)", border:"1px solid var(--border)",
          borderRadius:4, padding:"4px 12px",
          display:"flex", alignItems:"center", gap:8, zIndex:20 }}>
          <div className="spinner" />
          <span style={{ fontSize:10, fontFamily:"var(--mono)", color:"var(--muted)" }}>
            updating…
          </span>
        </div>
      )}

      {hasData && (
        <div className="feat-colorbar">
          <span className="feat-colorbar-val">{fmtNum(vmax)}</span>
          <div className="feat-colorbar-gradient" />
          <span className="feat-colorbar-val">{fmtNum(vmin)}</span>
        </div>
      )}

      {hasData && (
        <div className="feat-stats">
          {label ? <><b>{label}</b> · </> : null}
          {data.n_voxels.toLocaleString()} voxels · {data.resolution}³ grid ·{" "}
          {CHANNEL_LABELS[channel] ?? channel}
        </div>
      )}
    </div>
  );
}

// ─── Feature legend panel ─────────────────────────────────────

function FeatureLegend() {
  return (
    <div className="feat-legend">
      {FEATURE_CHANNELS.map(ch => (
        <div key={ch} className="feat-legend-item">
          <span className="feat-legend-key">{ch}</span>
          <span className="feat-legend-body">
            <strong>{CHANNEL_LABELS[ch]}.</strong> {CHANNEL_HELP[ch]}
          </span>
        </div>
      ))}
    </div>
  );
}

// ─── Feature controls (channel + resolution + legend toggle) ──

function FeatureControls({ channel, setChannel, resolution, setResolution,
                          helpOpen, setHelpOpen }) {
  return (
    <>
      {FEATURE_CHANNELS.map(ch => (
        <button key={ch}
          className={`feat-ch-btn${channel === ch ? " active" : ""}`}
          title={CHANNEL_LABELS[ch]}
          onClick={() => setChannel(ch)}
        >{ch}</button>
      ))}
      <div className="tab-divider" />
      <span style={{ fontSize:9, color:"var(--muted)", fontFamily:"var(--mono)" }}>res:</span>
      {FEAT_RES_OPTIONS.map(r => (
        <button key={r}
          className={`feat-res-btn${resolution === r ? " active" : ""}`}
          onClick={() => setResolution(r)}
        >{r}</button>
      ))}
      <div className="tab-divider" />
      <button
        className={`feat-help-btn${helpOpen ? " active" : ""}`}
        title="Show / hide channel explanations"
        onClick={() => setHelpOpen(o => !o)}
      >? legend</button>
    </>
  );
}

// ─── Result Card ─────────────────────────────────────────────

function ResultCard({ result, isActive, isCompared, onClick, onCompare, maxScore }) {
  const meshUrl = `${API_BASE}${result.mesh_url}`;
  const { geometry } = useRemoteMesh(isActive ? meshUrl : null);
  const ratio = maxScore > 0 ? result.score / maxScore : 0;
  return (
    <div
      className={`result-card${isActive ? " active" : ""}${isCompared ? " compared" : ""}`}
      onClick={onClick}
    >
      <div className="result-thumb">
        {isActive && geometry ? (
          <ErrorBoundary>
            <Canvas camera={{ position:[0,0,2.5], fov:45 }} gl={{ antialias:true, alpha:true }}
              style={{ width:"100%", height:"100%" }}>
              <Scene geometry={geometry} spin />
            </Canvas>
          </ErrorBoundary>
        ) : (
          <span style={{ fontSize:18, opacity:.2 }}>⬡</span>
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
          <div className="score-bar-fill" style={{ width:`${ratio*100}%` }} />
        </div>
      </div>
      <button
        className={`compare-btn${isCompared ? " active" : ""}`}
        title="Compare with query"
        onClick={e => { e.stopPropagation(); onCompare(result); }}
      >
        {isCompared ? "⇄ ON" : "⇄"}
      </button>
    </div>
  );
}

// ─── Split mesh viewer (query [maybe aligned] | comparison) ───
// Both halves get CameraSync wired to the shared view state.

function SplitMeshViewer({ queryGeom, compareResult, alignMatrix,
                           sync = null }) {
  const { geometry: remoteGeom } = useRemoteMesh(
    compareResult ? `${API_BASE}${compareResult.mesh_url}` : null
  );
  return (
    <div className="viewers-row">
      <div className="viewer-half">
        {queryGeom ? (
          <ErrorBoundary>
            <Canvas camera={{ position:[0,0,3], fov:50 }} gl={{ antialias:true }}
              style={{ width:"100%", height:"100%" }}>
              <color attach="background" args={["#0a0a0f"]} />
              <ambientLight intensity={0.3} />
              <directionalLight position={[8,10,6]} intensity={1.5} castShadow />
              <directionalLight position={[-6,-4,-4]} intensity={0.4} color="#4060ff" />
              <SpinningMesh geometry={queryGeom} spin={false} matrix={alignMatrix} />
              <OrbitControls makeDefault enableDamping dampingFactor={0.05} />
              {sync && <CameraSync {...sync} />}
            </Canvas>
          </ErrorBoundary>
        ) : (
          <div className="canvas-empty">
            <div className="canvas-empty-icon">⬡</div>
            <div className="canvas-empty-text">upload a mesh first</div>
          </div>
        )}
        <div className="viewer-label">
          Query mesh{alignMatrix ? " · aligned" : ""}
        </div>
      </div>
      <div className="viewer-half">
        {remoteGeom ? (
          <ErrorBoundary>
            <Canvas camera={{ position:[0,0,3], fov:50 }} gl={{ antialias:true }}
              style={{ width:"100%", height:"100%" }}>
              <color attach="background" args={["#0a0a0f"]} />
              <ambientLight intensity={0.3} />
              <directionalLight position={[8,10,6]} intensity={1.5} castShadow />
              <directionalLight position={[-6,-4,-4]} intensity={0.4} color="#4060ff" />
              <SpinningMesh geometry={remoteGeom} spin={false} />
              <OrbitControls makeDefault enableDamping dampingFactor={0.05} />
              {sync && <CameraSync {...sync} />}
            </Canvas>
          </ErrorBoundary>
        ) : (
          <div className="canvas-empty">
            <div className="canvas-empty-icon">⬡</div>
            <div className="canvas-empty-text">loading…</div>
          </div>
        )}
        {compareResult && (
          <div className="viewer-label">
            ABC-{compareResult.model_id} · score {compareResult.score.toFixed(3)}
          </div>
        )}
      </div>
    </div>
  );
}

// ─── Split feature viewer (query | comparison voxel features) ─

function SplitFeatureViewer({ queryData, queryFile, compareData, compareResult,
                              channel, loading, alignMatrix, sync = null }) {
  return (
    <div className="viewers-row">
      <div className="viewer-half">
        <FeatureMapView
          data={queryData}
          channel={channel}
          loading={loading.query}
          queryFile={queryFile}
          alignMatrix={alignMatrix}
          label="Query"
          sync={sync}
        />
      </div>
      <div className="viewer-half">
        <FeatureMapView
          data={compareData}
          channel={channel}
          loading={loading.compare}
          queryFile={compareResult}
          label={compareResult ? `ABC-${compareResult.model_id}` : null}
          sync={sync}
        />
      </div>
    </div>
  );
}

// ─── Main App ─────────────────────────────────────────────────

export default function App() {
  const [results,       setResults]       = useState([]);
  const [selectedId,    setSelectedId]    = useState(null);
  const [compareId,     setCompareId]     = useState(null);
  const [compareResult, setCompareResult] = useState(null);
  const [searching,     setSearching]     = useState(false);
  const [error,         setError]         = useState(null);
  const [isDragOver,    setIsDragOver]    = useState(false);
  const [embedder,      setEmbedder]      = useState("fused");
  const [resultCount,   setResultCount]   = useState(20);
  const [embedderUsed,  setEmbedderUsed]  = useState(null);
  const [indexStats,    setIndexStats]    = useState(null);
  const [comment,       setComment]       = useState("");
  const [saving,        setSaving]        = useState(false);
  const [saveMsg,       setSaveMsg]       = useState(null);

  // ── Feature-map state ──────────────────────────────────────
  const [viewMode,       setViewMode]       = useState("model");
  const [featureData,    setFeatureData]    = useState(null);
  const [featureDataB,   setFeatureDataB]   = useState(null);
  const [featChannel,    setFeatChannel]    = useState("VAD");
  const [featResolution, setFeatResolution] = useState(16);
  const [featLoading,    setFeatLoading]    = useState(false);
  const [featLoadingB,   setFeatLoadingB]   = useState(false);
  const [legendOpen,     setLegendOpen]     = useState(false);

  // ── Compare-mode state ─────────────────────────────────────
  const [compareMode, setCompareMode] = useState("mesh");      // "mesh" | "features"
  const [alignMatrix, setAlignMatrix] = useState(null);
  const [aligning,    setAligning]    = useState(false);
  const [alignStats,  setAlignStats]  = useState(null);
  const [alignError,  setAlignError]  = useState(null);

  // ── Camera sync state (NEW) ───────────────────────────────
  // cameraSync default ON: comparison is the primary use case for the
  // checkbox, and keeping both viewers in lockstep is what makes side-by-
  // side comparison actually useful. The user can opt out with the
  // checkbox when they want to inspect a single mesh independently.
  const [cameraSync, setCameraSync] = useState(true);
  const [sharedView, setSharedView] = useState(null);  // {position, target, zoom} | null

  const fileInputRef = useRef();
  const { geometry: queryGeom, file: queryFile, load: loadLocal } = useLocalMesh();

  const selected   = results.find(r => r.model_id === selectedId) ?? results[0] ?? null;
  const comparing  = compareId !== null;

  const { geometry: mainGeom, loading: mainLoading } = useRemoteMesh(
    !comparing && viewMode === "model" && selected
      ? `${API_BASE}${selected.mesh_url}`
      : null
  );
  const maxScore = results.length > 0 ? Math.max(...results.map(r => r.score)) : 1;

  // Compose the sync prop bundle once — passed down to all compare-mode
  // canvases. Only "live" when comparing (no point syncing standalone
  // single-viewer modes).
  const syncProps = useMemo(() => ({
    enabled: cameraSync && comparing,
    sharedView,
    setSharedView,
  }), [cameraSync, comparing, sharedView]);

  // ── Startup health check ───────────────────────────────────
  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then(r => r.json())
      .then(d => setIndexStats(d))
      .catch(() => {});
  }, []);

  // ── Clear stale state when query file changes ─────────────
  useEffect(() => {
    setFeatureData(null);
    setFeatureDataB(null);
    setAlignMatrix(null);
    setAlignStats(null);
    setAlignError(null);
    setSharedView(null);
  }, [queryFile]);

  // ── Clear comparison-target state when target changes ─────
  useEffect(() => {
    setFeatureDataB(null);
    setAlignMatrix(null);
    setAlignStats(null);
    setAlignError(null);
    setSharedView(null);
  }, [compareId]);

  // ── Fetch QUERY voxel features ────────────────────────────
  useEffect(() => {
    const wantFeatures =
      viewMode === "features" || (comparing && compareMode === "features");
    if (!wantFeatures) return;
    if (!queryFile) { setFeatureData(null); return; }

    let cancelled = false;
    setFeatLoading(true);
    const form = new FormData();
    form.append("file",       queryFile);
    form.append("resolution", featResolution);

    fetch(`${API_BASE}/features/voxelize`, { method: "POST", body: form })
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then(d => { if (!cancelled) { setFeatureData(d); setFeatLoading(false); } })
      .catch(() => { if (!cancelled) setFeatLoading(false); });

    return () => { cancelled = true; };
  }, [viewMode, queryFile, featResolution, comparing, compareMode]);

  // ── Fetch COMPARE voxel features ──────────────────────────
  useEffect(() => {
    if (!comparing || compareMode !== "features" || !compareResult) return;

    let cancelled = false;
    setFeatLoadingB(true);
    const form = new FormData();
    form.append("model_id",   compareResult.model_id);
    form.append("resolution", featResolution);

    fetch(`${API_BASE}/features/voxelize_by_id`, { method: "POST", body: form })
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then(d => { if (!cancelled) { setFeatureDataB(d); setFeatLoadingB(false); } })
      .catch(() => { if (!cancelled) setFeatLoadingB(false); });

    return () => { cancelled = true; };
  }, [comparing, compareMode, compareResult, featResolution]);

  // ── File handling ──────────────────────────────────────────
  const handleFile = useCallback((f) => {
    if (!f) return;
    loadLocal(f);
    setResults([]); setSelectedId(null); setError(null);
    setEmbedderUsed(null); setCompareId(null); setCompareResult(null);
    setComment(""); setSaveMsg(null);
  }, [loadLocal]);

  const onDrop = (e) => {
    e.preventDefault(); setIsDragOver(false);
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  };

  // ── Search ─────────────────────────────────────────────────
  const runSearch = async () => {
    if (!queryFile) return;
    setSearching(true); setError(null);
    setCompareId(null); setCompareResult(null); setSaveMsg(null);
    const form = new FormData();
    form.append("file", queryFile);
    form.append("k",    resultCount);
    form.append("embedder", embedder);
    try {
      const res  = await fetch(`${API_BASE}/search/upload`, { method:"POST", body:form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setResults(data.results ?? []);
      setEmbedderUsed(data.embedder_used ?? null);
      setSelectedId(data.results?.[0]?.model_id ?? null);
    } catch(err) {
      setError(err.message);
    } finally {
      setSearching(false);
    }
  };

  // ── Compare ────────────────────────────────────────────────
  const handleCompare = (result) => {
    if (compareId === result.model_id) {
      setCompareId(null); setCompareResult(null);
    } else {
      setCompareId(result.model_id); setCompareResult(result); setSaveMsg(null);
    }
  };
  const clearCompare = () => {
    setCompareId(null); setCompareResult(null);
    setComment(""); setSaveMsg(null);
    setAlignMatrix(null); setAlignStats(null); setAlignError(null);
    setCompareMode("mesh");
    setSharedView(null);
  };

  // ── Align ─────────────────────────────────────────────────
  // rotation_only is no longer exposed in the UI — the API param remains
  // available for programmatic callers, but the checkbox now governs
  // camera synchronisation instead.
  const runAlign = async () => {
    if (!queryFile || !compareResult) return;
    setAligning(true); setAlignError(null);
    const form = new FormData();
    form.append("source_file",     queryFile);
    form.append("target_model_id", compareResult.model_id);
    form.append("n_points",        "4096");
    form.append("trimmed_ratio",   "0.8");
    try {
      const res  = await fetch(`${API_BASE}/align`, { method:"POST", body:form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setAlignMatrix(data.matrix);
      setAlignStats({
        rms_initial: data.rms_initial,
        rms_pca:     data.rms_pca,
        rms_final:   data.rms_final,
        iterations:  data.iterations,
        target_cached: !!data.target_cached,
      });
    } catch(err) {
      setAlignError(err.message);
    } finally {
      setAligning(false);
    }
  };

  const resetAlign = () => {
    setAlignMatrix(null);
    setAlignStats(null);
    setAlignError(null);
  };

  // ── Feedback ───────────────────────────────────────────────
  const saveFeedback = async () => {
    if (!queryFile || !compareResult) return;
    setSaving(true); setSaveMsg(null);
    const form = new FormData();
    form.append("query_file", queryFile);
    form.append("metadata", JSON.stringify({
      comment,
      query:       { filename: queryFile.name, size_bytes: queryFile.size },
      comparison:  { model_id: compareResult.model_id, name: compareResult.name,
                     score: compareResult.score, n_vertices: compareResult.n_vertices,
                     n_faces: compareResult.n_faces, mesh_url: compareResult.mesh_url },
      alignment: alignStats ? {
        rms_initial: alignStats.rms_initial,
        rms_pca:     alignStats.rms_pca,
        rms_final:   alignStats.rms_final,
        iterations:  alignStats.iterations,
        target_cached: alignStats.target_cached,
      } : null,
      camera_sync: cameraSync,
      search_context: {
        embedder_requested: embedder, embedder_used: embedderUsed, k: resultCount,
        all_results: results.map((r, i) => ({
          rank: i+1, model_id: r.model_id, score: r.score,
          n_vertices: r.n_vertices, n_faces: r.n_faces,
        })),
      },
    }));
    try {
      const res  = await fetch(`${API_BASE}/feedback`, { method:"POST", body:form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setSaveMsg({ ok: true,  text: `Saved — ${data.feedback_id}` });
    } catch(err) {
      setSaveMsg({ ok: false, text: err.message });
    } finally {
      setSaving(false);
    }
  };

  // Legend visible only when a feature view is active and toggled on.
  const showLegend = legendOpen && (
    (viewMode === "features" && !comparing) ||
    (comparing && compareMode === "features")
  );

  // ── Render ─────────────────────────────────────────────────
  return (
    <>
      <style dangerouslySetInnerHTML={{ __html: CSS }} />
      <div className="app">

        {/* ── Header ── */}
        <header className="header">
          <div className="header-logo">⬡ CADFind</div>
          {comparing && <div className="compare-badge">⇄ Compare mode</div>}
          {(!comparing && viewMode === "features") && (
            <div className="compare-badge" style={{ background:"rgba(240,155,90,.15)",
              border:"1px solid rgba(240,155,90,.35)", color:"var(--accent2)" }}>
              ◈ Feature map
            </div>
          )}
          {(comparing && compareMode === "features") && (
            <div className="compare-badge" style={{ background:"rgba(240,155,90,.15)",
              border:"1px solid rgba(240,155,90,.35)", color:"var(--accent2)" }}>
              ◈ Feature comparison
            </div>
          )}
          {alignMatrix && (
            <div className="compare-badge" style={{ background:"rgba(96,165,250,.15)",
              border:"1px solid rgba(96,165,250,.35)", color:"var(--blue)" }}>
              ⊕ Aligned
            </div>
          )}
          {comparing && cameraSync && (
            <div className="compare-badge" style={{ background:"rgba(96,165,250,.15)",
              border:"1px solid rgba(96,165,250,.35)", color:"var(--blue)" }}>
              ⇄ Sync
            </div>
          )}
          <div className="header-sep" />
          {indexStats && (
            <div className="header-stat">
              index:{" "}
              {Object.entries(indexStats.indices || {}).map(([n, v]) => (
                <span key={n}>&nbsp;{n}:{v.n_vectors}</span>
              ))}
            </div>
          )}
          {embedderUsed && (
            <div className="header-stat" style={{ marginLeft:16 }}>
              via <span>{embedderUsed}</span>
            </div>
          )}
        </header>

        {/* ── Left panel ── */}
        <aside className="panel">
          <div
            className={`drop-zone${isDragOver ? " drag-over" : ""}`}
            onDragOver={e => { e.preventDefault(); setIsDragOver(true); }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={onDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            <input ref={fileInputRef} type="file" accept=".stl,.obj,.ply"
              style={{ display:"none" }} onChange={e => handleFile(e.target.files[0])} />
            {queryGeom ? (
              <div className="mesh-preview">
                <ErrorBoundary>
                  <Canvas camera={{ position:[0,0,2.5], fov:45 }}
                    gl={{ antialias:true, alpha:true }}
                    style={{ width:"100%", height:"100%" }}>
                    <Scene geometry={queryGeom} interactive spin />
                  </Canvas>
                </ErrorBoundary>
              </div>
            ) : (
              <>
                <div className="drop-icon">⬡</div>
                <div className="drop-label">
                  <strong>Drop mesh here</strong>STL · OBJ · PLY
                </div>
              </>
            )}
            {queryFile && (
              <div style={{ fontSize:9, color:"var(--muted)", textAlign:"center", marginTop:2 }}>
                {queryFile.name}
              </div>
            )}
          </div>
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
            <button className="search-btn" onClick={runSearch}
              disabled={!queryFile || searching}>
              {searching ? <><span className="spinner" />&nbsp;Searching…</> : "Search"}
            </button>
          </div>
          <div className="results-panel">
            {results.length > 0 && (
              <div className="results-header">
                Results <span className="count">{results.length}</span>
                {comparing && (
                  <span style={{ marginLeft:"auto", color:"var(--green)", fontSize:9 }}>
                    click ⇄ to change
                  </span>
                )}
              </div>
            )}
            {results.map(r => (
              <ResultCard
                key={r.model_id} result={r}
                isActive={r.model_id === selectedId}
                isCompared={r.model_id === compareId}
                onClick={() => setSelectedId(r.model_id)}
                onCompare={handleCompare}
                maxScore={maxScore}
              />
            ))}
          </div>
        </aside>

        {/* ── Main canvas area ── */}
        <main className="canvas-area">

          {/* ── Top tab bar (non-compare mode) ── */}
          {!comparing && (
            <div className="view-tab-bar">
              <button
                className={`view-tab-btn${viewMode === "model" ? " active" : ""}`}
                onClick={() => setViewMode("model")}
              >3D Model</button>
              <button
                className={`view-tab-btn${viewMode === "features" ? " active" : ""}`}
                onClick={() => setViewMode("features")}
              >◈ Feature Map</button>

              {viewMode === "features" && (
                <>
                  <div className="tab-divider" />
                  <FeatureControls
                    channel={featChannel} setChannel={setFeatChannel}
                    resolution={featResolution} setResolution={setFeatResolution}
                    helpOpen={legendOpen} setHelpOpen={setLegendOpen}
                  />
                </>
              )}
            </div>
          )}

          {/* ── Compare-mode sub-tab bar ── */}
          {comparing && (
            <div className="compare-sub-bar">
              <button
                className={`view-tab-btn${compareMode === "mesh" ? " active" : ""}`}
                onClick={() => setCompareMode("mesh")}
              >Meshes</button>
              <button
                className={`view-tab-btn${compareMode === "features" ? " active" : ""}`}
                onClick={() => setCompareMode("features")}
              >◈ Feature Maps</button>

              {compareMode === "features" && (
                <>
                  <div className="tab-divider" />
                  <FeatureControls
                    channel={featChannel} setChannel={setFeatChannel}
                    resolution={featResolution} setResolution={setFeatResolution}
                    helpOpen={legendOpen} setHelpOpen={setLegendOpen}
                  />
                </>
              )}
            </div>
          )}

          {/* ── Legend (only when toggled in a feature view) ── */}
          {showLegend && <FeatureLegend />}

          {/* ── Standalone Feature-map view ── */}
          {viewMode === "features" && !comparing && (
            <FeatureMapView
              data={featureData}
              channel={featChannel}
              loading={featLoading}
              queryFile={queryFile}
            />
          )}

          {/* ── Standalone Model view (no compare) ── */}
          {!comparing && viewMode === "model" && (
            <>
              {mainLoading && (
                <div style={{ position:"absolute", bottom:0, left:0, height:2,
                  width:"60%", background:"var(--accent)", zIndex:100 }} />
              )}
              {mainGeom ? (
                <ErrorBoundary>
                  <Canvas camera={{ position:[0,0,3], fov:50 }} gl={{ antialias:true }} shadows
                    style={{ width:"100%", flex:1 }}>
                    <color attach="background" args={["#0a0a0f"]} />
                    <ambientLight intensity={0.3} />
                    <directionalLight position={[8,10,6]} intensity={1.5} castShadow
                      shadow-mapSize={[2048,2048]} />
                    <directionalLight position={[-6,-4,-4]} intensity={0.4} color="#4060ff" />
                    <pointLight position={[0,4,0]} intensity={0.6} color="#ff8040" />
                    <SpinningMesh geometry={mainGeom} spin={false} />
                    <OrbitControls makeDefault enableDamping dampingFactor={0.05}
                      minDistance={1} maxDistance={10} />
                  </Canvas>
                </ErrorBoundary>
              ) : (
                <div className="canvas-empty" style={{ flex:1 }}>
                  <div className="canvas-empty-icon">⬡</div>
                  <div className="canvas-empty-text">
                    {results.length > 0
                      ? "Select a result to preview\nor click ⇄ to compare"
                      : "Upload a mesh and search\nto find similar CAD models"}
                  </div>
                </div>
              )}
              {selected && (
                <div className="canvas-overlay">
                  <div className="canvas-badge"><span>ABC-{selected.model_id}</span></div>
                  <div className="canvas-badge">score <span>{selected.score.toFixed(4)}</span></div>
                  <div className="canvas-badge">{selected.n_vertices.toLocaleString()} verts</div>
                  <div className="canvas-badge" style={{ fontSize:9 }}>drag · scroll to zoom</div>
                </div>
              )}
            </>
          )}

          {/* ── Compare views (mesh | features) + bottom controls ── */}
          {comparing && (
            <>
              {compareMode === "mesh" ? (
                <SplitMeshViewer
                  queryGeom={queryGeom}
                  compareResult={compareResult}
                  alignMatrix={alignMatrix}
                  sync={syncProps}
                />
              ) : (
                <SplitFeatureViewer
                  queryData={featureData}
                  queryFile={queryFile}
                  compareData={featureDataB}
                  compareResult={compareResult}
                  channel={featChannel}
                  loading={{ query: featLoading, compare: featLoadingB }}
                  alignMatrix={alignMatrix}
                  sync={syncProps}
                />
              )}

              <div className="feedback-bar">
                <div className="align-group">
                  <div className="align-row">
                    <button className="align-btn" onClick={runAlign}
                      disabled={!queryFile || aligning}>
                      {aligning ? <><span className="spinner" />&nbsp;Aligning…</> : "⊕ Align"}
                    </button>
                    {alignMatrix && (
                      <button className="align-btn reset" onClick={resetAlign}>
                        Reset
                      </button>
                    )}
                    {/*
                      ⇄ Sync cameras — when on, rotating/zooming/panning
                      either viewer updates both in lockstep. Default ON
                      because side-by-side comparison is the main reason
                      to be in compare mode at all.
                    */}
                    <label className={`align-check${cameraSync ? " on" : ""}`}
                      title="Synchronise camera movement between the two viewers — rotating, zooming or panning either side updates both in lockstep.">
                      <input type="checkbox"
                        checked={cameraSync}
                        onChange={e => setCameraSync(e.target.checked)} />
                      ⇄ Sync cameras
                    </label>
                  </div>
                  {alignStats && (
                    <div className="align-stats">
                      RMS: <b>{fmtNum(alignStats.rms_initial)}</b>
                      &nbsp;→ PCA <b>{fmtNum(alignStats.rms_pca)}</b>
                      &nbsp;→ ICP <span className="rms-final">{fmtNum(alignStats.rms_final)}</span>
                      &nbsp;· <b>{alignStats.iterations}</b> iters
                      {alignStats.target_cached ? <> · <b>cached</b></> : null}
                    </div>
                  )}
                  {alignError && (
                    <div className="feedback-error">✗ {alignError}</div>
                  )}
                </div>

                <textarea
                  className="feedback-textarea"
                  placeholder="Add a comparison note…"
                  value={comment}
                  onChange={e => setComment(e.target.value)}
                  rows={2}
                />
                <div className="feedback-actions">
                  <button className="save-btn" onClick={saveFeedback}
                    disabled={saving || !queryFile || !compareResult}>
                    {saving ? "Saving…" : "💾 Save feedback"}
                  </button>
                  <button className="clear-compare-btn" onClick={clearCompare}>
                    ✕ Exit compare
                  </button>
                  {saveMsg && (
                    <div className={saveMsg.ok ? "feedback-saved" : "feedback-error"}>
                      {saveMsg.ok ? "✓ " : "✗ "}{saveMsg.text}
                    </div>
                  )}
                </div>
              </div>
            </>
          )}

        </main>
      </div>
    </>
  );
}