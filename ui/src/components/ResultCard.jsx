import { useRef, useEffect, useState } from "react";
import { ChevronRight, Box } from "lucide-react";
import { API_BASE } from "../constants";
import { cached, thumbnail } from "../utils/studio";
import { loadGeometryFromUrl } from "../utils/meshLoader";

export function Preview({ model }) {
  const ref = useRef();
  const url = API_BASE + model.mesh_url;
  const [src, set] = useState(cached(url));
  useEffect(() => {
    if (cached(url)) {
      set(cached(url));
      return;
    }
    const abort = new AbortController();
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      loadGeometryFromUrl(url, { signal: abort.signal })
        .then((g) => {
          try {
            if (!abort.signal.aborted) set(thumbnail(url, g));
          } finally {
            g.dispose();
          }
        })
        .catch(() => {});
    });
    observer.observe(ref.current);
    return () => {
      observer.disconnect();
      abort.abort();
    };
  }, [url]);
  return (
    <div ref={ref} className="preview">
      {src ? <img src={src} alt="" /> : <Box size={24} />}
    </div>
  );
}

export default function ResultCard({ result: r, onClick }) {
  return (
    <button className="result" onClick={onClick}>
      <Preview model={r} />
      <span className="result-copy">
        <strong>{r.name}</strong>
        <small>
          {r.model_id} <i /> {r.n_faces.toLocaleString("ru-RU")} граней
        </small>
      </span>
      <span
        className="score"
        title={
          r.geometry
            ? "После уточнения по поверхности"
            : "Оценка по дескрипторам"
        }
      >
        {r.score.toFixed(3)}
        <span>
          <b style={{ width: Math.max(0, r.score) * 100 + "%" }} />
        </span>
      </span>
      <ChevronRight size={17} />
    </button>
  );
}
