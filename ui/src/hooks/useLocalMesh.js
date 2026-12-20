import { useState, useEffect } from "react";
import { loadGeometryFromFile, loadGeometryFromUrl } from "../utils/meshLoader";

export default function useMesh(source) {
  const [state, set] = useState({});
  useEffect(() => {
    const abort = new AbortController();
    const { signal } = abort;
    let geometry;
    if (!source) return;
    const task =
      typeof source === "string"
        ? loadGeometryFromUrl(source, { signal })
        : loadGeometryFromFile(source, signal);
    task
      .then((g) => {
        if (signal.aborted) {
          g.dispose();
          return;
        }
        geometry = g;
        set({ source, geometry });
      })
      .catch((e) => {
        if (!signal.aborted) set({ source, error: e.message });
      });
    return () => {
      abort.abort();
      geometry?.dispose();
    };
  }, [source]);
  return state.source === source ? state : { loading: !!source };
}
