import { useState, useEffect } from "react";
import { loadGeometryFromUrl } from "../utils/meshLoader";

/**
 * Fetch + parse + normalise a remote mesh URL.
 *
 *   const { geometry, loading, error } = useRemoteMesh(url);
 *
 * Passing `null` clears the current geometry. Disposes the previous
 * geometry on URL change to avoid GPU leaks. Aborts in-flight requests
 * when the URL changes or the component unmounts.
 */
export default function useRemoteMesh(url) {
  const [geometry, setGeometry] = useState(null);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState(null);

  useEffect(() => {
    if (!url) {
      setGeometry((prev) => { try { prev?.dispose?.(); } catch {} return null; });
      setError(null);
      return;
    }
    const ctrl = new AbortController();
    let cancelled = false;
    setLoading(true);
    setError(null);

    loadGeometryFromUrl(url, { signal: ctrl.signal })
      .then((geo) => {
        if (cancelled) { try { geo?.dispose?.(); } catch {} return; }
        setGeometry((prev) => { try { prev?.dispose?.(); } catch {} return geo; });
      })
      .catch((err) => {
        if (cancelled || err?.name === "AbortError") return;
        setError(err);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [url]);

  return { geometry, loading, error };
}
