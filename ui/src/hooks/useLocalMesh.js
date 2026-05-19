import { useState, useCallback, useEffect } from "react";
import { loadGeometryFromFile } from "../utils/meshLoader";

/**
 * Load + parse + normalise an uploaded mesh File into a BufferGeometry.
 *
 * Returns { geometry, loading, error, load(file), clear() }.
 *
 * The hook disposes the previous geometry on replacement so we don't leak
 * GPU buffers across uploads.
 */
export default function useLocalMesh() {
  const [geometry, setGeometry] = useState(null);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState(null);

  const load = useCallback(async (file) => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const geo = await loadGeometryFromFile(file);
      setGeometry((prev) => { try { prev?.dispose?.(); } catch {} return geo; });
    } catch (e) {
      setError(e);
    } finally {
      setLoading(false);
    }
  }, []);

  const clear = useCallback(() => {
    setGeometry((prev) => { try { prev?.dispose?.(); } catch {} return null; });
    setError(null);
  }, []);

  // Clean up on unmount.
  useEffect(() => () => { try { geometry?.dispose?.(); } catch {} }, []); // eslint-disable-line

  return { geometry, loading, error, load, clear };
}
