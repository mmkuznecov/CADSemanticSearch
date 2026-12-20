import { useState, useEffect } from "react";
import { API_BASE } from "../constants";

/**
 * Fetch /features/voxelize (uploaded file) or /features/voxelize_by_id
 * (catalogue model). Pass exactly one of `file` or `modelId`.
 *
 * Returns { data, loading, error }.
 *
 *   data.channels   : [string]
 *   data.positions  : flat int array (x0,y0,z0, x1,y1,z1, ...) length 3*n
 *   data.features   : { channelName: [n floats] }
 *   data.resolution : int
 *   data.n_voxels   : int
 *   data.bbox_scale : float  (mesh-bbox max edge before normalisation)
 *
 * The `enabled` flag lets the caller gate the request without unmounting
 * the consumer — useful when the user toggles between mesh / feature view.
 */
export default function useFeatureData({ file, modelId, resolution, enabled }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!enabled) {
      setData(null);
      return;
    }
    if (!file && !modelId) {
      setData(null);
      return;
    }

    const ctrl = new AbortController();
    let cancelled = false;
    setLoading(true);
    setData(null);
    setError(null);

    const form = new FormData();
    form.append("resolution", String(resolution));

    let endpoint;
    if (file) {
      form.append("file", file);
      endpoint = "/features/voxelize";
    } else {
      form.append("model_id", modelId);
      endpoint = "/features/voxelize_by_id";
    }

    fetch(`${API_BASE}${endpoint}`, {
      method: "POST",
      body: form,
      signal: ctrl.signal,
    })
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((d) => {
        if (!cancelled) setData(d);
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
  }, [enabled, file, modelId, resolution]);

  return { data, loading, error };
}
