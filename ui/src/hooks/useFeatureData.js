import { useState, useEffect } from "react";
import { request } from "../utils/api";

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
    if (!enabled || (!file && !modelId)) {
      setData(null);
      setError(null);
      setLoading(false);
      return;
    }

    const ctrl = new AbortController();
    setLoading(true);
    setData(null);
    setError(null);

    request(
      file ? "/features/voxelize" : "/features/voxelize_by_id",
      file ? { file, resolution } : { model_id: modelId, resolution },
      ctrl.signal,
    )
      .then((d) => {
        if (!ctrl.signal.aborted) setData(d);
      })
      .catch((err) => {
        if (!ctrl.signal.aborted) setError(err);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [enabled, file, modelId, resolution]);

  return { data, loading, error };
}
