import { useEffect, useMemo, useState } from "react";

export default function useCameraSync(enabled) {
  const [sharedView, setSharedView] = useState(null);

  useEffect(() => {
    if (!enabled) setSharedView(null);
  }, [enabled]);

  return useMemo(
    () => (enabled ? { sharedView, setSharedView, enabled } : null),
    [sharedView, enabled],
  );
}
