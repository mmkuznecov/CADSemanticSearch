/** Compact human-readable formatting for the result cards / metrics rows. */
export function fmtNum(v) {
    if (v === undefined || v === null || Number.isNaN(v)) return "—";
    const a = Math.abs(v);
    if (a === 0) return "0";
    if (a < 1e-3) return v.toExponential(1);
    if (a < 10)   return v.toFixed(3);
    if (a < 1e4)  return v.toFixed(1);
    return v.toExponential(2);
  }
  
  /** Integer with thousands separators. */
  export function fmtInt(v) {
    if (v === undefined || v === null || Number.isNaN(v)) return "—";
    return Math.round(v).toLocaleString();
  }
  