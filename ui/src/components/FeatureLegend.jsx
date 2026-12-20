import { CHANNEL_LABELS } from "../constants";

/** Small floating gradient legend for the feature-map viewers. */
export default function FeatureLegend({ channel, range }) {
  return (
    <div className="feature-legend">
      <span className="muted">мин</span>
      <div className="gradient" />
      <span className="muted">макс</span>
      <span style={{ marginLeft: 8 }} className="mono">
        {CHANNEL_LABELS[channel] || channel}
      </span>
      {range && (
        <span className="dim mono" style={{ marginLeft: 6 }}>
          [{range[0].toExponential(1)} … {range[1].toExponential(1)}]
        </span>
      )}
    </div>
  );
}
