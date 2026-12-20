import {
  FEATURE_CHANNELS,
  FEAT_RES_OPTIONS,
  CHANNEL_LABELS,
  CHANNEL_HELP,
} from "../constants";

/**
 * Channel selector and resolution dropdown for the feature views.
 * Renders a hint paragraph for the active channel below.
 */
export default function FeatureControls({
  channel,
  setChannel,
  resolution,
  setResolution,
}) {
  return (
    <div>
      <div className="feature-controls">
        <select
          value={resolution}
          onChange={(e) => setResolution(parseInt(e.target.value, 10))}
          aria-label="Voxel resolution"
        >
          {FEAT_RES_OPTIONS.map((r) => (
            <option key={r} value={r}>
              {r}³
            </option>
          ))}
        </select>

        {FEATURE_CHANNELS.map((c) => (
          <button
            key={c}
            className={`channel-btn ${c === channel ? "active" : ""}`}
            onClick={() => setChannel(c)}
            title={CHANNEL_LABELS[c]}
          >
            {c}
          </button>
        ))}
      </div>
      <p className="help muted" style={{ marginTop: 6 }}>
        {CHANNEL_HELP[channel]}
      </p>
    </div>
  );
}
