/**
 * Centered empty-state placeholder shown inside viewer panes when no
 * geometry / feature data is loaded yet. Subsumes ~4 inline copies
 * across the original App.jsx.
 */
export default function EmptyCanvas({ icon = "⬡", children, style }) {
  return (
    <div className="canvas-empty" style={style}>
      <div className="canvas-empty-icon">{icon}</div>
      <div className="canvas-empty-text">{children}</div>
    </div>
  );
}
