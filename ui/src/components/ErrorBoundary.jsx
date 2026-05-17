import { Component } from "react";

/**
 * Catches render errors inside <Canvas> trees so a single bad geometry
 * doesn't take down the whole app. Always renders into the fallback
 * div with class .error-fallback (see styles.css).
 */
export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }
  static getDerivedStateFromError(err) {
    return { hasError: true, message: err?.message || String(err) };
  }
  componentDidCatch(err, info) {
    // eslint-disable-next-line no-console
    console.error("ErrorBoundary caught:", err, info);
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="error-fallback">
          <div>
            <div>⚠️ Render error</div>
            <div className="dim mono" style={{ marginTop: 6 }}>
              {this.state.message}
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
