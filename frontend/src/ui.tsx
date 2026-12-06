import { Component, type ErrorInfo, type ReactNode } from "react";

export type Tone = "neutral" | "brand" | "info" | "warn" | "critical";

export class ErrorBoundary extends Component<
  { children: ReactNode; label?: string },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("UI ErrorBoundary caught:", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <section className="panel" role="alert" style={{ margin: 24 }}>
          <header className="panel-head">
            <div>
              <h2>Something went wrong{this.props.label ? ` in ${this.props.label}` : ""}</h2>
              <p className="panel-sub">
                A rendering error occurred. Reload or switch views to continue.
              </p>
            </div>
            <button
              className="primary"
              onClick={() => this.setState({ error: null })}
            >
              Retry
            </button>
          </header>
          <p className="state state-error">{this.state.error.message}</p>
        </section>
      );
    }
    return this.props.children;
  }
}

export function State({
  error,
  label = "Loading store data…",
}: {
  error?: string;
  label?: string;
}) {
  return (
    <div className={error ? "state state-error" : "state"} role="status">
      {error || label}
    </div>
  );
}

export function Panel({
  title,
  subtitle,
  aside,
  children,
  className = "",
}: {
  title: string;
  subtitle?: string;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className}`.trim()}>
      <header className="panel-head">
        <div>
          <h2>{title}</h2>
          {subtitle && <p className="panel-sub">{subtitle}</p>}
        </div>
        {aside && <div className="panel-aside">{aside}</div>}
      </header>
      {children}
    </section>
  );
}

export function Badge({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: Tone;
}) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

export function Metric({
  label,
  value,
  hint,
  tone = "neutral",
}: {
  label: string;
  value: ReactNode;
  hint?: string;
  tone?: Tone;
}) {
  return (
    <div className={`metric metric-${tone}`}>
      <div className="metric-top">
        <span>{label}</span>
      </div>
      <strong>{value}</strong>
      {hint && <small className="metric-hint">{hint}</small>}
    </div>
  );
}

export function Table({
  heads,
  rows,
  numericCols = [],
  emptyText = "No matching records.",
  bounded,
}: {
  heads: string[];
  rows: ReactNode[][];
  numericCols?: number[];
  emptyText?: string;
  bounded?: "sm" | "md";
}) {
  if (!rows.length) {
    return <p className="state">{emptyText}</p>;
  }
  const numSet = new Set(numericCols);
  const scrollClass =
    bounded === "sm"
      ? "table-scroll bounded-sm"
      : bounded === "md"
        ? "table-scroll bounded"
        : "table-scroll";
  return (
    <div className={scrollClass}>
      <table>
        <thead>
          <tr>
            {heads.map((h, i) => (
              <th key={h} className={numSet.has(i) ? "num" : undefined}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j} className={numSet.has(j) ? "num" : undefined}>
                  {v}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
