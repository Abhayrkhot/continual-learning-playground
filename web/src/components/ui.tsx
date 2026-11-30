import type { ReactNode } from "react";
import { pct } from "../lib/format";

const STATUS_TONE: Record<string, string> = {
  succeeded: "good",
  failed: "bad",
  cancelled: "warn",
  cancelling: "warn",
  running: "info",
  queued: "",
};

export function StatusBadge({ status }: { status: string }) {
  return <span className={`badge ${STATUS_TONE[status] ?? ""}`}>{status}</span>;
}

export function Outcome({
  correct,
  failure,
}: {
  correct: boolean | null;
  failure?: string | null;
}) {
  if (correct === null) return <span className="badge warn">error</span>;
  return correct ? (
    <span className="badge good">correct</span>
  ) : (
    <span className="badge bad" title={failure ?? undefined}>
      {failure ?? "wrong"}
    </span>
  );
}

export function ProgressBar({ done, total }: { done: number; total: number }) {
  const frac = total ? Math.min(1, done / total) : 0;
  return (
    <div
      className="progress"
      role="progressbar"
      aria-valuenow={done}
      aria-valuemin={0}
      aria-valuemax={total}
      aria-label={`${done} of ${total} samples`}
    >
      <div style={{ width: `${frac * 100}%` }} />
    </div>
  );
}

export function StatCard({
  label,
  value,
  sub,
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
}) {
  return (
    <div className="card">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {sub ? <div className="sub">{sub}</div> : null}
    </div>
  );
}

export function AccuracyCard({
  label,
  block,
}: {
  label: string;
  block: { accuracy: number; n: number; correct: number; ci95: number[] };
}) {
  const [lo, hi] = block.ci95;
  return (
    <StatCard
      label={label}
      value={pct(block.accuracy)}
      sub={
        <>
          {block.correct.toLocaleString()} / {block.n.toLocaleString()} · 95% CI {pct(lo)} to{" "}
          {pct(hi)}
        </>
      }
    />
  );
}

export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  const msg = error instanceof Error ? error.message : String(error);
  return (
    <div className="error-box" role="alert">
      {msg}
    </div>
  );
}

export function Loading({ what = "Loading" }: { what?: string }) {
  return <div className="empty">{what}…</div>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}
