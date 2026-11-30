import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api, type ResultRow, unwrap } from "../api/client";
import { SampleDrawer } from "../components/SampleDrawer";
import {
  AccuracyCard,
  ErrorBox,
  Loading,
  Outcome,
  ProgressBar,
  StatCard,
  StatusBadge,
} from "../components/ui";
import { type Column, VirtualTable } from "../components/VirtualTable";
import { Chart, type ChartOption } from "../lib/Chart";
import { duration, num, pct } from "../lib/format";
import { useRunProgress } from "../lib/useRunProgress";

type Block = {
  n: number;
  correct: number;
  accuracy: number;
  ci95: number[];
  failures: Record<string, number>;
  truncated?: number;
  canonical_format?: number;
  mean_completion_tokens?: number;
};
type Summary = {
  overall: Block;
  primary?: Block;
  suites: Record<string, Block>;
  categories: Record<string, Block>;
  service?: {
    wall_seconds?: number;
    latency_ms_p50?: number;
    latency_ms_p95?: number;
    rows?: number;
  };
};

const COLUMNS: Column<ResultRow>[] = [
  {
    key: "id",
    header: "Sample",
    width: "minmax(180px, 2fr)",
    render: (r) => <span className="mono">{r.sample_id}</span>,
  },
  { key: "suite", header: "Suite", width: "130px", render: (r) => r.suite },
  { key: "cat", header: "Category", width: "150px", render: (r) => r.category ?? "" },
  {
    key: "out",
    header: "Outcome",
    width: "minmax(160px, 1fr)",
    render: (r) =>
      r.error ? (
        <span className="badge warn">backend error</span>
      ) : (
        <Outcome correct={r.correct} failure={r.failure_kind} />
      ),
  },
  { key: "tok", header: "Tokens", width: "70px", render: (r) => num(r.completion_tokens) },
  {
    key: "lat",
    header: "Latency",
    width: "80px",
    render: (r) => (r.latency_ms ? `${Math.round(r.latency_ms)} ms` : ""),
  },
];

function failureChart(summary: Summary): ChartOption {
  const suites = Object.keys(summary.suites);
  const kinds = [...new Set(suites.flatMap((s) => Object.keys(summary.suites[s]?.failures ?? {})))];
  return {
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
    legend: { type: "scroll", bottom: 0 },
    grid: { left: 110, right: 20, top: 10, bottom: 50 },
    xAxis: {
      type: "value",
      name: "share of suite",
      axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` },
    },
    yAxis: { type: "category", data: suites },
    series: kinds.map((k) => ({
      name: k,
      type: "bar",
      stack: "f",
      data: suites.map((s) => {
        const b = summary.suites[s];
        return b ? (b.failures[k] ?? 0) / b.n : 0;
      }),
    })),
  };
}

export function RunPage() {
  const { runId = "" } = useParams();
  const nav = useNavigate();
  const qc = useQueryClient();
  const run = useQuery({
    queryKey: ["run", runId],
    queryFn: async () =>
      unwrap(await api.GET("/api/runs/{run_id}", { params: { path: { run_id: runId } } })),
  });
  const live = useRunProgress(runId, run.data?.status);
  const results = useQuery({
    queryKey: ["results", runId, run.data?.status],
    enabled: Boolean(run.data),
    queryFn: async () =>
      unwrap(
        await api.GET("/api/runs/{run_id}/results", {
          params: { path: { run_id: runId }, query: { limit: 10000 } },
        }),
      ).items,
  });
  const failures = useQuery({
    queryKey: ["failures", runId, run.data?.status],
    enabled: run.data?.status === "succeeded",
    queryFn: async () =>
      unwrap(await api.GET("/api/runs/{run_id}/failures", { params: { path: { run_id: runId } } })),
  });
  const cancel = useMutation({
    mutationFn: async () =>
      unwrap(await api.POST("/api/runs/{run_id}/cancel", { params: { path: { run_id: runId } } })),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["run", runId] }),
  });
  const del = useMutation({
    mutationFn: async () =>
      api.DELETE("/api/runs/{run_id}", { params: { path: { run_id: runId } } }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["runs"] });
      nav("/");
    },
  });

  const [suite, setSuite] = useState<string>("");
  const [outcome, setOutcome] = useState<"all" | "wrong" | "correct">("all");
  const [kind, setKind] = useState<string>("");
  const [selected, setSelected] = useState<string | null>(null);

  const rows = useMemo(
    () =>
      (results.data ?? []).filter(
        (r) =>
          (!suite || r.suite === suite) &&
          (outcome === "all" || (outcome === "wrong" ? r.correct === false : r.correct === true)) &&
          (!kind || r.failure_kind === kind),
      ),
    [results.data, suite, outcome, kind],
  );

  if (run.isLoading) return <Loading what="Loading run" />;
  if (run.error || !run.data) return <ErrorBox error={run.error ?? "run not found"} />;
  const r = run.data;
  const summary = r.summary as Summary | null;
  const status = live?.status ?? r.status;
  const allKinds = [
    ...new Set((results.data ?? []).map((x) => x.failure_kind).filter(Boolean)),
  ] as string[];

  return (
    <>
      <div className="page-head">
        <h2>{r.name}</h2>
        <StatusBadge status={status} />
        {r.model_label ? <span className="badge info">{r.model_label}</span> : null}
        <span className="spacer" />
        {status === "queued" || status === "running" ? (
          <button type="button" onClick={() => cancel.mutate()}>
            Cancel
          </button>
        ) : (
          <button
            type="button"
            onClick={() => {
              if (window.confirm(`Delete run "${r.name}" and its results?`)) del.mutate();
            }}
          >
            Delete
          </button>
        )}
      </div>
      <ErrorBox error={cancel.error ?? del.error} />
      {status !== "succeeded" ? (
        <div className="panel">
          <ProgressBar done={live?.n_done ?? r.n_done} total={r.n_total} />
          <p className="muted">
            {(live?.n_done ?? r.n_done).toLocaleString()} of {r.n_total.toLocaleString()} samples
            {r.error ? ` · ${r.error}` : ""}
          </p>
        </div>
      ) : null}
      {summary ? (
        <>
          <div className="grid" style={{ marginBottom: 16 }}>
            {summary.primary ? (
              <AccuracyCard label="Primary (fc_unseen + bfcl_ast)" block={summary.primary} />
            ) : null}
            <AccuracyCard label="All samples" block={summary.overall} />
            {Object.entries(summary.suites).map(([name, b]) => (
              <AccuracyCard key={name} label={name} block={b} />
            ))}
            {summary.service?.wall_seconds ? (
              <StatCard
                label="Service wall time"
                value={`${summary.service.wall_seconds.toFixed(1)} s`}
                sub={`${num(summary.service.rows)} responses · p95 ${num(summary.service.latency_ms_p95)} ms`}
              />
            ) : (
              <StatCard label="Duration" value={duration(r.started_at, r.finished_at)} />
            )}
          </div>
          <div className="grid wide">
            <div className="panel">
              <h3>Failure kinds by suite</h3>
              <Chart
                option={failureChart(summary)}
                height={70 + 34 * Object.keys(summary.suites).length}
                label="Failure kinds by suite"
              />
            </div>
            <div className="panel">
              <h3>Root causes</h3>
              {failures.data ? (
                <table className="simple">
                  <thead>
                    <tr>
                      <th>Suite</th>
                      <th>Root cause</th>
                      <th>Share</th>
                      <th>Most affected</th>
                    </tr>
                  </thead>
                  <tbody>
                    {failures.data.groups.slice(0, 12).map((g) => (
                      <tr
                        key={`${g.suite}-${g.failure_kind}`}
                        className="clickable"
                        onClick={() => {
                          setSuite(g.suite);
                          setOutcome("wrong");
                          setKind(g.failure_kind);
                        }}
                      >
                        <td>{g.suite}</td>
                        <td>
                          <span className="badge bad">{g.failure_kind}</span>
                        </td>
                        <td>
                          {g.n} ({pct(g.share_of_failures, 0)})
                        </td>
                        <td className="mono muted">
                          {g.top_targets
                            .slice(0, 2)
                            .map((t) => `${t.target} (${t.n})`)
                            .join(", ")}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <Loading />
              )}
            </div>
          </div>
          <details className="panel">
            <summary>Accuracy by category</summary>
            <table className="simple" style={{ marginTop: 8 }}>
              <thead>
                <tr>
                  <th>Category</th>
                  <th>n</th>
                  <th>Accuracy</th>
                  <th>95% CI</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(summary.categories).map(([k, b]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    <td>{b.n}</td>
                    <td>{pct(b.accuracy)}</td>
                    <td className="muted">
                      {pct(b.ci95[0])} to {pct(b.ci95[1])}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        </>
      ) : null}
      <div className="panel">
        <div className="toolbar">
          <h3 style={{ margin: 0 }}>Samples</h3>
          <select
            aria-label="Suite filter"
            value={suite}
            onChange={(e) => setSuite(e.target.value)}
          >
            <option value="">all suites</option>
            {Object.keys(summary?.suites ?? {}).map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
          <fieldset className="tabs">
            <legend className="sr-only">Outcome filter</legend>
            {(["all", "wrong", "correct"] as const).map((o) => (
              <button
                type="button"
                key={o}
                aria-pressed={outcome === o}
                onClick={() => setOutcome(o)}
              >
                {o}
              </button>
            ))}
          </fieldset>
          <select
            aria-label="Failure kind filter"
            value={kind}
            onChange={(e) => setKind(e.target.value)}
          >
            <option value="">any failure</option>
            {allKinds.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
          <span className="muted" data-testid="row-count">
            {rows.length.toLocaleString()} rows
          </span>
          <span className="spacer" />
          <Link to={`/compare?a=${runId}`}>Compare with…</Link>
        </div>
        <ErrorBox error={results.error} />
        <VirtualTable
          rows={rows}
          columns={COLUMNS}
          rowKey={(x) => x.sample_id}
          onSelect={(x) => setSelected(x.sample_id)}
          selectedKey={selected}
          label="Samples"
        />
      </div>
      <SampleDrawer
        sampleId={selected}
        runA={runId}
        labelA={r.name}
        onClose={() => setSelected(null)}
      />
    </>
  );
}
