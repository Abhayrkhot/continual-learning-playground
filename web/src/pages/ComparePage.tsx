import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { useSearchParams } from "react-router";
import { api, type CompareRow, type SuiteDelta, unwrap } from "../api/client";
import { SampleDrawer } from "../components/SampleDrawer";
import { Empty, ErrorBox, Loading, Outcome } from "../components/ui";
import { type Column, VirtualTable } from "../components/VirtualTable";
import { Chart, type ChartOption } from "../lib/Chart";
import { pct, pValue, signedPts } from "../lib/format";

type Filter = "all" | "fixed" | "broken" | "both_wrong" | "changed";

function change(r: CompareRow): Filter | "same" {
  if (!r.a_correct && r.b_correct) return "fixed";
  if (r.a_correct && !r.b_correct) return "broken";
  if (!r.a_correct && !r.b_correct) return r.a_failure !== r.b_failure ? "changed" : "both_wrong";
  return "same";
}

const COLUMNS: Column<CompareRow>[] = [
  {
    key: "id",
    header: "Sample",
    width: "minmax(180px, 2fr)",
    render: (r) => <span className="mono">{r.sample_id}</span>,
  },
  { key: "suite", header: "Suite", width: "120px", render: (r) => r.suite },
  { key: "cat", header: "Category", width: "150px", render: (r) => r.category ?? "" },
  {
    key: "a",
    header: "A",
    width: "minmax(150px, 1fr)",
    render: (r) => <Outcome correct={r.a_correct} failure={r.a_failure} />,
  },
  {
    key: "b",
    header: "B",
    width: "minmax(150px, 1fr)",
    render: (r) => <Outcome correct={r.b_correct} failure={r.b_failure} />,
  },
  {
    key: "chg",
    header: "Change",
    width: "100px",
    render: (r) => {
      const c = change(r);
      const tone = c === "fixed" ? "good" : c === "broken" ? "bad" : c === "changed" ? "warn" : "";
      return c === "same" ? (
        <span className="muted">same</span>
      ) : (
        <span className={`badge ${tone}`}>{c.replace("_", " ")}</span>
      );
    },
  },
];

function deltaChart(suites: SuiteDelta[]): ChartOption {
  const names = suites.map((s) => s.suite);
  return {
    tooltip: {
      trigger: "axis",
      formatter: (ps: { dataIndex: number }[]) => {
        const s = suites[ps[0]?.dataIndex ?? 0];
        return s
          ? `${s.suite}<br/>A ${pct(s.acc_a)} → B ${pct(s.acc_b)}<br/>${signedPts(s.delta)} (95% CI ${signedPts(s.ci95[0] ?? 0)} to ${signedPts(s.ci95[1] ?? 0)})<br/>${pValue(s.mcnemar_p)}`
          : "";
      },
    },
    grid: { left: 110, right: 30, top: 10, bottom: 30 },
    xAxis: {
      type: "value",
      axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(0)}` },
      name: "pts",
    },
    yAxis: { type: "category", data: names },
    series: [
      {
        type: "bar",
        data: suites.map((s) => ({
          value: s.delta,
          itemStyle: { color: s.delta >= 0 ? "#2f9e5b" : "#d0453a" },
        })),
        markLine: { silent: true, symbol: "none", data: [{ xAxis: 0 }] },
      },
    ],
  };
}

function RunPicker({
  value,
  onChange,
  label,
}: {
  value: string;
  onChange: (v: string) => void;
  label: string;
}) {
  const runs = useQuery({
    queryKey: ["runs", "eval-done"],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/runs", {
          params: { query: { kind: "eval", status: "succeeded", limit: 200 } },
        }),
      ),
  });
  return (
    <select aria-label={label} value={value} onChange={(e) => onChange(e.target.value)}>
      <option value="">{label}…</option>
      {(runs.data ?? []).map((r) => (
        <option key={r.id} value={r.id}>
          {r.name} {r.model_label ? `(${r.model_label})` : ""}
        </option>
      ))}
    </select>
  );
}

export function ComparePage() {
  const [params, setParams] = useSearchParams();
  const a = params.get("a") ?? "";
  const b = params.get("b") ?? "";
  const [filter, setFilter] = useState<Filter>("all");
  const [suite, setSuite] = useState("");
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const ready = Boolean(a && b);

  const summary = useQuery({
    queryKey: ["compare-summary", a, b],
    enabled: ready,
    queryFn: async () =>
      unwrap(await api.GET("/api/compare/{a}/{b}/summary", { params: { path: { a, b } } })),
  });
  const rowsQ = useQuery({
    queryKey: ["compare-rows", a, b],
    enabled: ready,
    queryFn: async () =>
      unwrap(await api.GET("/api/compare/{a}/{b}/rows", { params: { path: { a, b } } })),
  });
  const names = useQuery({
    queryKey: ["run-names", a, b],
    enabled: ready,
    queryFn: async () => {
      const [ra, rb] = await Promise.all(
        [a, b].map(async (id) =>
          unwrap(await api.GET("/api/runs/{run_id}", { params: { path: { run_id: id } } })),
        ),
      );
      return { a: ra?.name ?? "A", b: rb?.name ?? "B" };
    },
  });

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (rowsQ.data ?? []).filter((r) => {
      if (suite && r.suite !== suite) return false;
      if (q && !r.sample_id.toLowerCase().includes(q)) return false;
      if (filter === "all") return true;
      const c = change(r);
      if (filter === "changed") return c !== "same" && c !== "both_wrong";
      return c === filter;
    });
  }, [rowsQ.data, filter, suite, query]);

  const counts = useMemo(() => {
    const c: Record<string, number> = { all: 0, fixed: 0, broken: 0, both_wrong: 0, changed: 0 };
    for (const r of rowsQ.data ?? []) {
      if (suite && r.suite !== suite) continue;
      c.all = (c.all ?? 0) + 1;
      const k = change(r);
      if (k !== "same") c[k] = (c[k] ?? 0) + 1;
      // "changed" = anything that differs: fixed, broken, or wrong in a different way
      if (k === "fixed" || k === "broken") c.changed = (c.changed ?? 0) + 1;
    }
    return c;
  }, [rowsQ.data, suite]);

  const set = (k: "a" | "b", v: string) => {
    const next = new URLSearchParams(params);
    next.set(k, v);
    setParams(next);
  };
  const o = summary.data?.overall;

  return (
    <>
      <div className="page-head">
        <h2>Compare runs</h2>
        <RunPicker label="Run A" value={a} onChange={(v) => set("a", v)} />
        <span className="muted">vs</span>
        <RunPicker label="Run B" value={b} onChange={(v) => set("b", v)} />
      </div>
      {!ready ? <Empty>Pick two finished evaluation runs. Rows pair up by sample id.</Empty> : null}
      <ErrorBox error={summary.error ?? rowsQ.error} />
      {ready && summary.isLoading ? <Loading what="Pairing samples" /> : null}
      {o && summary.data ? (
        <>
          <div className="grid" style={{ marginBottom: 16 }}>
            <div className="card">
              <div className="label">Paired samples</div>
              <div className="value" data-testid="paired-count">
                {o.n.toLocaleString()}
              </div>
              <div className="sub">scored by both runs</div>
            </div>
            <div className="card">
              <div className="label">Accuracy A → B</div>
              <div className="value">
                {pct(o.acc_a)} → {pct(o.acc_b)}
              </div>
              <div className={`sub ${o.delta >= 0 ? "good-text" : "bad-text"}`}>
                {signedPts(o.delta)} · 95% CI {signedPts(o.ci95[0] ?? 0)} to{" "}
                {signedPts(o.ci95[1] ?? 0)}
              </div>
            </div>
            <div className="card">
              <div className="label">Fixed / broken</div>
              <div className="value">
                <span className="good-text">{o.fixed}</span> /{" "}
                <span className="bad-text">{o.broken}</span>
              </div>
              <div className="sub">McNemar {pValue(o.mcnemar_p)}</div>
            </div>
          </div>
          <div className="grid wide">
            <div className="panel">
              <h3>Change by suite (B minus A)</h3>
              <Chart
                option={deltaChart(summary.data.suites)}
                height={60 + 36 * summary.data.suites.length}
                label="Accuracy change by suite"
              />
            </div>
            <div className="panel">
              <h3>How failures moved</h3>
              <table className="simple">
                <thead>
                  <tr>
                    <th>In A</th>
                    <th>In B</th>
                    <th>Samples</th>
                  </tr>
                </thead>
                <tbody>
                  {summary.data.failure_transitions.slice(0, 10).map((t) => (
                    <tr key={`${t.from}-${t.to}`}>
                      <td>{String(t.from)}</td>
                      <td>{String(t.to)}</td>
                      <td>{String(t.n)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : null}
      {rowsQ.data ? (
        <div className="panel">
          <div className="toolbar">
            <fieldset className="tabs">
              <legend className="sr-only">Change filter</legend>
              {(["all", "fixed", "broken", "both_wrong", "changed"] as const).map((f) => (
                <button
                  type="button"
                  key={f}
                  aria-pressed={filter === f}
                  onClick={() => setFilter(f)}
                >
                  {f.replace("_", " ")} <span className="muted">{counts[f] ?? 0}</span>
                </button>
              ))}
            </fieldset>
            <select
              aria-label="Suite filter"
              value={suite}
              onChange={(e) => setSuite(e.target.value)}
            >
              <option value="">all suites</option>
              {summary.data?.suites.map((s) => (
                <option key={s.suite}>{s.suite}</option>
              ))}
            </select>
            <input
              placeholder="Filter by sample id"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Filter by sample id"
            />
            <span className="muted" data-testid="row-count">
              {rows.length.toLocaleString()} rows
            </span>
          </div>
          <VirtualTable
            rows={rows}
            columns={COLUMNS}
            rowKey={(r) => r.sample_id}
            onSelect={(r) => setSelected(r.sample_id)}
            selectedKey={selected}
            label="Paired samples"
          />
        </div>
      ) : null}
      <SampleDrawer
        sampleId={selected}
        runA={a}
        runB={b}
        labelA={`A: ${names.data?.a ?? ""}`}
        labelB={`B: ${names.data?.b ?? ""}`}
        onClose={() => setSelected(null)}
      />
    </>
  );
}
