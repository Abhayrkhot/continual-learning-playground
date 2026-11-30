import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link, useParams } from "react-router";
import { api, type MetricPoint, type RewardHistogram, unwrap } from "../api/client";
import { Empty, ErrorBox, Loading, StatCard } from "../components/ui";
import { Chart, type ChartOption } from "../lib/Chart";
import { pct } from "../lib/format";

/** Panels in display order: [title, metric keys (first match wins per series), y-axis as percent]. */
const PANELS: [string, string[][], boolean][] = [
  ["Mean reward", [["reward"], ["rewards/task_binary/mean", "rewards/task_partial/mean"]], false],
  // fc_val picks the checkpoint; irr_val (abstention) and gsm8k_val must not regress
  ["Validation accuracy", [["val/fc_val"], ["val/irr_val"], ["val/gsm8k_val"]], true],
  ["Prompts with all-equal rewards (no gradient)", [["frac_reward_zero_std"]], true],
  ["Reward std within groups", [["reward_std"]], false],
  [
    "Completion length (tokens)",
    [["completions/mean_length"], ["completions/clipped_ratio"]],
    false,
  ],
  ["Entropy", [["entropy"]], false],
  ["Gradient norm", [["grad_norm"]], false],
  ["Learning rate", [["learning_rate"]], false],
];

function series(points: MetricPoint[], keys: string[]) {
  const key = keys.find((k) => points.some((p) => k in p.metrics));
  if (!key) return null;
  return {
    name: key,
    data: points.filter((p) => key in p.metrics).map((p) => [p.step, p.metrics[key] as number]),
  };
}

function smooth(data: number[][], alpha: number): number[][] {
  let s: number | null = null;
  return data.map(([x, y]) => {
    s = s === null ? (y as number) : alpha * s + (1 - alpha) * (y as number);
    return [x as number, s];
  });
}

function lineOption(
  points: MetricPoint[],
  groups: string[][],
  asPct: boolean,
  smoothing: number,
): ChartOption | null {
  const ss = groups
    .map((g) => series(points, g))
    .filter((x): x is NonNullable<typeof x> => x !== null);
  if (!ss.length) return null;
  return {
    tooltip: {
      trigger: "axis",
      valueFormatter: (v: number) => (asPct ? pct(v) : v.toPrecision(3)),
    },
    legend: ss.length > 1 ? { bottom: 0 } : undefined,
    grid: { left: 50, right: 16, top: 12, bottom: ss.length > 1 ? 40 : 24 },
    xAxis: { type: "value", name: "step", min: "dataMin" },
    yAxis: {
      type: "value",
      scale: true,
      axisLabel: asPct ? { formatter: (v: number) => `${Math.round(v * 100)}%` } : {},
    },
    series: ss.map((s) => ({
      name: s.name,
      type: "line",
      showSymbol: s.data.length < 40,
      data: smoothing > 0 && s.data.length > 20 ? smooth(s.data, smoothing) : s.data,
    })),
  };
}

function failureMixOption(points: MetricPoint[]): ChartOption | null {
  const keys = [
    ...new Set(
      points.flatMap((p) => Object.keys(p.metrics).filter((k) => k.startsWith("rollout/"))),
    ),
  ];
  if (!keys.length) return null;
  const order = ["rollout/correct", ...keys.filter((k) => k !== "rollout/correct").sort()];
  const pts = points.filter((p) => Object.keys(p.metrics).some((k) => k.startsWith("rollout/")));
  return {
    tooltip: { trigger: "axis", valueFormatter: (v: number) => pct(v) },
    legend: { type: "scroll", bottom: 0 },
    grid: { left: 50, right: 16, top: 12, bottom: 48 },
    xAxis: { type: "value", name: "step", min: "dataMin" },
    yAxis: {
      type: "value",
      max: 1,
      axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` },
    },
    series: order.map((k) => ({
      name: k.replace("rollout/", ""),
      type: "line",
      stack: "mix",
      areaStyle: {},
      showSymbol: false,
      lineStyle: { width: 0 },
      data: pts.map((p) => [p.step, p.metrics[k] ?? 0]),
    })),
  };
}

function rewardHeatmap(hists: RewardHistogram[]): ChartOption {
  const edges = hists[0]?.edges ?? [];
  const k = edges.length - 2; // group-level bins are centered on 0/k ... k/k
  const labels = edges.slice(0, -1).map((_, i) => `${i}/${k}`);
  const windows = hists.map((h) => `${h.step_start}-${h.step_end}`);
  const data: number[][] = [];
  hists.forEach((h, wi) => {
    h.counts.forEach((c, bi) => {
      data.push([wi, bi, h.n ? c / h.n : 0]);
    });
  });
  return {
    tooltip: {
      formatter: (p: { value: number[] }) =>
        `steps ${windows[p.value[0] ?? 0]}<br/>${labels[p.value[1] ?? 0]} correct: ${pct(p.value[2] ?? 0)} of prompts`,
    },
    grid: { left: 80, right: 70, top: 10, bottom: 40 },
    xAxis: { type: "category", data: windows, name: "steps" },
    yAxis: { type: "category", data: labels, name: "rollouts correct" },
    visualMap: {
      min: 0,
      max: Math.max(0.01, ...data.map((d) => d[2] ?? 0)),
      calculable: true,
      orient: "vertical",
      right: 0,
      top: "center",
      itemHeight: 120,
    },
    series: [{ type: "heatmap", data }],
  };
}

export function TrainingPage() {
  const { runId } = useParams();
  const runs = useQuery({
    queryKey: ["runs", "training"],
    queryFn: async () =>
      unwrap(await api.GET("/api/runs", { params: { query: { kind: "training", limit: 200 } } })),
  });
  if (!runId) {
    return (
      <>
        <div className="page-head">
          <h2>Training runs</h2>
        </div>
        <ErrorBox error={runs.error} />
        {runs.isLoading ? <Loading /> : null}
        {runs.data?.length === 0 ? (
          <Empty>No training runs imported yet (clpg service import-training).</Empty>
        ) : null}
        <ul>
          {runs.data?.map((r) => (
            <li key={r.id}>
              <Link to={`/training/${r.id}`}>{r.name}</Link>{" "}
              <span className="muted">{r.n_total} steps</span>
            </li>
          ))}
        </ul>
      </>
    );
  }
  return <TrainingRun runId={runId} />;
}

function TrainingRun({ runId }: { runId: string }) {
  const [smoothing, setSmoothing] = useState(0.6);
  const run = useQuery({
    queryKey: ["run", runId],
    queryFn: async () =>
      unwrap(await api.GET("/api/runs/{run_id}", { params: { path: { run_id: runId } } })),
  });
  const metrics = useQuery({
    queryKey: ["metrics", runId],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/training/{run_id}/metrics", { params: { path: { run_id: runId } } }),
      ),
  });
  const rewards = useQuery({
    queryKey: ["rewards", runId],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/training/{run_id}/rewards", {
          params: { path: { run_id: runId }, query: { windows: 10, bins: 9, level: "group" } },
        }),
      ),
  });
  const points = metrics.data ?? [];
  const charts = useMemo(
    () =>
      PANELS.map(
        ([title, groups, asPct]) => [title, lineOption(points, groups, asPct, smoothing)] as const,
      ),
    [points, smoothing],
  );
  const mix = useMemo(() => failureMixOption(points), [points]);
  const cfg = (run.data?.config ?? {}) as Record<string, unknown>;
  const last = points.at(-1)?.metrics ?? {};
  const first = points.find((p) => "reward" in p.metrics)?.metrics ?? {};

  return (
    <>
      <div className="page-head">
        <h2>{run.data?.name ?? "Training run"}</h2>
        {run.data?.model_label ? <span className="badge info">{run.data.model_label}</span> : null}
        <span className="spacer" />
        <label className="muted">
          Smoothing{" "}
          <input
            type="range"
            min={0}
            max={0.95}
            step={0.05}
            value={smoothing}
            onChange={(e) => setSmoothing(Number(e.target.value))}
            aria-label="Smoothing"
          />
        </label>
      </div>
      <ErrorBox error={metrics.error ?? rewards.error ?? run.error} />
      {metrics.isLoading ? <Loading what="Loading metrics" /> : null}
      <div className="grid" style={{ marginBottom: 16 }}>
        <StatCard label="Steps" value={points.length ? points.at(-1)?.step : "-"} />
        <StatCard
          label="Mean reward first → last"
          value={`${((first.reward as number) ?? 0).toFixed(2)} → ${((last.reward as number) ?? 0).toFixed(2)}`}
        />
        <StatCard
          label="Model"
          value={String(cfg.model ?? "-")}
          sub={`LoRA r=${String(cfg.lora_r ?? "?")}, lr ${String(cfg.learning_rate ?? "?")}`}
        />
        <StatCard
          label="Group size"
          value={String(cfg.num_generations ?? "-")}
          sub={`${String(cfg.prompts_per_step ?? "?")} prompts per step`}
        />
      </div>
      <div className="grid wide">
        {rewards.data?.length ? (
          <div className="panel">
            <h3>
              Reward distribution over training (share of each prompt's rollouts that succeed)
            </h3>
            <Chart
              option={rewardHeatmap(rewards.data)}
              height={300}
              label="Group success distribution by step window"
            />
          </div>
        ) : null}
        {mix ? (
          <div className="panel">
            <h3>Rollout outcomes over training</h3>
            <Chart option={mix} height={300} label="Rollout outcome mix by step" />
          </div>
        ) : null}
        {charts.map(([title, opt]) =>
          opt ? (
            <div className="panel" key={title}>
              <h3>{title}</h3>
              <Chart option={opt} label={title} />
            </div>
          ) : null,
        )}
      </div>
    </>
  );
}
