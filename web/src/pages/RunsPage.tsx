import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate } from "react-router";
import { api, type RunCreate, type RunOut, unwrap } from "../api/client";
import { Empty, ErrorBox, Loading, ProgressBar, StatusBadge } from "../components/ui";
import { ago, duration, pct, shortId } from "../lib/format";
import { useRunProgress } from "../lib/useRunProgress";

function useRuns(kind?: string) {
  return useQuery({
    queryKey: ["runs", kind ?? "all"],
    queryFn: async () =>
      unwrap(await api.GET("/api/runs", { params: { query: { kind, limit: 200 } } })),
    refetchInterval: (q) =>
      q.state.data?.some((r) => r.status === "queued" || r.status === "running") ? 3000 : false,
  });
}

function RunRow({ run, picked, onPick }: { run: RunOut; picked: boolean; onPick: () => void }) {
  const live = useRunProgress(run.id, run.status);
  const done = live?.n_done ?? run.n_done;
  const status = live?.status ?? run.status;
  const href = run.kind === "training" ? `/training/${run.id}` : `/runs/${run.id}`;
  return (
    <tr>
      <td>
        {run.kind === "eval" ? (
          <input
            type="checkbox"
            checked={picked}
            onChange={onPick}
            aria-label={`Select ${run.name} for comparison`}
          />
        ) : null}
      </td>
      <td>
        <Link to={href}>{run.name}</Link>
        <div className="muted mono" style={{ fontSize: 11 }}>
          {shortId(run.id)}
        </div>
      </td>
      <td>{run.model_label ?? <span className="muted">-</span>}</td>
      <td>
        <span className="badge">{run.kind}</span>
      </td>
      <td>
        <StatusBadge status={status} />
      </td>
      <td style={{ minWidth: 140 }}>
        <ProgressBar done={done} total={run.n_total} />
        <div className="muted" style={{ fontSize: 11 }}>
          {done.toLocaleString()} / {run.n_total.toLocaleString()}
          {run.n_errors ? ` · ${run.n_errors} errors` : ""}
        </div>
      </td>
      <td className="muted">{run.suites.join(", ")}</td>
      <td title="primary metric (fc_unseen + bfcl_ast) when both suites ran, else overall">
        {pct(run.primary_accuracy ?? run.accuracy)}
      </td>
      <td>{duration(run.started_at, run.finished_at)}</td>
      <td className="muted">{ago(run.created_at)}</td>
    </tr>
  );
}

function NewRunForm({ onDone }: { onDone: (id: string) => void }) {
  const suites = useQuery({
    queryKey: ["suites"],
    queryFn: async () => unwrap(await api.GET("/api/suites")),
  });
  const [form, setForm] = useState({
    name: "",
    model_label: "",
    kind: "completions" as "completions" | "chat" | "mock",
    base_url: "http://localhost:8001",
    model: "",
    tokenizer: "",
    concurrency: 128,
    suites: [] as string[],
  });
  const create = useMutation({
    mutationFn: async () => {
      const body: RunCreate = {
        name: form.name,
        model_label: form.model_label || null,
        suites: form.suites,
        concurrency: form.concurrency,
        backend:
          form.kind === "mock"
            ? { kind: "mock" }
            : {
                kind: form.kind,
                base_url: form.base_url,
                model: form.model,
                tokenizer: form.tokenizer || null,
              },
      } as RunCreate;
      return unwrap(await api.POST("/api/runs", { body }));
    },
    onSuccess: (run) => onDone(run.id),
  });
  const set = (k: string, v: unknown) => setForm((f) => ({ ...f, [k]: v }));
  return (
    <form
      className="panel"
      onSubmit={(e) => {
        e.preventDefault();
        create.mutate();
      }}
    >
      <h3>New evaluation run</h3>
      <ErrorBox error={create.error} />
      <div className="form">
        <label htmlFor="run-name">Name</label>
        <input
          id="run-name"
          required
          value={form.name}
          onChange={(e) => set("name", e.target.value)}
        />
        <label htmlFor="run-label">Model label</label>
        <input
          id="run-label"
          value={form.model_label}
          onChange={(e) => set("model_label", e.target.value)}
        />
        <label htmlFor="run-kind">Backend</label>
        <select id="run-kind" value={form.kind} onChange={(e) => set("kind", e.target.value)}>
          <option value="completions">OpenAI-compatible completions (vLLM)</option>
          <option value="chat">OpenAI-compatible chat</option>
          <option value="mock">Mock (no model)</option>
        </select>
        {form.kind !== "mock" ? (
          <>
            <label htmlFor="run-url">Base URL</label>
            <input
              id="run-url"
              value={form.base_url}
              onChange={(e) => set("base_url", e.target.value)}
            />
            <label htmlFor="run-model">Model</label>
            <input
              id="run-model"
              required
              value={form.model}
              onChange={(e) => set("model", e.target.value)}
            />
            {form.kind === "completions" ? (
              <>
                <label htmlFor="run-tok">Tokenizer (HF id)</label>
                <input
                  id="run-tok"
                  placeholder="defaults to the model name"
                  value={form.tokenizer}
                  onChange={(e) => set("tokenizer", e.target.value)}
                />
              </>
            ) : null}
          </>
        ) : null}
        <label htmlFor="run-conc">Concurrency</label>
        <input
          id="run-conc"
          type="number"
          min={1}
          max={1024}
          value={form.concurrency}
          onChange={(e) => set("concurrency", Number(e.target.value))}
        />
        <span>Suites</span>
        <div className="tabs">
          {(suites.data ?? []).map((s) => (
            <button
              type="button"
              key={s.suite}
              aria-pressed={form.suites.includes(s.suite)}
              onClick={() =>
                set(
                  "suites",
                  form.suites.includes(s.suite)
                    ? form.suites.filter((x) => x !== s.suite)
                    : [...form.suites, s.suite],
                )
              }
            >
              {s.suite} <span className="muted">({s.n})</span>
            </button>
          ))}
        </div>
        <span />
        <div>
          <button
            className="primary"
            type="submit"
            disabled={create.isPending || !form.suites.length}
          >
            {create.isPending ? "Creating…" : "Queue run"}
          </button>
        </div>
      </div>
    </form>
  );
}

export function RunsPage() {
  const [kind, setKind] = useState<string | undefined>(undefined);
  const runs = useRuns(kind);
  const [picked, setPicked] = useState<string[]>([]);
  const [showForm, setShowForm] = useState(false);
  const nav = useNavigate();
  const qc = useQueryClient();
  const toggle = (id: string) =>
    setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-2)));

  return (
    <>
      <div className="page-head">
        <h2>Runs</h2>
        <div className="tabs">
          {[undefined, "eval", "training"].map((k) => (
            <button
              type="button"
              key={k ?? "all"}
              aria-pressed={kind === k}
              onClick={() => setKind(k)}
            >
              {k ?? "all"}
            </button>
          ))}
        </div>
        <span className="spacer" />
        <button
          type="button"
          disabled={picked.length !== 2}
          onClick={() => nav(`/compare?a=${picked[0]}&b=${picked[1]}`)}
        >
          Compare selected ({picked.length}/2)
        </button>
        <button type="button" className="primary" onClick={() => setShowForm((s) => !s)}>
          {showForm ? "Hide form" : "New run"}
        </button>
      </div>
      {showForm ? (
        <NewRunForm
          onDone={(id) => {
            setShowForm(false);
            qc.invalidateQueries({ queryKey: ["runs"] });
            nav(`/runs/${id}`);
          }}
        />
      ) : null}
      <ErrorBox error={runs.error} />
      {runs.isLoading ? <Loading what="Loading runs" /> : null}
      {runs.data && runs.data.length === 0 ? (
        <Empty>
          No runs yet. Upload traces on the <Link to="/upload">Upload</Link> page or queue an
          evaluation.
        </Empty>
      ) : null}
      {runs.data?.length ? (
        <div className="panel" style={{ padding: 0, overflowX: "auto" }}>
          <table className="simple">
            <thead>
              <tr>
                <th />
                <th>Name</th>
                <th>Model</th>
                <th>Kind</th>
                <th>Status</th>
                <th>Progress</th>
                <th>Suites</th>
                <th>Accuracy</th>
                <th>Duration</th>
                <th>Created</th>
              </tr>
            </thead>
            <tbody>
              {runs.data.map((r) => (
                <RunRow
                  key={r.id}
                  run={r}
                  picked={picked.includes(r.id)}
                  onPick={() => toggle(r.id)}
                />
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </>
  );
}
