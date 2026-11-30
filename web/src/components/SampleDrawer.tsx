import { useQuery } from "@tanstack/react-query";
import { useEffect } from "react";
import { api, type ResultDetail, unwrap } from "../api/client";
import { ErrorBox, Loading, Outcome } from "./ui";

type Msg = { role: string; content?: string | null; tool_calls?: unknown };

function Messages({ messages }: { messages: Msg[] }) {
  return (
    <div>
      {messages.map((m, i) => (
        // biome-ignore lint/suspicious/noArrayIndexKey: messages are an ordered, immutable list
        <div key={i} className="message">
          <div className="role">{m.role}</div>
          <pre>{m.content ?? ""}</pre>
          {m.tool_calls ? <pre>{JSON.stringify(m.tool_calls, null, 2)}</pre> : null}
        </div>
      ))}
    </div>
  );
}

function Completion({ title, r }: { title: string; r: ResultDetail }) {
  const f = r.failure as Record<string, unknown> | null;
  return (
    <div className="panel">
      <h3>
        {title} <Outcome correct={r.correct} failure={r.failure_kind} />
      </h3>
      {f ? (
        <table className="simple" style={{ marginBottom: 8 }}>
          <tbody>
            {Object.entries(f)
              .filter(([k]) => k !== "kind")
              .map(([k, v]) => (
                <tr key={k}>
                  <th style={{ width: 110 }}>{k}</th>
                  <td className="mono">{typeof v === "string" ? v : JSON.stringify(v)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      ) : null}
      <pre data-testid="completion">{r.completion ?? r.error ?? ""}</pre>
      <div className="muted" style={{ marginTop: 6, fontSize: 12 }}>
        {r.finish_reason ? `finish: ${r.finish_reason}` : null}
        {r.completion_tokens ? ` · ${r.completion_tokens} tokens` : null}
        {r.latency_ms ? ` · ${Math.round(r.latency_ms)} ms` : null}
      </div>
    </div>
  );
}

function useResult(runId: string | undefined, sampleId: string | null) {
  return useQuery({
    queryKey: ["result", runId, sampleId],
    enabled: Boolean(runId && sampleId),
    queryFn: async () =>
      unwrap(
        await api.GET("/api/runs/{run_id}/results/{sample_id}", {
          params: { path: { run_id: runId as string, sample_id: sampleId as string } },
        }),
      ),
  });
}

/** Side panel for one sample: the prompt, tools and reference, plus one or two runs' outputs. */
export function SampleDrawer({
  sampleId,
  runA,
  runB,
  labelA = "Output",
  labelB = "Output B",
  onClose,
}: {
  sampleId: string | null;
  runA: string;
  runB?: string;
  labelA?: string;
  labelB?: string;
  onClose: () => void;
}) {
  const a = useResult(runA, sampleId);
  const b = useResult(runB, sampleId);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  if (!sampleId) return null;
  const sample = a.data?.sample as
    | { messages: Msg[]; tools?: unknown[]; reference: unknown; suite: string }
    | undefined;
  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="drawer" aria-label={`Sample ${sampleId}`}>
        <div className="drawer-head">
          <h3 className="mono">{sampleId}</h3>
          {sample ? <span className="badge">{sample.suite}</span> : null}
          <span style={{ flex: 1 }} />
          <button type="button" onClick={onClose}>
            Close
          </button>
        </div>
        <ErrorBox error={a.error ?? b.error} />
        {a.isLoading ? <Loading /> : null}
        {a.data && sample ? (
          <>
            <div className={runB ? "split" : ""}>
              <Completion title={labelA} r={a.data} />
              {runB && b.data ? <Completion title={labelB} r={b.data} /> : null}
            </div>
            <div className="split">
              <div className="panel">
                <h3>Prompt</h3>
                <Messages messages={sample.messages} />
                {a.data.trace ? (
                  <>
                    <h3>Uploaded trace</h3>
                    <Messages messages={(a.data.trace as { messages: Msg[] }).messages} />
                  </>
                ) : null}
              </div>
              <div className="panel">
                <h3>Reference</h3>
                <pre>{JSON.stringify(sample.reference, null, 2)}</pre>
                {sample.tools?.length ? (
                  <details style={{ marginTop: 10 }}>
                    <summary>Tools ({sample.tools.length})</summary>
                    <pre>{JSON.stringify(sample.tools, null, 2)}</pre>
                  </details>
                ) : null}
              </div>
            </div>
          </>
        ) : null}
      </aside>
    </>
  );
}
