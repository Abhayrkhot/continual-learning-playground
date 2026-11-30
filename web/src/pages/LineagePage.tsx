import { useQueries, useQuery } from "@tanstack/react-query";
import { useSearchParams } from "react-router";
import { api, type CompareSummary, type RunDetail, unwrap } from "../api/client";
import { Empty, ErrorBox, Loading } from "../components/ui";
import { pct, signedPts } from "../lib/format";

type Block = { accuracy: number; n: number };

/**
 * Continual-learning view: accuracy of every suite across a sequence of model versions, the
 * paired change at each step, and the promotion gate (no suite may drop by more than the half
 * width of its paired 95% CI).
 */
export function LineagePage() {
  const [params, setParams] = useSearchParams();
  const ids = (params.get("runs") ?? "").split(",").filter(Boolean);
  const all = useQuery({
    queryKey: ["runs", "eval-done"],
    queryFn: async () =>
      unwrap(
        await api.GET("/api/runs", {
          params: { query: { kind: "eval", status: "succeeded", limit: 200 } },
        }),
      ),
  });
  const details = useQueries({
    queries: ids.map((id) => ({
      queryKey: ["run", id],
      queryFn: async () =>
        unwrap(await api.GET("/api/runs/{run_id}", { params: { path: { run_id: id } } })),
    })),
  });
  const steps = useQueries({
    queries: ids.slice(1).map((b, i) => ({
      queryKey: ["compare-summary", ids[i], b],
      queryFn: async () =>
        unwrap(
          await api.GET("/api/compare/{a}/{b}/summary", {
            params: { path: { a: ids[i] as string, b } },
          }),
        ),
    })),
  });

  const set = (next: string[]) => {
    const p = new URLSearchParams(params);
    p.set("runs", next.join(","));
    setParams(p);
  };
  const runs = details.map((d) => d.data).filter((d): d is RunDetail => Boolean(d));
  const suites = [
    ...new Set(
      runs.flatMap((r) =>
        Object.keys((r.summary as { suites?: Record<string, Block> })?.suites ?? {}),
      ),
    ),
  ];
  const acc = (r: RunDetail, s: string) =>
    ((r.summary as { suites?: Record<string, Block> })?.suites?.[s]?.accuracy ?? null) as
      | number
      | null;
  const stepData = steps.map((q) => q.data as CompareSummary | undefined);

  return (
    <>
      <div className="page-head">
        <h2>Model lineage</h2>
        <select
          aria-label="Add a run"
          value=""
          onChange={(e) => e.target.value && set([...ids, e.target.value])}
        >
          <option value="">Add a version…</option>
          {(all.data ?? [])
            .filter((r) => !ids.includes(r.id))
            .map((r) => (
              <option key={r.id} value={r.id}>
                {r.name}
              </option>
            ))}
        </select>
        {ids.length ? (
          <button type="button" onClick={() => set([])}>
            Clear
          </button>
        ) : null}
      </div>
      <ErrorBox
        error={
          all.error ?? details.find((d) => d.error)?.error ?? steps.find((s) => s.error)?.error
        }
      />
      {ids.length < 2 ? (
        <Empty>
          Add two or more versions in training order (for example base, round 1, round 2).
        </Empty>
      ) : null}
      {details.some((d) => d.isLoading) ? <Loading /> : null}
      {runs.length >= 2 ? (
        <div className="panel" style={{ overflowX: "auto" }}>
          <table className="simple" data-testid="lineage-matrix">
            <thead>
              <tr>
                <th>Suite</th>
                {runs.map((r, i) => (
                  <th key={r.id}>
                    {r.name}
                    {i > 0 ? <div className="muted">change vs previous</div> : null}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {suites.map((s) => (
                <tr key={s}>
                  <td>{s}</td>
                  {runs.map((r, i) => {
                    const a = acc(r, s);
                    const d =
                      i > 0 ? stepData[i - 1]?.suites.find((x) => x.suite === s) : undefined;
                    const half = d ? ((d.ci95[1] ?? 0) - (d.ci95[0] ?? 0)) / 2 : 0;
                    const regressed = d ? d.delta < -half : false;
                    return (
                      <td key={r.id}>
                        <strong>{pct(a)}</strong>
                        {d ? (
                          <div
                            className={
                              d.delta >= 0 ? "good-text" : regressed ? "bad-text" : "muted"
                            }
                          >
                            {signedPts(d.delta)} ({signedPts(d.ci95[0] ?? 0)} to{" "}
                            {signedPts(d.ci95[1] ?? 0)}){regressed ? " · regression" : ""}
                          </div>
                        ) : null}
                      </td>
                    );
                  })}
                </tr>
              ))}
              <tr>
                <td>
                  <strong>Promotion gate</strong>
                </td>
                {runs.map((r, i) => {
                  if (i === 0)
                    return (
                      <td key={r.id} className="muted">
                        reference
                      </td>
                    );
                  const d = stepData[i - 1];
                  if (!d) return <td key={r.id}>…</td>;
                  const bad = d.suites.filter(
                    (x) => x.delta < -((x.ci95[1] ?? 0) - (x.ci95[0] ?? 0)) / 2,
                  );
                  return (
                    <td key={r.id}>
                      {bad.length ? (
                        <span className="badge bad">
                          blocked: {bad.map((x) => x.suite).join(", ")}
                        </span>
                      ) : (
                        <span className="badge good">pass</span>
                      )}
                    </td>
                  );
                })}
              </tr>
            </tbody>
          </table>
        </div>
      ) : null}
    </>
  );
}
