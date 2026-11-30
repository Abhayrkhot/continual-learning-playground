import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import type { Progress } from "../api/client";

const TERMINAL = new Set(["succeeded", "failed", "cancelled"]);

/** Live progress over server-sent events while a run is active; refreshes queries when done. */
export function useRunProgress(runId: string | undefined, status: string | undefined) {
  const [progress, setProgress] = useState<Progress | null>(null);
  const qc = useQueryClient();
  useEffect(() => {
    if (!runId || !status || TERMINAL.has(status)) return;
    const es = new EventSource(`/api/runs/${runId}/events`);
    es.addEventListener("progress", (e) => setProgress(JSON.parse((e as MessageEvent).data)));
    es.addEventListener("done", (e) => {
      setProgress(JSON.parse((e as MessageEvent).data));
      es.close();
      qc.invalidateQueries({ queryKey: ["runs"] });
      qc.invalidateQueries({ queryKey: ["run", runId] });
    });
    es.onerror = () => es.close();
    return () => es.close();
  }, [runId, status, qc]);
  return progress;
}
