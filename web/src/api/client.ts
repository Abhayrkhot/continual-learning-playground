import createClient from "openapi-fetch";
import type { components, paths } from "./schema";

export type Schemas = components["schemas"];
export type RunOut = Schemas["RunOut"];
export type RunDetail = Schemas["RunDetail"];
export type ResultRow = Schemas["ResultRow"];
export type ResultDetail = Schemas["ResultDetail"];
export type CompareRow = Schemas["CompareRow"];
export type CompareSummary = Schemas["CompareSummary"];
export type SuiteDelta = Schemas["SuiteDelta"];
export type FailureReport = Schemas["FailureReport"];
export type MetricPoint = Schemas["MetricPoint"];
export type RewardHistogram = Schemas["RewardHistogram"];
export type SuiteInfo = Schemas["SuiteInfo"];
export type TraceUploadReport = Schemas["TraceUploadReport"];
export type RunCreate = Schemas["RunCreate"];

export const api = createClient<paths>({ baseUrl: "" });

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
  }
}

/** Unwrap an openapi-fetch result: return data or throw an ApiError with the server's detail. */
export function unwrap<T>(res: { data?: T; error?: unknown; response: Response }): T {
  if (res.error !== undefined || res.data === undefined) {
    const detail = (res.error as { detail?: unknown } | undefined)?.detail;
    const msg =
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? detail.map((d: { msg?: string }) => d.msg ?? "").join("; ")
          : `HTTP ${res.response.status}`;
    throw new ApiError(msg, res.response.status);
  }
  return res.data;
}

/** Multipart upload (openapi-fetch's typed body does not model FormData well). */
export async function postForm<T>(url: string, form: FormData): Promise<T> {
  const resp = await fetch(url, { method: "POST", body: form });
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const detail = (body as { detail?: unknown }).detail;
    throw new ApiError(typeof detail === "string" ? detail : `HTTP ${resp.status}`, resp.status);
  }
  return body as T;
}

export type Progress = { status: string; n_done: number; n_total: number; n_errors: number };
