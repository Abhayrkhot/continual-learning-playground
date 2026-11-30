export const pct = (x: number | null | undefined, digits = 1): string =>
  x === null || x === undefined || Number.isNaN(x) ? "-" : `${(x * 100).toFixed(digits)}%`;

export const signedPts = (x: number, digits = 1): string =>
  `${x >= 0 ? "+" : ""}${(x * 100).toFixed(digits)} pts`;

export const num = (x: number | null | undefined, digits = 0): string =>
  x === null || x === undefined
    ? "-"
    : x.toLocaleString(undefined, { maximumFractionDigits: digits });

export function duration(start?: string | null, end?: string | null): string {
  if (!start) return "-";
  const ms = (end ? Date.parse(end) : Date.now()) - Date.parse(start);
  if (ms < 1000) return `${ms} ms`;
  const s = ms / 1000;
  if (s < 120) return `${s.toFixed(1)} s`;
  return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

export const ago = (iso: string): string => {
  const s = (Date.now() - Date.parse(iso)) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
};

export const shortId = (id: string): string => id.slice(0, 8);

export function pValue(p: number): string {
  if (p < 1e-4) return "p < 0.0001";
  return `p = ${p.toPrecision(2)}`;
}
