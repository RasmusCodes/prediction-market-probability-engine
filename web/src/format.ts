// Number and text formatting. Every helper takes whatever the data holds and prints a dash for missing values, so a
// field absent from the bundle shows as "–" rather than "NaN".

export const MINUS = "−";
export const isNum = (v: unknown): v is number => typeof v === "number" && isFinite(v);
export const num = (v: unknown, fb: number): number => {
  const x = typeof v === "number" ? v : parseFloat(v as string);
  return isFinite(x) ? x : fb;
};
export const clamp = (x: number, a: number, b: number): number => Math.min(b, Math.max(a, x));
const neg = (s: string): string => String(s).replace(/^-/, MINUS);
export const fx = (v: unknown, d?: number): string => (isNum(v) ? neg(v.toFixed(d == null ? 3 : d)) : "–");
export const tf = (v: unknown, d?: number): string => (isNum(v) ? v.toFixed(d == null ? 3 : d) : "?");
export const sgn = (v: unknown, d?: number): string =>
  (isNum(v) ? (v > 0 ? "+" : v < 0 ? MINUS : "") + Math.abs(v).toFixed(d == null ? 3 : d) : "–");
export const int = (v: unknown): string => (isNum(v) ? neg(Math.round(v).toLocaleString("en-US")) : "–");
export const pct = (v: unknown, d?: number): string => (isNum(v) ? neg((v * 100).toFixed(d == null ? 1 : d)) + "%" : "–");
export const pp = (v: unknown, d?: number): string =>
  (isNum(v) ? (v > 0 ? "+" : v < 0 ? MINUS : "") + Math.abs(v * 100).toFixed(d == null ? 1 : d) + " pp" : "–");
export const cents = (v: unknown, d?: number): string => (isNum(v) ? neg((v * 100).toFixed(d == null ? 1 : d)) + "¢" : "–");
export const sc = (v: unknown, d?: number): string =>
  (isNum(v) ? (v > 0 ? "+" : v < 0 ? MINUS : "") + Math.abs(v * 100).toFixed(d == null ? 1 : d) + "¢" : "–");
export const usd = (v: unknown): string =>
  (isNum(v) ? (v < 0 ? MINUS : "") + "$" + Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : "–");

const SUP: Record<string, string> = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹", "-": "⁻" };
/** p-values: three decimals down to 0.001, then m×10ᵉ. */
export function fmtP(p: unknown): string {
  if (!isNum(p)) return "–";
  if (p <= 0) return "<10⁻¹⁶";
  if (p >= 0.001) return p.toFixed(3);
  let e = Math.floor(Math.log10(p)), m = p / Math.pow(10, e);
  if (m >= 9.95) { m /= 10; e += 1; }
  return m.toFixed(1) + "×10" + String(e).split("").map((c) => SUP[c] || c).join("");
}
/** CSS class for a signed number: pos, neg or nothing. */
export const cls = (v: unknown): string => (isNum(v) ? (v > 0 ? "pos" : v < 0 ? "neg" : "") : "");
export const shortHash = (h: unknown): string => (h ? String(h).slice(0, 8) + "…" + String(h).slice(-6) : "–");
export const utc = (ts: unknown): string => (ts ? String(ts).replace("T", " ").replace(/(:\d\d)?Z$/, " UTC") : "–");
export const uniq = <T>(a: T[]): T[] => Array.from(new Set(a));
/** Text of a value for a sentence: nothing for null or undefined, as the escaping helper printed it. */
export const str = (v: unknown): string => (v == null ? "" : String(v));
/** HTML escaping for text that goes into Plotly hover templates and the few messages written as HTML. */
export const esc = (s: unknown): string => String(s == null ? "" : s).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" } as Record<string, string>)[c]);
/** Dotted-path lookup with a fallback for missing or null values (o.a.b). The caller names the type it expects. */
export function get<T = unknown>(o: unknown, path: string, fb: T): T {
  let x: unknown = o;
  for (const k of path.split(".")) {
    if (x == null || typeof x !== "object") return fb;
    x = (x as Record<string, unknown>)[k];
  }
  return (x == null ? fb : x) as T;
}
