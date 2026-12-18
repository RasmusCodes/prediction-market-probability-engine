// CSV and JSON downloads. Every file says where it came from: the study run, code commit and model version, and for
// the ledger whether the records are the live copy or the bundled snapshot.
import { get } from "./format";
import { RAW } from "./live";
import type { Model } from "./model";

export interface Dataset { name: string; rows: () => unknown }

export function flat(o: unknown, pre?: string, out: Record<string, unknown> = {}): Record<string, unknown> {
  Object.entries((o || {}) as Record<string, unknown>).forEach(([k, v]) => {
    const key = pre ? pre + "." + k : k;
    if (v && typeof v === "object" && !Array.isArray(v)) flat(v, key, out); else out[key] = v;
  });
  return out;
}
/** tail: columns to put last (provenance). */
export function toCSV(rows: Record<string, unknown>[], tail?: string[]): string {
  const cols: string[] = [], seen = new Set(tail || []);
  rows.forEach((r) => Object.keys(r).forEach((k) => { if (!seen.has(k)) { seen.add(k); cols.push(k); } }));
  cols.push(...(tail || []));
  const cell = (v0: unknown): string => {
    if (v0 == null) return "";
    const v = String(typeof v0 === "object" ? JSON.stringify(v0) : v0);
    return /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
  };
  return [cols.map(cell).join(",")].concat(rows.map((r) => cols.map((c) => cell(r[c])).join(","))).join("\r\n") + "\r\n";
}
export function saveFile(name: string, text: string, type: string): void {
  try {
    const url = URL.createObjectURL(new Blob([text], { type: type + ";charset=utf-8" }));
    const a = document.createElement("a");
    a.href = url; a.download = name; a.style.display = "none";
    document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 2000);
  } catch (e) { console.error(e); }
}

const DS_STUDY: Record<string, string> = {
  scoresR: "recession", testsR: "recession", forecastsR: "recession", scoresE: "earnings", testsE: "earnings", quarterE: "earnings",
  scoresM: "macro", familyM: "macro", scoresV: "venues", familyV: "venues", infoI: "info", balancedI: "info", s1: "synthetic", s2: "synthetic", s3: "synthetic",
};
/** What every download says about itself: run, code, model version, and for the ledger where it came from. */
export function provenance(m: Model, id: string, dataset?: string): Record<string, unknown> {
  const { D, CHAIN, LIVE } = m;
  const man = (get(D, (DS_STUDY[id] || "_") + ".manifest", null) || {}) as Record<string, unknown>;
  const p: Record<string, unknown> = {
    dataset: dataset || id, downloaded_utc: new Date().toISOString().slice(0, 19) + "Z", model_version: D.model_version || "", bundle_generated_utc: D.generated_utc || "",
  };
  if (man.experiment_id) {
    Object.assign(p, {
      experiment_id: man.experiment_id, study: man.study || "", run_utc: man.created_utc || "", git_commit: get(man, "code.git_commit", ""),
      source_sha256: get(man, "code.source_sha256", ""), preregistration: man.preregistration || "",
    });
  }
  if (id === "ledger") {
    Object.assign(p, {
      ledger_source: CHAIN.live ? RAW + "forecasts.jsonl" : "snapshot in data/terminal_data.json", ledger_fetched_utc: CHAIN.live ? LIVE.fetched : "",
      ledger_head: CHAIN.head, ledger_verified: CHAIN.verified,
    });
  }
  return p;
}
export function doDownload(m: Model, id: string, fmt: string, d: Dataset | undefined): void {
  if (!d) return;
  const data = d.rows();
  if (id === "bundle") { saveFile(d.name + ".json", JSON.stringify(data, null, 2), "application/json"); return; } // carries generated_utc, model_version and every manifest
  const prov = provenance(m, id, d.name);
  if (fmt === "csv") {
    const pc: Record<string, unknown> = {};
    Object.keys(prov).forEach((k) => { pc["_" + k] = prov[k]; });
    saveFile(d.name + ".csv", toCSV((Array.isArray(data) ? data : [data]).map((r) => Object.assign(flat(r), pc)), Object.keys(pc)), "text/csv");
  } else saveFile(d.name + ".json", JSON.stringify({ provenance: prov, rows: data }, null, 2), "application/json");
}
